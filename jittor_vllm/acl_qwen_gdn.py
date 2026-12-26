"""Ascend 910B3 native Gated DeltaNet (GDN) Decode + Chunked WY Prefill for Qwen3.5 / Qwen3.8 / Qwen4.

Uses Jittor's built-in `acl_compile_ascendc_kernel` inside `jt.code(..., backend="acl")`
so both decode mega-kernels and chunked prefill kernels run natively on `acl_current_stream()`
and capture cleanly into `jt.graph_replay` (ACLGraph).
"""
from __future__ import annotations

import math
import os
import jittor as jt

_ASCENDC_GDN_SRC = r'''
using namespace AscendC;

static constexpr int32_t CONV_TILE = 1024;
static constexpr int32_t HD = 128;
static constexpr int32_t CHUNK_BT = 64;
static constexpr int32_t HALF_K = 64;
static constexpr int32_t HALF_S = HALF_K * HD;   // 8192 floats = 32 KB
static constexpr int32_t FULL_S = HD * HD;       // 16384 floats = 64 KB

// ---------------------------------------------------------------------------
// 1. Decode: causal_conv1d_update + SiLU (reads [0..D) from strided mixed_qkvz)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void acl_gdn_conv1d_update_silu_kernel(
    GM_ADDR x_addr,          // [B, x_stride] bf16
    GM_ADDR state_addr,      // [num_slots, 3, D] bf16 (in-place update)
    GM_ADDR weight_addr,     // [4, D] bf16
    GM_ADDR idx_addr,        // [B] int32 (<0 or >=num_slots -> zero out, skip state)
    GM_ADDR out_addr,        // [B, D] bf16
    uint32_t B,
    uint32_t D,
    uint32_t x_stride,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf16;
    TBuf<TPosition::VECCALC> buf_f32;
    pipe.InitBuffer(buf_bf16, CONV_TILE * sizeof(bfloat16_t) * 9);
    pipe.InitBuffer(buf_f32,  CONV_TILE * sizeof(float) * 4);

    LocalTensor<bfloat16_t> b_all = buf_bf16.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> s0_b = b_all[0];
    LocalTensor<bfloat16_t> s1_b = b_all[CONV_TILE * 1];
    LocalTensor<bfloat16_t> s2_b = b_all[CONV_TILE * 2];
    LocalTensor<bfloat16_t> x_b  = b_all[CONV_TILE * 3];
    LocalTensor<bfloat16_t> w0_b = b_all[CONV_TILE * 4];
    LocalTensor<bfloat16_t> w1_b = b_all[CONV_TILE * 5];
    LocalTensor<bfloat16_t> w2_b = b_all[CONV_TILE * 6];
    LocalTensor<bfloat16_t> w3_b = b_all[CONV_TILE * 7];
    LocalTensor<bfloat16_t> o_b  = b_all[CONV_TILE * 8];

    LocalTensor<float> f_all = buf_f32.Get<float>();
    LocalTensor<float> acc_f = f_all[0];
    LocalTensor<float> tmp_f = f_all[CONV_TILE * 1];
    LocalTensor<float> w_f   = f_all[CONV_TILE * 2];
    LocalTensor<float> sig_f = f_all[CONV_TILE * 3];

    GlobalTensor<bfloat16_t> xGm, stGm, wGm, oGm;
    GlobalTensor<int32_t> idxGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
    stGm.SetGlobalBuffer((__gm__ bfloat16_t*)state_addr);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight_addr, (uint64_t)4 * D);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr, B);
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr, (uint64_t)B * D);

    uint32_t n_tiles = (D + CONV_TILE - 1) / CONV_TILE;
    uint32_t total_tasks = B * n_tiles;
    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();

    for (uint32_t task = bid; task < total_tasks; task += bnum) {
        uint32_t b = task / n_tiles;
        uint32_t t = task - b * n_tiles;
        uint32_t off = t * CONV_TILE;
        uint32_t len = (D - off < CONV_TILE) ? (D - off) : CONV_TILE;
        uint32_t len_pad = ((len + 15) / 16) * 16;

        int32_t slot = idxGm.GetValue(b);
        if (slot < 0 || static_cast<uint32_t>(slot) >= num_slots) {
            Duplicate<float>(acc_f, 0.0f, len_pad);
            PipeBarrier<PIPE_V>();
            Cast(o_b, acc_f, RoundMode::CAST_RINT, len_pad);
            PipeBarrier<PIPE_ALL>();
            DataCopy(oGm[(uint64_t)b * D + off], o_b, len_pad);
            PipeBarrier<PIPE_ALL>();
            continue;
        }

        uint64_t s_base = (uint64_t)slot * 3 * D + off;
        DataCopy(s0_b, stGm[s_base], len_pad);
        DataCopy(s1_b, stGm[s_base + D], len_pad);
        DataCopy(s2_b, stGm[s_base + 2 * D], len_pad);
        DataCopy(x_b,  xGm[(uint64_t)b * x_stride + off], len_pad);
        DataCopy(w0_b, wGm[off], len_pad);
        DataCopy(w1_b, wGm[(uint64_t)D + off], len_pad);
        DataCopy(w2_b, wGm[(uint64_t)2 * D + off], len_pad);
        DataCopy(w3_b, wGm[(uint64_t)3 * D + off], len_pad);
        PipeBarrier<PIPE_ALL>();

        DataCopy(stGm[s_base],         s1_b, len_pad);
        DataCopy(stGm[s_base + D],     s2_b, len_pad);
        DataCopy(stGm[s_base + 2 * D], x_b,  len_pad);

        Cast(acc_f, s0_b, RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w0_b, RoundMode::CAST_NONE, len_pad);
        Mul(acc_f, acc_f, w_f, len_pad);

        Cast(tmp_f, s1_b, RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w1_b, RoundMode::CAST_NONE, len_pad);
        Mul(tmp_f, tmp_f, w_f, len_pad);
        Add(acc_f, acc_f, tmp_f, len_pad);

        Cast(tmp_f, s2_b, RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w2_b, RoundMode::CAST_NONE, len_pad);
        Mul(tmp_f, tmp_f, w_f, len_pad);
        Add(acc_f, acc_f, tmp_f, len_pad);

        Cast(tmp_f, x_b,  RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w3_b, RoundMode::CAST_NONE, len_pad);
        Mul(tmp_f, tmp_f, w_f, len_pad);
        Add(acc_f, acc_f, tmp_f, len_pad);

        Muls(sig_f, acc_f, -1.0f, len_pad);
        Exp(sig_f, sig_f, len_pad);
        Adds(sig_f, sig_f, 1.0f, len_pad);
        Div(acc_f, acc_f, sig_f, len_pad);

        Cast(o_b, acc_f, RoundMode::CAST_RINT, len_pad);
        PipeBarrier<PIPE_ALL>();
        DataCopy(oGm[(uint64_t)b * D + off], o_b, len_pad);
        PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 2. Decode Mega-Kernel: L2Norm(q,k) + Gating + FP32 128x128 SSM Update + Gated RMSNorm
//    Reads z directly from mixed_qkvz[:, D:] and (b, a) directly from ba [B, 2*H_v]!
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void acl_gdn_decode_mega_kernel(
    GM_ADDR qkv_addr,        // [B, D_qkv] bf16
    GM_ADDR qkvz_addr,       // [B, D_qkv + H_v*128] bf16 (z starts at offset D_qkv)
    GM_ADDR ba_addr,         // [B, 2 * H_v] bf16 (first H_v = b, second H_v = a)
    GM_ADDR a_log_addr,      // [H_v] fp32
    GM_ADDR dt_bias_addr,    // [H_v] bf16
    GM_ADDR norm_w_addr,     // [128] bf16
    GM_ADDR state_addr,      // [num_slots, H_v, 128, 128] fp32 (in-place update)
    GM_ADDR idx_addr,        // [B] int32
    GM_ADDR out_addr,        // [B, H_v, 128] bf16
    uint32_t B,
    uint32_t H_k,
    uint32_t H_v,
    float eps,
    uint32_t gate_sigmoid,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t total_tasks = B * H_v;
    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    if (bid >= total_tasks) return;
    uint32_t n_my = (total_tasks - bid + bnum - 1) / bnum;

    // UB layout: S[2] (128 KB) + acc16 (8 KB) + vec (5 KB) + bf[2] (2.5 KB) + misc (0.75 KB) = 144.25 KB < 192 KB
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_S0, buf_S1, buf_acc, buf_vec, buf_bf0, buf_bf1, buf_misc;
    pipe.InitBuffer(buf_S0,   FULL_S * sizeof(float));
    pipe.InitBuffer(buf_S1,   FULL_S * sizeof(float));
    pipe.InitBuffer(buf_acc,  16 * HD * sizeof(float));
    pipe.InitBuffer(buf_vec,  HD * sizeof(float) * 10);
    pipe.InitBuffer(buf_bf0,  HD * sizeof(bfloat16_t) * 5);
    pipe.InitBuffer(buf_bf1,  HD * sizeof(bfloat16_t) * 5);
    pipe.InitBuffer(buf_misc, HD * sizeof(bfloat16_t) * 3);

    LocalTensor<float> S_buf[2] = {buf_S0.Get<float>(), buf_S1.Get<float>()};
    LocalTensor<float> acc = buf_acc.Get<float>();

    LocalTensor<float> vec    = buf_vec.Get<float>();
    LocalTensor<float> q_f    = vec[0];
    LocalTensor<float> k_f    = vec[HD * 1];
    LocalTensor<float> v_f    = vec[HD * 2];
    LocalTensor<float> z_f    = vec[HD * 3];
    LocalTensor<float> nw_f   = vec[HD * 4];
    LocalTensor<float> vhat_f = vec[HD * 5];
    LocalTensor<float> o_f    = vec[HD * 6];
    LocalTensor<float> tmp128 = vec[HD * 7];
    LocalTensor<float> work_f = vec[HD * 8];
    LocalTensor<float> red_f  = vec[HD * 9];

    LocalTensor<bfloat16_t> bf_buf[2] = {buf_bf0.Get<bfloat16_t>(), buf_bf1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> misc_b = buf_misc.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> nw_b   = misc_b[0];
    LocalTensor<bfloat16_t> zero_b = misc_b[HD * 1];
    LocalTensor<bfloat16_t> sc_b   = misc_b[HD * 2];

    const uint32_t k_dim = H_k * HD;
    const uint32_t v_dim = H_v * HD;
    const uint32_t qkv_dim = 2 * k_dim + v_dim;
    const uint32_t qkvz_stride = qkv_dim + v_dim;
    const uint32_t heads_per_k = H_v / H_k;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    GlobalTensor<bfloat16_t> qkvGm, qkvzGm, baGm, dtGm, nwGm, outGm;
    GlobalTensor<float> alogGm, stGm;
    GlobalTensor<int32_t> idxGm;

    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_addr);
    qkvzGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkvz_addr);
    baGm.SetGlobalBuffer((__gm__ bfloat16_t*)ba_addr);
    alogGm.SetGlobalBuffer((__gm__ float*)a_log_addr, H_v);
    dtGm.SetGlobalBuffer((__gm__ bfloat16_t*)dt_bias_addr, H_v);
    nwGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_w_addr, HD);
    stGm.SetGlobalBuffer((__gm__ float*)state_addr);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr, B);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr);

    DataCopy(nw_b, nwGm[0], HD);
    Duplicate<float>(o_f, 0.0f, HD);
    PipeBarrier<PIPE_ALL>();
    Cast(nw_f, nw_b, RoundMode::CAST_NONE, HD);
    Cast(zero_b, o_f, RoundMode::CAST_RINT, HD);
    PipeBarrier<PIPE_ALL>();

    const event_t ev_in[2]   = {EVENT_ID0, EVENT_ID1};
    const event_t ev_out[2]  = {EVENT_ID2, EVENT_ID3};
    const event_t ev_free[2] = {EVENT_ID4, EVENT_ID5};

    uint32_t t_bi[2], t_hv[2];
    int32_t  t_slot[2];
    bool     t_valid[2];
    uint64_t t_st_off[2], t_out_off[2];

    #define GDN_LOAD_TASK(TI, BUF) do { \
        uint32_t _task = bid + (TI) * bnum; \
        uint32_t _bi = _task / H_v; \
        uint32_t _hv = _task - _bi * H_v; \
        uint32_t _hk = _hv / heads_per_k; \
        int32_t _sl = idxGm.GetValue(_bi); \
        bool _ok = (_sl >= 0 && static_cast<uint32_t>(_sl) < num_slots); \
        t_bi[BUF] = _bi; \
        t_hv[BUF] = _hv; \
        t_slot[BUF] = _sl; \
        t_valid[BUF] = _ok; \
        t_out_off[BUF] = ((uint64_t)_bi * H_v + _hv) * HD; \
        if (_ok) { \
            uint64_t _qkv_base = (uint64_t)_bi * qkv_dim; \
            uint64_t _z_off = (uint64_t)_bi * qkvz_stride + qkv_dim + (uint64_t)_hv * HD; \
            uint64_t _st_off = ((uint64_t)_sl * H_v + _hv) * FULL_S; \
            t_st_off[BUF] = _st_off; \
            DataCopy(bf_buf[BUF][0],      qkvGm[_qkv_base + (uint64_t)_hk * HD], HD); \
            DataCopy(bf_buf[BUF][HD * 1], qkvGm[_qkv_base + k_dim + (uint64_t)_hk * HD], HD); \
            DataCopy(bf_buf[BUF][HD * 2], qkvGm[_qkv_base + 2 * k_dim + (uint64_t)_hv * HD], HD); \
            DataCopy(bf_buf[BUF][HD * 3], qkvzGm[_z_off], HD); \
            DataCopy(S_buf[BUF],          stGm[_st_off], FULL_S); \
        } \
        SetFlag<HardEvent::MTE2_V>(ev_in[BUF]); \
    } while (0)

    // Prime double-buffered pipeline
    GDN_LOAD_TASK(0u, 0);
    if (n_my >= 2u) {
        GDN_LOAD_TASK(1u, 1);
    }

    float k_arr[HD];
    float q_arr[HD];

    for (uint32_t ti = 0; ti < n_my; ++ti) {
        int cur = static_cast<int>(ti & 1u);
        WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);

        if (!t_valid[cur]) {
            SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
            WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
            DataCopy(outGm[t_out_off[cur]], zero_b, HD);
            SetFlag<HardEvent::MTE3_MTE2>(ev_free[cur]);
        } else {
            uint32_t bi = t_bi[cur];
            uint32_t hv = t_hv[cur];
            LocalTensor<float> S_cur = S_buf[cur];
            LocalTensor<bfloat16_t> q_b = bf_buf[cur][0];
            LocalTensor<bfloat16_t> k_b = bf_buf[cur][HD * 1];
            LocalTensor<bfloat16_t> v_b = bf_buf[cur][HD * 2];
            LocalTensor<bfloat16_t> z_b = bf_buf[cur][HD * 3];
            LocalTensor<bfloat16_t> o_b = bf_buf[cur][HD * 4];

            // Scalar loads from small metadata tensors
            uint64_t ba_base = (uint64_t)bi * (2 * H_v);
            bfloat16_t b_raw  = baGm.GetValue(ba_base + hv);
            bfloat16_t a_raw  = baGm.GetValue(ba_base + H_v + hv);
            bfloat16_t dt_raw = dtGm.GetValue(hv);
            float alog_val    = alogGm.GetValue(hv);

            sc_b.SetValue(0, b_raw);
            sc_b.SetValue(1, a_raw);
            sc_b.SetValue(2, dt_raw);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);

            Cast(q_f, q_b, RoundMode::CAST_NONE, HD);
            Cast(k_f, k_b, RoundMode::CAST_NONE, HD);
            Cast(v_f, v_b, RoundMode::CAST_NONE, HD);
            Cast(z_f, z_b, RoundMode::CAST_NONE, HD);
            Cast(tmp128, sc_b, RoundMode::CAST_NONE, 16);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);

            float b_val  = tmp128.GetValue(0);
            float a_val  = tmp128.GetValue(1);
            float dt_val = tmp128.GetValue(2);

            // beta = sigmoid(b_val); g_exp = exp(-exp(alog_val) * softplus(a_val + dt_val))
            float x_sp = a_val + dt_val;
            red_f.SetValue(0, -b_val);
            red_f.SetValue(1, alog_val);
            red_f.SetValue(2, (x_sp > 20.0f) ? 0.0f : x_sp);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Exp(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float beta = 1.0f / (1.0f + red_f.GetValue(0));
            float exp_alog = red_f.GetValue(1);
            float sp = x_sp;
            if (x_sp <= 20.0f) {
                red_f.SetValue(3, 1.0f + red_f.GetValue(2));
                SetFlag<HardEvent::S_V>(EVENT_ID6);
                WaitFlag<HardEvent::S_V>(EVENT_ID6);
                Ln(red_f, red_f, 8);
                SetFlag<HardEvent::V_S>(EVENT_ID6);
                WaitFlag<HardEvent::V_S>(EVENT_ID6);
                sp = red_f.GetValue(3);
            }
            red_f.SetValue(0, -exp_alog * sp);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Exp(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float g_exp = red_f.GetValue(0);

            // L2 norm on q_f (with q_scale) and k_f in parallel
            Mul(tmp128, q_f, q_f, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(red_f, tmp128, work_f, HD);
            PipeBarrier<PIPE_V>();
            Mul(tmp128, k_f, k_f, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(red_f[8], tmp128, work_f, HD);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            red_f.SetValue(0, red_f.GetValue(0) + 1e-6f);
            red_f.SetValue(1, red_f.GetValue(8) + 1e-6f);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Rsqrt(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float q_inv = red_f.GetValue(0) * q_scale;
            float k_inv = red_f.GetValue(1);
            Muls(q_f, q_f, q_inv, HD);
            Muls(k_f, k_f, k_inv, HD);
            // Decay state S *= g_exp while scalar pipe waits for q_f/k_f
            Muls(S_cur, S_cur, g_exp, FULL_S);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);

            #pragma unroll 8
            for (uint32_t r = 0; r < HD; ++r) {
                k_arr[r] = k_f.GetValue(r);
                q_arr[r] = q_f.GetValue(r);
            }

            // 1. v_hat = k^T @ S (16 independent accumulators -> only 8 PIPE_V barriers!)
            Duplicate<float>(acc, 0.0f, 16 * HD);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < HD; r += 16) {
                #pragma unroll
                for (uint32_t j = 0; j < 16; ++j) {
                    Axpy<float, float>(acc[j * HD], S_cur[(r + j) * HD], k_arr[r + j], HD);
                }
                PipeBarrier<PIPE_V>();
            }
            Add(acc[0], acc[0], acc[8 * HD], 8 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[4 * HD], 4 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[2 * HD], 2 * HD); PipeBarrier<PIPE_V>();
            Add(vhat_f, acc[0], acc[HD], HD);         PipeBarrier<PIPE_V>();

            // 2. v_delta = (v - v_hat) * beta
            Sub(v_f, v_f, vhat_f, HD);
            PipeBarrier<PIPE_V>();
            Muls(v_f, v_f, beta, HD);
            PipeBarrier<PIPE_V>();

            // 3. Rank-1 update S += outer(k, v_delta) (all 128 rows disjoint -> ZERO inner barriers!)
            for (uint32_t r = 0; r < HD; ++r) {
                Axpy<float, float>(S_cur[r * HD], v_f, k_arr[r], HD);
            }
            PipeBarrier<PIPE_V>();

            // 4. o = q^T @ S (16 independent accumulators)
            Duplicate<float>(acc, 0.0f, 16 * HD);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < HD; r += 16) {
                #pragma unroll
                for (uint32_t j = 0; j < 16; ++j) {
                    Axpy<float, float>(acc[j * HD], S_cur[(r + j) * HD], q_arr[r + j], HD);
                }
                PipeBarrier<PIPE_V>();
            }
            Add(acc[0], acc[0], acc[8 * HD], 8 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[4 * HD], 4 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[2 * HD], 2 * HD); PipeBarrier<PIPE_V>();
            Add(o_f, acc[0], acc[HD], HD);            PipeBarrier<PIPE_V>();

            // 5. Gated RMSNorm
            Mul(tmp128, o_f, o_f, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(red_f, tmp128, work_f, HD);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            red_f.SetValue(0, red_f.GetValue(0) * (1.0f / 128.0f) + eps);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Rsqrt(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float o_inv = red_f.GetValue(0);
            Muls(o_f, o_f, o_inv, HD);
            PipeBarrier<PIPE_V>();
            Mul(o_f, o_f, nw_f, HD);
            Muls(tmp128, z_f, -1.0f, HD);
            PipeBarrier<PIPE_V>();
            Exp(tmp128, tmp128, HD);
            PipeBarrier<PIPE_V>();
            Adds(tmp128, tmp128, 1.0f, HD);
            PipeBarrier<PIPE_V>();
            if (gate_sigmoid) {
                Div(o_f, o_f, tmp128, HD);
            } else {
                Div(z_f, z_f, tmp128, HD);
                PipeBarrier<PIPE_V>();
                Mul(o_f, o_f, z_f, HD);
            }
            PipeBarrier<PIPE_V>();
            Cast(o_b, o_f, RoundMode::CAST_RINT, HD);

            SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
            WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
            DataCopy(stGm[t_st_off[cur]], S_cur, FULL_S);
            DataCopy(outGm[t_out_off[cur]], o_b, HD);
            SetFlag<HardEvent::MTE3_MTE2>(ev_free[cur]);
        }

        if (ti + 2u < n_my) {
            WaitFlag<HardEvent::MTE3_MTE2>(ev_free[cur]);
            GDN_LOAD_TASK(ti + 2u, cur);
        }
    }

    WaitFlag<HardEvent::MTE3_MTE2>(ev_free[(n_my - 1u) & 1u]);
    if (n_my >= 2u) {
        WaitFlag<HardEvent::MTE3_MTE2>(ev_free[(n_my - 2u) & 1u]);
    }
    #undef GDN_LOAD_TASK
    PipeBarrier<PIPE_ALL>();
}

extern "C" void acl_gdn_conv1d_update_silu_launch(
    void* x, void* state, void* weight, void* idx, void* out,
    uint32_t B, uint32_t D, uint32_t x_stride, uint32_t num_slots, uint32_t cores, void* stream
) {
    uint32_t n_tiles = (D + CONV_TILE - 1) / CONV_TILE;
    uint32_t grid = B * n_tiles;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_conv1d_update_silu_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)x, (uint8_t*)state, (uint8_t*)weight, (uint8_t*)idx, (uint8_t*)out,
        B, D, x_stride, num_slots
    );
}

extern "C" void acl_gdn_decode_mega_launch(
    void* qkv, void* qkvz, void* ba, void* a_log, void* dt_bias,
    void* norm_w, void* state, void* idx, void* out,
    uint32_t B, uint32_t H_k, uint32_t H_v, float eps, uint32_t gate_sigmoid, uint32_t num_slots, uint32_t cores, void* stream
) {
    uint32_t grid = B * H_v;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_decode_mega_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)qkv, (uint8_t*)qkvz, (uint8_t*)ba, (uint8_t*)a_log,
        (uint8_t*)dt_bias, (uint8_t*)norm_w, (uint8_t*)state, (uint8_t*)idx,
        (uint8_t*)out, B, H_k, H_v, eps, gate_sigmoid, num_slots
    );
}

'''

_GDN_HEADER = (r'''
#include <cstdint>
#include <dlfcn.h>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"

namespace jittor {
namespace {

using GdnConvDecFn = void (*)(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
using GdnDecMegaFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, void*);
using GdnChunkHMixFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);

static GdnChunkHMixFn jt_gdn_chunk_h_mix_fn() {
    static GdnChunkHMixFn fn = nullptr;
    if (fn) return fn;
    const char* so_path = std::getenv("JT_ACL_GDN_MIX_SO");
    if (!so_path || !so_path[0]) return nullptr;
    void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;
    fn = reinterpret_cast<GdnChunkHMixFn>(dlsym(h, "acl_gdn_chunk_h_mix_v3_launch"));
    return fn;
}

static const string& jt_gdn_ascendc_src() {
    static const string src =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <acl/acl.h>\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(__ASCENDC_SRC__)ASCENDC";
    return src;
}

static GdnConvDecFn jt_gdn_conv_dec_fn() {
    static GdnConvDecFn fn = reinterpret_cast<GdnConvDecFn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v5c", jt_gdn_ascendc_src(), "acl_gdn_conv1d_update_silu_launch"));
    return fn;
}
static GdnDecMegaFn jt_gdn_dec_mega_fn() {
    static GdnDecMegaFn fn = reinterpret_cast<GdnDecMegaFn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v5c", jt_gdn_ascendc_src(), "acl_gdn_decode_mega_launch"));
    return fn;
}

} // namespace
} // namespace jittor
'''.replace("__ASCENDC_SRC__", _ASCENDC_GDN_SRC))

# Note: conv_state & ssm_state are mutated in-place; pass them as inputs to jt.code
# (just like acl_serving_kernels scatter_kv does!).
_CONV_DEC_SRC = '''
    auto fn = jt_gdn_conv_dec_fn();
    CHECK(fn != nullptr) << "AscendC gdn conv1d_update_silu compile failed";
    uint32_t B = static_cast<uint32_t>(in0->shape[0]);
    uint32_t x_stride = static_cast<uint32_t>(in0->shape[1]);
    uint32_t D = static_cast<uint32_t>(out0->shape[1]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t num_slots = static_cast<uint32_t>(in1->shape[0]);
    fn(in0_p, in1_p, in2_p, in3_p, out0_p, B, D, x_stride, num_slots, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
'''

_DEC_MEGA_SRC_TMPL = '''
    auto fn = jt_gdn_dec_mega_fn();
    CHECK(fn != nullptr) << "AscendC gdn decode_mega compile failed";
    uint32_t B = static_cast<uint32_t>(in0->shape[0]);
    uint32_t H_v = static_cast<uint32_t>(out0->shape[1]);
    uint32_t H_k = {h_k}u;
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t num_slots = static_cast<uint32_t>(in6->shape[0]);
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, out0_p,
       B, H_k, H_v, {eps_lit}f, {gate_sigmoid}u, num_slots, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
'''

_CHUNK_H_MIX_SRC = """
    auto fn = jt_gdn_chunk_h_mix_fn();
    CHECK(fn != nullptr) << "AscendC MIX Cube chunk_h dlopen failed";
    uint32_t H_v = static_cast<uint32_t>(in0->shape[0]);
    uint32_t TotalNC = static_cast<uint32_t>(in0->shape[1]);
    uint32_t N = static_cast<uint32_t>(in5->shape[0]);
    uint32_t num_slots = static_cast<uint32_t>(in7->shape[0]);
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p,
       out0_p, out1_p, in7_p, in8_p, N, H_v, TotalNC, num_slots, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_MIX_WS = [None]



_GDN_CHUNK_H_MIX_SRC = '#include <cstdint>\n#include "kernel_operator.h"\n#include "acl/acl.h"\nusing namespace AscendC;\n\nstatic constexpr uint32_t HD = 128;\nstatic constexpr uint32_t CHUNK_BT = 64;\nstatic constexpr uint32_t FULL_S = HD * HD;          // 16384\nstatic constexpr uint32_t HALF_S = 64 * HD;          // 8192\nstatic constexpr uint32_t CHUNK_MAT = CHUNK_BT * HD; // 8192\nstatic constexpr uint32_t HALF_MAT = 32 * HD;        // 4096\n\n// Per-AIC workspace stride in bytes (96 KB per AIC core; 20 * 96 KB = 1.92 MB, 100% L2 resident!):\n//   0      ..  32 KB: ws_WH_f  [64, 128]  fp32\n//   32 KB  ..  96 KB: ws_dH_f  [128, 128] fp32\n// AIC reads H_bf and v_new directly from hallGm / vnewGm (eliminating 48 KiB/chunk duplicate writes!).\nstatic constexpr uint64_t WS_STRIDE_BYTES = 96ULL * 1024ULL;\nstatic constexpr uint64_t OFF_WH_F  = 0ULL;\nstatic constexpr uint64_t OFF_DH_F  = 32ULL * 1024ULL;\n\n// Helper for AIC: load 2D ND matrix [M, K] bf16 from GM into L1 NZ [K/16, M, 16]\n__aicore__ inline void aic_load_nd_to_l1_nz(\n    LocalTensor<bfloat16_t>& l1,\n    GlobalTensor<bfloat16_t>& gm,\n    uint64_t gm_off,\n    uint16_t M,\n    uint16_t K\n) {\n    Nd2NzParams p;\n    p.ndNum = 1;\n    p.nValue = M;\n    p.dValue = K;\n    p.srcNdMatrixStride = 0;\n    p.srcDValue = K;\n    p.dstNzC0Stride = M;\n    p.dstNzNStride = 1;\n    p.dstNzMatrixStride = 0;\n    DataCopy(l1, gm[gm_off], p);\n}\n\n// Helper for AIC: LoadData L1 NZ [K/16, M, 16] -> L0A [M/16, K/16, 16, 16] (row-major tile order)\n__aicore__ inline void aic_l1_to_l0a(\n    LocalTensor<bfloat16_t>& l0a,\n    LocalTensor<bfloat16_t>& l1,\n    uint32_t m_tiles,\n    uint32_t k_tiles\n) {\n    for (uint32_t mt = 0; mt < m_tiles; ++mt) {\n        LoadData2DParams ld(mt, (uint8_t)k_tiles, (uint16_t)m_tiles, 0, 0, false, 0);\n        LoadData(l0a[mt * k_tiles * 256], l1, ld);\n    }\n}\n\n// Helper for AIC: LoadData L1 NZ [N/16, K, 16] -> L0B [K/16, N/16, 16, 16] (transposed 16x16 fractals)\n__aicore__ inline void aic_l1_to_l0b(\n    LocalTensor<bfloat16_t>& l0b,\n    LocalTensor<bfloat16_t>& l1,\n    uint32_t k_tiles,\n    uint32_t n_tiles\n) {\n    for (uint32_t kt = 0; kt < k_tiles; ++kt) {\n        LoadData2DParams ld(kt, (uint8_t)n_tiles, (uint16_t)k_tiles, 0, 0, true, 0);\n        LoadData(l0b[kt * n_tiles * 256], l1, ld);\n    }\n}\n\nextern "C" __global__ __aicore__ void acl_gdn_chunk_h_mix_kernel(\n    GM_ADDR w_addr,        // [Hv, TotalNC, 64, 128] bf16\n    GM_ADDR u_addr,        // [Hv, TotalNC, 64, 128] bf16\n    GM_ADDR kdt_addr,      // [Hv, TotalNC, 64, 128] bf16\n    GM_ADDR glast_addr,    // [Hv, TotalNC, 8] fp32\n    GM_ADDR seq_cu_addr,   // [N+1] int32\n    GM_ADDR slot_addr,     // [N] int32\n    GM_ADDR init_addr,     // [N] int32\n    GM_ADDR hall_addr,     // [Hv, TotalNC, 128, 128] bf16\n    GM_ADDR vnew_addr,     // [Hv, TotalNC, 64, 128] bf16\n    GM_ADDR state_addr,    // [num_slots, Hv, 128, 128] fp32 (in-place!)\n    GM_ADDR ws_addr,       // [20 * WS_STRIDE_BYTES] uint8\n    uint32_t N,\n    uint32_t H_v,\n    uint32_t TotalNC,\n    uint32_t num_slots\n) {\n    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n    uint32_t total_tasks = N * H_v;\n\n    if ASCEND_IS_AIV {\n        TPipe pipe;\n        TBuf<TPosition::VECCALC> buf_H;\n        TBuf<TPosition::VECCALC> buf_Hbf;\n        TBuf<TPosition::VECCALC> buf_V;\n        TBuf<TPosition::VECCALC> buf_WH;\n        TBuf<TPosition::VECCALC> buf_io;\n\n        pipe.InitBuffer(buf_H,   HALF_S * sizeof(float));        // 32 KB\n        pipe.InitBuffer(buf_Hbf, HALF_S * sizeof(bfloat16_t));   // 16 KB\n        pipe.InitBuffer(buf_V,   HALF_MAT * sizeof(float));      // 16 KB\n        pipe.InitBuffer(buf_WH,  HALF_MAT * sizeof(float));      // 16 KB\n        pipe.InitBuffer(buf_io,  HALF_MAT * sizeof(bfloat16_t)); //  8 KB\n\n        LocalTensor<float> H = buf_H.Get<float>();\n        LocalTensor<bfloat16_t> Hbf = buf_Hbf.Get<bfloat16_t>();\n        LocalTensor<float> V = buf_V.Get<float>();\n        LocalTensor<float> WH = buf_WH.Get<float>();\n        LocalTensor<bfloat16_t> io = buf_io.Get<bfloat16_t>();\n\n        uint32_t v_idx = GetBlockIdx();\n        uint32_t aic_id = v_idx >> 1;\n        uint32_t sub_id = v_idx & 1;\n        uint32_t aic_num = GetBlockNum();\n\n        __gm__ uint8_t* my_ws = (__gm__ uint8_t*)ws_addr + (uint64_t)aic_id * WS_STRIDE_BYTES;\n        GlobalTensor<bfloat16_t> uGm, hallGm, vnewGm;\n        GlobalTensor<float> glastGm, stGm, wsWHGm, wsDHGm;\n        GlobalTensor<int32_t> cuGm, slotGm, initGm;\n\n        uGm.SetGlobalBuffer((__gm__ bfloat16_t*)u_addr);\n        hallGm.SetGlobalBuffer((__gm__ bfloat16_t*)hall_addr);\n        vnewGm.SetGlobalBuffer((__gm__ bfloat16_t*)vnew_addr);\n        glastGm.SetGlobalBuffer((__gm__ float*)glast_addr);\n        stGm.SetGlobalBuffer((__gm__ float*)state_addr);\n        cuGm.SetGlobalBuffer((__gm__ int32_t*)seq_cu_addr, N + 1);\n        slotGm.SetGlobalBuffer((__gm__ int32_t*)slot_addr, N);\n        initGm.SetGlobalBuffer((__gm__ int32_t*)init_addr, N);\n\n        wsWHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_WH_F));\n        wsDHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_DH_F));\n\n        uint64_t h_half_off = (uint64_t)sub_id * HALF_S;\n        uint64_t m_half_off = (uint64_t)sub_id * HALF_MAT;\n\n        for (uint32_t task = aic_id; task < total_tasks; task += aic_num) {\n            uint32_t r = task / H_v;\n            uint32_t hv = task - r * H_v;\n            int32_t c0 = cuGm.GetValue(r);\n            int32_t c1 = cuGm.GetValue(r + 1);\n            int32_t slot = slotGm.GetValue(r);\n            int32_t has_init = initGm.GetValue(r);\n            if (c1 <= c0) continue;\n\n            if (has_init && slot >= 0 && static_cast<uint32_t>(slot) < num_slots) {\n                DataCopy(H, stGm[((uint64_t)slot * H_v + hv) * FULL_S + h_half_off], HALF_S);\n            } else {\n                Duplicate<float>(H, 0.0f, HALF_S);\n            }\n            PipeBarrier<PIPE_ALL>();\n\n            for (int32_t c = c0; c < c1; ++c) {\n                uint64_t chunk_id = (uint64_t)hv * TotalNC + (uint64_t)c;\n                uint64_t mat_off = chunk_id * CHUNK_MAT + m_half_off;\n                uint64_t h_off = chunk_id * FULL_S + h_half_off;\n\n                // Step 1: Write H_bf once to h_all, signal AIC (Flag 0)\n                Cast(Hbf, H, RoundMode::CAST_RINT, HALF_S);\n                PipeBarrier<PIPE_ALL>();\n                DataCopy(hallGm[h_off], Hbf, HALF_S);\n                CrossCoreSetFlag<0x2, PIPE_MTE3>(0);\n\n                // Overlap: preload U[c] while AIC computes W @ H!\n                DataCopy(io, uGm[mat_off], HALF_MAT);\n                PipeBarrier<PIPE_ALL>();\n                Cast(V, io, RoundMode::CAST_NONE, HALF_MAT);\n\n                // Step 3: Wait for AIC WH (Flag 1), compute v_new = U - WH, write once to v_new, signal AIC (Flag 2)\n                CrossCoreWaitFlag(1);\n                DataCopy(WH, wsWHGm[m_half_off], HALF_MAT);\n                PipeBarrier<PIPE_ALL>();\n                Sub(V, V, WH, HALF_MAT);\n                PipeBarrier<PIPE_V>();\n                Cast(io, V, RoundMode::CAST_RINT, HALF_MAT);\n                PipeBarrier<PIPE_ALL>();\n                DataCopy(vnewGm[mat_off], io, HALF_MAT);\n                CrossCoreSetFlag<0x2, PIPE_MTE3>(2);\n\n                // Overlap: decay H *= decay while AIC computes K_decay^T @ v_new!\n                float decay = glastGm.GetValue(chunk_id * 8);\n                Muls(H, H, decay, HALF_S);\n                PipeBarrier<PIPE_V>();\n\n                // Step 5: Wait for AIC dH (Flag 3), H += dH\n                CrossCoreWaitFlag(3);\n                DataCopy(WH, wsDHGm[h_half_off], HALF_MAT);\n                PipeBarrier<PIPE_ALL>();\n                Add(H[0], H[0], WH, HALF_MAT);\n                PipeBarrier<PIPE_ALL>();\n                DataCopy(WH, wsDHGm[h_half_off + HALF_MAT], HALF_MAT);\n                PipeBarrier<PIPE_ALL>();\n                Add(H[HALF_MAT], H[HALF_MAT], WH, HALF_MAT);\n                PipeBarrier<PIPE_ALL>();\n            }\n\n            if (slot >= 0 && static_cast<uint32_t>(slot) < num_slots) {\n                DataCopy(stGm[((uint64_t)slot * H_v + hv) * FULL_S + h_half_off], H, HALF_S);\n                PipeBarrier<PIPE_ALL>();\n            }\n        }\n    }\n\n    if ASCEND_IS_AIC {\n        TPipe pipe;\n        TQue<QuePosition::A1, 1> qA1;\n        TQue<QuePosition::B1, 1> qB1;\n        TQue<QuePosition::A2, 1> qA2;\n        TQue<QuePosition::B2, 1> qB2;\n        TQue<QuePosition::CO1, 1> qCO1;\n\n        pipe.InitBuffer(qA1, 1, CHUNK_MAT * sizeof(bfloat16_t)); // 16 KB\n        pipe.InitBuffer(qB1, 1, FULL_S * sizeof(bfloat16_t));    // 32 KB\n        pipe.InitBuffer(qA2, 1, CHUNK_MAT * sizeof(bfloat16_t)); // 16 KB\n        pipe.InitBuffer(qB2, 1, FULL_S * sizeof(bfloat16_t));    // 32 KB\n        pipe.InitBuffer(qCO1, 1, FULL_S * sizeof(float));        // 64 KB\n\n        uint32_t aic_id = GetBlockIdx();\n        uint32_t aic_num = GetBlockNum();\n        __gm__ uint8_t* my_ws = (__gm__ uint8_t*)ws_addr + (uint64_t)aic_id * WS_STRIDE_BYTES;\n\n        GlobalTensor<bfloat16_t> wGm, kdtGm, hallGm, vnewGm;\n        GlobalTensor<float> wsWHGm, wsDHGm;\n        GlobalTensor<int32_t> cuGm;\n\n        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_addr);\n        kdtGm.SetGlobalBuffer((__gm__ bfloat16_t*)kdt_addr);\n        hallGm.SetGlobalBuffer((__gm__ bfloat16_t*)hall_addr);\n        vnewGm.SetGlobalBuffer((__gm__ bfloat16_t*)vnew_addr);\n        cuGm.SetGlobalBuffer((__gm__ int32_t*)seq_cu_addr, N + 1);\n\n        wsWHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_WH_F));\n        wsDHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_DH_F));\n\n        for (uint32_t task = aic_id; task < total_tasks; task += aic_num) {\n            uint32_t r = task / H_v;\n            uint32_t hv = task - r * H_v;\n            int32_t c0 = cuGm.GetValue(r);\n            int32_t c1 = cuGm.GetValue(r + 1);\n            if (c1 <= c0) continue;\n\n            for (int32_t c = c0; c < c1; ++c) {\n                uint64_t chunk_id = (uint64_t)hv * TotalNC + (uint64_t)c;\n                uint64_t mat_off = chunk_id * CHUNK_MAT;\n                uint64_t h_full_off = chunk_id * FULL_S;\n\n                // Step 2: WH [64, 128] = W [64, 128] @ H_bf [128, 128]\n                LocalTensor<bfloat16_t> l1a = qA1.AllocTensor<bfloat16_t>();\n                aic_load_nd_to_l1_nz(l1a, wGm, mat_off, CHUNK_BT, HD);\n                qA1.EnQue(l1a);\n\n                CrossCoreWaitFlag(0);\n                LocalTensor<bfloat16_t> l1b = qB1.AllocTensor<bfloat16_t>();\n                aic_load_nd_to_l1_nz(l1b, hallGm, h_full_off, HD, HD);\n                qB1.EnQue(l1b);\n\n                l1a = qA1.DeQue<bfloat16_t>();\n                l1b = qB1.DeQue<bfloat16_t>();\n                LocalTensor<bfloat16_t> l0a = qA2.AllocTensor<bfloat16_t>();\n                LocalTensor<bfloat16_t> l0b = qB2.AllocTensor<bfloat16_t>();\n                aic_l1_to_l0a(l0a, l1a, CHUNK_BT / 16, HD / 16); // 4 x 8\n                aic_l1_to_l0b(l0b, l1b, HD / 16, HD / 16);       // 8 x 8\n                qA2.EnQue(l0a); qB2.EnQue(l0b);\n                qA1.FreeTensor(l1a); qB1.FreeTensor(l1b);\n\n                l0a = qA2.DeQue<bfloat16_t>();\n                l0b = qB2.DeQue<bfloat16_t>();\n                LocalTensor<float> l0c = qCO1.AllocTensor<float>();\n                MmadParams mm1;\n                mm1.m = CHUNK_BT; mm1.n = HD; mm1.k = HD; mm1.cmatrixInitVal = true;\n                Mmad(l0c, l0a, l0b, mm1);\n                qCO1.EnQue(l0c);\n                qA2.FreeTensor(l0a); qB2.FreeTensor(l0b);\n\n                l0c = qCO1.DeQue<float>();\n                FixpipeParamsV220 fp1; fp1.nSize = HD; fp1.mSize = CHUNK_BT; fp1.srcStride = CHUNK_BT; fp1.dstStride = HD; fp1.ndNum = 1; fp1.srcNdStride = 0; fp1.dstNdStride = 0; fp1.quantPre = QuantMode_t::NoQuant;\n                Fixpipe(wsWHGm[0], l0c, fp1);\n                qCO1.FreeTensor(l0c);\n                CrossCoreSetFlag<0x2, PIPE_FIX>(1);\n\n                // Step 4: dH [128, 128] = K_decay^T [128, 64] @ v_new [64, 128]\n                LocalTensor<bfloat16_t> l1a2 = qA1.AllocTensor<bfloat16_t>();\n                aic_load_nd_to_l1_nz(l1a2, kdtGm, mat_off, CHUNK_BT, HD);\n                qA1.EnQue(l1a2);\n\n                CrossCoreWaitFlag(2);\n                LocalTensor<bfloat16_t> l1b2 = qB1.AllocTensor<bfloat16_t>();\n                aic_load_nd_to_l1_nz(l1b2, vnewGm, mat_off, CHUNK_BT, HD);\n                qB1.EnQue(l1b2);\n\n                l1a2 = qA1.DeQue<bfloat16_t>();\n                l1b2 = qB1.DeQue<bfloat16_t>();\n                LocalTensor<bfloat16_t> l0a2 = qA2.AllocTensor<bfloat16_t>();\n                LocalTensor<bfloat16_t> l0b2 = qB2.AllocTensor<bfloat16_t>();\n                LoadData(l0a2, l1a2, LoadData2DParams(0, (uint8_t)((HD / 16) * (CHUNK_BT / 16)), 1, 0, 0, true, 0));\n                aic_l1_to_l0b(l0b2, l1b2, CHUNK_BT / 16, HD / 16); // 4 x 8\n                qA2.EnQue(l0a2); qB2.EnQue(l0b2);\n                qA1.FreeTensor(l1a2); qB1.FreeTensor(l1b2);\n\n                l0a2 = qA2.DeQue<bfloat16_t>();\n                l0b2 = qB2.DeQue<bfloat16_t>();\n                LocalTensor<float> l0c2 = qCO1.AllocTensor<float>();\n                MmadParams mm2;\n                mm2.m = HD; mm2.n = HD; mm2.k = CHUNK_BT; mm2.cmatrixInitVal = true;\n                Mmad(l0c2, l0a2, l0b2, mm2);\n                qCO1.EnQue(l0c2);\n                qA2.FreeTensor(l0a2); qB2.FreeTensor(l0b2);\n\n                l0c2 = qCO1.DeQue<float>();\n                FixpipeParamsV220 fp2; fp2.nSize = HD; fp2.mSize = HD; fp2.srcStride = HD; fp2.dstStride = HD; fp2.ndNum = 1; fp2.srcNdStride = 0; fp2.dstNdStride = 0; fp2.quantPre = QuantMode_t::NoQuant;\n                Fixpipe(wsDHGm[0], l0c2, fp2);\n                qCO1.FreeTensor(l0c2);\n                CrossCoreSetFlag<0x2, PIPE_FIX>(3);\n            }\n        }\n    }\n}\n\nextern "C" void acl_gdn_chunk_h_mix_v3_launch(\n    void* w, void* u, void* kdt, void* glast, void* seq_cu, void* slot, void* init,\n    void* hall, void* vnew, void* state, void* ws,\n    uint32_t N, uint32_t H_v, uint32_t TotalNC, uint32_t num_slots, void* stream\n) {\n    uint32_t grid = N * H_v;\n    if (grid > 20) grid = 20;\n    if (grid == 0) return;\n    acl_gdn_chunk_h_mix_kernel<<<grid, nullptr, stream>>>(\n        (uint8_t*)w, (uint8_t*)u, (uint8_t*)kdt, (uint8_t*)glast,\n        (uint8_t*)seq_cu, (uint8_t*)slot, (uint8_t*)init,\n        (uint8_t*)hall, (uint8_t*)vnew, (uint8_t*)state, (uint8_t*)ws,\n        N, H_v, TotalNC, num_slots\n    );\n}\n'
_GDN_MIX_SO_RESOLVED = None


def _ensure_gdn_chunk_h_mix_so() -> str | None:
    """Auto-compile the embedded Ascend C MIX GDN chunk-h kernel once into ~/.cache/jittor."""
    global _GDN_MIX_SO_RESOLVED
    if _GDN_MIX_SO_RESOLVED is not None:
        return _GDN_MIX_SO_RESOLVED or None
    def _verify_so(path: str) -> bool:
        try:
            import ctypes
            lib = ctypes.CDLL(path)
            return getattr(lib, "acl_gdn_chunk_h_mix_v3_launch", None) is not None
        except OSError:
            return False

    preset = os.environ.get("JT_ACL_GDN_MIX_SO", "").strip()
    if preset and os.path.isfile(preset) and _verify_so(preset):
        _GDN_MIX_SO_RESOLVED = preset
        return preset
    import fcntl, hashlib, platform, subprocess
    soc_arch = os.environ.get("JT_ACL_AICORE_ARCH", "dav-c220")
    asc_home = (
        os.environ.get("ASCEND_TOOLKIT_HOME")
        or os.environ.get("ASCEND_HOME_PATH")
        or "/usr/local/Ascend/ascend-toolkit/latest"
    )
    key_material = f"{_GDN_CHUNK_H_MIX_SRC}|{platform.machine()}|{soc_arch}|{os.path.realpath(asc_home)}"
    h = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "jittor", "acl_mix_kernels")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"libgdn_chunk_h_mix_v3_{h}.so")
    if os.path.isfile(so_path) and _verify_so(so_path):
        os.environ["JT_ACL_GDN_MIX_SO"] = so_path
        _GDN_MIX_SO_RESOLVED = so_path
        return so_path
    bisheng = os.path.join(asc_home, "bin", "bisheng")
    if not os.access(bisheng, os.X_OK):
        _GDN_MIX_SO_RESOLVED = ""
        return None
    arch_dir = "aarch64-linux" if platform.machine().startswith("aarch64") else "x86_64-linux"
    devkit = os.path.join(asc_home, arch_dir)
    if not os.path.isdir(devkit):
        alt = "x86_64-linux" if arch_dir == "aarch64-linux" else "aarch64-linux"
        devkit = os.path.join(asc_home, alt)
    if not os.path.isdir(devkit):
        _GDN_MIX_SO_RESOLVED = ""
        return None
    # Pick highest /usr/include/c++/<ver> with type_traits (mirrors acl_fused_ascendc.cc)
    cxx_incs = []
    cxx_root = "/usr/include/c++"
    if os.path.isdir(cxx_root):
        best_v, best_name = (-1, -1), None
        for nm in os.listdir(cxx_root):
            if os.path.isfile(os.path.join(cxx_root, nm, "type_traits")):
                parts = nm.split(".")
                try:
                    ver = (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
                except ValueError:
                    ver = (0, 0)
                if ver > best_v:
                    best_v, best_name = ver, nm
        if best_name:
            cxx_incs.append(f"-I{cxx_root}/{best_name}")
            cxx_incs.append(f"-I{cxx_root}/{best_name}/backward")
            for triple in ("aarch64-linux-gnu", "x86_64-linux-gnu"):
                tdir = f"/usr/include/{triple}/c++/{best_name}"
                if os.path.isfile(os.path.join(tdir, "bits", "c++config.h")):
                    cxx_incs.append(f"-I{tdir}")
    lock_path = so_path + ".lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if os.path.isfile(so_path) and _verify_so(so_path):
            os.environ["JT_ACL_GDN_MIX_SO"] = so_path
            _GDN_MIX_SO_RESOLVED = so_path
            return so_path
        src_path = os.path.join(cache_dir, f"gdn_chunk_h_mix_v3_{h}.cc")
        tmp_so = so_path + f".tmp.{os.getpid()}"
        with open(src_path, "w") as sf:
            sf.write(_GDN_CHUNK_H_MIX_SRC)
        cmd = [
            bisheng, "-xcce", "-O2", "-std=c++17", f"--cce-aicore-arch={soc_arch}",
            "-fPIC", "-shared", "-w",
            *cxx_incs,
            f"-I{devkit}/tikcpp/tikcfw",
            f"-I{devkit}/tikcpp/tikcfw/interface",
            f"-I{devkit}/tikcpp/tikcfw/impl",
            f"-I{devkit}/asc",
            f"-I{devkit}/asc/include",
            f"-I{asc_home}/include",
            src_path,
            f"-L{asc_home}/lib64", "-lascendcl", "-lruntime",
            "-o", tmp_so,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and os.path.isfile(tmp_so) and _verify_so(tmp_so):
            os.replace(tmp_so, so_path)
            os.environ["JT_ACL_GDN_MIX_SO"] = so_path
            _GDN_MIX_SO_RESOLVED = so_path
            return so_path
        if os.path.exists(tmp_so):
            try:
                os.unlink(tmp_so)
            except OSError:
                pass
        _GDN_MIX_SO_RESOLVED = ""
        return None


def _get_mix_ws():
    if _ensure_gdn_chunk_h_mix_so() is None:
        return None
    if _MIX_WS[0] is None:
        ws = jt.empty((20 * 96 * 1024,), dtype="uint8")
        jt.sync([ws])
        _MIX_WS[0] = ws
    return _MIX_WS[0]


class _GdnPrefillPlan(tuple):
    """10-tuple prefill plan carrying host-side max_slot to avoid per-layer D2H syncs."""

    def __new__(cls, items, max_slot: int):
        obj = super().__new__(cls, items)
        obj.max_slot = int(max_slot)
        return obj


def _check_gdn_prefill_max_slot(max_slot: int, conv_state, ssm_state):
    limits = []
    if conv_state is not None:
        limits.append(int(conv_state.shape[0]))
    if ssm_state is not None:
        limits.append(int(ssm_state.shape[0]))
    if not limits:
        return
    max_slots = min(limits)
    if int(max_slot) >= max_slots:
        raise IndexError(
            f"GDN prefill state slot {int(max_slot)} out of bounds for pool size {max_slots}"
        )


def _check_gdn_prefill_slots(state_idx_list, conv_state, ssm_state):
    limits = []
    if conv_state is not None:
        limits.append(int(conv_state.shape[0]))
    if ssm_state is not None:
        limits.append(int(ssm_state.shape[0]))
    if not limits:
        return
    max_slots = min(limits)
    for slot in state_idx_list:
        s = int(slot)
        if s >= max_slots:
            raise IndexError(
                f"GDN prefill state slot {s} out of bounds for pool size {max_slots}"
            )


def _chunk_h_jittor_fallback(
    W_m: jt.Var,
    U_m: jt.Var,
    k_decay_bt_hd: jt.Var,
    g_exp_last_pad: jt.Var,
    seq_chunk_cu,
    state_idx_list,
    has_init_list,
    ssm_state: jt.Var,
):
    """Pure Jittor Cube recurrence fallback matching acl_gdn_chunk_h_mix_kernel exactly."""
    _check_gdn_prefill_slots(state_idx_list, None, ssm_state)
    Hv, TotalNC, BT, HD = [int(d) for d in W_m.shape]
    kd_t = k_decay_bt_hd.reshape((Hv, TotalNC, BT, HD)).transpose(-2, -1).contiguous()
    gl_all = g_exp_last_pad.reshape((Hv, TotalNC, -1))[:, :, 0]
    h_chunks = [None] * TotalNC
    v_chunks = [None] * TotalNC
    for r in range(len(state_idx_list)):
        slot = int(state_idx_list[r])
        c0, c1 = int(seq_chunk_cu[r]), int(seq_chunk_cu[r + 1])
        if c0 >= c1:
            continue
        if int(has_init_list[r]) != 0 and slot >= 0:
            H_cur = ssm_state[slot].float32().contiguous()
        else:
            H_cur = jt.zeros((Hv, HD, HD), dtype="float32")
        for c in range(c0, c1):
            H_bf = H_cur.bfloat16()
            h_chunks[c] = H_bf
            v_c = (U_m[:, c].float32() - jt.matmul(W_m[:, c], H_bf).float32()).bfloat16()
            v_chunks[c] = v_c
            gl = gl_all[:, c].reshape((Hv, 1, 1))
            H_cur = H_cur * gl + jt.matmul(kd_t[:, c], v_c).float32()
        if slot >= 0:
            ssm_state[slot] = H_cur
    h_all = jt.stack(h_chunks, dim=1)
    v_new = jt.stack(v_chunks, dim=1)
    return h_all, v_new

_DEC_MEGA_CACHE = {}
def gdn_decode_fused(
    mixed_qkvz: jt.Var,
    ba: jt.Var,
    conv_state: jt.Var,
    conv_w_4d: jt.Var,
    a_log: jt.Var,
    dt_bias: jt.Var,
    norm_w: jt.Var,
    ssm_state: jt.Var,
    state_idx: jt.Var,
    num_k_heads: int,
    num_v_heads: int,
    eps: float = 1e-6,
    gate_sigmoid: int = 0,
) -> jt.Var:
    """2-kernel fused GDN decode: conv1d_update_silu + gdn_decode_mega (ACLGraph-capturable!)."""
    B = int(mixed_qkvz.shape[0])
    qkv_dim = (2 * num_k_heads + num_v_heads) * 128
    qkv_silu = jt.code(
        (B, qkv_dim),
        "bfloat16",
        [mixed_qkvz, conv_state, conv_w_4d, state_idx],
        cuda_header=_GDN_HEADER,
        cuda_src=_CONV_DEC_SRC,
        backend="acl",
    )
    gs = 1 if gate_sigmoid else 0
    key = (int(num_k_heads), float(eps), gs)
    src = _DEC_MEGA_CACHE.get(key)
    if src is None:
        src = _DEC_MEGA_SRC_TMPL.format(h_k=int(num_k_heads), eps_lit=f"{float(eps):.9g}", gate_sigmoid=gs)
        _DEC_MEGA_CACHE[key] = src
    out = jt.code(
        (B, int(num_v_heads), 128),
        "bfloat16",
        [qkv_silu, mixed_qkvz, ba, a_log, dt_bias, norm_w, ssm_state, state_idx],
        cuda_header=_GDN_HEADER,
        cuda_src=src,
        backend="acl",
    )
    return out


_ASCENDC_GDN_V2_SRC = r"""
using namespace AscendC;

__aicore__ inline float bf16_to_f32(bfloat16_t v) {
    uint16_t bits = *reinterpret_cast<uint16_t*>(&v);
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return *reinterpret_cast<float*>(&u);
}

constexpr uint32_t C_TW = 16;    // tokens per conv1d chunk
constexpr uint32_t C_CW = 512;   // channels per conv1d tile
constexpr uint32_t FP_BT = 64;
constexpr uint32_t FP_HD = 128;
constexpr uint32_t FP_ELEM = FP_BT * FP_HD;  // 8192

// 1a. 2D-parallel tiled causal_conv1d_prefill + SiLU (read-only conv_state, 40-core saturated!)
extern "C" __global__ __aicore__ void acl_gdn_conv1d_prefill_v2_kernel(
    GM_ADDR x_addr,         // [T, x_stride] bf16
    GM_ADDR st_addr,        // [num_slots, 3, D] bf16 (read-only here!)
    GM_ADDR w_addr,         // [4, D] bf16
    GM_ADDR cu_addr,        // [N+1] int32
    GM_ADDR idx_addr,       // [N] int32
    GM_ADDR init_addr,      // [N] int32
    GM_ADDR cseq_addr,      // [num_tchunks] int32 (seq id)
    GM_ADDR cpos_addr,      // [num_tchunks] int32 (token offset within total T)
    GM_ADDR clen_addr,      // [num_tchunks] int32 (1..16 valid tokens)
    GM_ADDR out_addr,       // [T, D] bf16
    uint32_t num_tchunks,
    uint32_t D,
    uint32_t x_stride,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: xwin [19*512 bf16 = 19KB], w [4*512 fp32 = 8KB], acc [16*512 fp32 = 32KB],
    //     tmp [16*512 fp32 = 32KB], ob [16*512 bf16 = 16KB], wb [4*512 bf16 = 4KB] -> total 111 KB
    TBuf<TPosition::VECCALC> b_xw, b_wb, b_wf, b_acc, b_tmp, b_ob;
    pipe.InitBuffer(b_xw,  (C_TW + 3) * C_CW * sizeof(bfloat16_t));
    pipe.InitBuffer(b_wb,  4 * C_CW * sizeof(bfloat16_t));
    pipe.InitBuffer(b_wf,  4 * C_CW * sizeof(float));
    pipe.InitBuffer(b_acc, C_TW * C_CW * sizeof(float));
    pipe.InitBuffer(b_tmp, C_TW * C_CW * sizeof(float));
    pipe.InitBuffer(b_ob,  C_TW * C_CW * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> xw  = b_xw.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> wb  = b_wb.Get<bfloat16_t>();
    LocalTensor<float>      wf  = b_wf.Get<float>();
    LocalTensor<float>      acc = b_acc.Get<float>();
    LocalTensor<float>      tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> ob  = b_ob.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> xGm, stGm, wGm, oGm;
    GlobalTensor<int32_t> cuGm, idxGm, initGm, cseqGm, cposGm, clenGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
    stGm.SetGlobalBuffer((__gm__ bfloat16_t*)st_addr);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_addr);
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr);
    cuGm.SetGlobalBuffer((__gm__ int32_t*)cu_addr);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr);
    initGm.SetGlobalBuffer((__gm__ int32_t*)init_addr);
    cseqGm.SetGlobalBuffer((__gm__ int32_t*)cseq_addr);
    cposGm.SetGlobalBuffer((__gm__ int32_t*)cpos_addr);
    clenGm.SetGlobalBuffer((__gm__ int32_t*)clen_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t n_ctiles = (D + C_CW - 1) / C_CW;
    uint32_t total_tasks = num_tchunks * n_ctiles;

    int32_t cached_ct = -1;
    for (uint32_t task = bid; task < total_tasks; task += bnum) {
        // Group tasks by ct so weights stay hot in UB!
        uint32_t ct = task / num_tchunks;
        uint32_t tc = task % num_tchunks;
        uint32_t c_off = ct * C_CW;
        uint32_t clen_c = (D - c_off < C_CW) ? (D - c_off) : C_CW;
        uint32_t cpad = (clen_c + 15) & ~15u;

        if ((int32_t)ct != cached_ct) {
            for (int k = 0; k < 4; ++k) {
                DataCopy(wb[k * C_CW], wGm[(uint64_t)k * D + c_off], cpad);
            }
            PipeBarrier<PIPE_ALL>();
            for (int k = 0; k < 4; ++k) {
                Cast(wf[k * C_CW], wb[k * C_CW], RoundMode::CAST_NONE, cpad);
            }
            PipeBarrier<PIPE_V>();
            cached_ct = (int32_t)ct;
        }

        int32_t seq_id = cseqGm.GetValue(tc);
        int32_t t0     = cposGm.GetValue(tc);
        int32_t tlen   = clenGm.GetValue(tc);
        int32_t seq_s  = cuGm.GetValue(seq_id);
        int32_t slot   = idxGm.GetValue(seq_id);
        int32_t has_i  = initGm.GetValue(seq_id);

        bool valid_slot = (slot >= 0 && static_cast<uint32_t>(slot) < num_slots);
        // Load 3 history tokens + tlen current tokens into xw[0 .. 3+tlen-1]
        // Zero history slots first if needed
        bool need_zero_hist = (t0 - seq_s < 3) && !(has_i != 0 && valid_slot);
        if (need_zero_hist) {
            Duplicate<int16_t>(xw.ReinterpretCast<int16_t>(), (int16_t)0, 3 * C_CW);
            PipeBarrier<PIPE_ALL>();
        }
        for (int32_t j = 0; j < 3; ++j) {
            int32_t pos = t0 - 3 + j;
            if (pos >= seq_s) {
                DataCopy(xw[j * C_CW], xGm[(uint64_t)pos * x_stride + c_off], cpad);
            } else if (has_i != 0 && valid_slot) {
                int32_t h_idx = 3 + (pos - seq_s); // 0, 1, or 2
                uint64_t soff = (uint64_t)slot * 3 * D + (uint64_t)h_idx * D + c_off;
                DataCopy(xw[j * C_CW], stGm[soff], cpad);
            }
        }
        for (int32_t i = 0; i < tlen; ++i) {
            DataCopy(xw[(3 + i) * C_CW], xGm[(uint64_t)(t0 + i) * x_stride + c_off], cpad);
        }
        PipeBarrier<PIPE_ALL>();

        uint32_t n_el = (uint32_t)tlen * C_CW;
        // Tap 0: xw[0..tlen-1] * wf[0]
        Cast(acc, xw[0], RoundMode::CAST_NONE, n_el);
        PipeBarrier<PIPE_V>();
        for (int32_t i = 0; i < tlen; ++i) {
            Mul(acc[i * C_CW], acc[i * C_CW], wf[0], cpad);
        }
        // Taps 1, 2, 3
        for (int tap = 1; tap < 4; ++tap) {
            Cast(tmp, xw[tap * C_CW], RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < tlen; ++i) {
                Mul(tmp[i * C_CW], tmp[i * C_CW], wf[tap * C_CW], cpad);
            }
            PipeBarrier<PIPE_V>();
            Add(acc, acc, tmp, n_el);
            PipeBarrier<PIPE_V>();
        }

        // Batched SiLU on ALL tlen * C_CW elements at once!
        Muls(tmp, acc, -1.0f, n_el);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, n_el);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, n_el);
        PipeBarrier<PIPE_V>();
        Div(acc, acc, tmp, n_el);
        PipeBarrier<PIPE_V>();
        Cast(ob, acc, RoundMode::CAST_RINT, n_el);
        PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < tlen; ++i) {
            DataCopy(oGm[(uint64_t)(t0 + i) * D + c_off], ob[i * C_CW], cpad);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// 1b. Race-free conv_state tail saver (runs right after conv1d_prefill_v2 on same stream!)
extern "C" __global__ __aicore__ void acl_gdn_conv1d_save_state_kernel(
    GM_ADDR x_addr,
    GM_ADDR st_addr,
    GM_ADDR cu_addr,
    GM_ADDR idx_addr,
    GM_ADDR init_addr,
    uint32_t N,
    uint32_t D,
    uint32_t x_stride,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_s;
    pipe.InitBuffer(b_s, 3 * C_CW * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> sb = b_s.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> xGm, stGm;
    GlobalTensor<int32_t> cuGm, idxGm, initGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
    stGm.SetGlobalBuffer((__gm__ bfloat16_t*)st_addr);
    cuGm.SetGlobalBuffer((__gm__ int32_t*)cu_addr);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr);
    initGm.SetGlobalBuffer((__gm__ int32_t*)init_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t n_ctiles = (D + C_CW - 1) / C_CW;
    uint32_t total = N * n_ctiles;

    for (uint32_t task = bid; task < total; task += bnum) {
        uint32_t r  = task / n_ctiles;
        uint32_t ct = task % n_ctiles;
        int32_t slot = idxGm.GetValue(r);
        if (slot < 0 || static_cast<uint32_t>(slot) >= num_slots) continue;
        int32_t s0 = cuGm.GetValue(r);
        int32_t s1 = cuGm.GetValue(r + 1);
        int32_t L = s1 - s0;
        int32_t has_i = initGm.GetValue(r);
        uint32_t c_off = ct * C_CW;
        uint32_t clen_c = (D - c_off < C_CW) ? (D - c_off) : C_CW;
        uint32_t cpad = (clen_c + 15) & ~15u;

        Duplicate<int16_t>(sb.ReinterpretCast<int16_t>(), (int16_t)0, 3 * C_CW);
        PipeBarrier<PIPE_ALL>();
        for (int32_t j = 0; j < 3; ++j) {
            int32_t pos = s1 - 3 + j;
            if (pos >= s0) {
                DataCopy(sb[j * C_CW], xGm[(uint64_t)pos * x_stride + c_off], cpad);
            } else if (has_i != 0) {
                int32_t old_j = 3 + (pos - s0);
                uint64_t soff = (uint64_t)slot * 3 * D + (uint64_t)old_j * D + c_off;
                DataCopy(sb[j * C_CW], stGm[soff], cpad);
            }
        }
        PipeBarrier<PIPE_ALL>();
        uint64_t dst = (uint64_t)slot * 3 * D + c_off;
        for (int32_t j = 0; j < 3; ++j) {
            DataCopy(stGm[dst + (uint64_t)j * D], sb[j * C_CW], cpad);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// 2. Fast Prefill Prep V5: 100% Brcb + BinaryRepeatParams vectorized + single dec_i output (saves 32 MB/layer!)
extern "C" __global__ __aicore__ void acl_gdn_prefill_prep_v2_kernel(
    GM_ADDR qkv_addr,
    GM_ADDR ba_addr,
    GM_ADDR alog_addr,
    GM_ADDR dtb_addr,
    GM_ADDR cstart_addr,
    GM_ADDR clen_addr,
    GM_ADDR q_bf_addr,
    GM_ADDR q_g_bf_addr,
    GM_ADDR k_bf_addr,
    GM_ADDR k_beta_bf_addr,
    GM_ADDR k_w_in_addr,
    GM_ADDR v_u_in_addr,
    GM_ADDR k_decay_addr,
    GM_ADDR g_exp_last_addr,
    GM_ADDR dec_i_addr,
    uint32_t H_k,
    uint32_t H_v,
    uint32_t TotalNC
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: xb(16KB) + xf(32KB) + tf(32KB) + ob(16KB) + vec(6KB) + mi(16KB) = 118 KB
    TBuf<TPosition::VECCALC> buf_xb, buf_xf, buf_tf, buf_ob, buf_vec, buf_mi;
    pipe.InitBuffer(buf_xb,  FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_xf,  FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_tf,  FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_ob,  FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_vec, 1536 * sizeof(float));
    pipe.InitBuffer(buf_mi,  FP_BT * FP_BT * sizeof(float));

    LocalTensor<bfloat16_t> xb = buf_xb.Get<bfloat16_t>();
    LocalTensor<float> xf = buf_xf.Get<float>();
    LocalTensor<float> tf = buf_tf.Get<float>();
    LocalTensor<bfloat16_t> ob = buf_ob.Get<bfloat16_t>();
    LocalTensor<float> vbuf = buf_vec.Get<float>();
    LocalTensor<float> mi = buf_mi.Get<float>();

    LocalTensor<float> beta_v  = vbuf[0];    // [64]
    LocalTensor<float> gcum_v  = vbuf[64];   // [64]
    LocalTensor<float> gexp_v  = vbuf[128];  // [64]
    LocalTensor<float> neg_gc  = vbuf[192];  // [64]
    LocalTensor<float> bwg_v   = vbuf[256];  // [64]
    LocalTensor<float> gl_exp  = vbuf[320];  // [64]
    LocalTensor<float> row_s   = vbuf[384];  // [64]
    LocalTensor<float> gdiff_v = vbuf[448];  // [64]
    LocalTensor<float> ones_v  = vbuf[512];  // [128]
    LocalTensor<float> row_bc  = vbuf[640];  // [512] = 64 blocks of 8 floats for Brcb!

    // Pre-build 64x64 inclusive lower-triangular mask ONCE per core!
    Duplicate<float>(mi, 0.0f, FP_BT * FP_BT);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < (int)FP_BT; ++i) {
        for (int j = 0; j <= i; ++j) {
            mi.SetValue(i * FP_BT + j, 1.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> qkvGm, baGm, dtbGm;
    GlobalTensor<bfloat16_t> qBfGm, qgBfGm, kBfGm, kbBfGm, kwGm, vuGm, kdGm;
    GlobalTensor<float> alogGm, gelGm, diGm;
    GlobalTensor<int32_t> csGm, clGm;

    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_addr);
    baGm.SetGlobalBuffer((__gm__ bfloat16_t*)ba_addr);
    alogGm.SetGlobalBuffer((__gm__ float*)alog_addr);
    dtbGm.SetGlobalBuffer((__gm__ bfloat16_t*)dtb_addr);
    csGm.SetGlobalBuffer((__gm__ int32_t*)cstart_addr);
    clGm.SetGlobalBuffer((__gm__ int32_t*)clen_addr);

    qBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_bf_addr);
    qgBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_g_bf_addr);
    kBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_bf_addr);
    kbBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_beta_bf_addr);
    kwGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_w_in_addr);
    vuGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_u_in_addr);
    kdGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_decay_addr);
    gelGm.SetGlobalBuffer((__gm__ float*)g_exp_last_addr);
    diGm.SetGlobalBuffer((__gm__ float*)dec_i_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t total = H_v * TotalNC;
    uint32_t rep = H_v / H_k;
    uint32_t k_dim = H_k * FP_HD;
    uint32_t qkv_dim = (2 * H_k + H_v) * FP_HD;
    uint32_t ba_stride = 2 * H_v;
    const float q_scale = 0.08838834764831845f;

    float neg_exp_a_tbl[64];
    float dtb_tbl[64];
    uint32_t hv_pre = (H_v <= 64) ? H_v : 64;
    if (hv_pre > 0) {
        Duplicate<float>(row_s, 0.0f, 64);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t h = 0; h < hv_pre; ++h) {
            row_s.SetValue(h, alogGm.GetValue(h));
            dtb_tbl[h] = bf16_to_f32(dtbGm.GetValue(h));
        }
        PipeBarrier<PIPE_ALL>();
        Exp(row_s, row_s, 64);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t h = 0; h < hv_pre; ++h) {
            neg_exp_a_tbl[h] = -row_s.GetValue(h);
        }
    }

    uint16_t qkv_src_stride = (uint16_t)((qkv_dim - FP_HD) >> 4);
    bool can_batch_ba = ((ba_stride & 15) == 0) && (FP_BT * ba_stride <= FP_ELEM);

    BrcbRepeatParams brcb_p;
    brcb_p.dstBlkStride = 1;
    brcb_p.dstRepStride = 8;

    BinaryRepeatParams row_scale_p;
    row_scale_p.dstBlkStride = 1;
    row_scale_p.src0BlkStride = 1;
    row_scale_p.src1BlkStride = 0;
    row_scale_p.dstRepStride = 16;
    row_scale_p.src0RepStride = 16;
    row_scale_p.src1RepStride = 1;

    BinaryRepeatParams half_add_p;
    half_add_p.dstBlkStride = 1;
    half_add_p.src0BlkStride = 1;
    half_add_p.src1BlkStride = 1;
    half_add_p.dstRepStride = 16;
    half_add_p.src0RepStride = 16;
    half_add_p.src1RepStride = 16;

    BinaryRepeatParams decay_add_p;
    decay_add_p.dstBlkStride = 1;
    decay_add_p.src0BlkStride = 1;
    decay_add_p.src1BlkStride = 0;
    decay_add_p.dstRepStride = 8;
    decay_add_p.src0RepStride = 0;
    decay_add_p.src1RepStride = 1;

    for (uint32_t task = bid; task < total; task += bnum) {
        uint32_t hv = task / TotalNC;
        uint32_t c  = task % TotalNC;
        uint32_t hk = hv / rep;

        int32_t t0 = csGm.GetValue(c);
        int32_t tlen = clGm.GetValue(c);
        if (tlen < 0) tlen = 0;
        if (tlen > (int32_t)FP_BT) tlen = (int32_t)FP_BT;

        float neg_exp_a, dtb_val;
        if (hv < hv_pre) {
            neg_exp_a = neg_exp_a_tbl[hv];
            dtb_val = dtb_tbl[hv];
        } else {
            float alog_val = alogGm.GetValue(hv);
            dtb_val = bf16_to_f32(dtbGm.GetValue(hv));
            Duplicate<float>(row_s, 0.0f, 8);
            PipeBarrier<PIPE_ALL>();
            row_s.SetValue(0, alog_val);
            PipeBarrier<PIPE_ALL>();
            Exp(row_s, row_s, 8);
            PipeBarrier<PIPE_ALL>();
            neg_exp_a = -row_s.GetValue(0);
        }

        // 1. Batched DMA load of ba
        Duplicate<float>(beta_v, 0.0f, FP_BT);
        Duplicate<float>(ones_v, 0.0f, FP_BT);
        if (tlen > 0 && can_batch_ba) {
            DataCopy(xb, baGm[(uint64_t)t0 * ba_stride], (uint32_t)tlen * ba_stride);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < tlen; ++i) {
                uint32_t boff = (uint32_t)i * ba_stride;
                beta_v.SetValue(i, bf16_to_f32(xb.GetValue(boff + hv)));
                ones_v.SetValue(i, bf16_to_f32(xb.GetValue(boff + H_v + hv)) + dtb_val);
            }
        } else {
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < tlen; ++i) {
                uint64_t boff = (uint64_t)(t0 + i) * ba_stride;
                beta_v.SetValue(i, bf16_to_f32(baGm.GetValue(boff + hv)));
                ones_v.SetValue(i, bf16_to_f32(baGm.GetValue(boff + H_v + hv)) + dtb_val);
            }
        }
        PipeBarrier<PIPE_ALL>();
        Muls(gdiff_v, beta_v, -1.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Exp(gdiff_v, gdiff_v, FP_BT);
        PipeBarrier<PIPE_V>();
        Adds(gdiff_v, gdiff_v, 1.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Reciprocal(beta_v, gdiff_v, FP_BT);

        Mins(gdiff_v, ones_v, 20.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Exp(gdiff_v, gdiff_v, FP_BT);
        PipeBarrier<PIPE_V>();
        Adds(gdiff_v, gdiff_v, 1.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Ln(gdiff_v, gdiff_v, FP_BT);
        PipeBarrier<PIPE_ALL>();

        float acc_g = 0.0f;
        for (int32_t i = 0; i < (int32_t)FP_BT; ++i) {
            if (i < tlen) {
                float xsp = ones_v.GetValue(i);
                float sp = (xsp > 20.0f) ? xsp : gdiff_v.GetValue(i);
                acc_g += neg_exp_a * sp;
                gcum_v.SetValue(i, acc_g);
            } else {
                beta_v.SetValue(i, 0.0f);
                gcum_v.SetValue(i, acc_g);
            }
        }
        float g_last = acc_g;
        PipeBarrier<PIPE_ALL>();

        Exp(gexp_v, gcum_v, FP_BT);
        Muls(neg_gc, gcum_v, -1.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Adds(gl_exp, neg_gc, g_last, FP_BT);
        PipeBarrier<PIPE_V>();
        Mins(gl_exp, gl_exp, 0.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Exp(gl_exp, gl_exp, FP_BT);
        Mul(bwg_v, beta_v, gexp_v, FP_BT);
        PipeBarrier<PIPE_ALL>();

        row_s.SetValue(0, gexp_v.GetValue(FP_BT - 1));
        PipeBarrier<PIPE_ALL>();
        DataCopy(gelGm[(uint64_t)task * 8], row_s, 8);

        // 2. Build 64x64 inclusive lower-triangular decay matrix (dec_s = dec_i - I in solve_tril!)
        Brcb(row_bc, gcum_v, (uint8_t)8, brcb_p);
        PipeBarrier<PIPE_V>();
        Add(xf, neg_gc, row_bc, (uint64_t)64, (uint8_t)64, decay_add_p);
        PipeBarrier<PIPE_V>();
        Mins(xf, xf, 0.0f, FP_BT * FP_BT);
        PipeBarrier<PIPE_V>();
        Exp(xf, xf, FP_BT * FP_BT);
        PipeBarrier<PIPE_V>();
        Mul(tf, xf, mi, FP_BT * FP_BT);
        PipeBarrier<PIPE_ALL>();
        uint64_t d_off = (uint64_t)task * FP_BT * FP_BT;
        DataCopy(diGm[d_off], tf, FP_BT * FP_BT);
        PipeBarrier<PIPE_ALL>();

        uint64_t out_off = (uint64_t)task * FP_ELEM;
        uint32_t n_el = (uint32_t)tlen * FP_HD;
        uint32_t pad_el = FP_ELEM - n_el;
        uint8_t tl8 = (uint8_t)tlen;

        DataCopyParams qkv_p;
        qkv_p.blockCount = (uint16_t)tlen;
        qkv_p.blockLen = 8;
        qkv_p.srcStride = qkv_src_stride;
        qkv_p.dstStride = 0;

        // 3. Q: 1 DMA + vectorized L2 norm + Brcb row scale (ZERO scalar loops!)
        if (tlen > 0) {
            DataCopy(xb, qkvGm[(uint64_t)t0 * qkv_dim + (uint64_t)hk * FP_HD], qkv_p);
            PipeBarrier<PIPE_ALL>();
            Cast(xf, xb, RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            Mul(tf, xf, xf, n_el);
            PipeBarrier<PIPE_V>();
            Add(tf[0], tf[0], tf[64], (uint64_t)64, tl8, half_add_p);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(row_s, tf, 64, tlen, 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Adds(row_s, row_s, 1e-6f, FP_BT);
            PipeBarrier<PIPE_V>();
            Sqrt(row_s, row_s, FP_BT);
            Duplicate<float>(tf, 1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Div(row_s, tf, row_s, FP_BT);
            PipeBarrier<PIPE_V>();
            Muls(row_s, row_s, q_scale, FP_BT);
            PipeBarrier<PIPE_V>();
            Brcb(row_bc, row_s, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(xf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(xf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
            Brcb(row_bc, gexp_v, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        if (pad_el > 0) {
            Duplicate<float>(xf[n_el], 0.0f, pad_el);
            Duplicate<float>(tf[n_el], 0.0f, pad_el);
            PipeBarrier<PIPE_V>();
        }
        Cast(ob, xf, RoundMode::CAST_RINT, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        DataCopy(qBfGm[out_off], ob, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        DataCopy(qgBfGm[out_off], ob, FP_ELEM);
        PipeBarrier<PIPE_ALL>();

        // 4. K: 1 DMA + vectorized L2 norm + 3x Brcb row scale!
        if (tlen > 0) {
            DataCopy(xb, qkvGm[(uint64_t)t0 * qkv_dim + k_dim + (uint64_t)hk * FP_HD], qkv_p);
            PipeBarrier<PIPE_ALL>();
            Cast(xf, xb, RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            Mul(tf, xf, xf, n_el);
            PipeBarrier<PIPE_V>();
            Add(tf[0], tf[0], tf[64], (uint64_t)64, tl8, half_add_p);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(row_s, tf, 64, tlen, 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Adds(row_s, row_s, 1e-6f, FP_BT);
            PipeBarrier<PIPE_V>();
            Sqrt(row_s, row_s, FP_BT);
            Duplicate<float>(tf, 1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Div(row_s, tf, row_s, FP_BT);
            PipeBarrier<PIPE_V>();
            Brcb(row_bc, row_s, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(xf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(xf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        if (pad_el > 0) {
            Duplicate<float>(xf[n_el], 0.0f, pad_el);
            Duplicate<float>(tf[n_el], 0.0f, pad_el);
            PipeBarrier<PIPE_V>();
        }
        Cast(ob, xf, RoundMode::CAST_RINT, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        DataCopy(kBfGm[out_off], ob, FP_ELEM);
        PipeBarrier<PIPE_ALL>();

        if (tlen > 0) {
            Brcb(row_bc, beta_v, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        DataCopy(kbBfGm[out_off], ob, FP_ELEM);
        PipeBarrier<PIPE_ALL>();

        if (tlen > 0) {
            Brcb(row_bc, bwg_v, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        DataCopy(kwGm[out_off], ob, FP_ELEM);
        PipeBarrier<PIPE_ALL>();

        if (tlen > 0) {
            Brcb(row_bc, gl_exp, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        DataCopy(kdGm[out_off], ob, FP_ELEM);
        PipeBarrier<PIPE_ALL>();

        // 5. V: 1 DMA + Brcb row scale!
        if (tlen > 0) {
            DataCopy(xb, qkvGm[(uint64_t)t0 * qkv_dim + 2 * k_dim + (uint64_t)hv * FP_HD], qkv_p);
            PipeBarrier<PIPE_ALL>();
            Cast(xf, xb, RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            Brcb(row_bc, beta_v, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        if (pad_el > 0) {
            Duplicate<float>(tf[n_el], 0.0f, pad_el);
            PipeBarrier<PIPE_V>();
        }
        Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
        DataCopy(vuGm[out_off], ob, FP_ELEM);
        PipeBarrier<PIPE_ALL>();
    }
}

// 3b. Fast block-8 fused (Cast(kkt_bf) * dec_s) -> D_inv (8x 8x8 diag inverses) + A_off (strict block-lower)
// Followed by exact 6-BMM Cube-Neumann: (I + B^4)(I + B^2)(I - B) D_inv (zero concat, zero slice!)
extern "C" __global__ __aicore__ void acl_gdn_solve_tril_64_v3_kernel(
    GM_ADDR kkt_bf_addr,
    GM_ADDR dec_s_addr,
    GM_ADDR dinv_addr,
    GM_ADDR aoff_addr,
    uint32_t M_chunks
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_kb, b_a, b_d, b_om, b_id, b_ob;
    pipe.InitBuffer(b_kb, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_a,  4096 * sizeof(float));
    pipe.InitBuffer(b_d,  4096 * sizeof(float));
    pipe.InitBuffer(b_om, 4096 * sizeof(float));
    pipe.InitBuffer(b_id, 4096 * sizeof(float));
    pipe.InitBuffer(b_ob, 4096 * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> Kb = b_kb.Get<bfloat16_t>();
    LocalTensor<float> A  = b_a.Get<float>();
    LocalTensor<float> D  = b_d.Get<float>();
    LocalTensor<float> Om = b_om.Get<float>();
    LocalTensor<float> Id = b_id.Get<float>();
    LocalTensor<bfloat16_t> Ob = b_ob.Get<bfloat16_t>();

    Duplicate<float>(Id, 0.0f, 4096);
    Duplicate<float>(Om, 0.0f, 4096);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 64; ++i) {
        Id.SetValue(i * 64 + i, 1.0f);
        int bi = i >> 3;
        for (int j = 0; j < (bi << 3); ++j) {
            Om.SetValue(i * 64 + j, 1.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> kbGm, diGm, aoGm;
    GlobalTensor<float> dsGm;
    kbGm.SetGlobalBuffer((__gm__ bfloat16_t*)kkt_bf_addr);
    dsGm.SetGlobalBuffer((__gm__ float*)dec_s_addr);
    diGm.SetGlobalBuffer((__gm__ bfloat16_t*)dinv_addr);
    aoGm.SetGlobalBuffer((__gm__ bfloat16_t*)aoff_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    for (uint32_t c = bid; c < M_chunks; c += bnum) {
        uint64_t off = (uint64_t)c * 4096;
        DataCopy(Kb, kbGm[off], 4096);
        DataCopy(D, dsGm[off], 4096);
        PipeBarrier<PIPE_ALL>();

        Cast(A, Kb, RoundMode::CAST_NONE, 4096);
        Sub(D, D, Id, 4096);
        PipeBarrier<PIPE_V>();
        Mul(A, A, D, 4096);
        PipeBarrier<PIPE_V>();
        Mul(D, A, Om, 4096);
        PipeBarrier<PIPE_V>();
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        Adds(D, Id, 0.0f, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aoGm[off], Ob, 4096);

        // Solve 8 diagonal 8x8 blocks: ONLY 7 PIPE_V barriers, 224 Axpy(8) ops!
        for (int j = 0; j < 7; ++j) {
            for (int q = 0; q < 8; ++q) {
                int base = q * 8;
                int j_off = (base + j) * 64 + base;
                for (int i = j + 1; i < 8; ++i) {
                    float a_ij = A.GetValue((base + i) * 64 + base + j);
                    if (a_ij != 0.0f) {
                        Axpy<float, float>(D[(base + i) * 64 + base], D[j_off], -a_ij, 8);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(diGm[off], Ob, 4096);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void acl_gdn_solve_tril_16_split_kernel(
    GM_ADDR kkt_bf_addr,
    GM_ADDR dec_s_addr,
    GM_ADDR dinv_addr,
    GM_ADDR aoff_addr,
    uint32_t M_chunks
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_kb, b_a, b_d, b_om, b_id, b_ob;
    pipe.InitBuffer(b_kb, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_a,  4096 * sizeof(float));
    pipe.InitBuffer(b_d,  4096 * sizeof(float));
    pipe.InitBuffer(b_om, 4096 * sizeof(float));
    pipe.InitBuffer(b_id, 4096 * sizeof(float));
    pipe.InitBuffer(b_ob, 4096 * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> Kb = b_kb.Get<bfloat16_t>();
    LocalTensor<float> A  = b_a.Get<float>();
    LocalTensor<float> D  = b_d.Get<float>();
    LocalTensor<float> Om = b_om.Get<float>();
    LocalTensor<float> Id = b_id.Get<float>();
    LocalTensor<bfloat16_t> Ob = b_ob.Get<bfloat16_t>();

    Duplicate<float>(Id, 0.0f, 4096);
    Duplicate<float>(Om, 0.0f, 4096);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 64; ++i) {
        Id.SetValue(i * 64 + i, 1.0f);
        int bi = i >> 4;
        for (int j = 0; j < (bi << 4); ++j) {
            Om.SetValue(i * 64 + j, 1.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> kbGm, diGm, aoGm;
    GlobalTensor<float> dsGm;
    kbGm.SetGlobalBuffer((__gm__ bfloat16_t*)kkt_bf_addr);
    dsGm.SetGlobalBuffer((__gm__ float*)dec_s_addr);
    diGm.SetGlobalBuffer((__gm__ bfloat16_t*)dinv_addr);
    aoGm.SetGlobalBuffer((__gm__ bfloat16_t*)aoff_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    for (uint32_t c = bid; c < M_chunks; c += bnum) {
        uint64_t off = (uint64_t)c * 4096;
        DataCopy(Kb, kbGm[off], 4096);
        DataCopy(D, dsGm[off], 4096);
        PipeBarrier<PIPE_ALL>();

        Cast(A, Kb, RoundMode::CAST_NONE, 4096);
        Sub(D, D, Id, 4096);
        PipeBarrier<PIPE_V>();
        Mul(A, A, D, 4096);
        PipeBarrier<PIPE_V>();
        Mul(D, A, Om, 4096);
        PipeBarrier<PIPE_V>();
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        Adds(D, Id, 0.0f, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aoGm[off], Ob, 4096);

        for (int j = 0; j < 15; ++j) {
            int vlen = (j < 8) ? 8 : 16;
            for (int q = 0; q < 4; ++q) {
                int base = q * 16;
                int j_off = (base + j) * 64 + base;
                for (int i = j + 1; i < 16; ++i) {
                    float a_ij = A.GetValue((base + i) * 64 + base + j);
                    if (a_ij != 0.0f) {
                        Axpy<float, float>(D[(base + i) * 64 + base], D[j_off], -a_ij, vlen);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(diGm[off], Ob, 4096);
        PipeBarrier<PIPE_ALL>();
    }
}

// 3c. Fused bf16(fp32(qk_bf16) * dec_i_f32) -> eliminates 64 MB/layer FP32 intermediates!
extern "C" __global__ __aicore__ void acl_gdn_mul_cast_bf16_kernel(
    GM_ADDR qk_bf_addr,
    GM_ADDR dec_f32_addr,
    GM_ADDR out_bf_addr,
    uint32_t M_chunks
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_qb, b_qf, b_df, b_ob;
    pipe.InitBuffer(b_qb, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_qf, 4096 * sizeof(float));
    pipe.InitBuffer(b_df, 4096 * sizeof(float));
    pipe.InitBuffer(b_ob, 4096 * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> qb = b_qb.Get<bfloat16_t>();
    LocalTensor<float> qf = b_qf.Get<float>();
    LocalTensor<float> df = b_df.Get<float>();
    LocalTensor<bfloat16_t> ob = b_ob.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> qkGm, outGm;
    GlobalTensor<float> decGm;
    qkGm.SetGlobalBuffer((__gm__ bfloat16_t*)qk_bf_addr);
    decGm.SetGlobalBuffer((__gm__ float*)dec_f32_addr);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_bf_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    for (uint32_t c = bid; c < M_chunks; c += bnum) {
        uint64_t off = (uint64_t)c * 4096;
        DataCopy(qb, qkGm[off], 4096);
        DataCopy(df, decGm[off], 4096);
        PipeBarrier<PIPE_ALL>();
        Cast(qf, qb, RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_V>();
        Mul(qf, qf, df, 4096);
        PipeBarrier<PIPE_V>();
        Cast(ob, qf, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(outGm[off], ob, 4096);
        PipeBarrier<PIPE_ALL>();
    }
}

// 4. Batched 64-row out_norm_fused (100% vectorized via Brcb + Rsqrt + BinaryRepeatParams!)
extern "C" __global__ __aicore__ void acl_gdn_prefill_out_norm_v2_kernel(
    GM_ADDR oi_addr,
    GM_ADDR oa_addr,
    GM_ADDR qkvz_addr,
    GM_ADDR nw_addr,
    GM_ADDR cstart_addr,
    GM_ADDR clen_addr,
    GM_ADDR out_addr,
    uint32_t H_v,
    uint32_t TotalNC,
    uint32_t qkv_dim,
    float eps,
    uint32_t gate_sigmoid
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: b0(16KB) + b1(16KB) + f0(32KB) + f1(32KB) + f2(32KB) + w(0.5KB) + s(2.5KB) = 131 KB
    TBuf<TPosition::VECCALC> buf_b0, buf_b1, buf_f0, buf_f1, buf_f2, buf_w, buf_s;
    pipe.InitBuffer(buf_b0, FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_b1, FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_f0, FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_f1, FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_f2, FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_w,  FP_HD * sizeof(float));
    pipe.InitBuffer(buf_s,  640 * sizeof(float));

    LocalTensor<bfloat16_t> b0 = buf_b0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> b1 = buf_b1.Get<bfloat16_t>();
    LocalTensor<float> f0 = buf_f0.Get<float>();
    LocalTensor<float> f1 = buf_f1.Get<float>();
    LocalTensor<float> f2 = buf_f2.Get<float>();
    LocalTensor<float> wf = buf_w.Get<float>();
    LocalTensor<float> sbuf = buf_s.Get<float>();
    LocalTensor<float> sb = sbuf[0];         // [64]
    LocalTensor<float> row_bc = sbuf[64];    // [512]

    GlobalTensor<bfloat16_t> oiGm, oaGm, qkvzGm, nwGm, outGm;
    GlobalTensor<int32_t> csGm, clGm;
    oiGm.SetGlobalBuffer((__gm__ bfloat16_t*)oi_addr);
    oaGm.SetGlobalBuffer((__gm__ bfloat16_t*)oa_addr);
    qkvzGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkvz_addr);
    nwGm.SetGlobalBuffer((__gm__ bfloat16_t*)nw_addr);
    csGm.SetGlobalBuffer((__gm__ int32_t*)cstart_addr);
    clGm.SetGlobalBuffer((__gm__ int32_t*)clen_addr);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr);

    DataCopy(b0, nwGm[0], FP_HD);
    PipeBarrier<PIPE_ALL>();
    Cast(wf, b0, RoundMode::CAST_NONE, FP_HD);
    PipeBarrier<PIPE_ALL>();

    BrcbRepeatParams brcb_p;
    brcb_p.dstBlkStride = 1;
    brcb_p.dstRepStride = 8;

    BinaryRepeatParams half_add_p;
    half_add_p.dstBlkStride = 1;
    half_add_p.src0BlkStride = 1;
    half_add_p.src1BlkStride = 1;
    half_add_p.dstRepStride = 16;
    half_add_p.src0RepStride = 16;
    half_add_p.src1RepStride = 16;

    BinaryRepeatParams row_scale_p;
    row_scale_p.dstBlkStride = 1;
    row_scale_p.src0BlkStride = 1;
    row_scale_p.src1BlkStride = 0;
    row_scale_p.dstRepStride = 16;
    row_scale_p.src0RepStride = 16;
    row_scale_p.src1RepStride = 1;

    BinaryRepeatParams w_mul_p;
    w_mul_p.dstBlkStride = 1;
    w_mul_p.src0BlkStride = 1;
    w_mul_p.src1BlkStride = 1;
    w_mul_p.dstRepStride = 16;
    w_mul_p.src0RepStride = 16;
    w_mul_p.src1RepStride = 0;

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t total = H_v * TotalNC;
    uint32_t qkvz_stride = qkv_dim + H_v * FP_HD;
    const float inv_d = 1.0f / 128.0f;

    for (uint32_t task = bid; task < total; task += bnum) {
        uint32_t hv = task / TotalNC;
        uint32_t c  = task % TotalNC;
        int32_t t0 = csGm.GetValue(c);
        int32_t tlen = clGm.GetValue(c);
        if (tlen <= 0) continue;
        if (tlen > (int32_t)FP_BT) tlen = (int32_t)FP_BT;
        uint32_t n_el = (uint32_t)tlen * FP_HD;
        uint8_t tl8 = (uint8_t)tlen;
        uint64_t ch_base = (uint64_t)task * FP_ELEM;

        // 1. Single burst load of o_inter & o_intra (all tlen*128 elems!)
        DataCopy(b0, oiGm[ch_base], n_el);
        DataCopy(b1, oaGm[ch_base], n_el);
        PipeBarrier<PIPE_ALL>();
        Cast(f0, b0, RoundMode::CAST_NONE, n_el);
        Cast(f1, b1, RoundMode::CAST_NONE, n_el);
        // Ensure VEC finishes reading b1 before MTE2 overlaps the z load into b1!
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        {
            DataCopyParams zp;
            zp.blockCount = (uint16_t)tlen;
            zp.blockLen = 8;
            zp.srcStride = (uint16_t)((qkvz_stride - FP_HD) >> 4);
            zp.dstStride = 0;
            DataCopy(b1, qkvzGm[(uint64_t)t0 * qkvz_stride + qkv_dim + (uint64_t)hv * FP_HD], zp);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, n_el);
        PipeBarrier<PIPE_V>();

        // 2. 100% Vectorized RMSNorm across all tlen rows (overlapped with MTE2 z load!)
        Mul(f1, f0, f0, n_el);
        Duplicate<float>(sb, 0.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Add(f1[0], f1[0], f1[64], (uint64_t)64, tl8, half_add_p);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(sb, f1, 64, tlen, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Muls(sb, sb, inv_d, FP_BT);
        PipeBarrier<PIPE_V>();
        Adds(sb, sb, eps, FP_BT);
        PipeBarrier<PIPE_V>();
        Rsqrt(sb, sb, FP_BT);
        PipeBarrier<PIPE_V>();
        Brcb(row_bc, sb, (uint8_t)8, brcb_p);
        PipeBarrier<PIPE_V>();
        Mul(f0[0],  f0[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
        Mul(f0[64], f0[64], row_bc, (uint64_t)64, tl8, row_scale_p);
        PipeBarrier<PIPE_V>();
        Mul(f0[0],  f0[0],  wf[0],  (uint64_t)64, tl8, w_mul_p);
        Mul(f0[64], f0[64], wf[64], (uint64_t)64, tl8, w_mul_p);
        PipeBarrier<PIPE_V>();

        // 3. Wait for overlapped z load, then compute SiLU/Sigmoid gate
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(f1, b1, RoundMode::CAST_NONE, n_el);
        PipeBarrier<PIPE_V>();
        Muls(f2, f1, -1.0f, n_el);
        PipeBarrier<PIPE_V>();
        Exp(f2, f2, n_el);
        PipeBarrier<PIPE_V>();
        Adds(f2, f2, 1.0f, n_el);
        PipeBarrier<PIPE_V>();
        if (gate_sigmoid) {
            Div(f0, f0, f2, n_el);
        } else {
            Div(f1, f1, f2, n_el);
            PipeBarrier<PIPE_V>();
            Mul(f0, f0, f1, n_el);
        }
        PipeBarrier<PIPE_V>();
        Cast(b0, f0, RoundMode::CAST_RINT, n_el);
        PipeBarrier<PIPE_ALL>();

        // 4. Batched write out (tlen DataCopy calls, ONE single MTE3 barrier!)
        {
            DataCopyParams op;
            op.blockCount = (uint16_t)tlen;
            op.blockLen = 8;
            op.srcStride = 0;
            op.dstStride = (uint16_t)((H_v - 1) * 8);
            DataCopy(outGm[((uint64_t)t0 * H_v + hv) * FP_HD], b0, op);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_gdn_conv1d_prefill_v2_launch(
    void* x, void* st, void* w, void* cu, void* idx, void* init,
    void* cseq, void* cpos, void* clen, void* out,
    uint32_t N, uint32_t num_tchunks, uint32_t D, uint32_t x_stride, uint32_t num_slots, uint32_t cores, void* stream
) {
    uint32_t n_ct = (D + C_CW - 1) / C_CW;
    uint32_t grid = num_tchunks * n_ct;
    if (grid > cores) grid = cores;
    if (grid > 0) {
        acl_gdn_conv1d_prefill_v2_kernel<<<grid, nullptr, stream>>>(
            (uint8_t*)x, (uint8_t*)st, (uint8_t*)w, (uint8_t*)cu, (uint8_t*)idx, (uint8_t*)init,
            (uint8_t*)cseq, (uint8_t*)cpos, (uint8_t*)clen, (uint8_t*)out,
            num_tchunks, D, x_stride, num_slots
        );
    }
    uint32_t sgrid = N * n_ct;
    if (sgrid > cores) sgrid = cores;
    if (sgrid > 0) {
        acl_gdn_conv1d_save_state_kernel<<<sgrid, nullptr, stream>>>(
            (uint8_t*)x, (uint8_t*)st, (uint8_t*)cu, (uint8_t*)idx, (uint8_t*)init,
            N, D, x_stride, num_slots
        );
    }
}

extern "C" void acl_gdn_prefill_prep_v2_launch(
    void* qkv, void* ba, void* alog, void* dtb, void* cs, void* cl,
    void* q_bf, void* q_g_bf, void* k_bf, void* k_beta_bf,
    void* k_w_in, void* v_u_in, void* k_decay, void* g_exp_last,
    void* dec_i,
    uint32_t H_k, uint32_t H_v, uint32_t TotalNC, uint32_t cores, void* stream
) {
    uint32_t grid = H_v * TotalNC;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_prefill_prep_v2_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)qkv, (uint8_t*)ba, (uint8_t*)alog, (uint8_t*)dtb, (uint8_t*)cs, (uint8_t*)cl,
        (uint8_t*)q_bf, (uint8_t*)q_g_bf, (uint8_t*)k_bf, (uint8_t*)k_beta_bf,
        (uint8_t*)k_w_in, (uint8_t*)v_u_in, (uint8_t*)k_decay, (uint8_t*)g_exp_last,
        (uint8_t*)dec_i, H_k, H_v, TotalNC
    );
}

extern "C" void acl_gdn_mul_cast_bf16_launch(
    void* qk_bf, void* dec_f32, void* out_bf, uint32_t M_chunks, uint32_t cores, void* stream
) {
    uint32_t grid = M_chunks;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_mul_cast_bf16_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)qk_bf, (uint8_t*)dec_f32, (uint8_t*)out_bf, M_chunks
    );
}

extern "C" void acl_gdn_solve_tril_64_v3_launch(
    void* kkt_bf, void* dec_s, void* dinv, void* aoff, uint32_t M_chunks, uint32_t cores, void* stream
) {
    uint32_t grid = M_chunks;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_solve_tril_64_v3_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)kkt_bf, (uint8_t*)dec_s, (uint8_t*)dinv, (uint8_t*)aoff, M_chunks
    );
}

extern "C" void acl_gdn_solve_tril_16_split_launch(
    void* kkt_bf, void* dec_s, void* dinv, void* aoff, uint32_t M_chunks, uint32_t cores, void* stream
) {
    uint32_t grid = M_chunks;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_solve_tril_16_split_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)kkt_bf, (uint8_t*)dec_s, (uint8_t*)dinv, (uint8_t*)aoff, M_chunks
    );
}

extern "C" void acl_gdn_prefill_out_norm_v2_launch(
    void* oi, void* oa, void* qkvz, void* nw, void* cs, void* cl, void* out,
    uint32_t H_v, uint32_t TotalNC, uint32_t qkv_dim, float eps, uint32_t gate_sigmoid, uint32_t cores, void* stream
) {
    uint32_t grid = H_v * TotalNC;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_prefill_out_norm_v2_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)oi, (uint8_t*)oa, (uint8_t*)qkvz, (uint8_t*)nw, (uint8_t*)cs, (uint8_t*)cl, (uint8_t*)out,
        H_v, TotalNC, qkv_dim, eps, gate_sigmoid
    );
}
"""

_GDN_V2_HEADER = _GDN_HEADER + (r"""
namespace jittor { namespace {
using GdnConvV2Fn  = void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void*);
using GdnPrepV2Fn  = void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,uint32_t,uint32_t,uint32_t,uint32_t,void*);
using GdnSolve64V3Fn = void (*)(void*,void*,void*,void*,uint32_t,uint32_t,void*);
using GdnMulCastFn = void (*)(void*,void*,void*,uint32_t,uint32_t,void*);
using GdnOutV2Fn   = void (*)(void*,void*,void*,void*,void*,void*,void*,uint32_t,uint32_t,uint32_t,float,uint32_t,uint32_t,void*);
static const string& jt_gdn_v2_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <acl/acl.h>\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static GdnConvV2Fn jt_gdn_conv_v2_fn() {
    static GdnConvV2Fn fn = reinterpret_cast<GdnConvV2Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6e", jt_gdn_v2_src(), "acl_gdn_conv1d_prefill_v2_launch"));
    return fn;
}
static GdnPrepV2Fn jt_gdn_prep_v2_fn() {
    static GdnPrepV2Fn fn = reinterpret_cast<GdnPrepV2Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6e", jt_gdn_v2_src(), "acl_gdn_prefill_prep_v2_launch"));
    return fn;
}
static GdnSolve64V3Fn jt_gdn_solve64_v3_fn() {
    static GdnSolve64V3Fn fn = reinterpret_cast<GdnSolve64V3Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6e", jt_gdn_v2_src(), "acl_gdn_solve_tril_64_v3_launch"));
    return fn;
}
static GdnSolve64V3Fn jt_gdn_solve16_split_fn() {
    static GdnSolve64V3Fn fn = reinterpret_cast<GdnSolve64V3Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6e", jt_gdn_v2_src(), "acl_gdn_solve_tril_16_split_launch"));
    return fn;
}
static GdnMulCastFn jt_gdn_mul_cast_fn() {
    static GdnMulCastFn fn = reinterpret_cast<GdnMulCastFn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6e", jt_gdn_v2_src(), "acl_gdn_mul_cast_bf16_launch"));
    return fn;
}
static GdnOutV2Fn jt_gdn_out_v2_fn() {
    static GdnOutV2Fn fn = reinterpret_cast<GdnOutV2Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6e", jt_gdn_v2_src(), "acl_gdn_prefill_out_norm_v2_launch"));
    return fn;
}
}}
""".replace("__SRC__", _ASCENDC_GDN_V2_SRC))

_CONV_V2_SRC = """
    auto fn = jt_gdn_conv_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn conv1d_prefill_v2 compile failed";
    uint32_t N = static_cast<uint32_t>(in4->shape[0]);
    uint32_t num_tc = static_cast<uint32_t>(in6->shape[0]);
    uint32_t x_stride = static_cast<uint32_t>(in0->shape[1]);
    uint32_t D = static_cast<uint32_t>(out0->shape[1]);
    uint32_t num_slots = static_cast<uint32_t>(in1->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in8_p, out0_p,
       N, num_tc, D, x_stride, num_slots, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_PREP_V2_TMPL = """
    auto fn = jt_gdn_prep_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn prefill_prep_v2 compile failed";
    uint32_t TotalNC = static_cast<uint32_t>(in4->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p,
       out0_p, out1_p, out2_p, out3_p, out4_p, out5_p, out6_p, out7_p, out8_p,
       {hk}u, {hv}u, TotalNC, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_MUL_CAST_BF16_SRC = """
    auto fn = jt_gdn_mul_cast_fn();
    CHECK(fn != nullptr) << "AscendC gdn mul_cast_bf16 compile failed";
    uint32_t M = static_cast<uint32_t>(in0->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, out0_p, M, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_SOLVE64_V3_SRC = """
    auto fn = jt_gdn_solve64_v3_fn();
    CHECK(fn != nullptr) << "AscendC gdn solve_tril_64_v3 compile failed";
    uint32_t M = static_cast<uint32_t>(in0->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, out0_p, out1_p, M, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_SOLVE16_SPLIT_SRC = """
    auto fn = jt_gdn_solve16_split_fn();
    CHECK(fn != nullptr) << "AscendC gdn solve_tril_16_split compile failed";
    uint32_t M = static_cast<uint32_t>(in0->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, out0_p, out1_p, M, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_OUT_V2_TMPL = """
    auto fn = jt_gdn_out_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn prefill_out_norm_v2 compile failed";
    uint32_t TotalNC = static_cast<uint32_t>(in4->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p,
       {hv}u, TotalNC, {qkv_dim}u, {eps_lit}f, {gate_sigmoid}u, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_PREP_V2_CACHE = {}
_OUT_V2_CACHE = {}


def _build_prefill_plan(cu_seqlens, state_idx_list, has_init_list):
    import numpy as np
    BT, TW = 64, 16
    N = len(state_idx_list)
    c_start, c_len, seq_chunk_cu = [], [], [0]
    tc_seq, tc_pos, tc_len = [], [], []
    for r in range(N):
        s0, s1 = int(cu_seqlens[r]), int(cu_seqlens[r + 1])
        l = s1 - s0
        nc = (l + BT - 1) // BT
        for ci in range(nc):
            c_start.append(s0 + ci * BT)
            c_len.append(min(BT, l - ci * BT))
        seq_chunk_cu.append(seq_chunk_cu[-1] + nc)
        ntc = (l + TW - 1) // TW
        for ti in range(ntc):
            tc_seq.append(r)
            tc_pos.append(s0 + ti * TW)
            tc_len.append(min(TW, l - ti * TW))
    TotalNC = seq_chunk_cu[-1]
    max_slot = max((int(s) for s in state_idx_list), default=-1)
    return _GdnPrefillPlan((
        jt.array(np.asarray(cu_seqlens, dtype=np.int32)),
        jt.array(np.asarray(state_idx_list, dtype=np.int32)),
        jt.array(np.asarray(has_init_list, dtype=np.int32)),
        jt.array(np.asarray(c_start, dtype=np.int32)),
        jt.array(np.asarray(c_len, dtype=np.int32)),
        jt.array(np.asarray(seq_chunk_cu, dtype=np.int32)),
        jt.array(np.asarray(tc_seq, dtype=np.int32)),
        jt.array(np.asarray(tc_pos, dtype=np.int32)),
        jt.array(np.asarray(tc_len, dtype=np.int32)),
        TotalNC,
    ), max_slot=max_slot)


def _record_gdn_state_side_effect(conv_state, ssm_state):
    """Make in-place GDN state writes visible to ACLGraph replay ordering.

    The token deliberately reads both mutated state pools.  A constant-output
    op with the states merely listed as unused inputs does not establish a
    writer-to-token dependency in the replay DAG.
    """
    from .triton_attn import _CAPTURED_SIDE_EFFECTS, _record_captured_side_effect
    if _CAPTURED_SIDE_EFFECTS is None:
        return None
    c0 = conv_state.reshape((-1,))[:1].float32().sum().int32()
    s0 = ssm_state.reshape((-1,))[:1].float32().sum().int32()
    tok = c0 + s0
    _record_captured_side_effect(tok)
    return tok


def gdn_prefill_chunked_v2(
    mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
    cu_seqlens, state_idx_list, has_init_list, num_k_heads, num_v_heads,
    eps=1e-6, plan=None, gate_sigmoid=0,
):
    BT, HD = 64, 128
    T = int(mixed_qkvz.shape[0])
    qkv_dim = (2 * num_k_heads + num_v_heads) * HD
    if plan is None:
        _check_gdn_prefill_slots(state_idx_list, conv_state, ssm_state)
        plan = _build_prefill_plan(cu_seqlens, state_idx_list, has_init_list)
    else:
        # Cached plans carry host-side max_slot to avoid 48x/30x per-layer D2H syncs.
        if isinstance(plan, _GdnPrefillPlan):
            _check_gdn_prefill_max_slot(plan.max_slot, conv_state, ssm_state)
        else:
            _check_gdn_prefill_slots(plan[1], conv_state, ssm_state)
    cu_v, idx_v, init_v, cs_v, cl_v, seq_cu_v, tcs_v, tcp_v, tcl_v, TotalNC = plan
    M = num_v_heads * TotalNC

    # 1. Tiled 40-core Conv1d + SiLU + race-free conv_state update
    qkv_silu = jt.code(
        (T, qkv_dim), "bfloat16",
        [mixed_qkvz, conv_state, conv_w_4d, cu_v, idx_v, init_v, tcs_v, tcp_v, tcl_v],
        cuda_header=_GDN_V2_HEADER, cuda_src=_CONV_V2_SRC, backend="acl",
    )

    # 2. Fused Prep V2 (replaces 35 Python/Jittor ops!)
    pkey = (int(num_k_heads), int(num_v_heads))
    psrc = _PREP_V2_CACHE.get(pkey)
    if psrc is None:
        psrc = _PREP_V2_TMPL.format(hk=int(num_k_heads), hv=int(num_v_heads))
        _PREP_V2_CACHE[pkey] = psrc
    q_bf, q_g_bf, k_bf, k_beta_bf, k_w_in, v_u_in, k_decay, gel_pad, dec_i = jt.code(
        [(M, BT, HD)] * 7 + [(M, 8), (M, BT, BT)],
        ["bfloat16"] * 7 + ["float32", "float32"],
        [qkv_silu, ba, a_log, dt_bias, cs_v, cl_v],
        cuda_header=_GDN_V2_HEADER, cuda_src=psrc, backend="acl",
    )

    # 3. Cube kkt + adaptive Cube-Neumann: block16 (4 BMMs) for M<=256, block8 (6 BMMs) for M>256
    kkt_bf = jt.matmul(k_beta_bf, k_bf.transpose(-2, -1))
    if M <= 256:
        D_inv, A_off = jt.code(
            [(M, BT, BT), (M, BT, BT)], ["bfloat16", "bfloat16"], [kkt_bf, dec_i],
            cuda_header=_GDN_V2_HEADER, cuda_src=_SOLVE16_SPLIT_SRC, backend="acl",
        )
        B = jt.matmul(D_inv, A_off)
        T1 = D_inv - jt.matmul(B, D_inv)
        B2 = jt.matmul(B, B)
        T_mat = T1 + jt.matmul(B2, T1)
    else:
        D_inv, A_off = jt.code(
            [(M, BT, BT), (M, BT, BT)], ["bfloat16", "bfloat16"], [kkt_bf, dec_i],
            cuda_header=_GDN_V2_HEADER, cuda_src=_SOLVE64_V3_SRC, backend="acl",
        )
        B = jt.matmul(D_inv, A_off)
        T1 = D_inv - jt.matmul(B, D_inv)
        B2 = jt.matmul(B, B)
        T2 = T1 + jt.matmul(B2, T1)
        B4 = jt.matmul(B2, B2)
        T_mat = T2 + jt.matmul(B4, T2)

    # 4. Cube W, U + zero-transpose MIX Cube chunk_h
    W_m = jt.matmul(T_mat, k_w_in).reshape((num_v_heads, TotalNC, BT, HD))
    U_m = jt.matmul(T_mat, v_u_in).reshape((num_v_heads, TotalNC, BT, HD))
    mix_ws = _get_mix_ws()
    if mix_ws is not None:
        h_all, v_new = jt.code(
            [(num_v_heads, TotalNC, HD, HD), (num_v_heads, TotalNC, BT, HD)],
            ["bfloat16", "bfloat16"],
            [W_m, U_m, k_decay.reshape((num_v_heads, TotalNC, BT, HD)), gel_pad, seq_cu_v, idx_v, init_v, ssm_state, mix_ws],
            cuda_header=_GDN_HEADER, cuda_src=_CHUNK_H_MIX_SRC, backend="acl",
        )
    else:
        h_all, v_new = _chunk_h_jittor_fallback(
            W_m, U_m, k_decay.reshape((num_v_heads, TotalNC, BT, HD)), gel_pad,
            seq_cu_v.numpy().tolist(), idx_v.numpy().tolist(), init_v.numpy().tolist(), ssm_state,
        )

    # 5. Cube O_inter + O_intra (fused FP32 decay multiply + BF16 cast in 1 AscendC kernel)
    o_inter = jt.matmul(q_g_bf, h_all.reshape((M, HD, HD)))
    qk_bf = jt.matmul(q_bf, k_bf.transpose(-2, -1))
    qk_dec = jt.code(
        (M, BT, BT), "bfloat16", [qk_bf, dec_i],
        cuda_header=_GDN_V2_HEADER, cuda_src=_MUL_CAST_BF16_SRC, backend="acl",
    )
    o_intra = jt.matmul(qk_dec, v_new.reshape((M, BT, HD)))

    # 6. Batched 64-row fused Add + Unpad + Permute + Gated RMSNorm
    gs = 1 if gate_sigmoid else 0
    okey = (int(num_v_heads), int(qkv_dim), float(eps), gs)
    osrc = _OUT_V2_CACHE.get(okey)
    if osrc is None:
        osrc = _OUT_V2_TMPL.format(hv=int(num_v_heads), qkv_dim=int(qkv_dim), eps_lit=f"{float(eps):.9g}", gate_sigmoid=gs)
        _OUT_V2_CACHE[okey] = osrc
    return jt.code(
        (T, num_v_heads, HD), "bfloat16",
        [o_inter, o_intra, mixed_qkvz, norm_w, cs_v, cl_v],
        cuda_header=_GDN_V2_HEADER, cuda_src=osrc, backend="acl",
    )


def _ensure_standalone_gdn_states(layer):
    """Ensure conv_state and ssm_state are standalone contiguous ACL Vars for zero-copy in-place mutation."""
    cached = getattr(layer, "_acl_standalone_states", None)
    kv = layer.kv_cache
    if cached is not None and cached[0] is kv:
        return cached[1], cached[2]
    conv_raw, ssm_raw = kv[0], kv[1]
    # Note: conv_raw is expected in SD layout [num_slots, 3, C]
    conv_ok = isinstance(conv_raw, jt.Var) and conv_raw._storage_is_contiguous() and conv_raw.ndim == 3 and int(conv_raw.shape[1]) == 3
    ssm_ok = isinstance(ssm_raw, jt.Var) and ssm_raw._storage_is_contiguous() and ssm_raw.ndim == 4
    if not conv_ok:
        conv_raw = conv_raw.contiguous() if isinstance(conv_raw, jt.Var) else jt.array(conv_raw)
        jt.sync([conv_raw])
    if not ssm_ok:
        ssm_raw = ssm_raw.contiguous() if isinstance(ssm_raw, jt.Var) else jt.array(ssm_raw)
        jt.sync([ssm_raw])
    layer.kv_cache = (conv_raw, ssm_raw)
    layer._acl_standalone_states = (layer.kv_cache, conv_raw, ssm_raw)
    return conv_raw, ssm_raw


def _get_conv_w_4d(layer) -> jt.Var:
    w4 = getattr(layer, "_acl_conv_w_4d", None)
    if w4 is None:
        # conv1d.weight is [C, 1, 4] or [C, 4] -> transpose to [4, C] bfloat16 contiguous
        w = layer.conv1d.weight
        if w.ndim == 3:
            w = w.reshape((int(w.shape[0]), int(w.shape[2])))
        w4 = w.transpose(0, 1).bfloat16().contiguous().stop_grad()
        jt.sync([w4])
        layer._acl_conv_w_4d = w4
    return w4


def _get_gdn_params_acl(layer):
    p = getattr(layer, "_acl_gdn_params", None)
    if p is None:
        alog = layer.A_log.float32().contiguous().stop_grad()
        dtb = layer.dt_bias.bfloat16().contiguous().stop_grad()
        nw = layer.norm.weight.bfloat16().contiguous().stop_grad()
        eps = float(getattr(layer.norm, "eps", getattr(layer.norm, "variance_epsilon", 1e-6)))
        act = str(getattr(layer.norm, "activation", "silu")).lower()
        gate_sigmoid = 1 if act == "sigmoid" else 0
        jt.sync([alog, dtb, nw])
        p = (alog, dtb, nw, eps, gate_sigmoid)
        layer._acl_gdn_params = p
    return p


def patch_qwen_gdn_acl(module):
    """Intercept QwenGatedDeltaNetAttention on ACL with Ascend C Decode + MIX Cube Chunked Prefill."""
    from jittor.compat.transaction import set_attr
    from .buffers import _acl_active

    if getattr(module, "_jittor_acl_qwen_gdn_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "QwenGatedDeltaNetAttention", None)
    if cls is None:
        return False

    from vllm.forward_context import get_forward_context

    def acl_gdn_forward(self, hidden_states):
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)

        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        attn_metadata = attn_metadata_raw.get(self.prefix) if isinstance(attn_metadata_raw, dict) else None

        H_k = int(self.num_k_heads // self.tp_size)
        H_v = int(self.num_v_heads // self.tp_size)
        num_tokens = int(hidden_states.shape[0])

        if attn_metadata is None:
            # Dummy/profile warmup pass: exercise projections cleanly without touching states
            core_out = jt.zeros((num_tokens, H_v * 128), dtype=hidden_states.dtype)
            out, _ = self.out_proj(core_out)
            return out

        conv_state, ssm_state = _ensure_standalone_gdn_states(self)
        conv_w_4d = _get_conv_w_4d(self)
        a_log, dt_bias, norm_w, eps, gate_sigmoid = _get_gdn_params_acl(self)

        # Ensure contiguous [T, C+V] and [T, 2*Hv]
        if not mixed_qkvz._storage_is_contiguous():
            mixed_qkvz = mixed_qkvz.contiguous()
        if not ba._storage_is_contiguous():
            ba = ba.contiguous()

        num_prefills = int(attn_metadata.num_prefills)
        num_decodes = int(attn_metadata.num_decodes)
        num_actual = int(attn_metadata.num_actual_tokens)
        state_indices = attn_metadata.non_spec_state_indices_tensor

        # Case 1: Pure Decode (ACLGraph-capturable 2-kernel fast path!)
        if num_prefills == 0 and num_decodes > 0:
            n_si = int(state_indices.shape[0])
            if n_si == num_tokens:
                idx_dec = state_indices
                qkvz_d, ba_d = mixed_qkvz, ba
            else:
                n_d = min(num_decodes, n_si, num_tokens)
                idx_dec = state_indices[:n_d]
                qkvz_d = mixed_qkvz[:n_d].contiguous() if n_d < num_tokens else mixed_qkvz
                ba_d = ba[:n_d].contiguous() if n_d < num_tokens else ba
            if str(idx_dec.dtype).removeprefix("torch.") != "int32":
                idx_dec = idx_dec.int32()
            if not idx_dec._storage_is_contiguous():
                idx_dec = idx_dec.contiguous()
            core_out = gdn_decode_fused(
                qkvz_d, ba_d, conv_state, conv_w_4d,
                a_log, dt_bias, norm_w, ssm_state, idx_dec,
                H_k, H_v, eps=eps, gate_sigmoid=gate_sigmoid,
            ).reshape((int(qkvz_d.shape[0]), H_v * 128))
            if int(core_out.shape[0]) < num_tokens:
                core_out = jt.concat([core_out, jt.zeros((num_tokens - int(core_out.shape[0]), H_v * 128), dtype=core_out.dtype)], dim=0)
            # conv1d_update_silu -> gdn_decode_mega -> core_out -> out_proj is already on
            # the live logits DAG, so ACLGraph always retains both state-mutating kernels
            # without emitting 180 extra ReduceSum/Cast side-effect ops per step.
            out, _ = self.out_proj(core_out)
            return out

        # Slice actual tokens for prefill / mixed (padding tokens zeroed at end if any)
        qkvz_act = mixed_qkvz[:num_actual] if num_actual < num_tokens else mixed_qkvz
        ba_act = ba[:num_actual] if num_actual < num_tokens else ba

        def _get_pf_plan(is_mixed):
            qsl = attn_metadata.prefill_query_start_loc
            qsl_src = qsl if qsl is not None else attn_metadata.non_spec_query_start_loc
            pf_idx = attn_metadata.prefill_state_indices
            idx_src = pf_idx if pf_idx is not None else state_indices
            pf_init = attn_metadata.prefill_has_initial_state
            init_src = pf_init if pf_init is not None else attn_metadata.has_initial_state

            # Within a single forward step (same ForwardContext and tensor objects),
            # layers 1..N share the exact prefill plan built by layer 0 with zero
            # D2H .numpy() syncs. Re-entering the same layer recomputes to guard
            # against in-place metadata mutation across steps/tests.
            fast_key = (
                id(forward_context),
                bool(is_mixed),
                id(qsl_src),
                id(idx_src),
                id(init_src),
                int(num_prefills),
                int(num_decodes),
            )
            cached_plan = getattr(attn_metadata, "_jittor_acl_pf_plan", None)
            if (cached_plan is not None
                    and getattr(attn_metadata, "_jittor_acl_pf_fast_key", None) == fast_key):
                seen = getattr(attn_metadata, "_jittor_acl_pf_seen_layers", None)
                if seen is not None and id(self) not in seen:
                    seen.add(id(self))
                    return cached_plan

            cached_sig = getattr(attn_metadata, "_jittor_acl_pf_plan_sig", None)
            if qsl is not None:
                cu_list = [int(v) for v in qsl.numpy().reshape(-1).tolist()][:num_prefills + 1]
            elif is_mixed:
                full_cu = [int(v) for v in attn_metadata.non_spec_query_start_loc.numpy().reshape(-1).tolist()]
                base = full_cu[num_decodes]
                cu_list = [v - base for v in full_cu[num_decodes:num_decodes + num_prefills + 1]]
            else:
                cu_list = [int(v) for v in attn_metadata.non_spec_query_start_loc.numpy().reshape(-1).tolist()][:num_prefills + 1]

            if pf_idx is not None:
                idx_list = [int(v) for v in pf_idx.numpy().reshape(-1).tolist()][:num_prefills]
            elif is_mixed:
                idx_list = [int(v) for v in state_indices[num_decodes:num_decodes + num_prefills].numpy().reshape(-1).tolist()]
            else:
                idx_list = [int(v) for v in state_indices[:num_prefills].numpy().reshape(-1).tolist()]

            if pf_init is not None:
                init_list = [1 if bool(v) else 0 for v in pf_init.numpy().reshape(-1).tolist()][:num_prefills]
            elif attn_metadata.has_initial_state is not None:
                full_init = [1 if bool(v) else 0 for v in attn_metadata.has_initial_state.numpy().reshape(-1).tolist()]
                init_list = full_init[num_decodes:num_decodes + num_prefills] if is_mixed else full_init[:num_prefills]
            else:
                init_list = [0] * num_prefills

            plan_sig = (bool(is_mixed), tuple(cu_list), tuple(idx_list), tuple(init_list))
            if cached_plan is not None and cached_sig == plan_sig:
                attn_metadata._jittor_acl_pf_fast_key = fast_key
                attn_metadata._jittor_acl_pf_seen_layers = {id(self)}
                return cached_plan
            # Replay can reuse the same metadata object with new requests.  The
            # state slot map is part of the plan and must be rebuilt whenever
            # the current request-to-slot binding changes.
            plan = _build_prefill_plan(cu_list, idx_list, init_list)
            attn_metadata._jittor_acl_pf_plan = plan
            attn_metadata._jittor_acl_pf_plan_sig = plan_sig
            attn_metadata._jittor_acl_pf_fast_key = fast_key
            attn_metadata._jittor_acl_pf_seen_layers = {id(self)}
            return plan

        # Case 2: Pure Prefill (V2 fused Ascend C + MIX Cube + cached step plan!)
        if num_prefills > 0 and num_decodes == 0:
            plan = _get_pf_plan(False)
            core_out = gdn_prefill_chunked_v2(
                qkvz_act.contiguous(), ba_act.contiguous(),
                conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
                None, None, None, H_k, H_v, eps=eps, plan=plan, gate_sigmoid=gate_sigmoid,
            ).reshape((num_actual, H_v * 128))
            if num_actual < num_tokens:
                core_out = jt.concat([core_out, jt.zeros((num_tokens - num_actual, H_v * 128), dtype=core_out.dtype)], dim=0)
            _record_gdn_state_side_effect(conv_state, ssm_state)
            out, _ = self.out_proj(core_out)
            return out

        # Case 3: Mixed Decode + Prefill (decode tokens first, then prefill tokens!)
        n_dec_tok = int(attn_metadata.num_decode_tokens)
        idx_dec = state_indices[:num_decodes].int32().contiguous()
        dec_out = gdn_decode_fused(
            qkvz_act[:n_dec_tok].contiguous(), ba_act[:n_dec_tok].contiguous(),
            conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state, idx_dec,
            H_k, H_v, eps=eps, gate_sigmoid=gate_sigmoid,
        ).reshape((n_dec_tok, H_v * 128))

        plan = _get_pf_plan(True)
        pf_out = gdn_prefill_chunked_v2(
            qkvz_act[n_dec_tok:].contiguous(), ba_act[n_dec_tok:].contiguous(),
            conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
            None, None, None,
            H_k, H_v, eps=eps, plan=plan, gate_sigmoid=gate_sigmoid,
        ).reshape((num_actual - n_dec_tok, H_v * 128))

        core_out = jt.concat([dec_out, pf_out], dim=0)
        if num_actual < num_tokens:
            core_out = jt.concat([core_out, jt.zeros((num_tokens - num_actual, H_v * 128), dtype=core_out.dtype)], dim=0)
        _record_gdn_state_side_effect(conv_state, ssm_state)
        out, _ = self.out_proj(core_out)
        return out

    set_attr(cls, "forward_cuda", acl_gdn_forward)
    set_attr(cls, "forward_native", acl_gdn_forward)
    set_attr(module, "_jittor_acl_qwen_gdn_patched", True)
    return True


PATCHES = {
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": patch_qwen_gdn_acl,
}
