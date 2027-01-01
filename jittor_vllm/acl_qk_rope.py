"""Fused 40-AIV Ascend C kernel for Qwen3.5/3.8 Qwen3NextAttention._project_qkv_gate.

Fuses:
  qkv split (q, gate, k, v)
  + Q GemmaRMSNorm (1 + qw)
  + K GemmaRMSNorm (1 + kw)
  + Partial NeoX M-RoPE (1D or 2D interleaved/chunked 3D positions)
into a single ACLGraph-capturable 40-AIV kernel launch per Full-Attention layer.

Uses a vectorized token-batched path (up to 16 heads per contiguous DMA/reduction
burst) for prefill/large batches (T >= 32) and a per-head parallel path for
low-latency decode (T < 32), with explicit cos_sin_cache row-bound guards.
"""
from __future__ import annotations

import os
import jittor as jt
from ._guards import host_numpy

_ASCENDC_SRC = r'''
using namespace AscendC;

__aicore__ inline void load_mrope_cos_sin(
    LocalTensor<float>& cs0,
    LocalTensor<float>& cs1,
    LocalTensor<float>& cs2,
    LocalTensor<float>& vcos,
    LocalTensor<float>& vsin,
    GlobalTensor<float>& g_cs,
    GlobalTensor<int64_t>& g_pos,
    int32_t t,
    int32_t T,
    int32_t cs_rows,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t mrope_interleaved
) {
    constexpr int ROT = 64;
    constexpr int HALF = 32;
    int64_t p0 = g_pos.GetValue(t);
    int64_t p1 = p0;
    int64_t p2 = p0;
    if (pos_ndim == 2) {
        p1 = g_pos.GetValue((int64_t)T + t);
        p2 = g_pos.GetValue((int64_t)2 * T + t);
    }
    if (p0 < 0 || p0 >= (int64_t)cs_rows ||
        p1 < 0 || p1 >= (int64_t)cs_rows ||
        p2 < 0 || p2 >= (int64_t)cs_rows) {
        Duplicate<float>(vcos, 1.0f, HALF);
        Duplicate<float>(vsin, 0.0f, HALF);
        PipeBarrier<PIPE_V>();
        return;
    }
    if (p0 == p1 && p1 == p2) {
        DataCopy(cs0, g_cs[p0 * ROT], ROT);
        PipeBarrier<PIPE_ALL>();
        DataCopy(vcos, cs0[0], HALF);
        DataCopy(vsin, cs0[HALF], HALF);
        PipeBarrier<PIPE_V>();
    } else {
        DataCopy(cs0, g_cs[p0 * ROT], ROT);
        DataCopy(cs1, g_cs[p1 * ROT], ROT);
        DataCopy(cs2, g_cs[p2 * ROT], ROT);
        PipeBarrier<PIPE_ALL>();
        for (int32_t c = 0; c < HALF; ++c) {
            float cv, sv;
            if (mrope_interleaved) {
                if ((c % 3 == 1) && (c < S1 * 3)) {
                    cv = cs1.GetValue(c);
                    sv = cs1.GetValue(HALF + c);
                } else if ((c % 3 == 2) && (c < S2 * 3)) {
                    cv = cs2.GetValue(c);
                    sv = cs2.GetValue(HALF + c);
                } else {
                    cv = cs0.GetValue(c);
                    sv = cs0.GetValue(HALF + c);
                }
            } else {
                int32_t s0 = HALF - S1 - S2;
                if (c < s0) {
                    cv = cs0.GetValue(c);
                    sv = cs0.GetValue(HALF + c);
                } else if (c < s0 + S1) {
                    cv = cs1.GetValue(c);
                    sv = cs1.GetValue(HALF + c);
                } else {
                    cv = cs2.GetValue(c);
                    sv = cs2.GetValue(HALF + c);
                }
            }
            vcos.SetValue(c, cv);
            vsin.SetValue(c, sv);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Per-head parallel kernel for decode / small batches (T < 32): maximizes core utilization.
extern "C" __global__ __aicore__ void acl_fused_qk_norm_rope_gate_d256_r64_kernel(
    GM_ADDR qkv_gm,
    GM_ADDR qw_gm,
    GM_ADDR kw_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR q_out_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    GM_ADDR gate_out_gm,
    int32_t T,
    int32_t HQ,
    int32_t HKV,
    int32_t cs_rows,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t mrope_interleaved,
    float eps
) {
    constexpr int D = 256;
    constexpr int ROT = 64;
    constexpr int HALF = 32;
    if (T <= 0 || HQ <= 0 || HKV <= 0 || cs_rows <= 0) return;
    int32_t total_heads = HQ + HKV;
    int64_t qkv_stride = (int64_t)(2 * HQ + 2 * HKV) * D;
    int64_t q_stride = (int64_t)HQ * D;
    int64_t kv_stride = (int64_t)HKV * D;

    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total_work = T * total_heads;
    int32_t per = (total_work + nblk - 1) / nblk;
    int32_t w_start = bid * per;
    int32_t w_end = w_start + per;
    if (w_end > total_work) w_end = total_work;
    if (w_start >= w_end) return;

    GlobalTensor<bfloat16_t> g_qkv, g_qw, g_kw, g_qout, g_kout, g_vout, g_gout;
    GlobalTensor<float> g_cs;
    GlobalTensor<int64_t> g_pos;
    g_qkv.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_gm);
    g_qw.SetGlobalBuffer((__gm__ bfloat16_t*)qw_gm);
    g_kw.SetGlobalBuffer((__gm__ bfloat16_t*)kw_gm);
    g_cs.SetGlobalBuffer((__gm__ float*)cos_sin_gm);
    g_pos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    g_qout.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_gm);
    g_kout.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_gm);
    g_vout.SetGlobalBuffer((__gm__ bfloat16_t*)v_out_gm);
    g_gout.SetGlobalBuffer((__gm__ bfloat16_t*)gate_out_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_qw_bf, ub_kw_bf, ub_qw, ub_kw;
    TBuf<TPosition::VECCALC> ub_in1, ub_in2, ub_x, ub_sq, ub_tmp, ub_out_bf;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_cos, ub_sin, ub_rot1, ub_rot2;
    TBuf<TPosition::VECCALC> ub_red;

    pipe.InitBuffer(ub_qw_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_kw_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_qw, D * sizeof(float));
    pipe.InitBuffer(ub_kw, D * sizeof(float));
    pipe.InitBuffer(ub_in1, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_in2, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_x, D * sizeof(float));
    pipe.InitBuffer(ub_sq, D * sizeof(float));
    pipe.InitBuffer(ub_tmp, D * sizeof(float));
    pipe.InitBuffer(ub_out_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_cs0, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs1, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs2, ROT * sizeof(float));
    pipe.InitBuffer(ub_cos, HALF * sizeof(float));
    pipe.InitBuffer(ub_sin, HALF * sizeof(float));
    pipe.InitBuffer(ub_rot1, HALF * sizeof(float));
    pipe.InitBuffer(ub_rot2, HALF * sizeof(float));
    pipe.InitBuffer(ub_red, 64 * sizeof(float));

    LocalTensor<bfloat16_t> qw_bf = ub_qw_bf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> kw_bf = ub_kw_bf.Get<bfloat16_t>();
    LocalTensor<float> qw = ub_qw.Get<float>();
    LocalTensor<float> kw = ub_kw.Get<float>();
    LocalTensor<bfloat16_t> in1 = ub_in1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> in2 = ub_in2.Get<bfloat16_t>();
    LocalTensor<float> xf = ub_x.Get<float>();
    LocalTensor<float> sq = ub_sq.Get<float>();
    LocalTensor<float> tmp = ub_tmp.Get<float>();
    LocalTensor<bfloat16_t> out_bf = ub_out_bf.Get<bfloat16_t>();
    LocalTensor<float> cs0 = ub_cs0.Get<float>();
    LocalTensor<float> cs1 = ub_cs1.Get<float>();
    LocalTensor<float> cs2 = ub_cs2.Get<float>();
    LocalTensor<float> vcos = ub_cos.Get<float>();
    LocalTensor<float> vsin = ub_sin.Get<float>();
    LocalTensor<float> rot1 = ub_rot1.Get<float>();
    LocalTensor<float> rot2 = ub_rot2.Get<float>();
    LocalTensor<float> red = ub_red.Get<float>();

    DataCopy(qw_bf, g_qw[0], D);
    DataCopy(kw_bf, g_kw[0], D);
    PipeBarrier<PIPE_ALL>();
    Cast(qw, qw_bf, RoundMode::CAST_NONE, D);
    Cast(kw, kw_bf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Adds(qw, qw, 1.0f, D);
    Adds(kw, kw, 1.0f, D);
    PipeBarrier<PIPE_V>();

    int32_t cached_t = -1;
    const float inv_d = 1.0f / 256.0f;

    for (int32_t w = w_start; w < w_end; ++w) {
        int32_t t = w / total_heads;
        int32_t h = w - t * total_heads;

        if (t != cached_t) {
            load_mrope_cos_sin(cs0, cs1, cs2, vcos, vsin, g_cs, g_pos,
                               t, T, cs_rows, pos_ndim, S1, S2, mrope_interleaved);
            cached_t = t;
        }

        int64_t row_off = (int64_t)t * qkv_stride;
        bool is_q = (h < HQ);
        if (is_q) {
            int64_t q_off = row_off + (int64_t)(2 * h) * D;
            DataCopy(in1, g_qkv[q_off], D);
            DataCopy(in2, g_qkv[q_off + D], D);
        } else {
            int32_t kh = h - HQ;
            int64_t k_off = row_off + (int64_t)(2 * HQ + kh) * D;
            int64_t v_off = row_off + (int64_t)(2 * HQ + HKV + kh) * D;
            DataCopy(in1, g_qkv[k_off], D);
            DataCopy(in2, g_qkv[v_off], D);
        }
        PipeBarrier<PIPE_ALL>();

        if (is_q) {
            DataCopy(g_gout[(int64_t)t * q_stride + (int64_t)h * D], in2, D);
        } else {
            int32_t kh = h - HQ;
            DataCopy(g_vout[(int64_t)t * kv_stride + (int64_t)kh * D], in2, D);
        }

        Cast(xf, in1, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(sq, xf, xf, D);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(red, sq, 64, 4, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        float sum_sq = red.GetValue(0) + red.GetValue(1) + red.GetValue(2) + red.GetValue(3);
        float inv_rms = 1.0f / sqrt(sum_sq * inv_d + eps);
        Muls(xf, xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        if (is_q) {
            Mul(xf, xf, qw, D);
        } else {
            Mul(xf, xf, kw, D);
        }
        PipeBarrier<PIPE_V>();
        Cast(out_bf, xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(xf, out_bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        LocalTensor<float> x0 = xf[0];
        LocalTensor<float> x1 = xf[HALF];
        Mul(rot1, x0, vcos, HALF);
        Mul(rot2, x1, vsin, HALF);
        Mul(tmp[0], x1, vcos, HALF);
        Mul(tmp[HALF], x0, vsin, HALF);
        PipeBarrier<PIPE_V>();
        Sub(x0, rot1, rot2, HALF);
        Add(x1, tmp[0], tmp[HALF], HALF);
        PipeBarrier<PIPE_V>();

        Cast(out_bf, xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        if (is_q) {
            DataCopy(g_qout[(int64_t)t * q_stride + (int64_t)h * D], out_bf, D);
        } else {
            int32_t kh = h - HQ;
            DataCopy(g_kout[(int64_t)t * kv_stride + (int64_t)kh * D], out_bf, D);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Vectorized token-batched kernel for prefill / large batches (T >= 32):
// Processes up to H_TILE=16 heads per token in a single contiguous DMA + WholeReduceSum burst,
// cutting per-token PIPE_ALL stalls and tiny 512B DMAs by ~10x.
extern "C" __global__ __aicore__ void acl_fused_qk_norm_rope_gate_d256_r64_batched_kernel(
    GM_ADDR qkv_gm,
    GM_ADDR qw_gm,
    GM_ADDR kw_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR q_out_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    GM_ADDR gate_out_gm,
    int32_t T,
    int32_t HQ,
    int32_t HKV,
    int32_t cs_rows,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t mrope_interleaved,
    float eps
) {
    constexpr int D = 256;
    constexpr int ROT = 64;
    constexpr int HALF = 32;
    constexpr int H_TILE = 16;
    constexpr int TILE_ELEMS = H_TILE * D; // 4096 elems
    if (T <= 0 || HQ <= 0 || HKV <= 0 || cs_rows <= 0) return;

    int64_t qkv_stride = (int64_t)(2 * HQ + 2 * HKV) * D;
    int64_t q_stride = (int64_t)HQ * D;
    int64_t kv_stride = (int64_t)HKV * D;

    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t t_start = bid * per;
    int32_t t_end = t_start + per;
    if (t_end > T) t_end = T;
    if (t_start >= t_end) return;

    GlobalTensor<bfloat16_t> g_qkv, g_qw, g_kw, g_qout, g_kout, g_vout, g_gout;
    GlobalTensor<float> g_cs;
    GlobalTensor<int64_t> g_pos;
    g_qkv.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_gm);
    g_qw.SetGlobalBuffer((__gm__ bfloat16_t*)qw_gm);
    g_kw.SetGlobalBuffer((__gm__ bfloat16_t*)kw_gm);
    g_cs.SetGlobalBuffer((__gm__ float*)cos_sin_gm);
    g_pos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    g_qout.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_gm);
    g_kout.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_gm);
    g_vout.SetGlobalBuffer((__gm__ bfloat16_t*)v_out_gm);
    g_gout.SetGlobalBuffer((__gm__ bfloat16_t*)gate_out_gm);

    // Total UB footprint: ~64 KB (well within 192 KB).
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_qw_bf, ub_kw_bf, ub_qw, ub_kw;
    TBuf<TPosition::VECCALC> ub_in1, ub_in2, ub_x, ub_sq;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_cos, ub_sin;
    TBuf<TPosition::VECCALC> ub_rot1, ub_rot2, ub_tmp1, ub_tmp2, ub_red;

    pipe.InitBuffer(ub_qw_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_kw_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_qw, D * sizeof(float));
    pipe.InitBuffer(ub_kw, D * sizeof(float));
    pipe.InitBuffer(ub_in1, TILE_ELEMS * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(ub_in2, TILE_ELEMS * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(ub_x, TILE_ELEMS * sizeof(float));        // 16 KB
    pipe.InitBuffer(ub_sq, TILE_ELEMS * sizeof(float));       // 16 KB
    pipe.InitBuffer(ub_cs0, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs1, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs2, ROT * sizeof(float));
    pipe.InitBuffer(ub_cos, HALF * sizeof(float));
    pipe.InitBuffer(ub_sin, HALF * sizeof(float));
    pipe.InitBuffer(ub_rot1, H_TILE * HALF * sizeof(float));  // 2 KB
    pipe.InitBuffer(ub_rot2, H_TILE * HALF * sizeof(float));  // 2 KB
    pipe.InitBuffer(ub_tmp1, H_TILE * HALF * sizeof(float));  // 2 KB
    pipe.InitBuffer(ub_tmp2, H_TILE * HALF * sizeof(float));  // 2 KB
    pipe.InitBuffer(ub_red, 128 * sizeof(float));

    LocalTensor<bfloat16_t> qw_bf = ub_qw_bf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> kw_bf = ub_kw_bf.Get<bfloat16_t>();
    LocalTensor<float> qw = ub_qw.Get<float>();
    LocalTensor<float> kw = ub_kw.Get<float>();
    LocalTensor<bfloat16_t> in1 = ub_in1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> in2 = ub_in2.Get<bfloat16_t>();
    LocalTensor<float> xf = ub_x.Get<float>();
    LocalTensor<float> sq = ub_sq.Get<float>();
    LocalTensor<float> cs0 = ub_cs0.Get<float>();
    LocalTensor<float> cs1 = ub_cs1.Get<float>();
    LocalTensor<float> cs2 = ub_cs2.Get<float>();
    LocalTensor<float> vcos = ub_cos.Get<float>();
    LocalTensor<float> vsin = ub_sin.Get<float>();
    LocalTensor<float> rot1 = ub_rot1.Get<float>();
    LocalTensor<float> rot2 = ub_rot2.Get<float>();
    LocalTensor<float> tmp1 = ub_tmp1.Get<float>();
    LocalTensor<float> tmp2 = ub_tmp2.Get<float>();
    LocalTensor<float> red = ub_red.Get<float>();

    DataCopy(qw_bf, g_qw[0], D);
    DataCopy(kw_bf, g_kw[0], D);
    PipeBarrier<PIPE_ALL>();
    Cast(qw, qw_bf, RoundMode::CAST_NONE, D);
    Cast(kw, kw_bf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Adds(qw, qw, 1.0f, D);
    Adds(kw, kw, 1.0f, D);
    PipeBarrier<PIPE_V>();

    const float inv_d = 1.0f / 256.0f;

    for (int32_t t = t_start; t < t_end; ++t) {
        load_mrope_cos_sin(cs0, cs1, cs2, vcos, vsin, g_cs, g_pos,
                           t, T, cs_rows, pos_ndim, S1, S2, mrope_interleaved);
        int64_t row_off = (int64_t)t * qkv_stride;

        // 1. Batched Q + Gate (up to 16 heads per burst)
        for (int32_t h0 = 0; h0 < HQ; h0 += H_TILE) {
            int32_t nh = HQ - h0;
            if (nh > H_TILE) nh = H_TILE;
            int32_t ne = nh * D;
            int64_t q_in_off = row_off + (int64_t)(2 * h0) * D;
            int64_t q_out_off = (int64_t)t * q_stride + (int64_t)h0 * D;

            DataCopyParams cp_qg;
            cp_qg.blockCount = (uint16_t)nh;
            cp_qg.blockLen = 16;   // 256 bf16 = 512 B = 16 * 32B
            cp_qg.srcStride = 16;  // skip interleaved 256 bf16 partner head
            cp_qg.dstStride = 0;
            DataCopy(in1, g_qkv[q_in_off], cp_qg);
            DataCopy(in2, g_qkv[q_in_off + D], cp_qg);
            PipeBarrier<PIPE_ALL>();

            // Emit Gate contiguous burst while computing Q RMSNorm + M-RoPE
            DataCopy(g_gout[q_out_off], in2, ne);

            Cast(xf, in1, RoundMode::CAST_NONE, ne);
            PipeBarrier<PIPE_V>();
            Mul(sq, xf, xf, ne);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red, sq, 64, nh * 4, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < nh; ++i) {
                float sum_sq = red.GetValue(4 * i) + red.GetValue(4 * i + 1)
                             + red.GetValue(4 * i + 2) + red.GetValue(4 * i + 3);
                float inv_rms = 1.0f / sqrt(sum_sq * inv_d + eps);
                Muls(xf[i * D], xf[i * D], inv_rms, D);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < nh; ++i) {
                Mul(xf[i * D], xf[i * D], qw, D);
            }
            PipeBarrier<PIPE_V>();
            Cast(in1, xf, RoundMode::CAST_RINT, ne);
            PipeBarrier<PIPE_V>();
            Cast(xf, in1, RoundMode::CAST_NONE, ne);
            PipeBarrier<PIPE_V>();

            for (int32_t i = 0; i < nh; ++i) {
                int32_t base = i * D;
                int32_t rbase = i * HALF;
                Mul(rot1[rbase], xf[base], vcos, HALF);
                Mul(rot2[rbase], xf[base + HALF], vsin, HALF);
                Mul(tmp1[rbase], xf[base + HALF], vcos, HALF);
                Mul(tmp2[rbase], xf[base], vsin, HALF);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < nh; ++i) {
                int32_t base = i * D;
                int32_t rbase = i * HALF;
                Sub(xf[base], rot1[rbase], rot2[rbase], HALF);
                Add(xf[base + HALF], tmp1[rbase], tmp2[rbase], HALF);
            }
            PipeBarrier<PIPE_V>();

            Cast(in1, xf, RoundMode::CAST_RINT, ne);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_qout[q_out_off], in1, ne);
            PipeBarrier<PIPE_ALL>();
        }

        // 2. Batched K + V (contiguous slices in g_qkv)
        for (int32_t kh0 = 0; kh0 < HKV; kh0 += H_TILE) {
            int32_t nk = HKV - kh0;
            if (nk > H_TILE) nk = H_TILE;
            int32_t ne = nk * D;
            int64_t k_in_off = row_off + (int64_t)(2 * HQ + kh0) * D;
            int64_t v_in_off = row_off + (int64_t)(2 * HQ + HKV + kh0) * D;
            int64_t kv_out_off = (int64_t)t * kv_stride + (int64_t)kh0 * D;

            DataCopy(in1, g_qkv[k_in_off], ne);
            DataCopy(in2, g_qkv[v_in_off], ne);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_vout[kv_out_off], in2, ne);

            Cast(xf, in1, RoundMode::CAST_NONE, ne);
            PipeBarrier<PIPE_V>();
            Mul(sq, xf, xf, ne);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red, sq, 64, nk * 4, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < nk; ++i) {
                float sum_sq = red.GetValue(4 * i) + red.GetValue(4 * i + 1)
                             + red.GetValue(4 * i + 2) + red.GetValue(4 * i + 3);
                float inv_rms = 1.0f / sqrt(sum_sq * inv_d + eps);
                Muls(xf[i * D], xf[i * D], inv_rms, D);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < nk; ++i) {
                Mul(xf[i * D], xf[i * D], kw, D);
            }
            PipeBarrier<PIPE_V>();
            Cast(in1, xf, RoundMode::CAST_RINT, ne);
            PipeBarrier<PIPE_V>();
            Cast(xf, in1, RoundMode::CAST_NONE, ne);
            PipeBarrier<PIPE_V>();

            for (int32_t i = 0; i < nk; ++i) {
                int32_t base = i * D;
                int32_t rbase = i * HALF;
                Mul(rot1[rbase], xf[base], vcos, HALF);
                Mul(rot2[rbase], xf[base + HALF], vsin, HALF);
                Mul(tmp1[rbase], xf[base + HALF], vcos, HALF);
                Mul(tmp2[rbase], xf[base], vsin, HALF);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < nk; ++i) {
                int32_t base = i * D;
                int32_t rbase = i * HALF;
                Sub(xf[base], rot1[rbase], rot2[rbase], HALF);
                Add(xf[base + HALF], tmp1[rbase], tmp2[rbase], HALF);
            }
            PipeBarrier<PIPE_V>();

            Cast(in1, xf, RoundMode::CAST_RINT, ne);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_kout[kv_out_off], in1, ne);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" void acl_fused_qk_norm_rope_gate_d256_r64_launch(
    void* qkv, void* qw, void* kw, void* cs, void* pos,
    void* qout, void* kout, void* vout, void* gout,
    int32_t T, int32_t HQ, int32_t HKV, int32_t cs_rows, int32_t pos_ndim,
    int32_t S1, int32_t S2, int32_t mrope_interleaved,
    float eps, uint32_t cores, int32_t use_batched, void* stream
) {
    if (T <= 0 || HQ <= 0 || HKV <= 0 || cs_rows <= 0 || cores == 0u) return;
    if (use_batched && T >= 32) {
        uint32_t nblk = (static_cast<uint32_t>(T) < cores) ? static_cast<uint32_t>(T) : cores;
        acl_fused_qk_norm_rope_gate_d256_r64_batched_kernel<<<nblk, nullptr, stream>>>(
            (GM_ADDR)qkv, (GM_ADDR)qw, (GM_ADDR)kw, (GM_ADDR)cs, (GM_ADDR)pos,
            (GM_ADDR)qout, (GM_ADDR)kout, (GM_ADDR)vout, (GM_ADDR)gout,
            T, HQ, HKV, cs_rows, pos_ndim, S1, S2, mrope_interleaved, eps
        );
    } else {
        uint64_t total_work = static_cast<uint64_t>(T) * static_cast<uint64_t>(HQ + HKV);
        uint32_t nblk = (total_work < static_cast<uint64_t>(cores))
            ? static_cast<uint32_t>(total_work) : cores;
        if (nblk < 1u) nblk = 1u;
        acl_fused_qk_norm_rope_gate_d256_r64_kernel<<<nblk, nullptr, stream>>>(
            (GM_ADDR)qkv, (GM_ADDR)qw, (GM_ADDR)kw, (GM_ADDR)cs, (GM_ADDR)pos,
            (GM_ADDR)qout, (GM_ADDR)kout, (GM_ADDR)vout, (GM_ADDR)gout,
            T, HQ, HKV, cs_rows, pos_ndim, S1, S2, mrope_interleaved, eps
        );
    }
}
'''

_HOST_HEADER = (r"""
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
namespace jittor { namespace {
using QkRopeFn = void (*)(
    void*, void*, void*, void*, void*,
    void*, void*, void*, void*,
    int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t,
    float, uint32_t, int32_t, void*);
static const string& jt_qk_rope_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <cstdint>\n"
        + string("#") + "include <cmath>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static QkRopeFn jt_qk_rope_fn() {
    static QkRopeFn fn = reinterpret_cast<QkRopeFn>(
        acl_compile_ascendc_kernel("acl_asc_qk_rope_v3", jt_qk_rope_src(), "acl_fused_qk_norm_rope_gate_d256_r64_launch"));
    return fn;
}
}}
""".replace("__SRC__", _ASCENDC_SRC))

_SRC_TMPL = """
    auto fn = jt_qk_rope_fn();
    CHECK(fn != nullptr) << "AscendC fused_qk_norm_rope_gate compile failed";
    int32_t T = static_cast<int32_t>(in0->shape[0]);
    int32_t cs_rows = static_cast<int32_t>(in3->shape[0]);
    int32_t pos_ndim = static_cast<int32_t>(in4->shape.size());
    int32_t use_batched = static_cast<int32_t>(this->data.at("use_batched"));
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p,
       out0_p, out1_p, out2_p, out3_p,
       T, {hq}, {hkv}, cs_rows, pos_ndim, {s1}, {s2}, {interleaved},
       {eps_lit}f, cores, use_batched, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_SRC_CACHE = {}


def acl_fused_qk_rmsnorm_rope_gate(
    qkv: jt.Var,
    qw: jt.Var,
    kw: jt.Var,
    cos_sin_f32: jt.Var,
    positions: jt.Var,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int = 256,
    rotary_dim: int = 64,
    eps: float = 1e-6,
    mrope_section=(11, 11, 10),
    mrope_interleaved: bool = True,
    max_position_hint: int | None = None,
    pos_bounds_cache_owner=None,
):
    if head_dim != 256 or rotary_dim != 64:
        raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate requires head_dim=256, rotary_dim=64, got {(head_dim, rotary_dim)}")
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    if hq <= 0 or hkv <= 0:
        raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate requires positive head counts, got hq={hq}, hkv={hkv}")
    qkv_dt = str(qkv.dtype).removeprefix("torch.")
    if qkv_dt != "bfloat16":
        raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate requires bfloat16 qkv, got {qkv.dtype}")
    if len(qkv.shape) != 2 or int(qkv.shape[1]) != (2 * hq + 2 * hkv) * head_dim:
        raise ValueError(
            f"acl_fused_qk_rmsnorm_rope_gate invalid qkv shape {tuple(qkv.shape)} "
            f"for hq={hq}, hkv={hkv}, head_dim={head_dim}"
        )
    for w_name, w_var in (("qw", qw), ("kw", kw)):
        w_dt = str(w_var.dtype).removeprefix("torch.")
        w_n = int(w_var.numel()) if hasattr(w_var, "numel") else int(w_var.shape[0]) if len(w_var.shape) == 1 else -1
        if w_dt != "bfloat16" or len(w_var.shape) != 1 or w_n != head_dim:
            raise ValueError(
                f"acl_fused_qk_rmsnorm_rope_gate requires 1D bfloat16 {w_name} of length {head_dim}, "
                f"got shape={tuple(w_var.shape)} dtype={w_var.dtype}"
            )
    cs_dt = str(cos_sin_f32.dtype).removeprefix("torch.")
    if cs_dt != "float32":
        raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate requires float32 cos_sin_f32, got {cos_sin_f32.dtype}")
    if len(cos_sin_f32.shape) != 2 or int(cos_sin_f32.shape[0]) <= 0 or int(cos_sin_f32.shape[1]) != rotary_dim:
        raise ValueError(
            f"acl_fused_qk_rmsnorm_rope_gate invalid cos_sin_f32 shape {tuple(cos_sin_f32.shape)}"
        )
    pos_dt = str(positions.dtype).removeprefix("torch.")
    if pos_dt not in ("int64", "int32", "int16", "int8", "uint8"):
        raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate requires integer positions, got {positions.dtype}")
    T = int(qkv.shape[0])
    cs_rows = int(cos_sin_f32.shape[0])
    if len(positions.shape) == 1:
        if int(positions.shape[0]) < T:
            raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate positions too short: {tuple(positions.shape)} < {T}")
        if int(positions.shape[0]) != T:
            positions = positions[:T]
    elif len(positions.shape) == 2 and int(positions.shape[0]) == 3:
        if int(positions.shape[1]) < T:
            raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate 2D positions too short: {tuple(positions.shape)} < {T}")
        if int(positions.shape[1]) != T:
            positions = positions[:, :T]
    else:
        raise ValueError(f"acl_fused_qk_rmsnorm_rope_gate unsupported positions shape: {tuple(positions.shape)}")

    if T == 0:
        return (
            jt.empty((0, hq * head_dim), dtype="bfloat16"),
            jt.empty((0, hkv * head_dim), dtype="bfloat16"),
            jt.empty((0, hkv * head_dim), dtype="bfloat16"),
            jt.empty((0, hq * head_dim), dtype="bfloat16"),
        )

    if max_position_hint is not None:
        mp = int(max_position_hint)
        if mp < 0 or mp >= cs_rows:
            raise ValueError(
                f"acl_fused_qk_rmsnorm_rope_gate position bound {mp} out of cos_sin_cache rows [0, {cs_rows})"
            )
    keep_graph = int(getattr(getattr(jt, "flags", None), "keep_graph", 0) or 0)
    if keep_graph == 0 and hasattr(positions, "numpy"):
        pos_ver_fn = getattr(positions, "_saved_storage_version", None)
        _raw_pv = pos_ver_fn() if callable(pos_ver_fn) else getattr(positions, "_version", None)
        pos_ver = tuple(_raw_pv) if isinstance(_raw_pv, (tuple, list)) else _raw_pv
        if pos_ver is not None and pos_ver != ():
            pos_hgen = int(getattr(positions, "_acl_h2d_write_gen", 0))
            pos_sig = (id(positions), getattr(positions, "var_ptr", None), tuple(int(d) for d in positions.shape), pos_ver, pos_hgen)
            cached_b = getattr(positions, "_acl_qk_rope_pos_bounds", None)
            if not (cached_b is not None and cached_b[0] == pos_sig):
                cached_b = getattr(pos_bounds_cache_owner, "_acl_qk_rope_pos_bounds", None) if pos_bounds_cache_owner is not None else None
        else:
            pos_sig = None
            cached_b = None
        if pos_sig is not None and cached_b is not None and cached_b[0] == pos_sig:
            p_min, p_max = cached_b[1], cached_b[2]
        else:
            pos_np = host_numpy(positions)
            if pos_np.size > 0:
                p_min = int(pos_np.min())
                p_max = int(pos_np.max())
            else:
                p_min, p_max = 0, -1
            if pos_sig is not None and pos_bounds_cache_owner is not None:
                try:
                    pos_bounds_cache_owner._acl_qk_rope_pos_bounds = (pos_sig, p_min, p_max)
                except Exception:
                    pass
        if p_max >= p_min and (p_min < 0 or p_max >= cs_rows):
            raise ValueError(
                f"acl_fused_qk_rmsnorm_rope_gate positions [{p_min}, {p_max}] "
                f"out of cos_sin_cache rows [0, {cs_rows})"
            )

    s1 = int(mrope_section[1]) if mrope_section else 0
    s2 = int(mrope_section[2]) if mrope_section else 0
    inter = 1 if mrope_interleaved else 0
    key = (hq, hkv, s1, s2, inter, float(eps))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = _SRC_TMPL.format(
            hq=hq, hkv=hkv,
            s1=s1, s2=s2, interleaved=inter, eps_lit=f"{float(eps):.9g}",
        )
        _SRC_CACHE[key] = src
    if hasattr(qkv, "_storage_is_contiguous") and not qkv._storage_is_contiguous():
        qkv = qkv.contiguous()
    if hasattr(qw, "_storage_is_contiguous") and not qw._storage_is_contiguous():
        qw = qw.contiguous()
    if hasattr(kw, "_storage_is_contiguous") and not kw._storage_is_contiguous():
        kw = kw.contiguous()
    if hasattr(cos_sin_f32, "_storage_is_contiguous") and not cos_sin_f32._storage_is_contiguous():
        cos_sin_f32 = cos_sin_f32.contiguous()
    if pos_dt != "int64":
        positions = positions.int64()
    if hasattr(positions, "_storage_is_contiguous") and not positions._storage_is_contiguous():
        positions = positions.contiguous()
    use_batched = 0 if os.environ.get("JITTOR_VLLM_ACL_QK_ROPE_BATCHED", "1") == "0" else 1
    return jt.code(
        [(T, hq * head_dim), (T, hkv * head_dim),
         (T, hkv * head_dim), (T, hq * head_dim)],
        ["bfloat16", "bfloat16", "bfloat16", "bfloat16"],
        [qkv, qw, kw, cos_sin_f32, positions],
        cuda_header=_HOST_HEADER,
        cuda_src=src,
        data={"use_batched": float(use_batched)},
        backend="acl",
    )
