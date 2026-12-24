"""Ascend 910B3 40-AIV fused HyperConnection kernels for Qwen4Exp / Qwen4Moe.

Replaces the 5 Triton kernels in vllm/models/qwen4_exp/amd/ops/hc.py:
  - grouped_gemma_rmsnorm(x, weight, eps, num_groups)
  - hc_silu(x, hc_count)
  - hc_gate_mix(x, gate, hc_count)
  - hc_combine(residual, block_output, injection_logits, hc_count)
  - hc_combine_norm(residual, block_output, injection_logits, weight, eps, hc_count)

All kernels run in FP32 accumulation with exact BF16 rounding between combine
and RMSNorm in hc_combine_norm (matching the unfused combine -> RMSNorm boundary),
and are 100% ACLGraph-capturable.
"""
from __future__ import annotations

import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active

_ASCENDC_SRC = r"""
using namespace AscendC;

// Tile size in elements for large group dimensions (2048 fits in 1 tile of 2048 -> 8KB FP32).
constexpr int HC_TILE = 2048;

// 1. grouped_gemma_rmsnorm: x [N, HC*H], w [HC*H] or [H] -> y [N, HC*H] (bf16)
extern "C" __global__ __aicore__ void acl_hc_grouped_gemma_rmsnorm_kernel(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR y_gm,
    int32_t N,
    int32_t H,
    int32_t HC,
    int32_t w_shared,
    float eps
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total = N * HC;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gx, gw, gy;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gw.SetGlobalBuffer((__gm__ bfloat16_t*)w_gm);
    gy.SetGlobalBuffer((__gm__ bfloat16_t*)y_gm);

    TPipe pipe;
    int32_t tile = (H <= HC_TILE) ? ((H + 15) / 16 * 16) : HC_TILE;
    TBuf<TPosition::VECCALC> ub_xbf, ub_wbf, ub_xf, ub_wf, ub_sq, ub_red, ub_ybf;
    pipe.InitBuffer(ub_xbf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_wbf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_xf, tile * sizeof(float));
    pipe.InitBuffer(ub_wf, tile * sizeof(float));
    pipe.InitBuffer(ub_sq, tile * sizeof(float));
    pipe.InitBuffer(ub_red, 64 * sizeof(float));
    pipe.InitBuffer(ub_ybf, tile * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> lxbf = ub_xbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lwbf = ub_wbf.Get<bfloat16_t>();
    LocalTensor<float> lxf = ub_xf.Get<float>();
    LocalTensor<float> lwf = ub_wf.Get<float>();
    LocalTensor<float> lsq = ub_sq.Get<float>();
    LocalTensor<float> lred = ub_red.Get<float>();
    LocalTensor<bfloat16_t> lybf = ub_ybf.Get<bfloat16_t>();

    if (H <= HC_TILE) {
        // Fast single-pass UB-resident path (H=2048 in Qwen4)
        for (int32_t idx = s; idx < e; ++idx) {
            int32_t g = idx % HC;
            int64_t xoff = (int64_t)idx * H;
            int64_t woff = w_shared ? 0 : ((int64_t)g * H);
            DataCopy(lxbf, gx[xoff], H);
            DataCopy(lwbf, gw[woff], H);
            PipeBarrier<PIPE_ALL>();
            Cast(lxf, lxbf, RoundMode::CAST_NONE, H);
            Cast(lwf, lwbf, RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
            Mul(lsq, lxf, lxf, H);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(lred, lsq, lsq, H);
            PipeBarrier<PIPE_ALL>();
            float ss = lred.GetValue(0);
            lred.SetValue(0, ss / (float)H + eps);
            PipeBarrier<PIPE_ALL>();
            Sqrt(lred, lred, 8);
            PipeBarrier<PIPE_ALL>();
            float rrms = 1.0f / lred.GetValue(0);
            Muls(lxf, lxf, rrms, H);
            PipeBarrier<PIPE_V>();
            Mul(lsq, lxf, lwf, H);
            PipeBarrier<PIPE_V>();
            Add(lxf, lxf, lsq, H);
            PipeBarrier<PIPE_V>();
            Cast(lybf, lxf, RoundMode::CAST_RINT, H);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gy[xoff], lybf, H);
            PipeBarrier<PIPE_ALL>();
        }
    } else {
        for (int32_t idx = s; idx < e; ++idx) {
            int32_t g = idx % HC;
            int64_t xoff = (int64_t)idx * H;
            int64_t woff = w_shared ? 0 : ((int64_t)g * H);
            float ss = 0.0f;
            for (int32_t d = 0; d < H; d += HC_TILE) {
                int32_t len = (H - d < HC_TILE) ? (H - d) : HC_TILE;
                DataCopy(lxbf, gx[xoff + d], len);
                PipeBarrier<PIPE_ALL>();
                Cast(lxf, lxbf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Mul(lsq, lxf, lxf, len);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(lred, lsq, lsq, len);
                PipeBarrier<PIPE_ALL>();
                ss += lred.GetValue(0);
            }
            lred.SetValue(0, ss / (float)H + eps);
            PipeBarrier<PIPE_ALL>();
            Sqrt(lred, lred, 8);
            PipeBarrier<PIPE_ALL>();
            float rrms = 1.0f / lred.GetValue(0);
            for (int32_t d = 0; d < H; d += HC_TILE) {
                int32_t len = (H - d < HC_TILE) ? (H - d) : HC_TILE;
                DataCopy(lxbf, gx[xoff + d], len);
                DataCopy(lwbf, gw[woff + d], len);
                PipeBarrier<PIPE_ALL>();
                Cast(lxf, lxbf, RoundMode::CAST_NONE, len);
                Cast(lwf, lwbf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Muls(lxf, lxf, rrms, len);
                PipeBarrier<PIPE_V>();
                Mul(lsq, lxf, lwf, len);
                PipeBarrier<PIPE_V>();
                Add(lxf, lxf, lsq, len);
                PipeBarrier<PIPE_V>();
                Cast(lybf, lxf, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gy[xoff + d], lybf, len);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// 2. hc_silu: x [N, D] (stride_x) -> y [N, D] (bf16), y = (x/HC) * sigmoid(x/HC)
extern "C" __global__ __aicore__ void acl_hc_silu_kernel(
    GM_ADDR x_gm,
    GM_ADDR y_gm,
    int32_t N,
    int32_t D,
    int32_t stride_x,
    float inv_hc
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (N + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > N) e = N;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gx, gy;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gy.SetGlobalBuffer((__gm__ bfloat16_t*)y_gm);

    TPipe pipe;
    int32_t tile = (D <= HC_TILE) ? ((D + 15) / 16 * 16) : HC_TILE;
    TBuf<TPosition::VECCALC> ub_xbf, ub_xf, ub_tmp, ub_ybf;
    pipe.InitBuffer(ub_xbf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_xf, tile * sizeof(float));
    pipe.InitBuffer(ub_tmp, tile * sizeof(float));
    pipe.InitBuffer(ub_ybf, tile * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> lxbf = ub_xbf.Get<bfloat16_t>();
    LocalTensor<float> lxf = ub_xf.Get<float>();
    LocalTensor<float> ltmp = ub_tmp.Get<float>();
    LocalTensor<bfloat16_t> lybf = ub_ybf.Get<bfloat16_t>();

    for (int32_t r = s; r < e; ++r) {
        int64_t xrow = (int64_t)r * stride_x;
        int64_t yrow = (int64_t)r * D;
        for (int32_t d = 0; d < D; d += HC_TILE) {
            int32_t len = (D - d < HC_TILE) ? (D - d) : HC_TILE;
            DataCopy(lxbf, gx[xrow + d], len);
            PipeBarrier<PIPE_ALL>();
            Cast(lxf, lxbf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Muls(lxf, lxf, inv_hc, len);
            PipeBarrier<PIPE_V>();
            // sigmoid(x) = 1 / (1 + exp(-x))
            Muls(ltmp, lxf, -1.0f, len);
            PipeBarrier<PIPE_V>();
            Exp(ltmp, ltmp, len);
            PipeBarrier<PIPE_V>();
            Adds(ltmp, ltmp, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Div(lxf, lxf, ltmp, len);
            PipeBarrier<PIPE_V>();
            Cast(lybf, lxf, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gy[yrow + d], lybf, len);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// 3. hc_gate_mix: x [N, HC*H], gate [N, HC*H] -> out [N, H]
// out = (sum_{g=0..HC-1} sigmoid(gate_g) * x_g) / HC
extern "C" __global__ __aicore__ void acl_hc_gate_mix_kernel(
    GM_ADDR x_gm,
    GM_ADDR g_gm,
    GM_ADDR y_gm,
    int32_t N,
    int32_t H,
    int32_t HC,
    int32_t ntiles_h
) {
    constexpr int TILE = 512;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total = N * ntiles_h;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gx, gg, gy;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gg.SetGlobalBuffer((__gm__ bfloat16_t*)g_gm);
    gy.SetGlobalBuffer((__gm__ bfloat16_t*)y_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_xbf, ub_gbf, ub_xf, ub_gf, ub_acc, ub_ybf;
    pipe.InitBuffer(ub_xbf, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_gbf, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_xf, TILE * sizeof(float));
    pipe.InitBuffer(ub_gf, TILE * sizeof(float));
    pipe.InitBuffer(ub_acc, TILE * sizeof(float));
    pipe.InitBuffer(ub_ybf, TILE * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> lxbf = ub_xbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lgbf = ub_gbf.Get<bfloat16_t>();
    LocalTensor<float> lxf = ub_xf.Get<float>();
    LocalTensor<float> lgf = ub_gf.Get<float>();
    LocalTensor<float> lacc = ub_acc.Get<float>();
    LocalTensor<bfloat16_t> lybf = ub_ybf.Get<bfloat16_t>();

    float inv_hc = 1.0f / (float)HC;
    int64_t row_stride = (int64_t)HC * H;

    for (int32_t idx = s; idx < e; ++idx) {
        int32_t r = idx / ntiles_h;
        int32_t tid = idx % ntiles_h;
        int32_t d = tid * TILE;
        int32_t len = (H - d < TILE) ? (H - d) : TILE;
        int64_t base = (int64_t)r * row_stride + d;

        Duplicate<float>(lacc, 0.0f, len);
        for (int32_t g = 0; g < HC; ++g) {
            int64_t off = base + (int64_t)g * H;
            DataCopy(lxbf, gx[off], len);
            DataCopy(lgbf, gg[off], len);
            PipeBarrier<PIPE_ALL>();
            Cast(lxf, lxbf, RoundMode::CAST_NONE, len);
            Cast(lgf, lgbf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Muls(lgf, lgf, -1.0f, len);
            PipeBarrier<PIPE_V>();
            Exp(lgf, lgf, len);
            PipeBarrier<PIPE_V>();
            Adds(lgf, lgf, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Div(lxf, lxf, lgf, len);
            PipeBarrier<PIPE_V>();
            Add(lacc, lacc, lxf, len);
            PipeBarrier<PIPE_V>();
        }
        Muls(lacc, lacc, inv_hc, len);
        PipeBarrier<PIPE_V>();
        Cast(lybf, lacc, RoundMode::CAST_RINT, len);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gy[(int64_t)r * H + d], lybf, len);
        PipeBarrier<PIPE_ALL>();
    }
}

// 4. hc_combine: res [N, HC*H], block [N, H], inj [N, HC] -> out [N, HC*H]
extern "C" __global__ __aicore__ void acl_hc_combine_kernel(
    GM_ADDR res_gm,
    GM_ADDR blk_gm,
    GM_ADDR inj_gm,
    GM_ADDR out_gm,
    int32_t N,
    int32_t H,
    int32_t HC,
    int32_t stride_inj,
    int32_t ntiles_h
) {
    constexpr int TILE = 512;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total = N * ntiles_h;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gres, gblk, ginj, gout;
    gres.SetGlobalBuffer((__gm__ bfloat16_t*)res_gm);
    gblk.SetGlobalBuffer((__gm__ bfloat16_t*)blk_gm);
    ginj.SetGlobalBuffer((__gm__ bfloat16_t*)inj_gm);
    gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_rbf, ub_bbf, ub_ibf, ub_rf, ub_bf, ub_if, ub_obf;
    pipe.InitBuffer(ub_rbf, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_bbf, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_ibf, 16 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_rf, TILE * sizeof(float));
    pipe.InitBuffer(ub_bf, TILE * sizeof(float));
    pipe.InitBuffer(ub_if, 16 * sizeof(float));
    pipe.InitBuffer(ub_obf, TILE * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> lrbf = ub_rbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lbbf = ub_bbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> libf = ub_ibf.Get<bfloat16_t>();
    LocalTensor<float> lrf = ub_rf.Get<float>();
    LocalTensor<float> lbf = ub_bf.Get<float>();
    LocalTensor<float> lif = ub_if.Get<float>();
    LocalTensor<bfloat16_t> lobf = ub_obf.Get<bfloat16_t>();

    float inv_hc = 1.0f / (float)HC;
    int64_t row_stride = (int64_t)HC * H;

    for (int32_t idx = s; idx < e; ++idx) {
        int32_t r = idx / ntiles_h;
        int32_t tid = idx % ntiles_h;
        int32_t d = tid * TILE;
        int32_t len = (H - d < TILE) ? (H - d) : TILE;

        // Load block tile once + load inj[r, 0:HC] via DataCopyPad (handles 8-byte stride & no OOB!)
        DataCopy(lbbf, gblk[(int64_t)r * H + d], len);
        {
            DataCopyExtParams cp_inj{(uint16_t)1, (uint32_t)(HC * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad_inj{false, 0, 0, (bfloat16_t)0};
            DataCopyPad(libf, ginj[(int64_t)r * stride_inj], cp_inj, pad_inj);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(lbf, lbbf, RoundMode::CAST_NONE, len);
        Cast(lif, libf, RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_V>();
        // inj_scaled = 2 / (1 + exp(-inj / HC))
        Muls(lif, lif, -inv_hc, 16);
        PipeBarrier<PIPE_V>();
        Exp(lif, lif, 16);
        PipeBarrier<PIPE_V>();
        Adds(lif, lif, 1.0f, 16);
        PipeBarrier<PIPE_ALL>();

        int64_t base = (int64_t)r * row_stride + d;
        for (int32_t g = 0; g < HC; ++g) {
            float sc = 2.0f / lif.GetValue(g);
            int64_t off = base + (int64_t)g * H;
            DataCopy(lrbf, gres[off], len);
            PipeBarrier<PIPE_ALL>();
            Cast(lrf, lrbf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Axpy<float, float>(lrf, lbf, sc, len);
            PipeBarrier<PIPE_V>();
            Cast(lobf, lrf, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gout[off], lobf, len);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// 5. hc_combine_norm: res [N, HC*H], block [N, H], inj [N, HC], w [HC*H] or [H]
//    -> out [N, HC*H], y [N, HC*H]
// Exact BF16 round between combine and RMSNorm.
extern "C" __global__ __aicore__ void acl_hc_combine_norm_kernel(
    GM_ADDR res_gm,
    GM_ADDR blk_gm,
    GM_ADDR inj_gm,
    GM_ADDR w_gm,
    GM_ADDR out_gm,
    GM_ADDR y_gm,
    int32_t N,
    int32_t H,
    int32_t HC,
    int32_t stride_inj,
    int32_t w_shared,
    float eps
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total = N * HC;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gres, gblk, ginj, gw, gout, gy;
    gres.SetGlobalBuffer((__gm__ bfloat16_t*)res_gm);
    gblk.SetGlobalBuffer((__gm__ bfloat16_t*)blk_gm);
    ginj.SetGlobalBuffer((__gm__ bfloat16_t*)inj_gm);
    gw.SetGlobalBuffer((__gm__ bfloat16_t*)w_gm);
    gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);
    gy.SetGlobalBuffer((__gm__ bfloat16_t*)y_gm);

    TPipe pipe;
    int32_t tile = (H <= HC_TILE) ? ((H + 15) / 16 * 16) : HC_TILE;
    TBuf<TPosition::VECCALC> ub_rbf, ub_bbf, ub_wbf, ub_ibf;
    TBuf<TPosition::VECCALC> ub_rf, ub_bf, ub_wf, ub_sq, ub_if, ub_red, ub_obf;
    pipe.InitBuffer(ub_rbf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_bbf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_wbf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_ibf, 16 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_rf, tile * sizeof(float));
    pipe.InitBuffer(ub_bf, tile * sizeof(float));
    pipe.InitBuffer(ub_wf, tile * sizeof(float));
    pipe.InitBuffer(ub_sq, tile * sizeof(float));
    pipe.InitBuffer(ub_if, 16 * sizeof(float));
    pipe.InitBuffer(ub_red, 64 * sizeof(float));
    pipe.InitBuffer(ub_obf, tile * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> lrbf = ub_rbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lbbf = ub_bbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lwbf = ub_wbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> libf = ub_ibf.Get<bfloat16_t>();
    LocalTensor<float> lrf = ub_rf.Get<float>();
    LocalTensor<float> lbf = ub_bf.Get<float>();
    LocalTensor<float> lwf = ub_wf.Get<float>();
    LocalTensor<float> lsq = ub_sq.Get<float>();
    LocalTensor<float> lif = ub_if.Get<float>();
    LocalTensor<float> lred = ub_red.Get<float>();
    LocalTensor<bfloat16_t> lobf = ub_obf.Get<bfloat16_t>();

    float inv_hc = 1.0f / (float)HC;

    for (int32_t idx = s; idx < e; ++idx) {
        int32_t r = idx / HC;
        int32_t g = idx % HC;
        int64_t off = (int64_t)idx * H;
        int64_t woff = w_shared ? 0 : ((int64_t)g * H);

        // Read inj[r, 0:HC] safely via DataCopyPad (handles 8-byte stride & no OOB!)
        {
            DataCopyExtParams cp_inj{(uint16_t)1, (uint32_t)(HC * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad_inj{false, 0, 0, (bfloat16_t)0};
            DataCopyPad(libf, ginj[(int64_t)r * stride_inj], cp_inj, pad_inj);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(lif, libf, RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_V>();
        Muls(lif, lif, -inv_hc, 16);
        PipeBarrier<PIPE_V>();
        Exp(lif, lif, 16);
        PipeBarrier<PIPE_V>();
        Adds(lif, lif, 1.0f, 16);
        PipeBarrier<PIPE_ALL>();
        float sc = 2.0f / lif.GetValue(g);

        if (H <= HC_TILE) {
            DataCopy(lrbf, gres[off], H);
            DataCopy(lbbf, gblk[(int64_t)r * H], H);
            DataCopy(lwbf, gw[woff], H);
            PipeBarrier<PIPE_ALL>();
            Cast(lrf, lrbf, RoundMode::CAST_NONE, H);
            Cast(lbf, lbbf, RoundMode::CAST_NONE, H);
            Cast(lwf, lwbf, RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
            Axpy<float, float>(lrf, lbf, sc, H);
            PipeBarrier<PIPE_V>();
            // Exact BF16 round before norm + store out
            Cast(lobf, lrf, RoundMode::CAST_RINT, H);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gout[off], lobf, H);
            Cast(lrf, lobf, RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
            Mul(lsq, lrf, lrf, H);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(lred, lsq, lsq, H);
            PipeBarrier<PIPE_ALL>();
            float ss = lred.GetValue(0);
            lred.SetValue(0, ss / (float)H + eps);
            PipeBarrier<PIPE_ALL>();
            Sqrt(lred, lred, 8);
            PipeBarrier<PIPE_ALL>();
            float rrms = 1.0f / lred.GetValue(0);
            Muls(lrf, lrf, rrms, H);
            PipeBarrier<PIPE_V>();
            Mul(lsq, lrf, lwf, H);
            PipeBarrier<PIPE_V>();
            Add(lrf, lrf, lsq, H);
            PipeBarrier<PIPE_V>();
            Cast(lobf, lrf, RoundMode::CAST_RINT, H);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gy[off], lobf, H);
            PipeBarrier<PIPE_ALL>();
        } else {
            float ss = 0.0f;
            for (int32_t d = 0; d < H; d += HC_TILE) {
                int32_t len = (H - d < HC_TILE) ? (H - d) : HC_TILE;
                DataCopy(lrbf, gres[off + d], len);
                DataCopy(lbbf, gblk[(int64_t)r * H + d], len);
                PipeBarrier<PIPE_ALL>();
                Cast(lrf, lrbf, RoundMode::CAST_NONE, len);
                Cast(lbf, lbbf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Axpy<float, float>(lrf, lbf, sc, len);
                PipeBarrier<PIPE_V>();
                Cast(lobf, lrf, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gout[off + d], lobf, len);
                Cast(lrf, lobf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Mul(lsq, lrf, lrf, len);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(lred, lsq, lsq, len);
                PipeBarrier<PIPE_ALL>();
                ss += lred.GetValue(0);
            }
            lred.SetValue(0, ss / (float)H + eps);
            PipeBarrier<PIPE_ALL>();
            Sqrt(lred, lred, 8);
            PipeBarrier<PIPE_ALL>();
            float rrms = 1.0f / lred.GetValue(0);
            for (int32_t d = 0; d < H; d += HC_TILE) {
                int32_t len = (H - d < HC_TILE) ? (H - d) : HC_TILE;
                DataCopy(lrbf, gout[off + d], len);
                DataCopy(lwbf, gw[woff + d], len);
                PipeBarrier<PIPE_ALL>();
                Cast(lrf, lrbf, RoundMode::CAST_NONE, len);
                Cast(lwf, lwbf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Muls(lrf, lrf, rrms, len);
                PipeBarrier<PIPE_V>();
                Mul(lsq, lrf, lwf, len);
                PipeBarrier<PIPE_V>();
                Add(lrf, lrf, lsq, len);
                PipeBarrier<PIPE_V>();
                Cast(lobf, lrf, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gy[off + d], lobf, len);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

extern "C" void acl_hc_grouped_gemma_rmsnorm_launch(
    void* x, void* w, void* y,
    int32_t N, int32_t H, int32_t HC, int32_t w_shared, float eps,
    uint32_t nblk, void* stream
) {
    acl_hc_grouped_gemma_rmsnorm_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)w, (GM_ADDR)y, N, H, HC, w_shared, eps);
}

extern "C" void acl_hc_silu_launch(
    void* x, void* y,
    int32_t N, int32_t D, int32_t stride_x, float inv_hc,
    uint32_t nblk, void* stream
) {
    acl_hc_silu_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)y, N, D, stride_x, inv_hc);
}

extern "C" void acl_hc_gate_mix_launch(
    void* x, void* g, void* y,
    int32_t N, int32_t H, int32_t HC, int32_t ntiles_h,
    uint32_t nblk, void* stream
) {
    acl_hc_gate_mix_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)g, (GM_ADDR)y, N, H, HC, ntiles_h);
}

extern "C" void acl_hc_combine_launch(
    void* res, void* blk, void* inj, void* out,
    int32_t N, int32_t H, int32_t HC, int32_t stride_inj, int32_t ntiles_h,
    uint32_t nblk, void* stream
) {
    acl_hc_combine_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)res, (GM_ADDR)blk, (GM_ADDR)inj, (GM_ADDR)out, N, H, HC, stride_inj, ntiles_h);
}

extern "C" void acl_hc_combine_norm_launch(
    void* res, void* blk, void* inj, void* w, void* out, void* y,
    int32_t N, int32_t H, int32_t HC, int32_t stride_inj, int32_t w_shared, float eps,
    uint32_t nblk, void* stream
) {
    acl_hc_combine_norm_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)res, (GM_ADDR)blk, (GM_ADDR)inj, (GM_ADDR)w, (GM_ADDR)out, (GM_ADDR)y, N, H, HC, stride_inj, w_shared, eps);
}
"""

_HOST_HEADER = (r"""
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
namespace jittor { namespace {
using NormFn = void (*)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void*);
using SiluFn = void (*)(void*, void*, int32_t, int32_t, int32_t, float, uint32_t, void*);
using GateMixFn = void (*)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using CombineFn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using CombineNormFn = void (*)(void*, void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void*);

static const string& jt_hc_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <cstdint>\n"
        + string("#") + "include <cmath>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static NormFn jt_hc_norm_fn() {
    static NormFn fn = reinterpret_cast<NormFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v2", jt_hc_src(), "acl_hc_grouped_gemma_rmsnorm_launch"));
    return fn;
}
static SiluFn jt_hc_silu_fn() {
    static SiluFn fn = reinterpret_cast<SiluFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v2", jt_hc_src(), "acl_hc_silu_launch"));
    return fn;
}
static GateMixFn jt_hc_gatemix_fn() {
    static GateMixFn fn = reinterpret_cast<GateMixFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v2", jt_hc_src(), "acl_hc_gate_mix_launch"));
    return fn;
}
static CombineFn jt_hc_combine_fn() {
    static CombineFn fn = reinterpret_cast<CombineFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v2", jt_hc_src(), "acl_hc_combine_launch"));
    return fn;
}
static CombineNormFn jt_hc_combine_norm_fn() {
    static CombineNormFn fn = reinterpret_cast<CombineNormFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v2", jt_hc_src(), "acl_hc_combine_norm_launch"));
    return fn;
}
static inline uint32_t jt_hc_nblk(int32_t total) {
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    if (total <= 0) return 1u;
    uint32_t u = static_cast<uint32_t>(total);
    return (u < cores) ? u : cores;
}
}}
""".replace("__SRC__", _ASCENDC_SRC))

_SRC_CACHE = {}


def _to_jt_contig(t):
    v = t._var if hasattr(t, "_var") else t
    if v.dtype != jt.bfloat16:
        v = v.bfloat16()
    if not v._storage_is_contiguous():
        v = v.contiguous()
    return v


def _wrap_torch(v):
    import torch
    return torch.Tensor(v)


def acl_grouped_gemma_rmsnorm(x, weight, eps: float, num_groups: int):
    xv = _to_jt_contig(x)
    wv = _to_jt_contig(weight)
    N, DIM = int(xv.shape[0]), int(xv.shape[1])
    if N == 0:
        return x.new_empty(x.shape) if hasattr(x, "new_empty") else jt.empty(x.shape, dtype=xv.dtype)
    H = DIM // int(num_groups)
    w_shared = 1 if int(wv.numel()) == H else 0
    key = ("norm", H, int(num_groups), w_shared, float(eps))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_hc_norm_fn();
            CHECK(fn != nullptr) << "acl_hc_grouped_gemma_rmsnorm compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, in1_p, out0_p, N, {H}, {int(num_groups)}, {w_shared}, {float(eps):.9g}f,
               jt_hc_nblk(N * {int(num_groups)}), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code([(N, DIM)], ["bfloat16"], [xv, wv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    return _wrap_torch(out) if hasattr(x, "_var") else out


def acl_hc_silu(x, hc_count: int):
    xv = _to_jt_contig(x)
    N, D = int(xv.shape[0]), int(xv.shape[1])
    if N == 0:
        return x.new_empty(x.shape) if hasattr(x, "new_empty") else jt.empty(x.shape, dtype=xv.dtype)
    inv_hc = 1.0 / float(hc_count)
    key = ("silu", D, int(hc_count))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_hc_silu_fn();
            CHECK(fn != nullptr) << "acl_hc_silu compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, out0_p, N, {D}, {D}, {inv_hc:.9g}f,
               jt_hc_nblk(N), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code([(N, D)], ["bfloat16"], [xv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    return _wrap_torch(out) if hasattr(x, "_var") else out


def acl_hc_gate_mix(x, gate, hc_count: int):
    xv = _to_jt_contig(x)
    gv = _to_jt_contig(gate)
    N, DIM = int(xv.shape[0]), int(xv.shape[1])
    H = DIM // int(hc_count)
    if N == 0:
        return x.new_empty((0, H)) if hasattr(x, "new_empty") else jt.empty((0, H), dtype=xv.dtype)
    ntiles_h = (H + 511) // 512
    key = ("gatemix", H, int(hc_count))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_hc_gatemix_fn();
            CHECK(fn != nullptr) << "acl_hc_gate_mix compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, in1_p, out0_p, N, {H}, {int(hc_count)}, {ntiles_h},
               jt_hc_nblk(N * {ntiles_h}), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code([(N, H)], ["bfloat16"], [xv, gv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    return _wrap_torch(out) if hasattr(x, "_var") else out


def acl_hc_combine(residual, block_output, injection_logits, hc_count: int):
    rv = _to_jt_contig(residual)
    bv = _to_jt_contig(block_output)
    iv = _to_jt_contig(injection_logits)
    N, DIM = int(rv.shape[0]), int(rv.shape[1])
    if N == 0:
        return residual.new_empty(residual.shape) if hasattr(residual, "new_empty") else jt.empty(residual.shape, dtype=rv.dtype)
    H = DIM // int(hc_count)
    ntiles_h = (H + 511) // 512
    # Pad injection tail by 16 bf16 elements? No: ensure inj has >= 16 bf16 stride or pad last row!
    # Wait: DataCopy reads 16 bf16 (32 bytes) from inj[r * HC]; if N*HC < 16 or last row near end,
    # pad inj with 16 elements at the end if needed (tiny, or pad N rows to stride 16).
    stride_inj = int(iv.shape[1])
    # Always pad inj to [N, max(16, stride_inj)] or concat 16 zeros only when stride_inj < 16?
    # Even simpler: pad 16 bf16 only if N*stride_inj - (N-1)*stride_inj < 16 (which is whenever stride_inj < 16).
    # Actually 16-element tail pad via jt.concat is 1 kernel; better: pass iv_pad with stride 16 only if stride_inj < 16!
    # Wait: for HC=4, N*4 < 16 only for N<4, and last row reads 32B from offset (N-1)*4*2 = 8*(N-1),
    # which reaches byte 8*N + 24. Jittor ACL allocator aligns allocations to 512 bytes (or 64 bytes),
    # EXCEPT views! Since _to_jt_contig allocates fresh 512B-aligned buffer when non-contiguous,
    # to be 100% memory-safe even on exact-sized buffers, let us fix the kernel to read via scalar or safe pad!
    key = ("combine", H, int(hc_count), stride_inj)
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_hc_combine_fn();
            CHECK(fn != nullptr) << "acl_hc_combine compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, in1_p, in2_p, out0_p, N, {H}, {int(hc_count)}, {stride_inj}, {ntiles_h},
               jt_hc_nblk(N * {ntiles_h}), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code([(N, DIM)], ["bfloat16"], [rv, bv, iv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    return _wrap_torch(out) if hasattr(residual, "_var") else out


def acl_hc_combine_norm(residual, block_output, injection_logits, weight, eps: float, hc_count: int):
    rv = _to_jt_contig(residual)
    bv = _to_jt_contig(block_output)
    iv = _to_jt_contig(injection_logits)
    wv = _to_jt_contig(weight)
    N, DIM = int(rv.shape[0]), int(rv.shape[1])
    if N == 0:
        if hasattr(residual, "new_empty"):
            return residual.new_empty(residual.shape), residual.new_empty(residual.shape)
        return jt.empty(residual.shape, dtype=rv.dtype), jt.empty(residual.shape, dtype=rv.dtype)
    H = DIM // int(hc_count)
    w_shared = 1 if int(wv.numel()) == H else 0
    stride_inj = int(iv.shape[1])
    key = ("combine_norm", H, int(hc_count), stride_inj, w_shared, float(eps))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_hc_combine_norm_fn();
            CHECK(fn != nullptr) << "acl_hc_combine_norm compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, out0_p, out1_p,
               N, {H}, {int(hc_count)}, {stride_inj}, {w_shared}, {float(eps):.9g}f,
               jt_hc_nblk(N * {int(hc_count)}), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out, y = jt.code(
        [(N, DIM), (N, DIM)], ["bfloat16", "bfloat16"],
        [rv, bv, iv, wv],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )
    if hasattr(residual, "_var"):
        return _wrap_torch(out), _wrap_torch(y)
    return out, y


def patch_qwen4_hc_ops(module):
    if getattr(module, "_jittor_acl_qwen4_hc_patched", False):
        return False
    if not _acl_active(jt):
        return False
    set_attr(module, "grouped_gemma_rmsnorm", acl_grouped_gemma_rmsnorm)
    set_attr(module, "hc_silu", acl_hc_silu)
    set_attr(module, "hc_gate_mix", acl_hc_gate_mix)
    set_attr(module, "hc_combine", acl_hc_combine)
    set_attr(module, "hc_combine_norm", acl_hc_combine_norm)
    set_attr(module, "_jittor_acl_qwen4_hc_patched", True)
    return True


PATCHES = {
    "vllm.models.qwen4_exp.amd.ops.hc": patch_qwen4_hc_ops,
    "vllm.models.qwen4_exp.amd.hyperconnection": patch_qwen4_hc_ops,
}
