"""Ascend 910B3 40-AIV fused HyperConnection kernels for Qwen4Exp / Qwen4Moe.

Replaces the 5 Triton kernels in vllm/models/qwen4_exp/amd/ops/hc.py:
  - grouped_gemma_rmsnorm(x, weight, eps, num_groups)
  - hc_silu(x, hc_count, out_dim=None)
  - hc_gate_mix(x, gate, hc_count)
  - hc_combine(residual, block_output, injection_logits, hc_count, inj_offset=0)
  - hc_combine_norm(residual, block_output, injection_logits, weight, eps, hc_count, inj_offset=0)

And patches GatedResidual.{mix,combine_and_mix,combine} for zero-split strided
fusion on down_and_injection ([N, lora_rank + hc_count + pad_size]).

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
constexpr int HC_MAX_FAST_DIM = 8192;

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
    int32_t DIM = HC * H;
    if (H <= HC_TILE && DIM <= HC_MAX_FAST_DIM && (H % 16 == 0)) {
        // Fast path: hoist (1 + w) ONCE per core outside the loop!
        int32_t wlen = w_shared ? H : DIM;
        TBuf<TPosition::VECCALC> ub_xbf, ub_xf, ub_w1f, ub_sq, ub_red, ub_ybf;
        pipe.InitBuffer(ub_xbf, ((wlen > H) ? wlen : H) * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_xf, H * sizeof(float));
        pipe.InitBuffer(ub_w1f, wlen * sizeof(float));
        pipe.InitBuffer(ub_sq, H * sizeof(float));
        pipe.InitBuffer(ub_red, 64 * sizeof(float));
        pipe.InitBuffer(ub_ybf, H * sizeof(bfloat16_t));

        LocalTensor<bfloat16_t> lxbf = ub_xbf.Get<bfloat16_t>();
        LocalTensor<float> lxf = ub_xf.Get<float>();
        LocalTensor<float> lw1f = ub_w1f.Get<float>();
        LocalTensor<float> lsq = ub_sq.Get<float>();
        LocalTensor<float> lred = ub_red.Get<float>();
        LocalTensor<bfloat16_t> lybf = ub_ybf.Get<bfloat16_t>();

        DataCopy(lxbf, gw[0], wlen);
        PipeBarrier<PIPE_ALL>();
        Cast(lw1f, lxbf, RoundMode::CAST_NONE, wlen);
        PipeBarrier<PIPE_V>();
        Adds(lw1f, lw1f, 1.0f, wlen);
        PipeBarrier<PIPE_ALL>();

        for (int32_t idx = s; idx < e; ++idx) {
            int32_t g = idx % HC;
            int64_t xoff = (int64_t)idx * H;
            int32_t woff = w_shared ? 0 : (g * H);
            DataCopy(lxbf, gx[xoff], H);
            PipeBarrier<PIPE_ALL>();
            Cast(lxf, lxbf, RoundMode::CAST_NONE, H);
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
            Mul(lxf, lxf, lw1f[woff], H);
            PipeBarrier<PIPE_V>();
            Cast(lybf, lxf, RoundMode::CAST_RINT, H);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gy[xoff], lybf, H);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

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

    // Fast 16-row batched path for small D (e.g. Qwen4 lora_rank=256, stride_x=272)
    if (D <= 512 && (D % 16 == 0)) {
        constexpr int BR = 16;
        int32_t bd = BR * D;
        TPipe pipe;
        TBuf<TPosition::VECCALC> ub_xbf, ub_xf, ub_tmp, ub_ybf;
        pipe.InitBuffer(ub_xbf, bd * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_xf, bd * sizeof(float));
        pipe.InitBuffer(ub_tmp, bd * sizeof(float));
        pipe.InitBuffer(ub_ybf, bd * sizeof(bfloat16_t));

        LocalTensor<bfloat16_t> lxbf = ub_xbf.Get<bfloat16_t>();
        LocalTensor<float> lxf = ub_xf.Get<float>();
        LocalTensor<float> ltmp = ub_tmp.Get<float>();
        LocalTensor<bfloat16_t> lybf = ub_ybf.Get<bfloat16_t>();

        bool contig_x = (stride_x == D);
        bool aligned_x = (stride_x % 16 == 0);
        DataCopyExtParams cp_row{(uint16_t)1, (uint32_t)(D * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> pad_row{false, 0, 0, (bfloat16_t)0};

        for (int32_t r0 = s; r0 < e; r0 += BR) {
            int32_t cnt = (e - r0 < BR) ? (e - r0) : BR;
            int32_t nel = cnt * D;
            if (contig_x) {
                DataCopy(lxbf, gx[(int64_t)r0 * D], nel);
            } else if (aligned_x) {
                for (int32_t b = 0; b < cnt; ++b) {
                    DataCopy(lxbf[b * D], gx[(int64_t)(r0 + b) * stride_x], D);
                }
            } else {
                for (int32_t b = 0; b < cnt; ++b) {
                    DataCopyPad(lxbf[b * D], gx[(int64_t)(r0 + b) * stride_x], cp_row, pad_row);
                }
            }
            PipeBarrier<PIPE_ALL>();
            Cast(lxf, lxbf, RoundMode::CAST_NONE, nel);
            PipeBarrier<PIPE_V>();
            Muls(lxf, lxf, inv_hc, nel);
            PipeBarrier<PIPE_V>();
            Muls(ltmp, lxf, -1.0f, nel);
            PipeBarrier<PIPE_V>();
            Exp(ltmp, ltmp, nel);
            PipeBarrier<PIPE_V>();
            Adds(ltmp, ltmp, 1.0f, nel);
            PipeBarrier<PIPE_V>();
            Div(lxf, lxf, ltmp, nel);
            PipeBarrier<PIPE_V>();
            Cast(lybf, lxf, RoundMode::CAST_RINT, nel);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gy[(int64_t)r0 * D], lybf, nel);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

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

    bool aligned_x = (stride_x % 16 == 0) && (D % 16 == 0);
    for (int32_t r = s; r < e; ++r) {
        int64_t xrow = (int64_t)r * stride_x;
        int64_t yrow = (int64_t)r * D;
        for (int32_t d = 0; d < D; d += HC_TILE) {
            int32_t len = (D - d < HC_TILE) ? (D - d) : HC_TILE;
            if (aligned_x && (len % 16 == 0)) {
                DataCopy(lxbf, gx[xrow + d], len);
            } else {
                DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(len * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPadExtParams<bfloat16_t> pad_in{false, 0, 0, (bfloat16_t)0};
                DataCopyPad(lxbf, gx[xrow + d], cp_in, pad_in);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(lxf, lxbf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Muls(lxf, lxf, inv_hc, len);
            PipeBarrier<PIPE_V>();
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
            if (len % 16 == 0 && (D % 16 == 0)) {
                DataCopy(gy[yrow + d], lybf, len);
            } else {
                DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(len * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(gy[yrow + d], lybf, cp_out);
            }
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
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    GlobalTensor<bfloat16_t> gx, gg, gy;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gg.SetGlobalBuffer((__gm__ bfloat16_t*)g_gm);
    gy.SetGlobalBuffer((__gm__ bfloat16_t*)y_gm);

    float inv_hc = 1.0f / (float)HC;
    int32_t DIM = HC * H;

    // Fast whole-row 16KB burst path for prefill (ntiles_h == 1, DIM <= 8192, H % 16 == 0)
    if (ntiles_h == 1 && DIM <= HC_MAX_FAST_DIM && (H % 16 == 0)) {
        int32_t per = (N + nblk - 1) / nblk;
        int32_t s = bid * per;
        int32_t e = s + per;
        if (e > N) e = N;
        if (s >= e) return;

        // Double-buffered MTE2 || Vector || MTE3 pipeline (UB = 136KB < 192KB)
        TPipe pipe;
        TBuf<TPosition::VECCALC> ub_xbf0, ub_xbf1, ub_gbf0, ub_gbf1, ub_xf, ub_gf, ub_ybf0, ub_ybf1;
        pipe.InitBuffer(ub_xbf0, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_xbf1, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_gbf0, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_gbf1, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_xf, DIM * sizeof(float));
        pipe.InitBuffer(ub_gf, DIM * sizeof(float));
        pipe.InitBuffer(ub_ybf0, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ybf1, H * sizeof(bfloat16_t));

        LocalTensor<bfloat16_t> lxbf[2] = {ub_xbf0.Get<bfloat16_t>(), ub_xbf1.Get<bfloat16_t>()};
        LocalTensor<bfloat16_t> lgbf[2] = {ub_gbf0.Get<bfloat16_t>(), ub_gbf1.Get<bfloat16_t>()};
        LocalTensor<float> lxf = ub_xf.Get<float>();
        LocalTensor<float> lgf = ub_gf.Get<float>();
        LocalTensor<bfloat16_t> lybf[2] = {ub_ybf0.Get<bfloat16_t>(), ub_ybf1.Get<bfloat16_t>()};

        const event_t ev_in[2] = {EVENT_ID0, EVENT_ID1};
        const event_t ev_out[2] = {EVENT_ID2, EVENT_ID3};

        // Prime first row
        int64_t off0 = (int64_t)s * DIM;
        DataCopy(lxbf[0], gx[off0], DIM);
        DataCopy(lgbf[0], gg[off0], DIM);
        SetFlag<HardEvent::MTE2_V>(ev_in[0]);
        SetFlag<HardEvent::MTE3_V>(ev_out[0]);
        SetFlag<HardEvent::MTE3_V>(ev_out[1]);

        for (int32_t r = s; r < e; ++r) {
            int32_t cur = (r - s) & 1;
            int32_t nxt = cur ^ 1;
            // Prefetch next row asynchronously while current row computes!
            if (r + 1 < e) {
                if (r > s) {
                    WaitFlag<HardEvent::V_MTE2>(ev_in[nxt]);
                }
                int64_t off_n = (int64_t)(r + 1) * DIM;
                DataCopy(lxbf[nxt], gx[off_n], DIM);
                DataCopy(lgbf[nxt], gg[off_n], DIM);
                SetFlag<HardEvent::MTE2_V>(ev_in[nxt]);
            }
            WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);
            Cast(lxf, lxbf[cur], RoundMode::CAST_NONE, DIM);
            Cast(lgf, lgbf[cur], RoundMode::CAST_NONE, DIM);
            SetFlag<HardEvent::V_MTE2>(ev_in[cur]);
            PipeBarrier<PIPE_V>();
            Muls(lgf, lgf, -1.0f, DIM);
            PipeBarrier<PIPE_V>();
            Exp(lgf, lgf, DIM);
            PipeBarrier<PIPE_V>();
            Adds(lgf, lgf, 1.0f, DIM);
            PipeBarrier<PIPE_V>();
            Div(lxf, lxf, lgf, DIM);
            PipeBarrier<PIPE_V>();
            if (HC == 4) {
                Add(lxf, lxf, lxf[2 * H], 2 * H);
                PipeBarrier<PIPE_V>();
                Add(lxf, lxf, lxf[H], H);
                PipeBarrier<PIPE_V>();
            } else {
                for (int32_t g = 1; g < HC; ++g) {
                    Add(lxf, lxf, lxf[g * H], H);
                    PipeBarrier<PIPE_V>();
                }
            }
            Muls(lxf, lxf, inv_hc, H);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev_out[cur]);
            Cast(lybf[cur], lxf, RoundMode::CAST_RINT, H);
            SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
            WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
            DataCopy(gy[(int64_t)r * H], lybf[cur], H);
            SetFlag<HardEvent::MTE3_V>(ev_out[cur]);
        }
        WaitFlag<HardEvent::MTE3_V>(ev_out[0]);
        WaitFlag<HardEvent::MTE3_V>(ev_out[1]);
        WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s - 1) & 1]);
        if (e - s >= 2) {
            WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s) & 1]);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // Fast flat-HC tiled path for small/medium N decode (HC==4, H%16==0, tile=H/ntiles_h<=1024):
    // Loads all 4 branches per tile in ONE double-buffered burst -> 1 wave of 32 cores at N=16!
    int32_t tile_dyn = (H + ntiles_h - 1) / ntiles_h;
    if (HC == 4 && (H % ntiles_h == 0) && tile_dyn <= 1024 && (tile_dyn % 16 == 0)) {
        int32_t total = N * ntiles_h;
        int32_t per = (total + nblk - 1) / nblk;
        int32_t s = bid * per;
        int32_t e = s + per;
        if (e > total) e = total;
        if (s >= e) return;

        int32_t nel = 4 * tile_dyn;
        TPipe pipe;
        TBuf<TPosition::VECCALC> ub_x0, ub_x1, ub_g0, ub_g1, ub_xf, ub_gf, ub_y0, ub_y1;
        pipe.InitBuffer(ub_x0, nel * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_x1, nel * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_g0, nel * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_g1, nel * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_xf, nel * sizeof(float));
        pipe.InitBuffer(ub_gf, nel * sizeof(float));
        pipe.InitBuffer(ub_y0, tile_dyn * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_y1, tile_dyn * sizeof(bfloat16_t));

        LocalTensor<bfloat16_t> lx[2] = {ub_x0.Get<bfloat16_t>(), ub_x1.Get<bfloat16_t>()};
        LocalTensor<bfloat16_t> lg[2] = {ub_g0.Get<bfloat16_t>(), ub_g1.Get<bfloat16_t>()};
        LocalTensor<float> lxf = ub_xf.Get<float>();
        LocalTensor<float> lgf = ub_gf.Get<float>();
        LocalTensor<bfloat16_t> ly[2] = {ub_y0.Get<bfloat16_t>(), ub_y1.Get<bfloat16_t>()};

        const event_t ev_in[2]  = {EVENT_ID0, EVENT_ID1};
        const event_t ev_out[2] = {EVENT_ID2, EVENT_ID3};
        int64_t row_stride = (int64_t)4 * H;

        // Prime first tile
        {
            int32_t r0 = s / ntiles_h;
            int32_t d0 = (s % ntiles_h) * tile_dyn;
            int64_t rb = (int64_t)r0 * row_stride + d0;
            for (int32_t b = 0; b < 4; ++b) {
                DataCopy(lx[0][b * tile_dyn], gx[rb + (int64_t)b * H], tile_dyn);
                DataCopy(lg[0][b * tile_dyn], gg[rb + (int64_t)b * H], tile_dyn);
            }
            SetFlag<HardEvent::MTE2_V>(ev_in[0]);
            SetFlag<HardEvent::MTE3_V>(ev_out[0]);
            SetFlag<HardEvent::MTE3_V>(ev_out[1]);
        }

        for (int32_t idx = s; idx < e; ++idx) {
            int32_t cur = (idx - s) & 1;
            int32_t nxt = cur ^ 1;
            if (idx + 1 < e) {
                if (idx > s) {
                    WaitFlag<HardEvent::V_MTE2>(ev_in[nxt]);
                }
                int32_t rn = (idx + 1) / ntiles_h;
                int32_t dn = ((idx + 1) % ntiles_h) * tile_dyn;
                int64_t rbn = (int64_t)rn * row_stride + dn;
                for (int32_t b = 0; b < 4; ++b) {
                    DataCopy(lx[nxt][b * tile_dyn], gx[rbn + (int64_t)b * H], tile_dyn);
                    DataCopy(lg[nxt][b * tile_dyn], gg[rbn + (int64_t)b * H], tile_dyn);
                }
                SetFlag<HardEvent::MTE2_V>(ev_in[nxt]);
            }
            WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);
            Cast(lxf, lx[cur], RoundMode::CAST_NONE, nel);
            Cast(lgf, lg[cur], RoundMode::CAST_NONE, nel);
            SetFlag<HardEvent::V_MTE2>(ev_in[cur]);
            PipeBarrier<PIPE_V>();
            Muls(lgf, lgf, -1.0f, nel);
            PipeBarrier<PIPE_V>();
            Exp(lgf, lgf, nel);
            PipeBarrier<PIPE_V>();
            Adds(lgf, lgf, 1.0f, nel);
            PipeBarrier<PIPE_V>();
            Div(lxf, lxf, lgf, nel);
            PipeBarrier<PIPE_V>();
            Add(lxf, lxf, lxf[2 * tile_dyn], 2 * tile_dyn);
            PipeBarrier<PIPE_V>();
            Add(lxf, lxf, lxf[tile_dyn], tile_dyn);
            PipeBarrier<PIPE_V>();
            Muls(lxf, lxf, inv_hc, tile_dyn);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev_out[cur]);
            Cast(ly[cur], lxf, RoundMode::CAST_RINT, tile_dyn);
            SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
            WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
            int32_t r = idx / ntiles_h;
            int32_t d0 = (idx % ntiles_h) * tile_dyn;
            DataCopy(gy[(int64_t)r * H + d0], ly[cur], tile_dyn);
            SetFlag<HardEvent::MTE3_V>(ev_out[cur]);
        }
        WaitFlag<HardEvent::MTE3_V>(ev_out[0]);
        WaitFlag<HardEvent::MTE3_V>(ev_out[1]);
        WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s - 1) & 1]);
        if (e - s >= 2) {
            WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s) & 1]);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // Generic tiled path for non-HC=4 or unaligned H
    constexpr int TILE = 512;
    int32_t total = N * ntiles_h;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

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

    int64_t row_stride = (int64_t)HC * H;
    for (int32_t idx = s; idx < e; ++idx) {
        int32_t r = idx / ntiles_h;
        int32_t tid = idx % ntiles_h;
        int32_t d0 = tid * TILE;
        int32_t len = (H - d0 < TILE) ? (H - d0) : TILE;
        int32_t len_pad = ((len + 15) / 16) * 16;
        bool aligned = (len == len_pad) && (H % 16 == 0);
        DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(len * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> pad_in{false, 0, 0, (bfloat16_t)0};
        Duplicate<float>(lacc, 0.0f, len_pad);
        PipeBarrier<PIPE_V>();
        for (int32_t b = 0; b < HC; ++b) {
            int64_t off = (int64_t)r * row_stride + (int64_t)b * H + d0;
            if (aligned) {
                DataCopy(lxbf, gx[off], len);
                DataCopy(lgbf, gg[off], len);
            } else {
                DataCopyPad(lxbf, gx[off], cp_in, pad_in);
                DataCopyPad(lgbf, gg[off], cp_in, pad_in);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(lxf, lxbf, RoundMode::CAST_NONE, len_pad);
            Cast(lgf, lgbf, RoundMode::CAST_NONE, len_pad);
            PipeBarrier<PIPE_V>();
            Muls(lgf, lgf, -1.0f, len_pad);
            PipeBarrier<PIPE_V>();
            Exp(lgf, lgf, len_pad);
            PipeBarrier<PIPE_V>();
            Adds(lgf, lgf, 1.0f, len_pad);
            PipeBarrier<PIPE_V>();
            Div(lxf, lxf, lgf, len_pad);
            PipeBarrier<PIPE_V>();
            Add(lacc, lacc, lxf, len_pad);
            PipeBarrier<PIPE_V>();
        }
        Muls(lacc, lacc, inv_hc, len_pad);
        PipeBarrier<PIPE_V>();
        Cast(lybf, lacc, RoundMode::CAST_RINT, len_pad);
        PipeBarrier<PIPE_ALL>();
        if (aligned) {
            DataCopy(gy[(int64_t)r * H + d0], lybf, len);
        } else {
            DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(len * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(gy[(int64_t)r * H + d0], lybf, cp_out);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void acl_hc_combine_kernel(
    GM_ADDR res_gm,
    GM_ADDR blk_gm,
    GM_ADDR inj_gm,
    GM_ADDR out_gm,
    int32_t N,
    int32_t H,
    int32_t HC,
    int32_t stride_inj,
    int32_t inj_offset,
    int32_t ntiles_h
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    GlobalTensor<bfloat16_t> gres, gblk, ginj, gout;
    gres.SetGlobalBuffer((__gm__ bfloat16_t*)res_gm);
    gblk.SetGlobalBuffer((__gm__ bfloat16_t*)blk_gm);
    ginj.SetGlobalBuffer((__gm__ bfloat16_t*)inj_gm);
    gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    float inv_hc = 1.0f / (float)HC;
    int32_t DIM = HC * H;

    if (ntiles_h == 1 && DIM <= HC_MAX_FAST_DIM && (H % 16 == 0) && HC <= 16) {
        int32_t per = (N + nblk - 1) / nblk;
        int32_t s = bid * per;
        int32_t e = s + per;
        if (e > N) e = N;
        if (s >= e) return;

        TPipe pipe;
        TBuf<TPosition::VECCALC> ub_rbf, ub_bbf, ub_ibf, ub_rf, ub_bf, ub_if, ub_obf;
        pipe.InitBuffer(ub_rbf, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_bbf, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ibf, 16 * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_rf, DIM * sizeof(float));
        pipe.InitBuffer(ub_bf, H * sizeof(float));
        pipe.InitBuffer(ub_if, 16 * sizeof(float));
        pipe.InitBuffer(ub_obf, DIM * sizeof(bfloat16_t));

        LocalTensor<bfloat16_t> lrbf = ub_rbf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> lbbf = ub_bbf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> libf = ub_ibf.Get<bfloat16_t>();
        LocalTensor<float> lrf = ub_rf.Get<float>();
        LocalTensor<float> lbf = ub_bf.Get<float>();
        LocalTensor<float> lif = ub_if.Get<float>();
        LocalTensor<bfloat16_t> lobf = ub_obf.Get<bfloat16_t>();

        DataCopyExtParams cp_inj{(uint16_t)1, (uint32_t)(HC * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> pad_inj{false, 0, 0, (bfloat16_t)0};

        for (int32_t r = s; r < e; ++r) {
            int64_t off = (int64_t)r * DIM;
            DataCopyPad(libf, ginj[(int64_t)r * stride_inj + inj_offset], cp_inj, pad_inj);
            DataCopy(lbbf, gblk[(int64_t)r * H], H);
            DataCopy(lrbf, gres[off], DIM);
            PipeBarrier<PIPE_ALL>();
            Cast(lif, libf, RoundMode::CAST_NONE, 16);
            Cast(lbf, lbbf, RoundMode::CAST_NONE, H);
            Cast(lrf, lrbf, RoundMode::CAST_NONE, DIM);
            PipeBarrier<PIPE_V>();
            Muls(lif, lif, -inv_hc, 16);
            PipeBarrier<PIPE_V>();
            Exp(lif, lif, 16);
            PipeBarrier<PIPE_V>();
            Adds(lif, lif, 1.0f, 16);
            PipeBarrier<PIPE_ALL>();
            for (int32_t g = 0; g < HC; ++g) {
                float sc = 2.0f / lif.GetValue(g);
                Axpy<float, float>(lrf[g * H], lbf, sc, H);
            }
            PipeBarrier<PIPE_V>();
            Cast(lobf, lrf, RoundMode::CAST_RINT, DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gout[off], lobf, DIM);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    constexpr int TILE = 512;
    int32_t total = N * ntiles_h;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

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

    int64_t row_stride = (int64_t)HC * H;
    for (int32_t idx = s; idx < e; ++idx) {
        int32_t r = idx / ntiles_h;
        int32_t tid = idx % ntiles_h;
        int32_t d = tid * TILE;
        int32_t len = (H - d < TILE) ? (H - d) : TILE;

        DataCopy(lbbf, gblk[(int64_t)r * H + d], len);
        {
            DataCopyExtParams cp_inj{(uint16_t)1, (uint32_t)(HC * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad_inj{false, 0, 0, (bfloat16_t)0};
            DataCopyPad(libf, ginj[(int64_t)r * stride_inj + inj_offset], cp_inj, pad_inj);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(lbf, lbbf, RoundMode::CAST_NONE, len);
        Cast(lif, libf, RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_V>();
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

// 5. hc_combine_norm: res [N, HC*H], block [N, H], inj [N, stride_inj] (at inj_offset), w [HC*H] or [H]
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
    int32_t inj_offset,
    int32_t w_shared,
    int32_t row_mode,
    float eps
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    GlobalTensor<bfloat16_t> gres, gblk, ginj, gw, gout, gy;
    gres.SetGlobalBuffer((__gm__ bfloat16_t*)res_gm);
    gblk.SetGlobalBuffer((__gm__ bfloat16_t*)blk_gm);
    ginj.SetGlobalBuffer((__gm__ bfloat16_t*)inj_gm);
    gw.SetGlobalBuffer((__gm__ bfloat16_t*)w_gm);
    gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);
    gy.SetGlobalBuffer((__gm__ bfloat16_t*)y_gm);

    float inv_hc = 1.0f / (float)HC;
    int32_t DIM = HC * H;

    // Fast whole-row 16KB burst path with hoisted (1 + w) and 1 Sqrt/row (UB = 133KB < 192KB)
    if (row_mode == 1 && H <= HC_TILE && DIM <= HC_MAX_FAST_DIM && (H % 16 == 0) && HC <= 16) {
        int32_t per = (N + nblk - 1) / nblk;
        int32_t s = bid * per;
        int32_t e = s + per;
        if (e > N) e = N;
        if (s >= e) return;

        // Pipelined MTE2 || Vector || MTE3 with double-buffered inputs & targeted event flags (UB = 153KB < 192KB)
        TPipe pipe;
        int32_t wlen = w_shared ? H : DIM;
        TBuf<TPosition::VECCALC> ub_w1f, ub_rbf0, ub_rbf1, ub_bbf0, ub_bbf1, ub_ibf0, ub_ibf1;
        TBuf<TPosition::VECCALC> ub_rf, ub_bf, ub_sq, ub_if, ub_red, ub_obf, ub_ybf;
        pipe.InitBuffer(ub_w1f, wlen * sizeof(float));
        pipe.InitBuffer(ub_rbf0, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_rbf1, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_bbf0, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_bbf1, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ibf0, 16 * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ibf1, 16 * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_rf, DIM * sizeof(float));
        pipe.InitBuffer(ub_bf, H * sizeof(float));
        pipe.InitBuffer(ub_sq, H * sizeof(float));
        pipe.InitBuffer(ub_if, 16 * sizeof(float));
        pipe.InitBuffer(ub_red, 64 * sizeof(float));
        pipe.InitBuffer(ub_obf, DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ybf, DIM * sizeof(bfloat16_t));

        LocalTensor<float> lw1f = ub_w1f.Get<float>();
        LocalTensor<bfloat16_t> lrbf[2] = {ub_rbf0.Get<bfloat16_t>(), ub_rbf1.Get<bfloat16_t>()};
        LocalTensor<bfloat16_t> lbbf[2] = {ub_bbf0.Get<bfloat16_t>(), ub_bbf1.Get<bfloat16_t>()};
        LocalTensor<bfloat16_t> libf[2] = {ub_ibf0.Get<bfloat16_t>(), ub_ibf1.Get<bfloat16_t>()};
        LocalTensor<float> lrf = ub_rf.Get<float>();
        LocalTensor<float> lbf = ub_bf.Get<float>();
        LocalTensor<float> lsq = ub_sq.Get<float>();
        LocalTensor<float> lif = ub_if.Get<float>();
        LocalTensor<float> lred = ub_red.Get<float>();
        LocalTensor<bfloat16_t> lobf = ub_obf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> lybf = ub_ybf.Get<bfloat16_t>();

        // Hoist (1 + w) ONCE per core outside the row loop!
        DataCopy(lrbf[0], gw[0], wlen);
        PipeBarrier<PIPE_ALL>();
        Cast(lw1f, lrbf[0], RoundMode::CAST_NONE, wlen);
        PipeBarrier<PIPE_V>();
        Adds(lw1f, lw1f, 1.0f, wlen);
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams cp_inj{(uint16_t)1, (uint32_t)(HC * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> pad_inj{false, 0, 0, (bfloat16_t)0};
        float ss_arr[16];
        const event_t ev_in[2] = {EVENT_ID0, EVENT_ID1};

        // Prime first row
        int64_t off0 = (int64_t)s * DIM;
        DataCopyPad(libf[0], ginj[(int64_t)s * stride_inj + inj_offset], cp_inj, pad_inj);
        DataCopy(lbbf[0], gblk[(int64_t)s * H], H);
        DataCopy(lrbf[0], gres[off0], DIM);
        SetFlag<HardEvent::MTE2_V>(ev_in[0]);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2); // lobf ready
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3); // lybf ready

        for (int32_t r = s; r < e; ++r) {
            int32_t cur = (r - s) & 1;
            int32_t nxt = cur ^ 1;
            int64_t off = (int64_t)r * DIM;
            // Prefetch row r+1 while row r computes!
            if (r + 1 < e) {
                if (r > s) {
                    WaitFlag<HardEvent::V_MTE2>(ev_in[nxt]);
                }
                int64_t off_n = (int64_t)(r + 1) * DIM;
                DataCopyPad(libf[nxt], ginj[(int64_t)(r + 1) * stride_inj + inj_offset], cp_inj, pad_inj);
                DataCopy(lbbf[nxt], gblk[(int64_t)(r + 1) * H], H);
                DataCopy(lrbf[nxt], gres[off_n], DIM);
                SetFlag<HardEvent::MTE2_V>(ev_in[nxt]);
            }
            WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);
            Cast(lif, libf[cur], RoundMode::CAST_NONE, 16);
            Cast(lbf, lbbf[cur], RoundMode::CAST_NONE, H);
            Cast(lrf, lrbf[cur], RoundMode::CAST_NONE, DIM);
            SetFlag<HardEvent::V_MTE2>(ev_in[cur]);
            PipeBarrier<PIPE_V>();
            Muls(lif, lif, -inv_hc, 16);
            PipeBarrier<PIPE_V>();
            Exp(lif, lif, 16);
            PipeBarrier<PIPE_V>();
            Adds(lif, lif, 1.0f, 16);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            for (int32_t g = 0; g < HC; ++g) {
                float sc = 2.0f / lif.GetValue(g);
                Axpy<float, float>(lrf[g * H], lbf, sc, H);
            }
            PipeBarrier<PIPE_V>();
            // Exact BF16 round before norm + async burst store of out overlapped with RMSNorm!
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            Cast(lobf, lrf, RoundMode::CAST_RINT, DIM);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
            Cast(lrf, lobf, RoundMode::CAST_NONE, DIM);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(gout[off], lobf, DIM);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
            for (int32_t g = 0; g < HC; ++g) {
                Mul(lsq, lrf[g * H], lrf[g * H], H);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(lred, lsq, lsq, H);
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                ss_arr[g] = lred.GetValue(0) / (float)H + eps;
            }
            for (int32_t g = 0; g < HC; ++g) {
                lred.SetValue(g, ss_arr[g]);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            Sqrt(lred, lred, 16);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            for (int32_t g = 0; g < HC; ++g) {
                float rrms = 1.0f / lred.GetValue(g);
                Muls(lrf[g * H], lrf[g * H], rrms, H);
            }
            PipeBarrier<PIPE_V>();
            if (w_shared) {
                for (int32_t g = 0; g < HC; ++g) {
                    Mul(lrf[g * H], lrf[g * H], lw1f, H);
                }
            } else {
                Mul(lrf, lrf, lw1f, DIM);
            }
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            Cast(lybf, lrf, RoundMode::CAST_RINT, DIM);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(gy[off], lybf, DIM);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s - 1) & 1]);
        if (e - s >= 2) {
            WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s) & 1]);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // Per-(row, group) path for small N decode (hoists 1+w when H <= HC_TILE) or large H
    int32_t total = N * HC;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    TPipe pipe;
    if (H <= HC_TILE && DIM <= HC_MAX_FAST_DIM && (H % 16 == 0)) {
        // Double-buffered pipelined per-(row, group) path:
        // Only loads the weight slice(s) actually touched by this core (4x less weight I/O at N<=16)!
        int32_t cnt = e - s;
        bool load_sparse_w = (!w_shared && cnt <= 2 && HC > 1);
        int32_t wlen = w_shared ? H : (load_sparse_w ? (cnt * H) : DIM);
        TBuf<TPosition::VECCALC> ub_w1f, ub_rbf0, ub_rbf1, ub_bbf0, ub_bbf1, ub_ibf0, ub_ibf1;
        TBuf<TPosition::VECCALC> ub_rf, ub_bf, ub_sq, ub_if, ub_red, ub_obf0, ub_obf1, ub_ybf0, ub_ybf1;
        pipe.InitBuffer(ub_w1f,  wlen * sizeof(float));
        pipe.InitBuffer(ub_rbf0, ((wlen > H) ? wlen : H) * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_rbf1, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_bbf0, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_bbf1, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ibf0, 16 * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ibf1, 16 * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_rf,   H * sizeof(float));
        pipe.InitBuffer(ub_bf,   H * sizeof(float));
        pipe.InitBuffer(ub_sq,   H * sizeof(float));
        pipe.InitBuffer(ub_if,   16 * sizeof(float));
        pipe.InitBuffer(ub_red,  64 * sizeof(float));
        pipe.InitBuffer(ub_obf0, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_obf1, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ybf0, H * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_ybf1, H * sizeof(bfloat16_t));

        LocalTensor<float> lw1f = ub_w1f.Get<float>();
        LocalTensor<bfloat16_t> lrbf[2] = {ub_rbf0.Get<bfloat16_t>(), ub_rbf1.Get<bfloat16_t>()};
        LocalTensor<bfloat16_t> lbbf[2] = {ub_bbf0.Get<bfloat16_t>(), ub_bbf1.Get<bfloat16_t>()};
        LocalTensor<bfloat16_t> libf[2] = {ub_ibf0.Get<bfloat16_t>(), ub_ibf1.Get<bfloat16_t>()};
        LocalTensor<float> lrf  = ub_rf.Get<float>();
        LocalTensor<float> lbf  = ub_bf.Get<float>();
        LocalTensor<float> lsq  = ub_sq.Get<float>();
        LocalTensor<float> lif  = ub_if.Get<float>();
        LocalTensor<float> lred = ub_red.Get<float>();
        LocalTensor<bfloat16_t> lobf[2] = {ub_obf0.Get<bfloat16_t>(), ub_obf1.Get<bfloat16_t>()};
        LocalTensor<bfloat16_t> lybf[2] = {ub_ybf0.Get<bfloat16_t>(), ub_ybf1.Get<bfloat16_t>()};

        if (load_sparse_w) {
            int32_t g0 = s % HC;
            DataCopy(lrbf[0][0], gw[(int64_t)g0 * H], H);
            if (cnt == 2) {
                int32_t g1 = (s + 1) % HC;
                DataCopy(lrbf[0][H], gw[(int64_t)g1 * H], H);
            }
        } else {
            DataCopy(lrbf[0], gw[0], wlen);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(lw1f, lrbf[0], RoundMode::CAST_NONE, wlen);
        PipeBarrier<PIPE_V>();
        Adds(lw1f, lw1f, 1.0f, wlen);
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams cp_inj{(uint16_t)1, (uint32_t)(HC * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> pad_inj{false, 0, 0, (bfloat16_t)0};
        const event_t ev_in[2]  = {EVENT_ID0, EVENT_ID1};
        const event_t ev_out[2] = {EVENT_ID2, EVENT_ID3};
        const event_t ev_y[2]   = {EVENT_ID4, EVENT_ID5};

        // Prime first task
        {
            int32_t r0 = s / HC;
            int64_t off0 = (int64_t)s * H;
            DataCopyPad(libf[0], ginj[(int64_t)r0 * stride_inj + inj_offset], cp_inj, pad_inj);
            DataCopy(lrbf[0], gres[off0], H);
            DataCopy(lbbf[0], gblk[(int64_t)r0 * H], H);
            SetFlag<HardEvent::MTE2_V>(ev_in[0]);
            SetFlag<HardEvent::MTE3_V>(ev_out[0]);
            SetFlag<HardEvent::MTE3_V>(ev_out[1]);
            SetFlag<HardEvent::MTE3_V>(ev_y[0]);
            SetFlag<HardEvent::MTE3_V>(ev_y[1]);
        }

        for (int32_t idx = s; idx < e; ++idx) {
            int32_t cur = (idx - s) & 1;
            int32_t nxt = cur ^ 1;
            if (idx + 1 < e) {
                if (idx > s) {
                    WaitFlag<HardEvent::V_MTE2>(ev_in[nxt]);
                }
                int32_t rn = (idx + 1) / HC;
                int64_t off_n = (int64_t)(idx + 1) * H;
                DataCopyPad(libf[nxt], ginj[(int64_t)rn * stride_inj + inj_offset], cp_inj, pad_inj);
                DataCopy(lrbf[nxt], gres[off_n], H);
                DataCopy(lbbf[nxt], gblk[(int64_t)rn * H], H);
                SetFlag<HardEvent::MTE2_V>(ev_in[nxt]);
            }
            int32_t g = idx % HC;
            int64_t off = (int64_t)idx * H;
            int32_t woff = w_shared ? 0 : (load_sparse_w ? ((idx - s) * H) : (g * H));

            WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);
            Cast(lif, libf[cur], RoundMode::CAST_NONE, 16);
            Cast(lrf, lrbf[cur], RoundMode::CAST_NONE, H);
            Cast(lbf, lbbf[cur], RoundMode::CAST_NONE, H);
            SetFlag<HardEvent::V_MTE2>(ev_in[cur]);
            PipeBarrier<PIPE_V>();
            Muls(lif, lif, -inv_hc, 16);
            PipeBarrier<PIPE_V>();
            Exp(lif, lif, 16);
            PipeBarrier<PIPE_V>();
            Adds(lif, lif, 1.0f, 16);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float sc = 2.0f / lif.GetValue(g);
            Axpy<float, float>(lrf, lbf, sc, H);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev_out[cur]);
            Cast(lobf[cur], lrf, RoundMode::CAST_RINT, H);
            SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
            PipeBarrier<PIPE_V>();
            // Cast back from BF16 to match exact reference rounding, while MTE3 stores lobf[cur]
            Cast(lrf, lobf[cur], RoundMode::CAST_NONE, H);
            WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
            DataCopy(gout[off], lobf[cur], H);
            SetFlag<HardEvent::MTE3_V>(ev_out[cur]);
            PipeBarrier<PIPE_V>();
            Mul(lsq, lrf, lrf, H);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(lred, lsq, lsq, H);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float ss = lred.GetValue(0);
            lred.SetValue(0, ss / (float)H + eps);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Sqrt(lred, lred, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float rrms = 1.0f / lred.GetValue(0);
            Muls(lrf, lrf, rrms, H);
            PipeBarrier<PIPE_V>();
            Mul(lrf, lrf, lw1f[woff], H);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev_y[cur]);
            Cast(lybf[cur], lrf, RoundMode::CAST_RINT, H);
            SetFlag<HardEvent::V_MTE3>(ev_y[cur]);
            WaitFlag<HardEvent::V_MTE3>(ev_y[cur]);
            DataCopy(gy[off], lybf[cur], H);
            SetFlag<HardEvent::MTE3_V>(ev_y[cur]);
        }
        WaitFlag<HardEvent::MTE3_V>(ev_out[0]);
        WaitFlag<HardEvent::MTE3_V>(ev_out[1]);
        WaitFlag<HardEvent::MTE3_V>(ev_y[0]);
        WaitFlag<HardEvent::MTE3_V>(ev_y[1]);
        WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s - 1) & 1]);
        if (e - s >= 2) {
            WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s) & 1]);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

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

    for (int32_t idx = s; idx < e; ++idx) {
        int32_t r = idx / HC;
        int32_t g = idx % HC;
        int64_t off = (int64_t)idx * H;
        int64_t woff = w_shared ? 0 : ((int64_t)g * H);
        {
            DataCopyExtParams cp_inj{(uint16_t)1, (uint32_t)(HC * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad_inj{false, 0, 0, (bfloat16_t)0};
            DataCopyPad(libf, ginj[(int64_t)r * stride_inj + inj_offset], cp_inj, pad_inj);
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
    int32_t N, int32_t H, int32_t HC, int32_t stride_inj, int32_t inj_offset, int32_t ntiles_h,
    uint32_t nblk, void* stream
) {
    acl_hc_combine_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)res, (GM_ADDR)blk, (GM_ADDR)inj, (GM_ADDR)out,
        N, H, HC, stride_inj, inj_offset, ntiles_h);
}

extern "C" void acl_hc_combine_norm_launch(
    void* res, void* blk, void* inj, void* w, void* out, void* y,
    int32_t N, int32_t H, int32_t HC, int32_t stride_inj, int32_t inj_offset,
    int32_t w_shared, int32_t row_mode, float eps,
    uint32_t nblk, void* stream
) {
    acl_hc_combine_norm_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)res, (GM_ADDR)blk, (GM_ADDR)inj, (GM_ADDR)w, (GM_ADDR)out, (GM_ADDR)y,
        N, H, HC, stride_inj, inj_offset, w_shared, row_mode, eps);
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
using CombineFn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using CombineNormFn = void (*)(void*, void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void*);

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
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v6", jt_hc_src(), "acl_hc_grouped_gemma_rmsnorm_launch"));
    return fn;
}
static SiluFn jt_hc_silu_fn() {
    static SiluFn fn = reinterpret_cast<SiluFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v6", jt_hc_src(), "acl_hc_silu_launch"));
    return fn;
}
static GateMixFn jt_hc_gatemix_fn() {
    static GateMixFn fn = reinterpret_cast<GateMixFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v6", jt_hc_src(), "acl_hc_gate_mix_launch"));
    return fn;
}
static CombineFn jt_hc_combine_fn() {
    static CombineFn fn = reinterpret_cast<CombineFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v6", jt_hc_src(), "acl_hc_combine_launch"));
    return fn;
}
static CombineNormFn jt_hc_combine_norm_fn() {
    static CombineNormFn fn = reinterpret_cast<CombineNormFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_hc_v6", jt_hc_src(), "acl_hc_combine_norm_launch"));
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
    return v.contiguous()


def _wrap_torch(v):
    import torch
    return torch.Tensor(v)


def _validate_hc_dims(dim: int, hc_count: int, fn_name: str) -> int:
    hc = int(hc_count)
    if hc < 1 or hc > 16:
        raise ValueError(f"{fn_name}: hc_count must be in [1, 16], got {hc}")
    if dim <= 0 or (dim % hc) != 0:
        raise ValueError(f"{fn_name}: dim={dim} must be positive and divisible by hc_count={hc}")
    return dim // hc


def acl_grouped_gemma_rmsnorm(x, weight, eps: float, num_groups: int):
    xv = _to_jt_contig(x)
    wv = _to_jt_contig(weight)
    N, DIM = int(xv.shape[0]), int(xv.shape[1])
    H = _validate_hc_dims(DIM, num_groups, "acl_grouped_gemma_rmsnorm")
    if N == 0:
        return x.new_empty(x.shape) if hasattr(x, "new_empty") else jt.empty(x.shape, dtype=xv.dtype)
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


def acl_hc_silu(x, hc_count: int, out_dim: int | None = None):
    xv = _to_jt_contig(x)
    N, stride_x = int(xv.shape[0]), int(xv.shape[1])
    hc = int(hc_count)
    if hc < 1 or hc > 16:
        raise ValueError(f"acl_hc_silu: hc_count must be in [1, 16], got {hc}")
    D = int(out_dim) if out_dim is not None else stride_x
    if D <= 0 or D > stride_x:
        raise ValueError(f"acl_hc_silu: out_dim={D} out of bounds for stride_x={stride_x}")
    if N == 0:
        return x.new_empty((0, D)) if hasattr(x, "new_empty") else jt.empty((0, D), dtype=xv.dtype)
    inv_hc = 1.0 / float(hc_count)
    key = ("silu", D, stride_x, int(hc_count))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_hc_silu_fn();
            CHECK(fn != nullptr) << "acl_hc_silu compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, out0_p, N, {D}, {stride_x}, {inv_hc:.9g}f,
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
    H = _validate_hc_dims(DIM, hc_count, "acl_hc_gate_mix")
    if int(gv.shape[0]) != N or int(gv.shape[1]) != DIM:
        raise ValueError(f"acl_hc_gate_mix: gate shape {tuple(gv.shape)} != ({N}, {DIM})")
    if N == 0:
        return x.new_empty((0, H)) if hasattr(x, "new_empty") else jt.empty((0, H), dtype=xv.dtype)
    key = ("gatemix", H, int(hc_count))
    src = _SRC_CACHE.get(key)
    if src is None:
        tile_h = (H + 511) // 512
        tile_1k = (H // 1024) if (int(hc_count) == 4 and H >= 1024 and (H % 1024 == 0)) else 0
        can_fast = 1 if (DIM <= 8192 and (H % 16 == 0)) else 0
        src = f"""
            auto fn = jt_hc_gatemix_fn();
            CHECK(fn != nullptr) << "acl_hc_gate_mix compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            int32_t cores = acl_ascendc_vector_cores();
            int32_t ntiles_h = ({can_fast} && N >= cores) ? 1 : (
                ({tile_1k} > 0 && N * {tile_h} > cores && N * {tile_1k} <= cores) ? {tile_1k} : {tile_h}
            );
            fn(in0_p, in1_p, out0_p, N, {H}, {int(hc_count)}, ntiles_h,
               jt_hc_nblk(N * ntiles_h), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code([(N, H)], ["bfloat16"], [xv, gv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    return _wrap_torch(out) if hasattr(x, "_var") else out


def _resolve_inj_offset(injection_logits, inj_offset: int | None) -> int:
    if inj_offset is not None:
        return int(inj_offset)
    off = getattr(injection_logits, "_acl_hc_inj_offset", 0)
    return int(off) if off else 0


def acl_hc_combine(residual, block_output, injection_logits, hc_count: int, inj_offset: int | None = None):
    rv = _to_jt_contig(residual)
    bv = _to_jt_contig(block_output)
    iv = _to_jt_contig(injection_logits)
    N, DIM = int(rv.shape[0]), int(rv.shape[1])
    H = _validate_hc_dims(DIM, hc_count, "acl_hc_combine")
    if N == 0:
        return residual.new_empty(residual.shape) if hasattr(residual, "new_empty") else jt.empty(residual.shape, dtype=rv.dtype)
    hc = int(hc_count)
    stride_inj = int(iv.shape[1])
    off = _resolve_inj_offset(injection_logits, inj_offset)
    if off < 0 or off + hc > stride_inj:
        raise ValueError(f"acl_hc_combine: inj_offset={off} + hc={hc} exceeds stride_inj={stride_inj}")
    key = ("combine", H, hc, stride_inj, off)
    src = _SRC_CACHE.get(key)
    if src is None:
        tile_h = (H + 511) // 512
        can_fast = 1 if (DIM <= 8192 and (H % 16 == 0) and int(hc_count) <= 16) else 0
        src = f"""
            auto fn = jt_hc_combine_fn();
            CHECK(fn != nullptr) << "acl_hc_combine compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            int32_t cores = acl_ascendc_vector_cores();
            int32_t ntiles_h = ({can_fast} && N >= cores) ? 1 : {tile_h};
            fn(in0_p, in1_p, in2_p, out0_p, N, {H}, {int(hc_count)}, {stride_inj}, {off}, ntiles_h,
               jt_hc_nblk(N * ntiles_h), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code([(N, DIM)], ["bfloat16"], [rv, bv, iv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    return _wrap_torch(out) if hasattr(residual, "_var") else out


def acl_hc_combine_norm(residual, block_output, injection_logits, weight, eps: float, hc_count: int, inj_offset: int | None = None):
    rv = _to_jt_contig(residual)
    bv = _to_jt_contig(block_output)
    iv = _to_jt_contig(injection_logits)
    wv = _to_jt_contig(weight)
    N, DIM = int(rv.shape[0]), int(rv.shape[1])
    H = _validate_hc_dims(DIM, hc_count, "acl_hc_combine_norm")
    if N == 0:
        if hasattr(residual, "new_empty"):
            return residual.new_empty(residual.shape), residual.new_empty(residual.shape)
        return jt.empty(residual.shape, dtype=rv.dtype), jt.empty(residual.shape, dtype=rv.dtype)
    hc = int(hc_count)
    w_shared = 1 if int(wv.numel()) == H else 0
    stride_inj = int(iv.shape[1])
    off = _resolve_inj_offset(injection_logits, inj_offset)
    if off < 0 or off + hc > stride_inj:
        raise ValueError(f"acl_hc_combine_norm: inj_offset={off} + hc={hc} exceeds stride_inj={stride_inj}")
    key = ("combine_norm", H, hc, stride_inj, off, w_shared, float(eps))
    src = _SRC_CACHE.get(key)
    if src is None:
        can_fast = 1 if (H <= 2048 and DIM <= 8192 and (H % 16 == 0) and int(hc_count) <= 16) else 0
        src = f"""
            auto fn = jt_hc_combine_norm_fn();
            CHECK(fn != nullptr) << "acl_hc_combine_norm compile failed";
            int32_t N = static_cast<int32_t>(in0->shape[0]);
            int32_t cores = acl_ascendc_vector_cores();
            int32_t row_mode = ({can_fast} && N >= cores) ? 1 : 0;
            uint32_t nblk = row_mode ? jt_hc_nblk(N) : jt_hc_nblk(N * {int(hc_count)});
            fn(in0_p, in1_p, in2_p, in3_p, out0_p, out1_p,
               N, {H}, {int(hc_count)}, {stride_inj}, {off}, {w_shared}, row_mode, {float(eps):.9g}f,
               nblk, acl_current_stream());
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

    # Zero-split strided fusion on GatedResidual: avoids 160 .split().contiguous() copies/step!
    gr_cls = getattr(module, "GatedResidual", None)
    if gr_cls is not None and not getattr(gr_cls, "_jittor_acl_zero_split_patched", False):
        def acl_gr_mix(self, hidden_states):
            xn = acl_grouped_gemma_rmsnorm(
                hidden_states,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            if self.use_combine:
                down_and_injection = self.input_mix_weight_down_block_inject(xn)
                lora = acl_hc_silu(down_and_injection, self.hc_count, out_dim=self.lora_rank)
                down_and_injection._acl_hc_inj_offset = self.lora_rank
                injection = down_and_injection
            else:
                lora = acl_hc_silu(self.input_mix_weight_down(xn), self.hc_count)
                injection = None
            gate = self.input_mix_weight_up(lora)
            block_input = acl_hc_gate_mix(xn, gate, self.hc_count)
            return hidden_states, block_input, injection

        def acl_gr_combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
            hidden_states, xn = acl_hc_combine_norm(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            if self.use_combine:
                down_and_injection = self.input_mix_weight_down_block_inject(xn)
                lora = acl_hc_silu(down_and_injection, self.hc_count, out_dim=self.lora_rank)
                down_and_injection._acl_hc_inj_offset = self.lora_rank
                injection = down_and_injection
            else:
                lora = acl_hc_silu(self.input_mix_weight_down(xn), self.hc_count)
                injection = None
            gate = self.input_mix_weight_up(lora)
            block_input = acl_hc_gate_mix(xn, gate, self.hc_count)
            return hidden_states, block_input, injection

        def acl_gr_combine(self, hidden_states, block_output, injection):
            return acl_hc_combine(hidden_states, block_output, injection, self.hc_count)

        set_attr(gr_cls, "mix", acl_gr_mix)
        set_attr(gr_cls, "combine_and_mix", acl_gr_combine_and_mix)
        set_attr(gr_cls, "combine", acl_gr_combine)
        set_attr(gr_cls, "_jittor_acl_zero_split_patched", True)

    set_attr(module, "_jittor_acl_qwen4_hc_patched", True)
    return True


PATCHES = {
    "vllm.models.qwen4_exp.amd.ops.hc": patch_qwen4_hc_ops,
    "vllm.models.qwen4_exp.amd.hyperconnection": patch_qwen4_hc_ops,
}
