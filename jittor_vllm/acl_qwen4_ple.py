"""Ascend 910B3 compressed FP8 N-gram PLE embedding lookup + dequantization for Qwen4.

Keeps the 19.07 GiB FP8 E4M3 N-gram table compressed as uint8 on NPU HBM
(4.77 GiB/rank on TP4, 9.54 GiB/rank on TP2) and dequantizes only the T*16
selected rows per step using a 40-AIV Ascend C vectorized UB Gather kernel.
"""
from __future__ import annotations

import numpy as np
import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active, _cached_prefix_view
from ._guards import host_numpy
from .acl_fp8 import _build_fp8_e4m3fn_lut

_ASCENDC_SRC = r"""
using namespace AscendC;

// Vectorized 40-AIV FP8 E4M3 -> BF16 sharded embedding gather.
// ids_gm:   int64 [M] (M = T * ngram_heads)
// table_gm: uint8 [local_rows, D]  (D = 128 in Qwen4, multiple of 32)
// lut_gm:   float32 [256] (pre-scaled E4M3 -> float32 LUT)
// out_gm:   bfloat16 [M, D]
extern "C" __global__ __aicore__ void acl_fp8_embedding_gather_kernel(
    GM_ADDR ids_gm,
    GM_ADDR table_gm,
    GM_ADDR lut_gm,
    GM_ADDR out_gm,
    int32_t M,
    int32_t D,
    int64_t vocab_start,
    int64_t vocab_end
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (M + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > M) e = M;
    if (s >= e) return;

    GlobalTensor<int64_t> g_ids;
    GlobalTensor<uint8_t> g_tbl;
    GlobalTensor<float> g_lut;
    GlobalTensor<bfloat16_t> g_out;
    g_ids.SetGlobalBuffer((__gm__ int64_t*)ids_gm);
    g_tbl.SetGlobalBuffer((__gm__ uint8_t*)table_gm);
    g_lut.SetGlobalBuffer((__gm__ float*)lut_gm);
    g_out.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    // Fast batched 16-row path when D <= 256 and D % 32 == 0
    if (D <= 256 && (D % 32 == 0)) {
        constexpr int BR = 16;
        int32_t bd = BR * D;
        TPipe pipe;
        TBuf<TPosition::VECCALC> ub_lut, ub_ids, ub_u8, ub_h, ub_i32, ub_f32, ub_bf, ub_zero;
        pipe.InitBuffer(ub_lut, 256 * sizeof(float));
        pipe.InitBuffer(ub_ids, BR * sizeof(int64_t));
        pipe.InitBuffer(ub_u8, bd * sizeof(uint8_t));
        pipe.InitBuffer(ub_h, bd * sizeof(half));
        pipe.InitBuffer(ub_i32, bd * sizeof(int32_t));
        pipe.InitBuffer(ub_f32, bd * sizeof(float));
        pipe.InitBuffer(ub_bf, bd * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_zero, D * sizeof(bfloat16_t));

        LocalTensor<float> l_lut = ub_lut.Get<float>();
        LocalTensor<int64_t> l_ids = ub_ids.Get<int64_t>();
        LocalTensor<uint8_t> l_u8 = ub_u8.Get<uint8_t>();
        LocalTensor<half> l_h = ub_h.Get<half>();
        LocalTensor<int32_t> l_i32 = ub_i32.Get<int32_t>();
        LocalTensor<uint32_t> l_u32 = ub_i32.Get<uint32_t>();
        LocalTensor<float> l_f32 = ub_f32.Get<float>();
        LocalTensor<bfloat16_t> l_bf = ub_bf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> l_zero = ub_zero.Get<bfloat16_t>();

        DataCopy(l_lut, g_lut[0], 256);
        Duplicate<float>(l_f32, 0.0f, D);
        PipeBarrier<PIPE_ALL>();
        Cast(l_zero, l_f32, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();

        bool valid_mask[BR];
        for (int32_t r0 = s; r0 < e; r0 += BR) {
            int32_t cnt = (e - r0 < BR) ? (e - r0) : BR;
            int32_t n_el = cnt * D;
            if (cnt == BR) {
                DataCopy(l_ids, g_ids[r0], BR);
            } else {
                DataCopyExtParams cp_id{(uint16_t)1, (uint32_t)(cnt * sizeof(int64_t)), 0, 0, 0};
                DataCopyPadExtParams<int64_t> pad_id{false, 0, 0, (int64_t)0};
                DataCopyPad(l_ids, g_ids[r0], cp_id, pad_id);
            }
            PipeBarrier<PIPE_ALL>();
            bool any_valid = false;
            bool all_valid = true;
            for (int32_t b = 0; b < cnt; ++b) {
                int64_t idx = l_ids.GetValue(b);
                if (idx >= vocab_start && idx < vocab_end) {
                    valid_mask[b] = true;
                    any_valid = true;
                    int64_t local_idx = idx - vocab_start;
                    DataCopy(l_u8[b * D], g_tbl[local_idx * D], D);
                } else {
                    valid_mask[b] = false;
                    all_valid = false;
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (!any_valid) {
                for (int32_t b = 0; b < cnt; ++b) {
                    DataCopy(g_out[(int64_t)(r0 + b) * D], l_zero, D);
                }
                PipeBarrier<PIPE_ALL>();
                continue;
            }
            Cast(l_h, l_u8, RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            Cast(l_i32, l_h, RoundMode::CAST_TRUNC, n_el);
            PipeBarrier<PIPE_V>();
            ShiftLeft(l_i32, l_i32, (int32_t)2, n_el);
            PipeBarrier<PIPE_V>();
            Gather(l_f32, l_lut, l_u32, (uint32_t)0, (uint32_t)n_el);
            PipeBarrier<PIPE_V>();
            if (!all_valid) {
                for (int32_t b = 0; b < cnt; ++b) {
                    if (!valid_mask[b]) {
                        Duplicate<float>(l_f32[b * D], 0.0f, D);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            Cast(l_bf, l_f32, RoundMode::CAST_RINT, n_el);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out[(int64_t)r0 * D], l_bf, n_el);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    TPipe pipe;
    int32_t d_pad = ((D + 31) / 32) * 32;
    TBuf<TPosition::VECCALC> ub_lut, ub_u8, ub_h, ub_i32, ub_f32, ub_bf, ub_zero;
    pipe.InitBuffer(ub_lut, 256 * sizeof(float));
    pipe.InitBuffer(ub_u8, d_pad * sizeof(uint8_t));
    pipe.InitBuffer(ub_h, d_pad * sizeof(half));
    pipe.InitBuffer(ub_i32, d_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_f32, d_pad * sizeof(float));
    pipe.InitBuffer(ub_bf, d_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_zero, d_pad * sizeof(bfloat16_t));

    LocalTensor<float> l_lut = ub_lut.Get<float>();
    LocalTensor<uint8_t> l_u8 = ub_u8.Get<uint8_t>();
    LocalTensor<half> l_h = ub_h.Get<half>();
    LocalTensor<int32_t> l_i32 = ub_i32.Get<int32_t>();
    LocalTensor<uint32_t> l_u32 = ub_i32.Get<uint32_t>();
    LocalTensor<float> l_f32 = ub_f32.Get<float>();
    LocalTensor<bfloat16_t> l_bf = ub_bf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> l_zero = ub_zero.Get<bfloat16_t>();

    // Load 256-entry pre-scaled LUT once per core (1 KB) and zero tile
    DataCopy(l_lut, g_lut[0], 256);
    Duplicate<float>(l_f32, 0.0f, d_pad);
    PipeBarrier<PIPE_ALL>();
    Cast(l_zero, l_f32, RoundMode::CAST_RINT, d_pad);
    PipeBarrier<PIPE_ALL>();

    for (int32_t r = s; r < e; ++r) {
        int64_t idx = g_ids.GetValue(r);
        int64_t out_off = (int64_t)r * D;
        if (idx < vocab_start || idx >= vocab_end) {
            DataCopy(g_out[out_off], l_zero, D);
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        int64_t local_idx = idx - vocab_start;
        DataCopy(l_u8, g_tbl[local_idx * D], D);
        PipeBarrier<PIPE_ALL>();
        // uint8 -> half -> int32 -> byte offset (* 4) -> UB Gather from l_lut
        Cast(l_h, l_u8, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(l_i32, l_h, RoundMode::CAST_TRUNC, D);
        PipeBarrier<PIPE_V>();
        ShiftLeft(l_i32, l_i32, (int32_t)2, D);
        PipeBarrier<PIPE_V>();
        Gather(l_f32, l_lut, l_u32, (uint32_t)0, (uint32_t)D);
        PipeBarrier<PIPE_V>();
        Cast(l_bf, l_f32, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[out_off], l_bf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_fp8_embedding_gather_launch(
    void* ids, void* tbl, void* lut, void* out,
    int32_t M, int32_t D, int64_t vocab_start, int64_t vocab_end,
    uint32_t nblk, void* stream
) {
    acl_fp8_embedding_gather_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)ids, (GM_ADDR)tbl, (GM_ADDR)lut, (GM_ADDR)out,
        M, D, vocab_start, vocab_end);
}

// Direct 40-AIV N-gram hash computation without materializing [max_reqs, max_tokens] buffer.
extern "C" __global__ __aicore__ void acl_ple_ngram_hash_kernel(
    GM_ADDR input_ids_gm,
    GM_ADDR qsl_gm,
    GM_ADDR ngram_ctx_gm,
    GM_ADDR mults_gm,
    GM_ADDR vsizes_gm,
    GM_ADDR offsets_gm,
    GM_ADDR out_ids_gm,
    int32_t T,
    int32_t num_reqs,
    int32_t ngram_size,
    int32_t heads_per_ngram,
    int32_t total_heads,
    int64_t eos_token_id
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    __gm__ int64_t* inp = (__gm__ int64_t*)input_ids_gm;
    __gm__ int64_t* qsl = (__gm__ int64_t*)qsl_gm;
    __gm__ int64_t* nctx = (__gm__ int64_t*)ngram_ctx_gm;
    __gm__ int64_t* mults = (__gm__ int64_t*)mults_gm;
    __gm__ int64_t* vsizes = (__gm__ int64_t*)vsizes_gm;
    __gm__ int64_t* offsets = (__gm__ int64_t*)offsets_gm;

    GlobalTensor<int64_t> g_out;
    g_out.SetGlobalBuffer((__gm__ int64_t*)out_ids_gm);

    int32_t ctx_len = ngram_size - 1;
    int64_t m_reg[8];
    for (int32_t k = 0; k < ngram_size && k < 8; ++k) m_reg[k] = mults[k];

    int32_t h_pad = ((total_heads + 3) / 4) * 4;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_out;
    pipe.InitBuffer(ub_out, h_pad * sizeof(int64_t));
    LocalTensor<int64_t> l_out = ub_out.Get<int64_t>();
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(total_heads * sizeof(int64_t)), 0, 0, 0};

    for (int32_t p = s; p < e; ++p) {
        int32_t lo = 0, hi = num_reqs + 1;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (qsl[mid] <= (int64_t)p) lo = mid + 1;
            else hi = mid;
        }
        int32_t r = lo - 1;
        if (r < 0) r = 0;
        if (r >= num_reqs) r = num_reqs - 1;

        int64_t req_start = qsl[r];
        int64_t col = (int64_t)p - req_start;
        if (col < 0) col = 0;

        int64_t shifted[8];
        shifted[0] = inp[p];
        bool hit_eos = false;
        for (int32_t sh = 1; sh < ngram_size && sh < 8; ++sh) {
            int64_t prev_col = col - sh;
            int64_t prev_tok;
            if (prev_col >= 0) {
                prev_tok = inp[req_start + prev_col];
            } else {
                int64_t ci = (int64_t)ctx_len + prev_col;
                if (ci >= 0 && ci < (int64_t)ctx_len) {
                    prev_tok = nctx[(int64_t)r * ctx_len + ci];
                } else {
                    prev_tok = eos_token_id;
                }
            }
            if (prev_tok == eos_token_id) hit_eos = true;
            shifted[sh] = hit_eos ? eos_token_id : prev_tok;
        }

        uint64_t running = (uint64_t)shifted[0] * (uint64_t)m_reg[0];
        for (int32_t ng = 2; ng <= ngram_size; ++ng) {
            running ^= (uint64_t)shifted[ng - 1] * (uint64_t)m_reg[ng - 1];
            int64_t mixed = (int64_t)running;
            int32_t h_base = (ng - 2) * heads_per_ngram;
            for (int32_t h = 0; h < heads_per_ngram; ++h) {
                int32_t idx = h_base + h;
                int64_t sz = vsizes[idx];
                int64_t rem = mixed % sz;
                if (rem < 0) rem += sz;
                l_out.SetValue(idx, rem + offsets[idx]);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[(int64_t)p * total_heads], l_out, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_ple_ngram_hash_launch(
    void* input_ids, void* qsl, void* ngram_ctx,
    void* mults, void* vsizes, void* offsets, void* out_ids,
    int32_t T, int32_t num_reqs, int32_t ngram_size,
    int32_t heads_per_ngram, int32_t total_heads, int64_t eos_token_id,
    uint32_t nblk, void* stream
) {
    acl_ple_ngram_hash_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)input_ids, (GM_ADDR)qsl, (GM_ADDR)ngram_ctx,
        (GM_ADDR)mults, (GM_ADDR)vsizes, (GM_ADDR)offsets, (GM_ADDR)out_ids,
        T, num_reqs, ngram_size, heads_per_ngram, total_heads, eos_token_id);
}

// 40-AIV dilated depthwise conv1d + SiLU + in-place state update (decode).
// Parallelized across 2D (h_tile, b) tasks so BS=1 splits H across all cores
// while high BS (BS=16..64) distributes requests across cores with wide contiguous DMA.
// x_gm:     bfloat16 [B, H]
// w_gm:     bfloat16 [K, H] (contiguous per tap)
// state_gm: bfloat16 [num_slots, state_total, H] (updated in-place at t_offset..t_offset+S-1)
// sidx_gm:  int64 [B] (NULL_BLOCK_ID = -1 or < 0 means invalid/padded; valid slots distinct per batch)
// hinit_gm: int32 [B] (1 = use initial state, 0 = zero initial state)
// out_gm:   bfloat16 [B, H]
extern "C" __global__ __aicore__ void acl_ple_short_conv_decode_kernel(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR state_gm,
    GM_ADDR sidx_gm,
    GM_ADDR hinit_gm,
    GM_ADDR out_gm,
    int32_t B,
    int32_t H,
    int32_t K,
    int32_t D,
    int32_t state_total,
    int32_t t_offset,
    int32_t num_slots,
    int64_t null_block_id
) {
    if (B <= 0 || H <= 0 || K <= 0) return;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    // Split H in units of 32 bf16 elements (64B cache line)
    int32_t nchunks = (H + 31) / 32;
    int32_t max_ch_per = 512 / K;
    if (max_ch_per < 1) max_ch_per = 1;
    if (max_ch_per > 64) max_ch_per = 64;
    int32_t min_hs = (nchunks + max_ch_per - 1) / max_ch_per;
    int32_t want_hs = (nblk + B - 1) / B;
    int32_t h_splits = (want_hs > min_hs) ? want_hs : min_hs;
    if (h_splits > nchunks) h_splits = nchunks;
    if (h_splits < 1) h_splits = 1;

    int32_t ch_per = (nchunks + h_splits - 1) / h_splits;
    int32_t max_clen = ch_per * 32;
    if (max_clen > H) max_clen = H;
    int32_t cpad = ((max_clen + 31) / 32) * 32;

    int32_t total_tasks = h_splits * B;
    int32_t t_per = (total_tasks + nblk - 1) / nblk;
    int32_t ts = bid * t_per;
    int32_t te = ts + t_per;
    if (te > total_tasks) te = total_tasks;
    if (ts >= te) return;

    int32_t S = (K - 1) * D;
    GlobalTensor<bfloat16_t> gx, gw, gst, gout;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gw.SetGlobalBuffer((__gm__ bfloat16_t*)w_gm);
    gst.SetGlobalBuffer((__gm__ bfloat16_t*)state_gm);
    gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);
    __gm__ int64_t* sidx = (__gm__ int64_t*)sidx_gm;
    __gm__ int32_t* hinit = (__gm__ int32_t*)hinit_gm;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_w, ub_bf, ub_x, ub_acc, ub_tmp, ub_zero;
    pipe.InitBuffer(ub_w, K * cpad * sizeof(float));
    pipe.InitBuffer(ub_bf, cpad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_x, cpad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_acc, cpad * sizeof(float));
    pipe.InitBuffer(ub_tmp, cpad * sizeof(float));
    pipe.InitBuffer(ub_zero, cpad * sizeof(bfloat16_t));

    LocalTensor<float> lw = ub_w.Get<float>();
    LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lx = ub_x.Get<bfloat16_t>();
    LocalTensor<float> lacc = ub_acc.Get<float>();
    LocalTensor<float> ltmp = ub_tmp.Get<float>();
    LocalTensor<bfloat16_t> lzero = ub_zero.Get<bfloat16_t>();

    // Zero buffer
    Duplicate<float>(ltmp, 0.0f, cpad);
    PipeBarrier<PIPE_V>();
    Cast(lzero, ltmp, RoundMode::CAST_RINT, cpad);
    PipeBarrier<PIPE_ALL>();

    int64_t slot_stride = (int64_t)state_total * H;
    int32_t loaded_hs = -1;
    int32_t cs = 0;
    int32_t clen = 0;

    for (int32_t task = ts; task < te; ++task) {
        int32_t hs = task / B;
        int32_t b = task - hs * B;
        if (hs != loaded_hs) {
            cs = hs * ch_per * 32;
            int32_t ce = cs + ch_per * 32;
            if (ce > H) ce = H;
            clen = ce - cs;
            loaded_hs = hs;
            if (clen <= 0) continue;
            for (int32_t k = 0; k < K; ++k) {
                DataCopy(lbf, gw[(int64_t)k * H + cs], clen);
                PipeBarrier<PIPE_ALL>();
                Cast(lw[k * cpad], lbf, RoundMode::CAST_NONE, clen);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (clen <= 0) continue;

        int64_t si = sidx[b];
        bool valid = (si != null_block_id && si >= 0 && si < (int64_t)num_slots);
        if (!valid) {
            DataCopy(gout[(int64_t)b * H + cs], lzero, clen);
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        bool use_init = (hinit[b] != 0);
        int64_t st_base = si * slot_stride + (int64_t)t_offset * H + cs;

        // Load x[b]
        DataCopy(lx, gx[(int64_t)b * H + cs], clen);
        PipeBarrier<PIPE_ALL>();
        Cast(ltmp, lx, RoundMode::CAST_NONE, clen);
        PipeBarrier<PIPE_V>();
        Mul(lacc, ltmp, lw[(K - 1) * cpad], clen);
        PipeBarrier<PIPE_V>();

        if (use_init && S > 0) {
            for (int32_t k = 0; k < K - 1; ++k) {
                DataCopy(lbf, gst[st_base + (int64_t)(k * D) * H], clen);
                PipeBarrier<PIPE_ALL>();
                Cast(ltmp, lbf, RoundMode::CAST_NONE, clen);
                PipeBarrier<PIPE_V>();
                Mul(ltmp, ltmp, lw[k * cpad], clen);
                PipeBarrier<PIPE_V>();
                Add(lacc, lacc, ltmp, clen);
                PipeBarrier<PIPE_V>();
            }
        }

        // SiLU(lacc) = lacc / (1 + exp(-lacc))
        Muls(ltmp, lacc, -1.0f, clen);
        PipeBarrier<PIPE_V>();
        Exp(ltmp, ltmp, clen);
        PipeBarrier<PIPE_V>();
        Adds(ltmp, ltmp, 1.0f, clen);
        PipeBarrier<PIPE_V>();
        Div(lacc, lacc, ltmp, clen);
        PipeBarrier<PIPE_V>();
        Cast(lbf, lacc, RoundMode::CAST_RINT, clen);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gout[(int64_t)b * H + cs], lbf, clen);
        PipeBarrier<PIPE_ALL>();

        // Update state[si, t_offset + 0..S-1, cs..ce]
        if (S > 0) {
            if (use_init) {
                for (int32_t j = 0; j < S - 1; ++j) {
                    DataCopy(lbf, gst[st_base + (int64_t)(j + 1) * H], clen);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(gst[st_base + (int64_t)j * H], lbf, clen);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                for (int32_t j = 0; j < S - 1; ++j) {
                    DataCopy(gst[st_base + (int64_t)j * H], lzero, clen);
                    PipeBarrier<PIPE_ALL>();
                }
            }
            DataCopy(gst[st_base + (int64_t)(S - 1) * H], lx, clen);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// 40-AIV dilated depthwise conv1d + SiLU + in-place state update (prefill).
// x_gm:     bfloat16 [T, H]
// w_gm:     bfloat16 [K, H]
// state_gm: bfloat16 [num_slots, state_total, H]
// qsl_gm:   int64 [num_reqs + 1]
// sidx_gm:  int64 [num_reqs]
// hinit_gm: int32 [num_reqs]
// out_gm:   bfloat16 [T, H]
extern "C" __global__ __aicore__ void acl_ple_short_conv_prefill_kernel(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR state_gm,
    GM_ADDR qsl_gm,
    GM_ADDR sidx_gm,
    GM_ADDR hinit_gm,
    GM_ADDR out_gm,
    int32_t num_reqs,
    int32_t H,
    int32_t K,
    int32_t D,
    int32_t state_total,
    int32_t t_offset,
    int32_t num_slots,
    int64_t null_block_id
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    // Fast 40-AIV token-parallel burst path when H <= 2048, H % 32 == 0, K <= 8
    // Race-free state rule: core 0 ALWAYS handles t in [0, first_end) with first_end >= S
    // (the ONLY tokens that can read gst[st_base]) and core 0 updates gst[st_base] after!
    if (H <= 2048 && (H % 32 == 0) && K <= 8) {
        int32_t S = (K - 1) * D;
        int32_t bt_max = (K <= 4) ? 4 : 2;
        int32_t b_el = bt_max * H;
        GlobalTensor<bfloat16_t> gx, gw, gst, gout;
        gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
        gw.SetGlobalBuffer((__gm__ bfloat16_t*)w_gm);
        gst.SetGlobalBuffer((__gm__ bfloat16_t*)state_gm);
        gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);
        __gm__ int64_t* qsl = (__gm__ int64_t*)qsl_gm;
        __gm__ int64_t* sidx = (__gm__ int64_t*)sidx_gm;
        __gm__ int32_t* hinit = (__gm__ int32_t*)hinit_gm;

        TPipe pipe;
        TBuf<TPosition::VECCALC> ub_w, ub_bf, ub_obf, ub_acc, ub_tmp, ub_zero;
        pipe.InitBuffer(ub_w, K * H * sizeof(float));
        pipe.InitBuffer(ub_bf, b_el * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_obf, b_el * sizeof(bfloat16_t));
        pipe.InitBuffer(ub_acc, b_el * sizeof(float));
        pipe.InitBuffer(ub_tmp, b_el * sizeof(float));
        pipe.InitBuffer(ub_zero, H * sizeof(bfloat16_t));

        LocalTensor<float> lw = ub_w.Get<float>();
        LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> lobf = ub_obf.Get<bfloat16_t>();
        LocalTensor<float> lacc = ub_acc.Get<float>();
        LocalTensor<float> ltmp = ub_tmp.Get<float>();
        LocalTensor<bfloat16_t> lzero = ub_zero.Get<bfloat16_t>();

        Duplicate<float>(ltmp, 0.0f, H);
        PipeBarrier<PIPE_V>();
        Cast(lzero, ltmp, RoundMode::CAST_RINT, H);
        PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < K; ++k) {
            DataCopy(lbf, gw[(int64_t)k * H], H);
            PipeBarrier<PIPE_ALL>();
            Cast(lw[k * H], lbf, RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_ALL>();
        }

        int64_t slot_stride = (int64_t)state_total * H;
        for (int32_t r = 0; r < num_reqs; ++r) {
            int64_t s0 = qsl[r];
            int64_t e0 = qsl[r + 1];
            int64_t L = e0 - s0;
            if (L <= 0) continue;
            int64_t si = sidx[r];
            bool valid = (si != null_block_id && si >= 0 && si < (int64_t)num_slots);

            // Partition [0, L) so core 0 covers [0, first_end) where first_end >= min(L, S)
            int64_t per = (L + (int64_t)nblk - 1) / (int64_t)nblk;
            int64_t first_end = ((int64_t)S > per) ? (int64_t)S : per;
            if (first_end > L) first_end = L;

            int64_t ts = 0, te = 0;
            if (bid == 0) {
                ts = 0;
                te = first_end;
            } else if (first_end < L && nblk > 1) {
                int64_t rem = L - first_end;
                int64_t per_other = (rem + (int64_t)(nblk - 1) - 1) / (int64_t)(nblk - 1);
                ts = first_end + (int64_t)(bid - 1) * per_other;
                te = ts + per_other;
                if (te > L) te = L;
            }

            if (!valid) {
                for (int64_t t = ts; t < te; ++t) {
                    DataCopy(gout[(s0 + t) * H], lzero, H);
                    PipeBarrier<PIPE_ALL>();
                }
                continue;
            }

            bool use_init = (hinit[r] != 0);
            int64_t st_base = si * slot_stride + (int64_t)t_offset * H;

            int64_t t = ts;
            // Prefix tokens t < S (only executed on core 0!)
            while (t < te && t < (int64_t)S) {
                DataCopy(lbf, gx[(s0 + t) * H], H);
                PipeBarrier<PIPE_ALL>();
                Cast(ltmp, lbf, RoundMode::CAST_NONE, H);
                PipeBarrier<PIPE_V>();
                Mul(lacc, ltmp, lw[(K - 1) * H], H);
                PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < K - 1; ++k) {
                    int64_t pos = t - (int64_t)(K - 1 - k) * D;
                    if (pos >= 0) {
                        DataCopy(lbf, gx[(s0 + pos) * H], H);
                        PipeBarrier<PIPE_ALL>();
                        Cast(ltmp, lbf, RoundMode::CAST_NONE, H);
                        PipeBarrier<PIPE_V>();
                        Mul(ltmp, ltmp, lw[k * H], H);
                        PipeBarrier<PIPE_V>();
                        Add(lacc, lacc, ltmp, H);
                        PipeBarrier<PIPE_V>();
                    } else if (use_init && (S + pos) >= 0) {
                        DataCopy(lbf, gst[st_base + (S + pos) * H], H);
                        PipeBarrier<PIPE_ALL>();
                        Cast(ltmp, lbf, RoundMode::CAST_NONE, H);
                        PipeBarrier<PIPE_V>();
                        Mul(ltmp, ltmp, lw[k * H], H);
                        PipeBarrier<PIPE_V>();
                        Add(lacc, lacc, ltmp, H);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Muls(ltmp, lacc, -1.0f, H);
                PipeBarrier<PIPE_V>();
                Exp(ltmp, ltmp, H);
                PipeBarrier<PIPE_V>();
                Adds(ltmp, ltmp, 1.0f, H);
                PipeBarrier<PIPE_V>();
                Div(lacc, lacc, ltmp, H);
                PipeBarrier<PIPE_V>();
                Cast(lobf, lacc, RoundMode::CAST_RINT, H);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gout[(s0 + t) * H], lobf, H);
                PipeBarrier<PIPE_ALL>();
                ++t;
            }

            // Steady-state burst tiles (t >= S: EVERY tap is contiguous in gx, zero gst reads!)
            while (t < te) {
                int32_t cnt = (int32_t)((te - t < (int64_t)bt_max) ? (te - t) : (int64_t)bt_max);
                int32_t nel = cnt * H;
                DataCopy(lbf, gx[(s0 + t) * H], nel);
                PipeBarrier<PIPE_ALL>();
                Cast(ltmp, lbf, RoundMode::CAST_NONE, nel);
                PipeBarrier<PIPE_V>();
                for (int32_t b = 0; b < cnt; ++b) {
                    Mul(lacc[b * H], ltmp[b * H], lw[(K - 1) * H], H);
                }
                PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < K - 1; ++k) {
                    int64_t pos0 = t - (int64_t)(K - 1 - k) * D;
                    DataCopy(lbf, gx[(s0 + pos0) * H], nel);
                    PipeBarrier<PIPE_ALL>();
                    Cast(ltmp, lbf, RoundMode::CAST_NONE, nel);
                    PipeBarrier<PIPE_V>();
                    for (int32_t b = 0; b < cnt; ++b) {
                        Mul(ltmp[b * H], ltmp[b * H], lw[k * H], H);
                    }
                    PipeBarrier<PIPE_V>();
                    Add(lacc, lacc, ltmp, nel);
                    PipeBarrier<PIPE_V>();
                }
                // Vectorized SiLU over all cnt * H elements in one pass
                Muls(ltmp, lacc, -1.0f, nel);
                PipeBarrier<PIPE_V>();
                Exp(ltmp, ltmp, nel);
                PipeBarrier<PIPE_V>();
                Adds(ltmp, ltmp, 1.0f, nel);
                PipeBarrier<PIPE_V>();
                Div(lacc, lacc, ltmp, nel);
                PipeBarrier<PIPE_V>();
                Cast(lobf, lacc, RoundMode::CAST_RINT, nel);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gout[(s0 + t) * H], lobf, nel);
                PipeBarrier<PIPE_ALL>();
                t += cnt;
            }

            // Final state update strictly on core 0 (all gst reads on t < S already completed above!)
            if (bid == 0 && S > 0) {
                for (int32_t j = 0; j < S; ++j) {
                    int64_t hidx = L + (int64_t)j;
                    if (hidx >= (int64_t)S) {
                        DataCopy(lbf, gx[(s0 + (hidx - S)) * H], H);
                        PipeBarrier<PIPE_ALL>();
                        DataCopy(gst[st_base + (int64_t)j * H], lbf, H);
                        PipeBarrier<PIPE_ALL>();
                    } else if (use_init) {
                        DataCopy(lbf, gst[st_base + hidx * H], H);
                        PipeBarrier<PIPE_ALL>();
                        DataCopy(gst[st_base + (int64_t)j * H], lbf, H);
                        PipeBarrier<PIPE_ALL>();
                    } else {
                        DataCopy(gst[st_base + (int64_t)j * H], lzero, H);
                        PipeBarrier<PIPE_ALL>();
                    }
                }
            }
        }
        return;
    }

    // Fallback: split H across cores
    int32_t nchunks = (H + 31) / 32;
    int32_t per = (nchunks + nblk - 1) / nblk;
    int32_t cs = bid * per * 32;
    int32_t ce = cs + per * 32;
    if (ce > H) ce = H;
    int32_t clen = ce - cs;
    if (clen <= 0) return;

    int32_t S = (K - 1) * D;
    GlobalTensor<bfloat16_t> gx, gw, gst, gout;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gw.SetGlobalBuffer((__gm__ bfloat16_t*)w_gm);
    gst.SetGlobalBuffer((__gm__ bfloat16_t*)state_gm);
    gout.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);
    __gm__ int64_t* qsl = (__gm__ int64_t*)qsl_gm;
    __gm__ int64_t* sidx = (__gm__ int64_t*)sidx_gm;
    __gm__ int32_t* hinit = (__gm__ int32_t*)hinit_gm;

    TPipe pipe;
    int32_t cpad = ((clen + 31) / 32) * 32;
    TBuf<TPosition::VECCALC> ub_w, ub_bf, ub_acc, ub_tmp, ub_zero;
    pipe.InitBuffer(ub_w, K * cpad * sizeof(float));
    pipe.InitBuffer(ub_bf, cpad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_acc, cpad * sizeof(float));
    pipe.InitBuffer(ub_tmp, cpad * sizeof(float));
    pipe.InitBuffer(ub_zero, cpad * sizeof(bfloat16_t));

    LocalTensor<float> lw = ub_w.Get<float>();
    LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
    LocalTensor<float> lacc = ub_acc.Get<float>();
    LocalTensor<float> ltmp = ub_tmp.Get<float>();
    LocalTensor<bfloat16_t> lzero = ub_zero.Get<bfloat16_t>();

    Duplicate<float>(ltmp, 0.0f, cpad);
    PipeBarrier<PIPE_V>();
    Cast(lzero, ltmp, RoundMode::CAST_RINT, cpad);
    PipeBarrier<PIPE_ALL>();

    for (int32_t k = 0; k < K; ++k) {
        DataCopy(lbf, gw[(int64_t)k * H + cs], clen);
        PipeBarrier<PIPE_ALL>();
        Cast(lw[k * cpad], lbf, RoundMode::CAST_NONE, clen);
        PipeBarrier<PIPE_ALL>();
    }

    int64_t slot_stride = (int64_t)state_total * H;
    for (int32_t r = 0; r < num_reqs; ++r) {
        int64_t s0 = qsl[r];
        int64_t e0 = qsl[r + 1];
        int64_t L = e0 - s0;
        if (L <= 0) continue;
        int64_t si = sidx[r];
        bool valid = (si != null_block_id && si >= 0 && si < (int64_t)num_slots);
        if (!valid) {
            for (int64_t t = 0; t < L; ++t) {
                DataCopy(gout[(s0 + t) * H + cs], lzero, clen);
                PipeBarrier<PIPE_ALL>();
            }
            continue;
        }
        bool use_init = (hinit[r] != 0);
        int64_t st_base = si * slot_stride + (int64_t)t_offset * H + cs;

        for (int64_t t = 0; t < L; ++t) {
            // k = K - 1 is always x[s0 + t]
            DataCopy(lbf, gx[(s0 + t) * H + cs], clen);
            PipeBarrier<PIPE_ALL>();
            Cast(ltmp, lbf, RoundMode::CAST_NONE, clen);
            PipeBarrier<PIPE_V>();
            Mul(lacc, ltmp, lw[(K - 1) * cpad], clen);
            PipeBarrier<PIPE_V>();

            for (int32_t k = 0; k < K - 1; ++k) {
                int64_t pos = t - (int64_t)(K - 1 - k) * D;
                if (pos >= 0) {
                    DataCopy(lbf, gx[(s0 + pos) * H + cs], clen);
                    PipeBarrier<PIPE_ALL>();
                    Cast(ltmp, lbf, RoundMode::CAST_NONE, clen);
                    PipeBarrier<PIPE_V>();
                    Mul(ltmp, ltmp, lw[k * cpad], clen);
                    PipeBarrier<PIPE_V>();
                    Add(lacc, lacc, ltmp, clen);
                    PipeBarrier<PIPE_V>();
                } else if (use_init && (S + pos) >= 0) {
                    DataCopy(lbf, gst[st_base + (S + pos) * H], clen);
                    PipeBarrier<PIPE_ALL>();
                    Cast(ltmp, lbf, RoundMode::CAST_NONE, clen);
                    PipeBarrier<PIPE_V>();
                    Mul(ltmp, ltmp, lw[k * cpad], clen);
                    PipeBarrier<PIPE_V>();
                    Add(lacc, lacc, ltmp, clen);
                    PipeBarrier<PIPE_V>();
                }
            }

            // SiLU
            Muls(ltmp, lacc, -1.0f, clen);
            PipeBarrier<PIPE_V>();
            Exp(ltmp, ltmp, clen);
            PipeBarrier<PIPE_V>();
            Adds(ltmp, ltmp, 1.0f, clen);
            PipeBarrier<PIPE_V>();
            Div(lacc, lacc, ltmp, clen);
            PipeBarrier<PIPE_V>();
            Cast(lbf, lacc, RoundMode::CAST_RINT, clen);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gout[(s0 + t) * H + cs], lbf, clen);
            PipeBarrier<PIPE_ALL>();
        }

        // Write final state = last S entries of [init_state (len S), x[s0..e0-1] (len L)]
        // NOTE: read-before-write shift when L < S (ascending j reads j+L > j, so safe in-place!)
        if (S > 0) {
            for (int32_t j = 0; j < S; ++j) {
                int64_t hidx = L + (int64_t)j;
                if (hidx >= (int64_t)S) {
                    DataCopy(lbf, gx[(s0 + (hidx - S)) * H + cs], clen);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(gst[st_base + (int64_t)j * H], lbf, clen);
                    PipeBarrier<PIPE_ALL>();
                } else if (use_init) {
                    DataCopy(lbf, gst[st_base + hidx * H], clen);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(gst[st_base + (int64_t)j * H], lbf, clen);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    DataCopy(gst[st_base + (int64_t)j * H], lzero, clen);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}

extern "C" void acl_ple_short_conv_decode_launch(
    void* x, void* w, void* state, void* sidx, void* hinit, void* out,
    int32_t B, int32_t H, int32_t K, int32_t D,
    int32_t state_total, int32_t t_offset, int32_t num_slots, int64_t null_block_id,
    uint32_t nblk, void* stream
) {
    acl_ple_short_conv_decode_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)w, (GM_ADDR)state, (GM_ADDR)sidx, (GM_ADDR)hinit, (GM_ADDR)out,
        B, H, K, D, state_total, t_offset, num_slots, null_block_id);
}

extern "C" void acl_ple_short_conv_prefill_launch(
    void* x, void* w, void* state, void* qsl, void* sidx, void* hinit, void* out,
    int32_t num_reqs, int32_t H, int32_t K, int32_t D,
    int32_t state_total, int32_t t_offset, int32_t num_slots, int64_t null_block_id,
    uint32_t nblk, void* stream
) {
    acl_ple_short_conv_prefill_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)w, (GM_ADDR)state, (GM_ADDR)qsl, (GM_ADDR)sidx, (GM_ADDR)hinit, (GM_ADDR)out,
        num_reqs, H, K, D, state_total, t_offset, num_slots, null_block_id);
}

// Multi-core stream-ordered in-place n-gram context shift for pure decode:
// nctx[r, 0..ctx_len-2] = nctx[r, 1..ctx_len-1]; nctx[r, ctx_len-1] = (int32)ids[r].
// Partitions requests on exact 32-byte GM sector boundaries so concurrent MTE3
// DataCopyPad writes across AI Cores never share a 32-byte cache line.
extern "C" __global__ __aicore__ void acl_ple_ngram_shift_inplace_kernel(
    GM_ADDR nctx_gm,
    GM_ADDR ids_gm,
    int32_t num_reqs,
    int32_t ctx_len,
    int32_t ids_is_i64
) {
    if (num_reqs <= 0 || ctx_len <= 0) return;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    // Smallest row alignment such that (req_align * ctx_len * 4) % 32 == 0.
    int32_t g = 8;
    int32_t c = ctx_len;
    while (c != 0) { int32_t t = g % c; g = c; c = t; }
    int32_t req_align = 8 / g;
    int32_t ngroups = (num_reqs + req_align - 1) / req_align;
    int32_t g_per = (ngroups + nblk - 1) / nblk;
    int32_t rs = bid * g_per * req_align;
    int32_t re = rs + g_per * req_align;
    if (re > num_reqs) re = num_reqs;
    int32_t rcnt = re - rs;
    if (rcnt <= 0) return;

    int32_t total = rcnt * ctx_len;
    int32_t tot_pad = ((total + 7) / 8) * 8;
    int32_t ids_pad = ((rcnt + 7) / 8) * 8;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_ctx, ub_ids32, ub_ids64;
    pipe.InitBuffer(ub_ctx, tot_pad * (int32_t)sizeof(int32_t));
    pipe.InitBuffer(ub_ids32, ids_pad * (int32_t)sizeof(int32_t));
    pipe.InitBuffer(ub_ids64, ids_pad * (int32_t)sizeof(int64_t));
    LocalTensor<int32_t> lctx = ub_ctx.Get<int32_t>();

    GlobalTensor<int32_t> gnctx;
    gnctx.SetGlobalBuffer((__gm__ int32_t*)nctx_gm + (int64_t)rs * ctx_len);
    DataCopyExtParams cp_ctx{(uint16_t)1, (uint32_t)(total * (int32_t)sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_ctx{false, 0, 0, 0};
    DataCopyPad(lctx, gnctx, cp_ctx, pad_ctx);

    if (ids_is_i64) {
        LocalTensor<int64_t> lids = ub_ids64.Get<int64_t>();
        GlobalTensor<int64_t> gids;
        gids.SetGlobalBuffer((__gm__ int64_t*)ids_gm + rs);
        DataCopyExtParams cp_id{(uint16_t)1, (uint32_t)(rcnt * (int32_t)sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> pad_id{false, 0, 0, 0};
        DataCopyPad(lids, gids, cp_id, pad_id);
        PipeBarrier<PIPE_ALL>();
        for (int32_t r = 0; r < rcnt; ++r) {
            int32_t base = r * ctx_len;
            for (int32_t j = 0; j + 1 < ctx_len; ++j) {
                lctx.SetValue(base + j, lctx.GetValue(base + j + 1));
            }
            lctx.SetValue(base + ctx_len - 1, (int32_t)lids.GetValue(r));
        }
    } else {
        LocalTensor<int32_t> lids = ub_ids32.Get<int32_t>();
        GlobalTensor<int32_t> gids;
        gids.SetGlobalBuffer((__gm__ int32_t*)ids_gm + rs);
        DataCopyExtParams cp_id{(uint16_t)1, (uint32_t)(rcnt * (int32_t)sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad_id{false, 0, 0, 0};
        DataCopyPad(lids, gids, cp_id, pad_id);
        PipeBarrier<PIPE_ALL>();
        for (int32_t r = 0; r < rcnt; ++r) {
            int32_t base = r * ctx_len;
            for (int32_t j = 0; j + 1 < ctx_len; ++j) {
                lctx.SetValue(base + j, lctx.GetValue(base + j + 1));
            }
            lctx.SetValue(base + ctx_len - 1, lids.GetValue(r));
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(gnctx, lctx, cp_ctx);
    PipeBarrier<PIPE_ALL>();
}

extern "C" void acl_ple_ngram_shift_inplace_launch(
    void* nctx, void* ids, int32_t num_reqs, int32_t ctx_len, int32_t ids_is_i64,
    uint32_t nblk, void* stream
) {
    acl_ple_ngram_shift_inplace_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)nctx, (GM_ADDR)ids, num_reqs, ctx_len, ids_is_i64);
}
"""

_HOST_HEADER = (r"""
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
namespace jittor { namespace {
using GatherFn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int64_t, int64_t, uint32_t, void*);
using HashFn = void (*)(void*, void*, void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, uint32_t, void*);
using ConvDecFn = void (*)(void*, void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, uint32_t, void*);
using ConvPreFn = void (*)(void*, void*, void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, uint32_t, void*);
using ShiftNgramFn = void (*)(void*, void*, int32_t, int32_t, int32_t, uint32_t, void*);
static const string& jt_ple_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static GatherFn jt_ple_gather_fn() {
    static GatherFn fn = reinterpret_cast<GatherFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_ple_v6", jt_ple_src(), "acl_fp8_embedding_gather_launch"));
    return fn;
}
static HashFn jt_ple_hash_fn() {
    static HashFn fn = reinterpret_cast<HashFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_ple_v6", jt_ple_src(), "acl_ple_ngram_hash_launch"));
    return fn;
}
static ConvDecFn jt_ple_conv_dec_fn() {
    static ConvDecFn fn = reinterpret_cast<ConvDecFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_ple_v6", jt_ple_src(), "acl_ple_short_conv_decode_launch"));
    return fn;
}
static ConvPreFn jt_ple_conv_pre_fn() {
    static ConvPreFn fn = reinterpret_cast<ConvPreFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_ple_v6", jt_ple_src(), "acl_ple_short_conv_prefill_launch"));
    return fn;
}
static ShiftNgramFn jt_ple_ngram_shift_fn() {
    static ShiftNgramFn fn = reinterpret_cast<ShiftNgramFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_ple_v6", jt_ple_src(), "acl_ple_ngram_shift_inplace_launch"));
    return fn;
}
static inline uint32_t jt_ple_nblk(int32_t M) {
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    if (M <= 0) return 1u;
    uint32_t u = static_cast<uint32_t>(M);
    return (u < cores) ? u : cores;
}
}}
""".replace("__SRC__", _ASCENDC_SRC))

_SRC_CACHE = {}


def acl_ple_ngram_shift_inplace(
    nctx_buf: jt.Var,
    input_ids: jt.Var,
    num_reqs: int,
    ctx_len: int,
    dep: jt.Var | None = None,
) -> None:
    """Stream-ordered in-place shift of nctx_buf[:num_reqs] appending input_ids[:num_reqs]."""
    num_reqs = int(num_reqs)
    ctx_len = int(ctx_len)
    if num_reqs <= 0 or ctx_len <= 0:
        return
    ids_is_i64 = 1 if str(input_ids.dtype).removeprefix("torch.") == "int64" else 0
    has_dep = dep is not None
    key = ("ple_ngram_shift", ids_is_i64, has_dep)
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_ple_ngram_shift_fn();
            CHECK(fn != nullptr);
            int32_t R = static_cast<int32_t>(in1->shape[0]);
            int32_t C = static_cast<int32_t>(in0->shape[1]);
            int32_t g = 8, c = C;
            while (c != 0) {{ int32_t t = g % c; g = c; c = t; }}
            int32_t req_align = 8 / g;
            int32_t ngroups = (R + req_align - 1) / req_align;
            fn(in0_p, in1_p, R, C, {ids_is_i64}, jt_ple_nblk(ngroups), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    ids_c = input_ids if int(input_ids.shape[0]) == num_reqs else input_ids[:num_reqs]
    if not ids_c._storage_is_contiguous():
        ids_c = ids_c.contiguous()
    ins = [nctx_buf, ids_c]
    if has_dep:
        ins.append(dep)
    tok = jt.code([(1,)], ["int8"], ins, cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    jt.sync([tok], False)


def build_scaled_fp8_lut_jt(scale_val: float) -> jt.Var:
    lut = (_build_fp8_e4m3fn_lut() * np.float32(scale_val)).astype(np.float32)
    return jt.array(lut)


def acl_fp8_embedding_gather(
    ids: jt.Var,
    table_u8: jt.Var,
    lut_f32: jt.Var,
    vocab_start: int,
    vocab_end: int,
) -> jt.Var:
    orig_shape = tuple(int(d) for d in ids.shape)
    D = int(table_u8.shape[1])
    flat = ids.reshape(-1)
    if str(flat.dtype).removeprefix("torch.") != "int64":
        flat = flat.int64()
    if not flat._storage_is_contiguous():
        flat = flat.contiguous()
    if not table_u8._storage_is_contiguous():
        table_u8 = table_u8.contiguous()
    M = int(flat.shape[0])
    if M == 0:
        return jt.empty((*orig_shape, D), dtype="bfloat16")
    key = (D, int(vocab_start), int(vocab_end))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_ple_gather_fn();
            CHECK(fn != nullptr) << "acl_fp8_embedding_gather compile failed";
            int32_t M = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, in1_p, in2_p, out0_p, M, {D}, {int(vocab_start)}LL, {int(vocab_end)}LL,
               jt_ple_nblk(M), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code(
        [(M, D)], ["bfloat16"], [flat, table_u8, lut_f32],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]
    return out.reshape(*orig_shape, D)


def patch_ple_common(module):
    """Allow PLEVocabParallelEmbedding to store uint8 FP8 weights on ACL + on-demand Ascend C dequant."""
    if getattr(module, "_jittor_acl_ple_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "PLEVocabParallelEmbedding", None)
    if cls is None:
        return False
    orig_init = cls.__init__
    orig_forward = cls.forward
    orig_loader = cls.weight_loader

    def _init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._acl_fp8_mode = False
        self._acl_fp8_lut = None
        self._acl_fp8_scale = 1.0
        # Register optional weight_scale parameter so AutoWeightsLoader accepts FP8 PLE checkpoints
        import torch
        from torch import nn
        if not hasattr(self, "weight_scale"):
            ws = nn.Parameter(torch.ones((1,), dtype=torch.bfloat16, device=self.weight.device), requires_grad=False)
            def _ws_loader(param, loaded_weight):
                val = float(loaded_weight.float().reshape(-1)[0].item())
                self._acl_fp8_scale = val
                self._acl_fp8_lut = build_scaled_fp8_lut_jt(val)
                param.data.fill_(val)
            ws.weight_loader = _ws_loader
            self.register_parameter("weight_scale", ws)

    def _weight_loader(self, param, loaded_weight, checkpoint_start=None):
        import torch
        dt_str = str(loaded_weight.dtype)
        is_fp8 = ("uint8" in dt_str or "float8" in dt_str)
        if is_fp8:
            # Convert self.weight storage to uint8 once (halves HBM: 19 GiB -> 9.5 GiB on TP2, 4.77 GiB on TP4!)
            if not self._acl_fp8_mode:
                rows, cols = int(param.shape[0]), int(param.shape[1])
                u8 = torch.zeros((rows, cols), dtype=torch.uint8, device=param.device)
                param.data = u8
                self._acl_fp8_mode = True
                if self._acl_fp8_lut is None:
                    self._acl_fp8_lut = build_scaled_fp8_lut_jt(self._acl_fp8_scale)
            lw = loaded_weight.view(torch.uint8) if "float8" in dt_str else loaded_weight
            if checkpoint_start is None:
                orig_loader(self, param, lw)
            else:
                module.copy_ple_embedding_shard_(
                    param, lw,
                    checkpoint_start=checkpoint_start,
                    tp_start=self.shard_indices.org_vocab_start_index,
                    tp_end=self.shard_indices.org_vocab_end_index,
                )
            return
        return orig_loader(self, param, loaded_weight, checkpoint_start=checkpoint_start)

    def _forward(self, input_):
        if not getattr(self, "_acl_fp8_mode", False):
            return orig_forward(self, input_)
        import torch
        from vllm.distributed import tensor_model_parallel_all_reduce
        lut = self._acl_fp8_lut
        if lut is None:
            lut = build_scaled_fp8_lut_jt(self._acl_fp8_scale)
            self._acl_fp8_lut = lut
        iv = input_._var if hasattr(input_, "_var") else input_
        wv = self.weight._var if hasattr(self.weight, "_var") else self.weight
        v_start = int(getattr(self, "vocab_start_index", self.shard_indices.org_vocab_start_index))
        v_end = int(getattr(self, "vocab_end_index", self.shard_indices.org_vocab_end_index))
        out_jt = acl_fp8_embedding_gather(
            iv, wv, lut,
            v_start,
            v_end,
        )
        out = torch.Tensor(out_jt)
        if self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    set_attr(cls, "__init__", _init)
    set_attr(cls, "weight_loader", _weight_loader)
    set_attr(cls, "forward", _forward)
    set_attr(module, "_jittor_acl_ple_patched", True)
    return True


def acl_ple_ngram_hash(
    input_ids: jt.Var,
    query_start_loc: jt.Var,
    ngram_context: jt.Var,
    layer_multipliers: jt.Var,
    ngram_heads_vocab_sizes: jt.Var,
    ngram_heads_offsets: jt.Var,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
) -> jt.Var:
    ii = input_ids.reshape(-1).int64().contiguous()
    qsl = query_start_loc.reshape(-1).int64().contiguous()
    nctx = ngram_context.int64().contiguous()
    mults = layer_multipliers.int64().contiguous()
    vsizes = ngram_heads_vocab_sizes.int64().contiguous()
    offsets = ngram_heads_offsets.int64().contiguous()
    T = int(ii.shape[0])
    total_heads = int(vsizes.shape[0])
    key = ("ple_hash", int(ngram_size), int(heads_per_ngram), total_heads, int(eos_token_id))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_ple_hash_fn();
            CHECK(fn != nullptr) << "acl_ple_ngram_hash_launch missing";
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in1->shape[0]) - 1;
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p,
               T, num_reqs, {int(ngram_size)}, {int(heads_per_ngram)}, {total_heads},
               static_cast<int64_t>({int(eos_token_id)}LL),
               jt_ple_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(T, total_heads)], ["int64"],
        [ii, qsl, nctx, mults, vsizes, offsets],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]




def acl_ple_short_conv_decode(
    x_bf16: jt.Var,
    w_kh_bf16: jt.Var,
    state_bf16: jt.Var,
    sidx: jt.Var,
    hinit: jt.Var | None,
    K: int,
    D: int,
    state_total: int,
    t_offset: int,
    num_slots: int,
    null_block_id: int,
) -> jt.Var:
    xv = x_bf16.contiguous()
    wv = w_kh_bf16.contiguous()
    sv = state_bf16
    B, H = int(xv.shape[0]), int(xv.shape[1])
    sidx64 = sidx.reshape(-1).int64().contiguous()
    hinit32 = (jt.ones((B,), dtype="int32") if hinit is None else hinit.reshape(-1).int32().contiguous())
    ns_dyn = (int(sv.shape[0]) == int(num_slots))
    ns_expr = "static_cast<int32_t>(in2->shape[0])" if ns_dyn else str(int(num_slots))
    key = ("ple_conv_dec_dyn", H, int(K), int(D), int(state_total), int(t_offset), -1 if ns_dyn else int(num_slots), int(null_block_id))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_ple_conv_dec_fn();
            CHECK(fn != nullptr) << "acl_ple_short_conv_decode_launch missing";
            int32_t B = static_cast<int32_t>(in0->shape[0]);
            int32_t num_slots = {ns_expr};
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p,
               B, {H}, {int(K)}, {int(D)}, {int(state_total)}, {int(t_offset)}, num_slots,
               static_cast<int64_t>({int(null_block_id)}LL),
               jt_ple_nblk(B * (({H} + 31) / 32)), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(B, H)], ["bfloat16"],
        [xv, wv, sv, sidx64, hinit32],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def acl_ple_short_conv_prefill(
    x_bf16: jt.Var,
    w_kh_bf16: jt.Var,
    state_bf16: jt.Var,
    qsl: jt.Var,
    sidx: jt.Var,
    hinit: jt.Var,
    K: int,
    D: int,
    state_total: int,
    t_offset: int,
    num_slots: int,
    null_block_id: int,
) -> jt.Var:
    xv = x_bf16.contiguous()
    wv = w_kh_bf16.contiguous()
    sv = state_bf16
    T, H = int(xv.shape[0]), int(xv.shape[1])
    qsl64 = qsl.reshape(-1).int64().contiguous()
    sidx64 = sidx.reshape(-1).int64().contiguous()
    hinit32 = hinit.reshape(-1).int32().contiguous()
    ns_dyn = (int(sv.shape[0]) == int(num_slots))
    ns_expr = "static_cast<int32_t>(in2->shape[0])" if ns_dyn else str(int(num_slots))
    key = ("ple_conv_pre_dyn", H, int(K), int(D), int(state_total), int(t_offset), -1 if ns_dyn else int(num_slots), int(null_block_id))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_ple_conv_pre_fn();
            CHECK(fn != nullptr) << "acl_ple_short_conv_prefill_launch missing";
            int32_t num_reqs = static_cast<int32_t>(in3->shape[0]) - 1;
            int32_t T_tok = static_cast<int32_t>(in0->shape[0]);
            int32_t num_slots = {ns_expr};
            int32_t blk_hint = ({H} <= 2048 && ({H} % 32 == 0) && {int(K)} <= 8) ? T_tok : ({H} / 32);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p,
               num_reqs, {H}, {int(K)}, {int(D)}, {int(state_total)}, {int(t_offset)}, num_slots,
               static_cast<int64_t>({int(null_block_id)}LL),
               jt_ple_nblk(blk_hint), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(T, H)], ["bfloat16"],
        [xv, wv, sv, qsl64, sidx64, hinit32],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def patch_ple_layer_amd(module):
    """Replace Qwen4ExpNGramEmbedding.forward on ACL with 40-AIV direct hash + FP8 gather."""
    if getattr(module, "_jittor_acl_ple_layer_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "Qwen4ExpNGramEmbedding", None)
    if cls is None:
        return False
    orig_forward = cls.forward

    def acl_ngram_forward(self, input_ids, query_start_loc, ngram_context):
        import torch
        if int(input_ids.numel()) == 0:
            return orig_forward(self, input_ids, query_start_loc, ngram_context)
        ii = input_ids._var if hasattr(input_ids, "_var") else input_ids
        qsl = query_start_loc._var if hasattr(query_start_loc, "_var") else query_start_loc
        num_reqs = int(qsl.shape[0]) - 1
        nctx_t = ngram_context[:num_reqs]
        nctx = nctx_t._var if hasattr(nctx_t, "_var") else nctx_t
        lm = self.layer_multipliers._var if hasattr(self.layer_multipliers, "_var") else self.layer_multipliers
        vs = self.ngram_heads_vocab_sizes._var if hasattr(self.ngram_heads_vocab_sizes, "_var") else self.ngram_heads_vocab_sizes
        off = self.ngram_heads_offsets._var if hasattr(self.ngram_heads_offsets, "_var") else self.ngram_heads_offsets
        ngram_ids_jt = acl_ple_ngram_hash(
            ii, qsl, nctx, lm, vs, off,
            int(self.ngram_size), int(self.heads_per_ngram), int(self.eos_token_id),
        )
        return self.ngram_embedding(torch.Tensor(ngram_ids_jt)).flatten(-2)

    set_attr(cls, "forward", acl_ngram_forward)

    # Also patch Qwen4ExpPLELayer._short_conv with 40-AIV Ascend C dilated depthwise conv1d
    ple_cls = getattr(module, "Qwen4ExpPLELayer", None)
    if ple_cls is not None:
        orig_short_conv = ple_cls._short_conv
        null_blk = int(getattr(module, "NULL_BLOCK_ID", -1))

        def acl_short_conv(self, inputs):
            import torch
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.mamba_utils import is_conv_state_dim_first

            fc = get_forward_context()
            am = fc.attn_metadata
            if am is None or not isinstance(am, dict):
                return orig_short_conv(self, inputs)
            meta = am.get(self.prefix)
            if meta is None:
                return orig_short_conv(self, inputs)
            # Only fast-path non-spec contiguous [num_slots, state_total, H] BF16 layout
            num_spec = int(getattr(meta, "num_spec_decodes", 0) or 0)
            if num_spec > 0 or is_conv_state_dim_first():
                return orig_short_conv(self, inputs)

            kv0 = self.kv_cache[0]
            if kv0.ndim != 3 or kv0.dtype != torch.bfloat16:
                return orig_short_conv(self, inputs)
            num_slots, state_total, H = int(kv0.shape[0]), int(kv0.shape[1]), int(kv0.shape[2])
            K = int(self.conv_kernel_size)
            D = int(self.short_conv_dilation)
            state_cap = int(self.conv_state_len + self.num_spec_tokens)
            t_offset = state_total - state_cap
            if t_offset < 0 or H % 32 != 0:
                return orig_short_conv(self, inputs)

            # Cache [K, H] contiguous BF16 weight on layer
            w_t = getattr(self, "_acl_conv_w_kh", None)
            if w_t is None or int(w_t.shape[0]) != K or int(w_t.shape[1]) != H:
                w_t = self.conv1d.weight.squeeze(1).to(dtype=torch.bfloat16).transpose(0, 1).contiguous()
                self._acl_conv_w_kh = w_t

            wv = w_t._var if hasattr(w_t, "_var") else w_t
            stv = kv0._var if hasattr(kv0, "_var") else kv0

            num_prefills = int(getattr(meta, "num_prefills", 0) or 0)
            num_decodes = int(getattr(meta, "num_decodes", 0) or 0)
            num_dec_toks = int(getattr(meta, "num_decode_tokens", 0) or 0)
            num_pre_toks = int(getattr(meta, "num_prefill_tokens", 0) or 0)
            num_actual = int(getattr(meta, "num_actual_tokens", inputs.shape[0]))
            x_act = inputs[:num_actual]
            if x_act.dtype != torch.bfloat16:
                x_act = x_act.to(torch.bfloat16)
            sidx_all = meta.state_indices_tensor

            _j = lambda t: (t._var if hasattr(t, "_var") else t)
            parts = []
            if num_prefills == 0:
                x_d = x_act
                sidx_d = sidx_all[: int(x_d.shape[0])]
                hinit_d = getattr(meta, "has_initial_states_d", None)
                out_d = acl_ple_short_conv_decode(
                    _j(x_d), wv, stv, _j(sidx_d),
                    (_j(hinit_d[: int(x_d.shape[0])]) if hinit_d is not None else None),
                    K, D, state_total, t_offset, num_slots, null_blk,
                )
                res = torch.Tensor(out_d)
                return res.to(inputs.dtype) if res.dtype != inputs.dtype else res

            if num_decodes > 0 and num_dec_toks > 0:
                x_d = x_act[:num_dec_toks]
                sidx_d = sidx_all[:num_decodes]
                hinit_d = getattr(meta, "has_initial_states_d", None)
                out_d = acl_ple_short_conv_decode(
                    _j(x_d), wv, stv, _j(sidx_d),
                    (_j(hinit_d[:num_decodes]) if hinit_d is not None else None),
                    K, D, state_total, t_offset, num_slots, null_blk,
                )
                parts.append(torch.Tensor(out_d))

            x_p = x_act[num_dec_toks : num_dec_toks + num_pre_toks]
            sidx_p = sidx_all[num_decodes : num_decodes + num_prefills]
            qsl_p = meta.non_spec_query_start_loc[-num_prefills - 1 :] - num_dec_toks
            hinit_p = meta.has_initial_states_p[:num_prefills]
            out_p = acl_ple_short_conv_prefill(
                _j(x_p), wv, stv, _j(qsl_p), _j(sidx_p), _j(hinit_p),
                K, D, state_total, t_offset, num_slots, null_blk,
            )
            parts.append(torch.Tensor(out_p))
            res = parts[0] if len(parts) == 1 else torch.vstack(parts)
            return res.to(inputs.dtype) if res.dtype != inputs.dtype else res

        set_attr(ple_cls, "_short_conv", acl_short_conv)
        orig_ple_fwd = ple_cls.forward
        def acl_ple_forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
            out = orig_ple_fwd(self, hidden_states, input_ids, query_start_loc, ngram_context)
            if out.dtype != hidden_states.dtype:
                out = out.to(dtype=hidden_states.dtype)
            return out
        set_attr(ple_cls, "forward", acl_ple_forward)

    set_attr(module, "_jittor_acl_ple_layer_patched", True)
    return True


def patch_ple_short_conv_builder_acl(module):
    cls = getattr(module, "PleShortConvAttentionMetadataBuilder", None)
    if cls is None or getattr(cls, "_jittor_acl_ple_sc_builder_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig_build = cls._build_non_spec_metadata

    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata
    from .acl_platform import acl_copy_prefix_async as _copy_prefix_async

    def _acl_upload_1d_cached(self, attr_buf, attr_sig, arr_np, torch_dtype, device):
        n = int(arr_np.shape[0])
        buf = getattr(self, attr_buf, None)
        if buf is None or int(buf.shape[0]) < n:
            import torch
            cap = max(n, int(getattr(self, "decode_cudagraph_max_bs", 0) or 0), 64)
            buf = torch.zeros((cap,), dtype=torch_dtype, device=device)
            jt.sync([buf])
            setattr(self, attr_buf, buf)
            setattr(self, attr_sig, None)
        sig = (id(buf), getattr(buf, "var_ptr", None), n, arr_np.tobytes()) if arr_np.nbytes <= 4096 else None
        if sig is None or getattr(self, attr_sig, None) != sig:
            arr_c = np.ascontiguousarray(arr_np)
            if buf._storage_is_contiguous() and _copy_prefix_async(buf, arr_c):
                setattr(self, attr_sig, sig)
            else:
                import torch
                setattr(self, attr_sig, None)
                buf[:n].copy_(torch.Tensor(jt.array(arr_c, dtype=buf.dtype)))
        return _cached_prefix_view(buf, n)

    def acl_build_non_spec_metadata(self, common_prefix_len, common_attn_metadata, fast_build=False, num_decode_draft_tokens_cpu=None, **kwargs):
        cm = common_attn_metadata
        if (cm.max_query_len == 1
                and num_decode_draft_tokens_cpu is None
                and int(getattr(self, "num_spec", 0) or 0) == 0
                and getattr(cm, "_num_computed_tokens_cpu", None) is not None
                and not getattr(cm._num_computed_tokens_cpu, "is_cuda", False)
                and not getattr(self, "use_full_cuda_graph", False)):
            import torch
            n_req = int(cm.num_reqs)
            n_tok = int(cm.num_actual_tokens)
            bt = getattr(cm, "block_table_tensor", None)
            col0 = getattr(bt, "_jittor_acl_bt_col0", None) if bt is not None else None
            m_mode = getattr(getattr(getattr(self, "vllm_config", None), "cache_config", None), "mamba_cache_mode", "none")
            sl_ub = getattr(cm, "seq_lens_cpu_upper_bound", None)
            is_pref = getattr(cm, "is_prefilling", None)
            # Direct pure-decode fast path: bypasses mamba_attn._compute_common_metadata (~1.6ms/step)
            # and guarantees contiguous 1D state_indices_tensor for C++ fast replay!
            fmeta = getattr(cm, "_acl_fast_cpu_meta", None)
            _fmeta_ok = (fmeta is not None and len(fmeta) >= 6 and fmeta[0] == n_req and fmeta[1] == n_tok)
            if (n_req > 0 and n_tok == n_req
                    and col0 is not None and len(col0) == n_req
                    and m_mode == "none"
                    and not getattr(self, "use_replayssm", False)
                    and (_fmeta_ok or (sl_ub is not None and not getattr(sl_ub, "is_cuda", False)
                                       and is_pref is not None and not getattr(is_pref, "is_cuda", False)))):
                if _fmeta_ok:
                    _has_first_pf = bool(fmeta[5])
                else:
                    sl_np = np.asarray(host_numpy(sl_ub[:n_req]), dtype=np.int32).reshape(-1)
                    ip_np = np.asarray(host_numpy(is_pref[:n_req]), dtype=np.bool_).reshape(-1)
                    _has_first_pf = bool(np.any(ip_np & (sl_np <= 1)))
                # Matches mamba_attn.py L459-483: only first-token prefills (is_pref & sl<=1) stay prefill.
                if not _has_first_pf:
                    nct_np = (
                        np.asarray(fmeta[3], dtype=np.int32).reshape(-1)
                        if _fmeta_ok
                        else np.asarray(host_numpy(cm._num_computed_tokens_cpu[:n_req]), dtype=np.int32).reshape(-1)
                    )
                    init_np = (nct_np > 0)
                    col0_np = np.asarray(col0, dtype=np.int32).reshape(-1)
                    dev = cm.query_start_loc.device
                    has_init_v = _acl_upload_1d_cached(self, "_acl_has_init_d_buf", "_acl_has_init_d_sig", init_np, torch.bool, dev)
                    si_v = _acl_upload_1d_cached(self, "_acl_ple_si_buf", "_acl_ple_si_sig", col0_np, torch.int32, dev)
                    empty_p = getattr(self, "_acl_empty_p_i32", None)
                    if empty_p is None:
                        empty_p = torch.empty((0,), dtype=torch.int32, device=dev)
                        self._acl_empty_p_i32 = empty_p
                    return PleShortConvAttentionMetadata(
                        num_prefills=0,
                        num_prefill_tokens=0,
                        num_decodes=n_req,
                        num_decode_tokens=n_req,
                        num_reqs=n_req,
                        has_initial_states_p=None,
                        query_start_loc_p=None,
                        num_computed_tokens_p=None,
                        state_indices_tensor_p=empty_p,
                        state_indices_tensor_d=si_v,
                        query_start_loc_d=None,
                        num_accepted_tokens=None,
                        block_idx_last_scheduled_token=None,
                        block_idx_first_scheduled_token_p=None,
                        block_idx_last_computed_token=None,
                        block_idx_last_scheduled_token_prev_step=None,
                        seq_lens=cm.seq_lens,
                        num_actual_tokens=n_tok,
                        spec_query_len=self.num_spec + 1,
                        max_prefill_query_len=0,
                        query_start_loc=cm.query_start_loc,
                        state_indices_tensor=si_v,
                        has_initial_states_d=has_init_v,
                        non_spec_query_start_loc=cm.query_start_loc,
                        num_decode_draft_tokens_cpu=None,
                    )
            from dataclasses import replace
            metadata = super(cls, self).build(
                common_prefix_len,
                cm,
                fast_build,
                num_accepted_tokens=None,
                **kwargs,
            )
            if metadata.num_prefills == 0 and metadata.num_decodes > 0:
                n_dec = int(metadata.num_decodes)
                state_indices_d = metadata.state_indices_tensor_d
                if state_indices_d is not None and state_indices_d.dim() > 1:
                    state_indices_d = state_indices_d[:, 0].contiguous()
                nct_np = np.asarray(host_numpy(cm._num_computed_tokens_cpu[:n_dec]), dtype=np.int32).reshape(-1)
                init_np = (nct_np > 0)
                has_init_v = _acl_upload_1d_cached(
                    self, "_acl_has_init_d_buf", "_acl_has_init_d_sig",
                    init_np, torch.bool, cm.query_start_loc.device,
                )
                return replace(
                    metadata,
                    num_actual_tokens=cm.num_actual_tokens,
                    spec_query_len=self.num_spec + 1,
                    max_prefill_query_len=0,
                    query_start_loc=cm.query_start_loc,
                    state_indices_tensor=(state_indices_d if state_indices_d is not None else metadata.state_indices_tensor),
                    has_initial_states_d=has_init_v,
                    non_spec_query_start_loc=cm.query_start_loc,
                    num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
                )
        return orig_build(self, common_prefix_len, common_attn_metadata, fast_build, num_decode_draft_tokens_cpu, **kwargs)

    set_attr(cls, "_build_non_spec_metadata", acl_build_non_spec_metadata)
    set_attr(cls, "_jittor_acl_ple_sc_builder_patched", True)
    return True


PATCHES = {
    "vllm.models.qwen4_exp.common.ple": patch_ple_common,
    "vllm.models.qwen4_exp.amd.ple_layer": patch_ple_layer_amd,
    "vllm.v1.attention.backends.short_conv_attn": patch_ple_short_conv_builder_acl,
}
