"""Ascend 910B3 native QSA (Query-Sparse Attention) kernels for Qwen4Exp / Qwen4Moe.

Implements:
  - apply_qsa_rope: 40-AIV Ascend C partial NeoX M-RoPE (rotary_dim=64, head_dim=128)
  - qsa_store_cache_rows: 40-AIV Ascend C scatter for BF16 key cache & int64 rope position cache
  - qsa_compress_groups_with_ratio: 40-AIV Ascend C 4-token group average + first-token position
  - qsa_select_paged_tokens:
      * Decode (all q_len == 1): CANN 8.5 hardware aclnnLightningIndexer (13.3 us/layer!)
      * Prefill/Mixed: Cube MQA ReLU matmul + exact causal block mask + top-k
      * 40-AIV Ascend C index expansion to [T, 2051] logical token indices
  - qsa_sparse_paged_attention:
      * Sparse path (seq_len > budget): 40-AIV Ascend C paged KV gather + CANN FIA (chunked for prefill)
"""
from __future__ import annotations
import os

import math
import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active

_ASCENDC_SRC = r"""
using namespace AscendC;

static __aicore__ inline void jt_dcci_out(GM_ADDR ptr) {
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer((__gm__ uint8_t*)ptr);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(g);
}


// 1. QSA partial NeoX M-RoPE: x [T, H, D] (D=128, ROT=64, HALF=32) -> out [T, H, D]
extern "C" __global__ __aicore__ void acl_qsa_rope_r64_kernel(
    GM_ADDR x_gm,
    GM_ADDR cs_gm,
    GM_ADDR pos_gm,
    GM_ADDR out_gm,
    int32_t T,
    int32_t H,
    int32_t D,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t interleaved,
    int32_t cs_is_bf16
) {
    constexpr int ROT = 64;
    constexpr int HALF = 32;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total = T * H;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gx, go, gcs_bf;
    GlobalTensor<float> gcs;
    GlobalTensor<int64_t> gpos;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gcs.SetGlobalBuffer((__gm__ float*)cs_gm);
    gcs_bf.SetGlobalBuffer((__gm__ bfloat16_t*)cs_gm);
    gpos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    TPipe pipe;
    int32_t d_pad = ((D + 15) / 16) * 16;
    TBuf<TPosition::VECCALC> ub_xbf, ub_x1, ub_x2, ub_y1, ub_y2, ub_t1, ub_t2;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_csbf0, ub_csbf1, ub_csbf2, ub_cos, ub_sin;
    pipe.InitBuffer(ub_xbf, d_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_x1, HALF * sizeof(float));
    pipe.InitBuffer(ub_x2, HALF * sizeof(float));
    pipe.InitBuffer(ub_y1, HALF * sizeof(float));
    pipe.InitBuffer(ub_y2, HALF * sizeof(float));
    pipe.InitBuffer(ub_t1, HALF * sizeof(float));
    pipe.InitBuffer(ub_t2, HALF * sizeof(float));
    pipe.InitBuffer(ub_cs0, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs1, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs2, ROT * sizeof(float));
    pipe.InitBuffer(ub_csbf0, ROT * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_csbf1, ROT * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_csbf2, ROT * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_cos, HALF * sizeof(float));
    pipe.InitBuffer(ub_sin, HALF * sizeof(float));

    LocalTensor<bfloat16_t> lxbf = ub_xbf.Get<bfloat16_t>();
    LocalTensor<float> lx1 = ub_x1.Get<float>();
    LocalTensor<float> lx2 = ub_x2.Get<float>();
    LocalTensor<float> ly1 = ub_y1.Get<float>();
    LocalTensor<float> ly2 = ub_y2.Get<float>();
    LocalTensor<float> lt1 = ub_t1.Get<float>();
    LocalTensor<float> lt2 = ub_t2.Get<float>();
    LocalTensor<float> lcs0 = ub_cs0.Get<float>();
    LocalTensor<float> lcs1 = ub_cs1.Get<float>();
    LocalTensor<float> lcs2 = ub_cs2.Get<float>();
    LocalTensor<bfloat16_t> lcsbf0 = ub_csbf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lcsbf1 = ub_csbf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lcsbf2 = ub_csbf2.Get<bfloat16_t>();
    LocalTensor<float> lcos = ub_cos.Get<float>();
    LocalTensor<float> lsin = ub_sin.Get<float>();

    int32_t last_t = -1;
    for (int32_t idx = s; idx < e; ++idx) {
        int32_t t = idx / H;
        if (t != last_t) {
            last_t = t;
            if (pos_ndim == 1) {
                int64_t p0 = gpos.GetValue(t);
                if (p0 < 0) p0 = 0;
                if (cs_is_bf16) {
                    DataCopy(lcsbf0, gcs_bf[p0 * ROT], ROT);
                    PipeBarrier<PIPE_ALL>();
                    Cast(lcs0, lcsbf0, RoundMode::CAST_NONE, ROT);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    DataCopy(lcs0, gcs[p0 * ROT], ROT);
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(lcos, lcs0[0], HALF);
                DataCopy(lsin, lcs0[HALF], HALF);
                PipeBarrier<PIPE_ALL>();
            } else {
                int64_t p0 = gpos.GetValue(t);
                int64_t p1 = gpos.GetValue(T + t);
                int64_t p2 = gpos.GetValue(2 * T + t);
                if (p0 < 0) p0 = 0;
                if (p1 < 0) p1 = 0;
                if (p2 < 0) p2 = 0;
                if (cs_is_bf16) {
                    DataCopy(lcsbf0, gcs_bf[p0 * ROT], ROT);
                    DataCopy(lcsbf1, gcs_bf[p1 * ROT], ROT);
                    DataCopy(lcsbf2, gcs_bf[p2 * ROT], ROT);
                    PipeBarrier<PIPE_ALL>();
                    Cast(lcs0, lcsbf0, RoundMode::CAST_NONE, ROT);
                    Cast(lcs1, lcsbf1, RoundMode::CAST_NONE, ROT);
                    Cast(lcs2, lcsbf2, RoundMode::CAST_NONE, ROT);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    DataCopy(lcs0, gcs[p0 * ROT], ROT);
                    DataCopy(lcs1, gcs[p1 * ROT], ROT);
                    DataCopy(lcs2, gcs[p2 * ROT], ROT);
                    PipeBarrier<PIPE_ALL>();
                }
                for (int i = 0; i < HALF; ++i) {
                    int src_axis = 0;
                    if (interleaved) {
                        if (i % 3 == 1 && i < 3 * S1) src_axis = 1;
                        else if (i % 3 == 2 && i < 3 * S2) src_axis = 2;
                    } else {
                        int s0 = HALF - S1 - S2;
                        if (i >= s0 + S1) src_axis = 2;
                        else if (i >= s0) src_axis = 1;
                    }
                    float cv = (src_axis == 0) ? lcs0.GetValue(i) : ((src_axis == 1) ? lcs1.GetValue(i) : lcs2.GetValue(i));
                    float sv = (src_axis == 0) ? lcs0.GetValue(HALF + i) : ((src_axis == 1) ? lcs1.GetValue(HALF + i) : lcs2.GetValue(HALF + i));
                    lcos.SetValue(i, cv);
                    lsin.SetValue(i, sv);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        int64_t off = (int64_t)idx * D;
        DataCopy(lxbf, gx[off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(lx1, lxbf[0], RoundMode::CAST_NONE, HALF);
        Cast(lx2, lxbf[HALF], RoundMode::CAST_NONE, HALF);
        PipeBarrier<PIPE_V>();
        Mul(ly1, lx1, lcos, HALF);
        Mul(lt1, lx2, lsin, HALF);
        Mul(ly2, lx2, lcos, HALF);
        Mul(lt2, lx1, lsin, HALF);
        PipeBarrier<PIPE_V>();
        Sub(ly1, ly1, lt1, HALF);
        Add(ly2, ly2, lt2, HALF);
        PipeBarrier<PIPE_V>();
        Cast(lxbf[0], ly1, RoundMode::CAST_RINT, HALF);
        Cast(lxbf[HALF], ly2, RoundMode::CAST_RINT, HALF);
        PipeBarrier<PIPE_ALL>();
        DataCopy(go[off], lxbf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// 2a. Store BF16 rows [T, D] into cache [num_blocks, page_size, 1, D]
extern "C" __global__ __aicore__ void acl_qsa_store_bf16_kernel(
    GM_ADDR cache_gm,
    GM_ADDR slots_gm,
    GM_ADDR rows_gm,
    int32_t T,
    int32_t num_blocks,
    int32_t page_size,
    int32_t D,
    int64_t st_c_blk,
    int64_t st_c_tok,
    int64_t st_r_row
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gc, gr;
    GlobalTensor<int64_t> gs;
    gc.SetGlobalBuffer((__gm__ bfloat16_t*)cache_gm);
    gs.SetGlobalBuffer((__gm__ int64_t*)slots_gm);
    gr.SetGlobalBuffer((__gm__ bfloat16_t*)rows_gm);

    TPipe pipe;
    int32_t d_pad = ((D + 15) / 16) * 16;
    TBuf<TPosition::VECCALC> ub_row;
    pipe.InitBuffer(ub_row, d_pad * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> lrow = ub_row.Get<bfloat16_t>();

    for (int32_t r = s; r < e; ++r) {
        int64_t slot = gs.GetValue(r);
        if (slot < 0) continue;
        int64_t blk = slot / page_size;
        int64_t tok = slot % page_size;
        if (blk < 0 || blk >= num_blocks) continue;
        DataCopy(lrow, gr[(int64_t)r * st_r_row], D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gc[blk * st_c_blk + tok * st_c_tok], lrow, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// 2b. Store int64 rows [T, 3] into rope_position_cache [num_blocks, page_size, 1, 3]
extern "C" __global__ __aicore__ void acl_qsa_store_i64_kernel(
    GM_ADDR cache_gm,
    GM_ADDR slots_gm,
    GM_ADDR rows_gm,
    int32_t T,
    int32_t num_blocks,
    int32_t page_size,
    int64_t st_c_blk,
    int64_t st_c_tok,
    int64_t st_r_row
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<int64_t> gc, gr, gs;
    gc.SetGlobalBuffer((__gm__ int64_t*)cache_gm);
    gs.SetGlobalBuffer((__gm__ int64_t*)slots_gm);
    gr.SetGlobalBuffer((__gm__ int64_t*)rows_gm);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 32);
    LocalTensor<int64_t> lbuf = ub_buf.Get<int64_t>();
    DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> pad_in{false, 0, 0, 0};
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};
    for (int32_t r = s; r < e; ++r) {
        int64_t slot = gs.GetValue(r);
        if (slot < 0) continue;
        int64_t blk = slot / page_size;
        int64_t tok = slot % page_size;
        if (blk < 0 || blk >= num_blocks) continue;
        int64_t dst = blk * st_c_blk + tok * st_c_tok;
        int64_t src = (int64_t)r * st_r_row;
        DataCopyPad(lbuf, gr[src], cp_in, pad_in);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gc[dst], lbuf, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// 3. Compress 4-token groups into pooled [T, 1, D] + first_positions [T, 3]
extern "C" __global__ __aicore__ void acl_qsa_compress_groups_kernel(
    GM_ADDR raw_keys_gm,
    GM_ADDR raw_pos_gm,
    GM_ADDR state_cache_gm,
    GM_ADDR rope_cache_gm,
    GM_ADDR state_bt_gm,
    GM_ADDR tok2req_gm,
    GM_ADDR qstart_gm,
    GM_ADDR logpos_gm,
    GM_ADDR comp_slots_gm,
    GM_ADDR pooled_gm,
    GM_ADDR first_pos_gm,
    int32_t T,
    int32_t num_state_blocks,
    int32_t num_reqs,
    int32_t ring_size,
    int32_t compress_ratio,
    int32_t D,
    int32_t load_rope_pos,
    int64_t st_sc_blk,
    int64_t st_sc_tok,
    int64_t st_rc_blk,
    int64_t st_rc_tok,
    int64_t st_bt_req
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> graw, gsc, gpool;
    graw.SetGlobalBuffer((__gm__ bfloat16_t*)raw_keys_gm);
    gsc.SetGlobalBuffer((__gm__ bfloat16_t*)state_cache_gm);
    gpool.SetGlobalBuffer((__gm__ bfloat16_t*)pooled_gm);

    __gm__ int64_t* raw_pos = (__gm__ int64_t*)raw_pos_gm;
    __gm__ int64_t* rope_cache = (__gm__ int64_t*)rope_cache_gm;
    __gm__ int32_t* bt = (__gm__ int32_t*)state_bt_gm;
    __gm__ int32_t* t2r = (__gm__ int32_t*)tok2req_gm;
    __gm__ int32_t* qsl = (__gm__ int32_t*)qstart_gm;
    __gm__ int32_t* lpos = (__gm__ int32_t*)logpos_gm;
    __gm__ int64_t* cslots = (__gm__ int64_t*)comp_slots_gm;
    __gm__ int64_t* fpos = (__gm__ int64_t*)first_pos_gm;

    TPipe pipe;
    int32_t d_pad = ((D + 15) / 16) * 16;
    GlobalTensor<int64_t> gfpos;
    gfpos.SetGlobalBuffer((__gm__ int64_t*)first_pos_gm);
    TBuf<TPosition::VECCALC> ub_bf, ub_f, ub_acc, ub_obf, ub_fp;
    pipe.InitBuffer(ub_bf, d_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_f, d_pad * sizeof(float));
    pipe.InitBuffer(ub_acc, d_pad * sizeof(float));
    pipe.InitBuffer(ub_obf, d_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_fp, 32);
    LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
    LocalTensor<float> lf = ub_f.Get<float>();
    LocalTensor<float> lacc = ub_acc.Get<float>();
    LocalTensor<bfloat16_t> lobf = ub_obf.Get<bfloat16_t>();
    LocalTensor<int64_t> lfp = ub_fp.Get<int64_t>();
    DataCopyExtParams cp_fp{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};

    float inv_r = 1.0f / (float)compress_ratio;

    for (int32_t row = s; row < e; ++row) {
        int32_t req = t2r[row];
        int32_t end_pos = lpos[row];
        int64_t cslot = cslots[row];
        bool valid_req = (req >= 0 && req < num_reqs);
        int32_t qstart = valid_req ? qsl[req] : 0;
        int32_t qend = valid_req ? qsl[req + 1] : 0;
        bool valid = valid_req && (row >= qstart) && (row < qend) && (end_pos >= compress_ratio - 1) && (cslot >= 0);

        if (!valid) {
            Duplicate<float>(lacc, 0.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(lobf, lacc, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gpool[(int64_t)row * D], lobf, D);
            PipeBarrier<PIPE_ALL>();
            lfp.SetValue(0, (int64_t)0); lfp.SetValue(1, (int64_t)0); lfp.SetValue(2, (int64_t)0);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(gfpos[(int64_t)row * 3], lfp, cp_fp);
            PipeBarrier<PIPE_ALL>();
            continue;
        }

        int32_t chunk_start = end_pos - (row - qstart);
        int32_t sblk = bt[(int64_t)req * st_bt_req];
        bool valid_sblk = (sblk >= 0 && sblk < num_state_blocks);

        Duplicate<float>(lacc, 0.0f, D);
        for (int32_t off = 0; off < compress_ratio; ++off) {
            int32_t pos = end_pos - (compress_ratio - 1 - off);
            if (pos >= chunk_start) {
                int32_t rrow = qstart + (pos - chunk_start);
                if (rrow >= qstart && rrow < qend && rrow < T) {
                    DataCopy(lbf, graw[(int64_t)rrow * D], D);
                    PipeBarrier<PIPE_ALL>();
                    Cast(lf, lbf, RoundMode::CAST_NONE, D);
                    PipeBarrier<PIPE_V>();
                    Add(lacc, lacc, lf, D);
                    PipeBarrier<PIPE_V>();
                }
            } else if (valid_sblk) {
                int64_t ring_pos = pos % ring_size;
                DataCopy(lbf, gsc[(int64_t)sblk * st_sc_blk + ring_pos * st_sc_tok], D);
                PipeBarrier<PIPE_ALL>();
                Cast(lf, lbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Add(lacc, lacc, lf, D);
                PipeBarrier<PIPE_V>();
            }
        }
        Muls(lacc, lacc, inv_r, D);
        PipeBarrier<PIPE_V>();
        Cast(lobf, lacc, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gpool[(int64_t)row * D], lobf, D);
        PipeBarrier<PIPE_ALL>();

        int32_t first_pos = end_pos - compress_ratio + 1;
        int64_t p0 = 0, p1 = 0, p2 = 0;
        if (load_rope_pos) {
            if (first_pos >= chunk_start) {
                int32_t rrow = qstart + (first_pos - chunk_start);
                if (rrow >= qstart && rrow < qend && rrow < T) {
                    p0 = raw_pos[(int64_t)rrow * 3 + 0];
                    p1 = raw_pos[(int64_t)rrow * 3 + 1];
                    p2 = raw_pos[(int64_t)rrow * 3 + 2];
                }
            } else if (valid_sblk) {
                int64_t ring_pos = first_pos % ring_size;
                int64_t roff = (int64_t)sblk * st_rc_blk + ring_pos * st_rc_tok;
                p0 = rope_cache[roff + 0];
                p1 = rope_cache[roff + 1];
                p2 = rope_cache[roff + 2];
            }
        } else {
            p0 = first_pos; p1 = first_pos; p2 = first_pos;
        }
        lfp.SetValue(0, p0); lfp.SetValue(1, p1); lfp.SetValue(2, p2);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gfpos[(int64_t)row * 3], lfp, cp_fp);
        PipeBarrier<PIPE_ALL>();
    }
}

// 4. Expand compressed block indices [T, block_topk] -> logical token indices [T, out_width]
extern "C" __global__ __aicore__ void acl_qsa_expand_indices_kernel(
    GM_ADDR blk_idx_gm,
    GM_ADDR logpos_gm,
    GM_ADDR seqlens_gm,
    GM_ADDR tok2req_gm,
    GM_ADDR out_idx_gm,
    int32_t T,
    int32_t num_reqs,
    int32_t block_topk,
    int32_t compress_ratio,
    int32_t out_width
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    __gm__ int32_t* bidx = (__gm__ int32_t*)blk_idx_gm;
    __gm__ int32_t* lpos = (__gm__ int32_t*)logpos_gm;
    __gm__ int32_t* slen = (__gm__ int32_t*)seqlens_gm;
    __gm__ int32_t* t2r = (__gm__ int32_t*)tok2req_gm;
    GlobalTensor<int32_t> gout;
    gout.SetGlobalBuffer((__gm__ int32_t*)out_idx_gm);

    TPipe pipe;
    int32_t ow_pad = ((out_width + 7) / 8) * 8;
    TBuf<TPosition::VECCALC> ub_out;
    pipe.InitBuffer(ub_out, ow_pad * sizeof(int32_t));
    LocalTensor<int32_t> lout = ub_out.Get<int32_t>();
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(out_width * sizeof(int32_t)), 0, 0, 0};

    for (int32_t r = s; r < e; ++r) {
        int32_t req = t2r[r];
        int32_t qpos = lpos[r];
        int32_t sl = (req >= 0 && req < num_reqs) ? slen[req] : 0;
        int32_t max_tok = (qpos + 1 < sl) ? (qpos + 1) : sl;
        int32_t visible_blks = max_tok / compress_ratio;
        int32_t tail_start = visible_blks * compress_ratio;
        __gm__ int32_t* src = bidx + (int64_t)r * block_topk;

        int32_t write = 0;
        if (visible_blks <= block_topk) {
            for (int32_t t = 0; t < max_tok && write < out_width; ++t) {
                lout.SetValue(write++, t);
            }
        } else {
            for (int32_t j = 0; j < block_topk; ++j) {
                int32_t b = src[j];
                if (b >= 0 && b < visible_blks) {
                    int32_t base = b * compress_ratio;
                    for (int32_t o = 0; o < compress_ratio; ++o) {
                        lout.SetValue(write++, base + o);
                    }
                }
            }
            for (int32_t t = tail_start; t < max_tok && write < out_width; ++t) {
                lout.SetValue(write++, t);
            }
        }
        while (write < out_width) {
            lout.SetValue(write++, -1);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gout[(int64_t)r * out_width], lout, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// 5. Block-4 Batched DMA Gather of selected paged K, V into contiguous [C, K_sel, HKV, D]
// Every selected block b produces 4 consecutive tokens [4b..4b+3] within a single physical page
// (since page_size=128 is a multiple of 4). Batching 8 x 4-token blocks (32 tokens = 16KB K + 16KB V)
// per PipeBarrier cuts barriers 31x and quadruples DMA burst size!
extern "C" __global__ __aicore__ void acl_qsa_gather_kv_kernel(
    GM_ADDR kcache_gm,
    GM_ADDR vcache_gm,
    GM_ADDR idx_gm,
    GM_ADDR bt_gm,
    GM_ADDR tok2req_gm,
    GM_ADDR kout_gm,
    GM_ADDR vout_gm,
    GM_ADDR vlen_gm,
    int32_t C,
    int32_t K_sel,
    int32_t page_size,
    int32_t num_blocks,
    int32_t bt_width,
    int32_t num_reqs,
    int32_t HKV,
    int32_t D
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();

    GlobalTensor<bfloat16_t> gkc, gvc, gko, gvo;
    gkc.SetGlobalBuffer((__gm__ bfloat16_t*)kcache_gm);
    gvc.SetGlobalBuffer((__gm__ bfloat16_t*)vcache_gm);
    gko.SetGlobalBuffer((__gm__ bfloat16_t*)kout_gm);
    gvo.SetGlobalBuffer((__gm__ bfloat16_t*)vout_gm);

    __gm__ int32_t* lidx = (__gm__ int32_t*)idx_gm;
    __gm__ int32_t* bt = (__gm__ int32_t*)bt_gm;
    __gm__ int32_t* t2r = (__gm__ int32_t*)tok2req_gm;

    TPipe pipe;
    int32_t hd = HKV * D;
    constexpr int32_t GRP = 4;
    constexpr int32_t MAX_BATCH = 24;
    int32_t BATCH = (hd > 0) ? (6144 / hd) : 24; // Keep K+V UB <= 96 KiB for all hd (24 at hd=256, 12 at hd=512, 6 at hd=1024)
    if (BATCH > MAX_BATCH) BATCH = MAX_BATCH;
    if (BATCH < 1) BATCH = 1;
    int32_t grp_elems = GRP * hd;
    int32_t batch_elems = BATCH * grp_elems;
    constexpr int32_t MAX_BT_CACHE = 512;

    TBuf<TPosition::VECCALC> ub_k, ub_v, ub_z, ub_idx, ub_bt;
    pipe.InitBuffer(ub_k, batch_elems * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_v, batch_elems * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_z, grp_elems * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_idx, ((MAX_BATCH * GRP + 7) / 8) * 8 * sizeof(int32_t));
    pipe.InitBuffer(ub_bt, MAX_BT_CACHE * sizeof(int32_t));
    LocalTensor<bfloat16_t> lk = ub_k.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lv = ub_v.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lz = ub_z.Get<bfloat16_t>();
    LocalTensor<int32_t> lidx_ub = ub_idx.Get<int32_t>();
    LocalTensor<int32_t> lbt_ub = ub_bt.Get<int32_t>();
    GlobalTensor<int32_t> gidx, gbt;
    gidx.SetGlobalBuffer((__gm__ int32_t*)idx_gm);
    gbt.SetGlobalBuffer((__gm__ int32_t*)bt_gm);
    Duplicate<bfloat16_t>(lz, (bfloat16_t)0.0f, grp_elems);
    PipeBarrier<PIPE_ALL>();

    int32_t n_groups = (K_sel + GRP - 1) / GRP;
    int32_t total_g = C * n_groups;
    int32_t per = (total_g + nblk - 1) / nblk;
    int32_t gs = bid * per;
    int32_t ge = gs + per;
    if (ge > total_g) ge = total_g;
    if (gs >= ge) return;

    int64_t st_blk = (int64_t)page_size * hd;
    int32_t cached_req = -2;
    int32_t bt_cached_w = (bt_width <= MAX_BT_CACHE) ? bt_width : MAX_BT_CACHE;

    int32_t cur = gs;
    while (cur < ge) {
        int32_t r0 = cur / n_groups;
        int32_t g0 = cur % n_groups;
        int32_t req = t2r[r0];
        bool req_ok = (req >= 0 && req < num_reqs);
        int32_t max_b = ge - cur;
        if (max_b > BATCH) max_b = BATCH;
        if (g0 + max_b > n_groups) max_b = n_groups - g0;

        // DMA-load indices for this batch into UB (eliminates ~96 scalar GM reads!)
        int32_t j_base = g0 * GRP;
        int32_t n_idx = max_b * GRP;
        if (j_base + n_idx > K_sel) n_idx = K_sel - j_base;
        DataCopyExtParams cp_idx{(uint16_t)1, (uint32_t)(n_idx * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad_idx{false, 0, 0, 0};
        DataCopyPad(lidx_ub, gidx[(int64_t)r0 * K_sel + j_base], cp_idx, pad_idx);
        if (req_ok && req != cached_req && bt_cached_w > 0) {
            DataCopyExtParams cp_bt{(uint16_t)1, (uint32_t)(bt_cached_w * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(lbt_ub, gbt[(int64_t)req * bt_width], cp_bt, pad_idx);
            cached_req = req;
        }
        PipeBarrier<PIPE_ALL>();

        int32_t b_cnt = 0;
        int64_t srcs[MAX_BATCH];
        int32_t lens[MAX_BATCH];
        int32_t is_zero[MAX_BATCH];

        for (int32_t m = 0; m < max_b; ++m) {
            int32_t j0 = (g0 + m) * GRP;
            int32_t rem = K_sel - j0;
            int32_t glen = (rem < GRP) ? rem : GRP;
            int32_t ioff = m * GRP;
            int32_t t0 = lidx_ub.GetValue(ioff);
            if (t0 < 0 || !req_ok) {
                bool all_neg = true;
                if (req_ok) {
                    for (int32_t k = 1; k < glen; ++k) {
                        if (lidx_ub.GetValue(ioff + k) >= 0) { all_neg = false; break; }
                    }
                }
                if (all_neg) {
                    srcs[m] = -1;
                    lens[m] = glen;
                    is_zero[m] = 1;
                    b_cnt++;
                    continue;
                }
                break;
            }
            int32_t lpage = t0 / page_size;
            int32_t poff = t0 % page_size;
            bool contig = (poff + glen <= page_size) && (lpage < bt_width);
            if (contig) {
                for (int32_t k = 1; k < glen; ++k) {
                    if (lidx_ub.GetValue(ioff + k) != t0 + k) { contig = false; break; }
                }
            }
            if (!contig) break;
            int32_t pblk = (lpage < bt_cached_w) ? lbt_ub.GetValue(lpage) : bt[(int64_t)req * bt_width + lpage];
            if (pblk < 0 || pblk >= num_blocks) {
                srcs[m] = -1;
                lens[m] = glen;
                is_zero[m] = 1;
            } else {
                srcs[m] = (int64_t)pblk * st_blk + (int64_t)poff * hd;
                lens[m] = glen;
                is_zero[m] = 0;
            }
            b_cnt++;
        }

        if (b_cnt > 0) {
            bool any_load = false;
            for (int32_t m = 0; m < b_cnt; ++m) {
                if (!is_zero[m]) {
                    int32_t uoff = m * grp_elems;
                    int32_t cnt = lens[m] * hd;
                    DataCopy(lk[uoff], gkc[srcs[m]], cnt);
                    DataCopy(lv[uoff], gvc[srcs[m]], cnt);
                    any_load = true;
                }
            }
            if (any_load) PipeBarrier<PIPE_ALL>();
            bool all_full_valid = true;
            for (int32_t m = 0; m < b_cnt; ++m) {
                if (is_zero[m] || lens[m] != GRP) { all_full_valid = false; break; }
            }
            int64_t dst_base = ((int64_t)r0 * K_sel + (int64_t)g0 * GRP) * hd;
            if (all_full_valid) {
                int32_t tot_cnt = b_cnt * grp_elems;
                DataCopy(gko[dst_base], lk[0], tot_cnt);
                DataCopy(gvo[dst_base], lv[0], tot_cnt);
            } else {
                for (int32_t m = 0; m < b_cnt; ++m) {
                    int64_t dst = ((int64_t)r0 * K_sel + (int64_t)(g0 + m) * GRP) * hd;
                    int32_t cnt = lens[m] * hd;
                    if (is_zero[m]) {
                        DataCopy(gko[dst], lz[0], cnt);
                        DataCopy(gvo[dst], lz[0], cnt);
                    } else {
                        int32_t uoff = m * grp_elems;
                        DataCopy(gko[dst], lk[uoff], cnt);
                        DataCopy(gvo[dst], lv[uoff], cnt);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            cur += b_cnt;
        } else {
            int32_t j0 = g0 * GRP;
            int32_t rem = K_sel - j0;
            int32_t glen = (rem < GRP) ? rem : GRP;
            for (int32_t k = 0; k < glen; ++k) {
                int32_t j = j0 + k;
                int32_t tok = lidx[(int64_t)r0 * K_sel + j];
                int64_t dst = ((int64_t)r0 * K_sel + j) * hd;
                if (tok < 0 || !req_ok) {
                    DataCopy(gko[dst], lz[0], hd);
                    DataCopy(gvo[dst], lz[0], hd);
                    PipeBarrier<PIPE_ALL>();
                    continue;
                }
                int32_t lpage = tok / page_size;
                int32_t poff = tok % page_size;
                int32_t pblk = (lpage < bt_width) ? bt[(int64_t)req * bt_width + lpage] : -1;
                if (pblk < 0 || pblk >= num_blocks) {
                    DataCopy(gko[dst], lz[0], hd);
                    DataCopy(gvo[dst], lz[0], hd);
                    PipeBarrier<PIPE_ALL>();
                    continue;
                }
                int64_t src = (int64_t)pblk * st_blk + (int64_t)poff * hd;
                DataCopy(lk[0], gkc[src], hd);
                DataCopy(lv[0], gvc[src], hd);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gko[dst], lk[0], hd);
                DataCopy(gvo[dst], lv[0], hd);
                PipeBarrier<PIPE_ALL>();
            }
            cur += 1;
        }
    }
}

extern "C" void acl_qsa_rope_r64_launch(
    void* x, void* cs, void* pos, void* out,
    int32_t T, int32_t H, int32_t D, int32_t pos_ndim, int32_t S1, int32_t S2, int32_t interleaved, int32_t cs_is_bf16,
    uint32_t nblk, void* stream
) {
    acl_qsa_rope_r64_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)cs, (GM_ADDR)pos, (GM_ADDR)out,
        T, H, D, pos_ndim, S1, S2, interleaved, cs_is_bf16);
}

extern "C" void acl_qsa_store_bf16_launch(
    void* cache, void* slots, void* rows,
    int32_t T, int32_t num_blocks, int32_t page_size, int32_t D,
    int64_t st_c_blk, int64_t st_c_tok, int64_t st_r_row,
    uint32_t nblk, void* stream
) {
    acl_qsa_store_bf16_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)cache, (GM_ADDR)slots, (GM_ADDR)rows,
        T, num_blocks, page_size, D, st_c_blk, st_c_tok, st_r_row);
}

extern "C" void acl_qsa_store_i64_launch(
    void* cache, void* slots, void* rows,
    int32_t T, int32_t num_blocks, int32_t page_size,
    int64_t st_c_blk, int64_t st_c_tok, int64_t st_r_row,
    uint32_t nblk, void* stream
) {
    acl_qsa_store_i64_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)cache, (GM_ADDR)slots, (GM_ADDR)rows,
        T, num_blocks, page_size, st_c_blk, st_c_tok, st_r_row);
}

extern "C" void acl_qsa_compress_groups_launch(
    void* raw_keys, void* raw_pos, void* state_cache, void* rope_cache,
    void* state_bt, void* tok2req, void* qstart, void* logpos, void* comp_slots,
    void* pooled, void* first_pos,
    int32_t T, int32_t num_state_blocks, int32_t num_reqs, int32_t ring_size,
    int32_t compress_ratio, int32_t D, int32_t load_rope_pos,
    int64_t st_sc_blk, int64_t st_sc_tok, int64_t st_rc_blk, int64_t st_rc_tok, int64_t st_bt_req,
    uint32_t nblk, void* stream
) {
    acl_qsa_compress_groups_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)raw_keys, (GM_ADDR)raw_pos, (GM_ADDR)state_cache, (GM_ADDR)rope_cache,
        (GM_ADDR)state_bt, (GM_ADDR)tok2req, (GM_ADDR)qstart, (GM_ADDR)logpos, (GM_ADDR)comp_slots,
        (GM_ADDR)pooled, (GM_ADDR)first_pos,
        T, num_state_blocks, num_reqs, ring_size, compress_ratio, D, load_rope_pos,
        st_sc_blk, st_sc_tok, st_rc_blk, st_rc_tok, st_bt_req);
}

extern "C" void acl_qsa_expand_indices_launch(
    void* blk_idx, void* logpos, void* seqlens, void* tok2req, void* out_idx,
    int32_t T, int32_t num_reqs, int32_t block_topk, int32_t compress_ratio, int32_t out_width,
    uint32_t nblk, void* stream
) {
    acl_qsa_expand_indices_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)blk_idx, (GM_ADDR)logpos, (GM_ADDR)seqlens, (GM_ADDR)tok2req, (GM_ADDR)out_idx,
        T, num_reqs, block_topk, compress_ratio, out_width);
}

extern "C" void acl_qsa_gather_kv_launch(
    void* kcache, void* vcache, void* idx, void* bt, void* tok2req,
    void* kout, void* vout, void* vlen,
    int32_t C, int32_t K_sel, int32_t page_size, int32_t num_blocks, int32_t bt_width,
    int32_t num_reqs, int32_t HKV, int32_t D,
    uint32_t nblk, void* stream
) {
    acl_qsa_gather_kv_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)kcache, (GM_ADDR)vcache, (GM_ADDR)idx, (GM_ADDR)bt, (GM_ADDR)tok2req,
        (GM_ADDR)kout, (GM_ADDR)vout, (GM_ADDR)vlen,
        C, K_sel, page_size, num_blocks, bt_width, num_reqs, HKV, D);
}

// 40-AIV Ascend C replacement for _build_qsa_metadata_torch (zero D2H sync, ~15us).
extern "C" __global__ __aicore__ void acl_qsa_build_metadata_kernel(
    GM_ADDR qsl_gm,
    GM_ADDR seqlens_gm,
    GM_ADDR cslot_gm,
    GM_ADDR bt_gm,
    GM_ADDR t2r_gm,
    GM_ADDR lpos_gm,
    GM_ADDR slot_gm,
    GM_ADDR kwork_gm,
    int32_t num_reqs,
    int32_t num_tokens,
    int32_t max_num_work,
    int32_t storage_block_size,
    int32_t compress_ratio,
    int32_t circular_buffer_size,
    int32_t bt_cols,
    int64_t bt_stride0,
    int64_t bt_stride1,
    int32_t need_slot
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();

    GlobalTensor<int32_t> g_qsl;
    GlobalTensor<int32_t> g_sl;
    GlobalTensor<int64_t> g_cslot;
    GlobalTensor<int32_t> g_bt;
    GlobalTensor<int32_t> g_t2r;
    GlobalTensor<int64_t> g_lpos;
    GlobalTensor<int64_t> g_slot;
    GlobalTensor<int32_t> g_kw;
    g_qsl.SetGlobalBuffer((__gm__ int32_t*)qsl_gm);
    g_sl.SetGlobalBuffer((__gm__ int32_t*)seqlens_gm);
    g_cslot.SetGlobalBuffer((__gm__ int64_t*)cslot_gm);
    g_bt.SetGlobalBuffer((__gm__ int32_t*)bt_gm);
    g_t2r.SetGlobalBuffer((__gm__ int32_t*)t2r_gm);
    g_lpos.SetGlobalBuffer((__gm__ int64_t*)lpos_gm);
    g_slot.SetGlobalBuffer((__gm__ int64_t*)slot_gm);
    g_kw.SetGlobalBuffer((__gm__ int32_t*)kwork_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_t2r, ub_lpos, ub_slot, ub_kw;
    constexpr int32_t CH = 64;
    pipe.InitBuffer(ub_t2r, CH * sizeof(int32_t));
    pipe.InitBuffer(ub_lpos, CH * sizeof(int64_t));
    pipe.InitBuffer(ub_slot, CH * sizeof(int64_t));
    pipe.InitBuffer(ub_kw, CH * 2 * sizeof(int32_t));
    LocalTensor<int32_t> lt2r = ub_t2r.Get<int32_t>();
    LocalTensor<int64_t> llpos = ub_lpos.Get<int64_t>();
    LocalTensor<int64_t> lslot = ub_slot.Get<int64_t>();
    LocalTensor<int32_t> lkw = ub_kw.Get<int32_t>();

    int32_t num_mapped_tokens = (num_reqs > 0) ? g_qsl.GetValue(num_reqs) : 0;
    // Part 1: token_to_req, logical_positions, slot_mapping
    if (num_tokens > 0) {
        int32_t per = (num_tokens + nblk - 1) / nblk;
        int32_t ts = bid * per;
        int32_t te = ts + per;
        if (te > num_tokens) te = num_tokens;
        for (int32_t c0 = ts; c0 < te; c0 += CH) {
            int32_t clen = te - c0;
            if (clen > CH) clen = CH;
            for (int32_t i = 0; i < clen; ++i) {
                int32_t tok = c0 + i;
                if (tok >= num_mapped_tokens || num_reqs <= 0) {
                    lt2r.SetValue(i, 0);
                    llpos.SetValue(i, (int64_t)-1);
                    if (need_slot) lslot.SetValue(i, (int64_t)-1);
                    continue;
                }
                int32_t lo = 0, hi = num_reqs - 1, req = 0;
                while (lo <= hi) {
                    int32_t mid = (lo + hi) >> 1;
                    if (g_qsl.GetValue(mid) <= tok) {
                        req = mid;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
                int32_t qs = g_qsl.GetValue(req);
                int32_t qe = g_qsl.GetValue(req + 1);
                int32_t sl = g_sl.GetValue(req);
                int64_t lpos = (int64_t)sl - (int64_t)(qe - qs) + (int64_t)(tok - qs);
                lt2r.SetValue(i, req);
                llpos.SetValue(i, lpos);
                if (need_slot) {
                    int64_t slot_val = -1;
                    if (circular_buffer_size > 0) {
                        bool valid = (lpos >= 0) && ((tok + circular_buffer_size) >= qe) && (bt_cols > 0);
                        if (valid) {
                            int64_t pblk = (int64_t)g_bt.GetValue((int64_t)req * bt_stride0);
                            if (pblk >= 0) {
                                slot_val = pblk * (int64_t)circular_buffer_size + (lpos % (int64_t)circular_buffer_size);
                            }
                        }
                    } else if (compress_ratio != 1) {
                        int64_t cpos = (lpos >= 0 ? lpos : (int64_t)0) / (int64_t)compress_ratio;
                        int64_t lblk = cpos / (int64_t)storage_block_size;
                        bool valid = (lpos >= 0)
                            && (((lpos + 1) % (int64_t)compress_ratio) == 0)
                            && (lblk < (int64_t)bt_cols);
                        if (valid) {
                            int64_t pblk = (int64_t)g_bt.GetValue((int64_t)req * bt_stride0 + lblk * bt_stride1);
                            int64_t cs_tok = g_cslot.GetValue(tok);
                            if (pblk >= 0 && cs_tok >= 0) {
                                slot_val = pblk * (int64_t)storage_block_size + (cpos % (int64_t)storage_block_size);
                            }
                        }
                    }
                    lslot.SetValue(i, slot_val);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp_i32{1, (uint32_t)(clen * (int32_t)sizeof(int32_t)), 0, 0, 0};
            DataCopyExtParams cp_i64{1, (uint32_t)(clen * (int32_t)sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(g_t2r[c0], lt2r, cp_i32);
            DataCopyPad(g_lpos[c0], llpos, cp_i64);
            if (need_slot) {
                DataCopyPad(g_slot[c0], lslot, cp_i64);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Part 2: k_work_metadata [max_num_work, 2]
    if (max_num_work > 0) {
        int32_t per_w = (max_num_work + nblk - 1) / nblk;
        int32_t ws = bid * per_w;
        int32_t we = ws + per_w;
        if (we > max_num_work) we = max_num_work;
        if (ws < we) {
            int32_t r = 0;
            int32_t prev_end = 0;
            int32_t cur_end = 0;
            while (r < num_reqs) {
                int32_t qs = g_qsl.GetValue(r);
                int32_t qe = g_qsl.GetValue(r + 1);
                int32_t ql = qe - qs;
                int32_t sl = g_sl.GetValue(r);
                int32_t cs = sl - ql;
                int32_t ngrp = (sl / compress_ratio) - (cs / compress_ratio);
                int32_t wc = (ql > 0) ? ((ngrp > 1) ? ngrp : 1) : 0;
                prev_end = cur_end;
                cur_end += wc;
                if (cur_end > ws) break;
                ++r;
            }
            for (int32_t c0 = ws; c0 < we; c0 += CH) {
                int32_t clen = we - c0;
                if (clen > CH) clen = CH;
                for (int32_t i = 0; i < clen; ++i) {
                    int32_t w = c0 + i;
                    while (r < num_reqs && w >= cur_end) {
                        ++r;
                        if (r >= num_reqs) break;
                        int32_t qs = g_qsl.GetValue(r);
                        int32_t qe = g_qsl.GetValue(r + 1);
                        int32_t ql = qe - qs;
                        int32_t sl = g_sl.GetValue(r);
                        int32_t cs = sl - ql;
                        int32_t ngrp = (sl / compress_ratio) - (cs / compress_ratio);
                        int32_t wc = (ql > 0) ? ((ngrp > 1) ? ngrp : 1) : 0;
                        prev_end = cur_end;
                        cur_end += wc;
                    }
                    if (r < num_reqs) {
                        lkw.SetValue(i * 2 + 0, r);
                        lkw.SetValue(i * 2 + 1, w - prev_end);
                    } else {
                        lkw.SetValue(i * 2 + 0, -1);
                        lkw.SetValue(i * 2 + 1, -1);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams cp_kw{1, (uint32_t)(clen * 2 * (int32_t)sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(g_kw[(int64_t)c0 * 2], lkw, cp_kw);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

extern "C" void acl_qsa_build_metadata_launch(
    void* qsl, void* seqlens, void* cslot, void* bt,
    void* t2r, void* lpos, void* slot, void* kwork,
    int32_t num_reqs, int32_t num_tokens, int32_t max_num_work,
    int32_t storage_block_size, int32_t compress_ratio, int32_t circular_buffer_size,
    int32_t bt_cols, int64_t bt_stride0, int64_t bt_stride1, int32_t need_slot,
    uint32_t nblk, void* stream
) {
    acl_qsa_build_metadata_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)qsl, (GM_ADDR)seqlens, (GM_ADDR)cslot, (GM_ADDR)bt,
        (GM_ADDR)t2r, (GM_ADDR)lpos, (GM_ADDR)slot, (GM_ADDR)kwork,
        num_reqs, num_tokens, max_num_work,
        storage_block_size, compress_ratio, circular_buffer_size,
        bt_cols, bt_stride0, bt_stride1, need_slot);
}
"""

_HOST_HEADER = (r"""
#include <climits>
#include <vector>
#include <aclnnop/aclnn_lightning_indexer.h>
#include <aclnnop/aclnn_fused_infer_attention_score_v2.h>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"

namespace jittor { namespace {
using RopeFn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using StoreBfFn = void (*)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int64_t, int64_t, int64_t, uint32_t, void*);
using StoreI64Fn = void (*)(void*, void*, void*, int32_t, int32_t, int32_t, int64_t, int64_t, int64_t, uint32_t, void*);
using CompressFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
                            int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                            int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, void*);
using ExpandFn = void (*)(void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using GatherKvFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*,
                            int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using BuildMetaFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*,
                             int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                             int32_t, int64_t, int64_t, int32_t, uint32_t, void*);

static const string& jt_qsa_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static RopeFn jt_qsa_rope_fn() {
    static RopeFn fn = reinterpret_cast<RopeFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v8", jt_qsa_src(), "acl_qsa_rope_r64_launch"));
    return fn;
}
static StoreBfFn jt_qsa_store_bf_fn() {
    static StoreBfFn fn = reinterpret_cast<StoreBfFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v8", jt_qsa_src(), "acl_qsa_store_bf16_launch"));
    return fn;
}
static StoreI64Fn jt_qsa_store_i64_fn() {
    static StoreI64Fn fn = reinterpret_cast<StoreI64Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v8", jt_qsa_src(), "acl_qsa_store_i64_launch"));
    return fn;
}
static CompressFn jt_qsa_compress_fn() {
    static CompressFn fn = reinterpret_cast<CompressFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v8", jt_qsa_src(), "acl_qsa_compress_groups_launch"));
    return fn;
}
static ExpandFn jt_qsa_expand_fn() {
    static ExpandFn fn = reinterpret_cast<ExpandFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v8", jt_qsa_src(), "acl_qsa_expand_indices_launch"));
    return fn;
}
static GatherKvFn jt_qsa_gather_kv_fn() {
    static GatherKvFn fn = reinterpret_cast<GatherKvFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v8", jt_qsa_src(), "acl_qsa_gather_kv_launch"));
    return fn;
}
static BuildMetaFn jt_qsa_build_meta_fn() {
    static BuildMetaFn fn = reinterpret_cast<BuildMetaFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v8", jt_qsa_src(), "acl_qsa_build_metadata_launch"));
    return fn;
}
static inline uint32_t jt_qsa_nblk(int32_t total) {
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    if (total <= 0) return 1u;
    uint32_t u = static_cast<uint32_t>(total);
    return (u < cores) ? u : cores;
}
}}
""".replace("__SRC__", _ASCENDC_SRC))

_SRC_CACHE = {}
_CACHE_DEP_TOKENS = {}
_QSA_BUF_GEN = {}
_QSA_H2D_DEDUP_CACHE = {}


def _as_jt(t):
    return t._var if hasattr(t, "_var") else t


def _contig(v: jt.Var) -> jt.Var:
    return v if v._storage_is_contiguous() else v.contiguous()


def acl_qsa_rope_r64(x, cos_sin_f32, positions, mrope_section=(11, 11, 10), mrope_interleaved=True):
    xv = _contig(_as_jt(x))
    csv_raw = _as_jt(cos_sin_f32)
    cs_dt = str(csv_raw.dtype)
    if "bfloat16" in cs_dt:
        csv = _contig(csv_raw)
        cs_is_bf16 = 1
    else:
        csv = _contig(csv_raw if cs_dt == "float32" else csv_raw.float32())
        cs_is_bf16 = 0
    pv = _as_jt(positions)
    if str(pv.dtype) != "int64":
        pv = pv.int64()
    pv = _contig(pv)
    T, H, D = int(xv.shape[0]), int(xv.shape[1]), int(xv.shape[2])
    if T == 0:
        return x
    pos_ndim = int(pv.ndim)
    s1 = int(mrope_section[1]) if mrope_section else 0
    s2 = int(mrope_section[2]) if mrope_section else 0
    inter = 1 if mrope_interleaved else 0
    key = ("rope", H, D, pos_ndim, s1, s2, inter, cs_is_bf16)
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_rope_fn();
            CHECK(fn != nullptr) << "acl_qsa_rope_r64 compile failed";
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, in1_p, in2_p, out0_p, T, {H}, {D}, {pos_ndim}, {s1}, {s2}, {inter}, {cs_is_bf16},
               jt_qsa_nblk(T * {H}), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    out = jt.code([(T, H, D)], ["bfloat16"], [xv, csv, pv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    if hasattr(x, "_var"):
        import torch
        return torch.Tensor(out)
    return out


def acl_qsa_store_cache_rows(cache, slot_mapping, rows) -> None:
    """In-place scatter of rows into QSA cache (supports BF16 or strided int64 tail view)."""
    if rows.ndim == 3:
        rows = rows[:, 0]
    T = int(rows.shape[0])
    if T == 0:
        return
    cv = _as_jt(cache)
    sv = _as_jt(slot_mapping)
    if str(sv.dtype) != "int64":
        sv = sv.int64()
    sv = _contig(sv)
    rv = _contig(_as_jt(rows))
    num_blocks = int(cache.shape[0])
    page_size = int(cache.shape[1])
    width = int(cache.shape[3])
    st_c_blk = int(cache.stride(0))
    st_c_tok = int(cache.stride(1))
    st_r_row = width
    is_i64 = ("int64" in str(cv.dtype))
    key = ("store", is_i64, num_blocks, page_size, width, st_c_blk, st_c_tok, st_r_row)
    src = _SRC_CACHE.get(key)
    if src is None:
        if is_i64:
            src = f"""
                auto fn = jt_qsa_store_i64_fn();
                CHECK(fn != nullptr);
                int32_t T = static_cast<int32_t>(in2->shape[0]);
                fn(in0_p, in1_p, in2_p, T, {num_blocks}, {page_size},
                   {st_c_blk}LL, {st_c_tok}LL, {st_r_row}LL,
                   jt_qsa_nblk(T), acl_current_stream());
                acl_ascendc_maybe_sync();
            """
        else:
            src = f"""
                auto fn = jt_qsa_store_bf_fn();
                CHECK(fn != nullptr);
                int32_t T = static_cast<int32_t>(in2->shape[0]);
                fn(in0_p, in1_p, in2_p, T, {num_blocks}, {page_size}, {width},
                   {st_c_blk}LL, {st_c_tok}LL, {st_r_row}LL,
                   jt_qsa_nblk(T), acl_current_stream());
                acl_ascendc_maybe_sync();
            """
        _SRC_CACHE[key] = src
    from .triton_attn import _record_captured_side_effect
    dummy = jt.code([(1,)], ["int32"], [cv, sv, rv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    if _record_captured_side_effect(dummy):
        _CACHE_DEP_TOKENS[id(cache)] = dummy
    else:
        _CACHE_DEP_TOKENS.pop(id(cache), None)
        jt.sync([dummy], False)


def acl_qsa_compress_groups_with_ratio(
    raw_keys,
    raw_positions,
    compressor_state_cache,
    compressor_state_block_table,
    token_to_req,
    query_start_loc,
    logical_positions,
    compressed_slots,
    compress_ratio: int,
    rope_cache=None,
):
    import torch
    T = int(token_to_req.numel())
    D = int(raw_keys.shape[2])
    if T == 0:
        return (
            torch.empty((0, 1, D), dtype=raw_keys.dtype, device=raw_keys.device),
            torch.empty((0, 3), dtype=torch.int64, device=raw_keys.device),
        )
    rk = _contig(_as_jt(raw_keys))
    rp = _contig(_as_jt(raw_positions).int64())
    sc = _as_jt(compressor_state_cache)
    rc = _as_jt(rope_cache) if rope_cache is not None else rp
    bt = _contig(_as_jt(compressor_state_block_table).int32())
    t2r = _contig(_as_jt(token_to_req).int32())
    qsl = _contig(_as_jt(query_start_loc).int32())
    lpos = _contig(_as_jt(logical_positions).int32())
    csl = _contig(_as_jt(compressed_slots).int64())

    num_sb = int(compressor_state_cache.shape[0])
    ring_size = int(compressor_state_cache.shape[1])
    st_sc_blk = int(compressor_state_cache.stride(0))
    st_sc_tok = int(compressor_state_cache.stride(1))
    load_rope = 1 if rope_cache is not None else 0
    st_rc_blk = int(rope_cache.stride(0)) if rope_cache is not None else 0
    st_rc_tok = int(rope_cache.stride(1)) if rope_cache is not None else 0
    st_bt_req = int(compressor_state_block_table.shape[1])

    key = ("comp", num_sb, ring_size, compress_ratio, D, load_rope, st_sc_blk, st_sc_tok, st_rc_blk, st_rc_tok, st_bt_req)
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_compress_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in5->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in4->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in8_p, out0_p, out1_p,
               T, {num_sb}, num_reqs, {ring_size}, {int(compress_ratio)}, {D}, {load_rope},
               {st_sc_blk}LL, {st_sc_tok}LL, {st_rc_blk}LL, {st_rc_tok}LL, {st_bt_req}LL,
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    c_inputs = [rk, rp, sc, rc, bt, t2r, qsl, lpos, csl]
    dep_sc = _CACHE_DEP_TOKENS.get(id(compressor_state_cache))
    if dep_sc is not None:
        c_inputs.append(dep_sc)
    dep_rc = _CACHE_DEP_TOKENS.get(id(rope_cache)) if rope_cache is not None else None
    if dep_rc is not None and dep_rc is not dep_sc:
        c_inputs.append(dep_rc)
    pooled, first_pos = jt.code(
        [(T, 1, D), (T, 3)], ["bfloat16", "int64"],
        c_inputs,
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )
    return torch.Tensor(pooled), torch.Tensor(first_pos)


def acl_qsa_lightning_indexer_decode(q_bf16: jt.Var, k_cache_bf16: jt.Var, block_table_i32: jt.Var, seq_lens_comp_i32: jt.Var, block_topk: int, dep_tok: jt.Var | None = None) -> jt.Var:
    """CANN 8.5 hardware aclnnLightningIndexer for decode (1 query token per req, 13.3 us/layer!)."""
    T, H, D = int(q_bf16.shape[0]), int(q_bf16.shape[1]), int(q_bf16.shape[2])
    B = int(block_table_i32.shape[0])
    w_ones = jt.ones((T, H), dtype="bfloat16")
    aq = jt.arange(1, B + 1, dtype="int32")
    key = ("li_dec", H, D, int(block_topk))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            int64_t T = in0->shape[0], H = {H}, D = {D}, NB = in1->shape[0], BS = in1->shape[1];
            int64_t B = in3->shape[0], MB = in5->shape[1], K = {int(block_topk)};
            int64_t sq[3] = {{T, H, D}}, stq[3] = {{H*D, D, 1}};
            int64_t sk[4] = {{NB, BS, 1, D}}, stk[4] = {{BS*D, D, D, 1}};
            int64_t sw[2] = {{T, H}}, stw[2] = {{H, 1}};
            int64_t saq[1] = {{B}}, staq[1] = {{1}};
            int64_t sak[1] = {{B}}, stak[1] = {{1}};
            int64_t sbt[2] = {{B, MB}}, stbt[2] = {{MB, 1}};
            int64_t so[3] = {{T, 1, K}}, sto[3] = {{K, K, 1}};
            aclTensor* tq = aclCreateTensor(sq, 3, ACL_BF16, stq, 0, ACL_FORMAT_ND, sq, 3, in0_p);
            aclTensor* tk = aclCreateTensor(sk, 4, ACL_BF16, stk, 0, ACL_FORMAT_ND, sk, 4, in1_p);
            aclTensor* tw = aclCreateTensor(sw, 2, ACL_BF16, stw, 0, ACL_FORMAT_ND, sw, 2, in2_p);
            aclTensor* taq = aclCreateTensor(saq, 1, ACL_INT32, staq, 0, ACL_FORMAT_ND, saq, 1, in3_p);
            aclTensor* tak = aclCreateTensor(sak, 1, ACL_INT32, stak, 0, ACL_FORMAT_ND, sak, 1, in4_p);
            aclTensor* tbt = aclCreateTensor(sbt, 2, ACL_INT32, stbt, 0, ACL_FORMAT_ND, sbt, 2, in5_p);
            aclTensor* toi = aclCreateTensor(so, 3, ACL_INT32, sto, 0, ACL_FORMAT_ND, so, 3, out0_p);
            aclTensor* tov = aclCreateTensor(so, 3, ACL_BF16, sto, 0, ACL_FORMAT_ND, so, 3, out1_p);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnLightningIndexerGetWorkspaceSize(
                tq, tk, tw, taq, tak, tbt,
                (char*)"TND", (char*)"PA_BSND", K, 3, INT64_MAX, INT64_MAX, false,
                toi, tov, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "LightningIndexer GetWS st=" << st;
            st = aclnnLightningIndexer(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "LightningIndexer exec st=" << st;
            aclDestroyTensor(tq); aclDestroyTensor(tk); aclDestroyTensor(tw);
            aclDestroyTensor(taq); aclDestroyTensor(tak); aclDestroyTensor(tbt);
            aclDestroyTensor(toi); aclDestroyTensor(tov);
        """
        _SRC_CACHE[key] = src
    oi, _ = jt.code(
        [(T, 1, int(block_topk)), (T, 1, int(block_topk))], ["int32", "bfloat16"],
        ([_contig(q_bf16), _contig(k_cache_bf16), w_ones, aq, _contig(seq_lens_comp_i32), _contig(block_table_i32)]
         + ([dep_tok] if dep_tok is not None else [])),
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )
    return oi.reshape(T, int(block_topk))


def acl_qsa_expand_indices(blk_idx: jt.Var, logpos: jt.Var, seqlens: jt.Var, tok2req: jt.Var, block_topk: int, compress_ratio: int, out_width: int) -> jt.Var:
    T = int(blk_idx.shape[0])
    key = ("expand", int(block_topk), int(compress_ratio), int(out_width))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_expand_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in2->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, out0_p,
               T, num_reqs, {int(block_topk)}, {int(compress_ratio)}, {int(out_width)},
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(T, int(out_width))], ["int32"],
        [_contig(blk_idx.int32()), _contig(logpos.int32()), _contig(seqlens.int32()), _contig(tok2req.int32())],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def acl_qsa_select_paged_tokens(
    q,
    k_cache,
    page_table,
    token_to_req,
    query_positions,
    sequence_lengths,
    token_topk: int,
    compress_ratio: int,
    out=None,
):
    import torch
    T = int(q.shape[0])
    block_topk = int(token_topk) // int(compress_ratio)
    out_width = int(token_topk) + int(compress_ratio) - 1
    if T == 0:
        res = torch.empty((0, out_width), dtype=torch.int32, device=q.device)
        return out if out is not None else res

    qv = _contig(_as_jt(q))
    kv = _contig(_as_jt(k_cache))
    pt = _contig(_as_jt(page_table).int32())
    t2r = _contig(_as_jt(token_to_req).int32())
    qpos = _contig(_as_jt(query_positions).int32())
    sl = _contig(_as_jt(sequence_lengths).int32())
    B = int(pt.shape[0])

    hm = getattr(token_to_req, "_acl_qsa_host_meta", None)
    hm_valid = (
        hm is not None
        and len(hm) >= 8
        and hm[0] == _QSA_BUF_GEN.get(hm[7])
        and len(hm[1]) == T
        and hm[5] == id(page_table)
    )
    if T == B:
        if hm_valid:
            is_pure_decode = bool(hm[6])
        else:
            # During ACLGraph capture (keep_graph==2), caller has already verified
            # pure-decode metadata via _decode_metadata_matches_shape. Outside capture,
            # verify token_to_req == [0..B-1] and query_positions == seq_lens - 1.
            _kg = getattr(getattr(jt, "flags", None), "keep_graph", 0)
            if _kg == 2:
                is_pure_decode = True
            else:
                import numpy as _np
                _t2r_chk = t2r.numpy()
                _sl_chk = sl.numpy()
                _qpos_chk = qpos.numpy()
                is_pure_decode = bool(
                    _np.array_equal(_t2r_chk, _np.arange(B, dtype=_t2r_chk.dtype))
                    and _np.array_equal(_qpos_chk, _sl_chk - 1)
                )
    else:
        is_pure_decode = False

    if is_pure_decode:
        sl_comp = (sl // int(compress_ratio)).int32()
        blk_idx = acl_qsa_lightning_indexer_decode(qv, kv, pt, sl_comp, block_topk, dep_tok=_CACHE_DEP_TOKENS.get(id(k_cache)))
    else:
        if hm_valid:
            _, t2r_np, qpos_np, sl_np, pt_np, _, _, _ = hm
        else:
            t2r_np = t2r.numpy()
            sl_np = sl.numpy()
            qpos_np = qpos.numpy()
            pt_np = pt.numpy()
        page_size = int(kv.shape[1])
        D = int(kv.shape[3])
        H = int(qv.shape[1])
        req_parts = []
        r_start = 0
        while r_start < T:
            req = int(t2r_np[r_start])
            r_end = r_start + 1
            while r_end < T and int(t2r_np[r_end]) == req:
                r_end += 1
            Tq = r_end - r_start
            n_comp = int(sl_np[req]) // int(compress_ratio)
            if n_comp > block_topk:
                n_pages = (n_comp + page_size - 1) // page_size
                pages_t = torch.as_tensor(pt_np[req, :n_pages], dtype=torch.int64, device=q.device)
                k_req = _as_jt(torch.index_select(k_cache, 0, pages_t)).reshape(n_pages * page_size, D)[:n_comp]
                q_req = qv[r_start:r_end]
                kt = k_req.transpose(1, 0).contiguous()
                cols = jt.arange(n_comp, dtype="int32").unsqueeze(0)
                # Keep scores buffer ~<= 64 MiB while minimizing NPU launches & SetItemOp overhead
                max_elems = 16 * 1024 * 1024
                idx_chunk = max(256, min(2048, max_elems // max(1, H * n_comp)))
                for cs in range(0, Tq, idx_chunk):
                    ce = min(Tq, cs + idx_chunk)
                    vis = (qpos_np[r_start + cs : r_start + ce] + 1) // int(compress_ratio)
                    if int(vis.max()) <= block_topk:
                        req_parts.append(jt.full((ce - cs, block_topk), -1, dtype="int32"))
                        continue
                    C_q = ce - cs
                    qc = q_req[cs:ce].contiguous()
                    # Single Cube GEMM [C_q * H, D] @ [D, n_comp] -> ReLU -> reduce over H
                    s_all = jt.matmul(qc.reshape(C_q * H, D), kt)
                    scores = jt.maximum(s_all, 0.0).float32().reshape(C_q, H, n_comp).sum(dim=1)
                    vis_jt = jt.array(vis.astype("int32")).unsqueeze(1)
                    scores = jt.where(cols < vis_jt, scores, -1e9)
                    top_idx = jt.topk(scores, block_topk, dim=-1)[1].int32()
                    req_parts.append(top_idx)
            else:
                req_parts.append(jt.full((Tq, block_topk), -1, dtype="int32"))
            r_start = r_end
        blk_idx = req_parts[0] if len(req_parts) == 1 else jt.concat(req_parts, dim=0)

    expanded = acl_qsa_expand_indices(blk_idx, qpos, sl, t2r, block_topk, int(compress_ratio), out_width)
    res = torch.Tensor(expanded)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _fia_batched_sparse(q_c: jt.Var, k_sel: jt.Var, v_sel: jt.Var, drop_mask: jt.Var, scale: float) -> jt.Var:
    """Zero-sync CANN aclnnFusedInferAttentionScoreV2 on gathered [C, 1, HQ, D] x [C, K_sel, HKV, D] (BSND) with bool drop_mask."""
    C, HQ, D = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    HKV = int(k_sel.shape[2])
    key = ("fia_sp_mask", HQ, HKV, D, float(scale))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            int64_t B = in0->shape[0], Ksel = in1->shape[1], HQ = {HQ}, HKV = {HKV}, D = {D};
            int64_t sq[4] = {{B, 1, HQ, D}}, stq[4] = {{HQ*D, HQ*D, D, 1}};
            int64_t sk[4] = {{B, Ksel, HKV, D}}, stk[4] = {{Ksel*HKV*D, HKV*D, D, 1}};
            int64_t sm[4] = {{B, 1, 1, Ksel}}, stm[4] = {{Ksel, Ksel, Ksel, 1}};
            aclTensor* tq = aclCreateTensor(sq, 4, ACL_BF16, stq, 0, ACL_FORMAT_ND, sq, 4, in0_p);
            aclTensor* tk = aclCreateTensor(sk, 4, ACL_BF16, stk, 0, ACL_FORMAT_ND, sk, 4, in1_p);
            aclTensor* tv = aclCreateTensor(sk, 4, ACL_BF16, stk, 0, ACL_FORMAT_ND, sk, 4, in2_p);
            aclTensor* tm = aclCreateTensor(sm, 4, ACL_BOOL, stm, 0, ACL_FORMAT_ND, sm, 4, in3_p);
            aclTensor* to = aclCreateTensor(sq, 4, ACL_BF16, stq, 0, ACL_FORMAT_ND, sq, 4, out0_p);
            aclTensor* ka[1] = {{tk}}; aclTensor* va[1] = {{tv}};
            aclTensorList* kl = aclCreateTensorList(ka, 1);
            aclTensorList* vl = aclCreateTensorList(va, 1);
            std::vector<int64_t> kv_lens(B, Ksel);
            aclIntArray* akv = aclCreateIntArray(kv_lens.data(), B);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                tq, kl, vl,
                nullptr, tm, nullptr, akv,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                HQ, {float(scale):.9g}, 2147483647, 2147483647, (char*)"BSND", HKV, 0, 1, 0, 0, false, 0, 0,
                to, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "FIA sparse GetWS st=" << st;
            st = aclnnFusedInferAttentionScoreV2(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "FIA sparse exec st=" << st;
            aclDestroyIntArray(akv);
            aclDestroyTensorList(kl); aclDestroyTensorList(vl);
            aclDestroyTensor(tq); aclDestroyTensor(tm); aclDestroyTensor(to);
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(C, HQ, D)], ["bfloat16"],
        [_contig(q_c), _contig(k_sel), _contig(v_sel), _contig(drop_mask)],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def acl_qsa_sparse_paged_attention(
    query,
    key_cache,
    value_cache,
    logical_indices,
    block_table,
    token_to_req,
    output,
    dep_tok=None,
):
    """Exact sparse paged GQA via 40-AIV Ascend C paged KV gather + CANN FIA."""
    T, HQ, D = int(query.shape[0]), int(query.shape[1]), int(query.shape[2])
    if T == 0:
        return output
    qv = _contig(_as_jt(query))
    kc = _contig(_as_jt(key_cache))
    vc = _contig(_as_jt(value_cache))
    lidx = _contig(_as_jt(logical_indices).int32())
    bt = _contig(_as_jt(block_table).int32())
    t2r = _contig(_as_jt(token_to_req).int32())

    NB, BS, HKV = int(kc.shape[0]), int(kc.shape[1]), int(kc.shape[2])
    MB = int(bt.shape[1])
    K_sel = int(lidx.shape[1])
    scale = 1.0 / math.sqrt(float(D))

    CHUNK = 512 if T > 256 else 256
    has_dep = dep_tok is not None
    key = ("gather", K_sel, BS, NB, MB, HKV, D, has_dep)
    src_g = _SRC_CACHE.get(key)
    if src_g is None:
        src_g = f"""
            auto fn = jt_qsa_gather_kv_fn();
            CHECK(fn != nullptr);
            int32_t C = static_cast<int32_t>(in2->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in3->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p, out2_p,
               C, {K_sel}, {BS}, {NB}, {MB}, num_reqs, {HKV}, {D},
               jt_qsa_nblk(C * {(K_sel + 3) // 4}), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src_g

    out_chunks = []
    for cs in range(0, T, CHUNK):
        ce = min(T, cs + CHUNK)
        C = ce - cs
        idx_c = lidx if (cs == 0 and ce == T) else lidx[cs:ce]
        t2r_c = t2r if (cs == 0 and ce == T) else t2r[cs:ce]
        q_c = qv if (cs == 0 and ce == T) else qv[cs:ce]
        g_ins = [kc, vc, idx_c, bt, t2r_c, dep_tok] if has_dep else [kc, vc, idx_c, bt, t2r_c]
        k_sel, v_sel, _ = jt.code(
            [(C, K_sel, HKV, D), (C, K_sel, HKV, D), (1,)],
            ["bfloat16", "bfloat16", "int32"],
            g_ins,
            cuda_header=_HOST_HEADER, cuda_src=src_g, backend="acl",
        )
        drop_mask = (idx_c < 0).reshape((C, 1, 1, K_sel))
        o_c = _fia_batched_sparse(q_c, k_sel, v_sel, drop_mask, scale)
        out_chunks.append(o_c)
        if T > CHUNK and getattr(jt.flags, "keep_graph", 0) != 2 and (len(out_chunks) & 1) == 0:
            jt.sync([o_c])
    res_jt = out_chunks[0] if len(out_chunks) == 1 else jt.concat(out_chunks, dim=0)
    import torch
    output.copy_(torch.Tensor(res_jt))
    return output


def patch_qsa_ops_acl(module):
    if getattr(module, "_jittor_acl_qsa_ops_patched", False):
        return False
    if not _acl_active(jt):
        return False
    set_attr(module, "qsa_store_cache_rows", acl_qsa_store_cache_rows)
    set_attr(module, "qsa_compress_groups_with_ratio", acl_qsa_compress_groups_with_ratio)
    set_attr(module, "qsa_select_paged_tokens", acl_qsa_select_paged_tokens)
    set_attr(module, "qsa_sparse_paged_attention", acl_qsa_sparse_paged_attention)
    set_attr(module, "_jittor_acl_qsa_ops_patched", True)
    return True


def patch_qsa_indexer_acl(module):
    if getattr(module, "_jittor_acl_qsa_idx_patched", False):
        return False
    if not _acl_active(jt):
        return False

    def acl_apply_qsa_rope(rotary_emb, positions, tensor):
        mrope_section = getattr(rotary_emb, "mrope_section", None)
        mrope_interleaved = bool(getattr(rotary_emb, "mrope_interleaved", False))
        cs = rotary_emb.cos_sin_cache
        return acl_qsa_rope_r64(tensor, cs, positions, mrope_section=mrope_section, mrope_interleaved=mrope_interleaved)

    set_attr(module, "apply_qsa_rope", acl_apply_qsa_rope)
    set_attr(module, "_jittor_acl_qsa_idx_patched", True)
    return True




def acl_build_qsa_metadata(
    common_attn_metadata,
    token_to_req_buffer,
    logical_positions_buffer,
    slot_mapping_buffer,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer=None,
    request_capacity=None,
):
    """Single-launch Ascend C QSA metadata builder (zero D2H sync, ~15us)."""
    del request_capacity
    import torch
    num_tokens = int(common_attn_metadata.num_actual_tokens)
    max_num_work = int(k_work_metadata_buffer.shape[0]) if k_work_metadata_buffer is not None else 0
    need_slot = 1 if (circular_buffer_size > 0 or compress_ratio != 1) else 0

    if num_tokens == 0 and max_num_work == 0:
        t2r = token_to_req_buffer[:0]
        lpos = logical_positions_buffer[:0]
        slot = common_attn_metadata.slot_mapping[:0] if not need_slot else slot_mapping_buffer[:0]
        return t2r, lpos, slot

    # Fast zero-sync CPU NumPy metadata builder: avoids Ascend C kernel launch,
    # k_work_metadata_buffer.copy_() graph sync, and stamps CPU arrays onto t2r
    # so L=8192 prefill indexer skips all 40 .numpy() D2H syncs!
    _qsl_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
    _sl_cpu = getattr(common_attn_metadata, "_seq_lens_cpu", None)
    _bt_obj = getattr(common_attn_metadata.block_table_tensor, "_acl_bt_obj", None)
    _num_reqs = int(getattr(common_attn_metadata, "num_reqs", 0))
    _bt_sm_mode = getattr(getattr(_bt_obj, "slot_mapping_mode", None), "name", None) if _bt_obj is not None else None
    _cslot_cpu_ok = not (need_slot and circular_buffer_size == 0 and compress_ratio != 1 and _bt_sm_mode == "NONE")
    if (os.environ.get("JITTOR_VLLM_ACL_QSA_CPU_META", "1") != "0"
            and _qsl_cpu is not None and not getattr(_qsl_cpu, "is_cuda", False)
            and _sl_cpu is not None and not getattr(_sl_cpu, "is_cuda", False)
            and _bt_obj is not None and _num_reqs > 0 and _cslot_cpu_ok):
        import numpy as np
        from jittor.kernels import copy_prefix_async
        qsl_np = np.asarray(_qsl_cpu[:_num_reqs + 1].numpy(), dtype=np.int32).reshape(-1)
        sl_np = np.asarray(_sl_cpu[:_num_reqs].numpy(), dtype=np.int32).reshape(-1)
        _bt_raw = _bt_obj.block_table.np[:_num_reqs]
        bt_np = np.asarray(_bt_raw.numpy() if hasattr(_bt_raw, "numpy") else _bt_raw, dtype=np.int32)
        bt_cols = int(bt_np.shape[1])
        num_blocks = int(getattr(_bt_obj.block_table, "max_num_blocks", 0) or 0)
        ql_np = np.diff(qsl_np)
        num_mapped = int(qsl_np[_num_reqs])

        # Compute t2r_np and lpos_np in pure NumPy (~5 us)
        _is_pure_dec = bool(
            num_tokens > 0 and num_mapped == num_tokens and num_mapped == _num_reqs
            and int(ql_np.max()) == 1 and int(ql_np.min()) == 1
        )
        if num_tokens > 0:
            if _is_pure_dec:
                t2r_np = np.arange(_num_reqs, dtype=np.int32)
                lpos_np = (sl_np - 1).astype(np.int64, copy=False)
                qe_tok = t2r_np + 1
            else:
                t2r_np = np.zeros(num_tokens, dtype=np.int32)
                lpos_np = np.full(num_tokens, -1, dtype=np.int64)
                qe_tok = np.zeros(num_tokens, dtype=np.int32)
                valid_n = min(num_mapped, num_tokens)
                if valid_n > 0:
                    req_rep = np.repeat(np.arange(_num_reqs, dtype=np.int32), ql_np)[:valid_n]
                    tok_ar = np.arange(valid_n, dtype=np.int64)
                    qs_t = qsl_np[req_rep].astype(np.int64)
                    qe_t = qsl_np[req_rep + 1].astype(np.int64)
                    sl_t = sl_np[req_rep].astype(np.int64)
                    t2r_np[:valid_n] = req_rep
                    lpos_np[:valid_n] = sl_t - (qe_t - qs_t) + (tok_ar - qs_t)
                    qe_tok[:valid_n] = qe_t.astype(np.int32)

            if need_slot:
                slot_np = np.full(num_tokens, -1, dtype=np.int64)
                valid_n = min(num_mapped, num_tokens)
                if valid_n > 0:
                    lp = lpos_np[:valid_n]
                    rq = t2r_np[:valid_n]
                    if circular_buffer_size > 0:
                        if bt_cols > 0:
                            tok_idx = np.arange(valid_n, dtype=np.int32)
                            ok = (lp >= 0) & ((tok_idx + circular_buffer_size) >= qe_tok[:valid_n])
                            if ok.any():
                                pblk = bt_np[rq[ok], 0].astype(np.int64)
                                ok2 = pblk >= 0
                                if ok2.any():
                                    idx_ok = np.flatnonzero(ok)[ok2]
                                    slot_np[idx_ok] = pblk[ok2] * int(circular_buffer_size) + (lp[idx_ok] % int(circular_buffer_size))
                    elif compress_ratio != 1:
                        cpos = np.maximum(lp, 0) // int(compress_ratio)
                        lblk = cpos // int(storage_block_size)
                        ok = (lp >= 0) & (((lp + 1) % int(compress_ratio)) == 0) & (lblk < bt_cols)
                        if ok.any():
                            _cs_raw = _bt_obj.slot_mapping.np[:valid_n]
                            cslot_np = np.asarray(_cs_raw.numpy() if hasattr(_cs_raw, "numpy") else _cs_raw, dtype=np.int64)
                            ok = ok & (cslot_np >= 0)
                            if ok.any():
                                idx_ok = np.flatnonzero(ok)
                                pblk = bt_np[rq[idx_ok], lblk[idx_ok]].astype(np.int64)
                                ok2 = pblk >= 0
                                if ok2.any():
                                    idx2 = idx_ok[ok2]
                                    slot_np[idx2] = pblk[ok2] * int(storage_block_size) + (cpos[idx2] % int(storage_block_size))

        def _h2d_put(buf, arr, cache_tag):
            sig = None
            if arr.nbytes <= 4096:
                sig = (id(buf), arr.shape, arr.tobytes())
                if _QSA_H2D_DEDUP_CACHE.get(cache_tag) == sig:
                    return
            src = jt.array(np.ascontiguousarray(arr), dtype=buf.dtype)
            ok = copy_prefix_async(buf, src)
            if not ok:
                _QSA_H2D_DEDUP_CACHE.pop(cache_tag, None)
                buf[:arr.size].copy_(torch.Tensor(src))
                return
            if sig is not None:
                _QSA_H2D_DEDUP_CACHE[cache_tag] = sig
            else:
                _QSA_H2D_DEDUP_CACHE.pop(cache_tag, None)

        if k_work_metadata_buffer is not None and max_num_work > 0:
            cs_np = sl_np - ql_np
            ngrp = (sl_np // int(compress_ratio)) - (cs_np // int(compress_ratio))
            wc = np.where(ql_np > 0, np.maximum(ngrp, 1), 0).astype(np.int32)
            tot_w = int(wc.sum())
            kw_np = np.full((max_num_work, 2), -1, dtype=np.int32)
            fill_w = min(tot_w, max_num_work)
            if fill_w > 0:
                r_rep = np.repeat(np.arange(_num_reqs, dtype=np.int32), wc)[:fill_w]
                starts = np.zeros(_num_reqs, dtype=np.int32)
                if _num_reqs > 1:
                    starts[1:] = np.cumsum(wc[:-1])
                kw_np[:fill_w, 0] = r_rep
                kw_np[:fill_w, 1] = np.arange(fill_w, dtype=np.int32) - starts[r_rep]
            _h2d_put(k_work_metadata_buffer.reshape(-1), kw_np.reshape(-1), ("kw", id(k_work_metadata_buffer)))

        if num_tokens == 0:
            t2r = token_to_req_buffer[:0]
            lpos = logical_positions_buffer[:0]
            slot = common_attn_metadata.slot_mapping[:0] if not need_slot else slot_mapping_buffer[:0]
            return t2r, lpos, slot

        _h2d_put(token_to_req_buffer, t2r_np, ("t2r", id(token_to_req_buffer)))
        _h2d_put(logical_positions_buffer, lpos_np, ("lpos", id(logical_positions_buffer)))
        t2r = token_to_req_buffer[:num_tokens]
        lpos = logical_positions_buffer[:num_tokens]
        if need_slot:
            _h2d_put(slot_mapping_buffer, slot_np, ("slot", id(slot_mapping_buffer)))
            slot = slot_mapping_buffer[:num_tokens]
        else:
            slot = common_attn_metadata.slot_mapping[:num_tokens]
        # Stamp per-buffer step generation so all QSA groups stay valid within one step
        # while any subsequent step immediately invalidates prior metadata on the same buffer.
        _buf_id = id(token_to_req_buffer)
        _gen = _QSA_BUF_GEN.get(_buf_id, 0) + 1
        _QSA_BUF_GEN[_buf_id] = _gen
        t2r._acl_qsa_host_meta = (
            _gen, t2r_np, lpos_np, sl_np, bt_np.copy(),
            id(common_attn_metadata.block_table_tensor), _is_pure_dec, _buf_id,
        )
        return t2r, lpos, slot

    # Ascend C fallback invalidates this buffer's generation and H2D dedup cache
    _buf_id = id(token_to_req_buffer)
    _QSA_BUF_GEN[_buf_id] = _QSA_BUF_GEN.get(_buf_id, 0) + 1
    _QSA_H2D_DEDUP_CACHE.clear()

    qsl = _contig(_as_jt(common_attn_metadata.query_start_loc).int32())
    sl = _contig(_as_jt(common_attn_metadata.seq_lens).int32())
    cslot_raw = _as_jt(common_attn_metadata.slot_mapping)
    cslot = _contig((cslot_raw[:num_tokens] if num_tokens > 0 else jt.zeros((1,), dtype="int64")).int64())
    bt = _as_jt(common_attn_metadata.block_table_tensor)
    if str(bt.dtype) != "int32":
        bt = bt.int32()
    if not bt._storage_is_contiguous():
        bt = bt.contiguous()

    has_tok = 1 if num_tokens > 0 else 0
    has_work = 1 if max_num_work > 0 else 0
    out_nt = num_tokens if has_tok else 1
    out_nw = max_num_work if has_work else 1
    key = ("build_meta", int(storage_block_size), int(compress_ratio), int(circular_buffer_size), need_slot, has_tok, has_work)
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_build_meta_fn();
            CHECK(fn != nullptr) << "acl_qsa_build_metadata compile failed";
            int32_t num_reqs = static_cast<int32_t>(in1->shape[0]);
            int32_t num_tokens = {has_tok} ? static_cast<int32_t>(out0->shape[0]) : 0;
            int32_t max_work = {has_work} ? static_cast<int32_t>(out3->shape[0]) : 0;
            int32_t bt_cols = static_cast<int32_t>(in3->shape[1]);
            int32_t total = num_tokens > max_work ? num_tokens : max_work;
            fn(in0_p, in1_p, in2_p, in3_p, out0_p, out1_p, out2_p, out3_p,
               num_reqs, num_tokens, max_work,
               {int(storage_block_size)}, {int(compress_ratio)}, {int(circular_buffer_size)},
               bt_cols, (int64_t)bt_cols, 1LL, {need_slot},
               jt_qsa_nblk((total + 63) / 64), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src

    t2r_jt, lpos_jt, slot_jt, kw_jt = jt.code(
        [(out_nt,), (out_nt,), (out_nt,), (out_nw, 2)],
        ["int32", "int64", "int64", "int32"],
        [qsl, sl, cslot, bt],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )
    if k_work_metadata_buffer is not None and max_num_work > 0:
        k_work_metadata_buffer.copy_(torch.Tensor(kw_jt))
    if num_tokens == 0:
        t2r = token_to_req_buffer[:0]
        lpos = logical_positions_buffer[:0]
        slot = common_attn_metadata.slot_mapping[:0] if not need_slot else slot_mapping_buffer[:0]
        return t2r, lpos, slot
    t2r = torch.Tensor(t2r_jt)
    lpos = torch.Tensor(lpos_jt)
    slot = torch.Tensor(slot_jt) if need_slot else common_attn_metadata.slot_mapping[:num_tokens]
    return t2r, lpos, slot


def patch_qsa_cache_acl(module):
    if getattr(module, "_jittor_acl_qsa_cache_patched", False):
        return False
    if not _acl_active(jt):
        return False
    set_attr(module, "build_qsa_metadata", acl_build_qsa_metadata)
    set_attr(module, "_jittor_acl_qsa_cache_patched", True)
    return True


PATCHES = {
    "vllm.models.qwen4_exp.common.qsa_cache": patch_qsa_cache_acl,
    "vllm.models.qwen4_exp.amd.ops.qsa": patch_qsa_ops_acl,
    "vllm.models.qwen4_exp.amd.indexer_qsa": patch_qsa_indexer_acl,
}
