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
try:
    import jittor.kernels as jtk
except Exception:
    jtk = None
from jittor.compat.transaction import set_attr
from .buffers import _acl_active, _cached_prefix_view

_ASCENDC_SRC = r"""
using namespace AscendC;

// 1. QSA partial NeoX M-RoPE: x [T, H, D] (D=128, ROT=64, HALF=32) -> out [T, H, D]
// Token-parallel burst load across all H heads + fast p0==p1==p2 text path (~9x faster).
extern "C" __global__ __aicore__ void acl_qsa_rope_r64_kernel(
    GM_ADDR x_gm,
    GM_ADDR cs_gm,
    GM_ADDR pos_gm,
    GM_ADDR out_gm,
    int32_t T,
    int32_t H,
    int32_t D,
    int32_t cs_rows,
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

    GlobalTensor<bfloat16_t> gx, go, gcs_bf;
    GlobalTensor<float> gcs;
    GlobalTensor<int64_t> gpos;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gcs.SetGlobalBuffer((__gm__ float*)cs_gm);
    gcs_bf.SetGlobalBuffer((__gm__ bfloat16_t*)cs_gm);
    gpos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    TPipe pipe;
    bool burst_h = (D == 128 && H >= 1 && H <= 8);
    int32_t buf_elems = burst_h ? (H * 128) : (((D + 15) / 16) * 16);
    TBuf<TPosition::VECCALC> ub_xbf, ub_x1, ub_x2, ub_y1, ub_y2, ub_t1, ub_t2;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_csbf0, ub_csbf1, ub_csbf2, ub_cos, ub_sin;
    pipe.InitBuffer(ub_xbf, buf_elems * sizeof(bfloat16_t));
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

    #define JT_ROPE_LOAD_CS(TOK_T) do { \
        int64_t _maxp = (int64_t)cs_rows - 1; \
        if (_maxp < 0) _maxp = 0; \
        int64_t _p0 = gpos.GetValue((TOK_T)); \
        int64_t _p1 = (pos_ndim == 1) ? _p0 : gpos.GetValue((int64_t)T + (TOK_T)); \
        int64_t _p2 = (pos_ndim == 1) ? _p0 : gpos.GetValue((int64_t)2 * T + (TOK_T)); \
        _p0 = (_p0 < 0) ? 0 : ((_p0 > _maxp) ? _maxp : _p0); \
        _p1 = (_p1 < 0) ? 0 : ((_p1 > _maxp) ? _maxp : _p1); \
        _p2 = (_p2 < 0) ? 0 : ((_p2 > _maxp) ? _maxp : _p2); \
        if (pos_ndim == 1 || (S1 == 0 && S2 == 0) || (_p0 == _p1 && _p0 == _p2)) { \
            if (cs_is_bf16) { \
                DataCopy(lcsbf0, gcs_bf[_p0 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
                Cast(lcs0, lcsbf0, RoundMode::CAST_NONE, ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } else { \
                DataCopy(lcs0, gcs[_p0 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } \
            DataCopy(lcos, lcs0[0], HALF); \
            DataCopy(lsin, lcs0[HALF], HALF); \
            PipeBarrier<PIPE_ALL>(); \
        } else { \
            if (cs_is_bf16) { \
                DataCopy(lcsbf0, gcs_bf[_p0 * ROT], ROT); \
                DataCopy(lcsbf1, gcs_bf[_p1 * ROT], ROT); \
                DataCopy(lcsbf2, gcs_bf[_p2 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
                Cast(lcs0, lcsbf0, RoundMode::CAST_NONE, ROT); \
                Cast(lcs1, lcsbf1, RoundMode::CAST_NONE, ROT); \
                Cast(lcs2, lcsbf2, RoundMode::CAST_NONE, ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } else { \
                DataCopy(lcs0, gcs[_p0 * ROT], ROT); \
                DataCopy(lcs1, gcs[_p1 * ROT], ROT); \
                DataCopy(lcs2, gcs[_p2 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } \
            for (int _i = 0; _i < HALF; ++_i) { \
                int _ax = 0; \
                if (interleaved) { \
                    if (_i % 3 == 1 && _i < 3 * S1) _ax = 1; \
                    else if (_i % 3 == 2 && _i < 3 * S2) _ax = 2; \
                } else { \
                    int _s0 = HALF - S1 - S2; \
                    if (_i >= _s0 + S1) _ax = 2; \
                    else if (_i >= _s0) _ax = 1; \
                } \
                float _cv = (_ax == 0) ? lcs0.GetValue(_i) : ((_ax == 1) ? lcs1.GetValue(_i) : lcs2.GetValue(_i)); \
                float _sv = (_ax == 0) ? lcs0.GetValue(HALF + _i) : ((_ax == 1) ? lcs1.GetValue(HALF + _i) : lcs2.GetValue(HALF + _i)); \
                lcos.SetValue(_i, _cv); \
                lsin.SetValue(_i, _sv); \
            } \
            PipeBarrier<PIPE_ALL>(); \
        } \
    } while (0)

    if (burst_h) {
        int32_t per = (T + nblk - 1) / nblk;
        int32_t ts = bid * per;
        int32_t te = ts + per;
        if (te > T) te = T;
        int32_t row_el = H * 128;
        for (int32_t t = ts; t < te; ++t) {
            JT_ROPE_LOAD_CS(t);
            int64_t toff = (int64_t)t * row_el;
            DataCopy(lxbf, gx[toff], row_el);
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < H; ++h) {
                int32_t ho = h * 128;
                Cast(lx1, lxbf[ho], RoundMode::CAST_NONE, HALF);
                Cast(lx2, lxbf[ho + HALF], RoundMode::CAST_NONE, HALF);
                PipeBarrier<PIPE_V>();
                Mul(ly1, lx1, lcos, HALF);
                Mul(lt1, lx2, lsin, HALF);
                Mul(ly2, lx2, lcos, HALF);
                Mul(lt2, lx1, lsin, HALF);
                PipeBarrier<PIPE_V>();
                Sub(ly1, ly1, lt1, HALF);
                Add(ly2, ly2, lt2, HALF);
                PipeBarrier<PIPE_V>();
                Cast(lxbf[ho], ly1, RoundMode::CAST_RINT, HALF);
                Cast(lxbf[ho + HALF], ly2, RoundMode::CAST_RINT, HALF);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(go[toff], lxbf, row_el);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    int32_t total = T * H;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) {
        return;
    }
    int32_t last_t = -1;
    for (int32_t idx = s; idx < e; ++idx) {
        int32_t t = idx / H;
        if (t != last_t) {
            last_t = t;
            JT_ROPE_LOAD_CS(t);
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
    #undef JT_ROPE_LOAD_CS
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
    int64_t st_r_row,
    int64_t cache_byte_off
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
    gc.SetGlobalBuffer((__gm__ bfloat16_t*)((__gm__ uint8_t*)cache_gm + cache_byte_off));
    gs.SetGlobalBuffer((__gm__ int64_t*)slots_gm);
    gr.SetGlobalBuffer((__gm__ bfloat16_t*)rows_gm);

    TPipe pipe;
    int32_t d_pad = ((D + 15) / 16) * 16;
    TBuf<TPosition::VECCALC> ub_row;
    pipe.InitBuffer(ub_row, d_pad * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> lrow = ub_row.Get<bfloat16_t>();
    DataCopyExtParams cp_bf{(uint16_t)1, (uint32_t)(D * sizeof(bfloat16_t)), 0, 0, 0};

    for (int32_t r = s; r < e; ++r) {
        int64_t slot = gs.GetValue(r);
        if (slot < 0) continue;
        int64_t blk = slot / page_size;
        int64_t tok = slot % page_size;
        if (blk < 0 || blk >= num_blocks) continue;
        DataCopy(lrow, gr[(int64_t)r * st_r_row], D);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gc[blk * st_c_blk + tok * st_c_tok], lrow, cp_bf);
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
    int64_t st_r_row,
    int64_t cache_byte_off
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<uint8_t> gc_u8, gr_u8;
    GlobalTensor<int64_t> gs;
    gc_u8.SetGlobalBuffer((__gm__ uint8_t*)cache_gm + cache_byte_off);
    gs.SetGlobalBuffer((__gm__ int64_t*)slots_gm);
    gr_u8.SetGlobalBuffer((__gm__ uint8_t*)rows_gm);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 32);
    LocalTensor<uint8_t> lbuf = ub_buf.Get<uint8_t>();
    DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad_in{false, 0, 0, 0};
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};
    for (int32_t r = s; r < e; ++r) {
        int64_t slot = gs.GetValue(r);
        if (slot < 0) continue;
        int64_t blk = slot / page_size;
        int64_t tok = slot % page_size;
        if (blk < 0 || blk >= num_blocks) continue;
        int64_t dst_b = (blk * st_c_blk + tok * st_c_tok) * (int64_t)sizeof(int64_t);
        int64_t src_b = ((int64_t)r * st_r_row) * (int64_t)sizeof(int64_t);
        DataCopyPad(lbuf, gr_u8[src_b], cp_in, pad_in);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gc_u8[dst_b], lbuf, cp_out);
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
    int64_t st_bt_req,
    int64_t sc_byte_off,
    int64_t rc_byte_off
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
    gsc.SetGlobalBuffer((__gm__ bfloat16_t*)((__gm__ uint8_t*)state_cache_gm + sc_byte_off));
    gpool.SetGlobalBuffer((__gm__ bfloat16_t*)pooled_gm);

    __gm__ int64_t* raw_pos = (__gm__ int64_t*)raw_pos_gm;
    __gm__ int64_t* rope_cache = (__gm__ int64_t*)((__gm__ uint8_t*)rope_cache_gm + rc_byte_off);
    __gm__ int32_t* bt = (__gm__ int32_t*)state_bt_gm;
    __gm__ int32_t* t2r = (__gm__ int32_t*)tok2req_gm;
    __gm__ int32_t* qsl = (__gm__ int32_t*)qstart_gm;
    __gm__ int32_t* lpos = (__gm__ int32_t*)logpos_gm;
    __gm__ int64_t* cslots = (__gm__ int64_t*)comp_slots_gm;
    __gm__ int64_t* fpos = (__gm__ int64_t*)first_pos_gm;

    TPipe pipe;
    int32_t d_pad = ((D + 15) / 16) * 16;
    GlobalTensor<uint8_t> gfpos_u8;
    gfpos_u8.SetGlobalBuffer((__gm__ uint8_t*)first_pos_gm);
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
    DataCopyExtParams cp_sc{(uint16_t)1, (uint32_t)(D * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_sc{false, 0, 0, (bfloat16_t)0};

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
            DataCopyPad(gfpos_u8[(int64_t)row * 3 * (int64_t)sizeof(int64_t)], lfp.ReinterpretCast<uint8_t>(), cp_fp);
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
                    PipeBarrier<PIPE_ALL>();
                }
            } else if (valid_sblk) {
                int64_t ring_pos = pos % ring_size;
                DataCopyPad(lbf, gsc[(int64_t)sblk * st_sc_blk + ring_pos * st_sc_tok], cp_sc, pad_sc);
                PipeBarrier<PIPE_ALL>();
                Cast(lf, lbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Add(lacc, lacc, lf, D);
                PipeBarrier<PIPE_ALL>();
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
        DataCopyPad(gfpos_u8[(int64_t)row * 3 * (int64_t)sizeof(int64_t)], lfp.ReinterpretCast<uint8_t>(), cp_fp);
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

    GlobalTensor<int32_t> gbidx;
    gbidx.SetGlobalBuffer((__gm__ int32_t*)blk_idx_gm);
    __gm__ int32_t* lpos = (__gm__ int32_t*)logpos_gm;
    __gm__ int32_t* slen = (__gm__ int32_t*)seqlens_gm;
    __gm__ int32_t* t2r = (__gm__ int32_t*)tok2req_gm;
    GlobalTensor<int32_t> gout;
    gout.SetGlobalBuffer((__gm__ int32_t*)out_idx_gm);

    TPipe pipe;
    int32_t ow_pad = ((out_width + 7) / 8) * 8;
    int32_t in_pad = ((block_topk + 7) / 8) * 8;
    TBuf<TPosition::VECCALC> ub_out, ub_in;
    pipe.InitBuffer(ub_out, ow_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_in, in_pad * sizeof(int32_t));
    LocalTensor<int32_t> lout = ub_out.Get<int32_t>();
    LocalTensor<int32_t> lin = ub_in.Get<int32_t>();
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(out_width * sizeof(int32_t)), 0, 0, 0};
    DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(block_topk * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, -1};

    for (int32_t r = s; r < e; ++r) {
        int32_t req = t2r[r];
        int32_t qpos = lpos[r];
        int32_t sl = (req >= 0 && req < num_reqs) ? slen[req] : 0;
        int32_t max_tok = (qpos + 1 < sl) ? (qpos + 1) : sl;
        int32_t visible_blks = max_tok / compress_ratio;
        int32_t tail_start = visible_blks * compress_ratio;

        int32_t write = 0;
        if (visible_blks <= block_topk) {
            for (int32_t t = 0; t < max_tok && write < out_width; ++t) {
                lout.SetValue(write++, t);
            }
        } else {
            DataCopyPad(lin, gbidx[(int64_t)r * block_topk], cp_in, pad_in);
            PipeBarrier<PIPE_ALL>();
            for (int32_t j = 0; j < block_topk; ++j) {
                int32_t b = lin.GetValue(j);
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
    int32_t T, int32_t H, int32_t D, int32_t cs_rows, int32_t pos_ndim, int32_t S1, int32_t S2, int32_t interleaved, int32_t cs_is_bf16,
    uint32_t nblk, void* stream
) {
    acl_qsa_rope_r64_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)cs, (GM_ADDR)pos, (GM_ADDR)out,
        T, H, D, cs_rows, pos_ndim, S1, S2, interleaved, cs_is_bf16);
}

extern "C" void acl_qsa_store_bf16_launch(
    void* cache, void* slots, void* rows,
    int32_t T, int32_t num_blocks, int32_t page_size, int32_t D,
    int64_t st_c_blk, int64_t st_c_tok, int64_t st_r_row, int64_t cache_byte_off,
    uint32_t nblk, void* stream
) {
    acl_qsa_store_bf16_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)cache, (GM_ADDR)slots, (GM_ADDR)rows,
        T, num_blocks, page_size, D, st_c_blk, st_c_tok, st_r_row, cache_byte_off);
}

extern "C" void acl_qsa_store_i64_launch(
    void* cache, void* slots, void* rows,
    int32_t T, int32_t num_blocks, int32_t page_size,
    int64_t st_c_blk, int64_t st_c_tok, int64_t st_r_row, int64_t cache_byte_off,
    uint32_t nblk, void* stream
) {
    acl_qsa_store_i64_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)cache, (GM_ADDR)slots, (GM_ADDR)rows,
        T, num_blocks, page_size, st_c_blk, st_c_tok, st_r_row, cache_byte_off);
}

extern "C" void acl_qsa_compress_groups_launch(
    void* raw_keys, void* raw_pos, void* state_cache, void* rope_cache,
    void* state_bt, void* tok2req, void* qstart, void* logpos, void* comp_slots,
    void* pooled, void* first_pos,
    int32_t T, int32_t num_state_blocks, int32_t num_reqs, int32_t ring_size,
    int32_t compress_ratio, int32_t D, int32_t load_rope_pos,
    int64_t st_sc_blk, int64_t st_sc_tok, int64_t st_rc_blk, int64_t st_rc_tok, int64_t st_bt_req,
    int64_t sc_byte_off, int64_t rc_byte_off,
    uint32_t nblk, void* stream
) {
    acl_qsa_compress_groups_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)raw_keys, (GM_ADDR)raw_pos, (GM_ADDR)state_cache, (GM_ADDR)rope_cache,
        (GM_ADDR)state_bt, (GM_ADDR)tok2req, (GM_ADDR)qstart, (GM_ADDR)logpos, (GM_ADDR)comp_slots,
        (GM_ADDR)pooled, (GM_ADDR)first_pos,
        T, num_state_blocks, num_reqs, ring_size, compress_ratio, D, load_rope_pos,
        st_sc_blk, st_sc_tok, st_rc_blk, st_rc_tok, st_bt_req, sc_byte_off, rc_byte_off);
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
    GlobalTensor<uint8_t> g_lpos_u8;
    GlobalTensor<uint8_t> g_slot_u8;
    GlobalTensor<int32_t> g_kw;
    g_qsl.SetGlobalBuffer((__gm__ int32_t*)qsl_gm);
    g_sl.SetGlobalBuffer((__gm__ int32_t*)seqlens_gm);
    g_cslot.SetGlobalBuffer((__gm__ int64_t*)cslot_gm);
    g_bt.SetGlobalBuffer((__gm__ int32_t*)bt_gm);
    g_t2r.SetGlobalBuffer((__gm__ int32_t*)t2r_gm);
    g_lpos_u8.SetGlobalBuffer((__gm__ uint8_t*)lpos_gm);
    g_slot_u8.SetGlobalBuffer((__gm__ uint8_t*)slot_gm);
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
            DataCopyPad(g_lpos_u8[(int64_t)c0 * (int64_t)sizeof(int64_t)], llpos.ReinterpretCast<uint8_t>(), cp_i64);
            if (need_slot) {
                DataCopyPad(g_slot_u8[(int64_t)c0 * (int64_t)sizeof(int64_t)], lslot.ReinterpretCast<uint8_t>(), cp_i64);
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

// 7. FP32-exact fused ReLU + sum over H + causal mask:
//    s_all [N, H, K] bf16, vis [N] int32 -> out [N, K] float32
extern "C" __global__ __aicore__ void acl_qsa_score_reduce_mask_kernel(
    GM_ADDR s_gm,
    GM_ADDR vis_gm,
    GM_ADDR out_gm,
    int32_t N,
    int32_t H,
    int32_t K
) {
    constexpr int TILE = 2048;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (N + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > N) e = N;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gs;
    GlobalTensor<float> gout;
    gs.SetGlobalBuffer((__gm__ bfloat16_t*)s_gm);
    gout.SetGlobalBuffer((__gm__ float*)out_gm);
    __gm__ int32_t* gvis = (__gm__ int32_t*)vis_gm;

    TPipe pipe;
    int32_t tile = (K <= TILE) ? (((K + 15) / 16) * 16) : TILE;
    TBuf<TPosition::VECCALC> ub_bf, ub_f, ub_acc;
    pipe.InitBuffer(ub_bf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_f, tile * sizeof(float));
    pipe.InitBuffer(ub_acc, tile * sizeof(float));
    LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
    LocalTensor<float> lf = ub_f.Get<float>();
    LocalTensor<float> lacc = ub_acc.Get<float>();

    bool aligned_k = (K % 16 == 0);
    for (int32_t r = s; r < e; ++r) {
        int32_t v = gvis[r];
        for (int32_t d = 0; d < K; d += TILE) {
            int32_t len = (K - d < TILE) ? (K - d) : TILE;
            if (d >= v) {
                int32_t len_pad = ((len + 7) / 8) * 8;
                Duplicate<float>(lacc, -1e9f, len_pad);
                PipeBarrier<PIPE_ALL>();
            } else {
                int32_t active = (v - d < len) ? (v - d) : len;
                int32_t len_pad = ((len + 7) / 8) * 8;
                Duplicate<float>(lacc, 0.0f, len_pad);
                for (int32_t h = 0; h < H; ++h) {
                    int64_t off = ((int64_t)r * H + h) * K + d;
                    if (aligned_k && (len % 16 == 0)) {
                        DataCopy(lbf, gs[off], len);
                    } else {
                        DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(len * sizeof(bfloat16_t)), 0, 0, 0};
                        DataCopyPadExtParams<bfloat16_t> pad_in{false, 0, 0, (bfloat16_t)0};
                        DataCopyPad(lbf, gs[off], cp_in, pad_in);
                    }
                    PipeBarrier<PIPE_ALL>();
                    Cast(lf, lbf, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();
                    Maxs(lf, lf, 0.0f, len);
                    PipeBarrier<PIPE_V>();
                    Add(lacc, lacc, lf, len);
                    PipeBarrier<PIPE_V>();
                }
                if (active < len) {
                    int32_t aligned_a = ((active + 7) / 8) * 8;
                    if (aligned_a > len) aligned_a = len;
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t j = active; j < aligned_a; ++j) {
                        lacc.SetValue(j, -1e9f);
                    }
                    PipeBarrier<PIPE_ALL>();
                    if (aligned_a < len) {
                        Duplicate<float>(lacc[aligned_a], -1e9f, len - aligned_a);
                        PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
            }
            if ((K % 8 == 0) && (len % 8 == 0)) {
                DataCopy(gout[(int64_t)r * K + d], lacc, len);
            } else {
                DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(len * sizeof(float)), 0, 0, 0};
                DataCopyPad(gout[(int64_t)r * K + d], lacc, cp_out);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// 8. Build [T, block_topk + 1] block indices for CANN SparseFlashAttention(sblk=compress_ratio, sm=3)
//    Vectorized fast path + places tail block BEFORE -1 padding so SFA never truncates valid tail!
extern "C" __global__ __aicore__ void acl_qsa_make_blk513_kernel(
    GM_ADDR blk_idx_gm,
    GM_ADDR logpos_gm,
    GM_ADDR seqlens_gm,
    GM_ADDR tok2req_gm,
    GM_ADDR out_blk_gm,
    int32_t T,
    int32_t num_reqs,
    int32_t block_topk,
    int32_t compress_ratio
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<int32_t> gbidx, gout;
    gbidx.SetGlobalBuffer((__gm__ int32_t*)blk_idx_gm);
    gout.SetGlobalBuffer((__gm__ int32_t*)out_blk_gm);
    __gm__ int32_t* lpos = (__gm__ int32_t*)logpos_gm;
    __gm__ int32_t* slen = (__gm__ int32_t*)seqlens_gm;
    __gm__ int32_t* t2r = (__gm__ int32_t*)tok2req_gm;

    int32_t out_w = block_topk + 1;
    int32_t in_pad = ((block_topk + 7) / 8) * 8;
    int32_t ow_pad = ((out_w + 7) / 8) * 8;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_in, ub_out, ub_iota, ub_f, ub_work, ub_neg, ub_min, ub_max;
    pipe.InitBuffer(ub_in, in_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_out, ow_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_iota, ow_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_f, in_pad * sizeof(float));
    pipe.InitBuffer(ub_work, in_pad * sizeof(float));
    pipe.InitBuffer(ub_neg, ow_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_min, 64 * sizeof(float));
    pipe.InitBuffer(ub_max, 64 * sizeof(float));
    LocalTensor<int32_t> lin = ub_in.Get<int32_t>();
    LocalTensor<int32_t> lout = ub_out.Get<int32_t>();
    LocalTensor<int32_t> liota = ub_iota.Get<int32_t>();
    LocalTensor<float> lf = ub_f.Get<float>();
    LocalTensor<float> lwork = ub_work.Get<float>();
    LocalTensor<int32_t> lneg = ub_neg.Get<int32_t>();
    LocalTensor<float> lmin = ub_min.Get<float>();
    LocalTensor<float> lmax = ub_max.Get<float>();

    // Precompute iota [0, 1, ..., out_w - 1] and -1 vector ONCE per core!
    for (int32_t j = 0; j < out_w; ++j) {
        liota.SetValue(j, j);
    }
    Duplicate<int32_t>(lneg, -1, ow_pad);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(block_topk * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, -1};
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(out_w * sizeof(int32_t)), 0, 0, 0};

    for (int32_t r = s; r < e; ++r) {
        int32_t req = t2r[r];
        int32_t qpos = lpos[r];
        int32_t sl = (req >= 0 && req < num_reqs) ? slen[req] : 0;
        int32_t max_tok = (qpos + 1 < sl) ? (qpos + 1) : sl;
        if (max_tok < 0) max_tok = 0;
        int32_t vis = max_tok / compress_ratio;
        int32_t has_tail = (max_tok > vis * compress_ratio) ? 1 : 0;
        int32_t tail = has_tail ? vis : -1;

        if (vis <= block_topk) {
            // Valid blocks are [0 .. vis + has_tail - 1], followed strictly by -1 padding!
            int32_t nvalid = vis + has_tail;
            if (nvalid > out_w) nvalid = out_w;
            if (nvalid > 0) {
                int32_t nv_pad = ((nvalid + 7) / 8) * 8;
                Adds(lout, liota, 0, nv_pad);
                PipeBarrier<PIPE_ALL>();
            }
            if (nvalid < out_w) {
                int32_t nv_up = ((nvalid + 7) / 8) * 8;
                if (nv_up > out_w) nv_up = out_w;
                for (int32_t j = nvalid; j < nv_up; ++j) {
                    lout.SetValue(j, -1);
                }
                PipeBarrier<PIPE_ALL>();
                if (nv_up < ow_pad) {
                    Duplicate<int32_t>(lout[nv_up], -1, ow_pad - nv_up);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        } else {
            if (block_topk % 8 == 0) {
                DataCopy(lin, gbidx[(int64_t)r * block_topk], block_topk);
            } else {
                DataCopyPad(lin, gbidx[(int64_t)r * block_topk], cp_in, pad_in);
            }
            PipeBarrier<PIPE_ALL>();
            // Vector fast bounds check via float ReduceMin/ReduceMax (exact for all idx < 2^24)
            Cast(lf, lin, RoundMode::CAST_NONE, block_topk);
            PipeBarrier<PIPE_V>();
            ReduceMin<float>(lmin, lf, lwork, block_topk, false);
            PipeBarrier<PIPE_V>();
            ReduceMax<float>(lmax, lf, lwork, block_topk, false);
            PipeBarrier<PIPE_ALL>();
            float bmin = lmin.GetValue(0);
            float bmax = lmax.GetValue(0);
            if (bmin >= 0.0f && bmax < (float)vis) {
                // Fast vector copy: all block_topk entries are valid in [0, vis)!
                Adds(lout, lin, 0, in_pad);
                PipeBarrier<PIPE_ALL>();
                lout.SetValue(block_topk, tail);
            } else {
                // Slow compact path: pack valid entries + tail before -1 padding
                int32_t w = 0;
                for (int32_t j = 0; j < block_topk; ++j) {
                    int32_t b = lin.GetValue(j);
                    if (b >= 0 && b < vis) {
                        lout.SetValue(w++, b);
                    }
                }
                if (has_tail && w < out_w) {
                    lout.SetValue(w++, vis);
                }
                while (w < out_w) {
                    lout.SetValue(w++, -1);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyPad(gout[(int64_t)r * out_w], lout, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// 9. Pack active K, V pages from [NB, BS, 1, 256] into [B*MB, BS, 1, 512] via 2D hardware DMA!
//    Skips any block p with p*BS >= seq_lens[r] so unused pages incur ZERO HBM traffic.
extern "C" __global__ __aicore__ void acl_qsa_pack_kv512_paged_kernel(
    GM_ADDR kcache_gm,
    GM_ADDR vcache_gm,
    GM_ADDR bt_gm,
    GM_ADDR sl_gm,
    GM_ADDR kv512_gm,
    int32_t B,
    int32_t MB,
    int32_t NB,
    int32_t BS
) {
    // Process in chunks of CH = 32 tokens (16KB K + 16KB V per chunk, 2D MTE3 DMA)
    constexpr int CH = 32;
    int32_t chunks_per_blk = (BS + CH - 1) / CH;
    int32_t total = B * MB * chunks_per_blk;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gkc, gvc, gkv;
    gkc.SetGlobalBuffer((__gm__ bfloat16_t*)kcache_gm);
    gvc.SetGlobalBuffer((__gm__ bfloat16_t*)vcache_gm);
    gkv.SetGlobalBuffer((__gm__ bfloat16_t*)kv512_gm);
    __gm__ int32_t* bt = (__gm__ int32_t*)bt_gm;
    __gm__ int32_t* sl = (__gm__ int32_t*)sl_gm;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_k, ub_v;
    pipe.InitBuffer(ub_k, CH * 256 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_v, CH * 256 * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> lk = ub_k.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lv = ub_v.Get<bfloat16_t>();

    for (int32_t idx = s; idx < e; ++idx) {
        int32_t c = idx % chunks_per_blk;
        int32_t bp = idx / chunks_per_blk;
        int32_t r = bp / MB;
        int32_t p = bp % MB;
        int32_t tok_start = p * BS + c * CH;
        int32_t req_sl = sl[r];
        if (tok_start >= req_sl) continue;
        int32_t phys = bt[(int64_t)r * MB + p];
        if (phys < 0 || phys >= NB) continue;
        int32_t tok_off = c * CH;
        int32_t ntok = BS - tok_off;
        if (ntok > CH) ntok = CH;
        int32_t rem = req_sl - tok_start;
        if (ntok > rem) ntok = rem;
        if (ntok <= 0) continue;

        int64_t src_off = ((int64_t)phys * BS + tok_off) * 256;
        int64_t dst_off = ((int64_t)bp * BS + tok_off) * 512;
        DataCopy(lk, gkc[src_off], ntok * 256);
        DataCopy(lv, gvc[src_off], ntok * 256);
        PipeBarrier<PIPE_ALL>();
        // 2D strided store: each token is 256 bf16 = 512B = 16 blocks of 32B, dst stride gap = 16 blocks
        DataCopyParams cp2d{(uint16_t)ntok, (uint16_t)16, (uint16_t)0, (uint16_t)16};
        DataCopy(gkv[dst_off], lk, cp2d);
        DataCopy(gkv[dst_off + 256], lv, cp2d);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_score_reduce_mask_launch(
    void* s, void* vis, void* out,
    int32_t N, int32_t H, int32_t K,
    uint32_t nblk, void* stream
) {
    acl_qsa_score_reduce_mask_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)s, (GM_ADDR)vis, (GM_ADDR)out, N, H, K);
}

extern "C" void acl_qsa_make_blk513_launch(
    void* blk_idx, void* logpos, void* seqlens, void* tok2req, void* out_blk,
    int32_t T, int32_t num_reqs, int32_t block_topk, int32_t compress_ratio,
    uint32_t nblk, void* stream
) {
    acl_qsa_make_blk513_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)blk_idx, (GM_ADDR)logpos, (GM_ADDR)seqlens, (GM_ADDR)tok2req, (GM_ADDR)out_blk,
        T, num_reqs, block_topk, compress_ratio);
}

extern "C" void acl_qsa_pack_kv512_paged_launch(
    void* kcache, void* vcache, void* bt, void* sl, void* kv512,
    int32_t B, int32_t MB, int32_t NB, int32_t BS,
    uint32_t nblk, void* stream
) {
    acl_qsa_pack_kv512_paged_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)kcache, (GM_ADDR)vcache, (GM_ADDR)bt, (GM_ADDR)sl, (GM_ADDR)kv512,
        B, MB, NB, BS);
}

// 11. Convert blk513 [T, K] into exact sparse uint8 atten_mask [T, Lkv]
// (1 = masked out, 0 = attend) for hardware BSND FlashAttentionScoreV2 on prefill!
// Uses ping-pong double buffering in UB when Lkv <= 65536 to overlap MTE3 GM stores
// with Duplicate + scalar block scatter.
extern "C" __global__ __aicore__ void acl_qsa_blk513_to_mask_kernel(
    GM_ADDR blk513_gm,
    GM_ADDR mask_gm,
    int32_t T,
    int32_t K,
    int32_t Lkv,
    int32_t start_pos,
    int32_t compress_ratio
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<int32_t> g_blk;
    GlobalTensor<uint8_t> g_mask;
    g_blk.SetGlobalBuffer((__gm__ int32_t*)blk513_gm);
    g_mask.SetGlobalBuffer((__gm__ uint8_t*)mask_gm);

    int32_t lkv_pad = ((Lkv + 31) / 32) * 32;
    int32_t k_pad = ((K + 7) / 8) * 8;
    DataCopyExtParams cp_blk{(uint16_t)1, (uint32_t)(K * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_blk{false, 0, 0, (int32_t)-1};
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(Lkv * sizeof(uint8_t)), 0, 0, 0};
    bool aligned_out = (Lkv % 32 == 0);
    int32_t lkv_i32 = lkv_pad / 4;

    if (lkv_pad <= 65536 && k_pad <= 1024) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> ub_m0, ub_m1, ub_b0, ub_b1;
        pipe.InitBuffer(ub_m0, lkv_pad * sizeof(uint8_t));
        pipe.InitBuffer(ub_m1, lkv_pad * sizeof(uint8_t));
        pipe.InitBuffer(ub_b0, k_pad * sizeof(int32_t));
        pipe.InitBuffer(ub_b1, k_pad * sizeof(int32_t));

        LocalTensor<uint8_t> lm[2] = {ub_m0.Get<uint8_t>(), ub_m1.Get<uint8_t>()};
        LocalTensor<int32_t> lm32[2] = {ub_m0.Get<int32_t>(), ub_m1.Get<int32_t>()};
        LocalTensor<int32_t> lb[2] = {ub_b0.Get<int32_t>(), ub_b1.Get<int32_t>()};
        const event_t ev_mte3_v[2] = {EVENT_ID0, EVENT_ID1};
        const event_t ev_mte2_s[2] = {EVENT_ID2, EVENT_ID3};
        const event_t ev_v_s[2]    = {EVENT_ID4, EVENT_ID5};
        const event_t ev_s_mte3[2] = {EVENT_ID6, EVENT_ID7};
        const event_t ev_s_mte2[2] = {EVENT_ID0, EVENT_ID1};

        bool slot_used[2] = {false, false};
        for (int32_t r = s; r < e; ++r) {
            int32_t cur = (r - s) & 1;
            if (slot_used[cur]) {
                WaitFlag<HardEvent::MTE3_V>(ev_mte3_v[cur]);
                WaitFlag<HardEvent::S_MTE2>(ev_s_mte2[cur]);
            }
            DataCopyPad(lb[cur], g_blk[(int64_t)r * K], cp_blk, pad_blk);
            SetFlag<HardEvent::MTE2_S>(ev_mte2_s[cur]);
            Duplicate<int32_t>(lm32[cur], (int32_t)0x01010101, lkv_i32);
            SetFlag<HardEvent::V_S>(ev_v_s[cur]);

            WaitFlag<HardEvent::MTE2_S>(ev_mte2_s[cur]);
            WaitFlag<HardEvent::V_S>(ev_v_s[cur]);

            int32_t pos = start_pos + r;
            int32_t max_t = pos + 1;
            if (max_t > Lkv) max_t = Lkv;
            if (compress_ratio == 4) {
                int32_t full_blks = max_t >> 2;
                __ubuf__ int32_t* p_blk = (__ubuf__ int32_t*)lb[cur].GetPhyAddr();
                __ubuf__ int32_t* p_m32 = (__ubuf__ int32_t*)lm32[cur].GetPhyAddr();
                __ubuf__ uint8_t* p_m8  = (__ubuf__ uint8_t*)lm[cur].GetPhyAddr();
                int32_t j = 0;
                for (; j + 3 < K; j += 4) {
                    int32_t b0 = p_blk[j], b1 = p_blk[j + 1], b2 = p_blk[j + 2], b3 = p_blk[j + 3];
                    if ((b0 | b1 | b2 | b3) >= 0 && b0 < full_blks && b1 < full_blks && b2 < full_blks && b3 < full_blks) {
                        p_m32[b0] = 0; p_m32[b1] = 0; p_m32[b2] = 0; p_m32[b3] = 0;
                        continue;
                    }
                    for (int32_t u = 0; u < 4; ++u) {
                        int32_t b = p_blk[j + u];
                        if (b < 0) { j = K; break; }
                        if (b < full_blks) {
                            p_m32[b] = 0;
                        } else {
                            int32_t t0 = b << 2;
                            for (int32_t t = t0; t < max_t; ++t) p_m8[t] = (uint8_t)0;
                        }
                    }
                }
                for (; j < K; ++j) {
                    int32_t b = p_blk[j];
                    if (b < 0) break;
                    if (b < full_blks) {
                        p_m32[b] = 0;
                    } else {
                        int32_t t0 = b << 2;
                        for (int32_t t = t0; t < max_t; ++t) p_m8[t] = (uint8_t)0;
                    }
                }
            } else {
                for (int32_t j = 0; j < K; ++j) {
                    int32_t b = lb[cur].GetValue(j);
                    if (b < 0) continue;
                    int32_t t0 = b * compress_ratio;
                    if (t0 >= max_t) continue;
                    int32_t t1 = t0 + compress_ratio;
                    if (t1 > max_t) t1 = max_t;
                    for (int32_t t = t0; t < t1; ++t) lm[cur].SetValue(t, (uint8_t)0);
                }
            }
            SetFlag<HardEvent::S_MTE2>(ev_s_mte2[cur]);
            SetFlag<HardEvent::S_MTE3>(ev_s_mte3[cur]);
            WaitFlag<HardEvent::S_MTE3>(ev_s_mte3[cur]);
            if (aligned_out) {
                DataCopy(g_mask[(int64_t)r * Lkv], lm[cur], Lkv);
            } else {
                DataCopyPad(g_mask[(int64_t)r * Lkv], lm[cur], cp_out);
            }
            SetFlag<HardEvent::MTE3_V>(ev_mte3_v[cur]);
            slot_used[cur] = true;
        }
        if (slot_used[0]) {
            WaitFlag<HardEvent::MTE3_V>(ev_mte3_v[0]);
            WaitFlag<HardEvent::S_MTE2>(ev_s_mte2[0]);
        }
        if (slot_used[1]) {
            WaitFlag<HardEvent::MTE3_V>(ev_mte3_v[1]);
            WaitFlag<HardEvent::S_MTE2>(ev_s_mte2[1]);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_mask, ub_blk;
    pipe.InitBuffer(ub_mask, lkv_pad * sizeof(uint8_t));
    pipe.InitBuffer(ub_blk, k_pad * sizeof(int32_t));

    LocalTensor<uint8_t> l_mask = ub_mask.Get<uint8_t>();
    LocalTensor<int32_t> l_mask32 = ub_mask.Get<int32_t>();
    LocalTensor<int32_t> l_blk = ub_blk.Get<int32_t>();

    for (int32_t r = s; r < e; ++r) {
        int32_t pos = start_pos + r;
        int32_t max_t = pos + 1;
        if (max_t > Lkv) max_t = Lkv;

        DataCopyPad(l_blk, g_blk[(int64_t)r * K], cp_blk, pad_blk);
        Duplicate<int32_t>(l_mask32, (int32_t)0x01010101, lkv_i32);
        PipeBarrier<PIPE_ALL>();

        if (compress_ratio == 4) {
            int32_t full_blks = max_t >> 2;
            __ubuf__ int32_t* p_blk = (__ubuf__ int32_t*)l_blk.GetPhyAddr();
            __ubuf__ int32_t* p_m32 = (__ubuf__ int32_t*)l_mask32.GetPhyAddr();
            __ubuf__ uint8_t* p_m8 = (__ubuf__ uint8_t*)l_mask.GetPhyAddr();
            for (int32_t j = 0; j < K; ++j) {
                int32_t b = p_blk[j];
                if (b < 0) break;
                if (b < full_blks) {
                    p_m32[b] = 0;
                } else {
                    int32_t t0 = b << 2;
                    if (t0 < max_t) {
                        for (int32_t t = t0; t < max_t; ++t) {
                            p_m8[t] = (uint8_t)0;
                        }
                    }
                }
            }
        } else {
            for (int32_t j = 0; j < K; ++j) {
                int32_t b = l_blk.GetValue(j);
                if (b < 0) continue;
                int32_t t0 = b * compress_ratio;
                if (t0 >= max_t) continue;
                int32_t t1 = t0 + compress_ratio;
                if (t1 > max_t) t1 = max_t;
                for (int32_t t = t0; t < t1; ++t) {
                    l_mask.SetValue(t, (uint8_t)0);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (aligned_out) {
            DataCopy(g_mask[(int64_t)r * Lkv], l_mask, Lkv);
        } else {
            DataCopyPad(g_mask[(int64_t)r * Lkv], l_mask, cp_out);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_blk513_to_mask_launch(
    void* blk513, void* mask,
    int32_t T, int32_t K, int32_t Lkv, int32_t start_pos, int32_t compress_ratio,
    uint32_t nblk, void* stream
) {
    acl_qsa_blk513_to_mask_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)blk513, (GM_ADDR)mask, T, K, Lkv, start_pos, compress_ratio);
}

// 11b. Fast 40-AIV paged KV512 [NB, BS, 1, 512] -> contiguous K [Lkv, 1, 256], V [Lkv, 1, 256]
// unpack for single-request chunked prefill FA_V2 (64 MB in ~0.09 ms, ping-pong UB!).
extern "C" __global__ __aicore__ void acl_qsa_unpack_kv512_paged_kernel(
    GM_ADDR kv512_gm,
    GM_ADDR bt_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    int32_t Lkv,
    int32_t NB,
    int32_t BS,
    int32_t MB
) {
    constexpr int32_t TILE = 32;
    int32_t n_tiles = (Lkv + TILE - 1) / TILE;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (n_tiles + nblk - 1) / nblk;
    int32_t ts = bid * per;
    int32_t te = ts + per;
    if (te > n_tiles) te = n_tiles;
    if (ts >= te) return;

    GlobalTensor<bfloat16_t> g_kv, g_k, g_v;
    g_kv.SetGlobalBuffer((__gm__ bfloat16_t*)kv512_gm);
    g_k.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_gm);
    g_v.SetGlobalBuffer((__gm__ bfloat16_t*)v_out_gm);
    const __gm__ int32_t* bt_ptr = (const __gm__ int32_t*)bt_gm;

    TPipe pipe;
    // Ping-pong K/V buffers: 2 * 2 * (32 * 256 * 2B) = 64 KB in UB
    TBuf<TPosition::VECCALC> ub_k0, ub_k1, ub_v0, ub_v1;
    pipe.InitBuffer(ub_k0, TILE * 256 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_k1, TILE * 256 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_v0, TILE * 256 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_v1, TILE * 256 * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> lk[2] = {ub_k0.Get<bfloat16_t>(), ub_k1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lv[2] = {ub_v0.Get<bfloat16_t>(), ub_v1.Get<bfloat16_t>()};
    const event_t ev_mte2_mte3[2] = {EVENT_ID0, EVENT_ID1};
    const event_t ev_mte3_mte2[2] = {EVENT_ID2, EVENT_ID3};

    bool slot_used[2] = {false, false};
    int32_t slot_idx = 0;
    for (int32_t ti = ts; ti < te; ++ti) {
        int32_t tok = ti * TILE;
        int32_t rem = Lkv - tok;
        if (rem > TILE) rem = TILE;
        while (rem > 0) {
            int32_t lpage = tok / BS;
            int32_t poff = tok - lpage * BS;
            int32_t cnt = BS - poff;
            if (cnt > rem) cnt = rem;
            int32_t ppage = (lpage >= 0 && lpage < MB) ? bt_ptr[lpage] : -1;
            int32_t cur = slot_idx & 1;
            if (slot_used[cur]) {
                WaitFlag<HardEvent::MTE3_MTE2>(ev_mte3_mte2[cur]);
            }
            if (ppage >= 0 && ppage < NB) {
                int64_t base_off = ((int64_t)ppage * BS + poff) * 512;
                // 256 bf16 = 16 blocks of 32B; skip 512B (16 blocks) between rows!
                DataCopyParams dp{(uint16_t)cnt, (uint16_t)16, (uint16_t)16, (uint16_t)0};
                DataCopy(lk[cur], g_kv[base_off], dp);
                DataCopy(lv[cur], g_kv[base_off + 256], dp);
            } else {
                Duplicate<int16_t>(lk[cur].ReinterpretCast<int16_t>(), (int16_t)0, cnt * 256);
                Duplicate<int16_t>(lv[cur].ReinterpretCast<int16_t>(), (int16_t)0, cnt * 256);
                PipeBarrier<PIPE_ALL>();
            }
            SetFlag<HardEvent::MTE2_MTE3>(ev_mte2_mte3[cur]);
            WaitFlag<HardEvent::MTE2_MTE3>(ev_mte2_mte3[cur]);
            DataCopy(g_k[(int64_t)tok * 256], lk[cur], cnt * 256);
            DataCopy(g_v[(int64_t)tok * 256], lv[cur], cnt * 256);
            SetFlag<HardEvent::MTE3_MTE2>(ev_mte3_mte2[cur]);
            slot_used[cur] = true;
            ++slot_idx;
            tok += cnt;
            rem -= cnt;
        }
    }
    if (slot_used[0]) WaitFlag<HardEvent::MTE3_MTE2>(ev_mte3_mte2[0]);
    if (slot_used[1]) WaitFlag<HardEvent::MTE3_MTE2>(ev_mte3_mte2[1]);
    PipeBarrier<PIPE_ALL>();
}

extern "C" void acl_qsa_unpack_kv512_paged_launch(
    void* kv512, void* bt, void* k_out, void* v_out,
    int32_t Lkv, int32_t NB, int32_t BS, int32_t MB,
    uint32_t nblk, void* stream
) {
    acl_qsa_unpack_kv512_paged_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)kv512, (GM_ADDR)bt, (GM_ADDR)k_out, (GM_ADDR)v_out, Lkv, NB, BS, MB);
}

// 11. Zero-copy native [K, V]-512 KV cache scatter: [NB, BS, 1, 512] BF16
extern "C" __global__ __aicore__ void acl_qsa_scatter_kv512_kernel(
    GM_ADDR kv512_gm,
    GM_ADDR slots_gm,
    GM_ADDR k_gm,
    GM_ADDR v_gm,
    int32_t T,
    int32_t num_blocks,
    int32_t block_size
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gkv, gk, gv;
    GlobalTensor<int64_t> gs;
    gkv.SetGlobalBuffer((__gm__ bfloat16_t*)kv512_gm);
    gs.SetGlobalBuffer((__gm__ int64_t*)slots_gm);
    gk.SetGlobalBuffer((__gm__ bfloat16_t*)k_gm);
    gv.SetGlobalBuffer((__gm__ bfloat16_t*)v_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_k, ub_v;
    pipe.InitBuffer(ub_k, 256 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_v, 256 * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> lk = ub_k.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lv = ub_v.Get<bfloat16_t>();

    for (int32_t r = s; r < e; ++r) {
        int64_t slot = gs.GetValue(r);
        if (slot < 0) continue;
        int64_t blk = slot / (int64_t)block_size;
        int64_t off = slot % (int64_t)block_size;
        if (blk < 0 || blk >= (int64_t)num_blocks) continue;
        DataCopy(lk, gk[(int64_t)r * 256], 256);
        DataCopy(lv, gv[(int64_t)r * 256], 256);
        PipeBarrier<PIPE_ALL>();
        int64_t dst = (blk * (int64_t)block_size + off) * 512;
        DataCopy(gkv[dst], lk, 256);
        DataCopy(gkv[dst + 256], lv, 256);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_scatter_kv512_launch(
    void* kv512, void* slots, void* k, void* v,
    int32_t T, int32_t num_blocks, int32_t block_size,
    uint32_t nblk, void* stream
) {
    acl_qsa_scatter_kv512_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)kv512, (GM_ADDR)slots, (GM_ADDR)k, (GM_ADDR)v,
        T, num_blocks, block_size);
}

// 12. Dense blk513 generator for max_seq_len <= 2048 direct SFA: [B, 513] int32
extern "C" __global__ __aicore__ void acl_qsa_dense_blk513_kernel(
    GM_ADDR seqlens_gm,
    GM_ADDR out_gm,
    int32_t B,
    int32_t out_w,
    int32_t compress_ratio
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (B + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > B) e = B;
    if (s >= e) return;

    __gm__ int32_t* sl = (__gm__ int32_t*)seqlens_gm;
    GlobalTensor<int32_t> gout;
    gout.SetGlobalBuffer((__gm__ int32_t*)out_gm);

    int32_t ow_pad = ((out_w + 7) / 8) * 8;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_out;
    pipe.InitBuffer(ub_out, ow_pad * sizeof(int32_t));
    LocalTensor<int32_t> lout = ub_out.Get<int32_t>();
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(out_w * sizeof(int32_t)), 0, 0, 0};

    for (int32_t r = s; r < e; ++r) {
        int32_t sv = sl[r];
        int32_t nc = (sv > 0) ? ((sv + compress_ratio - 1) / compress_ratio) : 0;
        if (nc > out_w) nc = out_w;
        for (int32_t j = 0; j < nc; ++j) {
            lout.SetValue(j, j);
        }
        for (int32_t j = nc; j < out_w; ++j) {
            lout.SetValue(j, -1);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gout[(int64_t)r * out_w], lout, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_dense_blk513_launch(
    void* seqlens, void* out,
    int32_t B, int32_t out_w, int32_t compress_ratio,
    uint32_t nblk, void* stream
) {
    acl_qsa_dense_blk513_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)seqlens, (GM_ADDR)out, B, out_w, compress_ratio);
}

// 13. Fused 1-kernel QSA pre-indexer for decode (replaces 11 ops -> 1 op per QSA layer!)
// Handles Q GemmaRMSNorm + M-RoPE (skipped when need_q==0), raw_k + rope_pos ring scatter,
// and on group boundaries (cslot >= 0 && lpos >= 3) 4-token avg + K GemmaRMSNorm + M-RoPE + comp scatter!
extern "C" __global__ __aicore__ void acl_qsa_pre_indexer_decode_kernel(
    GM_ADDR qk_gm,
    GM_ADDR cs_gm,
    GM_ADDR pos_gm,
    GM_ADDR qw_gm,
    GM_ADDR kw_gm,
    GM_ADDR rk_cache_gm,
    GM_ADDR rp_cache_gm,
    GM_ADDR ck_cache_gm,
    GM_ADDR raw_bt_gm,
    GM_ADDR lpos_gm,
    GM_ADDR rslot_gm,
    GM_ADDR cslot_gm,
    GM_ADDR q_out_gm,
    int32_t B,
    int32_t H_idx,
    int32_t NB_r,
    int32_t NB_c,
    int32_t PS_c,
    int32_t cs_rows,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t interleaved,
    int32_t cs_is_bf16,
    int32_t has_rope_cache,
    int32_t need_q,
    float eps,
    int64_t st_rk_blk,
    int64_t st_rk_tok,
    int64_t st_rp_blk,
    int64_t st_rp_tok,
    int64_t st_ck_blk,
    int64_t st_ck_tok,
    int64_t st_bt_req,
    int64_t rp_in_rk_byte_off
) {
    constexpr int32_t D = 128;
    constexpr int32_t ROT = 64;
    constexpr int32_t HALF = 32;
    constexpr int32_t PS_r = 4;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (B + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > B) e = B;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gqk, gcs_bf, gqw, gkw, grkc, gckc, gqout;
    GlobalTensor<float> gcs;
    GlobalTensor<int64_t> gpos, glpos, grslot, gcslot;
    GlobalTensor<uint8_t> grpc_u8;
    gqk.SetGlobalBuffer((__gm__ bfloat16_t*)qk_gm);
    gcs.SetGlobalBuffer((__gm__ float*)cs_gm);
    gcs_bf.SetGlobalBuffer((__gm__ bfloat16_t*)cs_gm);
    gpos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    gqw.SetGlobalBuffer((__gm__ bfloat16_t*)qw_gm);
    gkw.SetGlobalBuffer((__gm__ bfloat16_t*)kw_gm);
    grkc.SetGlobalBuffer((__gm__ bfloat16_t*)rk_cache_gm);
    if (rp_in_rk_byte_off >= 0) {
        grpc_u8.SetGlobalBuffer((__gm__ uint8_t*)rk_cache_gm + rp_in_rk_byte_off);
    } else {
        grpc_u8.SetGlobalBuffer((__gm__ uint8_t*)rp_cache_gm);
    }
    gckc.SetGlobalBuffer((__gm__ bfloat16_t*)ck_cache_gm);
    glpos.SetGlobalBuffer((__gm__ int64_t*)lpos_gm);
    grslot.SetGlobalBuffer((__gm__ int64_t*)rslot_gm);
    gcslot.SetGlobalBuffer((__gm__ int64_t*)cslot_gm);
    gqout.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_gm);
    __gm__ int32_t* grbt = (__gm__ int32_t*)raw_bt_gm;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_bf, ub_rk, ub_zero, ub_qw, ub_kw, ub_xf, ub_acc, ub_sq, ub_work, ub_sum;
    TBuf<TPosition::VECCALC> ub_x1, ub_x2, ub_y1, ub_y2, ub_t1, ub_t2;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_csbf0, ub_csbf1, ub_csbf2, ub_cos, ub_sin, ub_fp;
    pipe.InitBuffer(ub_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_rk, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_zero, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_qw, D * sizeof(float));
    pipe.InitBuffer(ub_kw, D * sizeof(float));
    pipe.InitBuffer(ub_xf, D * sizeof(float));
    pipe.InitBuffer(ub_acc, D * sizeof(float));
    pipe.InitBuffer(ub_sq, D * sizeof(float));
    pipe.InitBuffer(ub_work, D * sizeof(float));
    pipe.InitBuffer(ub_sum, 32);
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
    pipe.InitBuffer(ub_fp, 32);

    LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lrk = ub_rk.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lzero = ub_zero.Get<bfloat16_t>();
    LocalTensor<float> lqw = ub_qw.Get<float>();
    LocalTensor<float> lkw = ub_kw.Get<float>();
    LocalTensor<float> lxf = ub_xf.Get<float>();
    LocalTensor<float> lacc = ub_acc.Get<float>();
    LocalTensor<float> lsq = ub_sq.Get<float>();
    LocalTensor<float> lwork = ub_work.Get<float>();
    LocalTensor<float> lsum = ub_sum.Get<float>();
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
    LocalTensor<int64_t> lfp = ub_fp.Get<int64_t>();

    DataCopyExtParams cp_bf128{(uint16_t)1, (uint32_t)(D * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, (bfloat16_t)0};
    DataCopyExtParams cp_i64_3{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};

    // Preload GemmaRMSNorm weights (1.0 + w) and zero buffer once per core
    Duplicate<float>(lxf, 0.0f, D);
    PipeBarrier<PIPE_V>();
    Cast(lzero, lxf, RoundMode::CAST_RINT, D);
    PipeBarrier<PIPE_ALL>();
    if (need_q) {
        DataCopy(lbf, gqw[0], D);
        PipeBarrier<PIPE_ALL>();
        Cast(lqw, lbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Adds(lqw, lqw, 1.0f, D);
        PipeBarrier<PIPE_ALL>();
    }
    DataCopy(lbf, gkw[0], D);
    PipeBarrier<PIPE_ALL>();
    Cast(lkw, lbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Adds(lkw, lkw, 1.0f, D);
    PipeBarrier<PIPE_ALL>();

    #define JT_LOAD_CS(P0, P1, P2, USE3D) do { \
        int64_t _maxp = (int64_t)cs_rows - 1; \
        if (_maxp < 0) _maxp = 0; \
        int64_t _p0 = (P0) < 0 ? 0 : ((P0) > _maxp ? _maxp : (P0)); \
        int64_t _p1 = (P1) < 0 ? 0 : ((P1) > _maxp ? _maxp : (P1)); \
        int64_t _p2 = (P2) < 0 ? 0 : ((P2) > _maxp ? _maxp : (P2)); \
        if (!(USE3D) || (_p0 == _p1 && _p0 == _p2)) { \
            if (cs_is_bf16) { \
                DataCopy(lcsbf0, gcs_bf[_p0 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
                Cast(lcs0, lcsbf0, RoundMode::CAST_NONE, ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } else { \
                DataCopy(lcs0, gcs[_p0 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } \
            DataCopy(lcos, lcs0[0], HALF); \
            DataCopy(lsin, lcs0[HALF], HALF); \
            PipeBarrier<PIPE_ALL>(); \
        } else { \
            if (cs_is_bf16) { \
                DataCopy(lcsbf0, gcs_bf[_p0 * ROT], ROT); \
                DataCopy(lcsbf1, gcs_bf[_p1 * ROT], ROT); \
                DataCopy(lcsbf2, gcs_bf[_p2 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
                Cast(lcs0, lcsbf0, RoundMode::CAST_NONE, ROT); \
                Cast(lcs1, lcsbf1, RoundMode::CAST_NONE, ROT); \
                Cast(lcs2, lcsbf2, RoundMode::CAST_NONE, ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } else { \
                DataCopy(lcs0, gcs[_p0 * ROT], ROT); \
                DataCopy(lcs1, gcs[_p1 * ROT], ROT); \
                DataCopy(lcs2, gcs[_p2 * ROT], ROT); \
                PipeBarrier<PIPE_ALL>(); \
            } \
            for (int _i = 0; _i < HALF; ++_i) { \
                int _ax = 0; \
                if (interleaved) { \
                    if (_i % 3 == 1 && _i < 3 * S1) _ax = 1; \
                    else if (_i % 3 == 2 && _i < 3 * S2) _ax = 2; \
                } else { \
                    int _s0 = HALF - S1 - S2; \
                    if (_i >= _s0 + S1) _ax = 2; \
                    else if (_i >= _s0) _ax = 1; \
                } \
                float _cv = (_ax == 0) ? lcs0.GetValue(_i) : ((_ax == 1) ? lcs1.GetValue(_i) : lcs2.GetValue(_i)); \
                float _sv = (_ax == 0) ? lcs0.GetValue(HALF + _i) : ((_ax == 1) ? lcs1.GetValue(HALF + _i) : lcs2.GetValue(HALF + _i)); \
                lcos.SetValue(_i, _cv); \
                lsin.SetValue(_i, _sv); \
            } \
            PipeBarrier<PIPE_ALL>(); \
        } \
    } while (0)

    #define JT_NORM_ROPE(VEC_F, W_F, OUT_BF) do { \
        Mul(lsq, (VEC_F), (VEC_F), D); \
        PipeBarrier<PIPE_V>(); \
        ReduceSum<float>(lsum, lsq, lwork, D); \
        PipeBarrier<PIPE_V>(); \
        Muls(lsum, lsum, 1.0f / (float)D, 8); \
        PipeBarrier<PIPE_V>(); \
        Adds(lsum, lsum, eps, 8); \
        PipeBarrier<PIPE_V>(); \
        Sqrt(lsum, lsum, 8); \
        PipeBarrier<PIPE_ALL>(); \
        float _inv_rms = 1.0f / lsum.GetValue(0); \
        Muls((VEC_F), (VEC_F), _inv_rms, D); \
        PipeBarrier<PIPE_V>(); \
        Mul((VEC_F), (VEC_F), (W_F), D); \
        PipeBarrier<PIPE_V>(); \
        Cast((OUT_BF), (VEC_F), RoundMode::CAST_RINT, D); \
        PipeBarrier<PIPE_V>(); \
        Cast(lx1, (OUT_BF)[0], RoundMode::CAST_NONE, HALF); \
        Cast(lx2, (OUT_BF)[HALF], RoundMode::CAST_NONE, HALF); \
        PipeBarrier<PIPE_V>(); \
        Mul(ly1, lx1, lcos, HALF); \
        Mul(lt1, lx2, lsin, HALF); \
        Mul(ly2, lx2, lcos, HALF); \
        Mul(lt2, lx1, lsin, HALF); \
        PipeBarrier<PIPE_V>(); \
        Sub(ly1, ly1, lt1, HALF); \
        Add(ly2, ly2, lt2, HALF); \
        PipeBarrier<PIPE_V>(); \
        Cast((OUT_BF)[0], ly1, RoundMode::CAST_RINT, HALF); \
        Cast((OUT_BF)[HALF], ly2, RoundMode::CAST_RINT, HALF); \
        PipeBarrier<PIPE_ALL>(); \
    } while (0)

    int64_t qk_stride = (int64_t)(H_idx + 1) * D;
    for (int32_t t = s; t < e; ++t) {
        int64_t rslot = grslot.GetValue(t);
        if (rslot < 0) {
            if (need_q) {
                for (int32_t h = 0; h < H_idx; ++h) {
                    DataCopy(gqout[((int64_t)t * H_idx + h) * D], lzero, D);
                }
                PipeBarrier<PIPE_ALL>();
            }
            continue;
        }
        int64_t p0, p1, p2;
        if (pos_ndim == 1) {
            p0 = gpos.GetValue(t);
            p1 = p0;
            p2 = p0;
        } else {
            p0 = gpos.GetValue(t);
            p1 = gpos.GetValue((int64_t)B + t);
            p2 = gpos.GetValue((int64_t)2 * B + t);
        }

        // 1. Q GemmaRMSNorm + M-RoPE (only when need_q != 0!)
        if (need_q) {
            JT_LOAD_CS(p0, p1, p2, pos_ndim == 2);
            for (int32_t h = 0; h < H_idx; ++h) {
                DataCopy(lbf, gqk[(int64_t)t * qk_stride + (int64_t)h * D], D);
                PipeBarrier<PIPE_ALL>();
                Cast(lxf, lbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                JT_NORM_ROPE(lxf, lqw, lbf);
                DataCopy(gqout[((int64_t)t * H_idx + h) * D], lbf, D);
                PipeBarrier<PIPE_ALL>();
            }
        }

        // 2. Load current raw K
        DataCopy(lrk, gqk[(int64_t)t * qk_stride + (int64_t)H_idx * D], D);
        PipeBarrier<PIPE_ALL>();

        // 3. Compress 4-token group if at group boundary (cslot >= 0 && lpos >= 3)
        int64_t cslot = gcslot.GetValue(t);
        int64_t lp = glpos.GetValue(t);
        if (cslot >= 0 && lp >= 3) {
            int64_t cblk = cslot / (int64_t)PS_c;
            int64_t coff = cslot % (int64_t)PS_c;
            int32_t sblk = grbt[(int64_t)t * st_bt_req];
            if (sblk >= 0 && sblk < NB_r && cblk >= 0 && cblk < NB_c) {
                Cast(lacc, lrk, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                for (int32_t d_back = 3; d_back >= 1; --d_back) {
                    int64_t slot_j = (lp - d_back) % PS_r;
                    DataCopyPad(lbf, grkc[(int64_t)sblk * st_rk_blk + slot_j * st_rk_tok], cp_bf128, pad_bf);
                    PipeBarrier<PIPE_ALL>();
                    Cast(lxf, lbf, RoundMode::CAST_NONE, D);
                    PipeBarrier<PIPE_V>();
                    Add(lacc, lacc, lxf, D);
                    PipeBarrier<PIPE_ALL>();
                }
                Muls(lacc, lacc, 0.25f, D);
                PipeBarrier<PIPE_V>();
                // Match unfused BF16 pooled rounding before K norm
                Cast(lbf, lacc, RoundMode::CAST_RINT, D);
                PipeBarrier<PIPE_V>();
                Cast(lacc, lbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();

                int64_t fp0, fp1, fp2;
                if (has_rope_cache) {
                    int64_t fslot = (lp - 3) % PS_r;
                    int64_t rp_b = ((int64_t)sblk * st_rp_blk + fslot * st_rp_tok) * (int64_t)sizeof(int64_t);
                    DataCopyPad(lfp.ReinterpretCast<uint8_t>(), grpc_u8[rp_b], cp_i64_3, pad_u8);
                    PipeBarrier<PIPE_ALL>();
                    fp0 = lfp.GetValue(0);
                    fp1 = lfp.GetValue(1);
                    fp2 = lfp.GetValue(2);
                } else {
                    fp0 = lp - 3;
                    fp1 = fp0;
                    fp2 = fp0;
                }
                JT_LOAD_CS(fp0, fp1, fp2, (S1 > 0 || S2 > 0) && (has_rope_cache || pos_ndim == 2));
                JT_NORM_ROPE(lacc, lkw, lbf);
                DataCopy(gckc[cblk * st_ck_blk + coff * st_ck_tok], lbf, D);
                PipeBarrier<PIPE_ALL>();
            }
        }

        // 4. Store raw K and RoPE position into ring buffer
        int64_t rblk = rslot / (int64_t)PS_r;
        int64_t roff = rslot % (int64_t)PS_r;
        if (rblk >= 0 && rblk < (int64_t)NB_r) {
            DataCopyPad(grkc[rblk * st_rk_blk + roff * st_rk_tok], lrk, cp_bf128);
            if (has_rope_cache) {
                lfp.SetValue(0, p0);
                lfp.SetValue(1, p1);
                lfp.SetValue(2, p2);
                PipeBarrier<PIPE_ALL>();
                int64_t rp_b = (rblk * st_rp_blk + roff * st_rp_tok) * (int64_t)sizeof(int64_t);
                DataCopyPad(grpc_u8[rp_b], lfp.ReinterpretCast<uint8_t>(), cp_i64_3);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    #undef JT_LOAD_CS
    #undef JT_NORM_ROPE
}

extern "C" void acl_qsa_pre_indexer_decode_launch(
    void* qk, void* cs, void* pos, void* qw, void* kw,
    void* rk_cache, void* rp_cache, void* ck_cache,
    void* raw_bt, void* lpos, void* rslot, void* cslot, void* q_out,
    int32_t B, int32_t H_idx, int32_t NB_r, int32_t NB_c, int32_t PS_c, int32_t cs_rows,
    int32_t pos_ndim, int32_t S1, int32_t S2, int32_t interleaved,
    int32_t cs_is_bf16, int32_t has_rope_cache, int32_t need_q, float eps,
    int64_t st_rk_blk, int64_t st_rk_tok, int64_t st_rp_blk, int64_t st_rp_tok,
    int64_t st_ck_blk, int64_t st_ck_tok, int64_t st_bt_req, int64_t rp_in_rk_byte_off,
    uint32_t nblk, void* stream
) {
    acl_qsa_pre_indexer_decode_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)qk, (GM_ADDR)cs, (GM_ADDR)pos, (GM_ADDR)qw, (GM_ADDR)kw,
        (GM_ADDR)rk_cache, (GM_ADDR)rp_cache, (GM_ADDR)ck_cache,
        (GM_ADDR)raw_bt, (GM_ADDR)lpos, (GM_ADDR)rslot, (GM_ADDR)cslot, (GM_ADDR)q_out,
        B, H_idx, NB_r, NB_c, PS_c, cs_rows, pos_ndim, S1, S2, interleaved,
        cs_is_bf16, has_rope_cache, need_q, eps,
        st_rk_blk, st_rk_tok, st_rp_blk, st_rp_tok, st_ck_blk, st_ck_tok, st_bt_req,
        rp_in_rk_byte_off);
}

// 14a. Fused Prefill/Mixed QSA update_and_compress Phase 1:
// Pool 4-token groups (both in-step & cross-step from raw ring cache) -> GemmaRMSNorm -> M-RoPE -> scatter comp_key_cache.
// Replaces ~15 separate Python/Jittor ops per layer with ONE 40-AIV AscendC launch!
extern "C" __global__ __aicore__ void acl_qsa_prefill_uac_comp_kernel(
    GM_ADDR qk_gm,
    GM_ADDR cs_gm,
    GM_ADDR pos_gm,
    GM_ADDR kw_gm,
    GM_ADDR rk_cache_gm,
    GM_ADDR rp_cache_gm,
    GM_ADDR ck_cache_gm,
    GM_ADDR raw_bt_gm,
    GM_ADDR t2r_gm,
    GM_ADDR qsl_gm,
    GM_ADDR lpos_gm,
    GM_ADDR cslot_gm,
    int32_t T,
    int32_t row_stride,
    int32_t k_col_off,
    int32_t num_reqs,
    int32_t NB_r,
    int32_t NB_c,
    int32_t PS_c,
    int32_t cs_rows,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t interleaved,
    int32_t cs_is_bf16,
    int32_t has_rope_cache,
    float eps,
    int64_t st_rk_blk,
    int64_t st_rk_tok,
    int64_t st_rp_blk,
    int64_t st_rp_tok,
    int64_t st_ck_blk,
    int64_t st_ck_tok,
    int64_t st_bt_req,
    int64_t rp_in_rk_byte_off
) {
    constexpr int D = 128;
    constexpr int ROT = 64;
    constexpr int HALF = 32;
    constexpr int PS_r = 4;

    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gqk, gkw, grkc, gckc, gcs_bf;
    GlobalTensor<float> gcs;
    GlobalTensor<int64_t> gpos, glpos, gcslot;
    GlobalTensor<uint8_t> grpc_u8;
    gqk.SetGlobalBuffer((__gm__ bfloat16_t*)qk_gm);
    gcs.SetGlobalBuffer((__gm__ float*)cs_gm);
    gcs_bf.SetGlobalBuffer((__gm__ bfloat16_t*)cs_gm);
    gpos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    gkw.SetGlobalBuffer((__gm__ bfloat16_t*)kw_gm);
    grkc.SetGlobalBuffer((__gm__ bfloat16_t*)rk_cache_gm);
    if (has_rope_cache) {
        if (rp_in_rk_byte_off >= 0) {
            grpc_u8.SetGlobalBuffer((__gm__ uint8_t*)rk_cache_gm + rp_in_rk_byte_off);
        } else {
            grpc_u8.SetGlobalBuffer((__gm__ uint8_t*)rp_cache_gm);
        }
    }
    gckc.SetGlobalBuffer((__gm__ bfloat16_t*)ck_cache_gm);
    glpos.SetGlobalBuffer((__gm__ int64_t*)lpos_gm);
    gcslot.SetGlobalBuffer((__gm__ int64_t*)cslot_gm);
    const __gm__ int32_t* grbt = (const __gm__ int32_t*)raw_bt_gm;
    const __gm__ int32_t* gt2r = (const __gm__ int32_t*)t2r_gm;
    const __gm__ int32_t* gqsl = (const __gm__ int32_t*)qsl_gm;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_k4, ub_bf, ub_xf, ub_acc, ub_sq, ub_kw, ub_sum, ub_work;
    TBuf<TPosition::VECCALC> ub_x1, ub_x2, ub_y1, ub_y2, ub_t1, ub_t2;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_csbf0, ub_csbf1, ub_csbf2, ub_cos, ub_sin, ub_fp;
    pipe.InitBuffer(ub_k4, 4 * D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_xf, D * sizeof(float));
    pipe.InitBuffer(ub_acc, D * sizeof(float));
    pipe.InitBuffer(ub_sq, D * sizeof(float));
    pipe.InitBuffer(ub_kw, D * sizeof(float));
    pipe.InitBuffer(ub_sum, 64 * sizeof(float));
    pipe.InitBuffer(ub_work, D * sizeof(float));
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
    pipe.InitBuffer(ub_fp, 32);

    LocalTensor<bfloat16_t> lk4 = ub_k4.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
    LocalTensor<float> lxf = ub_xf.Get<float>();
    LocalTensor<float> lacc = ub_acc.Get<float>();
    LocalTensor<float> lsq = ub_sq.Get<float>();
    LocalTensor<float> lkw = ub_kw.Get<float>();
    LocalTensor<float> lsum = ub_sum.Get<float>();
    LocalTensor<float> lwork = ub_work.Get<float>();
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
    LocalTensor<int64_t> lfp = ub_fp.Get<int64_t>();

    DataCopyExtParams cp_bf128{(uint16_t)1, (uint32_t)(D * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, (bfloat16_t)0};
    DataCopyExtParams cp_i64_3{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};

    // Preload K GemmaRMSNorm weight (1 + w) once per core
    DataCopy(lbf, gkw[0], D);
    PipeBarrier<PIPE_ALL>();
    Cast(lkw, lbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Adds(lkw, lkw, 1.0f, D);
    PipeBarrier<PIPE_ALL>();

    bool use_2d_k4 = (row_stride > D && (row_stride % 16 == 0) && ((row_stride - D) / 16) <= 65535);
    DataCopyParams cp_2d_k4{
        (uint16_t)4, (uint16_t)8,
        (uint16_t)(use_2d_k4 ? ((row_stride - D) / 16) : 0),
        (uint16_t)0
    };

    for (int32_t t = s; t < e; ++t) {
        int64_t cslot = gcslot.GetValue(t);
        if (cslot < 0) continue;
        int64_t lp = glpos.GetValue(t);
        if (lp < 3) continue;
        int64_t cblk = cslot / (int64_t)PS_c;
        int64_t coff = cslot % (int64_t)PS_c;
        if (cblk < 0 || cblk >= (int64_t)NB_c) continue;
        int32_t req = gt2r[t];
        if (req < 0 || req >= num_reqs) continue;
        int32_t qstart = gqsl[req];
        if (qstart < 0 || qstart > t) continue;

        bool in_step = (
            t - 3 >= qstart
            && gt2r[t - 3] == req
            && glpos.GetValue(t - 3) == lp - 3
            && glpos.GetValue(t - 2) == lp - 2
            && glpos.GetValue(t - 1) == lp - 1
        );
        int64_t fp0, fp1, fp2;
        if (in_step) {
            int64_t base_k = (int64_t)(t - 3) * row_stride + k_col_off;
            if (row_stride == D && k_col_off == 0) {
                DataCopy(lk4, gqk[base_k], 4 * D);
            } else if (use_2d_k4) {
                DataCopy(lk4, gqk[base_k], cp_2d_k4);
            } else {
                for (int32_t o = 0; o < 4; ++o) {
                    DataCopy(lk4[o * D], gqk[(int64_t)(t - 3 + o) * row_stride + k_col_off], D);
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (has_rope_cache) {
                int32_t t0 = t - 3;
                fp0 = gpos.GetValue(t0);
                if (pos_ndim == 1) {
                    fp1 = fp0;
                    fp2 = fp0;
                } else {
                    fp1 = gpos.GetValue((int64_t)T + t0);
                    fp2 = gpos.GetValue((int64_t)2 * T + t0);
                }
            } else {
                fp0 = lp - 3;
                fp1 = fp0;
                fp2 = fp0;
            }
        } else {
            int32_t sblk = grbt[(int64_t)req * st_bt_req];
            if (sblk < 0 || sblk >= NB_r) continue;
            for (int32_t o = 0; o < 4; ++o) {
                int32_t src_t = t - 3 + o;
                if (src_t >= qstart && gt2r[src_t] == req && glpos.GetValue(src_t) == lp - 3 + o) {
                    DataCopy(lk4[o * D], gqk[(int64_t)src_t * row_stride + k_col_off], D);
                } else {
                    int64_t slot_j = (lp - 3 + o) % PS_r;
                    DataCopyPad(lk4[o * D], grkc[(int64_t)sblk * st_rk_blk + slot_j * st_rk_tok], cp_bf128, pad_bf);
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (has_rope_cache) {
                int64_t fslot = (lp - 3) % PS_r;
                int64_t rp_b = ((int64_t)sblk * st_rp_blk + fslot * st_rp_tok) * (int64_t)sizeof(int64_t);
                DataCopyPad(lfp.ReinterpretCast<uint8_t>(), grpc_u8[rp_b], cp_i64_3, pad_u8);
                PipeBarrier<PIPE_ALL>();
                fp0 = lfp.GetValue(0);
                fp1 = lfp.GetValue(1);
                fp2 = lfp.GetValue(2);
            } else {
                fp0 = lp - 3;
                fp1 = fp0;
                fp2 = fp0;
            }
        }

        // Exact FP32 4-token mean + BF16 rounding (matches k_span.float().mean(1).to(bf16))
        Cast(lacc, lk4[0], RoundMode::CAST_NONE, D);
        Cast(lxf, lk4[D], RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Add(lacc, lacc, lxf, D);
        Cast(lxf, lk4[2 * D], RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Add(lacc, lacc, lxf, D);
        Cast(lxf, lk4[3 * D], RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Add(lacc, lacc, lxf, D);
        PipeBarrier<PIPE_V>();
        Muls(lacc, lacc, 0.25f, D);
        PipeBarrier<PIPE_V>();
        Cast(lbf, lacc, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(lacc, lbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        // Load cos/sin with fast p0==p1==p2 path
        int64_t maxp = (int64_t)cs_rows - 1;
        if (maxp < 0) maxp = 0;
        int64_t p0 = fp0 < 0 ? 0 : (fp0 > maxp ? maxp : fp0);
        int64_t p1 = fp1 < 0 ? 0 : (fp1 > maxp ? maxp : fp1);
        int64_t p2 = fp2 < 0 ? 0 : (fp2 > maxp ? maxp : fp2);
        bool use3d = (S1 > 0 || S2 > 0) && (has_rope_cache || pos_ndim == 2);
        if (!use3d || (p0 == p1 && p0 == p2)) {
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
            for (int _i = 0; _i < HALF; ++_i) {
                int _ax = 0;
                if (interleaved) {
                    if (_i % 3 == 1 && _i < 3 * S1) _ax = 1;
                    else if (_i % 3 == 2 && _i < 3 * S2) _ax = 2;
                } else {
                    int _s0 = HALF - S1 - S2;
                    if (_i >= _s0 + S1) _ax = 2;
                    else if (_i >= _s0) _ax = 1;
                }
                float _cv = (_ax == 0) ? lcs0.GetValue(_i) : ((_ax == 1) ? lcs1.GetValue(_i) : lcs2.GetValue(_i));
                float _sv = (_ax == 0) ? lcs0.GetValue(HALF + _i) : ((_ax == 1) ? lcs1.GetValue(HALF + _i) : lcs2.GetValue(HALF + _i));
                lcos.SetValue(_i, _cv);
                lsin.SetValue(_i, _sv);
            }
            PipeBarrier<PIPE_ALL>();
        }

        // GemmaRMSNorm + NeoX RoPE -> comp_key_cache
        Mul(lsq, lacc, lacc, D);
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(lsum, lsq, lwork, D);
        PipeBarrier<PIPE_V>();
        Muls(lsum, lsum, 1.0f / (float)D, 8);
        PipeBarrier<PIPE_V>();
        Adds(lsum, lsum, eps, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(lsum, lsum, 8);
        PipeBarrier<PIPE_ALL>();
        float inv_rms = 1.0f / lsum.GetValue(0);
        Muls(lacc, lacc, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(lacc, lacc, lkw, D);
        PipeBarrier<PIPE_V>();
        Cast(lbf, lacc, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(lx1, lbf[0], RoundMode::CAST_NONE, HALF);
        Cast(lx2, lbf[HALF], RoundMode::CAST_NONE, HALF);
        PipeBarrier<PIPE_V>();
        Mul(ly1, lx1, lcos, HALF);
        Mul(lt1, lx2, lsin, HALF);
        Mul(ly2, lx2, lcos, HALF);
        Mul(lt2, lx1, lsin, HALF);
        PipeBarrier<PIPE_V>();
        Sub(ly1, ly1, lt1, HALF);
        Add(ly2, ly2, lt2, HALF);
        PipeBarrier<PIPE_V>();
        Cast(lbf[0], ly1, RoundMode::CAST_RINT, HALF);
        Cast(lbf[HALF], ly2, RoundMode::CAST_RINT, HALF);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gckc[cblk * st_ck_blk + coff * st_ck_tok], lbf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_prefill_uac_comp_launch(
    void* qk, void* cs, void* pos, void* kw,
    void* rk_cache, void* rp_cache, void* ck_cache,
    void* raw_bt, void* t2r, void* qsl, void* lpos, void* cslot,
    int32_t T, int32_t row_stride, int32_t k_col_off, int32_t num_reqs,
    int32_t NB_r, int32_t NB_c, int32_t PS_c, int32_t cs_rows,
    int32_t pos_ndim, int32_t S1, int32_t S2, int32_t interleaved,
    int32_t cs_is_bf16, int32_t has_rope_cache, float eps,
    int64_t st_rk_blk, int64_t st_rk_tok, int64_t st_rp_blk, int64_t st_rp_tok,
    int64_t st_ck_blk, int64_t st_ck_tok, int64_t st_bt_req, int64_t rp_in_rk_byte_off,
    uint32_t nblk, void* stream
) {
    acl_qsa_prefill_uac_comp_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)qk, (GM_ADDR)cs, (GM_ADDR)pos, (GM_ADDR)kw,
        (GM_ADDR)rk_cache, (GM_ADDR)rp_cache, (GM_ADDR)ck_cache,
        (GM_ADDR)raw_bt, (GM_ADDR)t2r, (GM_ADDR)qsl, (GM_ADDR)lpos, (GM_ADDR)cslot,
        T, row_stride, k_col_off, num_reqs, NB_r, NB_c, PS_c, cs_rows,
        pos_ndim, S1, S2, interleaved, cs_is_bf16, has_rope_cache, eps,
        st_rk_blk, st_rk_tok, st_rp_blk, st_rp_tok, st_ck_blk, st_ck_tok, st_bt_req,
        rp_in_rk_byte_off);
}

// 14b. Fused Prefill/Mixed QSA update_and_compress Phase 2:
// Scatter request tail raw keys + RoPE positions (where raw_slots[t] >= 0) into ring buffer.
// Runs on same ACL stream strictly after Phase 1 so cross-step reads never race with tail writes.
extern "C" __global__ __aicore__ void acl_qsa_prefill_uac_tail_kernel(
    GM_ADDR qk_gm,
    GM_ADDR pos_gm,
    GM_ADDR rk_cache_gm,
    GM_ADDR rp_cache_gm,
    GM_ADDR rslot_gm,
    int32_t T,
    int32_t row_stride,
    int32_t k_col_off,
    int32_t NB_r,
    int32_t pos_ndim,
    int32_t has_rope_cache,
    int64_t st_rk_blk,
    int64_t st_rk_tok,
    int64_t st_rp_blk,
    int64_t st_rp_tok,
    int64_t rp_in_rk_byte_off
) {
    constexpr int D = 128;
    constexpr int PS_r = 4;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gqk, grkc;
    GlobalTensor<int64_t> gpos, grslot;
    GlobalTensor<uint8_t> grpc_u8;
    gqk.SetGlobalBuffer((__gm__ bfloat16_t*)qk_gm);
    gpos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    grkc.SetGlobalBuffer((__gm__ bfloat16_t*)rk_cache_gm);
    if (has_rope_cache) {
        if (rp_in_rk_byte_off >= 0) {
            grpc_u8.SetGlobalBuffer((__gm__ uint8_t*)rk_cache_gm + rp_in_rk_byte_off);
        } else {
            grpc_u8.SetGlobalBuffer((__gm__ uint8_t*)rp_cache_gm);
        }
    }
    grslot.SetGlobalBuffer((__gm__ int64_t*)rslot_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_rk, ub_fp;
    pipe.InitBuffer(ub_rk, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_fp, 32);
    LocalTensor<bfloat16_t> lrk = ub_rk.Get<bfloat16_t>();
    LocalTensor<int64_t> lfp = ub_fp.Get<int64_t>();
    DataCopyExtParams cp_bf128{(uint16_t)1, (uint32_t)(D * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyExtParams cp_i64_3{(uint16_t)1, (uint32_t)(3 * sizeof(int64_t)), 0, 0, 0};

    for (int32_t t = s; t < e; ++t) {
        int64_t rslot = grslot.GetValue(t);
        if (rslot < 0) continue;
        int64_t rblk = rslot / (int64_t)PS_r;
        int64_t roff = rslot % (int64_t)PS_r;
        if (rblk < 0 || rblk >= (int64_t)NB_r) continue;
        DataCopy(lrk, gqk[(int64_t)t * row_stride + k_col_off], D);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(grkc[rblk * st_rk_blk + roff * st_rk_tok], lrk, cp_bf128);
        if (has_rope_cache) {
            int64_t p0 = gpos.GetValue(t);
            int64_t p1 = (pos_ndim == 1) ? p0 : gpos.GetValue((int64_t)T + t);
            int64_t p2 = (pos_ndim == 1) ? p0 : gpos.GetValue((int64_t)2 * T + t);
            lfp.SetValue(0, p0);
            lfp.SetValue(1, p1);
            lfp.SetValue(2, p2);
            PipeBarrier<PIPE_ALL>();
            int64_t rp_b = (rblk * st_rp_blk + roff * st_rp_tok) * (int64_t)sizeof(int64_t);
            DataCopyPad(grpc_u8[rp_b], lfp.ReinterpretCast<uint8_t>(), cp_i64_3);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_prefill_uac_tail_launch(
    void* qk, void* pos, void* rk_cache, void* rp_cache, void* rslot,
    int32_t T, int32_t row_stride, int32_t k_col_off, int32_t NB_r,
    int32_t pos_ndim, int32_t has_rope_cache,
    int64_t st_rk_blk, int64_t st_rk_tok, int64_t st_rp_blk, int64_t st_rp_tok,
    int64_t rp_in_rk_byte_off, uint32_t nblk, void* stream
) {
    acl_qsa_prefill_uac_tail_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)qk, (GM_ADDR)pos, (GM_ADDR)rk_cache, (GM_ADDR)rp_cache, (GM_ADDR)rslot,
        T, row_stride, k_col_off, NB_r, pos_ndim, has_rope_cache,
        st_rk_blk, st_rk_tok, st_rp_blk, st_rp_tok, rp_in_rk_byte_off);
}

// 15. Fused Q GemmaRMSNorm + M-RoPE + optional sparse LightningIndexer gather.
// When use_map != 0, reads only sparse token indices q_map[0..M_out-1] directly into
// LightningIndexer's strided query layout, skipping dense prefix tokens & q_perm completely!
extern "C" __global__ __aicore__ void acl_qsa_qnorm_rope_gather_r64_kernel(
    GM_ADDR qk_gm,
    GM_ADDR cs_gm,
    GM_ADDR pos_gm,
    GM_ADDR qw_gm,
    GM_ADDR qmap_gm,
    GM_ADDR qout_gm,
    int32_t T,
    int32_t M_out,
    int32_t H_idx,
    int32_t qk_stride,
    int32_t cs_rows,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t interleaved,
    int32_t cs_is_bf16,
    int32_t use_map,
    float eps
) {
    constexpr int D = 128;
    constexpr int ROT = 64;
    constexpr int HALF = 32;
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (M_out + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > M_out) e = M_out;
    if (s >= e) return;

    GlobalTensor<bfloat16_t> gqk, gqw, gqout, gcs_bf;
    GlobalTensor<float> gcs;
    GlobalTensor<int64_t> gpos;
    gqk.SetGlobalBuffer((__gm__ bfloat16_t*)qk_gm);
    gcs.SetGlobalBuffer((__gm__ float*)cs_gm);
    gcs_bf.SetGlobalBuffer((__gm__ bfloat16_t*)cs_gm);
    gpos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    gqw.SetGlobalBuffer((__gm__ bfloat16_t*)qw_gm);
    gqout.SetGlobalBuffer((__gm__ bfloat16_t*)qout_gm);
    const __gm__ int32_t* gmap = (const __gm__ int32_t*)qmap_gm;

    int32_t h_elems = H_idx * D;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_qall, ub_bf, ub_xf, ub_sq, ub_qw, ub_sum, ub_work, ub_zero;
    TBuf<TPosition::VECCALC> ub_x1, ub_x2, ub_y1, ub_y2, ub_t1, ub_t2;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_csbf0, ub_csbf1, ub_csbf2, ub_cos, ub_sin;
    pipe.InitBuffer(ub_qall, h_elems * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_xf, D * sizeof(float));
    pipe.InitBuffer(ub_sq, D * sizeof(float));
    pipe.InitBuffer(ub_qw, D * sizeof(float));
    pipe.InitBuffer(ub_sum, 64 * sizeof(float));
    pipe.InitBuffer(ub_work, D * sizeof(float));
    pipe.InitBuffer(ub_zero, h_elems * sizeof(bfloat16_t));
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

    LocalTensor<bfloat16_t> lqall = ub_qall.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> lbf = ub_bf.Get<bfloat16_t>();
    LocalTensor<float> lxf = ub_xf.Get<float>();
    LocalTensor<float> lsq = ub_sq.Get<float>();
    LocalTensor<float> lqw = ub_qw.Get<float>();
    LocalTensor<float> lsum = ub_sum.Get<float>();
    LocalTensor<float> lwork = ub_work.Get<float>();
    LocalTensor<bfloat16_t> lzero = ub_zero.Get<bfloat16_t>();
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

    Duplicate<int16_t>(lzero.ReinterpretCast<int16_t>(), (int16_t)0, h_elems);
    DataCopy(lbf, gqw[0], D);
    PipeBarrier<PIPE_ALL>();
    Cast(lqw, lbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Adds(lqw, lqw, 1.0f, D);
    PipeBarrier<PIPE_ALL>();

    int64_t maxp = (int64_t)cs_rows - 1;
    if (maxp < 0) maxp = 0;

    for (int32_t out_i = s; out_i < e; ++out_i) {
        int32_t t = use_map ? gmap[out_i] : out_i;
        if (t < 0 || t >= T) {
            DataCopy(gqout[(int64_t)out_i * h_elems], lzero, h_elems);
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        int64_t p0 = gpos.GetValue(t);
        int64_t p1 = (pos_ndim == 1) ? p0 : gpos.GetValue((int64_t)T + t);
        int64_t p2 = (pos_ndim == 1) ? p0 : gpos.GetValue((int64_t)2 * T + t);
        p0 = p0 < 0 ? 0 : (p0 > maxp ? maxp : p0);
        p1 = p1 < 0 ? 0 : (p1 > maxp ? maxp : p1);
        p2 = p2 < 0 ? 0 : (p2 > maxp ? maxp : p2);

        if (pos_ndim == 1 || (S1 == 0 && S2 == 0) || (p0 == p1 && p0 == p2)) {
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
            for (int _i = 0; _i < HALF; ++_i) {
                int _ax = 0;
                if (interleaved) {
                    if (_i % 3 == 1 && _i < 3 * S1) _ax = 1;
                    else if (_i % 3 == 2 && _i < 3 * S2) _ax = 2;
                } else {
                    int _s0 = HALF - S1 - S2;
                    if (_i >= _s0 + S1) _ax = 2;
                    else if (_i >= _s0) _ax = 1;
                }
                float _cv = (_ax == 0) ? lcs0.GetValue(_i) : ((_ax == 1) ? lcs1.GetValue(_i) : lcs2.GetValue(_i));
                float _sv = (_ax == 0) ? lcs0.GetValue(HALF + _i) : ((_ax == 1) ? lcs1.GetValue(HALF + _i) : lcs2.GetValue(HALF + _i));
                lcos.SetValue(_i, _cv);
                lsin.SetValue(_i, _sv);
            }
            PipeBarrier<PIPE_ALL>();
        }

        // Burst load all H_idx heads for token t in 1 MTE2 transaction
        DataCopy(lqall, gqk[(int64_t)t * qk_stride], h_elems);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < H_idx; ++h) {
            int32_t ho = h * D;
            Cast(lxf, lqall[ho], RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Mul(lsq, lxf, lxf, D);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(lsum, lsq, lwork, D);
            PipeBarrier<PIPE_V>();
            Muls(lsum, lsum, 1.0f / (float)D, 8);
            PipeBarrier<PIPE_V>();
            Adds(lsum, lsum, eps, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(lsum, lsum, 8);
            PipeBarrier<PIPE_ALL>();
            float inv_rms = 1.0f / lsum.GetValue(0);
            Muls(lxf, lxf, inv_rms, D);
            PipeBarrier<PIPE_V>();
            Mul(lxf, lxf, lqw, D);
            PipeBarrier<PIPE_V>();
            Cast(lqall[ho], lxf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(lx1, lqall[ho], RoundMode::CAST_NONE, HALF);
            Cast(lx2, lqall[ho + HALF], RoundMode::CAST_NONE, HALF);
            PipeBarrier<PIPE_V>();
            Mul(ly1, lx1, lcos, HALF);
            Mul(lt1, lx2, lsin, HALF);
            Mul(ly2, lx2, lcos, HALF);
            Mul(lt2, lx1, lsin, HALF);
            PipeBarrier<PIPE_V>();
            Sub(ly1, ly1, lt1, HALF);
            Add(ly2, ly2, lt2, HALF);
            PipeBarrier<PIPE_V>();
            Cast(lqall[ho], ly1, RoundMode::CAST_RINT, HALF);
            Cast(lqall[ho + HALF], ly2, RoundMode::CAST_RINT, HALF);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gqout[(int64_t)out_i * h_elems], lqall, h_elems);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_qnorm_rope_gather_r64_launch(
    void* qk, void* cs, void* pos, void* qw, void* qmap, void* qout,
    int32_t T, int32_t M_out, int32_t H_idx, int32_t qk_stride, int32_t cs_rows,
    int32_t pos_ndim, int32_t S1, int32_t S2, int32_t interleaved,
    int32_t cs_is_bf16, int32_t use_map, float eps,
    uint32_t nblk, void* stream
) {
    acl_qsa_qnorm_rope_gather_r64_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)qk, (GM_ADDR)cs, (GM_ADDR)pos, (GM_ADDR)qw, (GM_ADDR)qmap, (GM_ADDR)qout,
        T, M_out, H_idx, qk_stride, cs_rows, pos_ndim, S1, S2, interleaved,
        cs_is_bf16, use_map, eps);
}

// 16. Fused LightningIndexer output un-permute + dense prefix fill + make_blk513 in ONE pass!
// Eliminates oi.transpose(), jt.full(-1), jt.concat(), and separate make_blk513 pass completely.
extern "C" __global__ __aicore__ void acl_qsa_oi_to_blk513_kernel(
    GM_ADDR oi_gm,
    GM_ADDR src_map_gm,
    GM_ADDR logpos_gm,
    GM_ADDR seqlens_gm,
    GM_ADDR tok2req_gm,
    GM_ADDR out_blk_gm,
    int32_t T,
    int32_t M_oi,
    int32_t num_reqs,
    int32_t block_topk,
    int32_t compress_ratio
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t per = (T + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > T) e = T;
    if (s >= e) return;

    GlobalTensor<int32_t> goi, gout;
    goi.SetGlobalBuffer((__gm__ int32_t*)oi_gm);
    gout.SetGlobalBuffer((__gm__ int32_t*)out_blk_gm);
    const __gm__ int32_t* smap = (const __gm__ int32_t*)src_map_gm;
    const __gm__ int32_t* lpos = (const __gm__ int32_t*)logpos_gm;
    const __gm__ int32_t* slen = (const __gm__ int32_t*)seqlens_gm;
    const __gm__ int32_t* t2r = (const __gm__ int32_t*)tok2req_gm;

    int32_t out_w = block_topk + 1;
    int32_t in_pad = ((block_topk + 7) / 8) * 8;
    int32_t ow_pad = ((out_w + 7) / 8) * 8;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_in, ub_out, ub_iota, ub_f, ub_work, ub_neg, ub_min, ub_max;
    pipe.InitBuffer(ub_in, in_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_out, ow_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_iota, ow_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_f, in_pad * sizeof(float));
    pipe.InitBuffer(ub_work, in_pad * sizeof(float));
    pipe.InitBuffer(ub_neg, ow_pad * sizeof(int32_t));
    pipe.InitBuffer(ub_min, 64 * sizeof(float));
    pipe.InitBuffer(ub_max, 64 * sizeof(float));
    LocalTensor<int32_t> lin = ub_in.Get<int32_t>();
    LocalTensor<int32_t> lout = ub_out.Get<int32_t>();
    LocalTensor<int32_t> liota = ub_iota.Get<int32_t>();
    LocalTensor<float> lf = ub_f.Get<float>();
    LocalTensor<float> lwork = ub_work.Get<float>();
    LocalTensor<int32_t> lneg = ub_neg.Get<int32_t>();
    LocalTensor<float> lmin = ub_min.Get<float>();
    LocalTensor<float> lmax = ub_max.Get<float>();

    for (int32_t j = 0; j < out_w; ++j) {
        liota.SetValue(j, j);
    }
    Duplicate<int32_t>(lneg, -1, ow_pad);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams cp_in{(uint16_t)1, (uint32_t)(block_topk * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, -1};
    DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(out_w * sizeof(int32_t)), 0, 0, 0};

    for (int32_t r = s; r < e; ++r) {
        int32_t req = t2r[r];
        int32_t qpos = lpos[r];
        int32_t sl = (req >= 0 && req < num_reqs) ? slen[req] : 0;
        int32_t max_tok = (qpos + 1 < sl) ? (qpos + 1) : sl;
        if (max_tok < 0) max_tok = 0;
        int32_t vis = max_tok / compress_ratio;
        int32_t has_tail = (max_tok > vis * compress_ratio) ? 1 : 0;
        int32_t tail = has_tail ? vis : -1;

        if (vis <= block_topk) {
            int32_t nvalid = vis + has_tail;
            if (nvalid > out_w) nvalid = out_w;
            if (nvalid > 0) {
                int32_t nv_pad = ((nvalid + 7) / 8) * 8;
                Adds(lout, liota, 0, nv_pad);
                PipeBarrier<PIPE_ALL>();
            }
            if (nvalid < out_w) {
                int32_t nv_up = ((nvalid + 7) / 8) * 8;
                if (nv_up > out_w) nv_up = out_w;
                for (int32_t j = nvalid; j < nv_up; ++j) {
                    lout.SetValue(j, -1);
                }
                PipeBarrier<PIPE_ALL>();
                if (nv_up < ow_pad) {
                    Duplicate<int32_t>(lout[nv_up], -1, ow_pad - nv_up);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        } else {
            int32_t src = smap[r];
            if (src < 0 || src >= M_oi) {
                Duplicate<int32_t>(lout, -1, ow_pad);
                PipeBarrier<PIPE_ALL>();
                if (has_tail) {
                    lout.SetValue(0, vis);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                if (block_topk % 8 == 0) {
                    DataCopy(lin, goi[(int64_t)src * block_topk], block_topk);
                } else {
                    DataCopyPad(lin, goi[(int64_t)src * block_topk], cp_in, pad_in);
                }
                PipeBarrier<PIPE_ALL>();
                Cast(lf, lin, RoundMode::CAST_NONE, block_topk);
                PipeBarrier<PIPE_V>();
                ReduceMin<float>(lmin, lf, lwork, block_topk, false);
                PipeBarrier<PIPE_V>();
                ReduceMax<float>(lmax, lf, lwork, block_topk, false);
                PipeBarrier<PIPE_ALL>();
                float bmin = lmin.GetValue(0);
                float bmax = lmax.GetValue(0);
                if (bmin >= 0.0f && bmax < (float)vis) {
                    Adds(lout, lin, 0, in_pad);
                    PipeBarrier<PIPE_ALL>();
                    lout.SetValue(block_topk, tail);
                } else {
                    int32_t w = 0;
                    for (int32_t j = 0; j < block_topk; ++j) {
                        int32_t b = lin.GetValue(j);
                        if (b >= 0 && b < vis) {
                            lout.SetValue(w++, b);
                        }
                    }
                    if (has_tail && w < out_w) {
                        lout.SetValue(w++, vis);
                    }
                    while (w < out_w) {
                        lout.SetValue(w++, -1);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        DataCopyPad(gout[(int64_t)r * out_w], lout, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_qsa_oi_to_blk513_launch(
    void* oi, void* src_map, void* logpos, void* seqlens, void* tok2req, void* out_blk,
    int32_t T, int32_t M_oi, int32_t num_reqs, int32_t block_topk, int32_t compress_ratio,
    uint32_t nblk, void* stream
) {
    acl_qsa_oi_to_blk513_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)oi, (GM_ADDR)src_map, (GM_ADDR)logpos, (GM_ADDR)seqlens, (GM_ADDR)tok2req, (GM_ADDR)out_blk,
        T, M_oi, num_reqs, block_topk, compress_ratio);
}
"""

_HOST_HEADER = (r"""
#include <climits>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"

namespace jittor { namespace {
using RopeFn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using StoreBfFn = void (*)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int64_t, int64_t, int64_t, int64_t, uint32_t, void*);
using StoreI64Fn = void (*)(void*, void*, void*, int32_t, int32_t, int32_t, int64_t, int64_t, int64_t, int64_t, uint32_t, void*);
using CompressFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
                            int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                            int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, void*);
using ExpandFn = void (*)(void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using GatherKvFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*,
                            int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using BuildMetaFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*,
                             int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                             int32_t, int64_t, int64_t, int32_t, uint32_t, void*);
using ScoreReduceFn = void (*)(void*, void*, void*, int32_t, int32_t, int32_t, uint32_t, void*);
using MakeBlk513Fn = void (*)(void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using PackKv512Fn = void (*)(void*, void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using UnpackKv512Fn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using Blk513MaskFn = void (*)(void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
using ScatterKv512Fn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, uint32_t, void*);
using DenseBlk513Fn = void (*)(void*, void*, int32_t, int32_t, int32_t, uint32_t, void*);
using PreIdxDecodeFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*,
                                void*, void*, void*, void*, void*,
                                int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float,
                                int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                uint32_t, void*);
using PrefillUacCompFn = void (*)(void*, void*, void*, void*, void*, void*, void*,
                                  void*, void*, void*, void*, void*,
                                  int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                  int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float,
                                  int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  uint32_t, void*);
using PrefillUacTailFn = void (*)(void*, void*, void*, void*, void*,
                                  int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                  int64_t, int64_t, int64_t, int64_t, int64_t,
                                  uint32_t, void*);
using QNormRopeGatherFn = void (*)(void*, void*, void*, void*, void*, void*,
                                   int32_t, int32_t, int32_t, int32_t, int32_t,
                                   int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float,
                                   uint32_t, void*);
using OiToBlk513Fn = void (*)(void*, void*, void*, void*, void*, void*,
                              int32_t, int32_t, int32_t, int32_t, int32_t,
                              uint32_t, void*);

static const string& jt_qsa_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static RopeFn jt_qsa_rope_fn() {
    static RopeFn fn = reinterpret_cast<RopeFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_rope_r64_launch"));
    return fn;
}
static StoreBfFn jt_qsa_store_bf_fn() {
    static StoreBfFn fn = reinterpret_cast<StoreBfFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_store_bf16_launch"));
    return fn;
}
static StoreI64Fn jt_qsa_store_i64_fn() {
    static StoreI64Fn fn = reinterpret_cast<StoreI64Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_store_i64_launch"));
    return fn;
}
static CompressFn jt_qsa_compress_fn() {
    static CompressFn fn = reinterpret_cast<CompressFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_compress_groups_launch"));
    return fn;
}
static ExpandFn jt_qsa_expand_fn() {
    static ExpandFn fn = reinterpret_cast<ExpandFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_expand_indices_launch"));
    return fn;
}
static GatherKvFn jt_qsa_gather_kv_fn() {
    static GatherKvFn fn = reinterpret_cast<GatherKvFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_gather_kv_launch"));
    return fn;
}
static BuildMetaFn jt_qsa_build_meta_fn() {
    static BuildMetaFn fn = reinterpret_cast<BuildMetaFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_build_metadata_launch"));
    return fn;
}
static ScoreReduceFn jt_qsa_score_reduce_fn() {
    static ScoreReduceFn fn = reinterpret_cast<ScoreReduceFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_score_reduce_mask_launch"));
    return fn;
}
static MakeBlk513Fn jt_qsa_make_blk513_fn() {
    static MakeBlk513Fn fn = reinterpret_cast<MakeBlk513Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_make_blk513_launch"));
    return fn;
}
static PackKv512Fn jt_qsa_pack_kv512_fn() {
    static PackKv512Fn fn = reinterpret_cast<PackKv512Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_pack_kv512_paged_launch"));
    return fn;
}
static UnpackKv512Fn jt_qsa_unpack_kv512_fn() {
    static UnpackKv512Fn fn = reinterpret_cast<UnpackKv512Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_unpack_kv512_paged_launch"));
    return fn;
}
static Blk513MaskFn jt_qsa_blk513_to_mask_fn() {
    static Blk513MaskFn fn = reinterpret_cast<Blk513MaskFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_blk513_to_mask_launch"));
    return fn;
}
static ScatterKv512Fn jt_qsa_scatter_kv512_fn() {
    static ScatterKv512Fn fn = reinterpret_cast<ScatterKv512Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_scatter_kv512_launch"));
    return fn;
}
static DenseBlk513Fn jt_qsa_dense_blk513_fn() {
    static DenseBlk513Fn fn = reinterpret_cast<DenseBlk513Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_dense_blk513_launch"));
    return fn;
}
static PreIdxDecodeFn jt_qsa_pre_idx_decode_fn() {
    static PreIdxDecodeFn fn = reinterpret_cast<PreIdxDecodeFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_pre_indexer_decode_launch"));
    return fn;
}
static PrefillUacCompFn jt_qsa_prefill_uac_comp_fn() {
    static PrefillUacCompFn fn = reinterpret_cast<PrefillUacCompFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_prefill_uac_comp_launch"));
    return fn;
}
static PrefillUacTailFn jt_qsa_prefill_uac_tail_fn() {
    static PrefillUacTailFn fn = reinterpret_cast<PrefillUacTailFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_prefill_uac_tail_launch"));
    return fn;
}
static QNormRopeGatherFn jt_qsa_qnorm_rope_gather_fn() {
    static QNormRopeGatherFn fn = reinterpret_cast<QNormRopeGatherFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_qnorm_rope_gather_r64_launch"));
    return fn;
}
static OiToBlk513Fn jt_qsa_oi_to_blk513_fn() {
    static OiToBlk513Fn fn = reinterpret_cast<OiToBlk513Fn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_qsa_v20", jt_qsa_src(), "acl_qsa_oi_to_blk513_launch"));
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
_QSA_CACHE_BACKING = {}


def _is_contiguous_tensor(t) -> bool:
    if hasattr(t, "is_contiguous"):
        return bool(t.is_contiguous())
    return bool(t._storage_is_contiguous())


def _register_qsa_cache_backing(view_tensor, backing_tensor, byte_off: int) -> bool:
    if view_tensor is None or backing_tensor is None:
        return False
    if not _is_contiguous_tensor(backing_tensor):
        return False
    # Verify pointer aliasing ONCE at bind/registration time (outside capture_step),
    # never calling data_ptr() inside graph capture (which triggers Jittor's opaque barrier).
    if int(backing_tensor.data_ptr()) + int(byte_off) != int(view_tensor.data_ptr()):
        return False
    if len(_QSA_CACHE_BACKING) > 512:
        _QSA_CACHE_BACKING.clear()
    _QSA_CACHE_BACKING[id(view_tensor)] = (
        view_tensor,
        backing_tensor,
        int(byte_off),
        tuple(int(s) for s in view_tensor.shape),
        tuple(int(s) for s in view_tensor.stride()),
    )
    return True


def _resolve_qsa_contiguous_backing(cache):
    """Return (contiguous_backing_tensor, byte_off) or (None, 0) without calling data_ptr()."""
    if _is_contiguous_tensor(cache):
        return cache, 0
    entry = _QSA_CACHE_BACKING.get(id(cache))
    if entry is None:
        return None, 0
    view_ref, backing, byte_off, shp, std = entry
    if (
        view_ref is cache
        and _is_contiguous_tensor(backing)
        and tuple(int(s) for s in cache.shape) == shp
        and tuple(int(s) for s in cache.stride()) == std
    ):
        return backing, byte_off
    return None, 0


def _as_jt(t):
    return t._var if hasattr(t, "_var") else t


def _contig(v: jt.Var) -> jt.Var:
    return v if v._storage_is_contiguous() else v.contiguous()


def acl_qsa_rope_r64(x, cos_sin_f32, positions, mrope_section=(11, 11, 10), mrope_interleaved=True):
    xv = _contig(_as_jt(x))
    if xv.ndim != 3 or str(xv.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(f"acl_qsa_rope_r64 requires 3D bfloat16 tensor, got {xv.shape} {xv.dtype}")
    T, H, D = int(xv.shape[0]), int(xv.shape[1]), int(xv.shape[2])
    if H <= 0 or D < 64 or (D % 16) != 0:
        raise ValueError(f"acl_qsa_rope_r64 requires H>0 and D>=64 divisible by 16, got shape={(T, H, D)}")
    csv_raw = _as_jt(cos_sin_f32)
    if csv_raw.ndim != 2 or int(csv_raw.shape[0]) <= 0 or int(csv_raw.shape[1]) != 64:
        raise ValueError(f"acl_qsa_rope_r64 requires non-empty [*, 64] cos_sin_cache, got {csv_raw.shape}")
    cs_dt = str(csv_raw.dtype).removeprefix("torch.")
    if cs_dt == "bfloat16":
        csv = _contig(csv_raw)
        cs_is_bf16 = 1
    elif cs_dt == "float32":
        csv = _contig(csv_raw)
        cs_is_bf16 = 0
    else:
        csv = _contig(csv_raw.float32())
        cs_is_bf16 = 0
    pv = _as_jt(positions)
    if pv.ndim == 1:
        if int(pv.shape[0]) < T:
            raise ValueError(f"acl_qsa_rope_r64 positions too short: {pv.shape} < {T}")
        if int(pv.shape[0]) != T:
            pv = pv[:T]
    elif pv.ndim == 2 and int(pv.shape[0]) == 3:
        if int(pv.shape[1]) < T:
            raise ValueError(f"acl_qsa_rope_r64 2D positions too short: {pv.shape} < {T}")
        if int(pv.shape[1]) != T:
            pv = pv[:, :T]
    else:
        raise ValueError(f"acl_qsa_rope_r64 unsupported positions shape: {pv.shape}")
    if str(pv.dtype).removeprefix("torch.") != "int64":
        pv = pv.int64()
    pv = _contig(pv)
    if T == 0:
        return x
    pos_ndim = int(pv.ndim)
    s1 = int(mrope_section[1]) if mrope_section else 0
    s2 = int(mrope_section[2]) if mrope_section else 0
    inter = 1 if mrope_interleaved else 0
    key = ("rope_v2", H, D, pos_ndim, s1, s2, inter, cs_is_bf16)
    src = _SRC_CACHE.get(key)
    if src is None:
        nblk_expr = "jt_qsa_nblk(T)" if (D == 128 and 1 <= H <= 8) else f"jt_qsa_nblk(T * {H})"
        src = f"""
            auto fn = jt_qsa_rope_fn();
            CHECK(fn != nullptr) << "acl_qsa_rope_r64 compile failed";
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t cs_rows = static_cast<int32_t>(in1->shape[0]);
            fn(in0_p, in1_p, in2_p, out0_p, T, {H}, {D}, cs_rows, {pos_ndim}, {s1}, {s2}, {inter}, {cs_is_bf16},
               {nblk_expr}, acl_current_stream());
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
    num_blocks = int(cache.shape[0])
    page_size = int(cache.shape[1])
    width = int(cache.shape[3])
    backing, byte_off = _resolve_qsa_contiguous_backing(cache)
    _cache_dt_s = str(_as_jt(cache).dtype)
    is_i64 = ("int64" in _cache_dt_s)
    is_bf16 = ("bfloat16" in _cache_dt_s)
    if backing is None or not (is_i64 or is_bf16):
        # Unknown non-contiguous view or unsupported dtype: jt.code would compact inputs
        # into a temp copy or mismatch element width. Fall back to safe PyTorch scatter.
        slots_cpu = [int(v) for v in slot_mapping[:T].tolist()]
        rows_cast = rows[:T].to(dtype=cache.dtype)
        for idx_i, sl in enumerate(slots_cpu):
            if sl < 0:
                continue
            blk = sl // page_size
            tok = sl % page_size
            if 0 <= blk < num_blocks:
                cache[blk, tok, 0].copy_(rows_cast[idx_i])
        return
    cv = _as_jt(backing)
    sv = _as_jt(slot_mapping)
    if str(sv.dtype) != "int64":
        sv = sv.int64()
    sv = _contig(sv)
    rv = _contig(_as_jt(rows))
    st_c_blk = int(cache.stride(0))
    st_c_tok = int(cache.stride(1))
    st_r_row = width
    nb_dyn = (int(cv.shape[0]) == num_blocks)
    nb_expr = "static_cast<int32_t>(in0->shape[0])" if nb_dyn else str(num_blocks)
    key = ("store", is_i64, -1 if nb_dyn else num_blocks, page_size, width, st_c_blk, st_c_tok, st_r_row, byte_off)
    src = _SRC_CACHE.get(key)
    if src is None:
        if is_i64:
            src = f"""
                auto fn = jt_qsa_store_i64_fn();
                CHECK(fn != nullptr);
                int32_t T = static_cast<int32_t>(in2->shape[0]);
                int32_t num_blocks = {nb_expr};
                fn(in0_p, in1_p, in2_p, T, num_blocks, {page_size},
                   {st_c_blk}LL, {st_c_tok}LL, {st_r_row}LL, {byte_off}LL,
                   jt_qsa_nblk(T), acl_current_stream());
                acl_ascendc_maybe_sync();
            """
        else:
            src = f"""
                auto fn = jt_qsa_store_bf_fn();
                CHECK(fn != nullptr);
                int32_t T = static_cast<int32_t>(in2->shape[0]);
                int32_t num_blocks = {nb_expr};
                fn(in0_p, in1_p, in2_p, T, num_blocks, {page_size}, {width},
                   {st_c_blk}LL, {st_c_tok}LL, {st_r_row}LL, {byte_off}LL,
                   jt_qsa_nblk(T), acl_current_stream());
                acl_ascendc_maybe_sync();
            """
        _SRC_CACHE[key] = src
    from .triton_attn import _record_captured_side_effect
    dummy = jt.code([(1,)], ["int32"], [cv, sv, rv], cuda_header=_HOST_HEADER, cuda_src=src, backend="acl")[0]
    if _record_captured_side_effect(dummy):
        _CACHE_DEP_TOKENS[id(cache)] = dummy
        _CACHE_DEP_TOKENS[id(backing)] = dummy
    else:
        _CACHE_DEP_TOKENS.pop(id(cache), None)
        _CACHE_DEP_TOKENS.pop(id(backing), None)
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
    num_sb = int(compressor_state_cache.shape[0])
    ring_size = int(compressor_state_cache.shape[1])
    sc_backing, sc_byte_off = _resolve_qsa_contiguous_backing(compressor_state_cache)
    if sc_backing is not None:
        sc = _as_jt(sc_backing)
        st_sc_blk = int(compressor_state_cache.stride(0))
        st_sc_tok = int(compressor_state_cache.stride(1))
    else:
        sc_copy = compressor_state_cache.contiguous()
        sc = _as_jt(sc_copy)
        sc_byte_off = 0
        st_sc_blk = int(sc_copy.stride(0))
        st_sc_tok = int(sc_copy.stride(1))
    load_rope = 1 if rope_cache is not None else 0
    if rope_cache is not None:
        rc_backing, rc_byte_off = _resolve_qsa_contiguous_backing(rope_cache)
        if rc_backing is not None:
            rc = _as_jt(rc_backing)
            st_rc_blk = int(rope_cache.stride(0))
            st_rc_tok = int(rope_cache.stride(1))
        else:
            rc_copy = rope_cache.contiguous()
            rc = _as_jt(rc_copy)
            rc_byte_off = 0
            st_rc_blk = int(rc_copy.stride(0))
            st_rc_tok = int(rc_copy.stride(1))
    else:
        rc_backing = None
        rc = rp
        rc_byte_off = 0
        st_rc_blk = 0
        st_rc_tok = 0
    bt = _contig(_as_jt(compressor_state_block_table).int32())
    t2r = _contig(_as_jt(token_to_req).int32())
    qsl = _contig(_as_jt(query_start_loc).int32())
    lpos = _contig(_as_jt(logical_positions).int32())
    csl = _contig(_as_jt(compressed_slots).int64())
    st_bt_req = int(compressor_state_block_table.shape[1])

    nsb_dyn = (int(sc.shape[0]) == num_sb)
    nsb_expr = "static_cast<int32_t>(in2->shape[0])" if nsb_dyn else str(num_sb)
    key = (
        "comp", -1 if nsb_dyn else num_sb, ring_size, compress_ratio, D, load_rope,
        st_sc_blk, st_sc_tok, st_rc_blk, st_rc_tok, sc_byte_off, rc_byte_off,
    )
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_compress_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in5->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in4->shape[0]);
            int32_t num_sb = {nsb_expr};
            int64_t st_bt_req = static_cast<int64_t>(in4->shape[1]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in8_p, out0_p, out1_p,
               T, num_sb, num_reqs, {ring_size}, {int(compress_ratio)}, {D}, {load_rope},
               {st_sc_blk}LL, {st_sc_tok}LL, {st_rc_blk}LL, {st_rc_tok}LL, st_bt_req,
               {sc_byte_off}LL, {rc_byte_off}LL,
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    c_inputs = [rk, rp, sc, rc, bt, t2r, qsl, lpos, csl]
    dep_sc = _CACHE_DEP_TOKENS.get(id(compressor_state_cache))
    if dep_sc is None and sc_backing is not None:
        dep_sc = _CACHE_DEP_TOKENS.get(id(sc_backing))
    if dep_sc is not None:
        c_inputs.append(dep_sc)
    dep_rc = _CACHE_DEP_TOKENS.get(id(rope_cache)) if rope_cache is not None else None
    if dep_rc is None and rc_backing is not None:
        dep_rc = _CACHE_DEP_TOKENS.get(id(rc_backing))
    if dep_rc is not None and dep_rc is not dep_sc:
        c_inputs.append(dep_rc)
    pooled, first_pos = jt.code(
        [(T, 1, D), (T, 3)], ["bfloat16", "int64"],
        c_inputs,
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )
    return torch.Tensor(pooled), torch.Tensor(first_pos)


_QSA_DEC_CONST_CACHE: dict[tuple, jt.Var] = {}


def _get_qsa_ones_bf16(T: int, H: int) -> jt.Var:
    dev_id = int(getattr(getattr(jt, "flags", None), "cuda_device", 0) or 0)
    k = ("ones_buf", dev_id, H)
    buf = _QSA_DEC_CONST_CACHE.get(k)
    need = int(T)
    if buf is None or int(buf.shape[0]) < need:
        in_cap = getattr(getattr(jt, "flags", None), "keep_graph", 0) != 0
        alloc_n = need if in_cap else max(need, 8192)
        buf = jt.ones((alloc_n, H), dtype="bfloat16")
        if isinstance(buf, jt.Var) and not in_cap:
            buf = buf.stop_grad()
            jt.sync([buf], False)
            if len(_QSA_DEC_CONST_CACHE) > 64:
                _QSA_DEC_CONST_CACHE.clear()
            _QSA_DEC_CONST_CACHE[k] = buf
    return buf if int(buf.shape[0]) == need else buf[:need]


def _get_qsa_arange1_i32(B: int) -> jt.Var:
    dev_id = int(getattr(getattr(jt, "flags", None), "cuda_device", 0) or 0)
    k = ("arange1", dev_id, B)
    v = _QSA_DEC_CONST_CACHE.get(k)
    if v is not None:
        return v
    v = jt.arange(1, B + 1, dtype="int32")
    if isinstance(v, jt.Var) and getattr(getattr(jt, "flags", None), "keep_graph", 0) == 0:
        v = v.stop_grad()
        jt.sync([v])
        if len(_QSA_DEC_CONST_CACHE) > 64:
            _QSA_DEC_CONST_CACHE.clear()
        _QSA_DEC_CONST_CACHE[k] = v
    return v


def acl_qsa_lightning_indexer_decode(q_bf16: jt.Var, k_cache_bf16: jt.Var, block_table_i32: jt.Var, seq_lens_comp_i32: jt.Var, block_topk: int, dep_tok: jt.Var | None = None) -> jt.Var:
    """CANN 8.5+ hardware aclnnLightningIndexer for decode via Jittor core."""
    from jittor.kernels import acl_lightning_indexer
    T, H = int(q_bf16.shape[0]), int(q_bf16.shape[1])
    B = int(block_table_i32.shape[0])
    w_ones = _get_qsa_ones_bf16(T, H)
    aq = _get_qsa_arange1_i32(B)
    oi = acl_lightning_indexer(
        sparse_count=int(block_topk),
        sparse_mode=3,
        layout_query="TND",
        layout_key="PA_BSND",
    )(
        _contig(q_bf16),
        _contig(k_cache_bf16),
        w_ones,
        aq,
        _contig(seq_lens_comp_i32.int32()),
        block_table=_contig(block_table_i32.int32()),
        dep_token=dep_tok,
    )
    return oi.reshape(T, int(block_topk))


def _qsa_group_runs_np(t2r_np, T: int, B: int, label: str = "acl_qsa_select_paged_tokens"):
    """Vectorized NumPy run-length grouping of token_to_req[:T] with bounds validation."""
    import numpy as _np
    if T <= 0:
        return []
    t2r_flat = _np.asarray(t2r_np, dtype=_np.int64).reshape(-1)
    if int(t2r_flat.size) < T:
        raise ValueError(f"{label}: token_to_req length {int(t2r_flat.size)} < T={T}")
    t2r_1d = t2r_flat[:T]
    if int(t2r_1d.min()) < -1 or int(t2r_1d.max()) >= B:
        bad = int(_np.flatnonzero((t2r_1d < -1) | (t2r_1d >= B))[0])
        raise ValueError(f"{label}: token_to_req[{bad}]={int(t2r_1d[bad])} out of bounds for B={B}")
    chg = _np.flatnonzero(t2r_1d[1:] != t2r_1d[:-1]) + 1
    n_runs = int(chg.size) + 1
    starts = _np.empty(n_runs, dtype=_np.int64)
    ends = _np.empty(n_runs, dtype=_np.int64)
    starts[0] = 0
    if chg.size:
        starts[1:] = chg
        ends[:-1] = chg
    ends[-1] = T
    return list(zip(t2r_1d[starts].tolist(), starts.tolist(), ends.tolist()))


def acl_qsa_lightning_indexer_batched(
    items,
    k_cache_bf16: jt.Var,
    pt: jt.Var,
    pt_np,
    block_topk: int,
    compress_ratio: int = 4,
    dep_tok: jt.Var | None = None,
):
    """Execute sparse decodes and contiguous sparse prefill runs in ONE aclnnLightningIndexer call.

    Each prefill run of length ``M = cr * k + rem`` is split into ``cr``
    zero-stride transposed buckets of length ``k`` plus ``rem`` 1-token buckets,
    eliminating strided ``q[r::cr]`` slices and ``inv_perm`` gathers completely.
    """
    import numpy as _np
    cr = int(compress_ratio)
    btk = int(block_topk)
    q_chunks = []
    aq_list = []
    ak_list = []
    b_reqs = []
    out_specs = []
    aq_acc = 0
    out_off = 0
    H = None
    D = None

    for item in items:
        kind = item[0]
        q_slice = item[1]
        req_id = int(item[2])
        if H is None:
            H = int(q_slice.shape[1])
            D = int(q_slice.shape[2])
        if kind == "dec":
            ak_val = int(item[3])
            q_chunks.append(q_slice)
            aq_acc += 1
            aq_list.append(aq_acc)
            ak_list.append(ak_val)
            b_reqs.append(req_id)
            out_specs.append(("dec", out_off, 1, 0))
            out_off += 1
        else:
            vis_sp = item[3]
            M = int(q_slice.shape[0])
            k = M // cr
            rem = M - k * cr
            if k > 0:
                q_main = q_slice[: k * cr].reshape((k, cr, H, D)).transpose(0, 1).reshape((k * cr, H, D))
                q_chunks.append(q_main)
                for r in range(cr):
                    aq_acc += k
                    aq_list.append(aq_acc)
                    ak_list.append(int(vis_sp[r + cr * (k - 1)]))
                    b_reqs.append(req_id)
            if rem > 0:
                q_chunks.append(q_slice[k * cr : M])
                for j in range(k * cr, M):
                    aq_acc += 1
                    aq_list.append(aq_acc)
                    ak_list.append(int(vis_sp[j]))
                    b_reqs.append(req_id)
            out_specs.append(("pf", out_off, k, rem))
            out_off += M

    total_q = out_off
    if total_q == 0:
        return [
            jt.empty((0, btk), dtype="int32") if item[0] == "dec" else []
            for item in items
        ]
    from jittor.kernels import acl_lightning_indexer
    q_all = q_chunks[0].contiguous() if len(q_chunks) == 1 else jt.concat(q_chunks, dim=0).contiguous()
    w_ones = _get_qsa_ones_bf16(total_q, H)
    aq_j = jt.array(_np.asarray(aq_list, dtype=_np.int32))
    ak_j = jt.array(_np.asarray(ak_list, dtype=_np.int32))
    if pt_np is not None:
        pt_all = jt.array(_np.ascontiguousarray(pt_np[b_reqs], dtype=_np.int32))
    else:
        pt_all = pt[jt.array(_np.asarray(b_reqs, dtype=_np.int32))].contiguous()

    oi = acl_lightning_indexer(
        sparse_count=btk,
        sparse_mode=3,
        layout_query="TND",
        layout_key="PA_BSND",
    )(
        q_all,
        _contig(k_cache_bf16),
        w_ones,
        aq_j,
        ak_j,
        block_table=pt_all,
        dep_token=dep_tok,
    ).reshape((total_q, btk))

    results = []
    for kind, pos, k, rem in out_specs:
        if kind == "dec":
            results.append([oi[pos : pos + 1]])
        else:
            parts = []
            if k > 0:
                parts.append(
                    oi[pos : pos + k * cr].reshape((cr, k, btk)).transpose(0, 1).reshape((k * cr, btk))
                )
            if rem > 0:
                parts.append(oi[pos + k * cr : pos + k * cr + rem])
            results.append(parts)
    return results


def acl_qsa_lightning_indexer_prefill_strided(
    q_sp: jt.Var,
    k_cache_bf16: jt.Var,
    pt_row: jt.Var,
    vis_sp,
    block_topk: int,
    compress_ratio: int = 4,
    dep_tok: jt.Var | None = None,
) -> jt.Var:
    """Exact CANN 8.5+ hardware aclnnLightningIndexer for a single contiguous prefill slice."""
    if int(q_sp.shape[0]) == 0:
        return jt.empty((0, int(block_topk)), dtype="int32")
    pt_1 = pt_row.reshape((1, int(pt_row.shape[-1])))
    parts = acl_qsa_lightning_indexer_batched(
        [("pf", q_sp, 0, vis_sp)],
        k_cache_bf16,
        pt_1,
        None,
        block_topk,
        compress_ratio=compress_ratio,
        dep_tok=dep_tok,
    )[0]
    if not parts:
        return jt.empty((0, int(block_topk)), dtype="int32")
    return parts[0].contiguous() if len(parts) == 1 else jt.concat(parts, dim=0).contiguous()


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


_SFA_ZERO_CACHE = {}
_SFA_BT_ID_CACHE = {}


def _get_sfa_zero(kind: str, shape: tuple[int, ...]) -> jt.Var:
    dev = int(jt.flags.cuda_device) if hasattr(jt.flags, "cuda_device") else 0
    key = (dev, kind, shape[1:])
    buf = _SFA_ZERO_CACHE.get(key)
    need_n = int(shape[0])
    if buf is None or int(buf.shape[0]) < need_n:
        in_cap = getattr(getattr(jt, "flags", None), "keep_graph", 0) != 0
        min_n = 256 if kind in ("qpad", "qrope") else 16
        alloc_n = need_n if in_cap else (max(need_n, min_n) if need_n <= min_n else need_n)
        buf = jt.zeros((alloc_n, *shape[1:]), dtype="bfloat16").stop_grad()
        if not in_cap:
            jt.sync([buf], False)
            if len(_SFA_ZERO_CACHE) > 24:
                _SFA_ZERO_CACHE.clear()
            _SFA_ZERO_CACHE[key] = buf
    return buf if int(buf.shape[0]) == need_n else buf[:need_n]


def _get_sfa_bt_id(B: int, MB: int) -> jt.Var:
    dev = int(jt.flags.cuda_device) if hasattr(jt.flags, "cuda_device") else 0
    key = (dev, B, MB)
    bt = _SFA_BT_ID_CACHE.get(key)
    if bt is None:
        bt = jt.arange(B * MB, dtype="int32").reshape((B, MB)).stop_grad()
        jt.sync([bt])
        if len(_SFA_BT_ID_CACHE) > 24:
            _SFA_BT_ID_CACHE.clear()
        _SFA_BT_ID_CACHE[key] = bt
    return bt


def acl_qsa_score_reduce_mask(s_all: jt.Var, vis_i32: jt.Var, H: int, K: int) -> jt.Var:
    N = int(vis_i32.shape[0])
    key = ("score_red_dyn", int(H))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_score_reduce_fn();
            CHECK(fn != nullptr);
            int32_t N = static_cast<int32_t>(in1->shape[0]);
            int32_t K = static_cast<int32_t>(out0->shape[1]);
            fn(in0_p, in1_p, out0_p, N, {int(H)}, K,
               jt_qsa_nblk(N), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(N, int(K))], ["float32"],
        [_contig(s_all), _contig(vis_i32.int32())],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def acl_qsa_make_blk513(blk_idx: jt.Var, logpos: jt.Var, seqlens: jt.Var, tok2req: jt.Var, block_topk: int, compress_ratio: int) -> jt.Var:
    T = int(blk_idx.shape[0])
    out_w = int(block_topk) + 1
    key = ("blk513", int(block_topk), int(compress_ratio))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_make_blk513_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in2->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, out0_p,
               T, num_reqs, {int(block_topk)}, {int(compress_ratio)},
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(T, out_w)], ["int32"],
        [_contig(blk_idx.int32()), _contig(logpos.int32()), _contig(seqlens.int32()), _contig(tok2req.int32())],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]



def _acl_qsa_sfa_block_bucket(max_seq_len: int, block_size: int, max_blocks: int) -> int:
    """Bucket paged KV block width by token capacity for QSA sparse decode GraphReplay."""
    if max_blocks <= 0:
        return 0
    if block_size <= 0 or max_seq_len <= 0:
        return int(max_blocks)
    need = (int(max_seq_len) + int(block_size) - 1) // int(block_size)
    for b_toks in (3072, 4608, 6656, 8704, 10752, 16384):
        bkt = (b_toks + int(block_size) - 1) // int(block_size)
        if need <= bkt:
            return min(int(max_blocks), bkt)
    return int(max_blocks)


def acl_qsa_blk513_to_mask(
    blk513: jt.Var,
    start_pos: int,
    Lkv: int,
    compress_ratio: int = 4,
) -> jt.Var:
    """Build exact sparse uint8 mask [1, 1, T, Lkv] (1=masked, 0=attend) on 40 AIVs."""
    lkv_i = int(Lkv)
    if lkv_i <= 0 or lkv_i > 131072:
        raise ValueError(
            f"acl_qsa_blk513_to_mask requires 1 <= Lkv <= 131072 (UB capacity), got Lkv={lkv_i}"
        )
    T, K = int(blk513.shape[0]), int(blk513.shape[1])
    blk_c = _contig(blk513.int32())
    # Pass start_pos via the CodeOp runtime data channel so ALL start_pos values
    # (suffix and non-suffix 128K chunks) share ONE compiled kernel (new_so=0).
    key = ("blk513_to_mask_sp_rt", K, int(compress_ratio))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_blk513_to_mask_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t Lkv = static_cast<int32_t>(out0->shape[3]);
            int32_t sp = static_cast<int32_t>(this->data.at("start_pos"));
            fn(in0_p, out0_p, T, {K}, Lkv, sp, {int(compress_ratio)},
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    return jt.code(
        [(1, 1, T, lkv_i)], ["uint8"], [blk_c],
        cuda_header=_HOST_HEADER, cuda_src=src,
        data={"start_pos": float(int(start_pos))},
        backend="acl",
    )[0]


def _validate_kv512_bf16_cache(kv_v, name: str):
    if kv_v.ndim != 4 or int(kv_v.shape[0]) <= 0 or int(kv_v.shape[1]) <= 0 or int(kv_v.shape[2]) != 1 or int(kv_v.shape[3]) != 512:
        raise ValueError(f"{name} expects [NB, BS, 1, 512] cache, got shape={tuple(kv_v.shape)}")
    dt = str(kv_v.dtype).removeprefix("torch.")
    if dt != "bfloat16":
        raise ValueError(f"{name} requires bfloat16 cache, got dtype={kv_v.dtype}")
    if hasattr(kv_v, "_storage_is_contiguous") and not kv_v._storage_is_contiguous():
        raise ValueError(f"{name} requires contiguous cache storage")
    if hasattr(kv_v, "_storage_offset") and int(kv_v._storage_offset()) != 0:
        raise ValueError(f"{name} requires zero storage offset, got {int(kv_v._storage_offset())}")


def acl_qsa_unpack_kv512_paged(
    kv512_cache: jt.Var,
    bt_row: jt.Var,
    Lkv: int,
    dep_tok: jt.Var | None = None,
) -> tuple[jt.Var, jt.Var]:
    """Unpack single-request paged KV512 [NB, BS, 1, 512] into contiguous K, V [Lkv, 1, 256]."""
    kv_v = _as_jt(kv512_cache)
    _validate_kv512_bf16_cache(kv_v, "acl_qsa_unpack_kv512_paged")
    BS = int(kv_v.shape[1])
    has_dep = dep_tok is not None
    key = ("unpack_kv512_paged", BS, has_dep)
    src = _SRC_CACHE.get(key)
    if src is None:
        src = f"""
            auto fn = jt_qsa_unpack_kv512_fn();
            CHECK(fn != nullptr);
            int32_t NB = static_cast<int32_t>(in0->shape[0]);
            int32_t MB = static_cast<int32_t>(in1->shape[0]);
            int32_t Lkv = static_cast<int32_t>(out0->shape[0]);
            int32_t nt = (Lkv + 31) / 32;
            fn(in0_p, in1_p, out0_p, out1_p, Lkv, NB, {BS}, MB,
               jt_qsa_nblk(nt), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    ins = [_contig(kv512_cache), _contig(bt_row.int32().reshape((-1,)))]
    if has_dep:
        ins.append(dep_tok)
    k_out, v_out = jt.code(
        [(int(Lkv), 1, 256), (int(Lkv), 1, 256)], ["bfloat16", "bfloat16"],
        ins,
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )
    return k_out, v_out


def _acl_fa_v2_masked_bsnd(
    q_c: jt.Var,
    k_c: jt.Var,
    v_c: jt.Var,
    mask_u8: jt.Var,
    scale: float,
) -> jt.Var:
    """Delegate BSND masked FlashAttentionScoreV2 to Jittor core FlashAttentionACL."""
    T, HQ, D = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    Lkv, HKV = int(k_c.shape[0]), int(k_c.shape[1])
    q4 = q_c.reshape((1, T, HQ, D))
    k4 = k_c.reshape((1, Lkv, HKV, D))
    v4 = v_c.reshape((1, Lkv, HKV, D))
    op = jtk.acl_flash_attention(
        HQ, layout="BSND", scale=float(scale), prob=1.0, sparsemode=0, psetype=1
    )
    return op(q4, k4, v4, attenMask=mask_u8).reshape((T, HQ, D))


def acl_qsa_sparse_masked_fia_prefill(
    query: jt.Var,
    key: jt.Var,
    value: jt.Var,
    blk513: jt.Var,
    start_pos: int,
    scale: float,
    compress_ratio: int = 4,
) -> jt.Var:
    """Exact sparse QSA prefill using 40-AIV blk513->mask + CANN aclnnFlashAttentionScoreV2 GQA!
    6.7x faster than DeepSeek-MLA SFA on HQ=4..8 with identical exact math (max_abs <= 1e-3).
    """
    T = int(query.shape[0])
    Lkv = int(key.shape[0])
    k_c = _contig(key)
    v_c = _contig(value)
    max_mask_elems = 512 * 1024 * 1024
    if T * Lkv <= max_mask_elems:
        mask_u8 = acl_qsa_blk513_to_mask(blk513, start_pos, Lkv, compress_ratio)
        return _acl_fa_v2_masked_bsnd(_contig(query), k_c, v_c, mask_u8, scale)
    chunk = max(256, (max_mask_elems // max(1, Lkv) // 64) * 64)
    outs = []
    for s0 in range(0, T, chunk):
        s1 = min(T, s0 + chunk)
        mask_u8 = acl_qsa_blk513_to_mask(blk513[s0:s1], start_pos + s0, Lkv, compress_ratio)
        outs.append(_acl_fa_v2_masked_bsnd(_contig(query[s0:s1]), k_c, v_c, mask_u8, scale))
    return jt.concat(outs, dim=0)


def acl_qsa_pack_kv512_paged(key_cache: jt.Var, value_cache: jt.Var, block_table: jt.Var, seq_lens: jt.Var, dep_tok: jt.Var | None = None, mb_eff: int | None = None) -> jt.Var:
    NB, BS = int(key_cache.shape[0]), int(key_cache.shape[1])
    B, MB_full = int(block_table.shape[0]), int(block_table.shape[1])
    MB = min(MB_full, int(mb_eff)) if (mb_eff is not None and int(mb_eff) > 0) else MB_full
    if MB < MB_full:
        block_table = block_table[:, :MB]
    has_dep = dep_tok is not None
    key = ("pack_kv512_dyn2", BS, has_dep)
    src = _SRC_CACHE.get(key)
    if src is None:
        ch_per_blk = (BS + 31) // 32
        src = f"""
            auto fn = jt_qsa_pack_kv512_fn();
            CHECK(fn != nullptr);
            int32_t NB = static_cast<int32_t>(in0->shape[0]);
            int32_t B = static_cast<int32_t>(in2->shape[0]);
            int32_t MB = static_cast<int32_t>(in2->shape[1]);
            fn(in0_p, in1_p, in2_p, in3_p, out0_p,
               B, MB, NB, {BS},
               jt_qsa_nblk(B * MB * {ch_per_blk}), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[key] = src
    ins = [_contig(key_cache), _contig(value_cache), _contig(block_table.int32()), _contig(seq_lens.int32())]
    if has_dep:
        ins.append(dep_tok)
    return jt.code(
        [(B * MB, BS, 1, 512)], ["bfloat16"],
        ins,
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]




def acl_qsa_scatter_kv512(
    kv512_cache: jt.Var,
    slot_mapping: jt.Var,
    key: jt.Var,
    value: jt.Var,
    emit_token: bool = False,
):
    """In-place scatter of [T, 1, 256] K and V into native [NB, BS, 1, 512] BF16 QSA cache."""
    kv_v = _as_jt(kv512_cache)
    _validate_kv512_bf16_cache(kv_v, "acl_qsa_scatter_kv512")
    sm_v = _as_jt(slot_mapping)
    if str(sm_v.dtype).removeprefix("torch.") != "int64":
        sm_v = sm_v.int64()
    sm_v = _contig(sm_v)
    k_v = _as_jt(key)
    v_v = _as_jt(value)
    if str(k_v.dtype).removeprefix("torch.") != "bfloat16" or str(v_v.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(f"acl_qsa_scatter_kv512 requires bfloat16 key/value, got {k_v.dtype}/{v_v.dtype}")
    k_v = _contig(k_v)
    v_v = _contig(v_v)
    T = int(sm_v.shape[0])
    if T == 0:
        return (kv512_cache, None) if emit_token else kv512_cache
    NB = int(kv_v.shape[0])
    BS = int(kv_v.shape[1])
    kkey = ("scatter_kv512_dyn", BS)
    src = _SRC_CACHE.get(kkey)
    if src is None:
        src = f"""
            auto fn = jt_qsa_scatter_kv512_fn();
            CHECK(fn != nullptr);
            int32_t NB = static_cast<int32_t>(in0->shape[0]);
            int32_t T = static_cast<int32_t>(in1->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, T, NB, {BS}, jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[kkey] = src
    tok = jt.code(
        [(1,)], ["int8"], [kv_v, sm_v, k_v, v_v],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]
    from .triton_attn import _record_captured_side_effect
    if _record_captured_side_effect(tok):
        pass
    else:
        jt.sync([tok], False)
    if emit_token:
        return kv512_cache, tok
    return kv512_cache


def acl_qsa_dense_blk513(
    seq_lens: jt.Var,
    out_w: int = 513,
    compress_ratio: int = 4,
) -> jt.Var:
    """Build dense [0, 1, ..., ceil(sl/4)-1, -1...] block index table [B, out_w] on 40 AIVs."""
    sl_v = _contig(_as_jt(seq_lens).int32())
    B = int(sl_v.shape[0])
    kkey = ("dense_blk513", int(out_w), int(compress_ratio))
    src = _SRC_CACHE.get(kkey)
    if src is None:
        src = f"""
            auto fn = jt_qsa_dense_blk513_fn();
            CHECK(fn != nullptr);
            int32_t B = static_cast<int32_t>(in0->shape[0]);
            fn(in0_p, out0_p, B, {int(out_w)}, {int(compress_ratio)}, jt_qsa_nblk(B), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[kkey] = src
    return jt.code(
        [(B, int(out_w))], ["int32"], [sl_v],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def _validate_qsa_backing_views(raw_kc, raw_rpc, raw_backing, off_bf16: int) -> bool:
    """Verify raw_kc and optional raw_rpc match exact non-overlapping view strides inside raw_backing."""
    if raw_backing is None or not _is_contiguous_tensor(raw_backing):
        return False
    if not (callable(getattr(raw_backing, "stride", None)) and callable(getattr(raw_kc, "stride", None))):
        return False
    if (getattr(raw_backing, "ndim", 0) < 2
            or int(raw_backing.shape[0]) < int(raw_kc.shape[0])
            or int(raw_backing.shape[1]) < 4
            or int(raw_backing.stride(1)) < 128):
        return False
    st_b0 = int(raw_backing.stride(0))
    st_b1 = int(raw_backing.stride(1))
    if (int(raw_kc.stride(0)) != st_b0
            or int(raw_kc.stride(1)) != st_b1
            or int(raw_kc.stride(3)) != 1):
        return False
    if raw_rpc is not None:
        if not callable(getattr(raw_rpc, "stride", None)):
            return False
        off = int(off_bf16)
        if (off < 128 or (off % 4) != 0 or off + 12 > int(raw_backing.shape[-1])
                or (st_b0 % 4) != 0 or (st_b1 % 4) != 0):
            return False
        if (int(raw_rpc.stride(0)) != st_b0 // 4
                or int(raw_rpc.stride(1)) != st_b1 // 4
                or int(raw_rpc.stride(3)) != 1):
            return False
    return True


def acl_qsa_pre_indexer_decode(
    qk,
    cos_sin_cache,
    positions,
    q_norm_w,
    k_norm_w,
    raw_key_cache,
    rope_position_cache,
    comp_key_cache,
    raw_bt,
    raw_lpos,
    raw_slots,
    comp_slots,
    *,
    H_idx: int,
    eps: float,
    mrope_section=None,
    mrope_interleaved: bool = False,
    need_q: bool = True,
    raw_backing_cache=None,
    rope_pos_offset_bf16: int = -1,
    verified_backing: bool = False,
):
    """Fused 1-kernel decode pre-indexer replacing 11 separate kernels per QSA layer."""
    import torch
    if not _is_contiguous_tensor(comp_key_cache):
        raise ValueError("acl_qsa_pre_indexer_decode requires contiguous comp_key_cache")
    if (getattr(raw_key_cache, "ndim", 0) != 4
            or int(raw_key_cache.shape[0]) <= 0
            or tuple(int(d) for d in raw_key_cache.shape[1:]) != (4, 1, 128)):
        raise ValueError(f"acl_qsa_pre_indexer_decode invalid raw_key_cache shape: {getattr(raw_key_cache, 'shape', None)}")
    if (getattr(comp_key_cache, "ndim", 0) != 4
            or int(comp_key_cache.shape[0]) <= 0
            or int(comp_key_cache.shape[1]) <= 0
            or tuple(int(d) for d in comp_key_cache.shape[2:]) != (1, 128)):
        raise ValueError(f"acl_qsa_pre_indexer_decode invalid comp_key_cache shape: {getattr(comp_key_cache, 'shape', None)}")
    has_rc = rope_position_cache is not None
    if has_rc:
        if (getattr(rope_position_cache, "ndim", 0) != 4
                or int(rope_position_cache.shape[0]) < int(raw_key_cache.shape[0])
                or tuple(int(d) for d in rope_position_cache.shape[1:]) != (4, 1, 3)
                or str(rope_position_cache.dtype).removeprefix("torch.") != "int64"):
            raise ValueError(
                f"acl_qsa_pre_indexer_decode invalid rope_position_cache: "
                f"{getattr(rope_position_cache, 'shape', None)} {getattr(rope_position_cache, 'dtype', None)}"
            )
    rp_in_rk_byte_off = -1
    if raw_backing_cache is not None:
        if not _is_contiguous_tensor(raw_backing_cache):
            raise ValueError("acl_qsa_pre_indexer_decode requires contiguous raw_backing_cache")
        if not verified_backing:
            _rk_b, _rk_off = _resolve_qsa_contiguous_backing(raw_key_cache)
            _rp_ok = True
            if has_rc:
                _rp_b, _rp_off = _resolve_qsa_contiguous_backing(rope_position_cache)
                _rp_ok = (_rp_b is raw_backing_cache and _rp_off == int(rope_pos_offset_bf16) * 2)
            if not (_rk_b is raw_backing_cache and _rk_off == 0 and _rp_ok):
                if int(raw_key_cache.data_ptr()) != int(raw_backing_cache.data_ptr()):
                    raise ValueError("acl_qsa_pre_indexer_decode raw_key_cache does not alias raw_backing_cache")
                if has_rc and int(rope_position_cache.data_ptr()) != int(raw_backing_cache.data_ptr()) + int(rope_pos_offset_bf16) * 2:
                    raise ValueError("acl_qsa_pre_indexer_decode rope_position_cache does not alias raw_backing_cache")
        if not _validate_qsa_backing_views(raw_key_cache, rope_position_cache, raw_backing_cache, rope_pos_offset_bf16):
            raise ValueError("acl_qsa_pre_indexer_decode raw view strides/offset do not match raw_backing_cache")
        rk_backing = raw_backing_cache
        st_rk_blk = int(raw_backing_cache.stride(0))
        st_rk_tok = int(raw_backing_cache.stride(1))
        if has_rc:
            rp_in_rk_byte_off = int(rope_pos_offset_bf16) * 2
            rp_backing = None
            st_rp_blk = st_rk_blk // 4
            st_rp_tok = st_rk_tok // 4
        else:
            rp_backing = None
            st_rp_blk = 0
            st_rp_tok = 0
    else:
        rk_backing, rk_boff = _resolve_qsa_contiguous_backing(raw_key_cache)
        if rk_backing is None or rk_boff != 0:
            raise ValueError("acl_qsa_pre_indexer_decode requires contiguous raw_key_cache or raw_backing_cache")
        st_rk_blk = int(raw_key_cache.stride(0))
        st_rk_tok = int(raw_key_cache.stride(1))
        if has_rc:
            rp_backing, rp_boff = _resolve_qsa_contiguous_backing(rope_position_cache)
            if rp_backing is None:
                raise ValueError("acl_qsa_pre_indexer_decode requires contiguous rope_position_cache or raw_backing_cache")
            st_rp_blk = int(rope_position_cache.stride(0))
            st_rp_tok = int(rope_position_cache.stride(1))
            if rp_backing is rk_backing:
                rp_in_rk_byte_off = int(rp_boff)
                rp_backing = None
            elif rp_boff != 0:
                raise ValueError("acl_qsa_pre_indexer_decode separate rope_position_cache must have 0 byte offset")
        else:
            rp_backing = None
            st_rp_blk = 0
            st_rp_tok = 0

    qkv = _contig(_as_jt(qk))
    if qkv.ndim != 2 or str(qkv.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(f"acl_qsa_pre_indexer_decode requires 2D bfloat16 qk, got {qkv.shape} {qkv.dtype}")
    B_chk = int(qkv.shape[0])
    if int(qkv.shape[1]) != (int(H_idx) + 1) * 128:
        raise ValueError(f"acl_qsa_pre_indexer_decode qk width mismatch: {int(qkv.shape[1])} != {(int(H_idx)+1)*128}")
    csv = _contig(_as_jt(cos_sin_cache))
    cs_dt = str(csv.dtype).removeprefix("torch.")
    if csv.ndim != 2 or int(csv.shape[0]) <= 0 or int(csv.shape[1]) != 64 or cs_dt not in ("float32", "bfloat16"):
        raise ValueError(f"acl_qsa_pre_indexer_decode invalid cos_sin_cache: {csv.shape} {csv.dtype}")
    cs_rows = int(csv.shape[0])
    pv = _as_jt(positions)
    if pv.ndim == 1:
        if int(pv.shape[0]) < B_chk:
            raise ValueError(f"acl_qsa_pre_indexer_decode positions too short: {pv.shape} < {B_chk}")
        if int(pv.shape[0]) != B_chk:
            pv = pv[:B_chk]
    elif pv.ndim == 2 and int(pv.shape[0]) == 3:
        if int(pv.shape[1]) < B_chk:
            raise ValueError(f"acl_qsa_pre_indexer_decode 2D positions too short: {pv.shape} < {B_chk}")
        if int(pv.shape[1]) != B_chk:
            pv = pv[:, :B_chk]
    else:
        raise ValueError(f"acl_qsa_pre_indexer_decode unsupported positions shape: {pv.shape}")
    if str(pv.dtype).removeprefix("torch.") != "int64":
        pv = pv.int64()
    pv = _contig(pv)
    qwv = _contig(_as_jt(q_norm_w))
    kwv = _contig(_as_jt(k_norm_w))
    rkv = _as_jt(rk_backing)
    if has_rc and rp_in_rk_byte_off < 0:
        rpv = _as_jt(rp_backing)
        if str(rpv.dtype).removeprefix("torch.") != "int64":
            raise ValueError("acl_qsa_pre_indexer_decode separate rope_position_cache must be int64")
    else:
        rpv = _get_sfa_zero("rp_dummy_i64", (3,))
    ckv = _as_jt(comp_key_cache)
    rbt = _contig(_as_jt(raw_bt).int32())
    lpos_v = _as_jt(raw_lpos)
    if str(lpos_v.dtype).removeprefix("torch.") != "int64":
        lpos_v = lpos_v.int64()
    lpos_v = _contig(lpos_v)
    rsl_v = _as_jt(raw_slots)
    if str(rsl_v.dtype).removeprefix("torch.") != "int64":
        rsl_v = rsl_v.int64()
    rsl_v = _contig(rsl_v)
    csl_v = _as_jt(comp_slots)
    if str(csl_v.dtype).removeprefix("torch.") != "int64":
        csl_v = csl_v.int64()
    csl_v = _contig(csl_v)

    B = int(qkv.shape[0])
    NB_r = int(raw_key_cache.shape[0])
    NB_c = int(comp_key_cache.shape[0])
    PS_c = int(comp_key_cache.shape[1])
    pos_ndim = int(pv.ndim)
    if mrope_section is not None and len(mrope_section) >= 3:
        S1, S2 = int(mrope_section[1]), int(mrope_section[2])
    else:
        S1, S2 = 0, 0
    inter = 1 if mrope_interleaved else 0
    cs_is_bf16 = 1 if "bfloat16" in str(csv.dtype) else 0
    st_ck_blk = int(comp_key_cache.stride(0))
    st_ck_tok = int(comp_key_cache.stride(1))
    st_bt_req = int(rbt.shape[1]) if rbt.ndim >= 2 else 1
    nq_i = 1 if need_q else 0

    if str(qwv.dtype).removeprefix("torch.") != "bfloat16" or int(qwv.numel()) != 128:
        raise ValueError(f"acl_qsa_pre_indexer_decode invalid q_weight: {qwv.shape} {qwv.dtype}")
    if str(kwv.dtype).removeprefix("torch.") != "bfloat16" or int(kwv.numel()) != 128:
        raise ValueError(f"acl_qsa_pre_indexer_decode invalid k_weight: {kwv.shape} {kwv.dtype}")
    if str(rkv.dtype).removeprefix("torch.") != "bfloat16" or str(ckv.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(f"acl_qsa_pre_indexer_decode caches must be bfloat16, got {rkv.dtype} / {ckv.dtype}")
    if (rbt.ndim != 2 or int(rbt.shape[0]) < B or int(rbt.shape[1]) < 1
            or int(lpos_v.numel()) < B or int(rsl_v.numel()) < B or int(csl_v.numel()) < B):
        raise ValueError("acl_qsa_pre_indexer_decode invalid metadata shapes")

    nbr_dyn = (int(rkv.shape[0]) == NB_r)
    nbr_expr = "static_cast<int32_t>(in5->shape[0])" if nbr_dyn else str(NB_r)
    kkey = (
        "pre_idx_dec_dyn", int(H_idx), -1 if nbr_dyn else NB_r, pos_ndim, S1, S2, inter,
        cs_is_bf16, int(has_rc), nq_i, float(eps),
        st_rk_blk, st_rk_tok, st_rp_blk, st_rp_tok, st_ck_blk, st_ck_tok,
        rp_in_rk_byte_off,
    )
    src = _SRC_CACHE.get(kkey)
    if src is None:
        src = f"""
            auto fn = jt_qsa_pre_idx_decode_fn();
            CHECK(fn != nullptr);
            int32_t B = static_cast<int32_t>(in0->shape[0]);
            int32_t cs_rows = static_cast<int32_t>(in1->shape[0]);
            int32_t NB_r = {nbr_expr};
            int32_t NB_c = static_cast<int32_t>(in7->shape[0]);
            int32_t PS_c = static_cast<int32_t>(in7->shape[1]);
            int64_t st_bt_req = static_cast<int64_t>(in8->shape[1]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p,
               in5_p, in6_p, in7_p,
               in8_p, in9_p, in10_p, in11_p, out0_p,
               B, {int(H_idx)}, NB_r, NB_c, PS_c, cs_rows,
               {pos_ndim}, {S1}, {S2}, {inter}, {cs_is_bf16}, {int(has_rc)}, {nq_i}, {float(eps):.9g}f,
               {st_rk_blk}LL, {st_rk_tok}LL, {st_rp_blk}LL, {st_rp_tok}LL,
               {st_ck_blk}LL, {st_ck_tok}LL, st_bt_req, {rp_in_rk_byte_off}LL,
               jt_qsa_nblk(B), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[kkey] = src

    q_out_shape = (B, int(H_idx), 128) if need_q else (1,)
    q_out, dep_tok = jt.code(
        [q_out_shape, (1,)], ["bfloat16", "int8"],
        [qkv, csv, pv, qwv, kwv, rkv, rpv, ckv, rbt, lpos_v, rsl_v, csl_v],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )
    from .triton_attn import _record_captured_side_effect
    if _record_captured_side_effect(dep_tok):
        _CACHE_DEP_TOKENS[id(comp_key_cache)] = dep_tok
        _CACHE_DEP_TOKENS[id(raw_key_cache)] = dep_tok
        _CACHE_DEP_TOKENS[id(rk_backing)] = dep_tok
        if has_rc:
            _CACHE_DEP_TOKENS[id(rope_position_cache)] = dep_tok
    else:
        _CACHE_DEP_TOKENS.pop(id(comp_key_cache), None)
        _CACHE_DEP_TOKENS.pop(id(raw_key_cache), None)
        _CACHE_DEP_TOKENS.pop(id(rk_backing), None)
        if has_rc:
            _CACHE_DEP_TOKENS.pop(id(rope_position_cache), None)
        jt.sync([dep_tok], False)
    return torch.Tensor(q_out) if need_q else None


def acl_qsa_sfa_kv512(
    query_256: jt.Var,
    kv_512: jt.Var,
    blk513: jt.Var,
    bt_or_none: jt.Var | None,
    aq_i32: jt.Var,
    akv_i32: jt.Var,
    scale: float,
    compress_ratio: int = 4,
    kv_layout: str = "TND",
    dep_tok: jt.Var | None = None,
) -> jt.Var:
    """Exact CANN 8.5+ aclnnSparseFlashAttention via Jittor core & [K,V]-512 packing."""
    from jittor.kernels import acl_sparse_flash_attention
    T, HQ, D = int(query_256.shape[0]), int(query_256.shape[1]), int(query_256.shape[2])
    assert D == 256, f"SFA KV512 requires D=256, got {D}"
    K = int(blk513.shape[-1])
    is_pa = (kv_layout == "PA_BSND")
    q_pad = _get_sfa_zero("qpad", (T, HQ, 256))
    q_512 = jt.concat([_contig(query_256), q_pad], dim=-1)
    q_rope = _get_sfa_zero("qrope", (T, HQ, 64))
    if is_pa:
        NB, BS = int(kv_512.shape[0]), int(kv_512.shape[1])
        k_rope = _get_sfa_zero("krope_pa", (NB, BS, 1, 64))
        bt_in = _contig(bt_or_none.int32())
    else:
        L_kv = int(kv_512.shape[0])
        k_rope = _get_sfa_zero("krope_tnd", (L_kv, 1, 64))
        bt_in = None
    kv_c = _contig(kv_512)
    idx_3d = _contig(blk513.int32()).reshape((T, 1, K))
    o512 = acl_sparse_flash_attention(
        float(scale),
        sparse_block_size=int(compress_ratio),
        sparse_mode=3,
        layout_query="TND",
        layout_kv="PA_BSND" if is_pa else "TND",
        attention_mode=2,
    )(
        q_512,
        kv_c,
        kv_c,
        idx_3d,
        _contig(aq_i32.int32()),
        _contig(akv_i32.int32()),
        block_table=bt_in,
        query_rope=q_rope,
        key_rope=k_rope,
        dep_token=dep_tok,
    )
    return o512[:, :, 256:512]


_QSA_SFA_BLK513_ONLY_FLAG = [False]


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
    if int(t2r.numel()) < T or int(qpos.numel()) < T or int(sl.numel()) < B:
        raise ValueError(
            f"acl_qsa_select_paged_tokens metadata too short: "
            f"t2r={int(t2r.numel())}, qpos={int(qpos.numel())} (need T={T}), sl={int(sl.numel())} (need B={B})"
        )

    hm = getattr(token_to_req, "_acl_qsa_host_meta", None)
    _pt_vptr = getattr(_as_jt(page_table), "var_ptr", None)
    _pt_bt_obj = getattr(page_table, "_acl_bt_obj", None)
    _pt_id_ok = (
        hm is not None and len(hm) >= 8 and (
            hm[5] == id(page_table)
            or (len(hm) >= 9 and hm[8] is not None and _pt_vptr is not None and hm[8] == _pt_vptr)
            or (len(hm) >= 10 and hm[9] is not None and _pt_bt_obj is not None and hm[9] is _pt_bt_obj)
        )
    )
    hm_valid = (
        hm is not None
        and len(hm) >= 8
        and _pt_id_ok
        and hm[0] == _QSA_BUF_GEN.get(hm[7])
        and len(hm[1]) == T
        and len(hm[3]) == B
        and hm[4] is not None
        and int(hm[4].shape[0]) == B
        and int(hm[4].shape[1]) == int(page_table.shape[1])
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
        _dec_pt_np = hm[4] if hm_valid else None
        _dec_sl_np = hm[3] if hm_valid else None
        if (_dec_pt_np is None or _dec_sl_np is None) and int(getattr(getattr(jt, "flags", None), "keep_graph", 0) or 0) == 0:
            if hasattr(pt, "numpy") and hasattr(sl, "numpy"):
                _dec_pt_np = pt.numpy()
                _dec_sl_np = sl.numpy()
        if _dec_pt_np is not None and _dec_sl_np is not None:
            _validate_qsa_comp_page_table(
                _dec_pt_np, _dec_sl_np, range(B), int(compress_ratio), 0,
                int(kv.shape[1]), int(kv.shape[0]), check_all_nonempty=True,
            )
        sl_comp = jt.maximum((sl // int(compress_ratio)).int32(), 1)
        blk_idx = acl_qsa_lightning_indexer_decode(qv, kv, pt, sl_comp, block_topk, dep_tok=_CACHE_DEP_TOKENS.get(id(k_cache)))
    else:
        if hm_valid:
            t2r_np, qpos_np, sl_np, pt_np = hm[1:5]
        else:
            t2r_np = t2r.numpy()
            sl_np = sl.numpy()
            qpos_np = qpos.numpy()
            pt_np = pt.numpy()
        import numpy as _np
        page_size = int(kv.shape[1])
        D = int(kv.shape[3])
        H = int(qv.shape[1])
        cr = int(compress_ratio)
        # Vectorized run-length grouping replaces per-token Python scanning (~250ms -> <0.5ms),
        # and packs all sparse decodes + contiguous sparse prefill runs into ONE hardware
        # aclnnLightningIndexer call per layer with zero strided slices or inv_perm gathers.
        runs = _qsa_group_runs_np(t2r_np, T, B, "acl_qsa_select_paged_tokens")
        _has_li_fn = getattr(jtk, "has_acl_lightning_indexer", None)
        can_hw_li = bool(callable(_has_li_fn) and _has_li_fn() and cr == 4 and H == 4)

        plan_entries = []
        li_items = []
        has_fallback = False

        def _append_pad(cnt: int):
            if cnt <= 0:
                return
            if plan_entries and plan_entries[-1][0] == "pad":
                plan_entries[-1] = ("pad", plan_entries[-1][1] + cnt)
            else:
                plan_entries.append(("pad", cnt))

        for req, r_start, r_end in runs:
            Tq = r_end - r_start
            if req == -1:
                _append_pad(Tq)
                continue
            n_comp = int(sl_np[req]) // cr
            if n_comp <= block_topk:
                _append_pad(Tq)
                continue
            if Tq == 1 and int(qpos_np[r_start]) == int(sl_np[req]) - 1:
                if can_hw_li:
                    li_idx = len(li_items)
                    li_items.append(("dec", qv[r_start:r_end], req, n_comp))
                    plan_entries.append(("li", li_idx))
                else:
                    has_fallback = True
                    qpos_req = qpos_np[r_start:r_end]
                    vis_all = (qpos_req + 1) // cr
                    plan_entries.append(("fallback", req, r_start, r_end, 0, vis_all, n_comp))
                continue

            qpos_req = qpos_np[r_start:r_end]
            vis_all = (qpos_req + 1) // cr
            sparse_mask = vis_all > block_topk
            if not bool(sparse_mask.any()):
                _append_pad(Tq)
                continue
            first_sp = int(sparse_mask.argmax())
            if first_sp > 0:
                _append_pad(first_sp)
            qpos_sp = qpos_req[first_sp:]
            vis_sp = vis_all[first_sp:]
            M_sp = Tq - first_sp
            _contig_qpos = (
                M_sp > 0
                and int(qpos_sp[-1]) - int(qpos_sp[0]) == M_sp - 1
                and bool(_np.array_equal(qpos_sp, _np.arange(int(qpos_sp[0]), int(qpos_sp[0]) + M_sp, dtype=qpos_sp.dtype)))
            )
            if (can_hw_li
                    and _contig_qpos
                    and int(vis_sp[-1]) <= n_comp
                    and int(vis_sp[0]) > block_topk):
                li_idx = len(li_items)
                li_items.append(("pf", qv[r_start + first_sp : r_end], req, vis_sp))
                plan_entries.append(("li", li_idx))
            else:
                has_fallback = True
                plan_entries.append(("fallback", req, r_start, r_end, first_sp, vis_all, n_comp))

        _dep_tok = _CACHE_DEP_TOKENS.get(id(k_cache))
        li_outputs = None
        if li_items:
            _validate_qsa_comp_page_table(
                pt_np, sl_np, [item[2] for item in li_items], cr, block_topk,
                page_size, int(kv.shape[0]),
            )
            li_outputs = acl_qsa_lightning_indexer_batched(
                li_items, kv, pt, pt_np, block_topk, compress_ratio=cr, dep_tok=_dep_tok,
            )

        _pf_dep_tok = _dep_tok
        if has_fallback and _pf_dep_tok is not None and int(getattr(getattr(jt, "flags", None), "keep_graph", 0) or 0) == 0:
            jt.sync([_pf_dep_tok], False)
            _pf_dep_tok = None

        req_parts = []
        for entry in plan_entries:
            kind = entry[0]
            if kind == "pad":
                req_parts.append(jt.full((entry[1], block_topk), -1, dtype="int32"))
            elif kind == "li":
                req_parts.extend(li_outputs[entry[1]])
            else:
                _, req, r_start, r_end, first_sp, vis_all, n_comp = entry
                Tq = r_end - r_start
                q_req = qv[r_start:r_end]
                n_pages = (n_comp + page_size - 1) // page_size
                if _pf_dep_tok is not None:
                    # Enforce explicit write-before-read ordering under graph capture.
                    pages_jt = jt.array(pt_np[req, :n_pages], dtype="int64")
                    pages_jt = jt.code(
                        [pages_jt.shape], ["int64"], [pages_jt, _pf_dep_tok],
                        cuda_header="#include \"acl_jittor.h\"\n#include \"acl_runtime.h\"",
                        cuda_src="CHECK(aclrtMemcpyAsync(out0_p, in0->size, in0_p, in0->size, ACL_MEMCPY_DEVICE_TO_DEVICE, acl_current_stream()) == ACL_SUCCESS);",
                        backend="acl",
                    )[0]
                    pages_t = torch.Tensor(pages_jt)
                else:
                    pages_t = torch.as_tensor(pt_np[req, :n_pages], dtype=torch.int64, device=q.device)
                k_req = _as_jt(torch.index_select(k_cache, 0, pages_t)).reshape(n_pages * page_size, D)[:n_comp]
                kt = k_req.transpose(1, 0).contiguous()
                max_elems = 32 * 1024 * 1024
                idx_chunk = max(256, min(6144, max_elems // max(1, H * n_comp)))
                for cs in range(first_sp, Tq, idx_chunk):
                    ce = min(Tq, cs + idx_chunk)
                    vis = vis_all[cs:ce]
                    if int(vis.max()) <= block_topk:
                        req_parts.append(jt.full((ce - cs, block_topk), -1, dtype="int32"))
                        continue
                    C_q = ce - cs
                    qc = q_req[cs:ce].contiguous()
                    s_all = jt.matmul(qc.reshape(C_q * H, D), kt)
                    vis_jt = jt.array(vis.astype("int32"))
                    scores = acl_qsa_score_reduce_mask(s_all, vis_jt, H, n_comp)
                    top_idx = jt.topk(scores, block_topk, dim=-1, sorted=False)[1].int32()
                    req_parts.append(top_idx)
        blk_idx = req_parts[0] if len(req_parts) == 1 else jt.concat(req_parts, dim=0)

    if _QSA_SFA_BLK513_ONLY_FLAG[0]:
        blk513 = acl_qsa_make_blk513(blk_idx, qpos, sl, t2r, block_topk, int(compress_ratio))
        return torch.Tensor(blk513)

    expanded = acl_qsa_expand_indices(blk_idx, qpos, sl, t2r, block_topk, int(compress_ratio), out_width)
    res = torch.Tensor(expanded)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _fia_batched_sparse(q_c: jt.Var, k_sel: jt.Var, v_sel: jt.Var, drop_mask: jt.Var, scale: float) -> jt.Var:
    """Delegate gathered BSND sparse attention to Jittor core FusedInferAttentionACL."""
    C, HQ, D = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    HKV = int(k_sel.shape[2])
    Ksel = int(k_sel.shape[1])
    op = jtk.acl_fused_infer_attention(
        HQ, HKV, float(scale), layout="BSND", sparse_mode=0, inner_precise=0
    )
    out = op(
        _contig(q_c).reshape((C, 1, HQ, D)),
        _contig(k_sel),
        _contig(v_sel),
        None,
        _contig(drop_mask).reshape((C, 1, 1, Ksel)),
    )
    return out.reshape((C, HQ, D))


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

    CHUNK = min(2048, max(512, 2048 // max(1, HKV))) if T > 256 else 256
    has_dep = dep_tok is not None
    key = ("gather_dyn", K_sel, BS, HKV, D, has_dep)
    src_g = _SRC_CACHE.get(key)
    if src_g is None:
        src_g = f"""
            auto fn = jt_qsa_gather_kv_fn();
            CHECK(fn != nullptr);
            int32_t NB = static_cast<int32_t>(in0->shape[0]);
            int32_t C = static_cast<int32_t>(in2->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in3->shape[0]);
            int32_t MB = static_cast<int32_t>(in3->shape[1]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p, out2_p,
               C, {K_sel}, {BS}, NB, MB, num_reqs, {HKV}, {D},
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
    if jtk is None or not all(
        callable(getattr(jtk, name, None))
        for name in ("acl_flash_attention", "acl_fused_infer_attention")
    ):
        return False
    set_attr(module, "qsa_store_cache_rows", acl_qsa_store_cache_rows)
    set_attr(module, "qsa_compress_groups_with_ratio", acl_qsa_compress_groups_with_ratio)
    set_attr(module, "qsa_select_paged_tokens", acl_qsa_select_paged_tokens)
    set_attr(module, "qsa_sparse_paged_attention", acl_qsa_sparse_paged_attention)
    set_attr(module, "_jittor_acl_qsa_ops_patched", True)
    return True


_QSA_STEP_LI_PLAN_CACHE: dict[int, tuple] = {}
_SFA_NEG1_I32_CACHE: dict[tuple, jt.Var] = {}


def _get_sfa_neg1_i32(rows: int, cols: int) -> jt.Var:
    dev = int(jt.flags.cuda_device) if hasattr(jt.flags, "cuda_device") else 0
    key = (dev, int(cols))
    buf = _SFA_NEG1_I32_CACHE.get(key)
    need = max(1, int(rows))
    if buf is None or int(buf.shape[0]) < need:
        alloc = max(need, 16) if need <= 16 else need
        buf = jt.full((alloc, int(cols)), -1, dtype="int32").stop_grad()
        jt.sync([buf], False)
        if len(_SFA_NEG1_I32_CACHE) > 16:
            _SFA_NEG1_I32_CACHE.clear()
        _SFA_NEG1_I32_CACHE[key] = buf
    return buf if int(buf.shape[0]) == need else buf[:need]


def acl_qsa_prefill_uac(
    qk_or_tok_k,
    cos_sin_cache,
    positions,
    k_norm_w,
    raw_key_cache,
    rope_position_cache,
    comp_key_cache,
    raw_bt,
    t2r,
    qsl,
    raw_lpos,
    raw_slots,
    comp_slots,
    *,
    row_stride: int = 128,
    k_col_off: int = 0,
    eps: float = 1e-6,
    mrope_section=None,
    mrope_interleaved: bool = False,
    raw_backing_cache=None,
    rope_pos_offset_bf16: int = -1,
    verified_backing: bool = False,
):
    """Fused 2-kernel prefill/mixed QSA update_and_compress (zero index_select/stack/cat)."""
    if not _is_contiguous_tensor(comp_key_cache):
        raise ValueError("acl_qsa_prefill_uac requires contiguous comp_key_cache")
    if (getattr(raw_key_cache, "ndim", 0) != 4
            or int(raw_key_cache.shape[0]) <= 0
            or tuple(int(d) for d in raw_key_cache.shape[1:]) != (4, 1, 128)):
        raise ValueError(f"acl_qsa_prefill_uac invalid raw_key_cache shape: {getattr(raw_key_cache, 'shape', None)}")
    if (getattr(comp_key_cache, "ndim", 0) != 4
            or int(comp_key_cache.shape[0]) <= 0
            or int(comp_key_cache.shape[1]) <= 0
            or tuple(int(d) for d in comp_key_cache.shape[2:]) != (1, 128)):
        raise ValueError(f"acl_qsa_prefill_uac invalid comp_key_cache shape: {getattr(comp_key_cache, 'shape', None)}")
    has_rc = rope_position_cache is not None
    if has_rc:
        if (getattr(rope_position_cache, "ndim", 0) != 4
                or int(rope_position_cache.shape[0]) < int(raw_key_cache.shape[0])
                or tuple(int(d) for d in rope_position_cache.shape[1:]) != (4, 1, 3)
                or str(rope_position_cache.dtype).removeprefix("torch.") != "int64"):
            raise ValueError(
                f"acl_qsa_prefill_uac invalid rope_position_cache: "
                f"{getattr(rope_position_cache, 'shape', None)} {getattr(rope_position_cache, 'dtype', None)}"
            )
    rp_in_rk_byte_off = -1
    if raw_backing_cache is not None:
        if not _is_contiguous_tensor(raw_backing_cache):
            raise ValueError("acl_qsa_prefill_uac requires contiguous raw_backing_cache")
        if not verified_backing:
            _rk_b, _rk_off = _resolve_qsa_contiguous_backing(raw_key_cache)
            _rp_ok = True
            if has_rc:
                _rp_b, _rp_off = _resolve_qsa_contiguous_backing(rope_position_cache)
                _rp_ok = (_rp_b is raw_backing_cache and _rp_off == int(rope_pos_offset_bf16) * 2)
            if not (_rk_b is raw_backing_cache and _rk_off == 0 and _rp_ok):
                if int(raw_key_cache.data_ptr()) != int(raw_backing_cache.data_ptr()):
                    raise ValueError("acl_qsa_prefill_uac raw_key_cache does not alias raw_backing_cache")
                if has_rc and int(rope_position_cache.data_ptr()) != int(raw_backing_cache.data_ptr()) + int(rope_pos_offset_bf16) * 2:
                    raise ValueError("acl_qsa_prefill_uac rope_position_cache does not alias raw_backing_cache")
        if not _validate_qsa_backing_views(raw_key_cache, rope_position_cache, raw_backing_cache, rope_pos_offset_bf16):
            raise ValueError("acl_qsa_prefill_uac raw view strides/offset do not match raw_backing_cache")
        rk_backing = raw_backing_cache
        st_rk_blk = int(raw_backing_cache.stride(0))
        st_rk_tok = int(raw_backing_cache.stride(1))
        if has_rc:
            rp_in_rk_byte_off = int(rope_pos_offset_bf16) * 2
            rp_backing = None
            st_rp_blk = st_rk_blk // 4
            st_rp_tok = st_rk_tok // 4
        else:
            rp_backing = None
            st_rp_blk = 0
            st_rp_tok = 0
    else:
        rk_backing, rk_boff = _resolve_qsa_contiguous_backing(raw_key_cache)
        if rk_backing is None or rk_boff != 0:
            raise ValueError("acl_qsa_prefill_uac requires contiguous raw_key_cache or raw_backing_cache")
        st_rk_blk = int(raw_key_cache.stride(0))
        st_rk_tok = int(raw_key_cache.stride(1))
        if has_rc:
            rp_backing, rp_boff = _resolve_qsa_contiguous_backing(rope_position_cache)
            if rp_backing is None:
                raise ValueError("acl_qsa_prefill_uac requires contiguous rope_position_cache or raw_backing_cache")
            st_rp_blk = int(rope_position_cache.stride(0))
            st_rp_tok = int(rope_position_cache.stride(1))
            if rp_backing is rk_backing:
                rp_in_rk_byte_off = int(rp_boff)
                rp_backing = None
            elif rp_boff != 0:
                raise ValueError("acl_qsa_prefill_uac separate rope_position_cache must have 0 byte offset")
        else:
            rp_backing = None
            st_rp_blk = 0
            st_rp_tok = 0

    qkv = _contig(_as_jt(qk_or_tok_k))
    if qkv.ndim != 2 or str(qkv.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(f"acl_qsa_prefill_uac requires 2D bfloat16 qk/k, got {qkv.shape} {qkv.dtype}")
    T = int(qkv.shape[0])
    if T == 0:
        return None
    if int(qkv.shape[1]) != int(row_stride) or int(k_col_off) < 0 or int(k_col_off) + 128 > int(row_stride) or (int(k_col_off) % 16) != 0 or (int(row_stride) % 16) != 0:
        raise ValueError(f"acl_qsa_prefill_uac invalid row_stride={row_stride} k_col_off={k_col_off} for shape={qkv.shape}")
    csv = _contig(_as_jt(cos_sin_cache))
    cs_dt = str(csv.dtype).removeprefix("torch.")
    if csv.ndim != 2 or int(csv.shape[0]) <= 0 or int(csv.shape[1]) != 64 or cs_dt not in ("float32", "bfloat16"):
        raise ValueError(f"acl_qsa_prefill_uac invalid cos_sin_cache: {csv.shape} {csv.dtype}")
    pv = _as_jt(positions)
    if pv.ndim == 1:
        if int(pv.shape[0]) < T:
            raise ValueError(f"acl_qsa_prefill_uac positions too short: {pv.shape} < {T}")
        if int(pv.shape[0]) != T:
            pv = pv[:T]
    elif pv.ndim == 2 and int(pv.shape[0]) == 3:
        if int(pv.shape[1]) < T:
            raise ValueError(f"acl_qsa_prefill_uac 2D positions too short: {pv.shape} < {T}")
        if int(pv.shape[1]) != T:
            pv = pv[:, :T]
    else:
        raise ValueError(f"acl_qsa_prefill_uac unsupported positions shape: {pv.shape}")
    if str(pv.dtype).removeprefix("torch.") != "int64":
        pv = pv.int64()
    pv = _contig(pv)
    kwv = _contig(_as_jt(k_norm_w))
    if str(kwv.dtype).removeprefix("torch.") != "bfloat16" or int(kwv.numel()) != 128:
        raise ValueError(f"acl_qsa_prefill_uac invalid k_weight: {kwv.shape} {kwv.dtype}")
    rkv = _as_jt(rk_backing)
    if has_rc and rp_in_rk_byte_off < 0:
        rpv = _as_jt(rp_backing)
        if str(rpv.dtype).removeprefix("torch.") != "int64":
            raise ValueError("acl_qsa_prefill_uac separate rope_position_cache must be int64")
    else:
        rpv = _get_sfa_zero("rp_dummy_i64", (3,))
    ckv = _as_jt(comp_key_cache)
    if str(rkv.dtype).removeprefix("torch.") != "bfloat16" or str(ckv.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(f"acl_qsa_prefill_uac caches must be bfloat16, got {rkv.dtype} / {ckv.dtype}")

    rbt = _contig(_as_jt(raw_bt).int32())
    t2r_v = _contig(_as_jt(t2r).int32().reshape((-1,)))
    qsl_v = _contig(_as_jt(qsl).int32().reshape((-1,)))
    lpos_v = _as_jt(raw_lpos).reshape((-1,))
    if str(lpos_v.dtype).removeprefix("torch.") != "int64":
        lpos_v = lpos_v.int64()
    lpos_v = _contig(lpos_v)
    rsl_v = _as_jt(raw_slots).reshape((-1,))
    if str(rsl_v.dtype).removeprefix("torch.") != "int64":
        rsl_v = rsl_v.int64()
    rsl_v = _contig(rsl_v)
    csl_v = _as_jt(comp_slots).reshape((-1,))
    if str(csl_v.dtype).removeprefix("torch.") != "int64":
        csl_v = csl_v.int64()
    csl_v = _contig(csl_v)

    num_reqs = int(rbt.shape[0]) if rbt.ndim == 2 else 0
    if (rbt.ndim != 2 or num_reqs <= 0 or int(rbt.shape[1]) < 1
            or int(qsl_v.shape[0]) < num_reqs + 1
            or int(t2r_v.shape[0]) < T or int(lpos_v.shape[0]) < T
            or int(rsl_v.shape[0]) < T or int(csl_v.shape[0]) < T):
        raise ValueError("acl_qsa_prefill_uac invalid metadata shapes")

    NB_r = int(raw_key_cache.shape[0])
    pos_ndim = int(pv.ndim)
    if mrope_section is not None and len(mrope_section) >= 3:
        S1, S2 = int(mrope_section[1]), int(mrope_section[2])
    else:
        S1, S2 = 0, 0
    inter = 1 if mrope_interleaved else 0
    cs_is_bf16 = 1 if cs_dt == "bfloat16" else 0
    st_ck_blk = int(comp_key_cache.stride(0))
    st_ck_tok = int(comp_key_cache.stride(1))
    nbr_dyn = (int(rkv.shape[0]) == NB_r)
    nbr_expr_c = "static_cast<int32_t>(in4->shape[0])" if nbr_dyn else str(NB_r)
    nbr_expr_t = "static_cast<int32_t>(in2->shape[0])" if nbr_dyn else str(NB_r)

    kkey_c = (
        "pf_uac_comp", int(row_stride), int(k_col_off), -1 if nbr_dyn else NB_r,
        pos_ndim, S1, S2, inter, cs_is_bf16, int(has_rc), float(eps),
        st_rk_blk, st_rk_tok, st_rp_blk, st_rp_tok, st_ck_blk, st_ck_tok, rp_in_rk_byte_off,
    )
    src_c = _SRC_CACHE.get(kkey_c)
    if src_c is None:
        src_c = f"""
            auto fn = jt_qsa_prefill_uac_comp_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t cs_rows = static_cast<int32_t>(in1->shape[0]);
            int32_t NB_r = {nbr_expr_c};
            int32_t NB_c = static_cast<int32_t>(in6->shape[0]);
            int32_t PS_c = static_cast<int32_t>(in6->shape[1]);
            int32_t num_reqs = static_cast<int32_t>(in7->shape[0]);
            int64_t st_bt_req = static_cast<int64_t>(in7->shape[1]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p,
               in7_p, in8_p, in9_p, in10_p, in11_p,
               T, {int(row_stride)}, {int(k_col_off)}, num_reqs, NB_r, NB_c, PS_c, cs_rows,
               {pos_ndim}, {S1}, {S2}, {inter}, {cs_is_bf16}, {int(has_rc)}, {float(eps):.9g}f,
               {st_rk_blk}LL, {st_rk_tok}LL, {st_rp_blk}LL, {st_rp_tok}LL,
               {st_ck_blk}LL, {st_ck_tok}LL, st_bt_req, {rp_in_rk_byte_off}LL,
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[kkey_c] = src_c

    dep_comp = jt.code(
        [(1,)], ["int8"],
        [qkv, csv, pv, kwv, rkv, rpv, ckv, rbt, t2r_v, qsl_v, lpos_v, csl_v],
        cuda_header=_HOST_HEADER, cuda_src=src_c, backend="acl",
    )[0]

    kkey_t = (
        "pf_uac_tail", int(row_stride), int(k_col_off), -1 if nbr_dyn else NB_r,
        pos_ndim, int(has_rc),
        st_rk_blk, st_rk_tok, st_rp_blk, st_rp_tok, rp_in_rk_byte_off,
    )
    src_t = _SRC_CACHE.get(kkey_t)
    if src_t is None:
        src_t = f"""
            auto fn = jt_qsa_prefill_uac_tail_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t NB_r = {nbr_expr_t};
            fn(in0_p, in1_p, in2_p, in3_p, in4_p,
               T, {int(row_stride)}, {int(k_col_off)}, NB_r, {pos_ndim}, {int(has_rc)},
               {st_rk_blk}LL, {st_rk_tok}LL, {st_rp_blk}LL, {st_rp_tok}LL, {rp_in_rk_byte_off}LL,
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[kkey_t] = src_t

    dep_raw = jt.code(
        [(1,)], ["int8"],
        [qkv, pv, rkv, rpv, rsl_v, dep_comp],
        cuda_header=_HOST_HEADER, cuda_src=src_t, backend="acl",
    )[0]

    from .triton_attn import _record_captured_side_effect
    if _record_captured_side_effect(dep_raw):
        _record_captured_side_effect(dep_comp)
        _CACHE_DEP_TOKENS[id(comp_key_cache)] = dep_comp
        _CACHE_DEP_TOKENS[id(raw_key_cache)] = dep_raw
        _CACHE_DEP_TOKENS[id(rk_backing)] = dep_raw
        if has_rc:
            _CACHE_DEP_TOKENS[id(rope_position_cache)] = dep_raw
    else:
        _CACHE_DEP_TOKENS.pop(id(comp_key_cache), None)
        _CACHE_DEP_TOKENS.pop(id(raw_key_cache), None)
        _CACHE_DEP_TOKENS.pop(id(rk_backing), None)
        if has_rc:
            _CACHE_DEP_TOKENS.pop(id(rope_position_cache), None)
        # Single non-blocking async submit flushes Phase 1 (comp) then Phase 2 (tail) in stream order!
        jt.sync([dep_raw], False)
    return dep_comp


def acl_qsa_qnorm_rope_gather_r64(
    qk,
    cos_sin_cache,
    positions,
    q_norm_w,
    q_src_map=None,
    *,
    H_idx: int = 4,
    eps: float = 1e-6,
    mrope_section=None,
    mrope_interleaved: bool = False,
) -> jt.Var:
    """Fused Q GemmaRMSNorm + M-RoPE + optional sparse LightningIndexer gather."""
    qkv = _contig(_as_jt(qk))
    if qkv.ndim != 2 or str(qkv.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(f"acl_qsa_qnorm_rope_gather_r64 requires 2D bfloat16 qk, got {qkv.shape} {qkv.dtype}")
    T = int(qkv.shape[0])
    H = int(H_idx)
    qk_stride = int(qkv.shape[1])
    if H < 1 or H > 8 or qk_stride < H * 128 or (qk_stride % 16) != 0:
        raise ValueError(f"acl_qsa_qnorm_rope_gather_r64 invalid H={H} qk_stride={qk_stride}")
    csv = _contig(_as_jt(cos_sin_cache))
    cs_dt = str(csv.dtype).removeprefix("torch.")
    if csv.ndim != 2 or int(csv.shape[0]) <= 0 or int(csv.shape[1]) != 64 or cs_dt not in ("float32", "bfloat16"):
        raise ValueError(f"acl_qsa_qnorm_rope_gather_r64 invalid cos_sin_cache: {csv.shape} {csv.dtype}")
    pv = _as_jt(positions)
    if pv.ndim == 1:
        if int(pv.shape[0]) < T:
            raise ValueError(f"acl_qsa_qnorm_rope_gather_r64 positions too short: {pv.shape} < {T}")
        if int(pv.shape[0]) != T:
            pv = pv[:T]
    elif pv.ndim == 2 and int(pv.shape[0]) == 3:
        if int(pv.shape[1]) < T:
            raise ValueError(f"acl_qsa_qnorm_rope_gather_r64 2D positions too short: {pv.shape} < {T}")
        if int(pv.shape[1]) != T:
            pv = pv[:, :T]
    else:
        raise ValueError(f"acl_qsa_qnorm_rope_gather_r64 unsupported positions shape: {pv.shape}")
    if str(pv.dtype).removeprefix("torch.") != "int64":
        pv = pv.int64()
    pv = _contig(pv)
    qwv = _contig(_as_jt(q_norm_w))
    if str(qwv.dtype).removeprefix("torch.") != "bfloat16" or int(qwv.numel()) != 128:
        raise ValueError(f"acl_qsa_qnorm_rope_gather_r64 invalid q_weight: {qwv.shape} {qwv.dtype}")

    if q_src_map is not None:
        qmap_v = _contig(_as_jt(q_src_map).int32().reshape((-1,)))
        M_out = int(qmap_v.shape[0])
        use_map = 1
    else:
        qmap_v = _get_sfa_neg1_i32(1, 1).reshape((1,))
        M_out = T
        use_map = 0
    if M_out == 0:
        return jt.empty((0, H, 128), dtype="bfloat16")

    pos_ndim = int(pv.ndim)
    if mrope_section is not None and len(mrope_section) >= 3:
        S1, S2 = int(mrope_section[1]), int(mrope_section[2])
    else:
        S1, S2 = 0, 0
    inter = 1 if mrope_interleaved else 0
    cs_is_bf16 = 1 if cs_dt == "bfloat16" else 0

    kkey = ("qnorm_rope_gather", H, qk_stride, pos_ndim, S1, S2, inter, cs_is_bf16, use_map, float(eps))
    src = _SRC_CACHE.get(kkey)
    if src is None:
        src = f"""
            auto fn = jt_qsa_qnorm_rope_gather_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in0->shape[0]);
            int32_t M_out = static_cast<int32_t>(out0->shape[0]);
            int32_t cs_rows = static_cast<int32_t>(in1->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p,
               T, M_out, {H}, {qk_stride}, cs_rows,
               {pos_ndim}, {S1}, {S2}, {inter}, {cs_is_bf16}, {use_map}, {float(eps):.9g}f,
               jt_qsa_nblk(M_out), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[kkey] = src
    return jt.code(
        [(M_out, H, 128)], ["bfloat16"],
        [qkv, csv, pv, qwv, qmap_v],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def acl_qsa_oi_to_blk513(
    oi: jt.Var,
    src_map: jt.Var,
    logpos: jt.Var,
    seqlens: jt.Var,
    tok2req: jt.Var,
    block_topk: int,
    compress_ratio: int,
) -> jt.Var:
    """Fused LightningIndexer un-permute + dense fill + make_blk513 in ONE 40-AIV pass."""
    btk = int(block_topk)
    cr = int(compress_ratio)
    if btk <= 0 or btk > 2048 or cr <= 0:
        raise ValueError(f"acl_qsa_oi_to_blk513 invalid block_topk={btk} compress_ratio={cr}")
    oi_j = _contig(_as_jt(oi).int32())
    if oi_j.ndim != 2 or int(oi_j.shape[1]) != btk:
        raise ValueError(f"acl_qsa_oi_to_blk513 invalid oi shape {oi_j.shape} for block_topk={btk}")
    sm_j = _contig(_as_jt(src_map).int32().reshape((-1,)))
    lp_j = _contig(_as_jt(logpos).int32().reshape((-1,)))
    sl_j = _contig(_as_jt(seqlens).int32().reshape((-1,)))
    t2r_j = _contig(_as_jt(tok2req).int32().reshape((-1,)))
    T = int(sm_j.shape[0])
    out_w = btk + 1
    if T == 0:
        return jt.empty((0, out_w), dtype="int32")
    if int(lp_j.shape[0]) < T or int(t2r_j.shape[0]) < T or int(sl_j.shape[0]) <= 0:
        raise ValueError("acl_qsa_oi_to_blk513 metadata shorter than src_map")
    kkey = ("oi_to_blk513", btk, cr)
    src = _SRC_CACHE.get(kkey)
    if src is None:
        src = f"""
            auto fn = jt_qsa_oi_to_blk513_fn();
            CHECK(fn != nullptr);
            int32_t T = static_cast<int32_t>(in1->shape[0]);
            int32_t M_oi = static_cast<int32_t>(in0->shape[0]);
            int32_t num_reqs = static_cast<int32_t>(in3->shape[0]);
            fn(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p,
               T, M_oi, num_reqs, {btk}, {cr},
               jt_qsa_nblk(T), acl_current_stream());
            acl_ascendc_maybe_sync();
        """
        _SRC_CACHE[kkey] = src
    return jt.code(
        [(T, out_w)], ["int32"],
        [oi_j, sm_j, lp_j, sl_j, t2r_j],
        cuda_header=_HOST_HEADER, cuda_src=src, backend="acl",
    )[0]


def _validate_qsa_comp_page_table(
    pt_np,
    sl_np,
    req_ids,
    cr: int,
    block_topk: int,
    comp_page_size: int,
    num_comp_blocks: int,
    *,
    check_all_nonempty: bool = False,
) -> None:
    """Validate compressed page-table width and active physical page bounds on CPU (zero D2H)."""
    if comp_page_size <= 0 or pt_np is None or sl_np is None:
        return
    pt_width = int(pt_np.shape[1])
    for req in req_ids:
        if req < 0 or req >= len(sl_np):
            continue
        n_comp = int(sl_np[req]) // int(cr)
        if check_all_nonempty:
            n_comp = max(1, n_comp)
        elif n_comp <= int(block_topk):
            continue
        need_pages = (n_comp + comp_page_size - 1) // comp_page_size
        if need_pages > pt_width:
            raise ValueError(
                f"QSA compressed page_table width {pt_width} < required {need_pages} "
                f"for seq_len={int(sl_np[req])} (n_comp={n_comp}, page_size={comp_page_size})"
            )
        if num_comp_blocks > 0 and need_pages > 0:
            active_pages = pt_np[req, :need_pages]
            p_min = int(active_pages.min())
            p_max = int(active_pages.max())
            if p_min < 0 or p_max >= num_comp_blocks:
                raise ValueError(
                    f"QSA compressed page_table active pages [{p_min}, {p_max}] "
                    f"out of range [0, {num_comp_blocks}) for req {req}"
                )


def _get_or_build_qsa_li_plan(
    hm,
    page_table,
    T: int,
    B: int,
    block_topk: int,
    cr: int,
    H: int,
    *,
    comp_page_size: int | None = None,
    num_comp_blocks: int | None = None,
):
    """Build and cache step-invariant LightningIndexer routing tensors across all QSA layers."""
    import numpy as _np
    if T <= 0 or B <= 0 or block_topk <= 0 or cr <= 0:
        return None
    if hm is None or len(hm) < 8 or hm[4] is None:
        return None
    buf_id = hm[7]
    gen = hm[0]
    if _QSA_BUF_GEN.get(buf_id) != gen:
        return None
    pt_vptr = getattr(_as_jt(page_table), "var_ptr", None)
    pt_bt_obj = getattr(page_table, "_acl_bt_obj", None)
    pt_id_ok = (
        hm[5] == id(page_table)
        or (len(hm) >= 9 and hm[8] is not None and pt_vptr is not None and hm[8] == pt_vptr)
        or (len(hm) >= 10 and hm[9] is not None and pt_bt_obj is not None and hm[9] is pt_bt_obj)
    )
    if not pt_id_ok:
        return None
    t2r_np, qpos_np, sl_np, pt_np = hm[1:5]
    if (len(t2r_np) != T or len(qpos_np) != T or len(sl_np) != B
            or int(pt_np.shape[0]) != B or int(pt_np.shape[1]) != int(page_table.shape[1])):
        return None

    ps_c = int(comp_page_size) if (comp_page_size is not None and int(comp_page_size) > 0) else 0
    nb_c = int(num_comp_blocks) if (num_comp_blocks is not None and int(num_comp_blocks) > 0) else 0
    sig = (gen, id(page_table), pt_vptr, int(T), int(B), int(block_topk), int(cr), int(H), ps_c, nb_c)
    cached = _QSA_STEP_LI_PLAN_CACHE.get(buf_id)
    if cached is not None and cached[0] == sig:
        return cached[1]

    try:
        runs = _qsa_group_runs_np(t2r_np, T, B, "_get_or_build_qsa_li_plan")
    except ValueError:
        return None

    # Validate compressed page table across ALL sparse requests up front (before any fallback break).
    if ps_c > 0:
        _validate_qsa_comp_page_table(
            pt_np, sl_np, [req for req, _, _ in runs if req != -1], cr, block_topk, ps_c, nb_c,
        )

    oi_src_map = _np.full(T, -1, dtype=_np.int32)
    q_src_parts = []
    aq_list = []
    ak_list = []
    b_reqs = []
    aq_acc = 0
    out_off = 0
    has_fallback = False

    for req, r_start, r_end in runs:
        Tq = r_end - r_start
        if req == -1:
            continue
        n_comp = int(sl_np[req]) // cr
        if n_comp <= block_topk:
            continue
        if Tq == 1 and int(qpos_np[r_start]) == int(sl_np[req]) - 1:
            q_src_parts.append(_np.array([r_start], dtype=_np.int32))
            oi_src_map[r_start] = out_off
            aq_acc += 1
            aq_list.append(aq_acc)
            ak_list.append(n_comp)
            b_reqs.append(req)
            out_off += 1
            continue

        qpos_req = qpos_np[r_start:r_end]
        vis_all = (qpos_req + 1) // cr
        sparse_mask = vis_all > block_topk
        if not bool(sparse_mask.any()):
            continue
        first_sp = int(sparse_mask.argmax())
        qpos_sp = qpos_req[first_sp:]
        vis_sp = vis_all[first_sp:]
        M_sp = Tq - first_sp
        contig_qpos = (
            M_sp > 0
            and int(qpos_sp[-1]) - int(qpos_sp[0]) == M_sp - 1
            and bool(_np.array_equal(qpos_sp, _np.arange(int(qpos_sp[0]), int(qpos_sp[0]) + M_sp, dtype=qpos_sp.dtype)))
        )
        if not (contig_qpos and int(vis_sp[-1]) <= n_comp and int(vis_sp[0]) > block_topk):
            has_fallback = True
            break
        base_tok = r_start + first_sp
        k = M_sp // cr
        rem = M_sp - k * cr
        if k > 0:
            idx_grid = (base_tok + _np.arange(k * cr, dtype=_np.int32).reshape((k, cr))).T.reshape(-1)
            q_src_parts.append(_np.ascontiguousarray(idx_grid, dtype=_np.int32))
            m_ar = _np.arange(k * cr, dtype=_np.int32)
            oi_src_map[base_tok : base_tok + k * cr] = out_off + (m_ar % cr) * k + (m_ar // cr)
            for r_mod in range(cr):
                aq_acc += k
                aq_list.append(aq_acc)
                ak_list.append(int(vis_sp[r_mod + cr * (k - 1)]))
                b_reqs.append(req)
            out_off += k * cr
        if rem > 0:
            rem_base = base_tok + k * cr
            q_src_parts.append(_np.arange(rem_base, rem_base + rem, dtype=_np.int32))
            oi_src_map[rem_base : rem_base + rem] = _np.arange(out_off, out_off + rem, dtype=_np.int32)
            for j in range(k * cr, M_sp):
                aq_acc += 1
                aq_list.append(aq_acc)
                ak_list.append(int(vis_sp[j]))
                b_reqs.append(req)
            out_off += rem

    if has_fallback:
        plan = {"has_fallback": True}
    else:
        oi_src_j = jt.array(oi_src_map)
        to_sync = [oi_src_j]
        if out_off > 0:
            q_src_np = q_src_parts[0] if len(q_src_parts) == 1 else _np.concatenate(q_src_parts, axis=0)
            q_src_j = jt.array(_np.ascontiguousarray(q_src_np, dtype=_np.int32))
            aq_j = jt.array(_np.asarray(aq_list, dtype=_np.int32))
            ak_j = jt.array(_np.asarray(ak_list, dtype=_np.int32))
            pt_all_j = jt.array(_np.ascontiguousarray(pt_np[b_reqs], dtype=_np.int32))
            to_sync.extend([q_src_j, aq_j, ak_j, pt_all_j])
        else:
            q_src_j = aq_j = ak_j = pt_all_j = None
        jt.sync(to_sync, False)
        plan = {
            "has_fallback": False,
            "total_q": int(out_off),
            "q_src_map": q_src_j,
            "oi_src_map": oi_src_j,
            "aq": aq_j,
            "ak": ak_j,
            "pt_all": pt_all_j,
        }
    if len(_QSA_STEP_LI_PLAN_CACHE) > 8:
        _QSA_STEP_LI_PLAN_CACHE.clear()
    _QSA_STEP_LI_PLAN_CACHE[buf_id] = (sig, plan)
    return plan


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
    key_state_cls = getattr(module, "QSAKeyStateCache", None)
    if key_state_cls is not None and hasattr(key_state_cls, "bind_kv_cache"):
        orig_bind_kv = key_state_cls.bind_kv_cache
        def acl_bind_kv_cache(self, kv_cache):
            orig_bind_kv(self, kv_cache)
            backing = getattr(self, "kv_cache", None)
            self._acl_backing_verified = None
            if backing is not None and _is_contiguous_tensor(backing):
                kc = getattr(self, "key_cache", None)
                rpc = getattr(self, "rope_position_cache", None)
                off_bf16 = int(getattr(self, "rope_position_offset", 0))
                if kc is not None and _validate_qsa_backing_views(kc, rpc, backing, off_bf16):
                    kc_ok = _register_qsa_cache_backing(kc, backing, 0)
                    rp_ok = True if rpc is None else _register_qsa_cache_backing(rpc, backing, off_bf16 * 2)
                    if kc_ok and rp_ok:
                        self._acl_backing_verified = (backing, kc, rpc, off_bf16)
        set_attr(key_state_cls, "bind_kv_cache", acl_bind_kv_cache)

    def _check_fused_cache_eligibility(self, raw_kc, raw_rpc, raw_backing, comp_kc, cs_cache, pos_slice, num_tokens):
        _use_direct_contig = (
            _is_contiguous_tensor(raw_kc)
            and (raw_rpc is None or _is_contiguous_tensor(raw_rpc))
        )
        _use_backing = False
        if not _use_direct_contig:
            _cur_off = int(getattr(self.raw_key_cache, "rope_position_offset", 0))
            _bv = getattr(self.raw_key_cache, "_acl_backing_verified", None)
            if (isinstance(_bv, tuple) and len(_bv) == 4
                    and _bv[0] is raw_backing and _bv[1] is raw_kc and _bv[2] is raw_rpc
                    and _bv[3] == _cur_off
                    and _validate_qsa_backing_views(raw_kc, raw_rpc, raw_backing, _cur_off)):
                _use_backing = True
            elif (_bv is not False
                    and _validate_qsa_backing_views(raw_kc, raw_rpc, raw_backing, _cur_off)):
                from .triton_attn import _CAPTURED_SIDE_EFFECTS
                if _CAPTURED_SIDE_EFFECTS is None:
                    if (_register_qsa_cache_backing(raw_kc, raw_backing, 0)
                            and (raw_rpc is None or _register_qsa_cache_backing(raw_rpc, raw_backing, _cur_off * 2))):
                        self.raw_key_cache._acl_backing_verified = (raw_backing, raw_kc, raw_rpc, _cur_off)
                        _use_backing = True
                    else:
                        self.raw_key_cache._acl_backing_verified = False
        base_ok = (
            num_tokens > 0
            and int(self.compress_ratio) == 4
            and int(self.index_head_dim) == 128
            and int(self.index_kv_heads) == 1
            and int(getattr(self.rotary_emb, "rotary_dim", 0)) == 64
            and getattr(self.rotary_emb, "is_neox_style", True)
            and cs_cache is not None and int(cs_cache.shape[-1]) == 64
            and ((pos_slice.ndim == 1 and int(pos_slice.shape[0]) >= num_tokens)
                 or (pos_slice.ndim == 2 and int(pos_slice.shape[0]) == 3 and int(pos_slice.shape[1]) >= num_tokens))
            and str(cs_cache.dtype).removeprefix("torch.") in ("float32", "bfloat16")
            and str(self.k_layernorm.weight.dtype).removeprefix("torch.") == "bfloat16"
            and str(raw_kc.dtype).removeprefix("torch.") == "bfloat16"
            and str(comp_kc.dtype).removeprefix("torch.") == "bfloat16"
            and raw_kc.ndim == 4 and int(raw_kc.shape[0]) > 0 and tuple(int(d) for d in raw_kc.shape[1:]) == (4, 1, 128)
            and comp_kc.ndim == 4 and int(comp_kc.shape[0]) > 0 and int(comp_kc.shape[1]) > 0 and tuple(int(d) for d in comp_kc.shape[2:]) == (1, 128)
            and (raw_rpc is None or (raw_rpc.ndim == 4 and int(raw_rpc.shape[0]) >= int(raw_kc.shape[0]) and tuple(int(d) for d in raw_rpc.shape[1:]) == (4, 1, 3) and str(raw_rpc.dtype).removeprefix("torch.") == "int64"))
            and (_use_direct_contig or _use_backing)
            and _is_contiguous_tensor(comp_kc)
        )
        return base_ok, _use_backing

    idx_cls = getattr(module, "QSAIndexer", None) or getattr(module, "Qwen4ExpQSAIndexer", None)
    if idx_cls is not None and hasattr(idx_cls, "_update_and_compress"):
        orig_uac = idx_cls._update_and_compress
        def acl_update_and_compress(self, token_k, positions, raw_metadata, compressed_metadata):
            num_tokens = int(raw_metadata.num_actual_tokens)
            raw_kc = self.raw_key_cache.key_cache
            raw_rpc = self.raw_key_cache.rope_position_cache
            raw_backing = getattr(self.raw_key_cache, "kv_cache", None)
            comp_kc = self.compressed_key_cache.kv_cache
            cs_cache = getattr(self.rotary_emb, "cos_sin_cache", None)
            pos_slice = positions[..., :num_tokens]
            base_ok, _use_backing = _check_fused_cache_eligibility(
                self, raw_kc, raw_rpc, raw_backing, comp_kc, cs_cache, pos_slice, num_tokens,
            )
            if (os.environ.get("JITTOR_VLLM_ACL_QSA_FUSED_PREFILL", "1") != "0"
                    and base_ok
                    and str(token_k.dtype).removeprefix("torch.") == "bfloat16"
                    and int(token_k.shape[0]) >= num_tokens
                    and raw_metadata.block_table.ndim == 2
                    and int(raw_metadata.block_table.shape[0]) > 0
                    and int(raw_metadata.block_table.shape[1]) >= 1
                    and int(raw_metadata.query_start_loc.numel()) >= int(raw_metadata.block_table.shape[0]) + 1
                    and int(raw_metadata.token_to_req.numel()) >= num_tokens
                    and int(raw_metadata.logical_positions.numel()) >= num_tokens
                    and int(raw_metadata.slot_mapping.numel()) >= num_tokens
                    and int(compressed_metadata.slot_mapping.numel()) >= num_tokens):
                acl_qsa_prefill_uac(
                    token_k[:num_tokens].reshape(num_tokens, 128),
                    cs_cache,
                    pos_slice,
                    self.k_layernorm.weight,
                    raw_kc,
                    raw_rpc,
                    comp_kc,
                    raw_metadata.block_table,
                    raw_metadata.token_to_req[:num_tokens],
                    raw_metadata.query_start_loc,
                    raw_metadata.logical_positions[:num_tokens],
                    raw_metadata.slot_mapping[:num_tokens],
                    compressed_metadata.slot_mapping[:num_tokens],
                    row_stride=128,
                    k_col_off=0,
                    eps=float(self.k_layernorm.variance_epsilon),
                    mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                    mrope_interleaved=bool(getattr(self.rotary_emb, "mrope_interleaved", False)),
                    raw_backing_cache=raw_backing if _use_backing else None,
                    rope_pos_offset_bf16=int(getattr(self.raw_key_cache, "rope_position_offset", -1)) if _use_backing else -1,
                    verified_backing=_use_backing,
                )
                return
            return orig_uac(self, token_k, positions, raw_metadata, compressed_metadata)
        set_attr(idx_cls, "_update_and_compress", acl_update_and_compress)

        orig_idx_fwd = idx_cls.forward
        def acl_idx_forward(self, hidden_states, positions, out=None):
            metadata = self._metadata()
            if metadata is None:
                return orig_idx_fwd(self, hidden_states, positions, out=out)
            raw_metadata, compressed_metadata = metadata
            num_tokens = int(raw_metadata.num_actual_tokens)
            raw_kc = self.raw_key_cache.key_cache
            raw_rpc = self.raw_key_cache.rope_position_cache
            raw_backing = getattr(self.raw_key_cache, "kv_cache", None)
            comp_kc = self.compressed_key_cache.kv_cache
            cs_cache = getattr(self.rotary_emb, "cos_sin_cache", None)
            pos_slice = positions[..., :num_tokens]
            base_ok, _use_backing = _check_fused_cache_eligibility(
                self, raw_kc, raw_rpc, raw_backing, comp_kc, cs_cache, pos_slice, num_tokens,
            )
            q_norm_bf16 = (str(self.q_layernorm.weight.dtype).removeprefix("torch.") == "bfloat16")
            raw_bt_ok = (
                raw_metadata.block_table.ndim == 2
                and int(raw_metadata.block_table.shape[0]) > 0
                and int(raw_metadata.block_table.shape[1]) >= 1
                and int(raw_metadata.logical_positions.numel()) >= num_tokens
                and int(raw_metadata.slot_mapping.numel()) >= num_tokens
                and int(compressed_metadata.slot_mapping.numel()) >= num_tokens
            )
            # 1-kernel fused decode pre-indexer (100% ACLGraph-capturable!)
            # Require positive pure-decode confirmation: either active ACLGraph capture
            # (where _ReplayModel verified pure decode) or fresh host metadata with hm[6]==True.
            # Missing/stale metadata outside capture falls through safely to the fused mixed/prefill path.
            _kg_pre = int(getattr(getattr(jt, "flags", None), "keep_graph", 0) or 0)
            _hm_pure_dec_ok = (
                _kg_pre == 2
                or bool(getattr(raw_metadata, "_acl_replay_pure_decode", False))
            )
            if not _hm_pure_dec_ok:
                for _m_chk in (raw_metadata, compressed_metadata):
                    _hm_c = getattr(getattr(_m_chk, "token_to_req", None), "_acl_qsa_host_meta", None)
                    if (isinstance(_hm_c, tuple) and len(_hm_c) >= 8
                            and _hm_c[0] == _QSA_BUF_GEN.get(_hm_c[7])
                            and len(_hm_c[1]) == num_tokens):
                        _hm_pure_dec_ok = bool(_hm_c[6])
                        break
            if (os.environ.get("JITTOR_VLLM_ACL_QSA_FUSED_PRE_IDX", "1") != "0"
                    and _hm_pure_dec_ok
                    and base_ok and q_norm_bf16 and raw_bt_ok
                    and float(self.q_layernorm.variance_epsilon) == float(self.k_layernorm.variance_epsilon)
                    and int(raw_metadata.block_table.shape[0]) == num_tokens
                    and int(raw_metadata.query_start_loc.numel()) == num_tokens + 1
                    and int(raw_metadata.logical_positions.numel()) == num_tokens):
                qk, _ = self.index_qk_proj(hidden_states[:num_tokens])
                need_q = not bool(self.skip_topk)
                q = acl_qsa_pre_indexer_decode(
                    qk,
                    cs_cache,
                    pos_slice,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    raw_kc,
                    raw_rpc,
                    comp_kc,
                    raw_metadata.block_table,
                    raw_metadata.logical_positions,
                    raw_metadata.slot_mapping[:num_tokens],
                    compressed_metadata.slot_mapping[:num_tokens],
                    H_idx=int(self.index_n_heads),
                    eps=float(self.q_layernorm.variance_epsilon),
                    mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                    mrope_interleaved=bool(getattr(self.rotary_emb, "mrope_interleaved", False)),
                    need_q=need_q,
                    raw_backing_cache=raw_backing if _use_backing else None,
                    rope_pos_offset_bf16=int(getattr(self.raw_key_cache, "rope_position_offset", -1)) if _use_backing else -1,
                    verified_backing=_use_backing,
                )
                if self.skip_topk:
                    if out is None:
                        raise RuntimeError("QSA top-k reuse requires an output buffer")
                    return out
                return self._select(q, compressed_metadata, out)

            # Fused prefill/mixed indexer path (replaces ~30 ops/layer with 5 AscendC/CANN launches!)
            H_idx = int(self.index_n_heads)
            if (os.environ.get("JITTOR_VLLM_ACL_QSA_FUSED_PREFILL", "1") != "0"
                    and base_ok and q_norm_bf16 and raw_bt_ok
                    and 1 <= H_idx <= 8
                    and int(getattr(getattr(jt, "flags", None), "keep_graph", 0) or 0) == 0
                    and int(raw_metadata.query_start_loc.numel()) >= int(raw_metadata.block_table.shape[0]) + 1
                    and int(raw_metadata.token_to_req.numel()) >= num_tokens):
                import torch as _torch
                qk, _ = self.index_qk_proj(hidden_states[:num_tokens])
                mrope_sec = getattr(self.rotary_emb, "mrope_section", None)
                mrope_inter = bool(getattr(self.rotary_emb, "mrope_interleaved", False))
                hm_chk = getattr(compressed_metadata.token_to_req, "_acl_qsa_host_meta", None)
                cs_rows_chk = int(cs_cache.shape[0])
                if cs_rows_chk <= 0:
                    raise ValueError(f"QSA indexer requires non-empty cos_sin_cache, got {cs_cache.shape}")
                import numpy as _np
                t2r_chk = qpos_chk = sl_chk = None
                _hm_gen = None
                if (hm_chk is not None and len(hm_chk) >= 8
                        and _QSA_BUF_GEN.get(hm_chk[7]) == hm_chk[0]):
                    t2r_chk, qpos_chk, sl_chk = hm_chk[1], hm_chk[2], hm_chk[3]
                    _hm_gen = ("hm", hm_chk[0])
                else:
                    # Fallback when host_meta is absent/stale: read metadata once per step on eager path
                    # so trailing padding and interior negative logical positions follow identical rules.
                    def _meta_tensor_sig(t):
                        if t is None:
                            return None
                        vp = getattr(t, "var_ptr", None)
                        vf = getattr(t, "_saved_storage_version", None)
                        ver = tuple(vf()) if callable(vf) else getattr(t, "_version", None)
                        return (id(t) if vp is None else vp, ver)
                    _fb_t2r = getattr(compressed_metadata, "token_to_req", None)
                    if _fb_t2r is None:
                        _fb_t2r = getattr(raw_metadata, "token_to_req", None)
                    _fb_qp = getattr(compressed_metadata, "logical_positions", None)
                    if _fb_qp is None:
                        _fb_qp = getattr(raw_metadata, "logical_positions", None)
                    _fb_sl = getattr(compressed_metadata, "seq_lens", None)
                    if _fb_sl is None:
                        _fb_sl = getattr(raw_metadata, "seq_lens", None)
                    _fb_key = (
                        num_tokens,
                        _meta_tensor_sig(_fb_t2r),
                        _meta_tensor_sig(_fb_qp),
                        _meta_tensor_sig(_fb_sl),
                    )
                    _fb_cached = getattr(compressed_metadata, "_acl_qsa_fb_meta_np", None)
                    if _fb_cached is not None and _fb_cached[0] == _fb_key:
                        t2r_chk, qpos_chk, sl_chk = _fb_cached[1]
                    else:
                        if _fb_t2r is not None and hasattr(_fb_t2r, "numpy"):
                            t2r_chk = _np.asarray(_fb_t2r.numpy()).reshape(-1)
                        if _fb_qp is not None and hasattr(_fb_qp, "numpy"):
                            qpos_chk = _np.asarray(_fb_qp.numpy()).reshape(-1)
                        if _fb_sl is not None and hasattr(_fb_sl, "numpy"):
                            sl_chk = _np.asarray(_fb_sl.numpy()).reshape(-1)
                        try:
                            compressed_metadata._acl_qsa_fb_meta_np = (_fb_key, (t2r_chk, qpos_chk, sl_chk))
                        except Exception:
                            pass
                    _hm_gen = ("fb", _fb_key)

                non_pad = None
                if (t2r_chk is not None and qpos_chk is not None
                        and len(qpos_chk) >= num_tokens and len(t2r_chk) >= num_tokens and num_tokens > 0):
                    t2r_s = t2r_chk[:num_tokens]
                    qp_s = qpos_chk[:num_tokens]
                    # Trailing padding emitted by the builder has contiguous suffix (t2r==0, qpos==-1)
                    # or explicit t2r==-1; interior rows with t2r>=0 are ALWAYS active (never silently skipped).
                    eff_t = num_tokens
                    while eff_t > 0 and (int(t2r_s[eff_t - 1]) == -1 or (int(t2r_s[eff_t - 1]) == 0 and int(qp_s[eff_t - 1]) == -1)):
                        eff_t -= 1
                    non_pad = _np.zeros(num_tokens, dtype=_np.bool_)
                    if eff_t > 0:
                        non_pad[:eff_t] = (t2r_s[:eff_t] != -1)
                    if bool(non_pad.any()):
                        act_req = t2r_s[non_pad]
                        r_min = int(act_req.min())
                        r_max = int(act_req.max())
                        if sl_chk is not None:
                            if r_min < 0 or r_max >= len(sl_chk):
                                raise ValueError(
                                    f"QSA indexer token_to_req [{r_min}, {r_max}] out of range [0, {len(sl_chk)})"
                                )
                        elif r_min < 0:
                            raise ValueError(f"QSA indexer negative token_to_req {r_min}")
                        act_qp = qp_s[non_pad]
                        qp_min = int(act_qp.min())
                        qp_max = int(act_qp.max())
                        if qp_min < 0 or qp_max >= cs_rows_chk:
                            raise ValueError(
                                f"QSA indexer positions [{qp_min}, {qp_max}] out of cos_sin_cache rows [0, {cs_rows_chk})"
                            )
                        if sl_chk is not None and bool((act_qp >= sl_chk[act_req]).any()):
                            raise ValueError("QSA indexer logical position exceeds request seq_len")
                if sl_chk is not None and len(sl_chk) > 0 and int(sl_chk.max()) > cs_rows_chk:
                    raise ValueError(
                        f"QSA indexer max seq_len {int(sl_chk.max())} exceeds cos_sin_cache rows {cs_rows_chk}"
                    )
                # Also validate actual 1D/2D pos_slice coordinates (cached once per step on compressed_metadata,
                # keyed by parent `positions` identity/var_ptr+version so per-layer slices never re-read D2H).
                if num_tokens > 0 and hasattr(pos_slice, "numpy"):
                    pos_ver_fn = getattr(positions, "_saved_storage_version", None) or getattr(pos_slice, "_saved_storage_version", None)
                    pos_ver = tuple(pos_ver_fn()) if callable(pos_ver_fn) else getattr(positions, "_version", getattr(pos_slice, "_version", None))
                    pos_key_id = getattr(positions, "var_ptr", None)
                    if pos_key_id is None:
                        pos_key_id = id(positions)
                    ps_sig = (pos_key_id, tuple(int(d) for d in positions.shape), pos_ver, num_tokens, _hm_gen)
                    cached_pb = getattr(compressed_metadata, "_acl_qsa_pos_bounds", None)
                    if cached_pb is not None and cached_pb[0] == ps_sig:
                        ps_min, ps_max = cached_pb[1], cached_pb[2]
                    else:
                        ps_np = pos_slice.numpy()
                        if ps_np.ndim == 2 and ps_np.shape[1] >= num_tokens:
                            act_p = ps_np[:, :num_tokens][:, non_pad] if non_pad is not None else ps_np[:, :num_tokens]
                        elif ps_np.ndim == 1 and ps_np.shape[0] >= num_tokens:
                            act_p = ps_np[:num_tokens][non_pad] if non_pad is not None else ps_np[:num_tokens]
                        else:
                            act_p = ps_np
                        if act_p.size > 0:
                            ps_min, ps_max = int(act_p.min()), int(act_p.max())
                        else:
                            ps_min, ps_max = 0, -1
                        try:
                            compressed_metadata._acl_qsa_pos_bounds = (ps_sig, ps_min, ps_max)
                        except Exception:
                            pass
                    if ps_max >= ps_min and (ps_min < 0 or ps_max >= cs_rows_chk):
                        raise ValueError(
                            f"QSA indexer RoPE positions [{ps_min}, {ps_max}] out of cos_sin_cache rows [0, {cs_rows_chk})"
                        )
                acl_qsa_prefill_uac(
                    qk,
                    cs_cache,
                    pos_slice,
                    self.k_layernorm.weight,
                    raw_kc,
                    raw_rpc,
                    comp_kc,
                    raw_metadata.block_table,
                    raw_metadata.token_to_req[:num_tokens],
                    raw_metadata.query_start_loc,
                    raw_metadata.logical_positions[:num_tokens],
                    raw_metadata.slot_mapping[:num_tokens],
                    compressed_metadata.slot_mapping[:num_tokens],
                    row_stride=(H_idx + 1) * 128,
                    k_col_off=H_idx * 128,
                    eps=float(self.k_layernorm.variance_epsilon),
                    mrope_section=mrope_sec,
                    mrope_interleaved=mrope_inter,
                    raw_backing_cache=raw_backing if _use_backing else None,
                    rope_pos_offset_bf16=int(getattr(self.raw_key_cache, "rope_position_offset", -1)) if _use_backing else -1,
                    verified_backing=_use_backing,
                )
                if self.skip_topk:
                    if out is None:
                        raise RuntimeError("QSA top-k reuse requires an output buffer")
                    return out
                if (_QSA_SFA_BLK513_ONLY_FLAG[0]
                        and H_idx == 4
                        and jtk is not None
                        and callable(getattr(jtk, "has_acl_lightning_indexer", None))
                        and jtk.has_acl_lightning_indexer()):
                    hm = getattr(compressed_metadata.token_to_req, "_acl_qsa_host_meta", None)
                    block_topk = int(self.token_topk) // int(self.compress_ratio)
                    B_comp = int(compressed_metadata.block_table.shape[0])
                    plan = _get_or_build_qsa_li_plan(
                        hm, compressed_metadata.block_table, num_tokens, B_comp, block_topk, 4, H_idx,
                        comp_page_size=int(comp_kc.shape[1]),
                        num_comp_blocks=int(comp_kc.shape[0]),
                    )
                    if plan is not None and not plan.get("has_fallback", True):
                        total_q = plan["total_q"]
                        if total_q > 0:
                            q_all = acl_qsa_qnorm_rope_gather_r64(
                                qk,
                                cs_cache,
                                pos_slice,
                                self.q_layernorm.weight,
                                plan["q_src_map"],
                                H_idx=H_idx,
                                eps=float(self.q_layernorm.variance_epsilon),
                                mrope_section=mrope_sec,
                                mrope_interleaved=mrope_inter,
                            )
                            w_ones = _get_qsa_ones_bf16(total_q, H_idx)
                            oi = jtk.acl_lightning_indexer(
                                sparse_count=block_topk,
                                sparse_mode=3,
                                layout_query="TND",
                                layout_key="PA_BSND",
                            )(
                                q_all,
                                _contig(_as_jt(comp_kc)),
                                w_ones,
                                plan["aq"],
                                plan["ak"],
                                block_table=plan["pt_all"],
                                dep_token=_CACHE_DEP_TOKENS.get(id(comp_kc)),
                            ).reshape((total_q, block_topk))
                        else:
                            oi = _get_sfa_neg1_i32(1, block_topk)
                        blk513 = acl_qsa_oi_to_blk513(
                            oi,
                            plan["oi_src_map"],
                            _as_jt(compressed_metadata.logical_positions),
                            _as_jt(compressed_metadata.seq_lens),
                            _as_jt(compressed_metadata.token_to_req),
                            block_topk,
                            4,
                        )
                        return _torch.Tensor(blk513)
                q_full = acl_qsa_qnorm_rope_gather_r64(
                    qk,
                    cs_cache,
                    pos_slice,
                    self.q_layernorm.weight,
                    None,
                    H_idx=H_idx,
                    eps=float(self.q_layernorm.variance_epsilon),
                    mrope_section=mrope_sec,
                    mrope_interleaved=mrope_inter,
                )
                return self._select(_torch.Tensor(q_full), compressed_metadata, out)

            # Prefill/mixed fallback with skip_topk=True: skip wasted Q GemmaRMSNorm + Q M-RoPE!
            if self.skip_topk:
                if out is None:
                    raise RuntimeError("QSA top-k reuse requires an output buffer")
                qk, _ = self.index_qk_proj(hidden_states[:num_tokens])
                q_dim = int(self.index_n_heads) * int(self.index_head_dim)
                token_k = qk[:, q_dim:].reshape(-1, 1, int(self.index_head_dim))
                self._update_and_compress(
                    token_k, positions[..., :num_tokens], raw_metadata, compressed_metadata,
                )
                return out
            return orig_idx_fwd(self, hidden_states, positions, out=out)
        set_attr(idx_cls, "forward", acl_idx_forward)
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
    _has_bt_sm = (_bt_sm_mode != "NONE")
    if (os.environ.get("JITTOR_VLLM_ACL_QSA_CPU_META", "1") != "0"
            and _qsl_cpu is not None and not getattr(_qsl_cpu, "is_cuda", False)
            and _sl_cpu is not None and not getattr(_sl_cpu, "is_cuda", False)
            and _bt_obj is not None and _num_reqs > 0):
        import numpy as np
        from .acl_platform import acl_copy_prefix_async as copy_prefix_async
        _shared = getattr(common_attn_metadata, "_acl_qsa_shared_np", None)
        _bt_raw = _bt_obj.block_table.np[:_num_reqs]
        bt_np = _bt_raw if isinstance(_bt_raw, np.ndarray) else np.asarray(_bt_raw.numpy() if hasattr(_bt_raw, "numpy") else _bt_raw, dtype=np.int32)
        if bt_np.dtype != np.int32:
            bt_np = bt_np.astype(np.int32, copy=False)
        bt_cols = int(bt_np.shape[1])
        if _shared is not None and _shared[0] == _num_reqs and _shared[1] == num_tokens:
            qsl_np, sl_np, ql_np, num_mapped, _is_pure_dec, t2r_np, lpos_np, qe_tok = _shared[2:]
        else:
            qsl_np = np.asarray(_qsl_cpu[:_num_reqs + 1].numpy(), dtype=np.int32).reshape(-1)
            sl_np = np.asarray(_sl_cpu[:_num_reqs].numpy(), dtype=np.int32).reshape(-1)
            ql_np = np.diff(qsl_np)
            num_mapped = int(qsl_np[_num_reqs])
            _is_pure_dec = bool(
                num_tokens > 0 and num_mapped == num_tokens and num_mapped == _num_reqs
                and int(getattr(common_attn_metadata, "max_query_len", 0) or 0) == 1
                and int(ql_np.min()) == 1 and int(ql_np.max()) == 1
            )
            t2r_np = None
            lpos_np = None
            qe_tok = None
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
            try:
                common_attn_metadata._acl_qsa_shared_np = (
                    _num_reqs, num_tokens, qsl_np, sl_np, ql_np, num_mapped, _is_pure_dec, t2r_np, lpos_np, qe_tok
                )
            except Exception:
                pass

        if num_tokens > 0 and need_slot:
            if _is_pure_dec:
                lp = lpos_np
                if circular_buffer_size > 0:
                    if bt_cols > 0:
                        pblk = bt_np[:, 0].astype(np.int64)
                        ok = (lp >= 0) & (pblk >= 0)
                        slot_np = np.where(ok, pblk * int(circular_buffer_size) + (lp % int(circular_buffer_size)), -1)
                    else:
                        slot_np = np.full(num_tokens, -1, dtype=np.int64)
                elif compress_ratio != 1:
                    ok = (lp >= 0) & (((lp + 1) % int(compress_ratio)) == 0)
                    slot_np = np.full(num_tokens, -1, dtype=np.int64)
                    if ok.any():
                        cpos = np.maximum(lp, 0) // int(compress_ratio)
                        lblk = cpos // int(storage_block_size)
                        ok = ok & (lblk < bt_cols)
                        if ok.any():
                            if _has_bt_sm:
                                _cs_raw = _bt_obj.slot_mapping.np[:num_tokens]
                                cslot_np = _cs_raw if isinstance(_cs_raw, np.ndarray) else np.asarray(_cs_raw.numpy() if hasattr(_cs_raw, "numpy") else _cs_raw, dtype=np.int64)
                                ok = ok & (cslot_np >= 0)
                            if ok.any():
                                idx_ok = np.flatnonzero(ok)
                                pblk = bt_np[idx_ok, lblk[idx_ok]].astype(np.int64)
                                ok2 = pblk >= 0
                                if ok2.any():
                                    idx2 = idx_ok[ok2]
                                    slot_np[idx2] = pblk[ok2] * int(storage_block_size) + (cpos[idx2] % int(storage_block_size))
                else:
                    slot_np = np.full(num_tokens, -1, dtype=np.int64)
            else:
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
                            if _has_bt_sm:
                                _cs_raw = _bt_obj.slot_mapping.np[:valid_n]
                                cslot_np = _cs_raw if isinstance(_cs_raw, np.ndarray) else np.asarray(_cs_raw.numpy() if hasattr(_cs_raw, "numpy") else _cs_raw, dtype=np.int64)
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
            arr_c = np.ascontiguousarray(arr)
            ok = copy_prefix_async(buf, arr_c)
            if not ok:
                _QSA_H2D_DEDUP_CACHE.pop(cache_tag, None)
                buf[:arr.size].copy_(torch.Tensor(jt.array(arr_c, dtype=buf.dtype)))
                return
            if sig is not None:
                _QSA_H2D_DEDUP_CACHE[cache_tag] = sig
            else:
                _QSA_H2D_DEDUP_CACHE.pop(cache_tag, None)

        if k_work_metadata_buffer is not None and max_num_work > 0 and os.environ.get("JITTOR_VLLM_ACL_QSA_SKIP_KWORK", "1") == "0":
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
        t2r = _cached_prefix_view(token_to_req_buffer, num_tokens)
        lpos = _cached_prefix_view(logical_positions_buffer, num_tokens)
        if need_slot:
            _h2d_put(slot_mapping_buffer, slot_np, ("slot", id(slot_mapping_buffer)))
            slot = _cached_prefix_view(slot_mapping_buffer, num_tokens)
        else:
            slot = _cached_prefix_view(common_attn_metadata.slot_mapping, num_tokens)
        # Stamp per-buffer step generation so all QSA groups stay valid within one step
        # while any subsequent step immediately invalidates prior metadata on the same buffer.
        _buf_id = id(token_to_req_buffer)
        _gen = _QSA_BUF_GEN.get(_buf_id, 0) + 1
        _QSA_BUF_GEN[_buf_id] = _gen
        _bt_snap = None if (_is_pure_dec and int(sl_np.max()) <= 2048) else bt_np.copy()
        _bt_t = common_attn_metadata.block_table_tensor
        t2r._acl_qsa_host_meta = (
            _gen, t2r_np, lpos_np, sl_np, _bt_snap,
            id(_bt_t), _is_pure_dec, _buf_id,
            getattr(_as_jt(_bt_t), "var_ptr", None),
            getattr(_bt_t, "_acl_bt_obj", None),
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
