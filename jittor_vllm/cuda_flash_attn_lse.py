# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Authors:
#  - Burkhard Ringlein <ngl@zurich.ibm.com>
#  - Jan van Lunteren <jvl@zurich.ibm.com>
#  - Chih-Chieh Yang <chih.chieh.yang@ibm.com>
#  - Thomas Parnell <tpa@zurich.ibm.com>

# Derived from vLLM 0.29.0, commit 98dff2a81d747d1dba01a47f939f48c3526d4206.
# Original triton_unified_attention.py SHA256: 992a2bc892e2e2b43fbd3c8163816ccf7e97ced56cb542bd827adb0ddb2df9fa
# Changes: specialize to the 2D unquantized pointer path (removing unreachable
# 3D, tensor-descriptor, quantized KV, ALiBi, QQ-bias, sink, per-seq-causal,
# mm-prefix, R-SWA, and chunked-attention branches); export natural-log softmax
# normalizer in 2D mode; mask padded page-table loads; define zero output/+inf
# LSE for Q>K masked rows; use CUDA tanh for capped scores and omit the LSE
# store when unrequested.

from triton.language.extra.cuda import libdevice

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    compute_kv_seq_mask,
    compute_tile_loop_bounds,
    init_softmax_M,
    resolve_seq_and_query_len,
    softmax_step,
)


@triton.jit
def kernel_unified_attention(
    output_ptr,
    lse_ptr,
    total_tokens: tl.constexpr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    softcap,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    USE_CAUSAL: tl.constexpr,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    # Q : (BLOCK_M, HEAD_SIZE_PADDED)
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        other=0.0,
    )

    block_table_offset = seq_idx * block_table_stride

    M = init_softmax_M(
        None, query_offset_1, query_mask_1, 0, BLOCK_M, False, False
    )
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    # acc : (BLOCK_M, HEAD_SIZE_PADDED)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    context_len = seq_len - cur_batch_query_len

    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        context_len,
        seq_len,
        cur_batch_query_len,
        q_block_local_idx,
        0,
        0,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        num_queries_per_kv,
        SLIDING_WINDOW,
        False,
        False,
        USE_CAUSAL,
        False,
        -1,
        -1,
    )

    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE,
            mask=seq_offset < seq_len, other=0,
        ).to(tl.int64)

        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :] * stride_v_cache_3
            + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
        )
        k_offset = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + offs_d[:, None] * stride_k_cache_3
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )
        # K : (HEAD_SIZE, TILE_SIZE), V : (TILE_SIZE, HEAD_SIZE)
        K = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        ).to(Q.dtype)
        V = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :] & tile_mask[:, None],
            other=0.0,
        ).to(Q.dtype)

        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = compute_kv_seq_mask(
            query_abs_pos,
            seq_offset,
            seq_idx,
            seq_len,
            None,
            SLIDING_WINDOW,
            False,
            0,
            USE_CAUSAL,
            False,
            None,
            None,
            0,
            False,
            -1,
            -1,
            False,
        )

        # S : (BLOCK_M, TILE_SIZE)
        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        S += scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            # The upstream exp(+x)/exp(-x) form overflows for large finite x.
            S = softcap * libdevice.tanh(S / softcap)

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[:, None]

        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            dist = context_len + qpos_lo - seq_offset[:, None]
            if USE_CAUSAL:
                sw_mask_v = dist < SLIDING_WINDOW
            else:
                sw_mask_v = (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW)
            V = tl.where(sw_mask_v, V, 0.0)
        acc += tl.dot(P.to(V.dtype), V)

    # FA2 uses +inf for a Q>K masked softmax row. M/L
    # are the FP32 online softmax state, using natural exp throughout.
    has_keys = (seq_len > 0) & ((not USE_CAUSAL) | (query_pos + context_len >= 0))
    if lse_ptr is not None:
        normalizer = tl.where(has_keys, M + tl.log(L), float("inf"))
        tl.store(lse_ptr + query_offset_1 * total_tokens + query_offset_0,
                 normalizer, mask=query_mask_0 & query_mask_1)
    acc = tl.where(has_keys[:, None], acc / L[:, None], 0.0)
    output_offset = (
        query_offset_0[:, None] * output_stride_0
        + query_offset_1[:, None] * output_stride_1
        + offs_d[None, :]
    )
    tl.store(
        output_ptr + output_offset,
        acc,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
    )


def attention_lse(q, k, v, out, lse, cu_seqlens_q, max_seqlen_q,
                  seqused_k, max_seqlen_k, softmax_scale, causal,
                  window_size, block_table, softcap=0.0, **unused):
    heads, dim = int(q.shape[1]), int(q.shape[2])
    kvheads = int(k.shape[2])
    ratio = heads // kvheads
    block_m = 16 if ratio <= 16 else triton.next_power_of_2(ratio)
    block_q = block_m // ratio
    nseq = int(seqused_k.shape[0])
    kernel_unified_attention[(int(q.shape[0]) // block_q + nseq, kvheads)](
        output_ptr=out, lse_ptr=lse, total_tokens=int(q.shape[0]),
        query_ptr=q, key_cache_ptr=k, value_cache_ptr=v,
        block_tables_ptr=block_table, seq_lens_ptr=seqused_k,
        scale=softmax_scale, softcap=softcap,
        num_query_heads=heads, num_queries_per_kv=ratio,
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0), query_stride_1=q.stride(1),
        output_stride_0=out.stride(0), output_stride_1=out.stride(1),
        BLOCK_SIZE=int(k.shape[1]), TILE_SIZE=32,
        HEAD_SIZE=dim, HEAD_SIZE_PADDED=triton.next_power_of_2(dim),
        USE_SOFTCAP=(softcap > 0), SLIDING_WINDOW=1 + window_size[0],
        USE_CAUSAL=causal,
        stride_k_cache_0=k.stride(0), stride_k_cache_1=k.stride(1),
        stride_k_cache_2=k.stride(2), stride_k_cache_3=k.stride(3),
        stride_v_cache_0=v.stride(0), stride_v_cache_1=v.stride(1),
        stride_v_cache_2=v.stride(2), stride_v_cache_3=v.stride(3),
        query_start_len_ptr=cu_seqlens_q, BLOCK_Q=block_q, num_seqs=nseq,
        BLOCK_M=block_m,
    )
