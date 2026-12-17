"""Decode attention in Jittor operations for vLLM 0.29's Triton backend.

vLLM 0.29 stores the cache as ``[blocks, kv_heads, block_size, 2 * head_dim]``
and decodes with CUDA kernels compiled from Triton. Under the Jittor frontend
those launches are opaque: graph replay refuses a trace that contains one, so
every decode step rebuilds and fuses the whole decoder graph again. The same
work is expressible as tensor operations, which a replay can record.

The translation is exact but padded: one step attends over the blocks the
block table names, not over a host-known sequence length, and masks the
positions past ``seq_lens``. That keeps every shape fixed across steps, which
is what a replay needs, and leaves the amount of extra work bounded by the
block table's width.

Prefill and every configuration outside the shapes handled here keep vLLM's
own implementation; the patch defers to it.
"""

import copy as _copy
import os

import jittor as jt
from jittor.compat.transaction import set_attr

_PATCHED = "_jittor_decode_attention"
_ORIGINAL = "_jittor_original_forward"
_ORIGINAL_UPDATE = "_jittor_original_kv_update"

#: Whether the cache write is forced before attention reads it. Set to 0 to
#: measure the ordering the lazy graph already provides.
_SYNC_KV = os.environ.get("JITTOR_VLLM_KV_SYNC", "1") != "0"

#: The smallest logit a masked position can take. Scores are float32.
_MASKED = -1.0e30


_COPY_SCATTER_SRC = """
__global__ static void copy_scatter(@ARGS_DEF) {
    @PRECALC
    int W = in1_shape3;
    int S = in1_shape2;
    int KH = in1_shape1;
    int B = in1_shape0;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * KH * S * W;
    if (idx >= total) return;
    int w = idx % W;
    int o = (idx / W) % S;
    int h = (idx / (W * S)) % KH;
    int b = idx / (W * S * KH);
    float val = (float)@in1(b, h, o, w);
    for (int t = 0; t < in0_shape0; ++t) {
        int slot = (int)@in2(t);
        if (slot == b * S + o) {
            val = (float)@in0(t, h, w);
            break;
        }
    }
    @out0(b, h, o, w) = (out0_type)(val);
}
copy_scatter<<<(in1_shape0 * in1_shape1 * in1_shape2 * in1_shape3 + 255) / 256, 256>>>(@ARGS);
"""

_PENDING = [None]


def _copy_scatter(key, value, kv_cache, slot_mapping):
    """Write the rows into a fresh copy of the cache, as a tracked op.

    A fresh return value makes the attention that follows depend on the
    write in the graph, so no per-layer sync is needed. ``None`` means the
    caller keeps the in-place scatter.
    """
    if os.environ.get("JITTOR_VLLM_COPY_SCATTER", "1") == "0":
        return None
    if not jt.flags.use_cuda:
        return None
    if not _is_float_dtype(kv_cache.dtype):
        return None
    # The copy is the whole per-layer mirror, so it only pays while that
    # mirror is small: the default limit keeps the functional write for a
    # benchmark-sized cache and leaves production-sized pools on the
    # in-place write with its sync.
    limit = int(os.environ.get("JITTOR_VLLM_COPY_SCATTER_MAX_BYTES",
                               str(16 * 1024 * 1024)))
    elements = 1
    for size in kv_cache.shape:
        elements *= int(size)
    if elements * _element_size(kv_cache.dtype) > limit:
        return None
    rows = jt.concat([key, value], dim=-1)
    source = _COPY_SCATTER_SRC.replace("__H__", "")
    return jt.code(tuple(kv_cache.shape), kv_cache.dtype,
                   [rows, kv_cache, slot_mapping], cuda_src=source)


def _scatter_kv(key, value, kv_cache, slot_mapping):
    """Write this step's key/value rows into the paged cache, in place.

    ``slot_mapping`` names one flat slot per token; the cache spells a slot as
    a block and an offset inside it. Both index tensors are device values, so
    nothing is read back to the host.
    """
    block_size = int(kv_cache.shape[2])
    if os.environ.get("JITTOR_VLLM_SPLIT_CACHE", "1") == "0":
        blocks = slot_mapping // block_size
        offsets = slot_mapping % block_size
    else:
        entry = _SPLITS.get(id(slot_mapping))
        if entry is None or entry[0] is not slot_mapping:
            blocks = slot_mapping // block_size
            offsets = slot_mapping % block_size
            _SPLITS[id(slot_mapping)] = [slot_mapping, blocks, offsets]
            if len(_SPLITS) > 8:
                _SPLITS.pop(next(iter(_SPLITS)), None)
        else:
            blocks, offsets = entry[1], entry[2]
    rows = jt.concat([key, value], dim=-1)
    kv_cache[blocks, :, offsets, :] = rows
    # The attention that follows reads this cache through a different call.
    # Force the write now so the read cannot be scheduled ahead of it: the
    # dependency vLLM expresses for its own kernels as a dummy tensor has no
    # meaning in a lazy graph that was handed two independent statements.
    if _SYNC_KV:
        jt.sync([kv_cache])
    return kv_cache


def _decode_invariants(seq_lens, block_table, block_size):
    """The block table and position mask, which every layer of a step shares."""
    requests = int(seq_lens.numel())
    max_blocks = int(block_table.shape[1])
    # A padded block-table entry names no allocation; read block 0 in its
    # place and let the position mask discard those positions.
    safe_table = jt.where(block_table >= 0, block_table,
                          jt.zeros_like(block_table))
    positions = jt.arange(max_blocks * block_size).reshape((1, 1, 1, -1))
    mask = positions < seq_lens.reshape((requests, 1, 1, 1))
    return safe_table, mask


def _decode_attention(query, kv_cache, seq_lens, block_table, scale,
                      invariants=None):
    """Single-token attention over the paged cache, padded to the block table.

    ``query`` is ``[requests, heads, head_dim]``; the returned tensor has the
    same shape. Keys and values live in the last axis of the cache, key half
    first, so a gathered page is split there. Grouped-query attention keeps the
    query heads grouped under their key head instead of repeating every key
    and value tensor: the same scores, with the expansion left to a reshape.
    """
    requests, heads, head_dim = (int(size) for size in query.shape)
    kv_heads = int(kv_cache.shape[1])
    block_size = int(kv_cache.shape[2])
    max_blocks = int(block_table.shape[1])
    repeat = heads // kv_heads
    if invariants is None:
        invariants = _decode_invariants(seq_lens, block_table, block_size)
    safe_table, mask = invariants
    pages = kv_cache[safe_table]
    # [requests, blocks, kv_heads, block_size, 2 * head_dim] -> one position
    # axis, in block-then-offset order.
    pages = pages.permute(0, 1, 3, 2, 4).reshape(
        (requests, max_blocks * block_size, kv_heads, 2 * head_dim))
    keys = pages[..., :head_dim]
    values = pages[..., head_dim:]
    q = query.reshape((requests * kv_heads, repeat, head_dim))
    k = keys.permute(0, 2, 3, 1).reshape(
        (requests * kv_heads, head_dim, max_blocks * block_size))
    scores = jt.nn.matmul(q, k) * scale
    scores = jt.where(mask, scores.reshape(
        (requests, kv_heads, repeat, max_blocks * block_size)),
        jt.full_like(scores.reshape(
            (requests, kv_heads, repeat, max_blocks * block_size)), _MASKED))
    probs = jt.nn.softmax(scores, dim=-1)
    v = values.permute(0, 2, 1, 3).reshape(
        (requests * kv_heads, max_blocks * block_size, head_dim))
    attended = jt.nn.matmul(probs.reshape(
        (requests * kv_heads, repeat, max_blocks * block_size)), v)
    return attended.reshape((requests, heads, head_dim))


_ATTN_TAIL = r'''
    float qv = (float)@in0(r, h, d);
    float acc = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    long len = (long)@in5(r);
    for (long p = 0; p < len; ++p) {
        float kv;
        float vv;
        if (p == len - 1) {
            kv = (float)@in1(r, kh, d);
            vv = (float)@in2(r, kh, d);
        } else {
            int pb = (int)@in4(r, p / S);
            int off = (int)(p % S);
            kv = (float)@in3(pb, kh, off, d);
            vv = (float)@in3(pb, kh, off, D + d);
        }
        red[d] = qv * kv;
        __syncthreads();
        for (int st = D >> 1; st > 0; st >>= 1) {
            if (d < st) red[d] += red[d + st];
            __syncthreads();
        }
        float score = red[0] * __SCALE__;
        float nm = fmaxf(m, score);
        float a = __expf(m - nm);
        float w = __expf(score - nm);
        acc = acc * a + w * vv;
        l = l * a + w;
        m = nm;
        __syncthreads();
    }
    float denom = l > 0.0f ? l : 1.0f;
    @out0(r, h, d) = (out0_type)(acc / denom);
'''


_FUSED_ATTN_COPY_SRC = """
__global__ static void attn_copy(@ARGS_DEF) {
    @PRECALC
    extern __shared__ float sh[];
    const int D = __D__;
    const int H = __H__;
    const int KH = __KH__;
    const int S = __S__;
    const int W = __W__;
    const int B = __B__;
    const int R = in0_shape0;
    int bid = blockIdx.x;
    int r = bid / H;
    int h = bid % H;
    int kh = h / (H / KH);
    int d = threadIdx.x;
    // Copy this block's share of the cache, writing the step's rows.
    long rows = (long)B * KH * S;
    for (long row = bid; row < rows; row += gridDim.x) {
        int o = (int)(row % S);
        int hh = (int)((row / S) % KH);
        int b = (int)(row / ((long)S * KH));
        int t = -1;
        for (int u = 0; u < R; ++u) {
            if ((int)@in6(u) == b * S + o) { t = u; break; }
        }
        for (int w = d; w < W; w += D) {
            @out1(b, hh, o, w) = (out1_type)(t >= 0
                ? (w < D ? (float)@in1(t, hh, w) : (float)@in2(t, hh, w - D))
                : (float)@in3(b, hh, o, w));
        }
    }
    // Single-token attention; the current position comes from the inputs.
    __syncthreads();
    float* red = sh;
    __TAIL__
}
attn_copy<<<in0_shape0 * __H__, __D__, __D__ * sizeof(float)>>>(@ARGS);
"""


_ATTN_UPDATE_SRC = """
__global__ static void attn_update(@ARGS_DEF) {
    @PRECALC
    extern __shared__ float sh[];
    const int D = __D__;
    const int H = __H__;
    const int KH = __KH__;
    const int S = __S__;
    const int W = __W__;
    const int R = in0_shape0;
    int bid = blockIdx.x;
    int r = bid / H;
    int h = bid % H;
    int kh = h / (H / KH);
    int d = threadIdx.x;
    // Write the step's slot rows into the cache, which is an output here.
    for (int u = bid; u < R; u += gridDim.x) {
        int slot = (int)@in6(u);
        int b = slot / S;
        int o = slot % S;
        for (int hh = 0; hh < KH; ++hh) {
            for (int w = d; w < W; w += D) {
                @out1(b, hh, o, w) = (out1_type)(w < D
                                          ? (float)@in1(u, hh, w)
                                          : (float)@in2(u, hh, w - D));
            }
        }
    }
    // Single-token attention; the current position comes from the inputs.
    __syncthreads();
    float* red = sh;
    __TAIL__
}
attn_update<<<in0_shape0 * __H__, __D__, __D__ * sizeof(float)>>>(@ARGS);
"""


def _attn_update_inplace(query, key, value, cache, block_table, seq_lens,
                         slot_mapping, scale):
    """Attention plus the step's cache rows, writing the cache in place.

    ``jt.code__`` takes the cache as an explicit output, so Jittor tracks the
    write and later readers see it without a full-cache copy.
    """
    if os.environ.get("JITTOR_VLLM_INPLACE_UPDATE", "1") == "0":
        return None
    if not jt.flags.use_cuda:
        return None
    if not _is_float_dtype(query.dtype):
        return None

    requests, heads, head_dim = (int(s) for s in query.shape)
    blocks, kv_heads, block_size, width = (int(s) for s in cache.shape)
    if head_dim > 256 or (head_dim & (head_dim - 1)) or heads % kv_heads:
        return None
    if requests * heads * head_dim > 1 << 20:
        return None
    if requests != int(key.shape[0]) or requests != int(value.shape[0]):
        return None
    source = (_ATTN_UPDATE_SRC
              .replace("__D__", str(head_dim))
              .replace("__H__", str(heads))
              .replace("__KH__", str(kv_heads))
              .replace("__S__", str(block_size))
              .replace("__W__", str(width))
              .replace("__TAIL__", _ATTN_TAIL)
              .replace("__SCALE__", repr(float(scale))))
    attended = jt.empty((requests, heads, head_dim),
                        dtype=_out_dtype(query.dtype))
    jt.code([query, key, value, cache, block_table, seq_lens, slot_mapping],
            [attended, cache], cuda_src=source)
    return attended


def _fused_attn_copy(query, key, value, cache, block_table, seq_lens,
                     slot_mapping, scale):
    if os.environ.get("JITTOR_VLLM_FUSED_ATTN_COPY", "1") == "0":
        return None
    if not jt.flags.use_cuda:
        return None
    if not _is_float_dtype(query.dtype):
        return None
    requests, heads, head_dim = (int(s) for s in query.shape)
    blocks, kv_heads, block_size, width = (int(s) for s in cache.shape)
    if head_dim > 256 or (head_dim & (head_dim - 1)) or heads % kv_heads:
        return None
    if requests * heads * head_dim > 1 << 20:
        return None
    if requests != int(key.shape[0]) or requests != int(value.shape[0]):
        return None
    source = (_FUSED_ATTN_COPY_SRC
              .replace("__D__", str(head_dim))
              .replace("__H__", str(heads))
              .replace("__KH__", str(kv_heads))
              .replace("__S__", str(block_size))
              .replace("__W__", str(width))
              .replace("__B__", str(blocks))
              .replace("__TAIL__", _ATTN_TAIL)
              .replace("__SCALE__", repr(float(scale))))
    return jt.code([tuple(query.shape), tuple(cache.shape)],
                   [_out_dtype(query.dtype), cache.dtype],
                   [query, key, value, cache, block_table, seq_lens,
                    slot_mapping], cuda_src=source)


_FUSED_ATTN_SRC = """
__global__ static void decode_attn(@ARGS_DEF) {
    @PRECALC
    extern __shared__ float sh[];
    int H = in0_shape1;
    int D = in0_shape2;
    int KH = in1_shape1;
    int S = in1_shape2;
    int repeat_heads = H / KH;
    int r = blockIdx.x / H;
    int h = blockIdx.x % H;
    int kh = h / repeat_heads;
    int d = threadIdx.x;
    float* qs = sh;
    float* acc = sh + D;
    float* red = sh + 2 * D;
    __shared__ float sm_m, sm_l;
    qs[d] = (float)@in0(r, h, d);
    acc[d] = 0.0f;
    if (d == 0) { sm_m = -1e30f; sm_l = 0.0f; }
    __syncthreads();
    long len = (long)@in3(r);
    for (long p = 0; p < len; ++p) {
        int blk = (int)@in2(r, p / S);
        int off = (int)(p % S);
        red[d] = qs[d] * (float)@in1(blk, kh, off, d);
        __syncthreads();
        for (int st = D >> 1; st > 0; st >>= 1) {
            if (d < st) red[d] += red[d + st];
            __syncthreads();
        }
        float score = red[0] * __SCALE__;
        float new_m = fmaxf(sm_m, score);
        float alpha = __expf(sm_m - new_m);
        float weight = __expf(score - new_m);
        acc[d] = acc[d] * alpha + weight * (float)@in1(blk, kh, off, D + d);
        __syncthreads();
        if (d == 0) {
            sm_l = sm_l * alpha + weight;
            sm_m = new_m;
        }
        __syncthreads();
    }
    float denom = sm_l > 0.0f ? sm_l : 1.0f;
    @out0(r, h, d) = (out0_type)(acc[d] / denom);
}
decode_attn<<<in0_shape0 * in0_shape1, in0_shape2, 3 * in0_shape2 * sizeof(float)>>>(@ARGS);
"""


def _decode_attention_fused(query, kv_cache, seq_lens, block_table, scale):
    """The whole single-token attention as one kernel, or None.

    One launch replaces the paged gather, its layout changes, the masked
    softmax and both matmuls -- about a dozen operators per decoder layer,
    which the step spent more time building than the GPU spent running.
    """
    if os.environ.get("JITTOR_VLLM_FUSED_ATTN", "1") == "0":
        return None
    if not jt.flags.use_cuda:
        return None
    requests, heads, head_dim = (int(size) for size in query.shape)
    kv_heads = int(kv_cache.shape[1])
    if not _is_float_dtype(query.dtype):
        return None
    if head_dim > 256 or (head_dim & (head_dim - 1)) or heads % kv_heads:
        return None
    source = _FUSED_ATTN_SRC.replace("__SCALE__", repr(float(scale)))
    return jt.code(tuple(query.shape), _out_dtype(query.dtype),
                   [query, kv_cache, block_table, seq_lens],
                   cuda_src=source)


def _decode_shapes(attn_metadata, query, kv_cache):
    """Whether this call is a plain decode these operations answer for."""
    if kv_cache.ndim != 4 or getattr(attn_metadata, "use_cascade", False):
        return False
    if getattr(attn_metadata, "max_query_len", None) != 1:
        return False
    requests = int(attn_metadata.seq_lens.numel())
    heads, kv_heads = int(query.shape[1]), int(kv_cache.shape[1])
    return (requests == attn_metadata.num_actual_tokens
            and int(query.shape[0]) == requests
            and kv_heads > 0 and heads % kv_heads == 0)


#: slot mapping -> [slot mapping, blocks, offsets]. Every layer of a step
#: writes with the same mapping, so the split is computed once per step.
_FLOAT_DTYPES = ("float32", "torch.float32", "float16", "torch.float16",
                 "bfloat16", "torch.bfloat16")


def _is_float_dtype(dtype):
    return str(dtype) in _FLOAT_DTYPES


def _out_dtype(dtype):
    name = str(dtype)
    if "bfloat16" in name:
        return jt.bfloat16
    if "float16" in name:
        return jt.float16
    return jt.float32


def _element_size(dtype):
    name = str(dtype)
    return 2 if ("float16" in name or "bfloat16" in name) else 4


_SPLITS = {}

#: Whether decode reads and writes a contiguous mirror of the paged cache.
#: vLLM hands attention a per-layer strided view of the cache; Jittor's
#: advanced-index write and gather transpose the whole page table around that
#: view, which is most of the operators the decode step used to launch. The
#: mirror is refreshed from the paged cache after prompt processing.
_MIRROR = os.environ.get("JITTOR_VLLM_DECODE_MIRROR", "1") != "0"

#: paged cache -> [cache, mirror, stale]. The cache object is held so an id
#: key cannot be reused by a different tensor.
_MIRRORS = {}


def _is_decode_step():
    """Whether the forward context describes single-token requests only.

    The module is only consulted once vLLM itself has imported it: importing
    it here would pull the engine into a host test that has no use for it.
    """
    import sys
    forward_context = sys.modules.get("vllm.forward_context")
    if forward_context is None:
        return False
    try:
        meta = forward_context.get_forward_context().attn_metadata
    except Exception:
        return False
    if isinstance(meta, dict):
        groups = [meta]
    elif isinstance(meta, list):
        groups = [g for g in meta if isinstance(g, dict)]
    else:
        return False
    if not groups:
        return False
    for group in groups:
        for value in group.values():
            if getattr(value, "max_query_len", None) != 1:
                return False
    return True


def _mirror_entry(kv_cache):
    entry = _MIRRORS.get(id(kv_cache))
    if entry is None or entry[0] is not kv_cache:
        # ``+ 0`` is an elementwise op, so its result is a fresh contiguous
        # tensor rather than another strided view.
        entry = [kv_cache, kv_cache + 0, False, False]
        _MIRRORS[id(kv_cache)] = entry
        if len(_MIRRORS) > 256:
            _MIRRORS.pop(next(iter(_MIRRORS)), None)
    return entry


_LAST_MIRROR = [None]


def _mirror_ready(kv_cache):
    """The contiguous mirror, refreshed when prompt processing wrote the
    paged cache."""
    entry = _mirror_entry(kv_cache)
    if entry[2]:
        mirror = entry[1]
        if (os.environ.get("JITTOR_VLLM_MIRROR_INPLACE", "1") != "0"
                and mirror is not None
                and tuple(mirror.shape) == tuple(entry[0].shape)
                and str(mirror.dtype) == str(entry[0].dtype)):
            # Refresh in place: a fresh Var would invalidate every recorded
            # decode graph that reads this mirror, so a new prompt made the
            # engine recapture one graph per batch size it had seen.
            entry[1]._copy_into(entry[0])
        else:
            entry[1] = entry[0] + 0
        entry[2] = False
        entry[3] = False
    _LAST_MIRROR[0] = (entry[1], entry)
    return entry[1]


def _mirror_entry_of(mirror):
    """The registry entry whose mirror is this tensor."""
    hit = _LAST_MIRROR[0]
    if hit is not None and hit[0] is mirror:
        return hit[1]
    for entry in _MIRRORS.values():
        if entry[1] is mirror:
            return entry
    return None


_HIP_KV_CACHE_UPDATE_SRC = r"""
__global__ __launch_bounds__(256) static void hip_reshape_and_cache_flash(
        const in0_type* __restrict__ key,
        const in1_type* __restrict__ value,
        const in2_type* __restrict__ slot_mapping,
        in0_type* __restrict__ kv_cache,
        long long num_tokens, long long max_slots,
        int num_heads, int block_size, int head_size,
        long long block_stride, long long head_stride, long long page_stride) {
    const long long th = (long long)blockIdx.x;
    const long long tok = th / num_heads;
    if (tok >= num_tokens) return;
    const long long slot = (long long)slot_mapping[tok];
    if (slot < 0 || slot >= max_slots) return;
    const int head = (int)(th - tok * num_heads);
    const long long block_idx = slot / block_size;
    const long long block_off = slot - block_idx * block_size;
    const long long src_base = th * head_size;
    const long long dst_base = block_idx * block_stride + head * head_stride + block_off * page_stride;
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
        kv_cache[dst_base + d] = key[src_base + d];
        kv_cache[dst_base + head_size + d] = value[src_base + d];
    }
}
const long long num_tokens = in0->shape[0];
const int num_heads = (int)in0->shape[1];
const int head_size = (int)in0->shape[2];
const long long num_blocks = in3->shape[0];
const int block_size = (int)in3->shape[2];
const long long max_slots = num_blocks * (long long)block_size;
const long long page_stride = (long long)in3->shape[3];
const long long head_stride = (long long)block_size * page_stride;
const long long block_stride = (long long)in3->shape[1] * head_stride;
const long long grid = num_tokens * num_heads;
if (grid > 0 && block_size > 0 && max_slots > 0) {
    const int block = head_size <= 128 ? 128 : 256;
    hip_reshape_and_cache_flash<<<grid, block>>>(
        in0_p, in1_p, in2_p, const_cast<in3_type*>(in3_p),
        num_tokens, max_slots, num_heads, block_size, head_size,
        block_stride, head_stride, page_stride);
    CHECK(hipGetLastError() == hipSuccess);
}
"""


def patch_triton_attention_cache_views(module):
    """Cache zero-copy KV cache views & descale broadcasts on TritonAttentionImpl.

    vLLM's TritonAttentionImpl.forward runs ``kv_cache.transpose(1, 2).split(hs, dim=-1)``
    and ``layer._k_scale.expand(descale_shape)`` on every layer of every decode step,
    plus ``query[:n]`` / ``output[:n]`` even when ``n == query.shape[0]``. Under Jittor's
    lazy graph, each of those creates fresh lazy ops that must be flushed before
    ``kernel_unified_attention`` launches (~87 us/layer = ~3.1 ms/tok on 36 layers).
    Caching the materialized zero-copy views per static ``kv_cache`` eliminates that
    redundant graph construction while keeping identical pointers and strides.
    On ROCm, also fuse plain FP16/BF16 ``do_kv_cache_update`` into a single lazy HIP
    kernel so KV cache writes stay in the layer's lazy graph until ``forward`` flushes.
    """
    impl = getattr(module, "TritonAttentionImpl", None)
    if impl is None or getattr(impl, "_jittor_cached_views", False):
        return False
    original = impl.forward
    original_kv_update = getattr(impl, "do_kv_cache_update", None)
    unified_attention = getattr(module, "unified_attention", None)
    is_quantized_kv_cache = getattr(module, "is_quantized_kv_cache", None)
    AttentionType = getattr(module, "AttentionType", None)
    if unified_attention is None or is_quantized_kv_cache is None or AttentionType is None:
        return False
    enc_types = (AttentionType.ENCODER_ONLY, AttentionType.ENCODER)
    is_rocm = bool(getattr(getattr(jt, "compiler", None), "has_rocm", False))
    _KV_PLAIN_DTYPES = ("bfloat16", "float16", "torch.bfloat16", "torch.float16")

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if (is_rocm and jt.flags.use_cuda and getattr(jt.flags, "no_grad", 0)
                and self.attn_type not in enc_types
                and not self._is_per_token_head_quant
                and not is_quantized_kv_cache(self.kv_cache_dtype)
                and isinstance(key, jt.Var) and isinstance(value, jt.Var)
                and isinstance(kv_cache, jt.Var) and isinstance(slot_mapping, jt.Var)
                and kv_cache.is_cuda and key.is_cuda and value.is_cuda and slot_mapping.is_cuda
                and key.device == value.device == kv_cache.device == slot_mapping.device
                and key.ndim == 3 and value.ndim == 3 and kv_cache.ndim == 4
                and slot_mapping.ndim == 1
                and int(slot_mapping.shape[0]) >= int(key.shape[0])
                and int(kv_cache.shape[2]) > 0
                and key.shape == value.shape
                and kv_cache.shape[1] == key.shape[1]
                and kv_cache.shape[3] == 2 * key.shape[2]
                and key.dtype == value.dtype == kv_cache.dtype
                and str(key.dtype) in _KV_PLAIN_DTYPES
                and str(slot_mapping.dtype) in ("int32", "int64", "torch.int32", "torch.int64")
                and key.is_contiguous() and value.is_contiguous()
                and slot_mapping.is_contiguous() and kv_cache.is_contiguous()):
            prev_dep = self.__dict__.pop("_jt_pending_kv_dep", None)
            if prev_dep is not None and not prev_dep.is_finished:
                jt.sync([prev_dep], False, False)
            if key.shape[0] > 0:
                dep = jt.code(
                    (1,), "int8", [key, value, slot_mapping, kv_cache],
                    cuda_header="#include <cstdint>",
                    cuda_src=_HIP_KV_CACHE_UPDATE_SRC,
                    backend="rocm",
                )
                self.__dict__["_jt_pending_kv_dep"] = dep
            return
        prev_dep = self.__dict__.pop("_jt_pending_kv_dep", None)
        if prev_dep is not None and not prev_dep.is_finished:
            jt.sync([prev_dep], False, False)
        return original_kv_update(self, layer, key, value, kv_cache, slot_mapping)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        dep = self.__dict__.pop("_jt_pending_kv_dep", None)
        if (attn_metadata is None
                or output_block_scale is not None
                or attn_metadata.use_cascade
                or self._is_per_token_head_quant
                or self.attn_type in enc_types
                or is_quantized_kv_cache(self.kv_cache_dtype)):
            if dep is not None and not dep.is_finished:
                jt.sync([dep], False, False)
            return original(self, layer, query, key, value, kv_cache,
                            attn_metadata, output, output_scale,
                            output_block_scale)

        hs = self.head_size
        kv_id = id(kv_cache)
        kv_entry = self.__dict__.get("_jt_kv_view_cache")
        if kv_entry is None or kv_entry[0] != kv_id or kv_entry[1] is not kv_cache:
            kvt = kv_cache.transpose(1, 2)
            key_cache, value_cache = kvt.split(hs, dim=-1)
            jt.sync([key_cache, value_cache], False, False)
            kv_entry = (kv_id, kv_cache, key_cache, value_cache)
            self.__dict__["_jt_kv_view_cache"] = kv_entry
        else:
            key_cache, value_cache = kv_entry[2], kv_entry[3]

        descale_shape = (
            attn_metadata.query_start_loc.shape[0] - 1,
            key_cache.shape[2],
        )
        k_s = layer._k_scale
        v_s = layer._v_scale
        ds_cache = self.__dict__.get("_jt_descale_cache")
        ds_key = (id(k_s), id(v_s), descale_shape)
        if ds_cache is None or ds_cache[0] != ds_key or ds_cache[1] is not k_s or ds_cache[2] is not v_s:
            k_descale = k_s.expand(descale_shape)
            v_descale = v_s.expand(descale_shape)
            jt.sync([k_descale, v_descale], False, False)
            ds_cache = (ds_key, k_s, v_s, k_descale, v_descale)
            self.__dict__["_jt_descale_cache"] = ds_cache
        else:
            k_descale, v_descale = ds_cache[3], ds_cache[4]

        num_actual_tokens = attn_metadata.num_actual_tokens
        q_in = query if query.shape[0] == num_actual_tokens else query[:num_actual_tokens]
        o_in = output if output.shape[0] == num_actual_tokens else output[:num_actual_tokens]
        if dep is not None:
            to_sync = [dep]
            if not q_in.is_finished:
                to_sync.append(q_in)
            if not o_in.is_finished:
                to_sync.append(o_in)
            jt.sync(to_sync, False, False)

        unified_attention(
            q=q_in,
            k=key_cache,
            v=value_cache,
            out=o_in,
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            seqused_k=attn_metadata.seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            window_size=self.sliding_window,
            block_table=attn_metadata.block_table,
            softcap=self.logits_soft_cap,
            q_descale=None,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=attn_metadata.seq_threshold_3D,
            num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
            softmax_segm_output=attn_metadata.softmax_segm_output,
            softmax_segm_max=attn_metadata.softmax_segm_max,
            softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
            sinks=self.sinks,
            output_scale=output_scale,
            mm_prefix_range=attn_metadata.mm_prefix_range_tensor,
            rswa_prefix_lens=attn_metadata.rswa_prefix_lens,
            rswa_window=attn_metadata.rswa_window,
            kv_quant_mode=self._kv_quant_mode,
            k_scale_cache=None,
            v_scale_cache=None,
            chunk_lookback=self.chunk_lookback,
            use_td=self.use_td,
            mm_prefix_clamp_sliding_window=getattr(
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )
        return output

    set_attr(impl, "forward", forward)
    if original_kv_update is not None:
        set_attr(impl, "do_kv_cache_update", do_kv_cache_update)
    set_attr(impl, "_jittor_cached_views", True)
    return True


def patch_attention_direct_call(module):
    """Bypass torch.ops.vllm custom-op indirection on Attention.forward under Jittor.

    vLLM routes Attention through ``torch.ops.vllm.unified_kv_cache_update`` and
    ``torch.ops.vllm.unified_attention_with_output`` solely for torch.compile graph
    splitting. Under Jittor (no Inductor), setting ``use_direct_call = True`` invokes
    the identical Python functions directly without compat.torch.library dispatch.
    """
    cls = getattr(module, "Attention", None)
    if cls is None or getattr(cls, "_jittor_direct_call", False):
        return False
    original_init = cls.__init__

    def _init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.use_direct_call = True

    set_attr(cls, "__init__", _init)
    set_attr(cls, "_jittor_direct_call", True)
    return True


def patch_triton_attention_impl(module):
    """Route the Triton backend's decode step through Jittor operations.

    Opt-in (``JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1``): the translation has
    only been measured on one checkpoint, and automatic graph replay must stay
    off while it is active. vLLM keeps attention metadata in a context object
    rather than in the module call's arguments, so a replayed graph freezes the
    first step's block table and slot mapping and then decodes from stale
    cache positions. The eager path is the only correct one here.
    """

    if os.environ.get("JITTOR_VLLM_JITTOR_DECODE_ATTENTION", "0") != "1":
        return patch_triton_attention_cache_views(module)
    # This path is only correct without automatic replay; see the docstring.
    # The adapter may not write a framework flag, so a launch that leaves
    # replay on is refused instead of silently replaying stale metadata.
    if jt.flags.auto_graph_replay:
        raise RuntimeError(
            "JITTOR_VLLM_JITTOR_DECODE_ATTENTION requires automatic graph "
            "replay to be off: launch with JT_AUTO_GRAPH_REPLAY=0 (or set "
            "jittor.flags.auto_graph_replay=0) because a replay freezes the "
            "attention metadata vLLM keeps in its forward context")
    impl = getattr(module, "TritonAttentionImpl", None)
    if impl is None or getattr(impl, _PATCHED, False):
        return False
    original = impl.forward
    original_update = impl.do_kv_cache_update
    set_attr(impl, _ORIGINAL, original)
    set_attr(impl, _ORIGINAL_UPDATE, original_update)
    # One metadata object is shared by every decoder layer of a forward pass;
    # the normalized block table and the position mask depend only on it.
    # Keeping the object alive in the entry is what makes the id key safe.
    step_invariants = {}

    def _invariants_for(attn_metadata, block_size):
        entry = step_invariants.get(id(attn_metadata))
        if entry is not None and entry[0] is attn_metadata:
            return entry[1]
        computed = _decode_invariants(
            attn_metadata.seq_lens, attn_metadata.block_table, block_size)
        step_invariants[id(attn_metadata)] = (attn_metadata, computed)
        if len(step_invariants) > 4:
            step_invariants.pop(next(iter(step_invariants)), None)
        return computed

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        if attn_metadata is not None and output_block_scale is None:
            if _MIRROR and _is_decode_step():
                kv_cache = _mirror_ready(kv_cache)
            pending = _PENDING[0]
            deferred = None
            if pending is not None and pending[0] is kv_cache:
                _PENDING[0] = None
                if len(pending) == 5:
                    # The update phase deferred its write: the fused
                    # attention kernel returns the updated cache.
                    deferred, kv_cache = pending[1:4], pending[4]
                else:
                    kv_cache = pending[1]
                    _entry = _mirror_entry_of(pending[0])
                    if _entry is not None:
                        _entry[1] = kv_cache
            if _decode_shapes(attn_metadata, query, kv_cache):
                tokens = attn_metadata.num_actual_tokens
                attended = None
                if deferred is not None:
                    _entry = _mirror_entry_of(kv_cache)
                    if _entry is not None and len(_entry) > 3 and _entry[3]:
                        attended = _attn_update_inplace(
                            query[:tokens], deferred[0], deferred[1],
                            kv_cache, attn_metadata.block_table,
                            attn_metadata.seq_lens, deferred[2], self.scale)
                if deferred is not None and attended is None:
                    pair = _fused_attn_copy(
                        query[:tokens], deferred[0], deferred[1], kv_cache,
                        attn_metadata.block_table, attn_metadata.seq_lens,
                        deferred[2], self.scale)
                    if pair is not None:
                        attended, updated = pair
                        _entry = _mirror_entry_of(kv_cache)
                        if _entry is not None:
                            _entry[1] = updated
                            if len(_entry) > 3:
                                _entry[3] = True
                        kv_cache = updated
                    else:
                        _scatter_kv(deferred[0], deferred[1], kv_cache,
                                    deferred[2])
                if attended is None:
                    attended = _decode_attention_fused(
                        query[:tokens], kv_cache, attn_metadata.seq_lens,
                        attn_metadata.block_table, self.scale)
                if attended is None:
                    attended = _decode_attention(
                        query[:tokens], kv_cache, attn_metadata.seq_lens,
                        attn_metadata.block_table, self.scale,
                        invariants=_invariants_for(
                            attn_metadata, int(kv_cache.shape[2])))
                if (os.environ.get("JITTOR_VLLM_OUT_SWAP", "1") != "0"
                        and tuple(attended.shape) == tuple(output.shape)):
                    output.swap(attended)
                    return output
                if tuple(attended.shape) == tuple(output.shape):
                    # Already the output's shape: skip the (identity) reshape
                    # and whatever copy it builds.
                    reshaped = attended
                else:
                    reshaped = attended.reshape(
                        (tokens,) + tuple(output.shape[1:]))
                if (os.environ.get("JITTOR_VLLM_OUT_ASSIGN", "1") != "0"
                        and int(output.shape[0]) == tokens):
                    # Rebind the buffer rather than writing through a slice:
                    # the slice assignment copies the whole tensor through
                    # Jittor's indexing machinery on every layer.
                    output.assign(reshaped)
                else:
                    output[:tokens] = reshaped
                return output
        return original(self, layer, query, key, value, kv_cache,
                        attn_metadata, output, output_scale,
                        output_block_scale)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        """The same write, with the slot mapping left on the device.

        A padded or per-token-head-quantised write keeps vLLM's kernel: the
        first needs negative slots dropped, the second a different dtype
        layout, and neither is on the decode path this module replaces.
        """
        plain = (
            getattr(self, "attn_type", None) is not None
            and int(key.shape[0]) == int(slot_mapping.numel())
            and kv_cache.ndim == 4
            and int(kv_cache.shape[-1]) == 2 * int(key.shape[-1])
            and not getattr(self, "_is_per_token_head_quant", False)
        )
        if plain:
            if _MIRROR:
                if _is_decode_step():
                    kv_cache = _mirror_ready(kv_cache)
                    if (os.environ.get("JITTOR_VLLM_INPLACE_UPDATE", "1")
                            != "0"):
                        _PENDING[0] = [kv_cache, key, value, slot_mapping,
                                       kv_cache]
                        return
                    if (os.environ.get("JITTOR_VLLM_FUSED_ATTN_COPY", "1")
                            != "0"
                            and _is_float_dtype(key.dtype)):
                        _PENDING[0] = [kv_cache, key, value, slot_mapping,
                                       kv_cache]
                        return
                    copied = _copy_scatter(key, value, kv_cache, slot_mapping)
                    if copied is not None:
                        _PENDING[0] = [kv_cache, copied]
                        return
                else:
                    entry = _MIRRORS.get(id(kv_cache))
                    if entry is not None and entry[0] is kv_cache:
                        entry[2] = True
            _scatter_kv(key, value, kv_cache, slot_mapping)
            return
        return original_update(self, layer, key, value, kv_cache,
                               slot_mapping)

    set_attr(impl, "forward", forward)
    set_attr(impl, "do_kv_cache_update", do_kv_cache_update)
    _install_decode_replay()
    set_attr(impl, _PATCHED, True)
    return True


class _SegmentReduction:
    """Use upstream Triton specialization for the BF16 and FP32 decode reductions."""

    def __init__(self, kernel, triton_call, tensor_spec):
        self.kernel = kernel
        self.arg_names = tuple(kernel.arg_names)
        self.defaults = {n: p.default for n, p in kernel.signature.parameters.items()
                         if p.default is not p.empty}
        self.required = frozenset(self.arg_names) - self.defaults.keys()
        self.triton_call = triton_call
        self.tensor_spec = tensor_spec

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            output = kwargs.get("output_ptr")
            if (args or not isinstance(output, jt.Var)
                    or str(output.dtype) not in ("bfloat16", "torch.bfloat16", "float32", "torch.float32")
                    or kwargs.get("USE_FP8", True) or jt.flags.auto_graph_replay
                    or not output.is_contiguous()
                    or not isinstance(grid, tuple) or len(grid) != 2
                    or tuple(output.shape) != (*grid, kwargs.get("HEAD_SIZE"))
                    or not self.required <= kwargs.keys() <= self.kernel.signature.parameters.keys()):
                return self.kernel[grid](*args, **kwargs)
            # The pinned reducer writes every element of this dense output.
            # Declare a fresh graph output, then write through vLLM's view.
            kwargs = {**self.defaults, **kwargs}
            kwargs["output_ptr"] = self.tensor_spec(output.shape, output.dtype)
            result = self.triton_call(
                self.kernel, *(kwargs[n] for n in self.arg_names), grid=grid)
            output.copy_(result)
        return launch


def patch_segment_reduction(module):
    from .buffers import _native_cuda_active

    kernel = getattr(module, "reduce_segments", None)
    if kernel is None or isinstance(kernel, _SegmentReduction) or not _native_cuda_active(jt):
        return False
    from .cuda_rms_norm import HAS_KERNEL_FRONTEND, kernel_api
    if not HAS_KERNEL_FRONTEND:
        return False
    set_attr(module, "reduce_segments",
             _SegmentReduction(kernel, kernel_api.triton_call, kernel_api.TensorSpec))
    return True


PATCHES = {
    "vllm.v1.attention.ops.triton_unified_attention": patch_segment_reduction,
    "vllm.v1.attention.backends.triton_attn": patch_triton_attention_impl,
    "vllm.model_executor.layers.attention.attention": patch_attention_direct_call,
}


_METADATA_FIELDS = ("seq_lens", "block_table", "slot_mapping", "query_start_loc")


def _metadata_tensors(metadata):
    if isinstance(metadata, dict):
        groups = [metadata]
    elif isinstance(metadata, list):
        groups = [g for g in metadata if isinstance(g, dict)]
    else:
        return []
    found, seen = [], set()
    for group in groups:
        for m in group.values():
            for name in _METADATA_FIELDS:
                v = getattr(m, name, None)
                if isinstance(v, jt.Var) and id(v) not in seen:
                    seen.add(id(v))
                    found.append(v)
    return found


def _decode_metadata_now():
    import sys as _sys
    forward_context = _sys.modules.get("vllm.forward_context")
    if forward_context is None:
        return None
    try:
        metadata = forward_context.get_forward_context().attn_metadata
    except Exception:
        return None
    if isinstance(metadata, dict):
        groups = [metadata]
    elif isinstance(metadata, list):
        groups = [g for g in metadata if isinstance(g, dict)]
    else:
        return None
    if not groups:
        return None
    for group in groups:
        for m in group.values():
            if getattr(m, "max_query_len", None) != 1:
                return None
    return metadata


class _ReplayModel:
    """Call the decoder through one explicit replay per decode step."""

    def __init__(self, model):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_replay", None)
        object.__setattr__(self, "_template", None)
        object.__setattr__(self, "_calls", 0)
        object.__setattr__(self, "_real", False)
        object.__setattr__(self, "_initial_shape", None)
        object.__setattr__(self, "_replays", {})
        object.__setattr__(self, "_templates", {})

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_model"), name)

    def _capture(self, metadata):
        object.__setattr__(self, "_template", metadata)
        try:
            replay = jt.graph_replay(self._step, allow_state=True)
        except TypeError:
            # A core without the explicit state opt-in: the capture is taken
            # at a step boundary the caller chose, which is what that opt-in
            # asserts.
            replay = jt.graph_replay(self._step)
        if os.environ.get("JITTOR_VLLM_REPLAY_NO_DEVICE_GRAPH") == "1":
            replay._record_cuda_graph = lambda cap: False
        return replay

    def _drop(self):
        replay = object.__getattribute__(self, "_replay")
        object.__setattr__(self, "_replay", None)
        object.__setattr__(self, "_template", None)
        for cached in object.__getattribute__(self, "_replays").values():
            cached.invalidate()
        object.__getattribute__(self, "_replays").clear()
        object.__getattribute__(self, "_templates").clear()
        if replay is not None:
            # The capture's pending nodes run once while it is released; do
            # that before the mirrors are refreshed.
            replay.invalidate()

    def __call__(self, *args, **kwargs):
        if (not args and os.environ.get("JITTOR_VLLM_DECODE_REPLAY") == "1"
                and kwargs.get("input_ids") is not None
                and kwargs.get("inputs_embeds") is None):
            metadata = _decode_metadata_now()
            if metadata is not None:
                values = _metadata_tensors(metadata)
                if len(values) == 4:
                    calls = object.__getattribute__(self, "_calls") + 1
                    object.__setattr__(self, "_calls", calls)
                    skip = int(os.environ.get("JITTOR_VLLM_REPLAY_SKIP", "6"))
                    ids = kwargs.get("input_ids")
                    dummy = False
                    if not object.__getattribute__(self, "_real"):
                        if ids is not None and int(ids.numel()) > 0:
                            ids_np = ids.numpy().reshape(-1)
                            dummy = bool((ids_np <= 1).all())
                            if not dummy:
                                object.__setattr__(self, "_real", True)
                    if calls < skip or dummy:
                        return object.__getattribute__(self, "_model")(
                            *args, **kwargs)
                    dirty = [entry for entry in _MIRRORS.values() if entry[2]]
                    if dirty:
                        # Dropped by default. A kept capture reads the mirror
                        # buffer it recorded at capture time; a later prompt's
                        # rows never reach that buffer, so keeping it serves
                        # the first prompt's context (issue #59). An in-place
                        # refresh keeps the mirror Var, which is what
                        # JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1 relies on, but
                        # that only holds while the served prompt does not
                        # change.
                        if not (os.environ.get("JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH",
                                               "0") != "0"
                                and os.environ.get(
                                    "JITTOR_VLLM_MIRROR_INPLACE", "1") != "0"):
                            self._drop()
                        for entry in dirty:
                            entry[1]._copy_into(entry[0])
                            entry[2] = False
                        jt.sync([entry[1] for entry in dirty])
                        object.__setattr__(self, "_template", metadata)
                    multi = os.environ.get(
                        "JITTOR_VLLM_REPLAY_MULTI") == "1"
                    shape = int(ids.numel())
                    initial = object.__getattribute__(self, "_initial_shape")
                    if initial is None:
                        object.__setattr__(self, "_initial_shape", shape)
                        initial = shape
                    if (shape < initial
                            and os.environ.get(
                                "JITTOR_VLLM_REPLAY_SMALLER_SHAPES",
                                "0") != "1"):
                        # A replay is recorded at one batch size, and one taken
                        # after the batch has already shrunk does not reproduce
                        # the eager step: with batch 8 -> 1 the remaining
                        # request's decode diverged from eager from that step
                        # on.  Smaller batches keep the eager path, which is
                        # text-identical to torch; the full batch still
                        # replays.
                        return object.__getattribute__(self, "_model")(
                            *args, **kwargs)
                    if multi:
                        # One capture per batch size: the decode batch shrinks
                        # as requests finish, and a replay cannot change
                        # shape.  A fresh shape costs one eager step and is
                        # then reused for as long as the engine lives.
                        replays = object.__getattribute__(self, "_replays")
                        templates = object.__getattribute__(
                            self, "_templates")
                        replay = replays.get(shape)
                        if replay is None:
                            templates[shape] = metadata
                            replay = self._capture(metadata)
                            replays[shape] = replay
                        object.__setattr__(self, "_template",
                                           templates[shape])
                    else:
                        replay = object.__getattribute__(self, "_replay")
                        if replay is None:
                            replay = self._capture(metadata)
                            object.__setattr__(self, "_replay", replay)
                    result = replay(kwargs["input_ids"],
                                    kwargs.get("positions"), *values)
                    if (os.environ.get("JITTOR_VLLM_REPLAY_STATS") == "1"
                            and calls % 8 == 0):
                        print("REPLAY_STATS", calls, replay.stats,
                              replay._graph_refused, flush=True)
                    return result
        return object.__getattribute__(self, "_model")(*args, **kwargs)

    def _step(self, input_ids, positions, seq_lens, block_table,
              slot_mapping, query_start_loc):
        import sys as _sys
        template = object.__getattribute__(self, "_template")
        context = _sys.modules["vllm.forward_context"].get_forward_context()
        original_meta = context.attn_metadata
        original_slots = getattr(context, "slot_mapping", None)
        groups = [template] if isinstance(template, dict) else template
        cloned = []
        for group in groups:
            layer_metadata = {}
            for name, meta in group.items():
                item = _copy.copy(meta)
                item.seq_lens = seq_lens
                item.block_table = block_table
                item.slot_mapping = slot_mapping
                item.query_start_loc = query_start_loc
                layer_metadata[name] = item
            cloned.append(layer_metadata)
        context.attn_metadata = cloned[0] if isinstance(template, dict) else cloned
        if isinstance(original_slots, dict):
            context.slot_mapping = {k: slot_mapping for k in original_slots}
        elif isinstance(original_slots, list):
            context.slot_mapping = [{k: slot_mapping for k in g}
                                    for g in original_slots]
        with jt.flag_scope(auto_graph_replay=0):
            try:
                return object.__getattribute__(self, "_model")(
                    input_ids=input_ids, positions=positions,
                    intermediate_tensors=None)
            finally:
                context.attn_metadata = original_meta
                if original_slots is not None:
                    context.slot_mapping = original_slots


def _install_decode_replay():
    if os.environ.get("JITTOR_VLLM_DECODE_REPLAY") != "1":
        return False
    import importlib
    from jittor.compat.transaction import set_attr as _set
    try:
        module = importlib.import_module("vllm.v1.worker.gpu.model_runner")
    except Exception:
        return False
    runner = getattr(module, "GPUModelRunner", None)
    if runner is None or getattr(runner, "_jittor_explicit_replay", False):
        return False
    original_execute = runner.execute_model

    def execute_model(self, *a, **k):
        model = getattr(self, "model", None)
        if model is not None and not isinstance(model, _ReplayModel):
            object.__setattr__(self, "model", _ReplayModel(model))
        return original_execute(self, *a, **k)

    _set(runner, "execute_model", execute_model)
    _set(runner, "_jittor_explicit_replay", True)
    print("EXPLICIT_REPLAY_INSTALLED", flush=True)
    return True


