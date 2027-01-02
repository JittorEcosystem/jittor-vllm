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
import sys
import weakref

import jittor as jt
from jittor.compat.transaction import active_transaction, set_attr
from ._guards import (
    core_nn_op,
    core_op_accepts,
    core_ops_enabled,
    dtype_name,
    host_numpy,
    is_float_dtype as _is_float_dtype,
    jittor_float_dtype,
    tensor_method_call,
)
from .buffers import _acl_active

_PATCHED = "_jittor_decode_attention"
_ORIGINAL = "_jittor_original_forward"
_ORIGINAL_UPDATE = "_jittor_original_kv_update"

#: Whether the cache write is forced before attention reads it. Set to 0 to
#: measure the ordering the lazy graph already provides.
_SYNC_KV = os.environ.get("JITTOR_VLLM_KV_SYNC", "1") != "0"

#: The smallest logit a masked position can take. Scores are float32.
_MASKED = -1.0e30


def _native_cuda_ready():
    """Return True only on native CUDA (never CPU, ACL, or incomplete stubs)."""
    from .buffers import _native_cuda_active
    return _native_cuda_active(jt)


def _auto_graph_replay_active():
    flags = getattr(jt, "flags", None)
    return bool(flags is not None and getattr(flags, "auto_graph_replay", 0))


def _cuda_attn_runtime_active():
    return _native_cuda_ready() and not _auto_graph_replay_active()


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
    if not _native_cuda_ready():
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
    return jt.code(tuple(kv_cache.shape), kv_cache.dtype,
                   [rows, kv_cache, slot_mapping], cuda_src=_COPY_SCATTER_SRC)


_HEAD_IDS_CACHE = {}
_PREFILL_KV_TOKENS = [None]
_ACL_LAST_BLOCK_SIZE = [16]


_SCATTER_KV_SCALAR_BSHD_SRC = r"""
__global__ static void scatter_kv_scalar_bshd(@ARGS_DEF) {
    @PRECALC
    const int D = in0_shape2;
    const int KH = in0_shape1;
    const int S = __S__;
    const int64_t total = (int64_t)in0_shape0 * KH * D;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        const int d = (int)(idx % D);
        const int64_t tmp = idx / D;
        const int kh = (int)(tmp % KH);
        const int tok = (int)(tmp / KH);
        const int slot = (int)@in2(tok);
        if (slot < 0) continue;
        const int blk = slot / S;
        const int off = slot % S;
        @out0(blk, off, kh, d) = (out0_type)@in0(tok, kh, d);
        @out0(blk, off, kh, d + D) = (out0_type)@in1(tok, kh, d);
    }
}
{
    int64_t total = (int64_t)in0_shape0 * in0_shape1 * in0_shape2;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    if (blocks > 0) scatter_kv_scalar_bshd<<<blocks, threads>>>(@ARGS);
}
"""

_SCATTER_KV_SCALAR_BHSD_SRC = _SCATTER_KV_SCALAR_BSHD_SRC.replace(
    "scatter_kv_scalar_bshd", "scatter_kv_scalar_bhsd"
).replace(
    "@out0(blk, off, kh, d)", "@out0(blk, kh, off, d)"
).replace(
    "@out0(blk, off, kh, d + D)", "@out0(blk, kh, off, d + D)"
)

_SCATTER_KV_SCALAR_BSHD_VIEW_SRC = _SCATTER_KV_SCALAR_BSHD_SRC.replace(
    "scatter_kv_scalar_bshd", "scatter_kv_scalar_bshd_view"
).replace(
    "@PRECALC",
    "@PRECALC\n    __PREV_DEP__\n    if (blockIdx.x == 0 && threadIdx.x == 0) @out0(0) = 0;",
).replace(
    "@out0(blk, off, kh, d) = (out0_type)",
    "(*const_cast<in3_type*>(&@in3(blk, off, kh, d))) = (in3_type)",
).replace(
    "@out0(blk, off, kh, d + D) = (out0_type)",
    "(*const_cast<in3_type*>(&@in3(blk, off, kh, d + D))) = (in3_type)",
).replace(
    "if (blocks > 0) scatter_kv_scalar_bshd_view<<<blocks, threads>>>(@ARGS);",
    "if (blocks == 0) blocks = 1;\n    scatter_kv_scalar_bshd_view<<<blocks, threads>>>(@ARGS);",
)

_SCATTER_KV_SCALAR_BHSD_VIEW_SRC = _SCATTER_KV_SCALAR_BSHD_VIEW_SRC.replace(
    "scatter_kv_scalar_bshd_view", "scatter_kv_scalar_bhsd_view"
).replace(
    "@in3(blk, off, kh, d)", "@in3(blk, kh, off, d)"
).replace(
    "@in3(blk, off, kh, d + D)", "@in3(blk, kh, off, d + D)"
)


def _launch_view_scatter(key, value, slot_mapping, phys_cache, template,
                         replacements):
    """Run an in-place CUDA scatter kernel on a sliced/view KV cache."""
    if jt.flags.keep_graph == 2 and _CAPTURED_SIDE_EFFECTS is None:
        return False
    prev_dep = None
    if jt.flags.keep_graph == 2 and _CAPTURED_SCATTER_TOKENS is not None:
        prev_entry = _CAPTURED_SCATTER_TOKENS.get(id(phys_cache))
        if prev_entry is not None and prev_entry[0] is phys_cache:
            prev_dep = prev_entry[1]
    prev_guard = (
        "if (@in4(0) == 0x7fffffff) return;" if prev_dep is not None else ""
    )
    source = template.replace("__PREV_DEP__", prev_guard)
    for token_name, replacement in replacements:
        source = source.replace(token_name, replacement)
    if jt.flags.keep_graph != 2:
        # Flush any prior lazy readers (e.g. a queued clone of the pool/view)
        # onto the stream before overwriting slots in place.
        jt.sync_all(False)
    inputs = [key, value, slot_mapping, phys_cache]
    if prev_dep is not None:
        inputs.append(prev_dep)
    token = jt.code((1,), jt.int32, inputs, cuda_src=source)
    if jt.flags.keep_graph == 2:
        _CAPTURED_SIDE_EFFECTS.append(token)
        if _CAPTURED_SCATTER_TOKENS is not None:
            _CAPTURED_SCATTER_TOKENS[id(phys_cache)] = (phys_cache, token)
    else:
        jt.sync([token], False, False)
    return True


def _scatter_kv_cuda_safe(key, value, kv_cache, slot_mapping):
    """Negative-slot-safe CUDA scatter supporting FP32/FP16/BF16 & BHSD/BSHD."""
    if (not _native_cuda_ready() or not _is_float_dtype(kv_cache.dtype)
            or not isinstance(kv_cache, jt.Var) or kv_cache.ndim != 4):
        return False
    block_size = int(kv_cache.shape[2])
    head_dim = int(key.shape[-1])
    if int(kv_cache.shape[-1]) != 2 * head_dim:
        return False
    phys_info = _kv_cache_physical(kv_cache, allow_mirrored=True)
    if phys_info is None:
        if not _tensor_is_contiguous(kv_cache):
            return False
        phys_cache, is_bshd = kv_cache, False
    else:
        phys_cache, is_bshd = phys_info
    if not _tensor_is_contiguous(key):
        key = key.clone()
    if not _tensor_is_contiguous(value):
        value = value.clone()
    if not _tensor_is_contiguous(slot_mapping):
        slot_mapping = slot_mapping.clone()
    is_view = getattr(phys_cache, "_base", None) is not None
    if is_view:
        template = (_SCATTER_KV_SCALAR_BSHD_VIEW_SRC if is_bshd
                    else _SCATTER_KV_SCALAR_BHSD_VIEW_SRC)
        return _launch_view_scatter(
            key, value, slot_mapping, phys_cache, template,
            (("__S__", str(block_size)),),
        )
    keep_graph = getattr(getattr(jt, "flags", None), "keep_graph", 0)
    if (not is_view and keep_graph != 2
            and key.ndim == 3 and value.ndim == 3
            and _tensor_is_contiguous(phys_cache)):
        core_rc = core_nn_op("reshape_and_cache", jt)
        if (core_op_accepts(core_rc, "layout")
                and dtype_name(key) == dtype_name(value) == dtype_name(phys_cache)):
            no_grad = getattr(jt, "no_grad", None)
            if callable(no_grad):
                with no_grad():
                    core_rc(
                        key, value, phys_cache, slot_mapping,
                        layout="bshd" if is_bshd else "bhsd",
                    )
            else:
                core_rc(
                    key, value, phys_cache, slot_mapping,
                    layout="bshd" if is_bshd else "bhsd",
                )
            if _SYNC_KV and _CAPTURED_SIDE_EFFECTS is None:
                jt.sync([phys_cache], False, False)
            return True
    template = (_SCATTER_KV_SCALAR_BSHD_SRC if is_bshd
                else _SCATTER_KV_SCALAR_BHSD_SRC)
    source = template.replace("__S__", str(block_size))
    jt.code([key, value, slot_mapping], [phys_cache], cuda_src=source)
    if _SYNC_KV and jt.flags.keep_graph != 2 and _CAPTURED_SIDE_EFFECTS is None:
        jt.sync([phys_cache], False, False)
    return True


def _scatter_kv(key, value, kv_cache, slot_mapping):
    """Write this step's key/value rows into the paged cache, in place.

    ``slot_mapping`` names one flat slot per token; negative slots are ignored
    as padding so they never wrap around to the last block.
    """
    block_size = int(kv_cache.shape[2])
    _ACL_LAST_BLOCK_SIZE[0] = block_size
    if _acl_active(jt) and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
        from .acl_serving_kernels import acl_kv_cache_scatter_5d
        toks = _PREFILL_KV_TOKENS[0]
        if toks is not None:
            res, tok = acl_kv_cache_scatter_5d(
                kv_cache, slot_mapping, key, value, emit_token=True,
            )
            toks.append(tok)
        else:
            res = acl_kv_cache_scatter_5d(kv_cache, slot_mapping, key, value)
        if os.environ.get("JITTOR_VLLM_ACL_KV_SYNC", "0") == "1":
            jt.sync([res])
        return kv_cache
    if jt.flags.keep_graph == 2:
        if _scatter_kv_cuda_safe(key, value, kv_cache, slot_mapping):
            return kv_cache
    if not (_acl_active(jt) and jt.flags.keep_graph == 2):
        slot_np = host_numpy(slot_mapping).reshape(-1)
        if (slot_np < 0).any():
            if _scatter_kv_cuda_safe(key, value, kv_cache, slot_mapping):
                return kv_cache
            import numpy as _np
            valid_idx = _np.flatnonzero(slot_np >= 0).astype(_np.int64)
            if valid_idx.size == 0:
                return kv_cache
            keep = jt.array(valid_idx)
            slot_mapping = slot_mapping[keep]
            key = key[keep]
            value = value[keep]
    if os.environ.get("JITTOR_VLLM_SPLIT_CACHE", "1") == "0" or _acl_active(jt):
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
    if _acl_active(jt):
        kv_heads = int(kv_cache.shape[1])
        head_ids = _HEAD_IDS_CACHE.get(kv_heads)
        if head_ids is None:
            head_ids = jt.arange(kv_heads, dtype="int32")
            _HEAD_IDS_CACHE[kv_heads] = head_ids
        n_tok = int(blocks.shape[0])
        b_idx = blocks.cast("int32").reshape((-1, 1)).broadcast((n_tok, kv_heads)).contiguous()
        h_idx = head_ids.reshape((1, kv_heads)).broadcast((n_tok, kv_heads)).contiguous()
        o_idx = offsets.cast("int32").reshape((-1, 1)).broadcast((n_tok, kv_heads)).contiguous()
        from .acl_serving_kernels import acl_kv_cache_scatter_4d
        # In-place update directly into kv_cache (outputs=[kv_cache] -> zero 41 GiB buffer copy)
        res = acl_kv_cache_scatter_4d(kv_cache, rows, b_idx, h_idx, o_idx)
        if os.environ.get("JITTOR_VLLM_ACL_KV_SYNC", "0") == "1":
            jt.sync([res])
        return kv_cache
    kv_cache[blocks, :, offsets, :] = rows
    # The attention that follows reads this cache through a different call.
    # Force the write now so the read cannot be scheduled ahead of it: the
    # dependency vLLM expresses for its own kernels as a dummy tensor has no
    # meaning in a lazy graph that was handed two independent statements.
    if _SYNC_KV:
        jt.sync([kv_cache])
    return kv_cache



_PHYS_CACHES = {}


def _tensor_is_contiguous(t):
    val = tensor_method_call(t, "is_contiguous", jt)
    return bool(val) if val is not None else False


def _tensor_storage_offset(t):
    val = tensor_method_call(t, "storage_offset", jt)
    return int(val) if val is not None else None


def _tensor_stride(t):
    val = tensor_method_call(t, "stride", jt)
    return tuple(int(x) for x in val) if val is not None else None


def _tensor_data_ptr(t):
    flags = getattr(jt, "flags", None)
    if flags is not None and getattr(flags, "keep_graph", 0) == 2:
        return None
    try:
        val = tensor_method_call(t, "data_ptr", jt)
        return int(val) if val is not None else None
    except Exception:
        return None


def _direct_kv_enabled():
    return os.environ.get("JITTOR_VLLM_DIRECT_KV_CACHE", "1") != "0"


def _is_scalar_causal(attn_metadata):
    causal = getattr(attn_metadata, "causal", True)
    return isinstance(causal, bool) and causal


def _sliding_window_left(impl):
    """Return left sliding-window distance (>=0), None if full causal, or -2 if unsupported."""
    sw = getattr(impl, "sliding_window", None)
    if sw is None:
        return None
    if isinstance(sw, (tuple, list)):
        if not any(int(x) >= 0 for x in sw):
            return None
        if len(sw) == 2 and int(sw[0]) >= 0 and int(sw[1]) == 0:
            return int(sw[0])
        return -2
    sw_i = int(sw)
    if sw_i < 0:
        return None
    return max(0, sw_i - 1)


def _plain_causal_decoder_eligible(impl, attn_metadata=None,
                                   output_scale=None,
                                   output_block_scale=None,
                                   allow_sliding_window=False):
    """Return whether ``impl`` + ``attn_metadata`` is plain causal decoder attention.

    Rejects sliding windows (except left-only causal sliding windows on Ascend
    ACL, where native kernels enforce the window), ALiBi slopes, logits soft
    caps, attention sinks, chunk lookback, KV-sharing layers, quantized
    KV/output, non-decoder attention types, cascade, multimodal prefix ranges,
    block bias, and non-causal masks so vLLM's upstream implementation handles
    them.
    """
    if output_scale is not None or output_block_scale is not None:
        return False
    if getattr(impl, "alibi_slopes", None) is not None:
        return False
    soft_cap = getattr(impl, "logits_soft_cap", None)
    if soft_cap is not None and float(soft_cap) != 0.0:
        return False
    if getattr(impl, "sinks", None) is not None:
        return False
    if getattr(impl, "kv_sharing_target_layer_name", None) is not None:
        return False
    lookback = getattr(impl, "chunk_lookback", None)
    if lookback is not None and int(lookback) >= 0:
        return False
    sw_left = _sliding_window_left(impl)
    if sw_left == -2:
        return False
    if sw_left is not None and not allow_sliding_window and not _acl_active(jt):
        return False
    kv_dtype = getattr(impl, "kv_cache_dtype", "auto")
    if kv_dtype is not None and str(kv_dtype).lower() not in (
            "auto", "bfloat16", "float16", "float32", "bf16", "fp16", "fp32"):
        return False
    if getattr(impl, "_is_per_token_head_quant", False):
        return False
    attn_type = getattr(impl, "attn_type", None)
    if attn_type is not None:
        name = str(getattr(attn_type, "value", attn_type)).lower()
        if name not in ("decoder", "attentiontype.decoder"):
            return False
    if attn_metadata is not None:
        if (getattr(attn_metadata, "use_cascade", False)
                or int(getattr(attn_metadata, "common_prefix_len", 0) or 0) != 0
                or getattr(attn_metadata, "rswa_window", None) is not None
                or getattr(attn_metadata, "rswa_prefix_lens", None) is not None
                or getattr(attn_metadata, "mm_prefix_range", None) is not None
                or getattr(attn_metadata, "mm_prefix_range_tensor", None) is not None
                or not _is_scalar_causal(attn_metadata)
                or getattr(attn_metadata, "block_bias", None) is not None
                or getattr(attn_metadata, "dcp_local_seq_lens", None) is not None):
            return False
    return True


def _kv_cache_physical(kv_cache, *, allow_mirrored=False):
    """Return ``(phys_var, is_bshd)`` for a contiguous BHSD or zero-copy BSHD
    (LBNHC) transposed KV cache view.

    Transposed BSHD views are cached via weak-reference finalizers keyed by
    ``id(kv_cache)`` so repeated CUDA-graph capture steps never call
    ``data_ptr()`` (which would trip Jittor's opaque-operation capture barrier)
    while releasing the view immediately when ``kv_cache`` is garbage-collected.
    """
    if (_acl_active(jt) or not _direct_kv_enabled() or not isinstance(kv_cache, jt.Var)
            or kv_cache.ndim != 4
            or (not allow_mirrored and _mirror_lookup(kv_cache) is not None)):
        return None
    flags = getattr(jt, "flags", None)
    keep_graph = getattr(flags, "keep_graph", 0) if flags is not None else 0
    if _tensor_is_contiguous(kv_cache):
        if keep_graph != 2 and not getattr(kv_cache, "is_finished", True):
            kv_cache.sync()
        return kv_cache, False
    key = id(kv_cache)
    entry = _PHYS_CACHES.get(key)
    if entry is not None and entry[0]() is kv_cache:
        if keep_graph == 2:
            return entry[1], True
        cached_ptr = entry[2] if len(entry) >= 3 else None
        live_ptr = _tensor_data_ptr(kv_cache)
        phys_ptr = _tensor_data_ptr(entry[1])
        if (cached_ptr is None or live_ptr is None
                or (live_ptr == cached_ptr and phys_ptr == cached_ptr)):
            return entry[1], True
        _PHYS_CACHES.pop(key, None)
    if keep_graph == 2:
        return None
    b, kh, s, w = (int(x) for x in kv_cache.shape)
    st = _tensor_stride(kv_cache)
    if (st is not None and len(st) == 4 and st[3] == 1 and st[1] == w
            and st[2] == kh * w and st[0] == s * kh * w):
        phys = kv_cache.transpose(1, 2)
        if _tensor_is_contiguous(phys) and phys.data_ptr() == kv_cache.data_ptr():
            if not phys.is_finished:
                phys.sync()
            live_ptr = int(kv_cache.data_ptr())
            if int(phys.data_ptr()) != live_ptr:
                return None
            try:
                def _evict(ref, k=key):
                    cur = _PHYS_CACHES.get(k)
                    if cur is not None and cur[0] is ref:
                        _PHYS_CACHES.pop(k, None)
                _PHYS_CACHES[key] = (weakref.ref(kv_cache, _evict), phys, live_ptr)
            except TypeError:
                pass
            return phys, True
    return None


_SCATTER_KV_VEC_BSHD_SRC = r"""
__global__ static void scatter_kv_vec_bshd(@ARGS_DEF) {
    @PRECALC
    constexpr int D = __D__;
    constexpr int KH = __KH__;
    constexpr int S = __S__;
    constexpr int VEC = D / 8; // 16 for D=128 (8 bf16/fp16 per uint4)
    const int64_t total_heads = (int64_t)in0_shape0 * KH;
    const int lane = threadIdx.x & (VEC - 1);
    const int h_in_blk = threadIdx.x / VEC;
    const int heads_per_blk = blockDim.x / VEC;
    for (int64_t idx = (int64_t)blockIdx.x * heads_per_blk + h_in_blk;
         idx < total_heads; idx += (int64_t)gridDim.x * heads_per_blk) {
        const int tok = (int)(idx / KH);
        const int kh = (int)(idx - (int64_t)tok * KH);
        const int slot = (int)@in2(tok);
        if (slot < 0) continue;
        const int blk = slot / S;
        const int off = slot % S;
        const uint4* k_src = reinterpret_cast<const uint4*>(&@in0(tok, kh, 0));
        const uint4* v_src = reinterpret_cast<const uint4*>(&@in1(tok, kh, 0));
        uint4* dst = reinterpret_cast<uint4*>(&@out0(blk, off, kh, 0));
        dst[lane] = k_src[lane];
        dst[lane + VEC] = v_src[lane];
    }
}
{
    constexpr int VEC = __D__ / 8;
    int threads = 256;
    int heads_per_blk = threads / VEC;
    int64_t total_heads = (int64_t)in0_shape0 * __KH__;
    int blocks = (int)((total_heads + heads_per_blk - 1) / heads_per_blk);
    if (blocks > 4096) blocks = 4096;
    if (blocks > 0) scatter_kv_vec_bshd<<<blocks, threads>>>(@ARGS);
}
"""


_SCATTER_KV_VEC_BHSD_SRC = _SCATTER_KV_VEC_BSHD_SRC.replace(
    "scatter_kv_vec_bshd", "scatter_kv_vec_bhsd"
).replace(
    "@out0(blk, off, kh, 0)", "@out0(blk, kh, off, 0)"
)

# For sliced views of a multi-layer KV pool (e.g. pool[L].transpose(1, 2)),
# Jittor's bound-output `jt.code(..., [view])` invokes `write_through_view`,
# which materializes a full-pool scatter index (8+ GiB on 36-layer models).
# Write directly into the contiguous view storage via `in3` and order writes
# via non-blocking stream submit (`jt.sync([token], False, False)`) in eager
# mode or explicit `_CAPTURED_SIDE_EFFECTS` during prefill graph capture.
_SCATTER_KV_VEC_BSHD_VIEW_SRC = _SCATTER_KV_VEC_BSHD_SRC.replace(
    "scatter_kv_vec_bshd", "scatter_kv_vec_bshd_view"
).replace(
    "@PRECALC",
    "@PRECALC\n    __PREV_DEP__\n    if (blockIdx.x == 0 && threadIdx.x == 0) @out0(0) = 0;",
).replace(
    "uint4* dst = reinterpret_cast<uint4*>(&@out0(blk, off, kh, 0));",
    "uint4* dst = reinterpret_cast<uint4*>(const_cast<in3_type*>(&@in3(blk, off, kh, 0)));",
).replace(
    "if (blocks > 0) scatter_kv_vec_bshd_view<<<blocks, threads>>>(@ARGS);",
    "if (blocks == 0) blocks = 1;\n    scatter_kv_vec_bshd_view<<<blocks, threads>>>(@ARGS);",
)

_SCATTER_KV_VEC_BHSD_VIEW_SRC = _SCATTER_KV_VEC_BSHD_VIEW_SRC.replace(
    "scatter_kv_vec_bshd_view", "scatter_kv_vec_bhsd_view"
).replace(
    "@in3(blk, off, kh, 0)", "@in3(blk, kh, off, 0)"
)

_CAPTURED_SIDE_EFFECTS = None
_CAPTURED_SCATTER_TOKENS = None


def _record_captured_side_effect(tok):
    """Append an in-place side-effect token when inside _ReplayModel._step capture."""
    if _CAPTURED_SIDE_EFFECTS is not None and tok is not None:
        _CAPTURED_SIDE_EFFECTS.append(tok)
        return True
    return False
_PURE_NEW_PREFILL_STEP = False


def _scatter_kv_direct(key, value, phys_cache, slot_mapping, is_bshd,
                       block_size, kv_heads):
    """Write ``(key, value)`` into a contiguous physical KV cache via one
    128-bit ``uint4`` CUDA kernel with zero host-device sync stall.
    """
    if not _native_cuda_ready():
        return False
    dtype_name = str(key.dtype).split(".")[-1]
    if dtype_name not in ("bfloat16", "float16"):
        return False
    if (str(value.dtype).split(".")[-1] != dtype_name
            or str(phys_cache.dtype).split(".")[-1] != dtype_name):
        return False
    phys_off = _tensor_storage_offset(phys_cache)
    if phys_off is None or (phys_off & 7) != 0 or not _tensor_is_contiguous(phys_cache):
        return False
    head_dim = int(key.shape[-1])
    if head_dim not in (64, 128, 256):
        return False
    if int(phys_cache.shape[-1]) != 2 * head_dim:
        return False
    k_off = _tensor_storage_offset(key)
    if not _tensor_is_contiguous(key) or k_off is None or (k_off & 7) != 0:
        key = key.clone()
    v_off = _tensor_storage_offset(value)
    if not _tensor_is_contiguous(value) or v_off is None or (v_off & 7) != 0:
        value = value.clone()
    if not _tensor_is_contiguous(slot_mapping):
        slot_mapping = slot_mapping.clone()
    is_view = getattr(phys_cache, "_base", None) is not None
    if is_view:
        template = (_SCATTER_KV_VEC_BSHD_VIEW_SRC if is_bshd
                    else _SCATTER_KV_VEC_BHSD_VIEW_SRC)
        return _launch_view_scatter(
            key, value, slot_mapping, phys_cache, template,
            (("__D__", str(head_dim)), ("__KH__", str(kv_heads)),
             ("__S__", str(block_size))),
        )
    template = _SCATTER_KV_VEC_BSHD_SRC if is_bshd else _SCATTER_KV_VEC_BHSD_SRC
    source = (template
              .replace("__D__", str(head_dim))
              .replace("__KH__", str(kv_heads))
              .replace("__S__", str(block_size)))
    jt.code([key, value, slot_mapping], [phys_cache], cuda_src=source)
    if jt.flags.keep_graph != 2 and _CAPTURED_SIDE_EFFECTS is None:
        jt.sync([phys_cache], False, False)
    return True


def _prefill_cudnn_sdpa(query, key, value, attn_metadata, scale):
    """Fresh causal BF16/FP16 prefill attention via cuDNN 9 TensorCore SDPA.

    Handles both uniform-length batches (zero D2H sync, CUDA-graph capturable)
    and ragged fresh prefill batches (one cached host length read per step).
    Returns ``None`` when prefix cache/chunked prefill/FP32/unsupported applies.
    """
    if os.environ.get("JITTOR_VLLM_CUDNN_PREFILL_ATTENTION", "1") == "0":
        return None
    if os.environ.get("VLLM_BATCH_INVARIANT") == "1":
        return None
    if not _native_cuda_ready() or not jt.flags.no_grad:
        return None
    if key is None or value is None:
        return None
    dtype_name = str(query.dtype).split(".")[-1]
    if dtype_name not in ("bfloat16", "float16"):
        return None
    if (str(key.dtype).split(".")[-1] != dtype_name
            or str(value.dtype).split(".")[-1] != dtype_name):
        return None
    if (getattr(attn_metadata, "use_cascade", False)
            or getattr(attn_metadata, "rswa_window", None) is not None
            or getattr(attn_metadata, "rswa_prefix_lens", None) is not None
            or getattr(attn_metadata, "mm_prefix_range", None) is not None
            or getattr(attn_metadata, "mm_prefix_range_tensor", None) is not None
            or int(getattr(attn_metadata, "common_prefix_len", 0) or 0) != 0
            or not _is_scalar_causal(attn_metadata)):
        return None
    max_q = int(getattr(attn_metadata, "max_query_len", 0))
    max_s = int(getattr(attn_metadata, "max_seq_len", 0))
    tokens = int(getattr(attn_metadata, "num_actual_tokens", 0))
    if (max_q <= 1 or max_q != max_s or tokens <= 0
            or tokens > int(query.shape[0])
            or tokens > int(key.shape[0])
            or tokens > int(value.shape[0])):
        return None
    num_reqs = int(attn_metadata.seq_lens.numel())
    if num_reqs <= 0 or int(attn_metadata.query_start_loc.numel()) != num_reqs + 1:
        return None
    heads, head_dim = int(query.shape[1]), int(query.shape[2])
    kv_heads = int(key.shape[1])
    if kv_heads <= 0 or heads % kv_heads != 0 or int(key.shape[2]) != head_dim:
        return None
    if head_dim < 32 or head_dim > 256 or (head_dim % 8) != 0:
        return None

    q_act = query[:tokens]
    k_act = key[:tokens]
    v_act = value[:tokens]
    if not _tensor_is_contiguous(q_act):
        q_act = q_act.clone()
    if not _tensor_is_contiguous(k_act):
        k_act = k_act.clone()
    if not _tensor_is_contiguous(v_act):
        v_act = v_act.clone()

    def _run_causal_bshd_sdpa(q_seg, k_seg, v_seg, batch, seq_len, span=None):
        if span is not None:
            s, e = span
            q_seg = q_seg[s:e]
        q4 = q_seg.reshape((batch, seq_len, heads, head_dim)).transpose(0, 2, 1, 3)
        if span is not None:
            k_seg = k_seg[s:e]
        k4 = k_seg.reshape((batch, seq_len, kv_heads, head_dim)).transpose(0, 2, 1, 3)
        if span is not None:
            v_seg = v_seg[s:e]
        v4 = v_seg.reshape((batch, seq_len, kv_heads, head_dim)).transpose(0, 2, 1, 3)
        out = jt.nn.scaled_dot_product_attention(
            q4, k4, v4,
            is_causal=True,
            scale=float(scale),
            enable_gqa=(heads != kv_heads),
        )
        return out.transpose(0, 2, 1, 3).reshape((batch * seq_len, heads, head_dim))

    # Case A: Uniform fresh prefill. Since each q_len <= max_q and sum(q_len) ==
    # num_reqs * max_q, every request has q_len == max_q; combined with
    # seq_len >= q_len and max_seq_len == max_q, every request has seq_len == q_len.
    # Passing zero-copy [B, H, S, D] transpose views lets jt.nn.scaled_dot_product_attention
    # peel back to zero-copy BSHD cuDNN 9 FlashAttention (with autotune under capture).
    if tokens == num_reqs * max_q:
        return _run_causal_bshd_sdpa(q_act, k_act, v_act, num_reqs, max_q)

    # Case B: Ragged fresh prefill (e.g. mixed prompt lengths).
    is_tracing = jt.flags.keep_graph == 2 or _CAPTURED_SIDE_EFFECTS is not None
    # Inside _ReplayModel._prefill_call (no prefix cache, no chunked prefill,
    # all requests brand new), every sequence is guaranteed fresh (seq_len == q_len)
    # without needing any host sync. Otherwise verify freshness once per step.
    guaranteed_fresh = _PURE_NEW_PREFILL_STEP
    ranges = None
    if not guaranteed_fresh:
        if is_tracing:
            return None
        ranges = getattr(attn_metadata, "_jittor_prefill_ranges", None)
        if ranges is None:
            starts = [int(x) for x in host_numpy(attn_metadata.query_start_loc).reshape(-1)]
            slens = [int(x) for x in host_numpy(attn_metadata.seq_lens).reshape(-1)]
            fresh = (len(starts) == num_reqs + 1 and starts[0] == 0
                     and starts[-1] == tokens)
            pairs = []
            if fresh:
                for i in range(num_reqs):
                    s, e = starts[i], starts[i + 1]
                    qlen = e - s
                    if qlen <= 0 or qlen != slens[i]:
                        fresh = False
                        break
                    pairs.append((s, e, qlen))
            ranges = tuple(pairs) if fresh else ()
            try:
                setattr(attn_metadata, "_jittor_prefill_ranges", ranges)
            except Exception:
                pass
        if not ranges:
            return None

    # Fast path: single cuDNN 9 native ragged/varlen FlashAttention launch via
    # public jt.nn.varlen_scaled_dot_product_attention!
    # Zero Python loop, zero jt.concat copy, 100% CUDA Graph capturable.
    if os.environ.get("JITTOR_VLLM_CUDNN_VARLEN_PREFILL", "1") != "0":
        qsl = attn_metadata.query_start_loc
        seq_l = attn_metadata.seq_lens
        seq_i32 = seq_l if str(seq_l.dtype).split(".")[-1] == "int32" else seq_l.int32()
        qsl_i32 = qsl if str(qsl.dtype).split(".")[-1] == "int32" else qsl.int32()
        try:
            return jt.nn.varlen_scaled_dot_product_attention(
                q_act, k_act, v_act,
                seq_lens_q=seq_i32,
                cu_seqlens_q=qsl_i32,
                max_seqlen_q=max_q,
                scale=float(scale),
                is_causal=True,
            )
        except (NotImplementedError, TypeError):
            pass

    if is_tracing or not ranges:
        return None
    parts = [
        _run_causal_bshd_sdpa(q_act, k_act, v_act, 1, qlen, span=(s, e))
        for s, e, qlen in ranges
    ]
    return parts[0] if len(parts) == 1 else jt.concat(parts, dim=0)


_PREFILL_ATTN_SRC = """
__global__ static void prefill_attn(@ARGS_DEF) {
    @PRECALC
    __DEP_GUARD__
    extern __shared__ float sh[];
    const int D = __D__;
    const int H = __H__;
    const int KH = __KH__;
    const int S = __S__;
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int R = in3_shape0;
    int r = 0;
    for (int i = 0; i < R; ++i) {
        if (tok < (int)@in4(i + 1)) {
            r = i;
            break;
        }
    }
    const int a = (int)@in4(r);
    const int b = (int)@in4(r + 1);
    const int qlen = b - a;
    const int L = (int)@in3(r);
    const int qpos = L - qlen + (tok - a);
    const int kh = h / (H / KH);
    const float qv = (float)@in0(tok, h, d);
    float acc = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    for (int k = 0; k <= qpos; ++k) {
        const int pb = (int)@in2(r, k / S);
        const int off = k % S;
        const float kv = (float)@in1(pb, kh, off, d);
        const float vv = (float)@in1(pb, kh, off, D + d);
        sh[d] = qv * kv;
        __syncthreads();
        for (int st = D >> 1; st > 0; st >>= 1) {
            if (d < st) {
                sh[d] += sh[d + st];
            }
            __syncthreads();
        }
        const float sc = sh[0] * __SCALE__;
        __syncthreads();
        const float nm = fmaxf(m, sc);
        const float al = __expf(m - nm);
        const float w = __expf(sc - nm);
        acc = acc * al + w * vv;
        l = l * al + w;
        m = nm;
        __syncthreads();
    }
    const float denom = l > 0.0f ? l : 1.0f;
    @out0(tok, h, d) = (out0_type)(acc / denom);
}
prefill_attn<<<dim3(in0_shape0, __H__), __D__, __D__ * sizeof(float)>>>(@ARGS);
"""


_PREFILL_BF16_TILED_SRC = r"""
__global__ static void prefill_bf16_tiled(@ARGS_DEF) {
    @PRECALC
    __DEP_GUARD__
    constexpr int D = 128;
    constexpr int Tile = 32;
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    int request = 0;
    for (; request < in3_shape0 - 1; ++request) {
        if (tok < (int)@in4(request + 1)) break;
    }
    const int last = (int)@in3(request) - (int)@in4(request + 1) + tok;
    const int kv_head = head / (__H__ / __KH__);
    const int lane = d % 32;
    const int warp = d / 32;
    const float q0 = (float)@in0(tok, head, lane);
    const float q1 = (float)@in0(tok, head, lane + 32);
    const float q2 = (float)@in0(tok, head, lane + 64);
    const float q3 = (float)@in0(tok, head, lane + 96);
    __shared__ float scores[Tile];
    __shared__ float weights[Tile];
    __shared__ float max_score, alpha, denominator;
    if (d == 0) {
        max_score = -1.0e30f;
        denominator = 0.0f;
    }
    __syncthreads();
    float acc = 0.0f;
    for (int start = 0; start <= last; start += Tile) {
        const int count = min(Tile, last - start + 1);
        // Four warps compute distinct QK scores for the same output row.
        for (int i = warp; i < Tile; i += 4) {
            float score = -1.0e30f;
            if (i < count) {
                const int key = start + i;
                const int block = (int)@in2(request, key / __S__);
                const int offset = key % __S__;
                float dot = q0 * (float)@in1(block, kv_head, offset, lane);
                dot = fmaf(q1, (float)@in1(block, kv_head, offset, lane + 32), dot);
                dot = fmaf(q2, (float)@in1(block, kv_head, offset, lane + 64), dot);
                dot = fmaf(q3, (float)@in1(block, kv_head, offset, lane + 96), dot);
                for (int shift = 16; shift > 0; shift >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, shift);
                score = dot * (float)__SCALE__;
            }
            if (lane == 0) scores[i] = score;
        }
        __syncthreads();
        if (warp == 0) {
            const float score = scores[lane];
            float tile_max = score;
            for (int shift = 16; shift > 0; shift >>= 1)
                tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffffu, tile_max, shift));
            const float updated_max = fmaxf(max_score, __shfl_sync(0xffffffffu, tile_max, 0));
            const float weight = __expf(score - updated_max);
            // Preserve vLLM's BF16 P*V input boundary; keep the denominator FP32.
            weights[lane] = (float)out0_type(weight);
            float sum = weight;
            for (int shift = 16; shift > 0; shift >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, shift);
            if (lane == 0) {
                alpha = __expf(max_score - updated_max);
                denominator = denominator * alpha + sum;
                max_score = updated_max;
            }
        }
        __syncthreads();
        float tile_acc = 0.0f;
        for (int i = 0; i < count; ++i) {
            const int key = start + i;
            const int block = (int)@in2(request, key / __S__);
            const int offset = key % __S__;
            tile_acc = fmaf(weights[i], (float)@in1(block, kv_head, offset, D + d), tile_acc);
        }
        acc = acc * alpha + tile_acc;
        __syncthreads();
    }
    @out0(tok, head, d) = out0_type(acc / denominator);
}
prefill_bf16_tiled<<<dim3(in0_shape0, __H__), 128>>>(@ARGS);
"""


class _UncapturablePrefillError(Exception):
    """Raised if CUDA prefill step capture would fall through to external attention."""


_MAX_NATIVE_PREFILL_QUERY = 128
_PREFILL_REPLAY_DTYPES = ("float32", "torch.float32", "bfloat16", "torch.bfloat16")
_CUDNN_PREFILL_DTYPES = ("bfloat16", "float16")


def _cuda_prefill_replay_layer_eligible(impl, meta, cache, tokens, num_reqs,
                                        use_cudnn_prefill, max_cudnn_q):
    """Return whether a CUDA prefill layer is handled by a capturable Jittor kernel.

    Prevents ``_ReplayModel._prefill_call`` from capturing steps that would
    fall through to upstream Triton ``unified_attention`` (which is not part of
    Jittor's captured graph and would be omitted on replay).
    """
    max_q = int(getattr(meta, "max_query_len", 0))
    max_s = int(getattr(meta, "max_seq_len", 0))
    if max_q <= 1 or max_s != max_q or tokens <= 0 or num_reqs <= 0:
        return False
    width = int(cache.shape[-1])
    impl_head = getattr(impl, "head_size", None)
    if isinstance(impl_head, int) and not isinstance(impl_head, bool) and impl_head > 0:
        head_dim = impl_head
    elif width > 0 and (width % 2) == 0:
        head_dim = width // 2
    else:
        return False
    if head_dim <= 0 or width < 2 * head_dim:
        return False
    num_heads = getattr(impl, "num_heads", None)
    num_kv_heads = getattr(impl, "num_kv_heads", None)
    if (isinstance(num_heads, int) and not isinstance(num_heads, bool)
            and isinstance(num_kv_heads, int) and not isinstance(num_kv_heads, bool)):
        if num_kv_heads <= 0 or num_heads <= 0 or (num_heads % num_kv_heads) != 0:
            return False
    dtype_s = str(cache.dtype).split(".")[-1]
    cudnn_ok = (
        use_cudnn_prefill
        and dtype_s in _CUDNN_PREFILL_DTYPES
        and max_q <= max_cudnn_q
        and 32 <= head_dim <= 256
        and (head_dim % 8) == 0
        and (
            tokens == num_reqs * max_q
            or (
                os.environ.get("JITTOR_VLLM_CUDNN_VARLEN_PREFILL", "1") != "0"
                and callable(getattr(getattr(jt, "nn", None),
                                     "varlen_scaled_dot_product_attention", None))
            )
        )
    )
    native_limit = min(_MAX_NATIVE_PREFILL_QUERY, max_cudnn_q)
    native_ok = (
        max_q <= native_limit
        and tokens <= 4096
        and head_dim <= 256
        and (head_dim & (head_dim - 1)) == 0
    )
    return cudnn_ok or native_ok


def _prefill_shapes(attn_metadata, query, kv_cache):
    """Whether this call is a plain causal prefill these operations answer."""
    if kv_cache.ndim != 4 or getattr(attn_metadata, "use_cascade", False):
        return False
    if getattr(attn_metadata, "rswa_window", None) is not None:
        return False
    if int(getattr(attn_metadata, "common_prefix_len", 0) or 0) != 0:
        return False
    if (int(getattr(attn_metadata, "max_query_len", 0)) > _MAX_NATIVE_PREFILL_QUERY
            or int(getattr(attn_metadata, "max_seq_len", 0)) > _MAX_NATIVE_PREFILL_QUERY):
        # The pinned Triton kernel handles longer queries and cached contexts.
        return False
    tokens, heads, _ = (int(s) for s in query.shape)
    kv_heads = int(kv_cache.shape[1])
    return (tokens > 0 and tokens == int(attn_metadata.num_actual_tokens)
            and int(attn_metadata.seq_lens.numel()) >= 1
            and int(attn_metadata.query_start_loc.numel())
            == int(attn_metadata.seq_lens.numel()) + 1
            and kv_heads > 0 and heads % kv_heads == 0)


def _prefill_attention(query, kv_cache, block_table, seq_lens,
                       query_start_loc, scale):
    """Causal paged prefill attention as one jt.code kernel.

    Enabled by default on CUDA (``JITTOR_VLLM_JITTOR_PREFILL_ATTENTION=0``
    disables it). The CUDA kernel participates in step capture, reads
    contiguous physical BHSD/BSHD KV views directly, and threads view-scatter
    tokens through the graph DAG so captured replays always observe fresh K/V.
    The BF16 kernel for 128-wide heads uses matching 32-key tiles and vLLM's
    BF16 probability input to the value dot product, with FP32 online softmax
    statistics.
    """
    if os.environ.get("JITTOR_VLLM_JITTOR_PREFILL_ATTENTION", "1") == "0":
        return None
    if not _native_cuda_ready() or not _is_float_dtype(query.dtype):
        return None
    phys_info = _kv_cache_physical(kv_cache, allow_mirrored=True)
    if phys_info is not None:
        cache_var, is_bshd = phys_info
    else:
        cache_var, is_bshd = kv_cache, False
    if not _tensor_is_contiguous(cache_var):
        return None
    tokens, heads, head_dim = (int(s) for s in query.shape)
    if is_bshd:
        _, block_size, kv_heads, width = (int(s) for s in cache_var.shape)
    else:
        _, kv_heads, block_size, width = (int(s) for s in cache_var.shape)
    if head_dim > 256 or (head_dim & (head_dim - 1)) or heads % kv_heads:
        return None
    if tokens > 4096 or width < 2 * head_dim:
        return None
    dep_token = None
    if _CAPTURED_SCATTER_TOKENS is not None:
        tok_entry = _CAPTURED_SCATTER_TOKENS.pop(id(cache_var), None)
        if tok_entry is not None and tok_entry[0] is cache_var:
            dep_token = tok_entry[1]
    if (dep_token is None and jt.flags.keep_graph != 2
            and not (head_dim == 128 and dtype_name(query) == "bfloat16")
            and width == 2 * head_dim
            and isinstance(cache_var, jt.Var) and _tensor_is_contiguous(cache_var)
            and isinstance(query_start_loc, jt.Var)
            and isinstance(seq_lens, jt.Var) and isinstance(block_table, jt.Var)
            and dtype_name(query) == dtype_name(cache_var)):
        core_pa = core_nn_op("paged_attention", jt)
        if core_op_accepts(core_pa, "layout"):
            return core_pa(
                query, cache_var, query_start_loc, seq_lens, block_table,
                scale=float(scale), causal=True,
                layout="bshd" if is_bshd else "bhsd",
            )
    template = _PREFILL_ATTN_SRC
    if head_dim == 128 and str(query.dtype) in ("bfloat16", "torch.bfloat16"):
        template = _PREFILL_BF16_TILED_SRC
    if is_bshd:
        template = (template
                    .replace("@in1(pb, kh, off,", "@in1(pb, off, kh,")
                    .replace("@in1(block, kv_head, offset,", "@in1(block, offset, kv_head,")
                    .replace("prefill_attn", "prefill_attn_bshd")
                    .replace("prefill_bf16_tiled", "prefill_bf16_tiled_bshd"))
    dep_guard = "if (@in5(0) == 0x7fffffff) return;" if dep_token is not None else ""
    source = (template
              .replace("__DEP_GUARD__", dep_guard)
              .replace("__D__", str(head_dim))
              .replace("__H__", str(heads))
              .replace("__KH__", str(kv_heads))
              .replace("__S__", str(block_size))
              .replace("__SCALE__", repr(float(scale))))
    attended = jt.empty((tokens, heads, head_dim),
                        dtype=_out_dtype(query.dtype))
    inputs = [query, cache_var, block_table, seq_lens, query_start_loc]
    if dep_token is not None:
        inputs.append(dep_token)
    jt.code(inputs, [attended], cuda_src=source)
    return attended


def _acl_block_bucket(max_seq_len, block_size, max_blocks):
    """Coarse power-of-2 / 512-token block bucket to prevent mid-decode graph recaptures."""
    if max_seq_len is None or int(max_seq_len) <= 0 or max_blocks <= 0:
        return max_blocks
    need = (int(max_seq_len) + block_size - 1) // block_size
    if _acl_active(jt):
        if block_size >= 256:
            # Large block sizes (e.g. Qwen4 hybrid block_size=528): bucket directly in
            # whole blocks so crossing 1->2 blocks (528->529) stays in bucket=2 without recapture.
            for bkt in (2, 4, 8, 12, 16, 20, 24, 32):
                if need <= bkt:
                    return min(max_blocks, bkt)
            return min(max_blocks, ((need + 7) // 8) * 8)
        if block_size >= 128 and max_blocks * block_size <= 2048:
            return max_blocks
        toks = need * block_size
        b_toks = None
        for cand in ((1024, 2048, 3072, 4608, 6144, 8704, 12288, 16384)
                     if block_size >= 128 else
                     (128, 256, 512, 1024, 2048, 3072, 4608, 6144, 8704, 12288, 16384)):
            if toks <= cand:
                b_toks = cand
                break
        if b_toks is None:
            step = 4096 if toks <= 32768 else 8192
            b_toks = ((toks + step - 1) // step) * step
        bucket = (b_toks + block_size - 1) // block_size
        min_blks = 1 if block_size >= 128 else 8
        return min(max_blocks, max(min_blks, bucket))
    min_blks = 1 if block_size >= 128 else 8
    return min(max_blocks, max(min_blks, ((need + 7) // 8) * 8 if block_size < 128 else need))


def _acl_decode_bucket_lens(sl_cpu, kv_len):
    """Per-request coarse KV length buckets for skewed decode under ACLGraph replay.

    Returns a tuple of per-request lengths (each >= actual seq_len and <= kv_len)
    only when the batch has significant length skew (>=25% KV read savings);
    otherwise returns None so uniform batches keep a single uniform graph key.
    """
    if (sl_cpu is None or len(sl_cpu) <= 1 or kv_len <= 256
            or os.environ.get("JITTOR_VLLM_ACL_DECODE_BUCKETS", "0") == "0"):
        return None
    buckets = []
    for s in sl_cpu:
        sv = max(1, int(s))
        if sv <= 256:
            b = 256
        elif sv <= 512:
            b = 512
        elif sv <= 1024:
            b = 1024
        else:
            b = ((sv + 511) // 512) * 512
        buckets.append(kv_len if b > kv_len else b)
    total = sum(buckets)
    if total <= (3 * len(buckets) * kv_len) // 4 and max(buckets) >= 2 * min(buckets):
        return tuple(buckets)
    return None


def _decode_invariants(seq_lens, block_table, block_size, max_seq_len=None, sliding_window_left=None):
    """The block table and position mask, which every layer of a step shares."""
    requests = int(seq_lens.numel())
    max_blocks = int(block_table.shape[1])
    if _acl_active(jt) and max_seq_len is not None and int(max_seq_len) > 0:
        bucket = _acl_block_bucket(max_seq_len, block_size, max_blocks)
        if bucket < max_blocks:
            block_table = block_table[:, :bucket]
            max_blocks = bucket
    # A padded block-table entry names no allocation; read block 0 in its
    # place and let the position mask discard those positions.
    safe_table = jt.where(block_table >= 0, block_table,
                          jt.zeros_like(block_table))
    positions = jt.arange(max_blocks * block_size, dtype="int32").reshape((1, 1, 1, -1))
    if _acl_active(jt):
        if str(safe_table.dtype) != "int32":
            safe_table = safe_table.cast("int32")
        sl_i32 = seq_lens if str(seq_lens.dtype) == "int32" else seq_lens.cast("int32")
        sl_b = sl_i32.reshape((requests, 1, 1, 1))
        # Always include the sliding-window lower bound in ACL decode drop_mask so a
        # captured ACLGraph bucket reused across the window boundary stays exact.
        if sliding_window_left is not None and int(sliding_window_left) >= 0:
            drop_mask = (positions >= sl_b) | (positions < (sl_b - (int(sliding_window_left) + 1)))
        else:
            drop_mask = positions >= sl_b
        mask = None
    else:
        mask = positions < seq_lens.reshape((requests, 1, 1, 1))
        drop_mask = None
    return safe_table, mask, drop_mask


def _call_acl_paged_ifa(heads, kv_heads, block_size, scale, actual_lens, q_bnsd, kv_cache, safe_table, atten_mask=None):
    """Run paged IncreFlashAttention on [2, NB, BS, Hkv, D] with kv_axis=0 and NB==2 safety."""
    try:
        from jittor.kernels import acl_paged_incre_flash_attention
    except Exception:
        return None
    if not callable(acl_paged_incre_flash_attention):
        return None
    ifa_op = None
    used_kv_axis = False
    if getattr(acl_paged_incre_flash_attention, "_jittor_vllm_supports_kv_axis", True):
        try:
            ifa_op = acl_paged_incre_flash_attention(
                heads, kv_heads, block_size, float(scale),
                actual_lens, layout="BNSD", kv_axis=0,
            )
            used_kv_axis = True
        except TypeError as exc:
            if "kv_axis" not in str(exc):
                raise
            try:
                acl_paged_incre_flash_attention._jittor_vllm_supports_kv_axis = False
            except Exception:
                pass
    if ifa_op is not None:
        return ifa_op(q_bnsd, kv_cache, safe_table, atten_mask=atten_mask)
    if not used_kv_axis and int(kv_cache.shape[1]) == 2:
        # Older Core builds either reject 5D [2, 2, ...] as ambiguous or assume kv_axis=1.
        # Gather K/V explicitly and use dense IncreFlashAttention so NB==2 stays exact.
        try:
            from jittor.kernels import acl_incre_flash_attention
        except Exception:
            return None
        if not callable(acl_incre_flash_attention):
            return None
        requests = int(q_bnsd.shape[0])
        head_dim = int(q_bnsd.shape[-1])
        kv_len = int(safe_table.shape[1]) * int(block_size)
        keys = kv_cache[0][safe_table].permute(0, 3, 1, 2, 4).reshape(
            (requests, kv_heads, kv_len, head_dim)).contiguous()
        values = kv_cache[1][safe_table].permute(0, 3, 1, 2, 4).reshape(
            (requests, kv_heads, kv_len, head_dim)).contiguous()
        mask = atten_mask
        if mask is None and any(int(v) < kv_len for v in actual_lens):
            pos = jt.arange(kv_len, dtype="int32").reshape((1, 1, 1, kv_len))
            lens = jt.array(actual_lens, dtype="int32").reshape((requests, 1, 1, 1))
            mask = pos >= lens
        return acl_incre_flash_attention(
            heads, kv_heads, float(scale), layout="BNSD",
        )(q_bnsd, keys, values, mask)
    return acl_paged_incre_flash_attention(
        heads, kv_heads, block_size, float(scale),
        actual_lens, layout="BNSD",
    )(q_bnsd, kv_cache, safe_table, atten_mask=atten_mask)


def _call_acl_paged_fia(acl_fused_infer_attention, heads, kv_heads, scale, qs_end, sl_list, block_size, q_c, kv_cache, atten_mask, safe_bt, sliding_window_left=None):
    """Run paged TND FusedInferAttention on [2, NB, BS, Hkv, D] with kv_axis=0 and NB==2 safety."""
    if not getattr(acl_fused_infer_attention, "_jittor_vllm_supports_paged", True):
        return None
    if int(block_size) <= 0 or int(block_size) > 512:
        return None
    sw_on = (
        sliding_window_left is not None
        and int(sliding_window_left) >= 0
        and max(sl_list) > int(sliding_window_left) + 1
    )
    sw_kwargs = {"pre_tokens": int(sliding_window_left)} if sw_on else {}
    sparse_mode = 4 if sw_on else 3
    fia_op = None
    used_kv_axis = False
    if getattr(acl_fused_infer_attention, "_jittor_vllm_supports_kv_axis", True):
        try:
            fia_op = acl_fused_infer_attention(
                heads, kv_heads, float(scale), layout="TND", sparse_mode=sparse_mode,
                inner_precise=0, next_tokens=0,
                actual_seq_lengths=qs_end,
                actual_seq_lengths_kv=sl_list,
                block_size=block_size,
                kv_axis=0,
                **sw_kwargs,
            )
            used_kv_axis = True
        except TypeError as exc:
            msg = str(exc)
            if "kv_axis" in msg:
                try:
                    acl_fused_infer_attention._jittor_vllm_supports_kv_axis = False
                except Exception:
                    pass
            elif "block_size" in msg:
                try:
                    acl_fused_infer_attention._jittor_vllm_supports_paged = False
                except Exception:
                    pass
                return None
            else:
                raise
    if fia_op is None:
        try:
            fia_op = acl_fused_infer_attention(
                heads, kv_heads, float(scale), layout="TND", sparse_mode=sparse_mode,
                inner_precise=0, next_tokens=0,
                actual_seq_lengths=qs_end,
                actual_seq_lengths_kv=sl_list,
                block_size=block_size,
                **sw_kwargs,
            )
        except TypeError as exc:
            if "block_size" not in str(exc):
                raise
            try:
                acl_fused_infer_attention._jittor_vllm_supports_paged = False
            except Exception:
                pass
            return None
    if not used_kv_axis and int(kv_cache.shape[1]) == 2:
        k_4d = kv_cache[0]
        v_4d = kv_cache[1]
        if not k_4d._storage_is_contiguous():
            k_4d = k_4d.contiguous()
        if not v_4d._storage_is_contiguous():
            v_4d = v_4d.contiguous()
        return fia_op(q_c, k_4d, v_4d, atten_mask=atten_mask, block_table=safe_bt)
    return fia_op(q_c, kv_cache, atten_mask=atten_mask, block_table=safe_bt)


def _acl_decode_attention(query, kv_cache, seq_lens, block_table, scale,
                          invariants, attn_metadata=None):
    """Native Ascend ACL decode attention via aclnnIncreFlashAttentionV4."""
    dt = str(query.dtype)
    if "float16" not in dt and "bfloat16" not in dt:
        return None
    requests, heads, head_dim = (int(size) for size in query.shape)
    if head_dim > 256:
        return None
    safe_table, _keep_mask, drop_mask = invariants
    if drop_mask is None:
        drop_mask = jt.logical_not(_keep_mask)
    q_bnsd = query.reshape((requests, heads, 1, head_dim))
    if kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
        block_size = int(kv_cache.shape[2])
        kv_heads = int(kv_cache.shape[3])
        if str(safe_table.dtype) != "int32":
            safe_table = safe_table.cast("int32")
        if block_size > 512 and block_size % 16 == 0:
            sub_bsz = 16
            for cand in range(512, 15, -16):
                if block_size % cand == 0:
                    sub_bsz = cand
                    break
            factor = block_size // sub_bsz
            num_blks = int(kv_cache.shape[1])
            kv_cache = kv_cache.reshape((2, num_blks * factor, sub_bsz, kv_heads, head_dim))
            offs = jt.arange(factor, dtype="int32").reshape((1, 1, factor))
            safe_table = (safe_table.unsqueeze(2) * factor + offs).reshape((requests, int(safe_table.shape[1]) * factor))
            block_size = sub_bsz
        kv_len = int(safe_table.shape[1]) * block_size
        actual_lens = None
        if attn_metadata is not None:
            b = getattr(attn_metadata, "_jittor_acl_decode_buckets", None)
            if b is False:
                b = None
            elif b is None and drop_mask is not None:
                sl_ub = getattr(attn_metadata, "_jittor_acl_seq_lens_upper", None)
                if sl_ub is not None and len(sl_ub) == requests and max(sl_ub) <= kv_len:
                    b = _acl_decode_bucket_lens(sl_ub, kv_len)
            if b is not None and len(b) == requests and drop_mask is not None and max(int(v) for v in b) <= kv_len:
                actual_lens = [int(v) for v in b]
        if actual_lens is None:
            actual_lens = [kv_len] * requests
        out_bnsd = _call_acl_paged_ifa(
            heads, kv_heads, block_size, float(scale),
            actual_lens, q_bnsd, kv_cache, safe_table, atten_mask=drop_mask,
        )
        if out_bnsd is None:
            return None
        return out_bnsd.reshape((requests, heads, head_dim))
    kv_heads = int(kv_cache.shape[1])
    block_size = int(kv_cache.shape[2])
    max_blocks = int(safe_table.shape[1])
    pages = kv_cache[safe_table]
    pages = pages.permute(0, 2, 1, 3, 4).reshape(
        (requests, kv_heads, max_blocks * block_size, 2 * head_dim))
    keys = pages[..., :head_dim]
    values = pages[..., head_dim:]
    try:
        from jittor.kernels import acl_incre_flash_attention
    except Exception:
        return None
    if not callable(acl_incre_flash_attention):
        return None
    out_bnsd = acl_incre_flash_attention(
        heads, kv_heads, float(scale), layout="BNSD",
    )(q_bnsd, keys, values, drop_mask)
    return out_bnsd.reshape((requests, heads, head_dim))


_ACL_CAUSAL_MASK = {}


def _get_acl_causal_mask(size=2048):
    size = max(1, int(size))
    bucket = 2048 if size <= 2048 else (4096 if size <= 4096 else 8192)
    m = _ACL_CAUSAL_MASK.get(bucket)
    if m is None:
        import numpy as np
        arr = np.triu(np.ones((bucket, bucket), dtype=np.bool_), k=1)
        m = jt.array(arr)
        jt.sync([m])
        _ACL_CAUSAL_MASK[bucket] = m
    return m


def _acl_5d_reference_decode(query, kv_cache, seq_lens, block_table, scale, sliding_window_left=None):
    """Exact reference decode for 5D ACL KV cache (2, num_blocks, block_size, kv_heads, head_dim)
    when dtype (e.g. float32) or head_dim (>256) is outside ACL FIA/IFA hardware support."""
    requests, heads, head_dim = (int(size) for size in query.shape)
    block_size = int(kv_cache.shape[2])
    kv_heads = int(kv_cache.shape[3])
    max_blocks = int(block_table.shape[1])
    kv_len = max_blocks * block_size
    safe_bt = jt.where(block_table >= 0, block_table, jt.zeros_like(block_table))
    k_pages = kv_cache[0][safe_bt].permute(0, 3, 1, 2, 4).reshape((requests, kv_heads, kv_len, head_dim))
    v_pages = kv_cache[1][safe_bt].permute(0, 3, 1, 2, 4).reshape((requests, kv_heads, kv_len, head_dim))
    if heads != kv_heads:
        rep = heads // kv_heads
        k_pages = k_pages.unsqueeze(2).expand(requests, kv_heads, rep, kv_len, head_dim).reshape((requests, heads, kv_len, head_dim))
        v_pages = v_pages.unsqueeze(2).expand(requests, kv_heads, rep, kv_len, head_dim).reshape((requests, heads, kv_len, head_dim))
    q_f = query.float32().unsqueeze(2)
    scores = jt.matmul(q_f, k_pages.float32().transpose(-2, -1)) * float(scale)
    pos = jt.arange(kv_len, dtype="int32").reshape((1, 1, 1, kv_len))
    sl_b = seq_lens.cast("int32").reshape((requests, 1, 1, 1))
    keep = pos < sl_b
    if sliding_window_left is not None and int(sliding_window_left) >= 0:
        keep = keep & (pos >= (sl_b - (int(sliding_window_left) + 1)))
    scores = jt.where(keep, scores, jt.array(-1e9, dtype="float32"))
    probs = jt.nn.softmax(scores, dim=-1)
    out = jt.matmul(probs, v_pages.float32()).squeeze(2)
    return out.cast(query.dtype)


def _acl_5d_reference_prefill(query, kv_cache, attn_metadata, scale, sliding_window_left=None):
    """Exact reference prefill/mixed attention for 5D ACL KV cache
    (2, num_blocks, block_size, kv_heads, head_dim) when dtype (e.g. float32)
    or head_dim (>256) is outside ACL FIA/IFA hardware support."""
    tokens = int(attn_metadata.num_actual_tokens)
    if tokens <= 0:
        return query[:0]
    heads, head_dim = int(query.shape[1]), int(query.shape[2])
    block_size = int(kv_cache.shape[2])
    kv_heads = int(kv_cache.shape[3])
    qs_list = [int(v) for v in host_numpy(attn_metadata.query_start_loc).reshape(-1).tolist()]
    sl_list = [int(v) for v in host_numpy(attn_metadata.seq_lens).reshape(-1).tolist()]
    bt = attn_metadata.block_table
    outs = []
    for r, s_len in enumerate(sl_list):
        q0, q1 = qs_list[r], qs_list[r + 1]
        q_len = q1 - q0
        if q_len <= 0:
            continue
        score_bytes = int(heads) * int(q_len) * int(s_len) * 4
        if score_bytes > 4 * 1024 * 1024 * 1024:
            raise RuntimeError(
                f"ACL 5D reference prefill score matrix ({score_bytes / (1024**3):.2f} GiB for "
                f"heads={heads}, q_len={q_len}, s_len={s_len}) exceeds 4 GiB safety cap"
            )
        n_blk = (s_len + block_size - 1) // block_size
        bt_r = bt[r, :n_blk]
        safe_bt = jt.where(bt_r >= 0, bt_r, jt.zeros_like(bt_r))
        k_r = kv_cache[0][safe_bt].permute(2, 0, 1, 3).reshape((kv_heads, n_blk * block_size, head_dim))[:, :s_len, :]
        v_r = kv_cache[1][safe_bt].permute(2, 0, 1, 3).reshape((kv_heads, n_blk * block_size, head_dim))[:, :s_len, :]
        if heads != kv_heads:
            rep = heads // kv_heads
            k_r = k_r.unsqueeze(1).expand(kv_heads, rep, s_len, head_dim).reshape((heads, s_len, head_dim))
            v_r = v_r.unsqueeze(1).expand(kv_heads, rep, s_len, head_dim).reshape((heads, s_len, head_dim))
        q_r = query[q0:q1].permute(1, 0, 2).float32()
        scores = jt.matmul(q_r, k_r.float32().transpose(-2, -1)) * float(scale)
        q_pos = jt.arange(s_len - q_len, s_len, dtype="int32").reshape((1, q_len, 1))
        k_pos = jt.arange(s_len, dtype="int32").reshape((1, 1, s_len))
        keep = k_pos <= q_pos
        if sliding_window_left is not None and int(sliding_window_left) >= 0:
            keep = keep & (k_pos >= (q_pos - int(sliding_window_left)))
        scores = jt.where(keep, scores, jt.array(-1e9, dtype="float32"))
        probs = jt.nn.softmax(scores, dim=-1)
        out_r = jt.matmul(probs, v_r.float32()).permute(1, 0, 2).cast(query.dtype)
        outs.append(out_r)
    return outs[0] if len(outs) == 1 else jt.concat(outs, dim=0)


def _acl_prefill_attention(query, key, value, kv_cache, attn_metadata, scale,
                           prefill_meta_cache, sliding_window_left=None):
    """Native Ascend ACL prefill attention via aclnnFusedInferAttentionScoreV2."""
    dt = str(query.dtype)
    if "float16" not in dt and "bfloat16" not in dt:
        return None
    tokens = int(attn_metadata.num_actual_tokens)
    if tokens <= 0:
        return query[:0]
    heads, head_dim = int(query.shape[1]), int(query.shape[2])
    if head_dim > 256:
        return None
    kv_heads = int(key.shape[1])
    block_size = int(kv_cache.shape[2])
    uniform_hint = getattr(attn_metadata, "_jittor_acl_uniform_prefill", None)
    if uniform_hint is not None:
        qs_list, sl_list, uniform, plan = None, None, uniform_hint, None
    else:
        qs_cpu_hint = getattr(attn_metadata, "_jittor_acl_query_start_loc_cpu", None)
        sl_exact_hint = getattr(attn_metadata, "_jittor_acl_seq_lens_exact", None)
        cache_key = (
            id(attn_metadata), tokens, heads, kv_heads, head_dim,
            tuple(int(d) for d in kv_cache.shape),
            id(getattr(attn_metadata, "seq_lens", None)),
            id(getattr(attn_metadata, "query_start_loc", None)),
            tuple(qs_cpu_hint) if qs_cpu_hint is not None else None,
            tuple(sl_exact_hint) if sl_exact_hint is not None else None,
        )
        entry = prefill_meta_cache.get(cache_key)
        if entry is not None and entry[0] is attn_metadata:
            qs_list, sl_list, uniform, plan = entry[1]
        else:
            qs_cpu = qs_cpu_hint
            # Mixed/prefill splits pass exact actualSeqLengths without device mask;
            # NEVER accept seq_lens_cpu_upper_bound here (only exact _seq_lens_cpu or device seq_lens).
            sl_exact = sl_exact_hint
            qs_list = list(qs_cpu) if qs_cpu is not None else [
                int(v) for v in host_numpy(attn_metadata.query_start_loc).reshape(-1).tolist()
            ]
            sl_list = list(sl_exact) if sl_exact is not None else [
                int(v) for v in host_numpy(attn_metadata.seq_lens).reshape(-1).tolist()
            ]
            num_reqs = len(sl_list)
            uniform = None
            plan = None
            if num_reqs > 0 and len(qs_list) >= num_reqs + 1 and qs_list[0] == 0 and qs_list[num_reqs] == tokens:
                q_lens = [qs_list[i + 1] - qs_list[i] for i in range(num_reqs)]
                q0 = q_lens[0]
                if (q0 > 0 and all(ql == q0 and sl_list[i] == q0 for i, ql in enumerate(q_lens))):
                    uniform = (num_reqs, q0)
                elif (head_dim in (64, 128, 192, 256)
                      and all(ql > 0 and sl_list[i] == ql for i, ql in enumerate(q_lens))):
                    # Pure variable-length prefill: single zero-copy TND causal FIA call.
                    plan = ("tnd_prefill", qs_list[1:num_reqs + 1])
                elif (head_dim in (64, 128, 192, 256)
                      and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2):
                    # General partition into decode (q_len == 1) and pure prefill (q_len > 1, s_len == q_len),
                    # handling both contiguous and arbitrary interleaved slot orderings from vLLM v1 continuous batching.
                    dec_reqs = []
                    pf_reqs = []
                    valid_split = True
                    for r in range(num_reqs):
                        ql = q_lens[r]
                        if ql == 1:
                            dec_reqs.append(r)
                        elif ql > 1 and sl_list[r] == ql:
                            pf_reqs.append(r)
                        else:
                            valid_split = False
                            break
                    if valid_split and dec_reqs and pf_reqs:
                        dec_sl = [sl_list[r] for r in dec_reqs]
                        max_dec_blk = max((s + block_size - 1) // block_size for s in dec_sl)
                        # Check fast contiguous cases first
                        n_dec = len(dec_reqs)
                        n_pf = len(pf_reqs)
                        if dec_reqs == list(range(n_dec)):
                            p0 = qs_list[n_dec]
                            pf_cu = [qs_list[i + 1] - p0 for i in range(n_dec, num_reqs)]
                            plan = ("dec_then_pf", n_dec, dec_sl, max_dec_blk, p0, pf_cu)
                        elif pf_reqs == list(range(n_pf)):
                            p1 = qs_list[n_pf]
                            pf_cu = qs_list[1:n_pf + 1]
                            plan = ("pf_then_dec", n_pf, dec_sl, max_dec_blk, p1, pf_cu)
                        else:
                            import numpy as _np
                            dec_tok_idx = jt.array(_np.array([qs_list[r] for r in dec_reqs], dtype=_np.int32))
                            dec_req_idx = jt.array(_np.array(dec_reqs, dtype=_np.int32))
                            pf_spans = [(qs_list[r], qs_list[r + 1]) for r in pf_reqs]
                            pf_cu = []
                            acc = 0
                            for s0, s1 in pf_spans:
                                acc += (s1 - s0)
                                pf_cu.append(acc)
                            # Reassemble sequence: merge adjacent same-type runs to minimize concat parts!
                            runs = []
                            di = 0
                            po = 0
                            for r in range(num_reqs):
                                ql = q_lens[r]
                                if ql == 1:
                                    if runs and runs[-1][0] == "d":
                                        runs[-1] = ("d", runs[-1][1], di + 1)
                                    else:
                                        runs.append(("d", di, di + 1))
                                    di += 1
                                else:
                                    if runs and runs[-1][0] == "p":
                                        runs[-1] = ("p", runs[-1][1], po + ql)
                                    else:
                                        runs.append(("p", po, po + ql))
                                    po += ql
                            plan = ("interleaved_mixed", dec_tok_idx, dec_req_idx, tuple(dec_reqs), dec_sl, max_dec_blk, pf_spans, pf_cu, runs)
            prefill_meta_cache[cache_key] = (attn_metadata, (qs_list, sl_list, uniform, plan))
            if len(prefill_meta_cache) > 4:
                prefill_meta_cache.pop(next(iter(prefill_meta_cache)), None)

    try:
        from jittor.kernels import acl_fused_infer_attention
    except Exception:
        return None
    if not callable(acl_fused_infer_attention):
        return None
    q_act = query if int(query.shape[0]) == tokens else query[:tokens]
    k_act = key if int(key.shape[0]) == tokens else key[:tokens]
    v_act = value if int(value.shape[0]) == tokens else value[:tokens]
    if uniform is not None:
        bs, seq_len = uniform
        q_bsnd = q_act.reshape((bs, seq_len, heads, head_dim)).contiguous()
        k_bsnd = k_act.reshape((bs, seq_len, kv_heads, head_dim)).contiguous()
        v_bsnd = v_act.reshape((bs, seq_len, kv_heads, head_dim)).contiguous()
        sw_on = (sliding_window_left is not None and int(sliding_window_left) >= 0
                 and seq_len > int(sliding_window_left) + 1)
        out_bsnd = acl_fused_infer_attention(
            heads, kv_heads, float(scale), layout="BSND",
            sparse_mode=(4 if sw_on else 2),
            **({"pre_tokens": int(sliding_window_left), "next_tokens": 0} if sw_on else {}),
        )(q_bsnd, k_bsnd, v_bsnd, atten_mask=_get_acl_causal_mask(2048))
        return out_bsnd.reshape((tokens, heads, head_dim))

    if plan is not None and plan[0] == "tnd_prefill" and os.environ.get("JITTOR_VLLM_ACL_TND_PREFILL", "1") != "0":
        cu = plan[1]
        q_c = q_act if q_act._storage_is_contiguous() else q_act.contiguous()
        k_c = k_act if k_act._storage_is_contiguous() else k_act.contiguous()
        v_c = v_act if v_act._storage_is_contiguous() else v_act.contiguous()
        sw_on = (sliding_window_left is not None and int(sliding_window_left) >= 0
                 and max(sl_list) > int(sliding_window_left) + 1)
        return acl_fused_infer_attention(
            heads, kv_heads, float(scale), layout="TND",
            sparse_mode=(4 if sw_on else 3),
            actual_seq_lengths=cu, actual_seq_lengths_kv=cu,
            **({"pre_tokens": int(sliding_window_left), "next_tokens": 0} if sw_on else {}),
        )(q_c, k_c, v_c, atten_mask=_get_acl_causal_mask(2048))

    def _validate_acl_active_block_table(block_table_t, seq_lens_list, req_indices=None):
        """Reject negative or OOB physical pages in active columns before mixed/paged FIA.

        Returns an active-slice content signature (bytes) when the active table bytes were
        observed on host so callers can safely reuse per-step ``safe_bt`` across layers
        without stale hits after in-place block-table mutations.
        """
        if kv_cache.ndim != 5 or int(kv_cache.shape[0]) != 2 or not seq_lens_list:
            return None
        num_kv_blocks = int(kv_cache.shape[1])
        max_n_blk = max((int(s) + block_size - 1) // block_size for s in seq_lens_list)
        if max_n_blk <= 0:
            return None
        req_idx_tuple = None
        if req_indices is not None:
            if isinstance(req_indices, (list, tuple)):
                req_idx_tuple = tuple(int(r) for r in req_indices)
            elif hasattr(req_indices, "numpy"):
                req_idx_tuple = tuple(int(r) for r in host_numpy(req_indices).reshape(-1).tolist())
            else:
                req_idx_tuple = tuple(int(r) for r in req_indices)
        n_rows = len(seq_lens_list) if req_idx_tuple is None else (max(req_idx_tuple) + 1)
        if int(block_table_t.shape[0]) < n_rows or int(block_table_t.shape[1]) < max_n_blk:
            raise ValueError(
                f"ACL paged FIA block_table shape {tuple(block_table_t.shape)} too small for "
                f"rows={n_rows}, max_n_blk={max_n_blk}"
            )
        import numpy as _np
        bt_obj = getattr(block_table_t, "_acl_bt_obj", None)
        bt_raw = getattr(getattr(bt_obj, "block_table", None), "np", None)
        bt_np = None
        if (isinstance(bt_raw, _np.ndarray) and bt_raw.ndim >= 2
                and int(bt_raw.shape[0]) >= n_rows and int(bt_raw.shape[1]) >= max_n_blk):
            bt_np = bt_raw
        elif (bt_raw is not None and hasattr(bt_raw, "numpy")
              and getattr(bt_raw, "ndim", 0) >= 2
              and int(bt_raw.shape[0]) >= n_rows and int(bt_raw.shape[1]) >= max_n_blk):
            bt_np = _np.asarray(host_numpy(bt_raw[:n_rows, :max_n_blk]))
        else:
            keep_graph = int(getattr(getattr(jt, "flags", None), "keep_graph", 0) or 0)
            if keep_graph != 0 or not hasattr(block_table_t, "numpy"):
                return None
            bt_np = _np.asarray(host_numpy(block_table_t[:n_rows, :max_n_blk]))
        active_bytes = _np.ascontiguousarray(bt_np[:n_rows, :max_n_blk]).tobytes()
        v_sig = (id(block_table_t), num_kv_blocks, tuple(int(s) for s in seq_lens_list), req_idx_tuple, active_bytes)
        if getattr(attn_metadata, "_acl_bt_valid_sig", None) == v_sig:
            return active_bytes
        for idx, s_len in enumerate(seq_lens_list):
            row = idx if req_idx_tuple is None else req_idx_tuple[idx]
            n_blk_r = (int(s_len) + block_size - 1) // block_size
            if n_blk_r > 0:
                active_pages = bt_np[row, :n_blk_r]
                p_min = int(active_pages.min())
                p_max = int(active_pages.max())
                if p_min < 0 or p_max >= num_kv_blocks:
                    raise ValueError(
                        f"ACL paged FIA active block_table pages [{p_min}, {p_max}] "
                        f"out of range [0, {num_kv_blocks}) for req {row} (seq_len={s_len})"
                    )
        try:
            attn_metadata._acl_bt_valid_sig = v_sig
        except Exception:
            pass
        return active_bytes

    def _run_acl_mixed_parts(q_dec, bt_dec, dec_sl, q_pf, k_pf, v_pf, pf_cu):
        if block_size > 512:
            return None
        n_dec = len(dec_sl)
        safe_bt = jt.where(bt_dec >= 0, bt_dec, jt.zeros_like(bt_dec))
        if str(safe_bt.dtype) != "int32":
            safe_bt = safe_bt.cast("int32")
        dec_mask = None
        if (sliding_window_left is not None and int(sliding_window_left) >= 0
                and max(dec_sl) > int(sliding_window_left) + 1):
            dec_kv_len = int(safe_bt.shape[1]) * block_size
            pos = jt.arange(dec_kv_len, dtype="int32").reshape((1, 1, 1, dec_kv_len))
            sl_t = jt.array(dec_sl, dtype="int32").reshape((n_dec, 1, 1, 1))
            dec_mask = (pos >= sl_t) | (pos < (sl_t - (int(sliding_window_left) + 1)))
        dec_bnsd = _call_acl_paged_ifa(
            heads, kv_heads, block_size, float(scale),
            dec_sl, q_dec, kv_cache, safe_bt, atten_mask=dec_mask,
        )
        if dec_bnsd is None:
            return None
        dec_out = dec_bnsd.reshape((n_dec, heads, head_dim))
        q_pfc = q_pf if q_pf._storage_is_contiguous() else q_pf.contiguous()
        k_pfc = k_pf if k_pf._storage_is_contiguous() else k_pf.contiguous()
        v_pfc = v_pf if v_pf._storage_is_contiguous() else v_pf.contiguous()
        if len(pf_cu) == 1:
            pf_len = pf_cu[0]
            sw_pf = (sliding_window_left is not None and int(sliding_window_left) >= 0
                     and pf_len > int(sliding_window_left) + 1)
            pf_out = acl_fused_infer_attention(
                heads, kv_heads, float(scale), layout="BSND",
                sparse_mode=(4 if sw_pf else 2),
                **({"pre_tokens": int(sliding_window_left), "next_tokens": 0} if sw_pf else {}),
            )(q_pfc.reshape((1, pf_len, heads, head_dim)),
              k_pfc.reshape((1, pf_len, kv_heads, head_dim)),
              v_pfc.reshape((1, pf_len, kv_heads, head_dim)),
              atten_mask=_get_acl_causal_mask(2048)).reshape((pf_len, heads, head_dim))
        else:
            max_pf_len = max(pf_cu[0], *(pf_cu[i] - pf_cu[i - 1] for i in range(1, len(pf_cu))))
            sw_pf = (sliding_window_left is not None and int(sliding_window_left) >= 0
                     and max_pf_len > int(sliding_window_left) + 1)
            pf_out = acl_fused_infer_attention(
                heads, kv_heads, float(scale), layout="TND",
                sparse_mode=(4 if sw_pf else 3),
                actual_seq_lengths=pf_cu, actual_seq_lengths_kv=pf_cu,
                **({"pre_tokens": int(sliding_window_left), "next_tokens": 0} if sw_pf else {}),
            )(q_pfc, k_pfc, v_pfc, atten_mask=_get_acl_causal_mask(2048))
        return dec_out, pf_out

    # Unified zero-copy paged TND FIA for mixed decode+prefill and chunked/prefix prefill.
    # Guard block_size <= 512 (CANN paged FIA limit) and older Core builds lacking paged FIA.
    _fia_paged_ok = getattr(acl_fused_infer_attention, "_jittor_vllm_supports_paged", True)
    block_table = attn_metadata.block_table
    n_reqs = len(sl_list)
    if ((plan is None or os.environ.get("JITTOR_VLLM_ACL_MIXED_TND_PAGED", "1") != "0")
            and _fia_paged_ok
            and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2
            and 1 <= block_size <= 512
            and head_dim in (64, 128, 192, 256)
            and n_reqs > 0 and len(qs_list) >= n_reqs + 1
            and qs_list[0] == 0 and qs_list[n_reqs] == tokens
            and all(qs_list[r + 1] > qs_list[r] and sl_list[r] >= qs_list[r + 1] - qs_list[r]
                    for r in range(n_reqs))):
        max_n_blk = max((s + block_size - 1) // block_size for s in sl_list)
        if int(block_table.shape[0]) >= n_reqs and int(block_table.shape[1]) >= max_n_blk:
            bt_sig = _validate_acl_active_block_table(block_table, sl_list)
            sbt_key = (id(block_table), n_reqs, max_n_blk, bt_sig) if bt_sig is not None else None
            cached_sbt = getattr(attn_metadata, "_acl_cached_safe_bt", None)
            if sbt_key is not None and cached_sbt is not None and cached_sbt[0] == sbt_key:
                safe_bt = cached_sbt[1]
            else:
                bt_slice = block_table[:n_reqs, :max_n_blk]
                safe_bt = jt.where(bt_slice >= 0, bt_slice, jt.zeros_like(bt_slice))
                if str(safe_bt.dtype) != "int32":
                    safe_bt = safe_bt.cast("int32")
                if sbt_key is not None:
                    try:
                        attn_metadata._acl_cached_safe_bt = (sbt_key, safe_bt)
                    except Exception:
                        pass
            q_c = q_act if q_act._storage_is_contiguous() else q_act.contiguous()
            paged_out = _call_acl_paged_fia(
                acl_fused_infer_attention, heads, kv_heads, float(scale),
                qs_list[1:n_reqs + 1], sl_list, block_size,
                q_c, kv_cache, _get_acl_causal_mask(2048), safe_bt,
                sliding_window_left=sliding_window_left,
            )
            if paged_out is not None:
                return paged_out

    if plan is not None and plan[0] in ("dec_then_pf", "pf_then_dec") and os.environ.get("JITTOR_VLLM_ACL_MIXED_SPLIT", "1") != "0":
        kind, split_req, dec_sl, max_dec_blk, tok_split, pf_cu = plan
        if kind == "dec_then_pf":
            n_dec = split_req
            _validate_acl_active_block_table(block_table, dec_sl, list(range(n_dec)))
            q_dec = q_act[:n_dec].reshape((n_dec, heads, 1, head_dim))
            bt_dec = block_table[:n_dec, :max_dec_blk]
            q_pf, k_pf, v_pf = q_act[tok_split:], k_act[tok_split:], v_act[tok_split:]
        else:
            n_dec = len(dec_sl)
            _validate_acl_active_block_table(block_table, dec_sl, list(range(split_req, split_req + n_dec)))
            q_dec = q_act[tok_split:].reshape((n_dec, heads, 1, head_dim))
            bt_dec = block_table[split_req:split_req + n_dec, :max_dec_blk]
            q_pf, k_pf, v_pf = q_act[:tok_split], k_act[:tok_split], v_act[:tok_split]
        mixed_parts = _run_acl_mixed_parts(q_dec, bt_dec, dec_sl, q_pf, k_pf, v_pf, pf_cu)
        if mixed_parts is not None:
            dec_out, pf_out = mixed_parts
            ordered = [dec_out, pf_out] if kind == "dec_then_pf" else [pf_out, dec_out]
            return jt.concat(ordered, dim=0).contiguous()

    if plan is not None and plan[0] == "interleaved_mixed" and os.environ.get("JITTOR_VLLM_ACL_MIXED_SPLIT", "1") != "0":
        _, dec_tok_idx, dec_req_idx, dec_reqs_host, dec_sl, max_dec_blk, pf_spans, pf_cu, runs = plan
        _validate_acl_active_block_table(block_table, dec_sl, dec_reqs_host)
        n_dec = len(dec_sl)
        q_dec = q_act[dec_tok_idx].reshape((n_dec, heads, 1, head_dim))
        bt_dec = block_table[:, :max_dec_blk][dec_req_idx]
        if len(pf_spans) == 1:
            s0, s1 = pf_spans[0]
            q_pf, k_pf, v_pf = q_act[s0:s1], k_act[s0:s1], v_act[s0:s1]
        else:
            q_pf = jt.concat([q_act[s0:s1] for s0, s1 in pf_spans], dim=0).contiguous()
            k_pf = jt.concat([k_act[s0:s1] for s0, s1 in pf_spans], dim=0).contiguous()
            v_pf = jt.concat([v_act[s0:s1] for s0, s1 in pf_spans], dim=0).contiguous()
        mixed_parts = _run_acl_mixed_parts(q_dec, bt_dec, dec_sl, q_pf, k_pf, v_pf, pf_cu)
        if mixed_parts is not None:
            dec_out, pf_out = mixed_parts
            merged = [
                dec_out[a:b] if tag == "d" else pf_out[a:b]
                for tag, a, b in runs
            ]
            return jt.concat(merged, dim=0).contiguous()

    parts = []
    for r, s_len in enumerate(sl_list):
        s0, s1 = qs_list[r], qs_list[r + 1]
        q_len = s1 - s0
        if q_len <= 0:
            continue
        sw_r = (sliding_window_left is not None and int(sliding_window_left) >= 0
                and s_len > int(sliding_window_left) + 1)
        q_r = q_act[s0:s1].reshape((1, q_len, heads, head_dim)).transpose(1, 2)
        if s_len == q_len:
            k_r = k_act[s0:s1].reshape((1, q_len, kv_heads, head_dim)).transpose(1, 2)
            v_r = v_act[s0:s1].reshape((1, q_len, kv_heads, head_dim)).transpose(1, 2)
            out_r = acl_fused_infer_attention(
                heads, kv_heads, float(scale), layout="BNSD",
                sparse_mode=(4 if sw_r else 2),
                **({"pre_tokens": int(sliding_window_left), "next_tokens": 0} if sw_r else {}),
            )(q_r, k_r, v_r, atten_mask=_get_acl_causal_mask(2048))
        else:
            n_blk = (s_len + block_size - 1) // block_size
            blk_ids = block_table[r, :n_blk]
            if kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
                k_r = kv_cache[0][blk_ids].permute(2, 0, 1, 3).reshape(
                    (1, kv_heads, n_blk * block_size, head_dim))[:, :, :s_len, :]
                v_r = kv_cache[1][blk_ids].permute(2, 0, 1, 3).reshape(
                    (1, kv_heads, n_blk * block_size, head_dim))[:, :, :s_len, :]
            else:
                pages = kv_cache[blk_ids].permute(1, 0, 2, 3).reshape(
                    (1, kv_heads, n_blk * block_size, 2 * head_dim))[:, :, :s_len, :]
                k_r = pages[..., :head_dim]
                v_r = pages[..., head_dim:]
            if q_len == 1:
                if sw_r:
                    win = int(sliding_window_left) + 1
                    k_r = k_r[:, :, s_len - win:, :]
                    v_r = v_r[:, :, s_len - win:, :]
                out_r = acl_fused_infer_attention(
                    heads, kv_heads, float(scale), layout="BNSD", sparse_mode=0,
                )(q_r, k_r, v_r)
            else:
                out_r = acl_fused_infer_attention(
                    heads, kv_heads, float(scale), layout="BNSD",
                    sparse_mode=(4 if sw_r else 3),
                    **({"pre_tokens": int(sliding_window_left), "next_tokens": 0} if sw_r else {}),
                )(q_r, k_r, v_r, atten_mask=_get_acl_causal_mask(2048))
        parts.append(out_r.transpose(1, 2).reshape((q_len, heads, head_dim)))
    if len(parts) == 1:
        return parts[0]
    return (jt.concat(parts, dim=0)).contiguous()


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
    repeat = heads // kv_heads
    if invariants is None:
        invariants = _decode_invariants(seq_lens, block_table, block_size)
    safe_table, mask = invariants[0], invariants[1]
    if mask is None and len(invariants) > 2 and invariants[2] is not None:
        mask = jt.logical_not(invariants[2])
    max_blocks = int(safe_table.shape[1])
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


_ATTN_TAIL_WARP = r'''
    const int lane = d & 31;
    const int warp = d >> 5;
    const int warps = (D + 31) / 32;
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
        // One dot-product step per key. The tree reduction this replaces ran
        // log2(D) __syncthreads per key; a warp shuffle needs none, and the
        // block-level combine reads the per-warp partials once.
        float partial = qv * kv;
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xffffffffu, partial, off);
        }
        if (lane == 0) {
            red[warp] = partial;
        }
        __syncthreads();
        float score = 0.0f;
        for (int w = 0; w < warps; ++w) {
            score += red[w];
        }
        score *= __SCALE__;
        float nm = fmaxf(m, score);
        float a = __expf(m - nm);
        float wgt = __expf(score - nm);
        acc = acc * a + wgt * vv;
        l = l * a + wgt;
        m = nm;
        // The next iteration overwrites red[warp]; everyone has read it.
        __syncthreads();
    }
    float denom = l > 0.0f ? l : 1.0f;
    @out0(r, h, d) = (out0_type)(acc / denom);
'''


_ATTN_KEY_WARPS_SRC = r'''
__global__ static void attn_key_warps(@ARGS_DEF) {
    @PRECALC
    const int D=128, H=__H__, KH=__KH__, S=__S__, W=__W__, NW=__NW__;
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int bid=blockIdx.x;
    const int r=bid/H, h=bid%H, kh=h/(H/KH);
    for (int u=bid; u<in0_shape0; u+=gridDim.x) {
        int slot=(int)@in6(u);
        if (slot < 0) continue;
        int b=slot/S, off=slot%S;
        for (int hh=0; hh<KH; ++hh) {
            for(int x=tid; x<W; x+=NW*32) {
                @out1(b,hh,off,x)=(out1_type)(x<D ?
                    (float)@in1(u,hh,x) : (float)@in2(u,hh,x-D));
            }
        }
    }
    float q[4], acc[4]={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int c=0;c<4;++c) q[c]=(float)@in0(r,h,lane+32*c);
    float m=-1e30f, l=0.f;
    int len=(int)@in5(r);
    for(int p=warp; p<len; p+=NW) {
        int pb=(int)@in4(r,p/S), off=p%S;
        float vv[4], dot=0.f;
        #pragma unroll
        for(int c=0;c<4;++c) {
            int d=lane+32*c;
            float k=p==len-1 ? (float)@in1(r,kh,d) : (float)@in3(pb,kh,off,d);
            vv[c]=p==len-1 ? (float)@in2(r,kh,d) : (float)@in3(pb,kh,off,D+d);
            dot+=q[c]*k;
        }
        for(int o=16;o>0;o>>=1) dot+=__shfl_down_sync(0xffffffffu,dot,o);
        float sc=__shfl_sync(0xffffffffu,dot,0)*__SCALE__;
        float nm=fmaxf(m,sc), a=__expf(m-nm), w=__expf(sc-nm);
        #pragma unroll
        for(int c=0;c<4;++c) acc[c]=acc[c]*a+w*vv[c];
        l=l*a+w; m=nm;
    }
    __shared__ float maxima[NW], sums[NW], partial[NW*128];
    if(lane==0) {maxima[warp]=m; sums[warp]=l;}
    #pragma unroll
    for(int c=0;c<4;++c) partial[warp*128+lane+32*c]=acc[c];
    __syncthreads();
    if(tid<128) {
        float mx=-1e30f;
        #pragma unroll
        for(int w=0;w<NW;++w) mx=fmaxf(mx,maxima[w]);
        float den=0.f, num=0.f;
        #pragma unroll
        for(int w=0;w<NW;++w) {
            float weight=__expf(maxima[w]-mx);
            den+=sums[w]*weight;
            num+=partial[w*128+tid]*weight;
        }
        @out0(r,h,tid)=(out0_type)(num/(den>0.f ? den : 1.f));
    }
}
attn_key_warps<<<in0_shape0*__H__,__NW__*32>>>(@ARGS);
'''


_BF16_DECODE_TILED_SRC = r"""
__global__ static void decode_bf16_tiled(@ARGS_DEF) {
    @PRECALC
    constexpr int D = 128;
    constexpr int Tile = 16;
    constexpr int Segments = 16;
    constexpr int Warps = 4;
    const int request = blockIdx.x;
    const int head = blockIdx.y;
    const int segment = blockIdx.z;
    const int d = threadIdx.x;
    const int lane = d % 32;
    const int warp = d / 32;
    const int kv_head = head / (__H__ / __KH__);
    const int length = (int)@in5(request);
    const int tiles = (length + Segments * Tile - 1) / (Segments * Tile);
    const int begin = segment * tiles * Tile;
    const int end = min(begin + tiles * Tile, length);

    const float q0 = (float)@in0(request, head, lane);
    const float q1 = (float)@in0(request, head, lane + 32);
    const float q2 = (float)@in0(request, head, lane + 64);
    const float q3 = (float)@in0(request, head, lane + 96);
    __shared__ float scores[Tile];
    __shared__ float probabilities[Tile];
    __shared__ float maximum, denominator, alpha;
    if (d == 0) {
        maximum = -1.0e30f;
        denominator = 0.0f;
    }
    __syncthreads();
    float accumulator = 0.0f;
    for (int start = begin; start < end; start += Tile) {
        const int count = min(Tile, end - start);
        for (int i = warp; i < Tile; i += Warps) {
            float score = -1.0e30f;
            if (i < count) {
                const int position = start + i;
                const bool append = position == length - 1;
                const int page = (int)@in4(request, position / __S__);
                const int offset = position % __S__;
                const float k0 = append ? (float)@in1(request, kv_head, lane)
                                        : (float)@in3(page, kv_head, offset, lane);
                const float k1 = append ? (float)@in1(request, kv_head, lane + 32)
                                        : (float)@in3(page, kv_head, offset, lane + 32);
                const float k2 = append ? (float)@in1(request, kv_head, lane + 64)
                                        : (float)@in3(page, kv_head, offset, lane + 64);
                const float k3 = append ? (float)@in1(request, kv_head, lane + 96)
                                        : (float)@in3(page, kv_head, offset, lane + 96);
                float dot = q0 * k0;
                dot = fmaf(q1, k1, dot);
                dot = fmaf(q2, k2, dot);
                dot = fmaf(q3, k3, dot);
                for (int shift = 16; shift > 0; shift >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, shift);
                score = dot * (float)__SCALE__;
            }
            if (lane == 0) scores[i] = score;
        }
        __syncthreads();
        if (warp == 0) {
            const float score = lane < Tile ? scores[lane] : -1.0e30f;
            float tile_max = score;
            for (int shift = 16; shift > 0; shift >>= 1)
                tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffffu, tile_max, shift));
            const float updated_max = fmaxf(maximum, __shfl_sync(0xffffffffu, tile_max, 0));
            const float weight = __expf(score - updated_max);
            if (lane < Tile) probabilities[lane] = (float)in0_type(weight);
            float sum = weight;
            for (int shift = 16; shift > 0; shift >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, shift);
            if (lane == 0) {
                alpha = __expf(maximum - updated_max);
                denominator = denominator * alpha + sum;
                maximum = updated_max;
            }
        }
        __syncthreads();
        float tile_acc = 0.0f;
        for (int i = 0; i < count; ++i) {
            const int position = start + i;
            const int page = (int)@in4(request, position / __S__);
            const int offset = position % __S__;
            const float value = (position == length - 1) ? (float)@in2(request, kv_head, d)
                                                     : (float)@in3(page, kv_head, offset, D + d);
            tile_acc = fmaf(probabilities[i], value, tile_acc);
        }
        accumulator = accumulator * alpha + tile_acc;
        __syncthreads();
    }
    @out0(request, head, segment, d) = accumulator;
    if (d == 0) {
        @out0(request, head, segment, D) = maximum;
        @out0(request, head, segment, D + 1) = denominator;
    }
    // Exactly one writer for each appended row, independent of the segment
    // that reads the newest K/V from the explicit inputs.
    if (segment == 0 && head % (__H__ / __KH__) == 0) {
        const int slot = (int)@in6(request);
        if (slot >= 0) {
            @out1(slot / __S__, kv_head, slot % __S__, d) = @in1(request, kv_head, d);
            @out1(slot / __S__, kv_head, slot % __S__, d + D) = @in2(request, kv_head, d);
        }
    }
}
decode_bf16_tiled<<<dim3(in0_shape0, __H__, 16), 128>>>(@ARGS);
"""

_MERGE_ATTN_SEGMENTS_SRC = r"""
__global__ static void merge_segments(@ARGS_DEF) {
    @PRECALC
    const int r=blockIdx.x/in0_shape1, h=blockIdx.x%in0_shape1, d=threadIdx.x;
    const int D=128;
    __shared__ float scales[16];
    __shared__ float denominator;
    if(d==0) {
        float mx=-1e30f, den=0.0f;
        for(int s=0;s<in0_shape2;++s) mx=fmaxf(mx,@in0(r,h,s,D));
        for(int s=0;s<in0_shape2;++s) {
            scales[s]=__expf(@in0(r,h,s,D)-mx);
            den+=scales[s]*@in0(r,h,s,D+1);
        }
        denominator=den>0.0f?den:1.0f;
    }
    __syncthreads();
    float num=0.0f;
    for(int s=0;s<in0_shape2;++s) num+=scales[s]*@in0(r,h,s,d);
    @out0(r,h,d)=(out0_type)(num/denominator);
}
merge_segments<<<in0_shape0*in0_shape1,128>>>(@ARGS);
"""



_BF16_DECODE_GQA_HEADER = "#include <cuda_bf16.h>\n"

_BF16_DECODE_GQA_VEC_BSHD_SRC = r"""
__global__ static void decode_bf16_gqa_vec_bshd(@ARGS_DEF) {
    @PRECALC
    constexpr int D = 128;
    constexpr int G = __G__;
    constexpr int S = __S__;
    constexpr int Segments = __SEGS__;
    // 128 threads = 8 half-warps of 16 threads. Each half-warp covers the full
    // D=128 head via 16 coalesced uint4 (8 BF16) loads = 256 bytes (2 cache lines).
    const int request = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int segment = blockIdx.z;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane16 = tid & 15;
    const int length = (int)@in5(request);

    // Fuse the single-token KV cache append on segment 0, half-warp 0.
    if (segment == 0 && hw == 0) {
        const int slot = (int)@in6(request);
        if (slot >= 0) {
            const int blk = slot / S;
            const int off = slot % S;
            const uint4* k_src = reinterpret_cast<const uint4*>(&@in1(request, kv_head, 0));
            const uint4* v_src = reinterpret_cast<const uint4*>(&@in2(request, kv_head, 0));
            uint4* dst = reinterpret_cast<uint4*>(&@out1(blk, off, kv_head, 0));
            dst[lane16] = k_src[lane16];
            dst[lane16 + 16] = v_src[lane16];
        }
    }

    const int active_segs = (length <= 128) ? 1 : ((length <= 512) ? min(4, Segments) : Segments);
    if (segment >= active_segs) {
        if (tid == 0) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                @out0(request, kv_head * G + g, segment, D) = -1.0e30f;
                @out0(request, kv_head * G + g, segment, D + 1) = 0.0f;
            }
        }
        return;
    }

    const int chunk = (length + active_segs - 1) / active_segs;
    const int begin = segment * chunk;
    const int end = min(begin + chunk, length);

    float qv[G][8];
    float acc[G][8];
    float m[G];
    float l[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const uint4 raw = reinterpret_cast<const uint4*>(&@in0(request, kv_head * G + g, 0))[lane16];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p2[j]);
            qv[g][2 * j] = f.x * (float)__SCALE__;
            qv[g][2 * j + 1] = f.y * (float)__SCALE__;
            acc[g][2 * j] = 0.0f;
            acc[g][2 * j + 1] = 0.0f;
        }
        m[g] = -1.0e30f;
        l[g] = 0.0f;
    }

    const uint4* k_new_ptr = reinterpret_cast<const uint4*>(&@in1(request, kv_head, 0));
    const uint4* v_new_ptr = reinterpret_cast<const uint4*>(&@in2(request, kv_head, 0));

    for (int pos = begin + hw; pos < end; pos += 8) {
        uint4 k_raw, v_raw;
        if (pos == length - 1) {
            k_raw = k_new_ptr[lane16];
            v_raw = v_new_ptr[lane16];
        } else {
            const int page = (int)@in4(request, pos / S);
            const int off = pos % S;
            const uint4* kv_ptr = reinterpret_cast<const uint4*>(&@in3(page, off, kv_head, 0));
            k_raw = kv_ptr[lane16];
            v_raw = kv_ptr[lane16 + 16];
        }
        const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
        const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        float kf[8], vf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fk = __bfloat1622float2(kp2[j]);
            kf[2 * j] = fk.x;
            kf[2 * j + 1] = fk.y;
            const float2 fv = __bfloat1622float2(vp2[j]);
            vf[2 * j] = fv.x;
            vf[2 * j + 1] = fv.y;
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = qv[g][0] * kf[0];
            dot = fmaf(qv[g][1], kf[1], dot);
            dot = fmaf(qv[g][2], kf[2], dot);
            dot = fmaf(qv[g][3], kf[3], dot);
            dot = fmaf(qv[g][4], kf[4], dot);
            dot = fmaf(qv[g][5], kf[5], dot);
            dot = fmaf(qv[g][6], kf[6], dot);
            dot = fmaf(qv[g][7], kf[7], dot);
            const unsigned mask16 = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
            dot += __shfl_xor_sync(mask16, dot, 8, 16);
            dot += __shfl_xor_sync(mask16, dot, 4, 16);
            dot += __shfl_xor_sync(mask16, dot, 2, 16);
            dot += __shfl_xor_sync(mask16, dot, 1, 16);
            const float nm = fmaxf(m[g], dot);
            const float alpha = __expf(m[g] - nm);
            const float weight = __expf(dot - nm);
            l[g] = l[g] * alpha + weight;
            m[g] = nm;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[g][k] = fmaf(weight, vf[k], acc[g][k] * alpha);
            }
        }
    }

    // Merge the 8 half-warps one head at a time using 4 KB shared memory.
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_acc[8][D];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane16 == 0) {
            sh_m[hw] = m[g];
            sh_l[hw] = l[g];
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sh_acc[hw][lane16 * 8 + k] = acc[g][k];
        }
        __syncthreads();
        float mx = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, sh_m[w]);
        float den = 0.0f;
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sc = (sh_l[w] > 0.0f) ? __expf(sh_m[w] - mx) : 0.0f;
            den += sh_l[w] * sc;
            num = fmaf(sc, sh_acc[w][tid], num);
        }
        const int head = kv_head * G + g;
        @out0(request, head, segment, tid) = num;
        if (tid == 0) {
            @out0(request, head, segment, D) = mx;
            @out0(request, head, segment, D + 1) = den;
        }
        __syncthreads();
    }
}
decode_bf16_gqa_vec_bshd<<<dim3(in0_shape0, __KH__, __SEGS__), 128>>>(@ARGS);
"""


_BF16_DECODE_GQA_VEC_BHSD_SRC = _BF16_DECODE_GQA_VEC_BSHD_SRC.replace(
    "decode_bf16_gqa_vec_bshd", "decode_bf16_gqa_vec_bhsd"
).replace(
    "@out1(blk, off, kv_head, 0)", "@out1(blk, kv_head, off, 0)"
).replace(
    "@in3(page, off, kv_head, 0)", "@in3(page, kv_head, off, 0)"
)

_BF16_DECODE_GQA_VEC_BSHD_VIEW_SRC = _BF16_DECODE_GQA_VEC_BSHD_SRC.replace(
    "decode_bf16_gqa_vec_bshd", "decode_bf16_gqa_vec_bshd_view"
).replace(
    "uint4* dst = reinterpret_cast<uint4*>(&@out1(blk, off, kv_head, 0));",
    "uint4* dst = reinterpret_cast<uint4*>(const_cast<in3_type*>(&@in3(blk, off, kv_head, 0)));",
)

_BF16_DECODE_GQA_VEC_BHSD_VIEW_SRC = _BF16_DECODE_GQA_VEC_BSHD_VIEW_SRC.replace(
    "decode_bf16_gqa_vec_bshd_view", "decode_bf16_gqa_vec_bhsd_view"
).replace(
    "@in3(blk, off, kv_head, 0)", "@in3(blk, kv_head, off, 0)"
).replace(
    "@in3(page, off, kv_head, 0)", "@in3(page, kv_head, off, 0)"
)


_MERGE_ATTN_SEGMENTS_ADAPTIVE_SRC = r"""
__global__ static void merge_segments_adaptive(@ARGS_DEF) {
    @PRECALC
    const int r = blockIdx.x / in0_shape1;
    const int h = blockIdx.x % in0_shape1;
    const int d = threadIdx.x;
    constexpr int D = 128;
    const int length = (int)@in1(r);
    const int max_segs = in0_shape2;
    const int active_segs = (length <= 128) ? 1 : ((length <= 512) ? min(4, max_segs) : max_segs);
    if (active_segs == 1) {
        const float den = @in0(r, h, 0, D + 1);
        @out0(r, h, d) = (out0_type)(@in0(r, h, 0, d) / (den > 0.0f ? den : 1.0f));
        return;
    }
    __shared__ float scales[16];
    __shared__ float denominator;
    if (d == 0) {
        float mx = -1.0e30f;
        float den = 0.0f;
        for (int s = 0; s < active_segs; ++s) mx = fmaxf(mx, @in0(r, h, s, D));
        for (int s = 0; s < active_segs; ++s) {
            const float l_s = @in0(r, h, s, D + 1);
            scales[s] = (l_s > 0.0f) ? __expf(@in0(r, h, s, D) - mx) : 0.0f;
            den += scales[s] * l_s;
        }
        denominator = den > 0.0f ? den : 1.0f;
    }
    __syncthreads();
    float num = 0.0f;
    for (int s = 0; s < active_segs; ++s) {
        num = fmaf(scales[s], @in0(r, h, s, d), num);
    }
    @out0(r, h, d) = (out0_type)(num / denominator);
}
merge_segments_adaptive<<<in0_shape0 * in0_shape1, 128>>>(@ARGS);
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
        if (slot < 0) continue;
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
                         slot_mapping, scale, is_bshd=False):
    """Attention plus the step's cache rows, writing the cache in place.

    ``jt.code__`` takes the cache as an explicit output, so Jittor tracks the
    write and later readers see it without a full-cache copy.
    """
    if os.environ.get("JITTOR_VLLM_INPLACE_UPDATE", "1") == "0":
        return None
    if not _native_cuda_ready():
        return None
    if not _is_float_dtype(query.dtype):
        return None

    requests, heads, head_dim = (int(s) for s in query.shape)
    if is_bshd:
        blocks, block_size, kv_heads, width = (int(s) for s in cache.shape)
    else:
        blocks, kv_heads, block_size, width = (int(s) for s in cache.shape)
    if head_dim > 256 or (head_dim & (head_dim - 1)) or heads % kv_heads:
        return None
    if requests * heads * head_dim > 1 << 20:
        return None
    if requests != int(key.shape[0]) or requests != int(value.shape[0]):
        return None
    key_warps = int(os.environ.get("JITTOR_VLLM_ATTN_KEY_WARPS", "0"))
    if key_warps not in (0, 4, 8, 16):
        raise ValueError("JITTOR_VLLM_ATTN_KEY_WARPS must be 0, 4, 8 or 16")
    if (key_warps == 0
            and os.environ.get("JITTOR_VLLM_GQA_DECODE_VEC", "1") != "0"
            and os.environ.get("JITTOR_VLLM_ATTN_WARP_TAIL", "1") != "0"
            and getattr(cache, "_base", None) is None
            and getattr(getattr(jt, "flags", None), "keep_graph", 0) != 2
            and width == 2 * head_dim
            and isinstance(cache, jt.Var) and _tensor_is_contiguous(cache)
            and key.ndim == 3 and value.ndim == 3
            and int(key.shape[1]) == kv_heads and int(key.shape[2]) == head_dim
            and int(value.shape[1]) == kv_heads and int(value.shape[2]) == head_dim
            and isinstance(block_table, jt.Var)
            and isinstance(seq_lens, jt.Var) and isinstance(slot_mapping, jt.Var)
            and dtype_name(query) == dtype_name(key) == dtype_name(value) == dtype_name(cache)):
        core_upd = core_nn_op("paged_attention_with_kv_update", jt)
        if core_upd is not None:
            segs = int(os.environ.get("JITTOR_VLLM_DECODE_SEGMENTS", "8"))
            if segs < 1 or segs > 16:
                segs = 8
            no_grad = getattr(jt, "no_grad", None)
            if callable(no_grad):
                with no_grad():
                    return core_upd(
                        query, key, value, cache, block_table, seq_lens, slot_mapping,
                        scale=float(scale), layout="bshd" if is_bshd else "bhsd",
                        num_segments=segs,
                    )
            return core_upd(
                query, key, value, cache, block_table, seq_lens, slot_mapping,
                scale=float(scale), layout="bshd" if is_bshd else "bhsd",
                num_segments=segs,
            )
    tail = _ATTN_TAIL
    if (head_dim % 32 == 0
            and os.environ.get("JITTOR_VLLM_ATTN_WARP_TAIL", "1") != "0"):
        tail = _ATTN_TAIL_WARP
    dtype = str(query.dtype).split('.')[-1]
    group = heads // kv_heads
    cache_off = _tensor_storage_offset(cache)
    gqa_vec = (os.environ.get("JITTOR_VLLM_GQA_DECODE_VEC", "1") != "0"
               and requests > 0 and head_dim == 128 and dtype == "bfloat16"
               and str(key.dtype).split(".")[-1] == "bfloat16"
               and str(value.dtype).split(".")[-1] == "bfloat16"
               and str(cache.dtype).split(".")[-1] == "bfloat16"
               and _tensor_is_contiguous(cache)
               and cache_off is not None and (cache_off & 7) == 0
               and width == 2 * head_dim and 1 <= group <= 8)
    if gqa_vec:
        q_off = _tensor_storage_offset(query)
        if not _tensor_is_contiguous(query) or q_off is None or (q_off & 7) != 0:
            query = query.clone()
        k_off = _tensor_storage_offset(key)
        if not _tensor_is_contiguous(key) or k_off is None or (k_off & 7) != 0:
            key = key.clone()
        v_off = _tensor_storage_offset(value)
        if not _tensor_is_contiguous(value) or v_off is None or (v_off & 7) != 0:
            value = value.clone()
        segs = int(os.environ.get("JITTOR_VLLM_DECODE_SEGMENTS", "8"))
        if segs < 1 or segs > 16:
            segs = 8
        is_view = getattr(cache, "_base", None) is not None
        if is_view and jt.flags.keep_graph == 2 and _CAPTURED_SIDE_EFFECTS is None:
            return None
        if is_view:
            template = (_BF16_DECODE_GQA_VEC_BSHD_VIEW_SRC if is_bshd
                        else _BF16_DECODE_GQA_VEC_BHSD_VIEW_SRC)
        else:
            template = (_BF16_DECODE_GQA_VEC_BSHD_SRC if is_bshd
                        else _BF16_DECODE_GQA_VEC_BHSD_SRC)
        source = (template
                  .replace("__G__", str(group))
                  .replace("__KH__", str(kv_heads))
                  .replace("__S__", str(block_size))
                  .replace("__SEGS__", str(segs))
                  .replace("__SCALE__", repr(float(scale))))
        if jt.flags.keep_graph != 2:
            if is_view:
                # Flush any prior lazy readers of the pool/view onto the stream
                # before the fused in-place KV write runs.
                jt.sync_all(False)
            elif not cache.is_finished:
                cache.sync()
        inputs = [query, key, value, cache, block_table, seq_lens, slot_mapping]
        if is_view:
            partial = jt.code((requests, heads, segs, head_dim + 2), jt.float32,
                              inputs, cuda_header=_BF16_DECODE_GQA_HEADER,
                              cuda_src=source)
            if jt.flags.keep_graph != 2:
                # Non-blocking submit guarantees subsequent lazy readers of
                # the pool/view observe the in-place KV write in stream order.
                jt.sync([partial], False, False)
        else:
            partial = jt.empty((requests, heads, segs, head_dim + 2), dtype=jt.float32)
            jt.code(inputs, [partial, cache], cuda_header=_BF16_DECODE_GQA_HEADER,
                    cuda_src=source)
        return jt.code((requests, heads, head_dim), query.dtype,
                       [partial, seq_lens],
                       cuda_src=_MERGE_ATTN_SEGMENTS_ADAPTIVE_SRC)
    if is_bshd or getattr(cache, "_base", None) is not None:
        # Legacy non-vectorized kernels assume standalone BHSD buffers; bound-output
        # writes on sliced 5D KV pool views would invoke write_through_view.
        return None
    parallel_keys = head_dim == 128 and dtype in ("float32", "bfloat16") and key_warps != 0
    inputs = [query, key, value, cache, block_table, seq_lens, slot_mapping]
    if parallel_keys and dtype == "bfloat16" and width == 2 * head_dim:
        # The pinned vLLM small-batch decode uses 16-key tiles and up to 16
        # independently normalized segments. The live sequence length, rather
        # than a host value baked into capture, assigns tiles to each segment.
        source = (_BF16_DECODE_TILED_SRC
                  .replace("__H__", str(heads))
                  .replace("__KH__", str(kv_heads))
                  .replace("__S__", str(block_size))
                  .replace("__SCALE__", repr(float(scale))))
        partial = jt.empty((requests, heads, 16, head_dim + 2), dtype=jt.float32)
        jt.code(inputs, [partial, cache], cuda_src=source)
        return jt.code((requests, heads, head_dim), query.dtype, [partial],
                       cuda_src=_MERGE_ATTN_SEGMENTS_SRC)
    source = ((_ATTN_KEY_WARPS_SRC if parallel_keys else _ATTN_UPDATE_SRC)
              .replace("__NW__", str(key_warps))
              .replace("__D__", str(head_dim))
              .replace("__H__", str(heads))
              .replace("__KH__", str(kv_heads))
              .replace("__S__", str(block_size))
              .replace("__W__", str(width))
              .replace("__TAIL__", tail)
              .replace("__SCALE__", repr(float(scale))))
    attended = jt.empty((requests, heads, head_dim),
                        dtype=_out_dtype(query.dtype))
    jt.code(inputs, [attended, cache], cuda_src=source)
    return attended


def _fused_attn_copy(query, key, value, cache, block_table, seq_lens,
                     slot_mapping, scale):
    if os.environ.get("JITTOR_VLLM_FUSED_ATTN_COPY", "1") == "0":
        return None
    if not _native_cuda_ready():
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
    __PREV_DEP__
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

_FUSED_ATTN_BSHD_SRC = (
    _FUSED_ATTN_SRC
    .replace("decode_attn", "decode_attn_bshd")
    .replace("int KH = in1_shape1;\n    int S = in1_shape2;",
             "int S = in1_shape1;\n    int KH = in1_shape2;")
    .replace("@in1(blk, kh, off, d)", "@in1(blk, off, kh, d)")
    .replace("@in1(blk, kh, off, D + d)", "@in1(blk, off, kh, D + d)")
)


def _decode_attention_fused(query, kv_cache, seq_lens, block_table, scale,
                            *, is_bshd=False):
    """The whole single-token attention as one kernel, or None.

    One launch replaces the paged gather, its layout changes, the masked
    softmax and both matmuls -- about a dozen operators per decoder layer,
    which the step spent more time building than the GPU spent running.
    Supports both BHSD ``[B, KH, S, 2*D]`` and contiguous BSHD
    ``[B, S, KH, 2*D]`` physical caches without allocating a full-cache copy.
    """
    if os.environ.get("JITTOR_VLLM_FUSED_ATTN", "1") == "0":
        return None
    if not _native_cuda_ready():
        return None
    if getattr(query, "ndim", None) != 3 or getattr(kv_cache, "ndim", None) != 4:
        return None
    if is_bshd and not _tensor_is_contiguous(kv_cache):
        return None
    requests, heads, head_dim = (int(size) for size in query.shape)
    num_blocks = int(kv_cache.shape[0])
    block_size = int(kv_cache.shape[1] if is_bshd else kv_cache.shape[2])
    kv_heads = int(kv_cache.shape[2] if is_bshd else kv_cache.shape[1])
    if not _is_float_dtype(query.dtype) or not _is_float_dtype(kv_cache.dtype):
        return None
    if (requests <= 0 or num_blocks <= 0 or block_size <= 0
            or head_dim <= 0 or kv_heads <= 0
            or head_dim > 256 or (head_dim & (head_dim - 1))
            or heads % kv_heads):
        return None
    if int(kv_cache.shape[-1]) != 2 * head_dim:
        return None
    prev_dep = None
    if (getattr(getattr(jt, "flags", None), "keep_graph", 0) == 2
            and _CAPTURED_SCATTER_TOKENS is not None):
        prev_entry = _CAPTURED_SCATTER_TOKENS.get(id(kv_cache))
        if prev_entry is not None and prev_entry[0] is kv_cache:
            prev_dep = prev_entry[1]
    prev_guard = (
        "if (@in4(0) == 0x7fffffff) return;" if prev_dep is not None else ""
    )
    template = _FUSED_ATTN_BSHD_SRC if is_bshd else _FUSED_ATTN_SRC
    source = (
        template
        .replace("__PREV_DEP__", prev_guard)
        .replace("__SCALE__", repr(float(scale)))
    )
    inputs = [query, kv_cache, block_table, seq_lens]
    if prev_dep is not None:
        inputs.append(prev_dep)
    return jt.code(tuple(query.shape), _out_dtype(query.dtype),
                   inputs, cuda_src=source)


def _decode_shapes(attn_metadata, query, kv_cache):
    """Whether this call is a plain decode these operations answer for."""
    if getattr(attn_metadata, "use_cascade", False):
        return False
    if query is None or kv_cache is None or not hasattr(kv_cache, "ndim") or not hasattr(query, "shape"):
        return False
    if kv_cache.ndim == 4:
        kv_heads = int(kv_cache.shape[1])
    elif _acl_active(jt) and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
        kv_heads = int(kv_cache.shape[3])
    else:
        return False
    if getattr(attn_metadata, "max_query_len", None) != 1:
        return False
    requests = int(attn_metadata.seq_lens.numel())
    heads = int(query.shape[1])
    return (requests == attn_metadata.num_actual_tokens
            and int(query.shape[0]) == requests
            and kv_heads > 0 and heads % kv_heads == 0)


#: slot mapping -> [slot mapping, blocks, offsets]. Every layer of a step
#: writes with the same mapping, so the split is computed once per step.
def _out_dtype(dtype):
    return jittor_float_dtype(dtype, jt)


def _element_size(dtype):
    name = str(dtype).lower().split(".")[-1]
    if name in ("int8", "uint8", "bool", "float8_e4m3fn", "float8_e5m2",
                "float8_e4m3fnuz", "float8_e5m2fnuz"):
        return 1
    if name in ("float16", "bfloat16", "int16", "uint16", "half"):
        return 2
    if name in ("float64", "int64", "uint64", "double", "complex64"):
        return 8
    if name == "complex128":
        return 16
    return 4


def _tensor_nbytes(tensor):
    """Best-effort byte footprint for ``tensor`` without synchronizing."""
    nbytes = getattr(tensor, "nbytes", None)
    if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes >= 0:
        return nbytes
    elem_sz = getattr(tensor, "element_size", None)
    if callable(elem_sz):
        try:
            es = elem_sz()
            if isinstance(es, int) and not isinstance(es, bool) and es > 0:
                return int(tensor.numel()) * es
        except Exception:
            pass
    return int(tensor.numel()) * _element_size(tensor.dtype)


_SPLITS = {}

#: Whether decode reads and writes a contiguous mirror of the paged cache.
#: vLLM hands attention a per-layer strided view of the cache; Jittor's
#: advanced-index write and gather transpose the whole page table around that
#: view, which is most of the operators the decode step used to launch. The
#: mirror is refreshed from the paged cache after prompt processing.
_MIRROR = (os.environ.get("JITTOR_VLLM_DECODE_MIRROR", "1") != "0") and (not _acl_active(jt))


def _decode_mirror_enabled():
    return bool(_MIRROR) and not _acl_active(jt)


#: KV-pool root id -> (weakref(root) | root, admitted_bool).
_MIRROR_BUDGET_DECISIONS = {}


def _cuda_free_memory_bytes(device=None):
    """Return currently free CUDA device memory in bytes, or None if unavailable."""
    try:
        import torch as _torch
        cuda = getattr(_torch, "cuda", None)
        mem_info = getattr(cuda, "mem_get_info", None)
        if callable(mem_info):
            try:
                free_bytes, _ = mem_info(device) if device is not None else mem_info()
            except TypeError:
                free_bytes, _ = mem_info()
            if isinstance(free_bytes, int) and not isinstance(free_bytes, bool) and free_bytes >= 0:
                return free_bytes
    except Exception:
        pass
    return None


def _kv_pool_root(kv_cache):
    root = kv_cache
    for _ in range(8):
        base = getattr(root, "_base", None)
        if base is None or base is root:
            break
        root = base
    return root


def _context_kv_caches(kv_cache):
    """Return unique KV caches bound to active forward-context layers when
    ``kv_cache`` belongs to them, else ``()``."""
    import sys as _sys
    forward_context = _sys.modules.get("vllm.forward_context")
    if forward_context is None:
        return ()
    try:
        ctx = forward_context.get_forward_context()
        no_compile_layers = getattr(ctx, "no_compile_layers", None)
    except Exception:
        return ()
    if not isinstance(no_compile_layers, dict):
        return ()
    caches = []
    seen = set()
    found = False
    for layer in no_compile_layers.values():
        c = getattr(layer, "kv_cache", None)
        items = c if isinstance(c, (list, tuple)) else (c,)
        for item in items:
            if item is None or not hasattr(item, "numel"):
                continue
            item_id = id(item)
            if item_id not in seen:
                seen.add(item_id)
                caches.append(item)
            if item is kv_cache:
                found = True
    return tuple(caches) if found else ()


def _cache_mirror_budget_decision(owner, admitted):
    key = id(owner)
    try:
        nbytes = _tensor_nbytes(owner)
    except Exception:
        nbytes = None
    try:
        def _evict(ref, k=key):
            cur = _MIRROR_BUDGET_DECISIONS.get(k)
            if cur is not None and cur[0] is ref:
                _MIRROR_BUDGET_DECISIONS.pop(k, None)
        _MIRROR_BUDGET_DECISIONS[key] = (weakref.ref(owner, _evict), admitted, nbytes)
    except TypeError:
        pass


def _lookup_mirror_budget_decision(owner):
    key = id(owner)
    cached = _MIRROR_BUDGET_DECISIONS.get(key)
    if cached is None:
        return None
    live = cached[0]() if isinstance(cached[0], weakref.ref) else cached[0]
    if live is owner:
        cached_nbytes = cached[2] if len(cached) >= 3 else None
        if cached_nbytes is not None:
            try:
                if _tensor_nbytes(owner) != cached_nbytes:
                    _MIRROR_BUDGET_DECISIONS.pop(key, None)
                    return None
            except Exception:
                _MIRROR_BUDGET_DECISIONS.pop(key, None)
                return None
        return cached[1]
    _MIRROR_BUDGET_DECISIONS.pop(key, None)
    return None


def _decode_mirror_admitted(kv_cache):
    """Whether creating or reusing a decode mirror for ``kv_cache`` fits in VRAM.

    Duplicating a large multi-layer KV pool (e.g. 16 GiB FP16 131K YaRN on a
    24 GiB GPU) exhausts device memory, whether layers share one backing
    allocation or materialize per-layer tensors. Check the combined KV
    footprint across all active layers (and any shared backing buffer) against
    free CUDA memory once outside graph capture, and skip mirroring when the
    mirrors plus one working copy would exceed 75% of free VRAM.
    """
    if not _decode_mirror_enabled():
        return False
    if kv_cache is None or not hasattr(kv_cache, "numel"):
        return True
    if _mirror_lookup(kv_cache) is not None:
        return True
    cached = _lookup_mirror_budget_decision(kv_cache)
    if cached is not None:
        return cached
    root = _kv_pool_root(kv_cache)
    if root is not kv_cache:
        cached = _lookup_mirror_budget_decision(root)
        if cached is not None:
            return cached
    try:
        layer_bytes = _tensor_nbytes(kv_cache)
        root_bytes = _tensor_nbytes(root)
    except Exception:
        return True
    ctx_caches = _context_kv_caches(kv_cache)
    ctx_bytes = 0
    if ctx_caches:
        try:
            ctx_bytes = sum(_tensor_nbytes(c) for c in ctx_caches)
        except Exception:
            ctx_bytes = 0
    pool_bytes = max(root_bytes, ctx_bytes)
    is_full_pool = (root is not kv_cache) or len(ctx_caches) > 1
    flags = getattr(jt, "flags", None)
    if flags is not None and getattr(flags, "keep_graph", 0) == 2:
        # Never call CUDA memory-info APIs inside graph capture.
        return pool_bytes < (2 << 30)
    free_bytes = _cuda_free_memory_bytes(getattr(kv_cache, "device", None))
    if free_bytes is None:
        return True
    if is_full_pool:
        # Account for all layer mirrors plus one working layer copy (e.g.
        # _fused_attn_copy) fitting within 75% of free VRAM.
        needed = pool_bytes + layer_bytes
        admitted = needed * 4 <= free_bytes * 3
    else:
        # Standalone per-layer tensor without forward-context visibility: deny
        # when a single layer already consumes >25% of remaining free VRAM
        # (or leaves <1 GiB for >=256 MiB).
        admitted = (
            layer_bytes * 4 <= free_bytes
            and (layer_bytes < (256 << 20) or free_bytes >= layer_bytes + (1 << 30))
        )
    if root is not kv_cache:
        _cache_mirror_budget_decision(root, admitted)
    if ctx_caches:
        for c in ctx_caches:
            _cache_mirror_budget_decision(c, admitted)
    else:
        _cache_mirror_budget_decision(kv_cache, admitted)
    return admitted

#: paged cache id -> [weakref(cache) | cache, mirror, stale, ready].
#: Weak-referencing the raw cache lets GC reclaim released KV pools and their
#: contiguous mirrors automatically while preventing stale id() reuse.
_MIRRORS = {}
_EXTERNAL_KV_EPOCH = 0


def _mirror_raw(entry):
    raw = entry[0]
    return raw() if isinstance(raw, weakref.ref) else raw


def _mirror_lookup(kv_cache):
    key = id(kv_cache)
    entry = _MIRRORS.get(key)
    if entry is None or _mirror_raw(entry) is not kv_cache:
        return None
    if len(entry) >= 5 and entry[4] is not None:
        live_ptr = _tensor_data_ptr(kv_cache)
        if live_ptr is not None and live_ptr != entry[4]:
            if _MIRRORS.get(key) is entry:
                _MIRRORS.pop(key, None)
                last = _LAST_MIRROR[0]
                if last is not None and last[1] is entry:
                    _LAST_MIRROR[0] = None
            return None
    return entry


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


def _materialize_mirror(mirror):
    flags = getattr(jt, "flags", None)
    if (isinstance(mirror, jt.Var) and hasattr(jt, "sync")
            and (flags is None or getattr(flags, "keep_graph", 0) != 2)):
        jt.sync([mirror])


def _mirror_entry(kv_cache):
    key = id(kv_cache)
    entry = _mirror_lookup(kv_cache)
    if entry is None:
        # ``+ 0`` is an elementwise op, so its result is a fresh contiguous
        # tensor rather than another strided view.
        mirror = kv_cache + 0
        _materialize_mirror(mirror)

        def _evict(dead_ref, k=key):
            cur = _MIRRORS.get(k)
            if cur is not None and cur[0] is dead_ref:
                _MIRRORS.pop(k, None)
                last = _LAST_MIRROR[0]
                if last is not None and last[1] is cur:
                    _LAST_MIRROR[0] = None

        try:
            raw_holder = weakref.ref(kv_cache, _evict)
        except TypeError:
            raw_holder = kv_cache
        raw_ptr = _tensor_data_ptr(kv_cache)
        entry = [raw_holder, mirror, False, False, raw_ptr]
        _MIRRORS[key] = entry
        if len(_MIRRORS) > 256:
            old_k = next(iter(_MIRRORS))
            evicted = _MIRRORS.pop(old_k, None)
            last = _LAST_MIRROR[0]
            if evicted is not None and last is not None and last[1] is evicted:
                _LAST_MIRROR[0] = None
    return entry


_LAST_MIRROR = [None]


def _mirror_ready(kv_cache):
    """The contiguous mirror, refreshed when prompt processing wrote the
    paged cache."""
    entry = _mirror_entry(kv_cache)
    raw = _mirror_raw(entry)
    if raw is None:
        raw = kv_cache
    if entry[2]:
        mirror = entry[1]
        if (os.environ.get("JITTOR_VLLM_MIRROR_INPLACE", "1") != "0"
                and mirror is not None
                and tuple(mirror.shape) == tuple(raw.shape)
                and str(mirror.dtype) == str(raw.dtype)):
            # Refresh in place: a fresh Var would invalidate every recorded
            # decode graph that reads this mirror, so a new prompt made the
            # engine recapture one graph per batch size it had seen.
            entry[1]._copy_into(raw)
        else:
            entry[1] = raw + 0
            _materialize_mirror(entry[1])
            # Only a replaced mirror needs the first-write initialization
            # again. A refresh in place preserves the buffer already recorded
            # by explicitly captured decode steps.
            entry[3] = False
        entry[2] = False
    _LAST_MIRROR[0] = (entry[1], entry)
    return entry[1]


def _flush_mirror_to_raw(raw_kv_cache):
    """Copy authoritative mirror writes back to ``raw_kv_cache`` before a raw write."""
    entry = _mirror_lookup(raw_kv_cache)
    if (entry is not None and not entry[2]
            and isinstance(entry[1], jt.Var)
            and hasattr(raw_kv_cache, "copy_")):
        raw_kv_cache.copy_(entry[1])
        flags = getattr(jt, "flags", None)
        if flags is None or getattr(flags, "keep_graph", 0) != 2:
            jt.sync([raw_kv_cache])
        entry[2] = True


def _evict_mirror_if_current(key, entry):
    """Remove ``entry`` from ``_MIRRORS`` and clear ``_LAST_MIRROR`` if current."""
    if _MIRRORS.get(key) is not entry:
        return False
    _MIRRORS.pop(key, None)
    last = _LAST_MIRROR[0]
    if last is not None and last[1] is entry:
        _LAST_MIRROR[0] = None
    return True


def _prepare_external_kv_mutation():
    """Flush authoritative decode mirrors to raw KV storage before external
    vLLM mutations (e.g. prefix-cache block copies or block zeroing)."""
    if not _MIRRORS:
        return False
    had_mirrors = False
    for key, entry in list(_MIRRORS.items()):
        raw = _mirror_raw(entry)
        if raw is None:
            _evict_mirror_if_current(key, entry)
            continue
        had_mirrors = True
        if not entry[2]:
            _flush_mirror_to_raw(raw)
    return had_mirrors


def _finish_external_kv_mutation():
    """Mark mirrors stale and invalidate decode captures after an external KV
    cache mutation."""
    global _EXTERNAL_KV_EPOCH
    if not _MIRRORS:
        return
    for key, entry in list(_MIRRORS.items()):
        if _mirror_raw(entry) is None:
            _evict_mirror_if_current(key, entry)
            continue
        entry[2] = True
    _EXTERNAL_KV_EPOCH += 1


def _collect_cache_ids(obj, out, root_out=None):
    if obj is None:
        return
    if isinstance(obj, jt.Var):
        out.add(id(obj))
        if root_out is not None:
            root_out.add(id(_kv_pool_root(obj)))
        return
    if isinstance(obj, dict):
        for val in obj.values():
            _collect_cache_ids(val, out, root_out)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_cache_ids(item, out, root_out)
        return
    kv = getattr(obj, "kv_cache", None)
    if kv is not None:
        _collect_cache_ids(kv, out, root_out)


def release_runtime_caches(model=None, kv_caches=None, *,
                           clear_all_mirrors=False, synced=False):
    """Release adapter-owned mirrors, pending writes, physical views, and
    explicit replay captures associated with a runner or cleared layers."""
    if isinstance(model, _ReplayModel):
        has_captures = bool(
            object.__getattribute__(model, "_replay") is not None
            or object.__getattribute__(model, "_replays")
            or object.__getattribute__(model, "_prefill_steps")
        )
        if has_captures and not synced and hasattr(jt, "sync_all"):
            jt.sync_all(True)
        model._drop_all()

    target_ids = set()
    target_root_ids = set()
    _collect_cache_ids(kv_caches, target_ids, target_root_ids)

    removed_mirror_ids = set()
    for key, entry in list(_MIRRORS.items()):
        raw = _mirror_raw(entry)
        if clear_all_mirrors or raw is None or key in target_ids:
            if _evict_mirror_if_current(key, entry) and entry[1] is not None:
                removed_mirror_ids.add(id(entry[1]))

    for key, entry in list(_MIRROR_BUDGET_DECISIONS.items()):
        owner = entry[0]() if isinstance(entry[0], weakref.ref) else entry[0]
        if clear_all_mirrors or owner is None or key in target_ids or key in target_root_ids:
            if _MIRROR_BUDGET_DECISIONS.get(key) is entry:
                _MIRROR_BUDGET_DECISIONS.pop(key, None)

    removed_phys_ids = set()
    for key, pair in list(_PHYS_CACHES.items()):
        ref = pair[0]
        if clear_all_mirrors or ref() is None or key in target_ids:
            if _PHYS_CACHES.get(key) is pair:
                if pair[1] is not None:
                    removed_phys_ids.add(id(pair[1]))
                _PHYS_CACHES.pop(key, None)

    pending = _PENDING[0]
    if pending is not None:
        released_ids = target_ids | removed_mirror_ids | removed_phys_ids
        pending_matches = (
            clear_all_mirrors
            or id(pending[0]) in released_ids
            or (len(pending) >= 5 and id(pending[4]) in released_ids)
            or (len(pending) == 2 and id(pending[1]) in released_ids)
        )
        if pending_matches:
            _PENDING[0] = None

    if clear_all_mirrors:
        _LAST_MIRROR[0] = None


def _mirror_entry_of(mirror):
    """The registry entry whose mirror is this tensor."""
    hit = _LAST_MIRROR[0]
    if hit is not None and hit[0] is mirror:
        return hit[1]
    for entry in _MIRRORS.values():
        if entry[1] is mirror:
            return entry
    return None


def patch_triton_attention_impl(module):
    """Route the Triton backend's attention steps through Jittor operations.

    Enabled by default (``JITTOR_VLLM_JITTOR_DECODE_ATTENTION=0`` disables it).
    vLLM keeps attention metadata in a context object rather than in module call
    arguments, so implicit automatic graph replay must be off during execution:
    ``GPUModelRunner.execute_model`` scopes ``auto_graph_replay=0`` around each
    step, and ``forward``/``do_kv_cache_update`` also decline at runtime if
    called directly with ``jt.flags.auto_graph_replay`` enabled.
    """

    if os.environ.get("JITTOR_VLLM_JITTOR_DECODE_ATTENTION", "1") == "0":
        return False
    backend_cls = getattr(module, "TritonAttentionBackend", None)
    if backend_cls is not None and _acl_active(jt) and not getattr(backend_cls, "_jittor_acl_bsize_patched", False):
        # CANN 8.5.0 IncreFlashAttention enforces blockSize <= 512 (multiples of 16).
        # Default to multiples of 128 (>= 128) on ACL unless user/model constraints need smaller blocks.
        @staticmethod
        def _acl_supported_kernel_block_sizes():
            if os.environ.get("JITTOR_VLLM_ACL_DEFAULT_BS128", "1") == "0":
                return [16, 32, 64, 128, 256, 512]
            try:
                from vllm.config.vllm import get_current_vllm_config
                vcfg = get_current_vllm_config()
                cc = getattr(vcfg, "cache_config", None)
                mc = getattr(vcfg, "model_config", None)
                if cc is not None and cc.block_size:
                    bs = int(cc.block_size)
                    if bs % 128 != 0 and (getattr(cc, "user_specified_block_size", False) or bs > 128):
                        return [16, 32, 64, 128, 256, 512]
                if mc is not None:
                    max_len = int(getattr(mc, "max_model_len", 0) or 0)
                    if 0 < max_len < 128:
                        return [16, 32, 64, 128, 256, 512]
                    sw = None
                    get_sw = getattr(mc, "get_sliding_window", None)
                    if callable(get_sw):
                        try:
                            sw = get_sw()
                        except TypeError:
                            try:
                                sw = get_sw(mc)
                            except Exception:
                                sw = None
                        except Exception:
                            sw = None
                    if sw is None:
                        sw = getattr(mc, "sliding_window", None)
                    if sw is None:
                        sw = getattr(getattr(mc, "hf_text_config", None), "sliding_window", None)
                    if isinstance(sw, int) and sw > 0 and sw % 128 != 0:
                        return [16, 32, 64, 128, 256, 512]
            except Exception:
                pass
            return [128, 256, 512]

        set_attr(backend_cls, "get_supported_kernel_block_sizes", _acl_supported_kernel_block_sizes)
        set_attr(backend_cls, "_jittor_acl_bsize_patched", True)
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
    prefill_meta_cache = {}

    def _invariants_for(attn_metadata, block_size, sliding_window_left=None):
        import sys as _sys
        fc_mod = _sys.modules.get("vllm.forward_context")
        ctx_meta = None
        if fc_mod is not None:
            try:
                ctx_meta = fc_mod.get_forward_context().attn_metadata
            except Exception:
                ctx_meta = None
        seq_lens = attn_metadata.seq_lens
        block_table = attn_metadata.block_table
        max_seq_len = getattr(attn_metadata, "max_seq_len", None)
        if ctx_meta is not None:
            key = (id(ctx_meta), id(seq_lens), id(block_table), int(block_size), max_seq_len, sliding_window_left)
            entry = step_invariants.get(key)
            if (entry is not None and entry[0] is ctx_meta
                    and entry[1] is seq_lens and entry[2] is block_table):
                return entry[3]
            computed = _decode_invariants(
                seq_lens, block_table, block_size, max_seq_len=max_seq_len,
                sliding_window_left=sliding_window_left)
            step_invariants[key] = (ctx_meta, seq_lens, block_table, computed)
        else:
            key = (id(attn_metadata), int(block_size), sliding_window_left)
            entry = step_invariants.get(key)
            if entry is not None and entry[0] is attn_metadata:
                return entry[1]
            computed = _decode_invariants(
                seq_lens, block_table, block_size, max_seq_len=max_seq_len,
                sliding_window_left=sliding_window_left)
            step_invariants[key] = (attn_metadata, computed)
        if len(step_invariants) > 4:
            step_invariants.pop(next(iter(step_invariants)), None)
        return computed

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        if _acl_active(jt) and _auto_graph_replay_active():
            with jt.flag_scope(auto_graph_replay=0):
                return forward(self, layer, query, key, value, kv_cache, attn_metadata,
                               output, output_scale, output_block_scale)
        raw_kv_cache = kv_cache
        eligible = (
            (_cuda_attn_runtime_active() or _acl_active(jt))
            and attn_metadata is not None
            and _plain_causal_decoder_eligible(
                self, attn_metadata, output_scale, output_block_scale)
        )
        mirror_entry = _mirror_lookup(raw_kv_cache)
        mirror_var = mirror_entry[1] if mirror_entry is not None else None

        pending = _PENDING[0]
        deferred = None
        direct_phys = None
        direct_bshd = False
        copied_mirror_update = False
        if (pending is not None and len(pending) == 6
                and pending[0] is raw_kv_cache):
            _PENDING[0] = None
            deferred = pending[1:4]
            direct_phys = pending[4]
            direct_bshd = pending[5]
        elif pending is not None:
            if _decode_mirror_admitted(raw_kv_cache) and _is_decode_step() and eligible:
                kv_cache = _mirror_ready(kv_cache)
                mirror_entry = _mirror_lookup(raw_kv_cache)
                mirror_var = mirror_entry[1] if mirror_entry is not None else None
            if (pending[0] is kv_cache or pending[0] is raw_kv_cache
                    or (mirror_var is not None and pending[0] is mirror_var)):
                _PENDING[0] = None
                if len(pending) == 5:
                    deferred = pending[1:4]
                    if eligible:
                        kv_cache = pending[4]
                else:
                    copied_mirror_update = True
                    if mirror_entry is not None:
                        mirror_entry[1] = pending[1]
                        mirror_var = pending[1]
                    if eligible:
                        kv_cache = pending[1]
        elif _decode_mirror_admitted(raw_kv_cache) and _is_decode_step() and eligible:
            kv_cache = _mirror_ready(kv_cache)
            mirror_entry = _mirror_lookup(raw_kv_cache)
            mirror_var = mirror_entry[1] if mirror_entry is not None else None

        def _sync_mirror_to_raw():
            if mirror_entry is not None and (not mirror_entry[2] or copied_mirror_update):
                raw_kv_cache.copy_(mirror_entry[1])
                jt.sync([raw_kv_cache])
                mirror_entry[2] = True

        def _flush_deferred(to_raw=False):
            nonlocal deferred
            if deferred is None:
                return
            d_key, d_val, d_slot = deferred
            deferred = None
            if direct_phys is not None:
                if _scatter_kv_direct(
                        d_key, d_val, direct_phys, d_slot, direct_bshd,
                        int(raw_kv_cache.shape[2]), int(raw_kv_cache.shape[1])):
                    return
                if _scatter_kv_cuda_safe(d_key, d_val, raw_kv_cache, d_slot):
                    return
                original_update(self, layer, d_key, d_val, raw_kv_cache, d_slot)
                return
            if to_raw or not eligible:
                _sync_mirror_to_raw()
                original_update(self, layer, d_key, d_val, raw_kv_cache, d_slot)
                if mirror_entry is not None:
                    mirror_entry[2] = True
                return
            original_update(self, layer, d_key, d_val, kv_cache, d_slot)

        def _publish_attention_output(attended, tokens, *,
                                      require_contiguous=False):
            same_shape = tuple(attended.shape) == tuple(output.shape)
            if os.environ.get("JITTOR_VLLM_OUT_SWAP", "1") != "0" and same_shape:
                if require_contiguous and not attended._storage_is_contiguous():
                    attended = attended.contiguous()
                output.swap(attended)
                return output
            reshaped = (
                attended
                if same_shape
                else attended.reshape((tokens,) + tuple(output.shape[1:]))
            )
            if (os.environ.get("JITTOR_VLLM_OUT_ASSIGN", "1") != "0"
                    and int(output.shape[0]) == tokens):
                output.assign(reshaped)
            else:
                output[:tokens] = reshaped
            return output

        if eligible:
            if _decode_shapes(attn_metadata, query, kv_cache):
                tokens = attn_metadata.num_actual_tokens
                attended = None
                if deferred is not None and direct_phys is not None:
                    attended = _attn_update_inplace(
                        query[:tokens], deferred[0], deferred[1],
                        direct_phys, attn_metadata.block_table,
                        attn_metadata.seq_lens, deferred[2], self.scale,
                        is_bshd=direct_bshd)
                    if attended is None:
                        _flush_deferred()
                elif deferred is not None:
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
                if attended is None and not _acl_active(jt):
                    bshd_phys = (
                        direct_phys
                        if (direct_phys is not None and direct_bshd)
                        else None
                    )
                    if bshd_phys is None and not _tensor_is_contiguous(kv_cache):
                        _pi = _kv_cache_physical(raw_kv_cache)
                        if _pi is not None and _pi[1]:
                            bshd_phys = _pi[0]
                    if bshd_phys is not None:
                        attended = _decode_attention_fused(
                            query[:tokens], bshd_phys, attn_metadata.seq_lens,
                            attn_metadata.block_table, self.scale, is_bshd=True)
                    if attended is None and not _tensor_is_contiguous(kv_cache):
                        # Non-contiguous cache without a contiguous mirror or
                        # zero-copy BSHD fused kernel: let upstream
                        # unified_attention read it directly instead of
                        # triggering a full-cache contiguous copy in jt.code.
                        _sync_mirror_to_raw()
                        _flush_deferred(to_raw=True)
                        return original(self, layer, query, key, value,
                                        raw_kv_cache, attn_metadata, output,
                                        output_scale, output_block_scale)
                if attended is None:
                    attended = _decode_attention_fused(
                        query[:tokens], kv_cache, attn_metadata.seq_lens,
                        attn_metadata.block_table, self.scale)
                if attended is None and _acl_active(jt):
                    sw_left = _sliding_window_left(self)
                    attended = _acl_decode_attention(
                        query[:tokens], kv_cache, attn_metadata.seq_lens,
                        attn_metadata.block_table, self.scale,
                        invariants=_invariants_for(
                            attn_metadata, int(kv_cache.shape[2]),
                            sliding_window_left=sw_left),
                        attn_metadata=attn_metadata)
                if attended is None and _acl_active(jt) and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
                    attended = _acl_5d_reference_decode(
                        query[:tokens], kv_cache, attn_metadata.seq_lens,
                        attn_metadata.block_table, self.scale,
                        sliding_window_left=_sliding_window_left(self))
                if attended is None:
                    attended = _decode_attention(
                        query[:tokens], kv_cache, attn_metadata.seq_lens,
                        attn_metadata.block_table, self.scale,
                        invariants=_invariants_for(
                            attn_metadata, int(kv_cache.shape[2]),
                            sliding_window_left=_sliding_window_left(self)))
                return _publish_attention_output(attended, tokens)
            if (_acl_active(jt)
                    and kv_cache is not None and hasattr(kv_cache, "ndim")
                    and (kv_cache.ndim == 4
                         or (kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2))
                    and not getattr(attn_metadata, "use_cascade", False)
                    and getattr(attn_metadata, "max_query_len", 0) > 1):
                tokens = int(attn_metadata.num_actual_tokens)
                sw_left = _sliding_window_left(self)
                attended = _acl_prefill_attention(
                    query, key, value, kv_cache, attn_metadata, self.scale,
                    prefill_meta_cache, sliding_window_left=sw_left)
                if attended is None and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
                    attended = _acl_5d_reference_prefill(
                        query, kv_cache, attn_metadata, self.scale,
                        sliding_window_left=sw_left)
                if attended is not None:
                    return _publish_attention_output(
                        attended, tokens, require_contiguous=True)
            if not _acl_active(jt):
                _flush_deferred()
                attended = _prefill_cudnn_sdpa(
                    query, key, value, attn_metadata, self.scale)
                if attended is not None:
                    tokens = int(attn_metadata.num_actual_tokens)
                    return _publish_attention_output(attended, tokens)
                if _prefill_shapes(attn_metadata, query, kv_cache):
                    tokens = int(attn_metadata.num_actual_tokens)
                    attended = _prefill_attention(
                        query[:tokens], kv_cache, attn_metadata.block_table,
                        attn_metadata.seq_lens, attn_metadata.query_start_loc,
                        self.scale)
                    if attended is not None:
                        return _publish_attention_output(attended, tokens)
        if (not _acl_active(jt)
                and _PURE_NEW_PREFILL_STEP
                and getattr(getattr(jt, "flags", None), "keep_graph", 0) == 2):
            raise _UncapturablePrefillError(
                "CUDA prefill capture fell through to external attention kernel"
            )
        _sync_mirror_to_raw()
        _flush_deferred(to_raw=True)
        return original(self, layer, query, key, value,
                        raw_kv_cache,
                        attn_metadata, output, output_scale,
                        output_block_scale)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if _acl_active(jt) and _auto_graph_replay_active():
            with jt.flag_scope(auto_graph_replay=0):
                return do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping)
        """The same write, with the slot mapping left on the device.

        A padded or per-token-head-quantised write keeps vLLM's kernel: the
        first needs negative slots dropped, the second a different dtype
        layout, and neither is on the decode path this module replaces.
        """
        has_tensors = (
            kv_cache is not None and key is not None and value is not None and slot_mapping is not None
            and hasattr(kv_cache, "ndim") and hasattr(key, "shape") and hasattr(slot_mapping, "numel")
        )
        plain = (
            (_cuda_attn_runtime_active() or _acl_active(jt))
            and has_tensors
            and getattr(self, "attn_type", None) is not None
            and _plain_causal_decoder_eligible(self, allow_sliding_window=_acl_active(jt))
            and int(key.shape[0]) == int(slot_mapping.numel())
            and (
                (kv_cache.ndim == 4
                 and int(kv_cache.shape[-1]) == 2 * int(key.shape[-1]))
                or (_acl_active(jt) and kv_cache.ndim == 5
                    and int(kv_cache.shape[0]) == 2
                    and int(kv_cache.shape[-1]) == int(key.shape[-1]))
            )
            and not getattr(self, "_is_per_token_head_quant", False)
        )
        if plain:
            phys_info = _kv_cache_physical(kv_cache)
            if phys_info is not None:
                phys_cache, is_bshd = phys_info
                if _is_decode_step():
                    dtype_name = str(key.dtype).split(".")[-1]
                    if (os.environ.get("JITTOR_VLLM_INPLACE_UPDATE", "1") != "0"
                            and (not is_bshd
                                 or (dtype_name == "bfloat16"
                                     and int(key.shape[-1]) == 128
                                     and os.environ.get("JITTOR_VLLM_GQA_DECODE_VEC", "1") != "0"))):
                        _PENDING[0] = [kv_cache, key, value, slot_mapping,
                                       phys_cache, is_bshd]
                        return
                    if not _decode_mirror_admitted(kv_cache):
                        if _scatter_kv_direct(
                                key, value, phys_cache, slot_mapping, is_bshd,
                                int(kv_cache.shape[2]), int(kv_cache.shape[1])):
                            return
                elif _scatter_kv_direct(
                        key, value, phys_cache, slot_mapping, is_bshd,
                        int(kv_cache.shape[2]), int(kv_cache.shape[1])):
                    return
            if _decode_mirror_admitted(kv_cache):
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
                    _flush_mirror_to_raw(kv_cache)
                    entry = _mirror_lookup(kv_cache)
                    if entry is not None:
                        entry[2] = True
            if not _scatter_kv_cuda_safe(key, value, kv_cache, slot_mapping):
                if not _acl_active(jt) and (
                        jt.flags.keep_graph == 2
                        or not _tensor_is_contiguous(kv_cache)):
                    return original_update(self, layer, key, value, kv_cache,
                                           slot_mapping)
                _scatter_kv(key, value, kv_cache, slot_mapping)
            return
        _flush_mirror_to_raw(kv_cache)
        entry = _mirror_lookup(kv_cache)
        if entry is not None:
            entry[2] = True
        return original_update(self, layer, key, value, kv_cache,
                               slot_mapping)

    builder = getattr(module, "TritonAttentionMetadataBuilder", None)
    if builder is not None and not getattr(builder, "_jittor_acl_meta_patched", False):
        orig_build = builder.build
        def _acl_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            meta = orig_build(self, common_prefix_len, common_attn_metadata, fast_build=fast_build)
            if _acl_active(jt) and meta is not None:
                try:
                    n_req = int(common_attn_metadata.num_reqs)
                    n_tok = int(common_attn_metadata.num_actual_tokens)
                    # Per vLLM CommonAttentionMetadata contract: seq_lens_cpu_upper_bound
                    # is exact for prefill rows and for ALL rows outside async spec decode;
                    # only optimistic for decode rows under async_scheduling + speculative_config.
                    _vc = getattr(self, "vllm_config", None)
                    _sched = getattr(_vc, "scheduler_config", None) if _vc is not None else None
                    _is_async_spec = (
                        _vc is None
                        or (bool(getattr(_sched, "async_scheduling", False))
                            and getattr(_vc, "speculative_config", None) is not None)
                    )
                    sl_exact = getattr(common_attn_metadata, "_seq_lens_cpu", None)
                    if sl_exact is not None and not getattr(sl_exact, "is_cuda", False):
                        sl_t = tuple(int(v) for v in host_numpy(sl_exact[:n_req]).reshape(-1).tolist())
                        if len(sl_t) == n_req and all(v > 0 for v in sl_t):
                            meta._jittor_acl_seq_lens_exact = sl_t
                            meta._jittor_acl_seq_lens_upper = sl_t
                    if not hasattr(meta, "_jittor_acl_seq_lens_upper"):
                        sl_ub = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
                        if sl_ub is not None and not getattr(sl_ub, "is_cuda", False):
                            sl_t = tuple(int(v) for v in host_numpy(sl_ub[:n_req]).reshape(-1).tolist())
                            if len(sl_t) == n_req and all(v > 0 for v in sl_t):
                                meta._jittor_acl_seq_lens_upper = sl_t
                                if not _is_async_spec:
                                    meta._jittor_acl_seq_lens_exact = sl_t
                    qs_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
                    if qs_cpu is not None and not getattr(qs_cpu, "is_cuda", False):
                        qs_t = tuple(int(v) for v in host_numpy(qs_cpu[:n_req + 1]).reshape(-1).tolist())
                        if (len(qs_t) == n_req + 1 and qs_t[0] == 0 and qs_t[-1] == n_tok
                                and all(qs_t[i + 1] > qs_t[i] for i in range(n_req))):
                            meta._jittor_acl_query_start_loc_cpu = qs_t
                except Exception:
                    pass
            return meta
        set_attr(builder, "build", _acl_build)
        set_attr(builder, "_jittor_acl_meta_patched", True)

    set_attr(impl, "forward", forward)
    set_attr(impl, "do_kv_cache_update", do_kv_cache_update)
    _install_worker_kv_utils_patch()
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


_WORKER_KV_UTILS_PATCHED = "_jittor_kv_mirror_coherence"


def _wrap_copy_kv_cache_blocks(original):
    if getattr(original, _WORKER_KV_UTILS_PATCHED, False):
        return original

    def copy_kv_cache_blocks_inplace(kv_caches, num_blocks,
                                     kv_cache_block_copies, *args, **kwargs):
        if not kv_cache_block_copies:
            return original(kv_caches, num_blocks, kv_cache_block_copies,
                            *args, **kwargs)
        _prepare_external_kv_mutation()
        try:
            return original(kv_caches, num_blocks, kv_cache_block_copies,
                            *args, **kwargs)
        finally:
            _finish_external_kv_mutation()

    setattr(copy_kv_cache_blocks_inplace, _WORKER_KV_UTILS_PATCHED, True)
    return copy_kv_cache_blocks_inplace


def _wrap_clear_layer_kv_caches(original):
    if getattr(original, _WORKER_KV_UTILS_PATCHED, False):
        return original

    def clear_layer_kv_caches(layers, *args, **kwargs):
        layer_list = list(layers)
        caches = []
        for layer in layer_list:
            kv = getattr(layer, "kv_cache", None)
            if kv is not None:
                caches.append(kv)
        try:
            return original(layer_list, *args, **kwargs)
        finally:
            if caches:
                release_runtime_caches(kv_caches=caches)

    setattr(clear_layer_kv_caches, _WORKER_KV_UTILS_PATCHED, True)
    return clear_layer_kv_caches


def patch_worker_kv_utils(module):
    """Keep FP32 KV mirrors coherent with upstream block-copy/zeroing helpers
    and release mirror entries when layers detach their KV caches."""
    changed = False
    copy_fn = getattr(module, "copy_kv_cache_blocks_inplace", None)
    if callable(copy_fn) and not getattr(copy_fn, _WORKER_KV_UTILS_PATCHED, False):
        set_attr(module, "copy_kv_cache_blocks_inplace",
                 _wrap_copy_kv_cache_blocks(copy_fn))
        changed = True
    clear_fn = getattr(module, "clear_layer_kv_caches", None)
    if callable(clear_fn) and not getattr(clear_fn, _WORKER_KV_UTILS_PATCHED, False):
        set_attr(module, "clear_layer_kv_caches",
                 _wrap_clear_layer_kv_caches(clear_fn))
        changed = True
    zeroer_cls = getattr(module, "KVBlockZeroer", None)
    zero_fn = getattr(zeroer_cls, "zero_block_ids", None) if zeroer_cls is not None else None
    if callable(zero_fn) and not getattr(zero_fn, _WORKER_KV_UTILS_PATCHED, False):
        def zero_block_ids(self, block_ids, *args, **kwargs):
            if not block_ids:
                return zero_fn(self, block_ids, *args, **kwargs)
            _prepare_external_kv_mutation()
            try:
                return zero_fn(self, block_ids, *args, **kwargs)
            finally:
                _finish_external_kv_mutation()

        setattr(zero_block_ids, _WORKER_KV_UTILS_PATCHED, True)
        set_attr(zeroer_cls, "zero_block_ids", zero_block_ids)
        changed = True
    return changed


def _patch_model_runner_kv_helpers(module):
    changed = False
    copy_fn = getattr(module, "copy_kv_cache_blocks_inplace", None)
    if callable(copy_fn) and not getattr(copy_fn, _WORKER_KV_UTILS_PATCHED, False):
        set_attr(module, "copy_kv_cache_blocks_inplace",
                 _wrap_copy_kv_cache_blocks(copy_fn))
        changed = True
    clear_fn = getattr(module, "clear_layer_kv_caches", None)
    if callable(clear_fn) and not getattr(clear_fn, _WORKER_KV_UTILS_PATCHED, False):
        set_attr(module, "clear_layer_kv_caches",
                 _wrap_clear_layer_kv_caches(clear_fn))
        changed = True
    return changed


def _install_worker_kv_utils_patch():
    import sys
    utils_mod = sys.modules.get("vllm.v1.worker.utils")
    if utils_mod is None:
        return False
    return patch_worker_kv_utils(utils_mod)


def _flush_kv_layer_mirror(kv_layer):
    """Flush a single layer's decode mirror into its raw KV tensor when clean."""
    if kv_layer is None or not _MIRRORS:
        return
    entry = _MIRRORS.get(id(kv_layer))
    if entry is None:
        root = _kv_pool_root(kv_layer)
        for key, candidate in list(_MIRRORS.items()):
            raw = _mirror_raw(candidate)
            if raw is None:
                _evict_mirror_if_current(key, candidate)
                continue
            if raw is kv_layer or _kv_pool_root(raw) is root:
                entry = candidate
                break
    if entry is not None:
        raw = _mirror_raw(entry)
        if raw is not None and not entry[2]:
            _flush_mirror_to_raw(raw)


def _sync_forward_kv_caches(forward_context):
    """Submit pending lazy writes on raw KV tensors updated by a KV connector."""
    layers = getattr(forward_context, "no_compile_layers", None)
    if not isinstance(layers, dict):
        return
    var_cls = getattr(jt, "Var", None)
    sync_fn = getattr(jt, "sync", None)
    if var_cls is None or not callable(sync_fn):
        return
    pending = []
    seen = set()
    for layer in layers.values():
        kv = getattr(layer, "kv_cache", None)
        if (isinstance(kv, var_cls) and id(kv) not in seen
                and not bool(getattr(kv, "is_finished", True))):
            seen.add(id(kv))
            pending.append(kv)
    if pending:
        sync_fn(pending, False)


_KV_CONN_UNSET = object()


def _restore_kv_connectors(wrapped):
    """Undo adapter hooks installed on live worker KVConnector instances."""
    for ref, use_dict, records in reversed(wrapped):
        connector = ref()
        if connector is None:
            continue
        for name, old, new_val in reversed(records):
            cur = (vars(connector).get(name, _KV_CONN_UNSET) if use_dict
                   else getattr(connector, name, _KV_CONN_UNSET))
            if cur is not new_val:
                continue
            if old is _KV_CONN_UNSET:
                try:
                    delattr(connector, name)
                except AttributeError:
                    pass
            else:
                setattr(connector, name, old)
    wrapped.clear()


def _wrap_kv_connector_instance(connector, active=None, wrapped=None):
    if connector is None or getattr(connector, _WORKER_KV_UTILS_PATCHED, False):
        return connector
    use_dict = hasattr(connector, "__dict__")
    records = []

    def _record_set(name, value):
        old = (vars(connector).get(name, _KV_CONN_UNSET) if use_dict
               else getattr(connector, name, _KV_CONN_UNSET))
        setattr(connector, name, value)
        records.append((name, old, value))

    orig_start_load = getattr(connector, "start_load_kv", None)
    if callable(orig_start_load):
        def start_load_kv(*args, **kwargs):
            if active is not None and not active[0]:
                return orig_start_load(*args, **kwargs)
            fc = kwargs.get("forward_context", args[0] if args else None)
            _prepare_external_kv_mutation()
            try:
                return orig_start_load(*args, **kwargs)
            finally:
                _sync_forward_kv_caches(fc)
                _finish_external_kv_mutation()

        _record_set("start_load_kv", start_load_kv)
    orig_save_layer = getattr(connector, "save_kv_layer", None)
    if callable(orig_save_layer):
        def save_kv_layer(*args, **kwargs):
            if active is not None and not active[0]:
                return orig_save_layer(*args, **kwargs)
            kv_layer = kwargs.get("kv_layer", args[1] if len(args) > 1 else None)
            _flush_kv_layer_mirror(kv_layer)
            return orig_save_layer(*args, **kwargs)

        _record_set("save_kv_layer", save_kv_layer)
    _record_set(_WORKER_KV_UTILS_PATCHED, True)
    if wrapped is not None and records:
        try:
            ref = weakref.ref(connector)
        except TypeError:
            ref = None
        if ref is not None:
            wrapped[:] = [entry for entry in wrapped if entry[0]() is not None]
            wrapped.append((ref, use_dict, records))
    return connector


def patch_kv_connector_factory(module):
    """Keep KV decode mirrors and lazy raw KV writes coherent across KV connectors."""
    factory = getattr(module, "KVConnectorFactory", None)
    if factory is None:
        return False
    orig_desc = factory.__dict__.get("create_connector")
    orig_fn = getattr(factory, "create_connector", None)
    if not callable(orig_fn) or getattr(orig_fn, _WORKER_KV_UTILS_PATCHED, False):
        return False

    active = [True]
    wrapped = []

    def create_connector(cls, *args, **kwargs):
        if isinstance(orig_desc, classmethod):
            connector = orig_desc.__func__(cls, *args, **kwargs)
        else:
            connector = orig_fn(*args, **kwargs)
        if not active[0]:
            return connector
        role = kwargs.get("role", args[1] if len(args) > 1 else None)
        role_name = getattr(role, "name", str(role)).upper() if role is not None else ""
        if role_name != "SCHEDULER":
            _wrap_kv_connector_instance(connector, active=active, wrapped=wrapped)
        return connector

    setattr(create_connector, _WORKER_KV_UTILS_PATCHED, True)
    tx = active_transaction()
    if tx is not None:
        def _undo_wrapped():
            active[0] = False
            _restore_kv_connectors(wrapped)
        tx.record_undo(_undo_wrapped)
    set_attr(factory, "create_connector", classmethod(create_connector))
    return True


PATCHES = {
    "vllm.v1.attention.ops.triton_unified_attention": patch_segment_reduction,
    "vllm.v1.attention.backends.triton_attn": patch_triton_attention_impl,
    "vllm.v1.worker.utils": patch_worker_kv_utils,
    "vllm.distributed.kv_transfer.kv_connector.factory": patch_kv_connector_factory,
}


_METADATA_FIELDS = ("seq_lens", "block_table", "slot_mapping", "query_start_loc")


def _is_gdn_decode_meta(m):
    return (
        getattr(m, "non_spec_state_indices_tensor", None) is not None
        and getattr(m, "num_prefills", None) == 0
        and int(getattr(m, "num_spec_decodes", 0) or 0) == 0
        and int(getattr(m, "num_decodes", 0) or 0) > 0
        and int(getattr(m, "num_decode_tokens", 0) or 0) == int(getattr(m, "num_decodes", 0) or 0)
        and not hasattr(m, "block_table")
    )


def _is_ple_short_conv_decode_meta(m):
    return (
        getattr(m, "state_indices_tensor", None) is not None
        and getattr(m, "num_prefills", None) == 0
        and int(getattr(m, "num_spec_decodes", 0) or 0) == 0
        and int(getattr(m, "num_decodes", 0) or 0) > 0
        and not hasattr(m, "block_table")
    )


def _is_qsa_side_meta(m):
    return (
        getattr(m, "token_to_req", None) is not None
        and getattr(m, "logical_positions", None) is not None
    )


def _is_qsa_side_decode_meta(m):
    if not _is_qsa_side_meta(m):
        return False
    mql = getattr(m, "max_query_len", None)
    if mql is not None and int(mql) != 1:
        return False
    npf = getattr(m, "num_prefills", None)
    if npf is not None and int(npf) != 0:
        return False
    return True


_QSA_SIDE_FIELDS = (
    "block_table",
    "slot_mapping",
    "seq_lens",
    "query_start_loc",
    "token_to_req",
    "logical_positions",
    "k_work_metadata",
)
_PLE_SC_FIELDS = (
    "state_indices_tensor",
    "query_start_loc",
    "non_spec_query_start_loc",
    "has_initial_states_d",
)
_GDN_REPLAY_FIELDS = (
    "non_spec_state_indices_tensor",
    "non_spec_query_start_loc",
    "prefill_state_indices",
    "prefill_query_start_loc",
    "prefill_has_initial_state",
    "has_initial_state",
)


_ACL_PAD_FIELD_ROLES = {
    "seq_lens": "one",
    "block_table": "zero",
    "slot_mapping": "neg1",
    "query_start_loc": "qsl",
    "non_spec_query_start_loc": "qsl",
    "prefill_query_start_loc": "const",
    "non_spec_state_indices_tensor": "neg1",
    "state_indices_tensor": "neg1",
    "has_initial_states_d": "false",
    "has_initial_state": "false",
    "token_to_req": "arange",
    "logical_positions": "zero",
    "k_work_metadata": "neg1",
}


def _metadata_tensors_with_roles(metadata):
    if isinstance(metadata, dict):
        groups = [metadata]
    elif isinstance(metadata, list):
        groups = [g for g in metadata if isinstance(g, dict)]
    else:
        return [], []
    found, roles, seen = [], [], set()
    uniq_meta = []
    seen_meta = set()
    for group in groups:
        for m in group.values():
            mid = id(m)
            if mid not in seen_meta:
                seen_meta.add(mid)
                uniq_meta.append(m)
    # Canonical order: Main Full-Attn fields first (4 tensors), then GDN/PLE/QSA-side tensors.
    # Skip 0-element vars (e.g. empty k_work_metadata (0, 2)): they carry no runtime data and
    # would otherwise block Jittor C++ fast replay (ready_on_device requires size > 0).
    for m in uniq_meta:
        if hasattr(m, "block_table") and not _is_qsa_side_meta(m):
            for name in _METADATA_FIELDS:
                v = getattr(m, name, None)
                if isinstance(v, jt.Var) and int(v.numel()) > 0 and id(v) not in seen:
                    seen.add(id(v))
                    found.append(v)
                    roles.append(_ACL_PAD_FIELD_ROLES.get(name, "unknown"))
    for m in uniq_meta:
        if getattr(m, "non_spec_state_indices_tensor", None) is not None:
            # GDN prefill metadata is dynamic too.  Capturing only the pure
            # decode fields leaves a replay pinned to the first request's
            # state slots and query boundaries.
            for gname in _GDN_REPLAY_FIELDS:
                v = getattr(m, gname, None)
                if isinstance(v, jt.Var) and int(v.numel()) > 0 and id(v) not in seen:
                    seen.add(id(v))
                    found.append(v)
                    roles.append(_ACL_PAD_FIELD_ROLES.get(gname, "unknown"))
        elif _is_ple_short_conv_decode_meta(m):
            for name in _PLE_SC_FIELDS:
                v = getattr(m, name, None)
                if isinstance(v, jt.Var) and int(v.numel()) > 0 and id(v) not in seen:
                    seen.add(id(v))
                    found.append(v)
                    roles.append(_ACL_PAD_FIELD_ROLES.get(name, "unknown"))
        elif _is_qsa_side_decode_meta(m):
            for name in _QSA_SIDE_FIELDS:
                v = getattr(m, name, None)
                if isinstance(v, jt.Var) and int(v.numel()) > 0 and id(v) not in seen:
                    seen.add(id(v))
                    found.append(v)
                    roles.append(_ACL_PAD_FIELD_ROLES.get(name, "unknown"))
    return found, roles


def _metadata_tensors(metadata):
    return _metadata_tensors_with_roles(metadata)[0]


_ACL_PAD_TAIL_CACHE = {}


def _acl_get_pad_const(kind: str, shape: tuple[int, ...], dtype_str: str, slot_id: int = 0):
    dev_id = int(getattr(getattr(jt, "flags", None), "cuda_device", 0) or 0)
    ck = (dev_id, kind, shape, dtype_str, slot_id)
    v = _ACL_PAD_TAIL_CACHE.get(ck)
    if v is not None:
        return v
    if kind == "qsl":
        v = jt.arange(0, shape[0], dtype=dtype_str)
    elif kind == "arange":
        v = jt.arange(0, shape[0], dtype=dtype_str)
    elif kind == "zero":
        v = jt.zeros(shape, dtype=dtype_str)
    elif kind == "one":
        v = jt.ones(shape, dtype=dtype_str)
    elif kind == "neg1":
        v = jt.full(shape, -1, dtype=dtype_str)
    elif kind == "false":
        v = jt.zeros(shape, dtype="bool")
    else:
        return None
    jt.sync([v], False)
    if len(_ACL_PAD_TAIL_CACHE) > 512:
        _ACL_PAD_TAIL_CACHE.clear()
    _ACL_PAD_TAIL_CACHE[ck] = v
    return v


_DEFAULT_ACL_DECODE_BATCH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def _acl_decode_batch_bucket(b: int) -> int:
    """Map an ACL decode batch size to its canonical capture bucket."""
    b = int(b)
    if b <= 1:
        return max(1, b)
    env = os.environ.get("JITTOR_VLLM_ACL_DECODE_BATCH_BUCKETS", "").strip()
    if env == "0" or env.lower() == "off":
        return b
    if env:
        buckets = tuple(sorted(int(x) for x in env.split(",") if x.strip() and int(x) > 0))
    else:
        buckets = _DEFAULT_ACL_DECODE_BATCH_BUCKETS
    for cand in buckets:
        if b <= cand:
            return cand
    return ((b + 15) // 16) * 16


def _metadata_binding_sig(metadata, values):
    """Deterministic per-layer metadata field -> replay arg index binding signature."""
    if isinstance(metadata, dict):
        kind = "dict"
        groups = [metadata]
    elif isinstance(metadata, list):
        kind = "list"
        groups = metadata
    else:
        return None
    val_idx = {id(v): i for i, v in enumerate(values)}
    var_cls = getattr(jt, "Var", ())
    sig_groups = []
    for g in groups:
        if not isinstance(g, dict):
            sig_groups.append(None)
            continue
        entries = []
        for name in sorted(g.keys()):
            m = g[name]
            if getattr(m, "non_spec_state_indices_tensor", None) is not None:
                m_kind, fields = "gdn", _GDN_REPLAY_FIELDS
            elif _is_ple_short_conv_decode_meta(m):
                m_kind, fields = "ple", _PLE_SC_FIELDS
            elif _is_qsa_side_decode_meta(m):
                m_kind, fields = "qsa", _QSA_SIDE_FIELDS
            else:
                m_kind, fields = "attn", _METADATA_FIELDS
            binds = []
            for fname in fields:
                v = getattr(m, fname, None)
                if isinstance(v, var_cls) and int(v.numel()) > 0:
                    binds.append((fname, val_idx.get(id(v), -1)))
            entries.append((name, m_kind, tuple(binds)))
        sig_groups.append(tuple(entries))
    return (kind, tuple(sig_groups))


def _has_active_deepstack_state(model) -> bool:
    """Return True if a multimodal model carries active DeepStack visual buffers."""
    for obj in (model, getattr(model, "model", None), getattr(model, "language_model", None)):
        if obj is None:
            continue
        ntok = getattr(obj, "deepstack_input_embeds_num_tokens", None)
        if ntok is not None:
            if int(ntok) > 0:
                return True
        elif getattr(obj, "deepstack_input_embeds", None) is not None:
            return True
    return False


def _is_acl_pure_decode_metadata(metadata, shape: int) -> bool:
    """Reject single-token prefills and mismatched decode counters before ACL replay."""
    groups = (
        [metadata]
        if isinstance(metadata, dict)
        else (metadata if isinstance(metadata, list) else [])
    )
    if not groups:
        return False
    seen = set()
    for g in groups:
        if not isinstance(g, dict):
            return False
        for m in g.values():
            mid = id(m)
            if mid in seen:
                continue
            seen.add(mid)
            if getattr(m, "_jittor_acl_uniform_prefill", None) is not None:
                return False
            npf = getattr(m, "num_prefills", None)
            nd = getattr(m, "num_decodes", None)
            if int(npf or 0) > 0:
                return False
            if int(getattr(m, "num_prefill_reqs", 0) or 0) > 0:
                return False
            if int(getattr(m, "num_prefill_tokens", 0) or 0) > 0:
                return False
            if nd is not None and int(nd) != shape:
                return False
            ndt = getattr(m, "num_decode_tokens", None)
            if (ndt is not None
                    and (nd is not None or npf is not None or int(ndt) > 0)
                    and int(ndt) != shape):
                return False
    return True


def _acl_padded_key(key, shape: int, target_b: int, value_roles, extra_kw_names):
    """Compute the canonical ACL replay key for batch size `target_b`."""
    if len(key) < 9 or target_b <= shape:
        return None
    ids_sh, pos_sh, val_shs, ekw_names, ekw_shs, qsa_sparse, bkt, dec_bkt, slot_sig = key[:9]
    extra_tail = key[9:]
    if len(ids_sh) == 1 and ids_sh[0] == shape:
        new_primary_sh = (target_b,)
    elif len(ids_sh) == 2 and ids_sh[0] == shape and ids_sh[1] > 0:
        new_primary_sh = (target_b, ids_sh[1])
    else:
        return None
    if len(pos_sh) == 1 and pos_sh[0] == shape:
        new_pos_sh = (target_b,)
    elif len(pos_sh) == 2 and 1 <= pos_sh[0] <= 16 and pos_sh[1] == shape:
        new_pos_sh = (pos_sh[0], target_b)
    else:
        return None
    new_val_shs = []
    for sh, rl in zip(val_shs, value_roles):
        if rl == "const":
            new_val_shs.append(sh)
        elif rl == "qsl":
            if len(sh) != 1 or sh[0] != shape + 1:
                return None
            new_val_shs.append((target_b + 1,))
        elif rl in ("zero", "one", "neg1", "false", "arange"):
            if len(sh) < 1 or sh[0] != shape:
                return None
            new_val_shs.append((target_b, *sh[1:]))
        else:
            return None
    new_ekw_shs = []
    for nm, sh in zip(extra_kw_names, ekw_shs):
        if nm == "query_start_loc":
            if len(sh) != 1 or sh[0] != shape + 1:
                return None
            new_ekw_shs.append((target_b + 1,))
        else:
            if len(sh) < 1 or sh[0] != shape:
                return None
            new_ekw_shs.append((target_b, *sh[1:]))
    return (
        new_primary_sh,
        new_pos_sh,
        tuple(new_val_shs),
        ekw_names,
        tuple(new_ekw_shs),
        qsa_sparse,
        bkt,
        dec_bkt,
        slot_sig,
        *extra_tail,
    )


def _acl_wrap_var_type(v, exp_cls):
    if type(v) is exp_cls:
        return v
    if issubclass(exp_cls, jt.Var) and exp_cls is not jt.Var:
        return exp_cls(v)
    if exp_cls is jt.Var and hasattr(v, "_var"):
        return v._var
    return v


def _acl_pad_decode_arg(v: jt.Var, role: str, B: int, B_pad: int, slot_id: int = 0):
    if role == "const":
        return v
    dt = str(v.dtype).removeprefix("torch.")
    if role == "qsl":
        return _acl_get_pad_const("qsl", (B_pad + 1,), dt, slot_id=slot_id)
    if role == "arange":
        return _acl_get_pad_const("arange", (B_pad,), dt, slot_id=slot_id)
    if role == "pos":
        sh = tuple(int(d) for d in v.shape)
        if len(sh) == 2 and sh[1] == B:
            tail = _acl_get_pad_const("zero", (sh[0], B_pad - B), dt, slot_id=slot_id)
            return jt.concat([v, tail], dim=1)
        if len(sh) == 1 and sh[0] == B:
            tail = _acl_get_pad_const("zero", (B_pad - B,), dt, slot_id=slot_id)
            return jt.concat([v, tail], dim=0)
        return None
    sh = tuple(int(d) for d in v.shape)
    if not sh or sh[0] != B:
        return None
    tail = _acl_get_pad_const(role, (B_pad - B, *sh[1:]), dt, slot_id=slot_id)
    if tail is None:
        return None
    return jt.concat([v, tail], dim=0)


def _context_slot_mapping_tensors(slot_mapping_ctx, seen_ids=None):
    """Collect unique jt.Vars from context.slot_mapping not in seen_ids in deterministic key order."""
    if slot_mapping_ctx is None:
        return []
    seen = set(seen_ids) if seen_ids is not None else set()
    extra = []
    groups = (
        [slot_mapping_ctx]
        if isinstance(slot_mapping_ctx, dict)
        else (slot_mapping_ctx if isinstance(slot_mapping_ctx, list) else [])
    )
    for g in groups:
        if not isinstance(g, dict):
            continue
        for k in sorted(g.keys()):
            v = g[k]
            if isinstance(v, jt.Var) and id(v) not in seen:
                seen.add(id(v))
                extra.append(v)
    return extra


def _slot_mapping_structure_sig(slot_mapping_ctx, values=None):
    """Deterministic structural signature encoding container kind, keys, and arg bindings."""
    if slot_mapping_ctx is None:
        return None
    if isinstance(slot_mapping_ctx, dict):
        kind = "dict"
        groups = [slot_mapping_ctx]
    elif isinstance(slot_mapping_ctx, list):
        kind = "list"
        groups = slot_mapping_ctx
    else:
        return ("other", type(slot_mapping_ctx).__name__)
    val_idx = {id(v): i for i, v in enumerate(values)} if values is not None else None
    var_cls = getattr(jt, "Var", ())
    sig_groups = []
    for g in groups:
        if not isinstance(g, dict):
            sig_groups.append(None)
            continue
        entries = []
        for k in sorted(g.keys()):
            v = g[k]
            if val_idx is not None:
                if id(v) in val_idx:
                    entries.append((k, "arg", val_idx[id(v)]))
                elif isinstance(v, var_cls):
                    entries.append((k, "unmapped_var", -1))
                else:
                    entries.append((k, "non_var", None))
            else:
                entries.append((k, isinstance(v, var_cls)))
        sig_groups.append(tuple(entries))
    return (kind, tuple(sig_groups))


def _uniform_prefill_metadata_now(max_tokens=8192):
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
    m0 = None
    for group in groups:
        for m in group.values():
            # GDN metadata is a side stream and intentionally has no
            # max_query_len. Its fields are rebound through _step and must not
            # make an otherwise eligible full-attention prefill invalid.
            if getattr(m, "non_spec_state_indices_tensor", None) is not None:
                continue
            mq = getattr(m, "max_query_len", None)
            toks = getattr(m, "num_actual_tokens", None)
            if (mq is None or mq <= 1 or toks is None or toks <= 1
                    or toks > max_tokens or getattr(m, "use_cascade", False)):
                return None
            if m0 is None:
                m0 = m
    if m0 is None:
        return None
    qs_cpu = getattr(m0, "_jittor_acl_query_start_loc_cpu", None)
    sl_ex = getattr(m0, "_jittor_acl_seq_lens_exact", None)
    if qs_cpu is not None and sl_ex is not None:
        qs_list = list(qs_cpu)
        sl_list = list(sl_ex)
    else:
        qs_list = [int(v) for v in host_numpy(m0.query_start_loc).reshape(-1).tolist()]
        sl_list = [int(v) for v in host_numpy(m0.seq_lens).reshape(-1).tolist()]
    num_reqs = len(sl_list)
    toks = int(m0.num_actual_tokens)
    if num_reqs <= 0 or len(qs_list) < num_reqs + 1:
        return None
    q0 = qs_list[1] - qs_list[0]
    if not (q0 > 1 and qs_list[0] == 0 and qs_list[num_reqs] == toks
            and all(qs_list[i + 1] - qs_list[i] == q0 and sl_list[i] == q0
                    for i in range(num_reqs))):
        return None
    return metadata, (num_reqs, q0)


def _decode_metadata_now():
    import sys as _sys
    forward_context = _sys.modules.get("vllm.forward_context")
    if forward_context is None:
        return None
    try:
        ctx = forward_context.get_forward_context()
        metadata = ctx.attn_metadata
        no_compile_layers = getattr(ctx, "no_compile_layers", None)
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
    has_attn = False
    for group in groups:
        for name, m in group.items():
            if _is_qsa_side_meta(m):
                if not _is_qsa_side_decode_meta(m):
                    return None
                continue
            if (_is_gdn_decode_meta(m)
                    or _is_ple_short_conv_decode_meta(m)):
                continue
            if getattr(m, "max_query_len", None) != 1:
                return None
            layer = (no_compile_layers.get(name)
                     if isinstance(no_compile_layers, dict) else None)
            impl = getattr(layer, "impl", None)
            if not _plain_causal_decoder_eligible(impl, m):
                return None
            has_attn = True
    return metadata if has_attn else None


def _decode_metadata_matches_shape(metadata, shape):
    """Return whether real decode metadata is unpadded and matches ``shape``."""
    if shape <= 0:
        return False
    if isinstance(metadata, dict):
        groups = [metadata]
    elif isinstance(metadata, list):
        groups = [g for g in metadata if isinstance(g, dict)]
    else:
        # Synthetic opaque metadata objects injected by host unit tests.
        return True
    if not groups:
        return False
    seen = set()
    found = False
    for group in groups:
        for meta in group.values():
            found = True
            mid = id(meta)
            if mid in seen:
                continue
            seen.add(mid)
            actual = getattr(meta, "num_actual_tokens", None)
            if actual is None or int(actual) != shape:
                return False
            if _is_gdn_decode_meta(meta):
                si = getattr(meta, "non_spec_state_indices_tensor", None)
                if (int(getattr(meta, "num_decodes", 0) or 0) != shape
                        or si is None or int(si.numel()) != shape):
                    return False
                continue
            if _is_ple_short_conv_decode_meta(meta):
                si = getattr(meta, "state_indices_tensor", None)
                if (int(getattr(meta, "num_decodes", 0) or 0) != shape
                        or si is None or int(si.numel()) != shape):
                    return False
                continue
            if _is_qsa_side_meta(meta):
                if not _is_qsa_side_decode_meta(meta):
                    return False
                seq_lens = getattr(meta, "seq_lens", None)
                t2r = getattr(meta, "token_to_req", None)
                lpos = getattr(meta, "logical_positions", None)
                bt = getattr(meta, "block_table", None)
                qsl = getattr(meta, "query_start_loc", None)
                nat = getattr(meta, "num_actual_tokens", None)
                hm = getattr(t2r, "_acl_qsa_host_meta", None) if t2r is not None else None
                if (seq_lens is None or int(seq_lens.numel()) != shape
                        or t2r is None or int(t2r.numel()) != shape
                        or lpos is None or int(lpos.numel()) != shape
                        or bt is None or getattr(bt, "ndim", 0) != 2
                        or int(bt.shape[0]) != shape
                        or (qsl is not None and int(qsl.numel()) != shape + 1)
                        or (nat is not None and int(nat) != shape)
                        or (hm is not None and len(hm) >= 7 and not bool(hm[6]))):
                    return False
                continue
            seq_lens = getattr(meta, "seq_lens", None)
            slot_mapping = getattr(meta, "slot_mapping", None)
            block_table = getattr(meta, "block_table", None)
            qsl = getattr(meta, "query_start_loc", None)
            if (seq_lens is None or int(seq_lens.numel()) != shape
                    or slot_mapping is None or int(slot_mapping.numel()) != shape
                    or block_table is None
                    or getattr(block_table, "ndim", 0) != 2
                    or int(block_table.shape[0]) != shape
                    or qsl is None or int(qsl.numel()) != shape + 1):
                return False
    return found


def _decode_layer_caches(metadata):
    """Return ordered KV cache tensors bound to the active decode layers."""
    import sys as _sys
    forward_context = _sys.modules.get("vllm.forward_context")
    if forward_context is None:
        return ()
    try:
        ctx = forward_context.get_forward_context()
        no_compile_layers = getattr(ctx, "no_compile_layers", None)
    except Exception:
        return ()
    if not isinstance(no_compile_layers, dict):
        return ()
    if isinstance(metadata, dict):
        groups = [metadata]
    elif isinstance(metadata, list):
        groups = [g for g in metadata if isinstance(g, dict)]
    else:
        return ()
    caches = []
    for group in groups:
        for name in group:
            layer = no_compile_layers.get(name)
            cache = getattr(layer, "kv_cache", None)
            if isinstance(cache, jt.Var):
                caches.append(cache)
            elif isinstance(cache, (list, tuple)):
                for item in cache:
                    if isinstance(item, jt.Var):
                        caches.append(item)
    return tuple(caches)


def _fast_cache_ptrs(caches):
    """Non-syncing storage-identity snapshot for KV caches on ACL.

    Avoids ``c._storage_address`` which triggers a full ACL stream sync (~9ms
    stall during async overlap). ``c.var_ptr`` + shape/dtype detect any Python
    rebind in ~4us, while Jittor's C++ ``graph_leaves_moved`` checks physical
    allocation movement on every replay with zero device synchronization.
    """
    if not caches:
        return None
    flags = getattr(jt, "flags", None)
    if flags is not None and getattr(flags, "keep_graph", 0) == 2:
        return None
    out = []
    for c in caches:
        if isinstance(c, jt.Var) and not getattr(c, "_is_meta", False):
            mp = c._mem_ptr_now
            if not mp:
                mp = int(c._storage_address)
            out.append((mp, c.shape, c.dtype))
        else:
            p = _tensor_data_ptr(c)
            if p is None:
                return None
            out.append((
                p, tuple(int(d) for d in c.shape), str(c.dtype),
                _tensor_stride(c), _tensor_storage_offset(c),
            ))
    return tuple(out)


def _decode_cache_signature(caches):
    sig = []
    for cache in caches:
        mirror_entry = _mirror_lookup(cache)
        mirror_id = id(mirror_entry[1]) if mirror_entry is not None else 0
        sig.append((
            tuple(int(d) for d in cache.shape),
            str(cache.dtype),
            _tensor_stride(cache),
            _tensor_storage_offset(cache),
            _tensor_data_ptr(cache),
            mirror_id,
        ))
    return tuple(sig)


class _ReplayModel:
    """Call the decoder through one explicit replay per decode step."""

    def __init__(self, model, *, prefill_scope=False, decode_scope=True):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_replay", None)
        object.__setattr__(self, "_replay_key", None)
        object.__setattr__(self, "_template", None)
        object.__setattr__(self, "_calls", 0)
        object.__setattr__(self, "_real", False)
        object.__setattr__(self, "_initial_shape", None)
        object.__setattr__(self, "_replays", {})
        object.__setattr__(self, "_decode_cache_ids", None)
        object.__setattr__(self, "_decode_cache_refs", ())
        object.__setattr__(self, "_decode_cache_sig", None)
        object.__setattr__(self, "_decode_cache_ptrs", None)
        object.__setattr__(self, "_seen_external_epoch", _EXTERNAL_KV_EPOCH)
        object.__setattr__(self, "_decode_scope", decode_scope)
        object.__setattr__(self, "_prefill_scope", prefill_scope)
        object.__setattr__(self, "_prefill_new_requests", False)
        object.__setattr__(self, "_prefill_steps", {})
        object.__setattr__(self, "_prefill_cache_owners", {})
        object.__setattr__(self, "_captured_arities", {})
        object.__setattr__(self, "_active_step_id", None)
        object.__setattr__(self, "_step_ran", False)
        object.__setattr__(self, "_step_arity", None)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_model"), name)

    def _capture(self, metadata=None, *, record_delay=None):
        # KV mirrors are mutable state. The public step API records their
        # writes and preserves readers when those buffers are refreshed.
        _record = os.environ.get("JITTOR_VLLM_REPLAY_NO_DEVICE_GRAPH") != "1"
        _acl_on = _acl_active(jt)
        if _acl_on:
            _delay = (
                record_delay
                if record_delay is not None
                else max(0, int(os.environ.get("JITTOR_VLLM_ACL_RECORD_DELAY", "0")))
            )
            kwargs = {"record": _record}
            passed_delay = core_op_accepts(jt.capture_step, "record_delay")
            if passed_delay:
                kwargs["record_delay"] = _delay
            try:
                cap = jt.capture_step(self._step, **kwargs)
            except TypeError:
                passed_delay = False
                cap = jt.capture_step(self._step, record=_record)
            if not passed_delay and hasattr(cap, "_record_delay"):
                cap._record_delay = _delay
            if hasattr(cap, "_specialize_inputs"):
                # Do not version-pin decode metadata buffers (query_start_loc,
                # token_to_req, has_initial_state, etc.) as constant_inputs so
                # DECODE_PAD and buffer swaps hit fast ACLGraph replay directly.
                # Model weights (guarded_leaves) remain folded.
                cap._specialize_inputs = False
            return cap
        kwargs = {"record": _record}
        if record_delay is not None and core_op_accepts(jt.capture_step, "record_delay"):
            kwargs["record_delay"] = record_delay
        return jt.capture_step(self._step, **kwargs)

    def _capture_acl_prefill(self, metadata, call_args=None):
        accepts_delay = core_op_accepts(jt.capture_step, "record_delay")
        replay = self._capture(metadata, record_delay=0 if accepts_delay else None)
        if not accepts_delay:
            replay._record_delay = 0
        if call_args is not None:
            prime = getattr(replay, "prime", None) if core_ops_enabled() else None
            if callable(prime):
                prime(*call_args)
            elif hasattr(replay, "_call_signature"):
                replay._seen = replay._call_signature(call_args, {})
        return replay

    def _invoke_step(self, step_obj, *step_args):
        arities = object.__getattribute__(self, "_captured_arities")
        prev_step = object.__getattribute__(self, "_active_step_id")
        prev_ran = object.__getattribute__(self, "_step_ran")
        prev_arity = object.__getattribute__(self, "_step_arity")
        step_id = id(step_obj)
        object.__setattr__(self, "_active_step_id", step_id)
        object.__setattr__(self, "_step_ran", False)
        object.__setattr__(self, "_step_arity", None)
        try:
            result = step_obj(*step_args)
            ran = object.__getattribute__(self, "_step_ran")
            arity = (object.__getattribute__(self, "_step_arity")
                     if ran else arities.get(step_id))
        finally:
            object.__setattr__(self, "_active_step_id", prev_step)
            object.__setattr__(self, "_step_ran", prev_ran)
            object.__setattr__(self, "_step_arity", prev_arity)
        if arity is None:
            return result
        if arity == -1:
            return result[0]
        return result[:arity]

    def _drop(self):
        replay = object.__getattribute__(self, "_replay")
        arities = object.__getattribute__(self, "_captured_arities")
        object.__setattr__(self, "_replay", None)
        object.__setattr__(self, "_replay_key", None)
        object.__setattr__(self, "_decode_cache_ids", None)
        object.__setattr__(self, "_decode_cache_refs", ())
        object.__setattr__(self, "_decode_cache_sig", None)
        object.__setattr__(self, "_decode_cache_ptrs", None)
        object.__setattr__(self, "_acl_cached_bsz", 0)
        object.__setattr__(self, "_template", None)
        object.__setattr__(self, "_template_slots", None)
        for cached in object.__getattribute__(self, "_replays").values():
            arities.pop(id(cached), None)
            cached.invalidate()
        object.__getattribute__(self, "_replays").clear()
        _rt = self.__dict__.get("_replay_templates")
        if _rt is not None:
            _rt.clear()
        _sb = self.__dict__.get("_acl_stage_bufs")
        if _sb is not None:
            _sb.clear()
        pf_replays = self.__dict__.get("_prefill_replays")
        if pf_replays:
            for old_rep, _ in pf_replays.values():
                arities.pop(id(old_rep), None)
                old_rep.invalidate()
            pf_replays.clear()
        if replay is not None:
            arities.pop(id(replay), None)
            replay.invalidate()

    def _drop_all(self):
        self._drop()
        arities = object.__getattribute__(self, "_captured_arities")
        prefill_steps = object.__getattribute__(self, "_prefill_steps")
        for cached in prefill_steps.values():
            arities.pop(id(cached), None)
            cached.invalidate()
        prefill_steps.clear()
        object.__getattribute__(self, "_prefill_cache_owners").clear()
        arities.clear()

    def _bind_decode_caches(self, caches):
        object.__setattr__(self, "_acl_cached_bsz", 0)
        object.__setattr__(self, "_decode_cache_ptrs", None)
        object.__setattr__(self, "_template_slots", None)
        cache_ids = tuple(id(c) for c in caches)
        cache_sig = _decode_cache_signature(caches) if caches else ()
        self_ref = weakref.ref(self)

        def _on_cache_dead(_dead, expected_ids=cache_ids):
            rm = self_ref()
            if rm is not None and object.__getattribute__(rm, "_decode_cache_ids") == expected_ids:
                rm._drop()

        refs = []
        for cache in caches:
            try:
                refs.append((True, weakref.ref(cache, _on_cache_dead)))
            except TypeError:
                refs.append((False, cache))
        object.__setattr__(self, "_decode_cache_ids", cache_ids)
        object.__setattr__(self, "_decode_cache_refs", tuple(refs))
        object.__setattr__(self, "_decode_cache_sig", cache_sig)
        object.__setattr__(self, "_decode_cache_ptrs", _fast_cache_ptrs(caches))

    def _acl_stage_padded_args(self, target_key, orig_all, orig_roles, shape: int,
                               target_b: int, replay_obj=None):
        """Stage unpadded decode inputs (batch=`shape`) into canonical bucket `target_b`.

        Uses Jittor core's zero-alloc `_try_stage_padded_step_inputs` into persistent
        per-bucket staging buffers when available, falling back to `_acl_pad_decode_arg`
        concatenation on older Core builds or unsupported inputs.
        """
        _cap = getattr(replay_obj, "_capture", None) if replay_obj is not None else None
        _cap_sig = _cap.signature if _cap is not None else None
        if _cap_sig is not None:
            _arg_specs = (
                _cap_sig[0]
                if getattr(replay_obj, "_guard_external_backward", False)
                else _cap_sig
            )
            if not isinstance(_arg_specs, tuple) or len(_arg_specs) != len(orig_all):
                return None
        else:
            _arg_specs = None

        # Build canonical slot plan preserving exact input aliasing (matching _cap_sig when present).
        unique_plan = []   # (slot_idx, orig_v, role, exp_cls, pad_sh, dt_str, axis)
        slot_map = []      # index into unique_plan for each position in orig_all
        orig_id_to_u = {}
        for _idx, (_v, _rl) in enumerate(zip(orig_all, orig_roles)):
            _sh = tuple(int(d) for d in _v.shape)
            _dt = str(_v.dtype).removeprefix("torch.")
            if _arg_specs is not None:
                _sp = _arg_specs[_idx]
                if not isinstance(_sp, tuple) or not _sp:
                    return None
                if _sp[0] == "var_alias":
                    _ref_i = _sp[1]
                    if _ref_i >= len(unique_plan):
                        return None
                    _, _u_orig, _u_rl, _, _, _, _ = unique_plan[_ref_i]
                    if _v is not _u_orig:
                        if not (_rl == _u_rl and _rl in ("qsl", "arange")):
                            return None
                    slot_map.append(_ref_i)
                    continue
                if _sp[0] != "var":
                    return None
                _, _exp_cls, _exp_sh, _exp_dt = _sp
                if _exp_dt != str(_v.dtype):
                    return None
            else:
                _prev_u = orig_id_to_u.get(id(_v))
                if _prev_u is not None:
                    slot_map.append(_prev_u)
                    continue
                _exp_cls = type(_v)
                _exp_sh = None

            if _rl == "const":
                _pad_sh = _sh
                _axis = 0
            elif _rl == "qsl":
                if len(_sh) != 1 or _sh[0] != shape + 1:
                    return None
                _pad_sh = (target_b + 1,)
                _axis = 0
            elif _rl == "arange":
                if len(_sh) != 1 or _sh[0] != shape:
                    return None
                _pad_sh = (target_b,)
                _axis = 0
            elif _rl == "pos":
                if len(_sh) == 2 and 1 <= _sh[0] <= 16 and _sh[1] == shape:
                    _pad_sh = (_sh[0], target_b)
                    _axis = 1
                elif len(_sh) == 1 and _sh[0] == shape:
                    _pad_sh = (target_b,)
                    _axis = 0
                else:
                    return None
            elif _rl in ("zero", "one", "neg1", "false"):
                if not _sh or _sh[0] != shape:
                    return None
                _pad_sh = (target_b, *_sh[1:])
                _axis = 0
            else:
                return None

            if _exp_sh is not None and _pad_sh != _exp_sh:
                return None
            _u_idx = len(unique_plan)
            unique_plan.append((_idx, _v, _rl, _exp_cls, _pad_sh, _dt, _axis))
            orig_id_to_u[id(_v)] = _u_idx
            slot_map.append(_u_idx)

        # Fast zero-alloc path via Core PR F `_try_stage_padded_step_inputs`
        _stage_fn = getattr(getattr(jt, "core", None), "_try_stage_padded_step_inputs", None)
        if callable(_stage_fn):
            _dev_id = int(getattr(getattr(jt, "flags", None), "cuda_device", 0) or 0)
            _buf_sig = (
                _dev_id,
                tuple((_rl, _exp_cls, _pad_sh, _dt) for _, _, _rl, _exp_cls, _pad_sh, _dt, _ in unique_plan),
                tuple(slot_map),
            )
            _sb_map = self.__dict__.setdefault("_acl_stage_bufs", {})
            _cached = _sb_map.get(target_key)
            if _cached is not None and _cached[0] == _buf_sig:
                _u_bufs = _cached[1]
            else:
                _u_bufs = []
                _to_init = []
                for _idx, _, _rl, _exp_cls, _pad_sh, _dt, _ in unique_plan:
                    if _rl in ("qsl", "arange"):
                        _b = _acl_get_pad_const(_rl, _pad_sh, _dt, slot_id=_idx)
                        if _b is None:
                            _u_bufs = None
                            break
                        _b = _b.clone()
                        _to_init.append(_b)
                    else:
                        _b = jt.zeros(_pad_sh, dtype=_dt)
                        _to_init.append(_b)
                    _b = _acl_wrap_var_type(_b, _exp_cls)
                    if type(_b) is not _exp_cls:
                        _u_bufs = None
                        break
                    _u_bufs.append(_b)
                if _u_bufs is not None:
                    if _to_init:
                        jt.sync(_to_init, False)
                    _sb_map[target_key] = (_buf_sig, _u_bufs)

            if _u_bufs is not None:
                _targets, _sources, _tails, _axes = [], [], [], []
                _tails_ok = True
                for (_idx, _v, _rl, _, _pad_sh, _dt, _axis), _dst in zip(unique_plan, _u_bufs):
                    if _rl in ("qsl", "arange"):
                        continue
                    _dst_raw = _dst._var if (not isinstance(_dst, jt.Var) and hasattr(_dst, "_var")) else _dst
                    _src_raw = _v._var if (not isinstance(_v, jt.Var) and hasattr(_v, "_var")) else _v
                    if _rl == "const":
                        _tail_raw = _src_raw
                    else:
                        _sh = tuple(int(d) for d in _v.shape)
                        _t_sh = (_sh[0], target_b - shape) if _axis == 1 else (target_b - shape, *_sh[1:])
                        _t_kind = "zero" if _rl == "pos" else _rl
                        _tv = _acl_get_pad_const(_t_kind, _t_sh, _dt, slot_id=_idx)
                        if _tv is None:
                            _tails_ok = False
                            break
                        _tail_raw = _tv._var if (not isinstance(_tv, jt.Var) and hasattr(_tv, "_var")) else _tv
                    _targets.append(_dst_raw)
                    _sources.append(_src_raw)
                    _tails.append(_tail_raw)
                    _axes.append(_axis)
                if _tails_ok and (not _targets or _stage_fn(_targets, _sources, _tails, _axes, True)):
                    _p_tuple = tuple(_u_bufs[u] for u in slot_map)
                    if _cap_sig is None or replay_obj._call_signature(_p_tuple, {}) == _cap_sig:
                        return _p_tuple

        # Fallback: concat padding via `_acl_pad_decode_arg` (old Core or non-contiguous source)
        _u_padded = []
        _used_ids = set()
        _to_sync = []
        for _idx, _v, _rl, _exp_cls, _pad_sh, _dt, _ in unique_plan:
            _pv = _acl_pad_decode_arg(_v, _rl, shape, target_b, slot_id=_idx)
            if _pv is None:
                return None
            _need_sync = _rl not in ("qsl", "arange", "const")
            if id(_pv) in _used_ids:
                _pv = _pv.clone()
                _need_sync = True
            _pv = _acl_wrap_var_type(_pv, _exp_cls)
            if (type(_pv) is not _exp_cls
                    or tuple(int(d) for d in _pv.shape) != _pad_sh
                    or str(_pv.dtype).removeprefix("torch.") != _dt):
                return None
            _used_ids.add(id(_pv))
            _u_padded.append(_pv)
            if _need_sync:
                _to_sync.append(_pv)
        if _to_sync:
            jt.sync(_to_sync, False)
        _p_tuple = tuple(_u_padded[u] for u in slot_map)
        if _cap_sig is not None and replay_obj._call_signature(_p_tuple, {}) != _cap_sig:
            return None
        return _p_tuple

    def __call__(self, *args, **kwargs):
        _acl_on = _acl_active(jt)
        if not _acl_on:
            prefill = self._prefill_call(args, kwargs)
            if prefill is not None:
                return prefill
        _in_ids = kwargs.get("input_ids")
        _in_embeds = kwargs.get("inputs_embeds")
        _input_mode = None
        if _in_ids is not None and _in_embeds is None:
            _input_mode = "ids"
        elif (_acl_on and _in_ids is None and _in_embeds is not None
              and isinstance(_in_embeds, jt.Var) and _in_embeds.ndim == 2
              and int(_in_embeds.shape[1]) > 0):
            _input_mode = "embeds"
        elif (_acl_on and _in_ids is not None and _in_embeds is not None
              and isinstance(_in_ids, jt.Var) and isinstance(_in_embeds, jt.Var)
              and _in_ids.ndim == 1 and _in_embeds.ndim == 2
              and int(_in_embeds.shape[1]) > 0
              and int(_in_ids.shape[0]) == int(_in_embeds.shape[0])):
            _input_mode = "ids_embeds"
        if (_input_mode in ("embeds", "ids_embeds")
                and _has_active_deepstack_state(object.__getattribute__(self, "_model"))):
            _input_mode = None
        _allowed_kw = (
            {"input_ids", "positions", "inputs_embeds", "intermediate_tensors", "query_start_loc", "ngram_context"}
            if _acl_on
            else {"input_ids", "positions", "inputs_embeds", "intermediate_tensors"}
        )
        if (not args
                and (_acl_on or object.__getattribute__(self, "_decode_scope"))
                and os.environ.get("VLLM_BATCH_INVARIANT") != "1"
                and os.environ.get("JITTOR_VLLM_DECODE_REPLAY", "1") != "0"
                and os.environ.get("JITTOR_VLLM_JITTOR_DECODE_ATTENTION", "1") != "0"
                and _input_mode is not None
                and kwargs.get("positions") is not None
                and kwargs.get("intermediate_tensors") is None
                and not any(name not in _allowed_kw
                            and value is not None for name, value in kwargs.items())):
            metadata = _decode_metadata_now()
            if metadata is not None:
                primary = _in_embeds if _input_mode == "embeds" else _in_ids
                positions = kwargs["positions"]
                shape = int(primary.shape[0]) if _input_mode == "embeds" else int(primary.numel())
                if _input_mode in ("embeds", "ids_embeds") and not _is_acl_pure_decode_metadata(metadata, shape):
                    metadata = None
            if metadata is not None:
                if _acl_on:
                    values, value_roles = _metadata_tensors_with_roles(metadata)
                else:
                    values = _metadata_tensors(metadata)
                    value_roles = ["unknown"] * len(values)
                _slots_mappable = True
                _cslots_ctx = None
                _slot_sig = None
                if _acl_on and len(values) >= len(_METADATA_FIELDS):
                    import sys as _sys_sm
                    _fc_sm = _sys_sm.modules.get("vllm.forward_context")
                    if _fc_sm is not None:
                        try:
                            _cslots = getattr(_fc_sm.get_forward_context(), "slot_mapping", None)
                        except Exception:
                            _cslots = None
                        if _cslots is not None:
                            _cslots_ctx = _cslots
                            _extra_slots = _context_slot_mapping_tensors(_cslots, {id(v) for v in values})
                            if _extra_slots:
                                values = list(values) + _extra_slots
                                value_roles = list(value_roles) + (["neg1"] * len(_extra_slots))
                            _slot_sig = _slot_mapping_structure_sig(_cslots, values=values)
                elif len(values) > len(_METADATA_FIELDS):
                    import sys as _sys_sm
                    _fc_sm = _sys_sm.modules.get("vllm.forward_context")
                    if _fc_sm is not None:
                        try:
                            _cslots = getattr(_fc_sm.get_forward_context(), "slot_mapping", None)
                        except Exception:
                            _cslots = None
                        if _cslots is not None:
                            _val_ids = {id(v) for v in values}
                            _slot_groups = [_cslots] if isinstance(_cslots, dict) else (_cslots if isinstance(_cslots, list) else [])
                            for _sg in _slot_groups:
                                if isinstance(_sg, dict):
                                    for _sv in _sg.values():
                                        if isinstance(_sv, jt.Var) and id(_sv) not in _val_ids:
                                            _slots_mappable = False
                                            break
                                if not _slots_mappable:
                                    break
                if (_slots_mappable
                        and ((len(values) >= len(_METADATA_FIELDS)) if _acl_on else (len(values) == len(_METADATA_FIELDS)))
                        and _decode_metadata_matches_shape(metadata, shape)):
                    calls = object.__getattribute__(self, "_calls") + 1
                    object.__setattr__(self, "_calls", calls)
                    skip = int(os.environ.get("JITTOR_VLLM_REPLAY_SKIP", "2" if _acl_on else "6"))
                    dummy = False
                    if not object.__getattribute__(self, "_real"):
                        if shape > 0 and _in_ids is not None:
                            ids_np = host_numpy(_in_ids).reshape(-1)
                            dummy = bool((ids_np <= 1).all())
                            if not dummy:
                                object.__setattr__(self, "_real", True)
                    if _in_ids is None and getattr(self, "_in_dummy_run", False):
                        dummy = True
                    if calls < skip or dummy:
                        return object.__getattribute__(self, "_model")(
                            *args, **kwargs)
                    if object.__getattribute__(self, "_seen_external_epoch") != _EXTERNAL_KV_EPOCH:
                        self._drop()
                        object.__setattr__(self, "_seen_external_epoch", _EXTERNAL_KV_EPOCH)
                    dirty = []
                    for mk, entry in list(_MIRRORS.items()):
                        raw = _mirror_raw(entry)
                        if raw is None:
                            _evict_mirror_if_current(mk, entry)
                            continue
                        if entry[2]:
                            dirty.append((entry, raw))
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
                        for entry, raw in dirty:
                            entry[1]._copy_into(raw)
                            entry[2] = False
                        jt.sync([entry[1] for entry, _ in dirty])
                    caches = _decode_layer_caches(metadata)
                    cache_ids = tuple(id(c) for c in caches)
                    prev_ids = object.__getattribute__(self, "_decode_cache_ids")
                    prev_refs = object.__getattribute__(self, "_decode_cache_refs")
                    if prev_ids is not None:
                        cache_changed = (
                            cache_ids != prev_ids
                            or len(prev_refs) != len(caches)
                            or any((ref() if is_w else ref) is not c
                                   for (is_w, ref), c in zip(prev_refs, caches))
                        )
                        if not cache_changed and caches:
                            if _acl_on and not _MIRRORS:
                                _prev_ptrs = self.__dict__.get("_decode_cache_ptrs")
                                _cur_ptrs = _fast_cache_ptrs(caches)
                                if _cur_ptrs is None:
                                    cache_changed = True
                                elif _prev_ptrs is None:
                                    if _decode_cache_signature(caches) != object.__getattribute__(
                                            self, "_decode_cache_sig"):
                                        cache_changed = True
                                    else:
                                        object.__setattr__(self, "_decode_cache_ptrs", _cur_ptrs)
                                elif _cur_ptrs != _prev_ptrs:
                                    cache_changed = True
                            elif _decode_cache_signature(caches) != object.__getattribute__(
                                    self, "_decode_cache_sig"):
                                cache_changed = True
                        if cache_changed:
                            self._drop()
                    multi = os.environ.get(
                        "JITTOR_VLLM_REPLAY_MULTI", "1") != "0"
                    initial = object.__getattribute__(self, "_initial_shape")
                    if initial is None:
                        object.__setattr__(self, "_initial_shape", shape)
                        initial = shape
                    if (shape < initial
                            and os.environ.get(
                                "JITTOR_VLLM_REPLAY_SMALLER_SHAPES",
                                "1") == "0"):
                        # Explicit opt-out: keep shrunk decode batches on eager.
                        return object.__getattribute__(self, "_model")(
                            *args, **kwargs)
                    _kw_candidates = (
                        ("inputs_embeds", "query_start_loc", "ngram_context")
                        if _input_mode == "ids_embeds"
                        else ("query_start_loc", "ngram_context")
                    )
                    _extra_kw_names = tuple(
                        name for name in _kw_candidates
                        if kwargs.get(name) is not None
                    )
                    _extra_kw_vals = tuple(kwargs[name] for name in _extra_kw_names)
                    if _acl_on:
                        _groups_stamp = [metadata] if isinstance(metadata, dict) else metadata
                        _uniq_metas = []
                        _seen_m = set()
                        _m0 = None
                        _has_qsa = False
                        for _g in _groups_stamp:
                            for _m in _g.values():
                                _mid = id(_m)
                                if _mid in _seen_m:
                                    continue
                                _seen_m.add(_mid)
                                _uniq_metas.append(_m)
                                if _is_qsa_side_decode_meta(_m):
                                    _has_qsa = True
                                elif _m0 is None and hasattr(_m, "block_table"):
                                    _m0 = _m
                        if _m0 is None:
                            _m0 = _uniq_metas[0]
                        _msl = getattr(_m0, "max_seq_len", None)
                        _qsa_sparse = bool(_has_qsa and _msl is not None and int(_msl) > 2048)
                        _bt_w = int(values[1].shape[1]) if values[1].ndim >= 2 else 0
                        _cache_bsz = self.__dict__.get("_acl_cached_bsz", 0)
                        if not _cache_bsz:
                            for _c in caches:
                                if getattr(_c, "ndim", 0) == 5 and int(_c.shape[0]) == 2:
                                    _cache_bsz = int(_c.shape[2])
                                    object.__setattr__(self, "_acl_cached_bsz", _cache_bsz)
                                    break
                        _bsz = int(getattr(_m0, "block_size", 0) or _cache_bsz or _ACL_LAST_BLOCK_SIZE[0] or 16)
                        _qsa_native512 = bool(_has_qsa and os.environ.get("JITTOR_VLLM_ACL_QSA_KV512_CACHE", "1") != "0")
                        if _qsa_native512:
                            # Native [K,V]-512 QSA cache passes real block_table directly to SFA:
                            # zero _bkt length bucketing needed for BOTH dense (<=2048) and sparse (>2048)!
                            _bkt = 0
                            _dec_buckets = False
                        elif _qsa_sparse:
                            from .acl_qwen4_qsa import _acl_qsa_sfa_block_bucket
                            _bkt = _acl_qsa_sfa_block_bucket(int(_msl), _bsz, _bt_w) if (_msl is not None and _bt_w > 0) else 0
                            _dec_buckets = False
                        else:
                            if _msl is not None and int(_msl) > 0 and _bt_w > 0:
                                _bkt = _acl_block_bucket(_msl, _bsz, _bt_w)
                            else:
                                _bkt = _bt_w
                            if _has_qsa:
                                # QSA dense attention (HKV=1) is <1ms; disable per-request length buckets
                                # so skewed decode batches avoid ~10 mid-decode ACLGraph recaptures.
                                _dec_buckets = False
                            else:
                                _sl_ub = getattr(_m0, "_jittor_acl_seq_lens_upper", None)
                                _kv_cap = _bkt * _bsz
                                _dec_buckets = (
                                    _acl_decode_bucket_lens(_sl_ub, _kv_cap)
                                    if (_sl_ub is not None and len(_sl_ub) == shape and _kv_cap > 0 and max(_sl_ub) <= _kv_cap)
                                    else None
                                )
                        for _m in _uniq_metas:
                            if hasattr(_m, "block_table") and not _is_qsa_side_decode_meta(_m):
                                _m._jittor_acl_decode_buckets = (
                                    False if _dec_buckets is None else _dec_buckets
                                )
                        _dec_buckets_key = None if _dec_buckets is False else _dec_buckets
                        _meta_bind_sig = _metadata_binding_sig(metadata, values)
                        key = (
                            tuple(int(d) for d in primary.shape),
                            tuple(int(d) for d in positions.shape),
                            tuple(tuple(int(d) for d in v.shape) for v in values),
                            _extra_kw_names,
                            tuple(tuple(int(d) for d in v.shape) for v in _extra_kw_vals),
                            _qsa_sparse,
                            _bkt,
                            _dec_buckets_key,
                            _slot_sig,
                            _meta_bind_sig,
                            _input_mode,
                        )
                    else:
                        key = (
                            tuple(int(d) for d in primary.shape),
                            tuple(int(d) for d in positions.shape),
                            tuple(tuple(int(d) for d in v.shape) for v in values),
                            _extra_kw_names,
                            tuple(tuple(int(d) for d in v.shape) for v in _extra_kw_vals),
                        )
                    if object.__getattribute__(self, "_decode_cache_ids") is None:
                        self._bind_decode_caches(caches)
                    prev_template = object.__getattribute__(self, "_template")
                    prev_template_slots = self.__dict__.get("_template_slots", None)
                    prev_kw_names = self.__dict__.get("_step_kw_names", ())
                    prev_input_mode = self.__dict__.get("_step_input_mode", "ids")
                    object.__setattr__(self, "_template", metadata)
                    object.__setattr__(self, "_template_slots", _cslots_ctx)
                    object.__setattr__(self, "_step_kw_names", _extra_kw_names)
                    object.__setattr__(self, "_step_input_mode", _input_mode)
                    try:
                        _padded_unpadded_b = 0
                        _padded_target_b = 0
                        _call_primary = primary
                        _call_positions = positions
                        _call_values = values
                        _call_extra_kw = _extra_kw_vals
                        if multi:
                            # One capture per canonical decode batch bucket on ACL
                            # (proactive padding into (1,2,4,8,12,16,24,32,48,64)) or
                            # per unpadded shape on CUDA/ROCm.
                            replays = object.__getattribute__(self, "_replays")
                            _can_acl_pad = (
                                _acl_on and shape >= 1
                                and os.environ.get("JITTOR_VLLM_ACL_DECODE_PAD", "1") != "0"
                                and _dec_buckets_key is None
                                and "unknown" not in value_roles
                            )
                            if _can_acl_pad:
                                _raw_m = object.__getattribute__(self, "_model")
                                _inner_m = getattr(_raw_m, "model", _raw_m)
                                if getattr(_inner_m, "_mtp_hidden_buffer", None) is not None:
                                    _can_acl_pad = False
                            _orig_all = (primary, positions, *values, *_extra_kw_vals)
                            _orig_roles = (
                                "zero", "pos", *value_roles,
                                *("qsl" if nm == "query_start_loc" else "zero" for nm in _extra_kw_names),
                            )
                            _proactive_key = None
                            _proactive_b = 0
                            if _can_acl_pad:
                                _tb = _acl_decode_batch_bucket(shape)
                                if _tb > shape:
                                    _pk = _acl_padded_key(key, shape, _tb, value_roles, _extra_kw_names)
                                    if _pk is not None:
                                        _proactive_key = _pk
                                        _proactive_b = _tb
                            replay = None
                            if _proactive_key is not None:
                                _cand_rv = replays.get(_proactive_key)
                                _p_tuple = self._acl_stage_padded_args(
                                    _proactive_key, _orig_all, _orig_roles, shape, _proactive_b,
                                    replay_obj=_cand_rv,
                                )
                                if _p_tuple is not None:
                                    _n_vals = len(values)
                                    _call_primary = _p_tuple[0]
                                    _call_positions = _p_tuple[1]
                                    _call_values = _p_tuple[2:2 + _n_vals]
                                    _call_extra_kw = tuple(_p_tuple[2 + _n_vals:])
                                    key = _proactive_key
                                    replay = _cand_rv
                                    _padded_unpadded_b = shape
                                    _padded_target_b = _proactive_b
                                    if replay is not None:
                                        replays[key] = replays.pop(key)
                                        if getattr(replay, "_cuda_graph", 0):
                                            _rt = self.__dict__.get("_replay_templates")
                                            if _rt is not None and key in _rt:
                                                _t_m, _t_s = _rt[key]
                                                object.__setattr__(self, "_template", _t_m)
                                                object.__setattr__(self, "_template_slots", _t_s)
                            if not _padded_unpadded_b:
                                replay = replays.get(key)
                                _batch_bkt_env = os.environ.get("JITTOR_VLLM_ACL_DECODE_BATCH_BUCKETS", "").strip().lower()
                                if ((replay is None or not getattr(replay, "_cuda_graph", 0))
                                        and _can_acl_pad
                                        and _batch_bkt_env in ("0", "off")):
                                    # Passive fallback when canonical buckets are explicitly disabled.
                                    _cands = []
                                    _pos_sh = tuple(int(d) for d in positions.shape)
                                    _val_shs = tuple(tuple(int(d) for d in v.shape) for v in values)
                                    _ekw_shs = tuple(tuple(int(d) for d in v.shape) for v in _extra_kw_vals)
                                    for _rk, _rv in replays.items():
                                        if not getattr(_rv, "_cuda_graph", 0):
                                            continue
                                        _cap = getattr(_rv, "_capture", None)
                                        if _cap is None or getattr(_cap, "constant_inputs", None):
                                            continue
                                        if len(_rk) < 9:
                                            continue
                                        if (_rk[3] != _extra_kw_names
                                                or _rk[5] != _qsa_sparse
                                                or _rk[6] != _bkt
                                                or _rk[7] != _dec_buckets_key
                                                or _rk[8] != _slot_sig
                                                or (len(_rk) > 9 and _rk[9] != _meta_bind_sig)
                                                or (len(_rk) > 10 and _rk[10] != _input_mode)):
                                            continue
                                        _cand_b = int(_rk[0][0]) if len(_rk[0]) in (1, 2) else 0
                                        if _cand_b <= shape or _cand_b > max(16, shape * 2):
                                            continue
                                        if _acl_padded_key(key, shape, _cand_b, value_roles, _extra_kw_names) == _rk:
                                            _cands.append((_cand_b, _rk, _rv))
                                    _cands.sort(key=lambda x: x[0])
                                    for _cand_b, _cand_rk, _cand_rv in _cands:
                                        _p_tuple = self._acl_stage_padded_args(
                                            _cand_rk, _orig_all, _orig_roles, shape, _cand_b,
                                            replay_obj=_cand_rv,
                                        )
                                        if _p_tuple is None:
                                            continue
                                        _n_vals = len(values)
                                        _call_primary = _p_tuple[0]
                                        _call_positions = _p_tuple[1]
                                        _call_values = _p_tuple[2:2 + _n_vals]
                                        _call_extra_kw = tuple(_p_tuple[2 + _n_vals:])
                                        replay = _cand_rv
                                        replays[_cand_rk] = replays.pop(_cand_rk)
                                        _rt = self.__dict__.get("_replay_templates")
                                        if _rt is not None and _cand_rk in _rt:
                                            _t_m, _t_s = _rt[_cand_rk]
                                            object.__setattr__(self, "_template", _t_m)
                                            object.__setattr__(self, "_template_slots", _t_s)
                                        _padded_unpadded_b = shape
                                        _padded_target_b = _cand_b
                                        break
                            if replay is None:
                                max_cache = (
                                    max(2, int(os.environ.get("JITTOR_VLLM_ACL_DECODE_REPLAY_CACHE", "16")))
                                    if _acl_on else 64
                                )
                                evicted_any = False
                                _rt = self.__dict__.setdefault("_replay_templates", {})
                                _sb_map = self.__dict__.get("_acl_stage_bufs")
                                while len(replays) >= max_cache:
                                    oldest = None
                                    if _acl_on:
                                        # Prefer evicting uncaptured 1-shot shapes before hot recorded ACLGraphs.
                                        for _rk, _rv in replays.items():
                                            if not getattr(_rv, "_cuda_graph", 0):
                                                oldest = _rk
                                                break
                                    if oldest is None:
                                        oldest = next(iter(replays))
                                    evicted = replays.pop(oldest)
                                    _rt.pop(oldest, None)
                                    if _sb_map is not None:
                                        _sb_map.pop(oldest, None)
                                    object.__getattribute__(
                                        self, "_captured_arities").pop(id(evicted), None)
                                    evicted.invalidate()
                                    evicted_any = True
                                if _acl_on and evicted_any:
                                    jt.gc()
                                replay = self._capture(metadata)
                                replays[key] = replay
                                if _acl_on:
                                    _rt[key] = (metadata, _cslots_ctx)
                            elif _acl_on and not _padded_unpadded_b:
                                replays[key] = replays.pop(key)
                        else:
                            replay = object.__getattribute__(self, "_replay")
                            if replay is None:
                                replay = self._capture(metadata)
                                object.__setattr__(self, "_replay", replay)
                                object.__setattr__(self, "_replay_key", key)
                            elif key != object.__getattribute__(self, "_replay_key"):
                                return object.__getattribute__(self, "_model")(
                                    *args, **kwargs)
                        result = self._invoke_step(replay, _call_primary, _call_positions, *_call_values, *_call_extra_kw)
                        if _padded_unpadded_b:
                            def _slice_padded(obj):
                                if isinstance(obj, tuple):
                                    return tuple(_slice_padded(x) for x in obj)
                                if isinstance(obj, list):
                                    return [_slice_padded(x) for x in obj]
                                if isinstance(obj, jt.Var) and obj.ndim >= 1 and int(obj.shape[0]) == _padded_target_b:
                                    return obj[:_padded_unpadded_b]
                                return obj
                            result = _slice_padded(result)
                    finally:
                        object.__setattr__(self, "_template", prev_template)
                        object.__setattr__(self, "_template_slots", prev_template_slots)
                        object.__setattr__(self, "_step_kw_names", prev_kw_names)
                        object.__setattr__(self, "_step_input_mode", prev_input_mode)
                    if (os.environ.get("JITTOR_VLLM_REPLAY_STATS") == "1"
                            and calls % 8 == 0):
                        print("REPLAY_STATS", calls, replay.stats,
                              replay._graph_refused, flush=True)
                    return result
        # Bounded ACLGraph replay for small uniform fresh prefills (tokens <= 2048).
        if (not args and kwargs.get("input_ids") is not None
                and kwargs.get("inputs_embeds") is None
                and kwargs.get("intermediate_tensors") is None
                and not any(name not in {"input_ids", "positions", "inputs_embeds", "intermediate_tensors"}
                            and value is not None for name, value in kwargs.items())
                and _acl_active(jt)
                and os.environ.get("JITTOR_VLLM_PREFILL_REPLAY", "1") != "0"):
            max_pf_toks = int(os.environ.get("JITTOR_VLLM_PREFILL_REPLAY_MAX_TOKENS", "256"))
            pf = _uniform_prefill_metadata_now(max_tokens=max_pf_toks)
            if pf is not None:
                pf_meta, uniform = pf
                ids = kwargs["input_ids"]
                if isinstance(ids, jt.Var) and int(ids.numel()) == uniform[0] * uniform[1]:
                    pf_vals = _metadata_tensors(pf_meta)
                    if len(pf_vals) == len(_METADATA_FIELDS):
                        from collections import OrderedDict
                        pf_replays = self.__dict__.get("_prefill_replays")
                        if pf_replays is None:
                            pf_replays = OrderedDict()
                            object.__setattr__(self, "_prefill_replays", pf_replays)
                        rkey = ("prefill", uniform[0], uniform[1])
                        max_pf_cache = max(1, int(os.environ.get("JITTOR_VLLM_PREFILL_REPLAY_CACHE", "1")))
                        entry = pf_replays.get(rkey)
                        if entry is None:
                            # Evict & invalidate older prefill ACLGraphs BEFORE capturing to keep HBM bounded.
                            evicted_pf = False
                            while len(pf_replays) >= max_pf_cache:
                                _, (old_rep, _) = pf_replays.popitem(last=False)
                                old_rep.invalidate()
                                evicted_pf = True
                            if evicted_pf:
                                jt.gc()
                            # Stamp uniform hint onto template copies so capture never syncs .numpy()
                            groups = [pf_meta] if isinstance(pf_meta, dict) else pf_meta
                            for g in groups:
                                for m in g.values():
                                    m._jittor_acl_uniform_prefill = uniform
                            call_args = (kwargs["input_ids"], kwargs.get("positions"), *pf_vals)
                            replay = self._capture_acl_prefill(pf_meta, call_args)
                            pf_replays[rkey] = (replay, pf_meta)
                            tmpl = pf_meta
                        else:
                            pf_replays.move_to_end(rkey)
                            replay, tmpl = entry
                            call_args = (kwargs["input_ids"], kwargs.get("positions"), *pf_vals)
                        prev_template = object.__getattribute__(self, "_template")
                        object.__setattr__(self, "_template", tmpl)
                        try:
                            return self._invoke_step(replay, *call_args)
                        finally:
                            object.__setattr__(self, "_template", prev_template)
            else:
                # Non-replayed (e.g. large 4096/8192-token) prefill: release cached prefill ACLGraph HBM.
                pf_replays = self.__dict__.get("_prefill_replays")
                if pf_replays:
                    for old_rep, _ in pf_replays.values():
                        old_rep.invalidate()
                    pf_replays.clear()
        return object.__getattribute__(self, "_model")(*args, **kwargs)

    def _prefill_call(self, args, kwargs):
        if (_acl_active(jt) or args or os.environ.get("JITTOR_VLLM_PREFILL_REPLAY", "1") == "0"
                or os.environ.get("JITTOR_VLLM_JITTOR_PREFILL_ATTENTION", "1") == "0"
                or os.environ.get("VLLM_BATCH_INVARIANT") == "1"
                or not object.__getattribute__(self, "_prefill_scope")
                or not object.__getattribute__(self, "_prefill_new_requests")
                or kwargs.get("input_ids") is None or kwargs.get("positions") is None
                or kwargs.get("inputs_embeds") is not None
                or kwargs.get("intermediate_tensors") is not None
                or any(name not in {"input_ids", "positions", "inputs_embeds", "intermediate_tensors"}
                       and value is not None for name, value in kwargs.items())):
            return None
        from vllm.forward_context import get_forward_context
        context = get_forward_context()
        metadata = context.attn_metadata
        if not isinstance(metadata, dict) or not metadata:
            return None
        ids, positions = kwargs["input_ids"], kwargs["positions"]
        tokens = int(ids.numel())
        use_cudnn_prefill = (
            os.environ.get("JITTOR_VLLM_CUDNN_PREFILL_ATTENTION", "1") != "0"
            and os.environ.get("VLLM_BATCH_INVARIANT") != "1"
        )
        max_replay_q = int(
            os.environ.get("JITTOR_VLLM_PREFILL_REPLAY_MAX_QUERY", "2048")
        )
        max_cudnn_q = (
            max_replay_q
            if use_cudnn_prefill
            else min(_MAX_NATIVE_PREFILL_QUERY, max_replay_q)
        )
        caches = []
        if tokens <= 0:
            return None
        for name, meta in metadata.items():
            actual = getattr(meta, "num_actual_tokens", None)
            seq_lens = getattr(meta, "seq_lens", None)
            slot_mapping = getattr(meta, "slot_mapping", None)
            block_table = getattr(meta, "block_table", None)
            qsl = getattr(meta, "query_start_loc", None)
            num_reqs = int(seq_lens.numel()) if seq_lens is not None else 0
            if (int(getattr(meta, "max_query_len", 0)) <= 1
                    or int(getattr(meta, "max_seq_len", 0)) != int(meta.max_query_len)
                    or actual is None or int(actual) != tokens
                    or num_reqs <= 0
                    or slot_mapping is None or int(slot_mapping.numel()) != tokens
                    or block_table is None or getattr(block_table, "ndim", 0) != 2
                    or int(block_table.shape[0]) != num_reqs
                    or qsl is None or int(qsl.numel()) != num_reqs + 1):
                return None
            layer = context.no_compile_layers.get(name)
            impl = getattr(layer, "impl", None)
            if not _plain_causal_decoder_eligible(impl, meta):
                return None
            cache = getattr(layer, "kv_cache", None)
            if (not isinstance(cache, jt.Var) or cache.ndim != 4
                    or str(cache.dtype) not in _PREFILL_REPLAY_DTYPES
                    or cache.device.type != "cuda"):
                return None
            if not _cuda_prefill_replay_layer_eligible(
                    impl, meta, cache, tokens, num_reqs,
                    use_cudnn_prefill, max_cudnn_q):
                return None
            caches.append(cache)
        values = _metadata_tensors(metadata)
        if len(values) != 4:
            return None
        key = (
            tuple(int(d) for d in ids.shape),
            tuple(int(d) for d in positions.shape),
            tuple(tuple(int(d) for d in v.shape) for v in values),
            tuple((int(meta.max_query_len), int(meta.max_seq_len))
                  for meta in metadata.values()),
            tuple((id(cache), _tensor_data_ptr(cache)) for cache in caches),
        )
        steps = object.__getattribute__(self, "_prefill_steps")
        owners = object.__getattribute__(self, "_prefill_cache_owners")
        if key not in steps:
            if len(steps) >= 8:
                oldest = next(iter(steps))
                evicted = steps.pop(oldest)
                object.__getattribute__(self, "_captured_arities").pop(id(evicted), None)
                evicted.invalidate()
                owners.pop(oldest)
            steps[key] = jt.capture_step(
                self._step,
                record=os.environ.get("JITTOR_VLLM_REPLAY_NO_DEVICE_GRAPH") != "1")
            owners[key] = tuple(caches)
        previous = object.__getattribute__(self, "_template")
        object.__setattr__(self, "_template", metadata)
        global _PURE_NEW_PREFILL_STEP
        prev_pure = _PURE_NEW_PREFILL_STEP
        _PURE_NEW_PREFILL_STEP = True
        try:
            for cache in caches:
                _flush_mirror_to_raw(cache)
                _kv_cache_physical(cache, allow_mirrored=True)
            result = self._invoke_step(steps[key], ids, positions, *values)
        except _UncapturablePrefillError:
            bad = steps.pop(key, None)
            owners.pop(key, None)
            if bad is not None:
                object.__getattribute__(self, "_captured_arities").pop(id(bad), None)
                bad.invalidate()
            return None
        finally:
            _PURE_NEW_PREFILL_STEP = prev_pure
            object.__setattr__(self, "_template", previous)
        # Python KV-update hooks do not run on a replay. Refresh the mirrors
        # owned by these layers before decode consumes the new prompt.
        for cache in caches:
            entry = _mirror_lookup(cache)
            if entry is not None:
                entry[2] = True
        return result

    def _step(self, input_ids, positions, seq_lens, block_table,
              slot_mapping, query_start_loc, *extra_args):
        import sys as _sys
        template = object.__getattribute__(self, "_template")
        step_kw_names = self.__dict__.get("_step_kw_names", ())
        n_kw = len(step_kw_names)
        if n_kw > 0:
            meta_extra = extra_args[:-n_kw]
            call_kw = dict(zip(step_kw_names, extra_args[-n_kw:]))
        else:
            meta_extra = extra_args
            call_kw = {}
        context = _sys.modules["vllm.forward_context"].get_forward_context()
        original_meta = context.attn_metadata
        original_slots = getattr(context, "slot_mapping", None)
        groups = [template] if isinstance(template, dict) else template
        template_metas = [m for group in groups for m in group.values()]
        has_gdn_side = any(getattr(m, "non_spec_state_indices_tensor", None) is not None
                           for m in template_metas)
        has_qsa_side = any(_is_qsa_side_meta(m) for m in template_metas)
        # Build canonical 1-to-1 map from every template metadata tensor id -> replay argument tensor
        all_meta_args = (seq_lens, block_table, slot_mapping, query_start_loc, *meta_extra)
        tmpl_tensors = _metadata_tensors(template)
        template_slots = self.__dict__.get("_template_slots", None)
        if template_slots is not None:
            tmpl_tensors = list(tmpl_tensors) + _context_slot_mapping_tensors(
                template_slots, {id(v) for v in tmpl_tensors}
            )
        legacy_synthetic = (len(tmpl_tensors) == 0 and len(meta_extra) == 0)
        if not legacy_synthetic and len(tmpl_tensors) != len(all_meta_args):
            raise RuntimeError(
                f"Replay metadata tensor count mismatch: template={len(tmpl_tensors)} args={len(all_meta_args)}"
            )
        repl_map = {id(v): arg for v, arg in zip(tmpl_tensors, all_meta_args)}
        step_b = int(input_ids.shape[0]) if getattr(input_ids, "ndim", 0) >= 1 else 0
        _is_acl_pure_decode = (
            _acl_active(jt)
            and not any(getattr(m, "_jittor_acl_uniform_prefill", None) is not None for m in template_metas)
            and not any(int(getattr(m, "num_prefills", 0) or 0) > 0 for m in template_metas)
        )
        cloned = []
        meta_clones = {}
        for group in groups:
            layer_metadata = {}
            for name, meta in group.items():
                mid = id(meta)
                item = meta_clones.get(mid)
                if item is None:
                    item = _copy.copy(meta)
                    if getattr(meta, "non_spec_state_indices_tensor", None) is not None:
                        for fname in _GDN_REPLAY_FIELDS:
                            v = getattr(meta, fname, None)
                            if isinstance(v, jt.Var) and id(v) in repl_map:
                                setattr(item, fname, repl_map[id(v)])
                    elif _is_ple_short_conv_decode_meta(meta):
                        for fname in _PLE_SC_FIELDS:
                            v = getattr(meta, fname, None)
                            if isinstance(v, jt.Var) and id(v) in repl_map:
                                setattr(item, fname, repl_map[id(v)])
                    elif _is_qsa_side_decode_meta(meta):
                        for fname in _QSA_SIDE_FIELDS:
                            v = getattr(meta, fname, None)
                            if isinstance(v, jt.Var) and id(v) in repl_map:
                                setattr(item, fname, repl_map[id(v)])
                    else:
                        for fname, fallback in (
                            ("seq_lens", seq_lens),
                            ("block_table", block_table),
                            ("slot_mapping", slot_mapping),
                            ("query_start_loc", query_start_loc),
                        ):
                            v = getattr(meta, fname, None)
                            setattr(item, fname, repl_map.get(id(v), fallback) if isinstance(v, jt.Var) else fallback)
                    if _is_acl_pure_decode:
                        item._acl_replay_pure_decode = True
                        if step_b > 0:
                            _orig_nat = getattr(item, "num_actual_tokens", None)
                            if _orig_nat is not None and int(_orig_nat) != step_b:
                                item.num_actual_tokens = step_b
                                if getattr(item, "num_decodes", None) is not None and int(item.num_decodes) > 0:
                                    item.num_decodes = step_b
                                if getattr(item, "num_decode_tokens", None) is not None and int(item.num_decode_tokens) > 0:
                                    item.num_decode_tokens = step_b
                                if getattr(item, "num_reqs", None) is not None and int(item.num_reqs) > 0:
                                    item.num_reqs = step_b
                                # Proactive padded capture only runs for uniform KV keys; forbid
                                # _acl_decode_attention from re-deriving skewed per-request buckets
                                # from padded length=1 dummy slots.
                                if hasattr(item, "block_table") and not _is_qsa_side_decode_meta(item):
                                    item._jittor_acl_decode_buckets = False
                                if getattr(item, "_jittor_acl_seq_lens_upper", None) is not None:
                                    item._jittor_acl_seq_lens_upper = None
                    meta_clones[mid] = item
                layer_metadata[name] = item
            cloned.append(layer_metadata)
        def _map_slot_entry(v):
            if isinstance(v, jt.Var):
                if id(v) in repl_map:
                    return repl_map[id(v)]
                if not legacy_synthetic and _acl_active(jt) and has_gdn_side and not has_qsa_side:
                    # GDN has a second KV group but does not consume the
                    # generic context.slot_mapping. Its state indices are
                    # rebound through _GDN_REPLAY_FIELDS above. Keep the
                    # canonical mapping only for this GDN-only side entry.
                    return slot_mapping
                if not legacy_synthetic and _acl_active(jt):
                    # QSA and any other unmapped attention-group entry must
                    # fail closed on ACL. CUDA keeps the upstream-compatible
                    # fallback because this replay guard is ACL-specific.
                    raise RuntimeError("Unmapped context.slot_mapping tensor in replay")
                return slot_mapping
            return slot_mapping
        slot_src = template_slots if template_slots is not None else original_slots
        if isinstance(slot_src, dict):
            new_slots = {k: _map_slot_entry(v) for k, v in slot_src.items()}
        elif isinstance(slot_src, list):
            new_slots = [
                {k: _map_slot_entry(v) for k, v in g.items()}
                for g in slot_src
            ]
        else:
            new_slots = None
        context.attn_metadata = cloned[0] if isinstance(template, dict) else cloned
        if new_slots is not None:
            context.slot_mapping = new_slots
        first_m = next(iter(groups[0].values())) if groups and groups[0] else None
        collect_kv = (first_m is not None
                      and getattr(first_m, "_jittor_acl_uniform_prefill", None) is not None)
        kv_toks = [] if collect_kv else None
        prev_toks = _PREFILL_KV_TOKENS[0]
        if collect_kv:
            _PREFILL_KV_TOKENS[0] = kv_toks
        global _CAPTURED_SIDE_EFFECTS, _CAPTURED_SCATTER_TOKENS
        prev_effects = _CAPTURED_SIDE_EFFECTS
        prev_tokens = _CAPTURED_SCATTER_TOKENS
        effects = []
        scatter_tokens = {}
        _CAPTURED_SIDE_EFFECTS = effects
        _CAPTURED_SCATTER_TOKENS = scatter_tokens
        try:
            with jt.flag_scope(auto_graph_replay=0):
                _step_mode = self.__dict__.get("_step_input_mode", "ids")
                if _step_mode == "embeds":
                    out = object.__getattribute__(self, "_model")(
                        input_ids=None, positions=positions,
                        intermediate_tensors=None, inputs_embeds=input_ids,
                        **call_kw)
                else:
                    out = object.__getattribute__(self, "_model")(
                        input_ids=input_ids, positions=positions,
                        intermediate_tensors=None, **call_kw)
                if kv_toks:
                    effects.append(jt.concat(kv_toks, dim=0))
                if effects:
                    if _acl_active(jt) and len(effects) > 1:
                        eff_out = (jt.code(
                            [(1,)], ["int32"], list(effects),
                            cuda_header='#include "acl_runtime.h"',
                            cuda_src="aclrtMemsetAsync(out0_p, 4, 0, 4, acl_current_stream());",
                            backend="acl",
                        )[0],)
                    else:
                        eff_out = tuple(effects)
                    if isinstance(out, tuple):
                        arity = len(out)
                        packed = (*out, *eff_out)
                    else:
                        arity = -1
                        packed = (out, *eff_out)
                else:
                    arity = None
                    packed = out
                object.__setattr__(self, "_step_ran", True)
                object.__setattr__(self, "_step_arity", arity)
                flags = getattr(jt, "flags", None)
                if flags is not None and getattr(flags, "keep_graph", 0) == 2:
                    step_id = object.__getattribute__(self, "_active_step_id")
                    if step_id is not None:
                        object.__getattribute__(self, "_captured_arities")[step_id] = arity
                return packed
        finally:
            try:
                from . import acl_qwen4_qsa as _qsa_mod
                _qsa_mod._CACHE_DEP_TOKENS.clear()
            except Exception:
                pass
            _CAPTURED_SIDE_EFFECTS = prev_effects
            _CAPTURED_SCATTER_TOKENS = prev_tokens
            _PREFILL_KV_TOKENS[0] = prev_toks
            context.attn_metadata = original_meta
            if original_slots is not None:
                context.slot_mapping = original_slots


def _install_decode_replay():
    if os.environ.get("JITTOR_VLLM_DECODE_REPLAY", "1") == "0":
        return False
    import importlib
    from jittor.compat.transaction import set_attr as _set
    from .buffers import _native_cuda_active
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
        if (model is not None and not isinstance(model, _ReplayModel)
                and _native_cuda_active(jt)
                and getattr(model, "_jittor_qwen35_mode", None) not in ("eager", "graph")):
            config = getattr(self, "vllm_config", None)
            decode_scope = False
            prefill_scope = False
            if config is not None:
                parallel = config.parallel_config
                base_scope = (
                    os.environ.get("VLLM_BATCH_INVARIANT") != "1"
                    and parallel.tensor_parallel_size == 1
                    and parallel.pipeline_parallel_size == 1
                    and parallel.data_parallel_size == 1
                    and not getattr(parallel, "enable_dbo", False)
                    and config.speculative_config is None
                    and config.lora_config is None
                    and getattr(config.model_config, "runner_type", None) != "pooling"
                    and not getattr(self, "is_pooling_model", False)
                    and not getattr(model, "is_pooling_model", False)
                    and not config.model_config.is_encoder_decoder
                )
                decode_scope = base_scope
                if base_scope and os.environ.get("JITTOR_VLLM_PREFILL_REPLAY", "1") != "0":
                    prefill_scope = (
                        not config.cache_config.enable_prefix_caching
                        and not config.scheduler_config.enable_chunked_prefill
                        and config.model_config.quantization is None
                        and str(config.model_config.dtype) in _PREFILL_REPLAY_DTYPES
                    )
            if decode_scope or prefill_scope:
                object.__setattr__(
                    self, "model",
                    _ReplayModel(model, prefill_scope=prefill_scope, decode_scope=decode_scope))
        wrapped = getattr(self, "model", None)
        if isinstance(wrapped, _ReplayModel):
            scheduled = a[0] if a else k.get("scheduler_output")
            new = getattr(scheduled, "scheduled_new_reqs", ())
            pure_new = bool(new) and {request.req_id for request in new} == set(
                scheduled.num_scheduled_tokens)
            object.__setattr__(wrapped, "_prefill_new_requests", pure_new)
        flag_scope = getattr(jt, "flag_scope", None)
        if flag_scope is not None:
            with flag_scope(auto_graph_replay=0):
                return original_execute(self, *a, **k)
        return original_execute(self, *a, **k)

    _patch_model_runner_kv_helpers(module)
    _set(runner, "execute_model", execute_model)
    _set(runner, "_jittor_explicit_replay", True)
    if os.environ.get("JITTOR_VLLM_REPLAY_STATS") == "1":
        print("EXPLICIT_REPLAY_INSTALLED", flush=True)
    return True


