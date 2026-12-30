"""Unquantized vLLM FA2 paged API, using the pinned upstream Triton op."""
from functools import lru_cache
from importlib import import_module
import hashlib
import math
from pathlib import Path

import jittor as jt

from ._guards import (
    byte_span,
    core_nn_op,
    dtype_name as _dtype,
    require_native_cuda_tensors,
    source_sha256,
    spans_overlap,
    strided_byte_span,
)


_UPSTREAM_SOURCE_SHA256 = "7f622e55ccdbcee8f74e0eb9a20d42f42cd404feabda2a2939d76e0faa5f5b56"


@lru_cache(maxsize=1)
def _upstream():
    function = import_module(
        "vllm.v1.attention.ops.triton_unified_attention").unified_attention
    if source_sha256(function) != _UPSTREAM_SOURCE_SHA256:
        raise RuntimeError("vLLM unified attention source changed")
    return function


def attention(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal,
              window, alibi, softcap, out, table, *, seqused_k=None,
              fa_version=2, q_descale=None, k_descale=None, v_descale=None,
              **options):
    # Fail before touching output for features not covered by this binding.
    return_lse = options.pop("return_softmax_lse", False)
    if type(return_lse) is not bool:
        raise NotImplementedError("paged FlashAttention requires boolean return_softmax_lse")
    defaults = {"q_v": None, "dropout_p": 0.0, "deterministic": False,
                "return_attn_probs": False,
                "scheduler_metadata": None, "num_splits": 0,
                "output_scale": None, "s_aux": None, "cp_world_size": 1,
                "cp_rank": 0, "cp_tot_seqused_k": None, "mask_mod": None,
                "block_sparse_tensors": None, "aux_tensors": None,
                "aux_tensor_leading_dims": None, "dynamic_causal": None}
    if any(name not in defaults for name in options):
        raise TypeError("unexpected paged FlashAttention keyword")
    if softcap in (None, 0.0):
        softcap = 0.0
    elif type(softcap) in (int, float) and softcap == 50:
        softcap = float(softcap)
    else:
        raise NotImplementedError("paged FlashAttention supports only softcap 50 or no cap")
    if (fa_version != 2 or alibi is not None
            or any(x is not None for x in (q_descale, k_descale, v_descale))
            or any((value is not None if defaults[name] is None else
                    not isinstance(value, (bool, int, float)) or value != defaults[name])
                   for name, value in options.items())):
        raise NotImplementedError("paged FlashAttention supports unquantized FA2 without modifiers")
    window = (-1, -1) if window is None else tuple(window)
    if len(window) != 2 or any(type(n) is not int for n in window):
        raise ValueError("paged FlashAttention window must contain two integers")
    if softcap and window != (-1, -1):
        raise NotImplementedError("paged FlashAttention softcap 50 requires a global window")
    if not isinstance(causal, bool):
        raise NotImplementedError("paged FlashAttention requires boolean causal")
    # The pinned unified op uses window[0]+1 for its causal left window.
    # It cannot express arbitrary asymmetric/bidirectional FA2 windows.
    if window != (-1, -1) and not (
            causal and -1 <= window[0] <= 2**31 - 2 and window[1] == 0):
        raise NotImplementedError("paged FlashAttention supports global or causal left windows")
    if cu_k is not None or seqused_k is None:
        raise ValueError("paged FlashAttention requires seqused_k, not cu_seqlens_k")
    tensors = (q, k, v, cu_q, seqused_k, table) + (() if out is None else (out,))
    require_native_cuda_tensors(tensors, "paged FlashAttention requires native CUDA tensors",
        "paged FlashAttention tensors must share one CUDA device", jittor_module=jt)
    if (_dtype(q) not in ("float16", "bfloat16")
            or any(_dtype(t) != _dtype(q) for t in (k, v))):
        raise NotImplementedError("paged FlashAttention requires matching FP16/BF16 QKV")
    if (len(q.shape) != 3 or len(k.shape) != 4 or tuple(v.shape) != tuple(k.shape)
            or any(int(n) <= 0 for t in (q, k) for n in t.shape)
            or q.shape[2] != k.shape[3] or q.shape[1] % k.shape[2]
            or q.shape[2] % 8 or q.shape[2] > 256):
        raise ValueError("invalid paged QKV shape or GQA head ratio")
    ratio = int(q.shape[1]) // int(k.shape[2])
    # Both capped routes use the same stable FP32 tanh before masking.
    use_derived = return_lse or softcap > 0
    if use_derived and ratio & (ratio - 1):
        raise NotImplementedError("paged FlashAttention LSE or softcap requires power-of-two GQA ratio")
    if (any(len(t.shape) != n or _dtype(t) != "int32"
            for t, n in ((cu_q, 1), (seqused_k, 1), (table, 2)))
            or seqused_k.shape[0] <= 0
            or cu_q.shape[0] != seqused_k.shape[0] + 1
            or table.shape[0] != seqused_k.shape[0]):
        raise ValueError("invalid paged int32 query offsets, used lengths or block table")
    if (not isinstance(max_q, int) or not isinstance(max_k, int)
            or max_q <= 0 or max_k <= 0 or max_q > q.shape[0]
            or max_k > table.shape[1] * k.shape[1]):
        raise ValueError("invalid paged maximum sequence lengths")
    if any(not t.is_contiguous() for t in tensors if t is not table) or (
            not table.is_contiguous() and not (return_lse and table.stride(1) == 1
                and table.stride(0) >= table.shape[1])):
        raise NotImplementedError("paged FlashAttention currently requires contiguous tensors")
    if out is not None and (tuple(out.shape) != tuple(q.shape) or _dtype(out) != _dtype(q)):
        raise ValueError("paged FlashAttention output must match query shape and dtype")
    if out is not None:
        out_span = byte_span(out)
        for t in tensors[:-1]:
            other_span = byte_span(t) if t.is_contiguous() else strided_byte_span(t)
            if spans_overlap(out_span, other_span):
                raise ValueError("paged FlashAttention output must not overlap input")
    # Metadata values must describe valid query prefixes and in-range pages,
    # exactly as required by the Native kernel. Do not copy or transpose KV.
    function = _upstream()
    if use_derived:
        _validate_lse_metadata(q, k, v, cu_q, seqused_k, table, max_q, max_k)
        eff_scale = q.shape[2] ** -0.5 if scale is None else float(scale)
        core_fn = core_nn_op("paged_attention_lse", jt) if math.isfinite(eff_scale) else None
        if core_fn is not None:
            res = core_fn(
                q, k, v, cu_q, seqused_k, table,
                scale=eff_scale,
                causal=causal,
                window_size=window,
                softcap=softcap,
                return_lse=return_lse,
                layout="nhd",
                out=out,
                check_bounds=False,
            )
            if out is not None:
                return (out, res[1]) if return_lse else out
            return res
        function = _lse_kernel()
    if out is None:
        import torch
        out = torch.empty_like(q)
    else:
        # A caller may still have lazy readers of this backing (e.g. clone).
        # External Triton stores are not in that graph: finish old reads first.
        jt.sync_all(True)
    extra = {"lse": None} if use_derived else {}
    if return_lse:
        import torch
        lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
        extra["lse"] = lse
    function(q=q, k=k, v=v, out=out, cu_seqlens_q=cu_q,
             max_seqlen_q=max_q, seqused_k=seqused_k, max_seqlen_k=max_k,
             softmax_scale=q.shape[2] ** -0.5 if scale is None else float(scale),
             causal=causal, window_size=window, block_table=table, softcap=softcap,
             q_descale=None, k_descale=None, v_descale=None, **extra)
    if causal and not use_derived:
        # The shared upstream kernel assumes Q <= K; FA2 also defines Q > K.
        # Restore only rows with no visible keys, without scanning/copying KV.
        _clear_empty_rows(out, cu_q, seqused_k, max_q)
    return (out, lse) if return_lse else out


def _clear_empty_rows(out, offsets, lengths, max_query_len):
    from .cuda_flash_attn_paged import clear_empty_rows
    clear_empty_rows(out, offsets, lengths, max_query_len)


@lru_cache(maxsize=1)
def _lse_kernel():
    # Guard both complete pinned files, including the JIT helpers used by our
    # licensed derivative. No runtime mutation of upstream modules/functions.
    for name, digest in (
        ("triton_unified_attention", "992a2bc892e2e2b43fbd3c8163816ccf7e97ced56cb542bd827adb0ddb2df9fa"),
        ("triton_attention_helpers", "8c730611e7b3c5fb7579ec7846d56a2ab7e348ce06b39136da22072ecc363c95"),
    ):
        module = import_module("vllm.v1.attention.ops." + name)
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise RuntimeError("vLLM paged LSE kernel source changed")
    from .cuda_flash_attn_lse import attention_lse
    return attention_lse


def _validate_lse_metadata(q, k, v, offsets, lengths, table, max_q, max_k):
    # Only compact index metadata is read on host. Q/K/V stay on device.
    # Check before allocating/writing outputs or loading an external kernel.
    import numpy as np
    if any(getattr(t, "requires_grad", False) for t in (q, k, v)):
        raise NotImplementedError("paged FlashAttention LSE supports inference only")
    # Native FA2 leaves LSE uninitialized for an entirely empty KV sequence;
    # reject that undefined LSE form, while supporting Q>K masked rows.
    starts = offsets.cpu().numpy().astype(np.int64)
    used = lengths.cpu().numpy()
    pages = table.cpu().numpy()
    if (starts[0] != 0 or starts[-1] != q.shape[0]
            or np.any(np.diff(starts) < 0) or np.any(np.diff(starts) > max_q)
            or np.any(used <= 0) or np.any(used > max_k)):
        raise ValueError("invalid paged FlashAttention LSE sequence metadata")
    for row, count in zip(pages, used):
        active = row[:(int(count) + int(k.shape[1]) - 1) // int(k.shape[1])]
        if np.any(active < 0) or np.any(active >= k.shape[0]):
            raise ValueError("invalid paged FlashAttention LSE page index")
