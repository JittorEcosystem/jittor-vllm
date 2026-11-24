"""Unquantized vLLM FA2 paged API, using the pinned upstream Triton op."""
from functools import lru_cache
from importlib import import_module
import hashlib
import inspect

import jittor as jt


_UPSTREAM_SOURCE_SHA256 = "7f622e55ccdbcee8f74e0eb9a20d42f42cd404feabda2a2939d76e0faa5f5b56"


@lru_cache(maxsize=1)
def _upstream():
    function = import_module(
        "vllm.v1.attention.ops.triton_unified_attention").unified_attention
    if hashlib.sha256(inspect.getsource(function).encode()).hexdigest() != _UPSTREAM_SOURCE_SHA256:
        raise RuntimeError("vLLM unified attention source changed")
    return function


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def attention(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal,
              window, alibi, softcap, out, table, *, seqused_k=None,
              fa_version=2, q_descale=None, k_descale=None, v_descale=None,
              **options):
    # Fail before touching output for features not covered by this binding.
    defaults = {"q_v": None, "dropout_p": 0.0, "deterministic": False,
                "return_attn_probs": False, "return_softmax_lse": False,
                "scheduler_metadata": None, "num_splits": 0,
                "output_scale": None, "s_aux": None, "cp_world_size": 1,
                "cp_rank": 0, "cp_tot_seqused_k": None, "mask_mod": None,
                "block_sparse_tensors": None, "aux_tensors": None,
                "aux_tensor_leading_dims": None, "dynamic_causal": None}
    if any(name not in defaults for name in options):
        raise TypeError("unexpected paged FlashAttention keyword")
    if (fa_version != 2 or alibi is not None or softcap not in (None, 0.0)
            or any(x is not None for x in (q_descale, k_descale, v_descale))
            or any((value is not None if defaults[name] is None else
                    not isinstance(value, (bool, int, float)) or value != defaults[name])
                   for name, value in options.items())):
        raise NotImplementedError("paged FlashAttention supports unquantized FA2 without modifiers")
    window = (-1, -1) if window is None else tuple(window)
    if len(window) != 2 or any(type(n) is not int for n in window):
        raise ValueError("paged FlashAttention window must contain two integers")
    if not isinstance(causal, bool):
        raise NotImplementedError("paged FlashAttention requires boolean causal")
    # The pinned unified op uses window[0]+1 for its causal left window.
    # It cannot express arbitrary asymmetric/bidirectional FA2 windows.
    if window != (-1, -1) and not (
            causal and -1 <= window[0] <= 2**31 - 2 and window[1] == 0):
        raise NotImplementedError("paged FlashAttention supports global or causal left windows")
    if cu_k is not None or seqused_k is None:
        raise ValueError("paged FlashAttention requires seqused_k, not cu_seqlens_k")
    capability = jt.capability.accelerator("cuda")
    tensors = (q, k, v, cu_q, seqused_k, table) + (() if out is None else (out,))
    if (not capability.enabled or capability.evidence.get("build_backend") != "cuda"
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors)):
        raise NotImplementedError("paged FlashAttention requires native CUDA tensors")
    if any(t.device != q.device for t in tensors):
        raise ValueError("paged FlashAttention tensors must share one CUDA device")
    if (_dtype(q) not in ("float16", "bfloat16")
            or any(_dtype(t) != _dtype(q) for t in (k, v))):
        raise NotImplementedError("paged FlashAttention requires matching FP16/BF16 QKV")
    if (len(q.shape) != 3 or len(k.shape) != 4 or tuple(v.shape) != tuple(k.shape)
            or any(int(n) <= 0 for t in (q, k) for n in t.shape)
            or q.shape[2] != k.shape[3] or q.shape[1] % k.shape[2]
            or q.shape[2] % 8 or q.shape[2] > 256):
        raise ValueError("invalid paged QKV shape or GQA head ratio")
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
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError("paged FlashAttention currently requires contiguous tensors")
    if out is not None and (tuple(out.shape) != tuple(q.shape) or _dtype(out) != _dtype(q)):
        raise ValueError("paged FlashAttention output must match query shape and dtype")
    if out is not None:
        start, stop = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
        for t in tensors[:-1]:
            other = t.data_ptr()
            if start < other + t.numel() * t.element_size() and other < stop:
                raise ValueError("paged FlashAttention output must not overlap input")
    # Metadata values must describe valid query prefixes and in-range pages,
    # exactly as required by the Native kernel. Do not copy or transpose KV.
    function = _upstream()
    if out is None:
        import torch
        out = torch.empty_like(q)
    else:
        # A caller may still have lazy readers of this backing (e.g. clone).
        # External Triton stores are not in that graph: finish old reads first.
        jt.sync_all(True)
    function(q=q, k=k, v=v, out=out, cu_seqlens_q=cu_q,
             max_seqlen_q=max_q, seqused_k=seqused_k, max_seqlen_k=max_k,
             softmax_scale=q.shape[2] ** -0.5 if scale is None else float(scale),
             causal=causal, window_size=window, block_table=table, softcap=0.0,
             q_descale=None, k_descale=None, v_descale=None)
    if causal:
        # The shared upstream kernel assumes Q <= K; FA2 also defines Q > K.
        # Restore only rows with no visible keys, without scanning/copying KV.
        _clear_empty_rows(out, cu_q, seqused_k, max_q)
    return out


def _clear_empty_rows(out, offsets, lengths, max_query_len):
    from .cuda_flash_attn_paged import clear_empty_rows
    clear_empty_rows(out, offsets, lengths, max_query_len)
