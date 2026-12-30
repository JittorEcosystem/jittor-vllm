"""Unquantized Kimi chunked-context Key packing, not query/cache insertion."""
from importlib import import_module

import jittor as jt

SCHEMA = 'fused_kimi_k3_mla_kv_concat(Tensor k_nope, Tensor k_pe, Tensor! k_out) -> ()'


from ._guards import (
    check_disjoint_outputs,
    core_nn_op,
    dtype_name,
    native_cuda,
    require_aligned_16_rows,
    require_native_cuda_tensors,
)


def _native_cuda():
    return native_cuda(jt)


def concat(k_nope, k_pe, k_out):
    tensors = (k_nope, k_pe, k_out)
    require_native_cuda_tensors(tensors, 'Kimi context concat requires native CUDA tensors',
        'Kimi context concat tensors must share a CUDA device', native_cuda_fn=_native_cuda, jittor_module=jt)
    dtype = dtype_name(k_nope)
    if dtype not in ('float16', 'bfloat16') or any(
            dtype_name(t) != dtype for t in tensors):
        raise NotImplementedError('Kimi context concat requires matching FP16/BF16 tensors')
    if len(k_nope.shape) != 3 or k_nope.shape[2] != 128:
        raise ValueError('k_nope must have [tokens,heads,128] shape')
    tokens, heads = (int(n) for n in k_nope.shape[:2])
    if tuple(k_pe.shape) != (tokens, 64):
        raise ValueError('k_pe must have [tokens,64] shape')
    if tuple(k_out.shape) != (tokens, heads, 192) or not k_out.is_contiguous():
        raise ValueError('k_out must be contiguous [tokens,heads,192]')
    if (k_nope.stride(2) != 1 or k_pe.stride(1) != 1
            or any(int(s) < 0 for t in tensors for s in t.stride())):
        raise NotImplementedError('Kimi context concat requires nonnegative strides and unit inner input stride')
    # Native packs vectors of eight 16-bit elements. Keep that alignment scope.
    require_aligned_16_rows(tensors, 'Kimi context concat requires Native 16-byte row alignment')
    check_disjoint_outputs(
        (k_out,), (k_nope, k_pe),
        'Kimi context output must not overlap either input',
        strided=True,
    )
    if not tokens or not heads:
        return None
    core_fn = core_nn_op('mla_concat', jt)
    if core_fn is not None and not any(getattr(t, 'requires_grad', False) for t in tensors):
        k_out.copy_(core_fn(k_nope, k_pe, broadcast_pe=True))
        return None
    import_module('jittor_vllm.cuda_kimi_context_concat').launch(k_nope, k_pe, k_out)
    return None
