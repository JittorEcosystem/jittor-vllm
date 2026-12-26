"""Unquantized Kimi chunked-context Key packing, not query/cache insertion."""
from importlib import import_module

import jittor as jt

SCHEMA = 'fused_kimi_k3_mla_kv_concat(Tensor k_nope, Tensor k_pe, Tensor! k_out) -> ()'


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def concat(k_nope, k_pe, k_out):
    tensors = (k_nope, k_pe, k_out)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('Kimi context concat requires native CUDA tensors')
    if any(t.device != k_nope.device for t in tensors):
        raise ValueError('Kimi context concat tensors must share a CUDA device')
    dtype = str(k_nope.dtype).removeprefix('torch.')
    if dtype not in ('float16', 'bfloat16') or any(
            str(t.dtype).removeprefix('torch.') != dtype for t in tensors):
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
    for t in tensors:
        if t.numel() and (t.data_ptr() % 16 or any(int(s) % 8 for s in t.stride()[:-1])):
            raise NotImplementedError('Kimi context concat requires Native 16-byte row alignment')
    regions = []
    for t in tensors:
        lo = t.data_ptr()
        span = 0 if not t.numel() else 1 + sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))
        regions.append((lo, lo + span*t.element_size()))
    lo, hi = regions[2]
    if any(lo < hi and a < b and lo < b and a < hi for a,b in regions[:2]):
        raise ValueError('Kimi context output must not overlap either input')
    if not tokens or not heads:
        return None
    import_module('jittor_vllm.cuda_kimi_context_concat').launch(k_nope, k_pe, k_out)
    return None
