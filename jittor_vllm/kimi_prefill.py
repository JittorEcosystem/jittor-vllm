"""Pinned Kimi unquantized prefill Key/cache ABI, no-RoPE branch only."""
from importlib import import_module

import jittor as jt

SCHEMA = ('fused_kimi_k3_mla_key_concat_kv_cache_insert(Tensor! q, Tensor k_nope, '
          'Tensor k_pe, Tensor kv_c_normed, Tensor! k_out, Tensor! k_cache, '
          'Tensor slot_mapping, int cache_block_size, Tensor? position_ids=None, '
          'Tensor? cos_sin_cache=None) -> ()')


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def prefill(q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping,
            cache_block_size, position_ids=None, cos_sin_cache=None):
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('position_ids and cos_sin_cache must be provided together')
    if position_ids is not None:
        raise NotImplementedError('Kimi prefill binding currently supports no-RoPE only')
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('Kimi prefill requires native CUDA tensors')
    if any(t.device != k_nope.device for t in tensors):
        raise ValueError('Kimi prefill tensors must share a CUDA device')
    dtype = str(k_nope.dtype).removeprefix('torch.')
    if dtype not in ('float16', 'bfloat16') or any(
            str(t.dtype).removeprefix('torch.') != dtype for t in tensors[:6]):
        raise NotImplementedError('Kimi prefill requires matching FP16/BF16 tensors')
    if len(k_nope.shape) != 3 or k_nope.shape[2] != 128:
        raise ValueError('k_nope must have [tokens,heads,128] shape')
    tokens, heads = (int(n) for n in k_nope.shape[:2])
    if (tuple(q.shape) != (tokens, heads, 192)
            or tuple(k_pe.shape) != (tokens, 64)
            or tuple(kv_c_normed.shape) != (tokens, 512)
            or not kv_c_normed.is_contiguous()
            or tuple(k_out.shape) != (tokens, heads, 192)
            or not k_out.is_contiguous()):
        raise ValueError('Kimi prefill query/key/latent/output shapes or packing differ from Native ABI')
    if (type(cache_block_size) is not int or cache_block_size <= 0
            or len(k_cache.shape) != 3 or k_cache.shape[0] < 1
            or tuple(k_cache.shape[1:]) != (cache_block_size, 576)):
        raise ValueError('Kimi prefill cache must have [blocks,block_size,576] shape')
    if (tuple(slot_mapping.shape) != (tokens,)
            or str(slot_mapping.dtype).removeprefix('torch.') != 'int64'
            or not slot_mapping.is_contiguous()):
        raise ValueError('Kimi prefill slots must be contiguous int64 [tokens]')
    if (any(int(s) < 0 for t in tensors for s in t.stride())
            or k_nope.stride(2) != 1 or k_pe.stride(1) != 1
            or k_cache.stride(2) != 1 or k_cache.stride(1) < 576
            or k_cache.stride(0) < cache_block_size*k_cache.stride(1)):
        raise NotImplementedError('Kimi prefill requires unit inner inputs and non-overlapping cache rows')
    # Native's uint4 copies require eight-half row alignment. Query is not
    # read or modified in the accepted no-RoPE branch.
    for t in tensors[1:6]:
        if t.numel() and (t.data_ptr() % 16 or any(int(s) % 8 for s in t.stride()[:-1])):
            raise NotImplementedError('Kimi prefill requires Native 16-byte row alignment')
    regions = []
    for t in tensors:
        lo = t.data_ptr()
        span = 0 if not t.numel() else 1 + sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))
        regions.append((lo, lo + span*t.element_size()))
    for i in (4, 5):
        lo, hi = regions[i]
        if any(i != j and lo < hi and a < b and lo < b and a < hi
               for j,(a,b) in enumerate(regions)):
            raise ValueError('Kimi prefill outputs must not overlap inputs or each other')
    if not tokens:
        return None
    # Nonnegative slots must be valid and distinct, as required by Native's
    # caller contract. Negative slots suppress only cache writes, never K.
    import_module('jittor_vllm.cuda_kimi_prefill').launch(
        k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping, cache_block_size)
    return None
