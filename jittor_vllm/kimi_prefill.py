"""Pinned Kimi unquantized prefill Key/cache ABI, including GPT-J RoPE."""
from importlib import import_module

import jittor as jt

SCHEMA = ('fused_kimi_k3_mla_key_concat_kv_cache_insert(Tensor! q, Tensor k_nope, '
          'Tensor k_pe, Tensor kv_c_normed, Tensor! k_out, Tensor! k_cache, '
          'Tensor slot_mapping, int cache_block_size, Tensor? position_ids=None, '
          'Tensor? cos_sin_cache=None) -> ()')


from ._guards import (
    check_disjoint_outputs,
    core_nn_op,
    dtype_name,
    is_root_contiguous_var,
    native_cuda,
    require_aligned_16_rows,
    require_native_cuda_tensors,
    validate_kimi_cache_and_slots,
    validate_kimi_rope_indices,
    validate_kimi_rope_metadata,
)


def _native_cuda():
    return native_cuda(jt)


def prefill(q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping,
            cache_block_size, position_ids=None, cos_sin_cache=None):
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('position_ids and cos_sin_cache must be provided together')
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    require_native_cuda_tensors(tensors, 'Kimi prefill requires native CUDA tensors',
        'Kimi prefill tensors must share a CUDA device', native_cuda_fn=_native_cuda, jittor_module=jt, reference=k_nope)
    dtype = dtype_name(k_nope)
    if dtype not in ('float16', 'bfloat16') or any(
            dtype_name(t) != dtype for t in tensors[:6]):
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
    validate_kimi_cache_and_slots(
        k_cache, slot_mapping, cache_block_size, tokens,
        cache_message='Kimi prefill cache must have [blocks,block_size,576] shape',
        slots_message='Kimi prefill slots must be contiguous int64 [tokens]',
    )
    if (any(int(s) < 0 for t in tensors for s in t.stride())
            or k_nope.stride(2) != 1 or k_pe.stride(1) != 1
            or k_cache.stride(2) != 1 or k_cache.stride(1) < 576
            or k_cache.stride(0) < cache_block_size*k_cache.stride(1)):
        raise NotImplementedError('Kimi prefill requires unit inner inputs and non-overlapping cache rows')
    # Native's uint4 copies require eight-half row alignment. Query is not
    # read or modified in the accepted no-RoPE branch.
    require_aligned_16_rows(tensors[1:6], 'Kimi prefill requires Native 16-byte row alignment')
    if position_ids is not None:
        _rope_metadata(q, position_ids, cos_sin_cache, tokens)
        outputs = (q, k_out, k_cache)
        inputs = (k_nope, k_pe, kv_c_normed, slot_mapping, position_ids, cos_sin_cache)
    else:
        outputs = (k_out, k_cache)
        inputs = (q, k_nope, k_pe, kv_c_normed, slot_mapping)
    check_disjoint_outputs(outputs, inputs, 'Kimi prefill outputs must not overlap inputs or each other', strided=True)
    if not tokens:
        return None
    if position_ids is not None:
        # Validate compact metadata before mutating any query/output/cache.
        validate_kimi_rope_indices(
            position_ids, slot_mapping, cos_sin_cache, k_cache, cache_block_size, 'Kimi prefill')
        import_module('jittor_vllm.cuda_kimi_prefill').launch_rope(
            q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping,
            cache_block_size, position_ids, cos_sin_cache)
        return None
    # Nonnegative slots must be valid and distinct, as required by Native's
    # caller contract. Negative slots suppress only cache writes, never K.
    concat_fn = core_nn_op('mla_concat', jt)
    cache_fn = core_nn_op('mla_concat_and_cache', jt)
    if (concat_fn is not None and cache_fn is not None
            and is_root_contiguous_var(k_cache)
            and not any(getattr(t, 'requires_grad', False)
                        for t in (k_nope, k_pe, kv_c_normed, k_out, k_cache,
                                  slot_mapping))):
        if heads:
            k_out.copy_(concat_fn(k_nope, k_pe, broadcast_pe=True))
        cache_fn(kv_c_normed, k_pe, k_cache, slot_mapping, inplace=True)
        return None
    import_module('jittor_vllm.cuda_kimi_prefill').launch(
        k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping, cache_block_size)
    return None


def _rope_metadata(q, positions, table, tokens):
    validate_kimi_rope_metadata(
        q, positions, table, tokens, 'Kimi prefill',
        jittor_module=jt, stride_order=(1, 0),
    )
    if q.stride(2) != 1:
        raise NotImplementedError('Kimi prefill RoPE query requires unit inner stride')
    # Permit token-major, head-major and padded rows without self-overlap.
    if q.numel():
        span = 192
        for stride, size in sorted((int(s), int(n)) for s,n in zip(q.stride()[:2], q.shape[:2]) if int(n)>1):
            if stride < span:
                raise ValueError('Kimi prefill RoPE query rows must not overlap')
            span += (size-1)*stride
    require_aligned_16_rows((q,), 'Kimi prefill RoPE query requires Native 16-byte row alignment')
