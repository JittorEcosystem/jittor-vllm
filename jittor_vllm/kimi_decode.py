"""Validated unquantized Kimi-K3 decode private ABI."""
from importlib import import_module
import jittor as jt


from ._guards import (
    check_disjoint_outputs,
    core_nn_op,
    dtype_name,
    is_root_contiguous_var,
    native_cuda,
    require_aligned_16_rows,
    require_native_cuda_tensors,
    require_nonoverlapping_3d_rows,
    validate_kimi_cache_and_slots,
    validate_kimi_rope_indices,
    validate_kimi_rope_metadata,
)


def _native_cuda():
    return native_cuda(jt)


def decode_concat_cache(ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache,
                        slot_mapping, cache_block_size, position_ids=None,
                        cos_sin_cache=None):
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('position_ids and cos_sin_cache must be provided together')
    tensors = (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache, slot_mapping)
    require_native_cuda_tensors(tensors, 'Kimi decode binding requires native CUDA tensors',
        'Kimi decode tensors must share a CUDA device', native_cuda_fn=_native_cuda, jittor_module=jt)
    dtype = dtype_name(ql_nope)
    if dtype not in ('float16', 'bfloat16') or any(dtype_name(t) != dtype for t in tensors[:6]):
        raise NotImplementedError('Kimi decode requires matching FP16/BF16 tensors')
    if len(ql_nope.shape) != 3 or ql_nope.shape[2] != 512:
        raise ValueError('ql_nope must have [tokens,heads,512] shape')
    tokens, heads = (int(n) for n in ql_nope.shape[:2])
    if (tuple(q_pe.shape) != (tokens, heads, 64)
            or tuple(kv_c_normed.shape) != (tokens, 512)
            or not kv_c_normed.is_contiguous()
            or tuple(k_pe.shape) != (tokens, 64)
            or tuple(mqa_q.shape) != (tokens, heads, 576)
            or not mqa_q.is_contiguous()):
        raise ValueError('Kimi decode query/latent/output shapes or packing differ from Native ABI')
    validate_kimi_cache_and_slots(
        k_cache, slot_mapping, cache_block_size, tokens,
        cache_message='Kimi cache must have [blocks,block_size,576] shape',
        slots_message='Kimi slots must be one contiguous int64 value per token',
    )
    require_nonoverlapping_3d_rows(
        (ql_nope, q_pe),
        'Kimi query inputs require non-overlapping unit-stride inner rows',
    )
    bs,ts,last = (int(s) for s in k_cache.stride())
    if (k_pe.stride(1) != 1 or k_pe.stride(0) < 64 or last != 1
            or ts < 576 or bs < cache_block_size*ts):
        raise NotImplementedError('Kimi cache/key positions require non-overlapping packed inner rows')
    # Native copies 8 half elements per uint4. Preserve that alignment scope.
    require_aligned_16_rows(tensors[:6], 'Kimi decode requires Native 16-byte row alignment')
    if position_ids is not None:
        validate_kimi_rope_metadata(
            ql_nope, position_ids, cos_sin_cache, tokens, 'Kimi decode', jittor_module=jt)
        inputs = (ql_nope, q_pe, kv_c_normed, k_pe, slot_mapping, position_ids, cos_sin_cache)
    else:
        inputs = (ql_nope, q_pe, kv_c_normed, k_pe, slot_mapping)
    check_disjoint_outputs(
        (mqa_q, k_cache), inputs,
        'Kimi decode outputs must not overlap inputs or each other',
        strided=True,
    )
    if not tokens:
        return None
    if position_ids is not None:
        # Compact metadata only; reject unsafe offsets/races before any store.
        validate_kimi_rope_indices(
            position_ids, slot_mapping, cos_sin_cache, k_cache, cache_block_size, 'Kimi decode')
        concat_fn = core_nn_op('mla_concat', jt)
        cache_fn = core_nn_op('mla_concat_and_cache', jt)
        if (concat_fn is not None and cache_fn is not None
                and is_root_contiguous_var(k_cache)
                and not any(getattr(t, 'requires_grad', False)
                            for t in (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q,
                                      k_cache, slot_mapping, position_ids,
                                      cos_sin_cache))):
            if heads:
                mqa_q.copy_(concat_fn(
                    ql_nope, q_pe, broadcast_pe=False,
                    positions=position_ids, cos_sin_cache=cos_sin_cache,
                    rotary_interleaved=True,
                ))
            cache_fn(
                kv_c_normed, k_pe, k_cache, slot_mapping,
                positions=position_ids, cos_sin_cache=cos_sin_cache,
                rotary_interleaved=True, inplace=True,
            )
            return None
        import_module('jittor_vllm.cuda_kimi_decode').launch_rope(
            ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping,
            cache_block_size,position_ids,cos_sin_cache)
        return None
    # Negative slots skip cache writes; valid nonnegative slots must be distinct
    # and in range, as required by the Native caller contract.
    concat_fn = core_nn_op('mla_concat', jt)
    cache_fn = core_nn_op('mla_concat_and_cache', jt)
    if (concat_fn is not None and cache_fn is not None
            and is_root_contiguous_var(k_cache)
            and not any(getattr(t, 'requires_grad', False) for t in tensors)):
        if heads:
            mqa_q.copy_(concat_fn(ql_nope, q_pe, broadcast_pe=False))
        cache_fn(kv_c_normed, k_pe, k_cache, slot_mapping, inplace=True)
        return None
    import_module('jittor_vllm.cuda_kimi_decode').launch(
        ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping,cache_block_size)
    return None
