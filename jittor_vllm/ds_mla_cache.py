"""Fixed vLLM DS-MLA BF16 -> opaque 656-byte cache ABI, no RoPE."""
from importlib import import_module
import jittor as jt

from ._guards import (
    check_disjoint_outputs,
    core_nn_op,
    dtype_name as _dtype,
    is_root_contiguous_var,
    require_aligned_16_rows,
    require_native_cuda_tensors,
    require_nonoverlapping_3d_rows,
    require_valid_distinct_slots,
)

REFERENCE_NAME = 'concat_and_cache_mla'
REFERENCE_SCHEMA = ('concat_and_cache_mla(Tensor kv_c, Tensor k_pe, Tensor! kv_cache, '
                    'Tensor slot_mapping, str kv_cache_dtype, Tensor scale) -> ()')
FUSED_NAME = 'fused_kimi_k3_mla_key_concat_ds_mla_insert'
FUSED_SCHEMA = (FUSED_NAME + '(Tensor! q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, '
                'Tensor! k_out, Tensor! k_cache, Tensor slot_mapping, int cache_block_size, '
                'Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()')

DECODE_NAME = 'fused_kimi_k3_mla_decode_q_concat_ds_mla_insert'
DECODE_SCHEMA = (DECODE_NAME + '(Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, '
                 'Tensor k_pe, Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, '
                 'int cache_block_size, Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()')


def _cuda(tensors):
    require_native_cuda_tensors(tensors, 'DS-MLA requires native CUDA tensors',
        'DS-MLA tensors must share a CUDA device', jittor_module=jt)
    import torch
    if torch.cuda.get_device_capability(tensors[0].device) < (8, 9):
        raise NotImplementedError('DS-MLA E4M3 byte conversion requires SM89 or newer')


def _disjoint(outputs, inputs):
    check_disjoint_outputs(outputs, inputs, 'DS-MLA writable buffers must not overlap other tensors', strided=True)


def _metadata(latent, pe, cache, slots):
    if (len(slots.shape) != 1 or _dtype(slots) != 'int64' or not slots.is_contiguous()):
        raise ValueError('DS-MLA slots must be contiguous int64 [tokens]')
    tokens = int(slots.shape[0])
    if (_dtype(latent) != 'bfloat16' or len(latent.shape) != 2
            or int(latent.shape[0]) < tokens or int(latent.shape[1]) != 512
            or not latent.is_contiguous()):
        raise ValueError('DS-MLA latent must be contiguous BF16 [at least tokens,512]')
    if (_dtype(pe) != 'bfloat16' or len(pe.shape) != 2
            or int(pe.shape[0]) < tokens or int(pe.shape[1]) != 64
            or int(pe.stride(1)) != 1 or int(pe.stride(0)) < 64):
        raise ValueError('DS-MLA RoPE input must be BF16 [at least tokens,64] with unit inner stride')
    if (_dtype(cache) != 'uint8' or len(cache.shape) != 3
            or int(cache.shape[0]) < 1 or int(cache.shape[1]) < 1 or int(cache.shape[2]) != 656):
        raise ValueError('DS-MLA cache must be uint8 [blocks,page,656]')
    s0,s1,s2 = map(int,cache.stride())
    if s2 != 1 or s1 < 656 or s0 < int(cache.shape[1])*s1:
        raise NotImplementedError('DS-MLA cache rows and blocks must not overlap')
    require_aligned_16_rows(
        (latent, pe), 'DS-MLA inputs require Native 16-byte row alignment', axis=0,
    )
    if cache.data_ptr()%16 or s0%16 or s1%16:
        raise NotImplementedError('DS-MLA cache requires Native 16-byte row alignment')
    return tokens


def _values(latent, slots, cache, tokens):
    if not tokens:
        return
    # This small CPU copy validates metadata only; quantization/storage remain
    # native CUDA. Reject invalid/racing slots before either output is written.
    require_valid_distinct_slots(
        slots, lambda: int(cache.shape[0]) * int(cache.shape[1]),
        'DS-MLA active slots must be distinct and within the cache',
    )
    if not bool(jt.isfinite(latent[:tokens]).all().item()):
        raise NotImplementedError('DS-MLA byte writer currently requires finite latent values')


def concat_and_cache(latent, pe, cache, slots, kv_cache_dtype, scale):
    if kv_cache_dtype != 'fp8_ds_mla':
        raise NotImplementedError('concat_and_cache_mla currently supports only fp8_ds_mla')
    _cuda((latent,pe,cache,slots,scale))
    tokens = _metadata(latent,pe,cache,slots)
    if _dtype(scale) != 'float32' or tuple(scale.shape) != (1,) or not scale.is_contiguous():
        raise ValueError('DS-MLA scale argument must be CUDA FP32 [1]')
    # Native derives four dynamic scales and does not read scale in DS mode.
    _disjoint((cache,),(latent,pe,slots,scale))
    _values(latent,slots,cache,tokens)
    if tokens:
        core_fn = core_nn_op('quantize_and_cache_mla', jt)
        if (core_fn is not None and is_root_contiguous_var(cache)
                and int(latent.shape[0]) == tokens
                and int(pe.shape[0]) == tokens and pe.is_contiguous()):
            core_fn(latent, pe, cache, slots, quant_block_size=128, inplace=True)
            return None
        jt.sync_all(True)
        import_module('jittor_vllm.cuda_ds_mla_cache').launch(latent,pe,cache,slots,tokens)
    return None


def fused_insert(q, nope, pe, latent, out, cache, slots, cache_block_size,
                 position_ids=None, cos_sin_cache=None):
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('DS-MLA position and cosine/sine inputs must be paired')
    if position_ids is not None:
        raise NotImplementedError('DS-MLA fused writer currently supports no-RoPE only')
    tensors = (q,nope,pe,latent,out,cache,slots)
    _cuda(tensors)
    tokens = _metadata(latent,pe,cache,slots)
    if (type(cache_block_size) is not int or cache_block_size != int(cache.shape[1])):
        raise ValueError('DS-MLA cache_block_size must match cache page size')
    if (len(nope.shape) != 3 or int(nope.shape[0]) != tokens or int(nope.shape[2]) != 128):
        raise ValueError('DS-MLA key input must have [tokens,heads,128] shape')
    heads = int(nope.shape[1])
    if (any(_dtype(t) != 'bfloat16' for t in (q,nope,out))
            or tuple(q.shape) != (tokens,heads,192) or tuple(out.shape) != (tokens,heads,192)
            or tuple(latent.shape) != (tokens,512) or tuple(pe.shape) != (tokens,64)
            or not out.is_contiguous() or int(nope.stride(2)) != 1
            or any(int(s)<0 for t in tensors for s in t.stride())):
        raise ValueError('DS-MLA fused writer requires matching BF16 query/key/output shapes and packed output')
    require_aligned_16_rows((q, nope, out), 'DS-MLA fused rows require Native 16-byte alignment')
    _disjoint((out,cache),(q,nope,pe,latent,slots))
    _values(latent,slots,cache,tokens)
    if tokens:
        core_concat = core_nn_op('mla_concat', jt)
        core_qcache = core_nn_op('quantize_and_cache_mla', jt)
        if (core_concat is not None and core_qcache is not None
                and is_root_contiguous_var(cache)
                and nope.is_contiguous() and pe.is_contiguous()):
            out.copy_(core_concat(nope, pe, broadcast_pe=True))
            core_qcache(latent, pe, cache, slots, quant_block_size=128, inplace=True)
            return None
        jt.sync_all(True)
        import_module('jittor_vllm.cuda_ds_mla_cache').launch(latent,pe,cache,slots,tokens,nope,out)
    return None


def decode_insert(ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache,
                  slot_mapping, cache_block_size, position_ids=None, cos_sin_cache=None):
    """Bounded no-RoPE BF16 query concat and original DS byte cache writer."""
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('DS-MLA position and cosine/sine inputs must be paired')
    if position_ids is not None:
        raise NotImplementedError('DS-MLA decode currently supports no-RoPE only')
    tensors = (ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping)
    _cuda(tensors)
    tokens = _metadata(kv_c_normed,k_pe,k_cache,slot_mapping)
    if type(cache_block_size) is not int or cache_block_size != int(k_cache.shape[1]):
        raise ValueError('DS-MLA cache_block_size must match cache page size')
    if len(ql_nope.shape) != 3 or int(ql_nope.shape[0]) != tokens or int(ql_nope.shape[2]) != 512:
        raise ValueError('DS-MLA decode query must have [tokens,heads,512] shape')
    heads = int(ql_nope.shape[1])
    if (any(_dtype(t) != 'bfloat16' for t in (ql_nope,q_pe,mqa_q))
            or tuple(q_pe.shape) != (tokens,heads,64)
            or tuple(mqa_q.shape) != (tokens,heads,576)
            or tuple(kv_c_normed.shape) != (tokens,512) or tuple(k_pe.shape) != (tokens,64)
            or not mqa_q.is_contiguous()):
        raise ValueError('DS-MLA decode requires matching BF16 query/output and exact latent shapes')
    if tokens > (1 << 31)-1 or heads > 65535:
        raise NotImplementedError('DS-MLA decode query grid exceeds CUDA launch limits')
    require_nonoverlapping_3d_rows(
        (ql_nope, q_pe), 'DS-MLA decode query rows must not overlap',
    )
    if any(int(s)<0 for t in tensors for s in t.stride()):
        raise NotImplementedError('DS-MLA decode does not accept negative strides')
    require_aligned_16_rows(
        (ql_nope, q_pe, mqa_q), 'DS-MLA decode query rows require Native 16-byte alignment',
    )
    _disjoint((mqa_q,k_cache),(ql_nope,q_pe,kv_c_normed,k_pe,slot_mapping))
    _values(kv_c_normed,slot_mapping,k_cache,tokens)
    if tokens:
        core_concat = core_nn_op('mla_concat', jt)
        core_qcache = core_nn_op('quantize_and_cache_mla', jt)
        if (core_concat is not None and core_qcache is not None
                and is_root_contiguous_var(k_cache)
                and ql_nope.is_contiguous() and q_pe.is_contiguous()
                and k_pe.is_contiguous()):
            mqa_q.copy_(core_concat(ql_nope, q_pe, broadcast_pe=False))
            core_qcache(kv_c_normed, k_pe, k_cache, slot_mapping, quant_block_size=128, inplace=True)
            return None
        # Finish pending snapshots/expressions before either external write.
        jt.sync_all(True)
        import_module('jittor_vllm.cuda_ds_mla_cache').launch_decode(
            ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping,tokens)
    return None
