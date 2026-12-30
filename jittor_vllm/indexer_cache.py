"""Pinned vLLM DSA indexer quantized-byte cache writer, not an FP8 Tensor API."""
from importlib import import_module
import jittor as jt

from ._guards import (
    core_nn_op,
    dtype_name,
    is_root_contiguous_var,
    require_native_cuda_tensors,
    require_valid_distinct_slots,
)

NAME = 'indexer_k_quant_and_cache'
SCHEMA = ('indexer_k_quant_and_cache(Tensor k, Tensor! kv_cache, '
          'Tensor slot_mapping, int quant_block_size, str kv_cache_dtype) -> ()')


def write(k, kv_cache, slot_mapping, quant_block_size, kv_cache_dtype):
    tensors = (k, kv_cache, slot_mapping)
    require_native_cuda_tensors(tensors, 'Indexer byte writer requires native CUDA tensors',
        'Indexer tensors must share a CUDA device', jittor_module=jt)
    if dtype_name(k) != 'bfloat16' or dtype_name(kv_cache) != 'uint8':
        raise NotImplementedError('Indexer writer supports BF16 keys and opaque uint8 cache')
    if not isinstance(kv_cache_dtype,str):
        raise TypeError('Indexer kv_cache_dtype must be a string')
    if type(quant_block_size) is not int or quant_block_size != 128 or kv_cache_dtype != 'ue8m0':
        raise NotImplementedError('Indexer writer supports quant_block_size128 and ue8m0 only')
    if len(k.shape) != 2 or int(k.shape[1]) != 128 or not k.is_contiguous():
        raise ValueError('Indexer keys must be contiguous [tokens,128]')
    if (len(kv_cache.shape) != 3 or int(kv_cache.shape[0]) < 1
            or int(kv_cache.shape[1]) not in (1,4,64) or int(kv_cache.shape[2]) != 132):
        raise ValueError('Indexer cache must be [blocks,1|4|64,132]')
    blocks, page, _ = map(int, kv_cache.shape)
    s0,s1,s2 = map(int, kv_cache.stride())
    if (s2 != 1 or s1 != 132 or s0 < page*132 or s0 % 4):
        raise NotImplementedError('Indexer cache needs packed inner bytes and nonoverlapping aligned blocks')
    if (tuple(slot_mapping.shape) != (int(k.shape[0]),)
            or dtype_name(slot_mapping) != 'int64' or not slot_mapping.is_contiguous()):
        raise ValueError('Indexer slots must be contiguous int64 with one entry per key')
    import torch
    if torch.cuda.get_device_capability(k.device) < (8,9):
        raise NotImplementedError('Indexer byte writer requires CUDA SM89 or newer')
    ptr = kv_cache.data_ptr()
    if ptr % 4:
        raise NotImplementedError('Indexer cache base must be FP32 aligned')
    stop = ptr + (blocks - 1) * s0 + page * 132
    for t in (k, slot_mapping):
        lo = t.data_ptr()
        hi = lo + t.numel() * t.element_size()
        if ptr < hi and lo < stop:
            raise ValueError('Indexer cache must not overlap read inputs')
    if not int(k.shape[0]):
        return None
    # Native treats negative slots as padding. Duplicate/positive-out-of-range
    # writes race or escape allocation there; reject before any external store.
    require_valid_distinct_slots(
        slot_mapping, blocks * page,
        'Indexer nonnegative slots must be unique and in range',
    )
    if not bool(jt.isfinite(k).all().item()):
        raise NotImplementedError('Indexer byte writer currently requires finite keys')
    core_fn = core_nn_op('quantize_and_cache_indexer', jt)
    if core_fn is not None and is_root_contiguous_var(kv_cache):
        core_fn(
            k, kv_cache, slot_mapping,
            quant_block_size=128, scale_mode='ue8m0', inplace=True,
        )
        return None
    # Preserve eager ordering for pending clones/readers of caller-owned cache.
    # No cache clone, layout conversion, rebinding or Framework FP8 allocation.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_indexer_cache').launch(k,kv_cache,slot_mapping)
    return None
