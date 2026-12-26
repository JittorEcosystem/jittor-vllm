"""vLLM's private separate-K/V cache binding, using its pinned Triton op."""
from functools import lru_cache
from importlib import import_module
import inspect

import jittor as jt
from jittor.compat.transaction import TransactionConflict

from .indexer_gather import NAME as _INDEXER_GATHER_NAME, SCHEMA as _INDEXER_GATHER_SCHEMA, gather as gather_indexer_cache
from .indexer_cache import NAME as _INDEXER_NAME, SCHEMA as _INDEXER_SCHEMA, write as write_indexer_cache
from .ds_mla_cache import REFERENCE_NAME as _DS_NAME, REFERENCE_SCHEMA as _DS_SCHEMA, concat_and_cache as concat_ds_cache
from .mla_query import concat_mla_q
from .mla_cache_gather import NAME as _GATHER_NAME, SCHEMA as _GATHER_SCHEMA, gather as gather_cache


_NAME = "reshape_and_cache_flash"
_SCHEMA = ("reshape_and_cache_flash(Tensor key, Tensor value, Tensor! key_cache, "
           "Tensor! value_cache, Tensor slot_mapping, str kv_cache_dtype, "
           "Tensor k_scale, Tensor v_scale) -> ()")


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def _dtype(tensor):
    return str(tensor.dtype).removeprefix('torch.')


@lru_cache(maxsize=1)
def _upstream():
    module = import_module('vllm.v1.attention.ops.triton_reshape_and_cache_flash')
    function = module.triton_reshape_and_cache_flash
    expected = ('key', 'value', 'key_cache', 'value_cache', 'slot_mapping',
                'kv_cache_dtype', 'k_scale', 'v_scale')
    if tuple(inspect.signature(function).parameters) != expected:
        raise RuntimeError('vLLM Triton reshape-and-cache signature changed')
    return function


def reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping,
                            kv_cache_dtype, k_scale, v_scale):
    # In auto mode Native and the pinned Triton kernel ignore scale values.
    # Quantization requires a separate contract; never silently discard it.
    if kv_cache_dtype != 'auto':
        raise NotImplementedError('Jittor vLLM cache binding supports only unquantized auto KV')
    tensors = (key, value, key_cache, value_cache, slot_mapping)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('vLLM cache binding requires native CUDA tensors')
    if any(t.device != key.device for t in tensors):
        raise ValueError('vLLM cache tensors must use the same CUDA device')
    if _dtype(key) not in ('float32', 'float16', 'bfloat16') or any(
            _dtype(t) != _dtype(key) for t in (value, key_cache, value_cache)):
        raise NotImplementedError('vLLM cache binding requires matching unquantized dtypes')
    if len(key.shape) != 3 or tuple(value.shape) != tuple(key.shape):
        raise ValueError('key/value must share [tokens, heads, head_size] shape')
    if (len(key_cache.shape) != 4 or tuple(value_cache.shape) != tuple(key_cache.shape)
            or tuple(key_cache.shape[2:]) != tuple(key.shape[1:])
            or any(int(n) <= 0 for n in key_cache.shape)):
        raise ValueError('cache must have [blocks, block_size, heads, head_size] shape')
    if (len(slot_mapping.shape) != 1 or slot_mapping.shape[0] != key.shape[0]
            or _dtype(slot_mapping) != 'int64' or slot_mapping.stride(0) != 1):
        raise ValueError('slot_mapping must be contiguous int64 with one slot per token')
    heads, dim = (int(n) for n in key.shape[1:])
    if any(t.stride(2) != 1 or t.stride(1) != dim or t.stride(0) < heads*dim
           for t in (key, value)):
        raise NotImplementedError('cache binding requires packed input head rows')
    # The upstream kernel shares its cache strides between K and V. Accept
    # non-overlapping token-major or head-major rows, including packed K/V
    # split views with a gap between adjacent heads/tokens. Preserve offsets.
    strides = tuple(key_cache.stride())
    blocks, block_size, _, _ = (int(n) for n in key_cache.shape)
    block, token, head, last = strides
    token_major = head >= dim and token >= heads*head and block >= block_size*token
    head_major = token >= dim and head >= block_size*token and block >= heads*head
    if (tuple(value_cache.stride()) != strides or last != 1
            or not (token_major or head_major)):
        raise NotImplementedError('cache binding requires matching non-overlapping NHD/HND strides')
    if not isinstance(k_scale, jt.Var) or not isinstance(v_scale, jt.Var):
        raise TypeError('cache scales must be tensors')
    if int(key.shape[0]) == 0:
        return None
    # Slots are caller-owned metadata, as in Native: negative entries are
    # skipped; nonnegative entries must be in range and not race each other.
    # Direct stores into the provided views avoid cache copies/rebinding.
    _upstream()(key, value, key_cache, value_cache, slot_mapping,
                kv_cache_dtype, k_scale, v_scale)
    return None


def register(torch_module):
    """Register only this vLLM ABI under the public transactional Library."""
    namespaces = vars(torch_module.ops).get('_namespaces', {})
    namespace = namespaces.get('_C_cache_ops')
    if namespace is not None and any(name in vars(namespace).get('_ops', {})
                                     for name in (_NAME, 'concat_mla_q', _GATHER_NAME, _INDEXER_NAME, _INDEXER_GATHER_NAME, _DS_NAME)):
        raise TransactionConflict('vLLM cannot replace an existing cache operator')
    fragment = torch_module.library.Library('_C_cache_ops', 'FRAGMENT')
    if not getattr(fragment, '_transactional_registry', False):
        raise RuntimeError('vLLM cache registration requires an owned registry')
    fragment.define(_SCHEMA)
    fragment.impl(_NAME, reshape_and_cache_flash)
    fragment.define("concat_mla_q(Tensor ql_nope, Tensor q_pe, Tensor! q_out) -> ()")
    fragment.impl("concat_mla_q", concat_mla_q)
    fragment.define(_GATHER_SCHEMA)
    fragment.impl(_GATHER_NAME, gather_cache)
    fragment.define(_INDEXER_SCHEMA)
    fragment.impl(_INDEXER_NAME, write_indexer_cache)
    fragment.define(_INDEXER_GATHER_SCHEMA)
    fragment.impl(_INDEXER_GATHER_NAME, gather_indexer_cache)
    fragment.define(_DS_SCHEMA)
    fragment.impl(_DS_NAME, concat_ds_cache)
    return (_NAME, "concat_mla_q", _GATHER_NAME, _INDEXER_NAME, _INDEXER_GATHER_NAME, _DS_NAME)
