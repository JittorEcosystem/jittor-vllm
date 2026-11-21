"""Packed KV layout/alias checks with explicit NumPy tensor transport doubles."""
from types import ModuleType, SimpleNamespace as NS
import sys

import numpy as np
import pytest

from jittor_vllm import acl_kv_cache as kv, flash_attn, buffers


@pytest.fixture
def arrays(monkeypatch):
    import jittor as jt
    import torch
    class Tensor(jt.Var):
        placement_backend = 2
        device_id = 0
        device = 'npu:0'
        def __init__(self, data): self.data = np.asarray(data)
        @property
        def shape(self): return self.data.shape
        @property
        def dtype(self): return self.data.dtype
        def stride(self): return tuple(n // self.data.itemsize for n in self.data.strides)
        def __getitem__(self, key): return Tensor(self.data[key])
        def __setitem__(self, key, value): self.data[key] = value.data
        def copy_(self, value):
            self.data[...] = value.data
            return self
        def cpu(self): return self
        def numpy(self): return self.data
        def reshape(self, shape): return Tensor(self.data.reshape(shape))
        def broadcast(self, shape): return Tensor(np.broadcast_to(self.data, shape))
        def transpose(self, *axes): return Tensor(self.data.transpose(axes))
    platform = ModuleType('jittor_vllm.acl_platform')
    platform._require_acl = lambda: 1
    monkeypatch.setitem(sys.modules, platform.__name__, platform)
    monkeypatch.setattr(jt, 'core', NS(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(jt, 'gather', lambda t, dim, idx: Tensor(np.take_along_axis(t.data, idx.data, axis=dim)), raising=False)
    monkeypatch.setattr(jt, 'stack', lambda ts, dim: Tensor(np.stack([t.data for t in ts], axis=dim)), raising=False)
    monkeypatch.setattr(torch, 'int32', np.int32, raising=False)
    monkeypatch.setattr(torch, 'tensor', lambda data, dtype, device: Tensor(np.array(data, dtype=dtype)), raising=False)
    return Tensor


def test_legacy_three_indices_produce_256_target():
    cache = np.zeros((4, 8, 16, 256), np.float16)
    key = np.zeros((1, 8, 128), np.float16)
    assert cache[0, 0, 0].shape == (256,)
    with pytest.raises(ValueError, match='broadcast'):
        cache[0, 0, 0] = key[0]


@pytest.mark.parametrize('layout', ['HND', 'NHD', 'layer_gap'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_write_preserves_original_strided_parent_and_both_kv_halves(arrays, layout, dtype):
    T = arrays
    if layout == 'HND':
        parent = np.full((4, 8, 16, 256), -7, dtype)
        view = parent
    elif layout == 'NHD':
        parent = np.full((4, 16, 8, 256), -7, dtype)
        view = parent.transpose(0, 2, 1, 3)
    else:
        parent = np.full((4, 3, 8, 16, 256), -7, dtype)
        view = parent[:, 1]
    before = parent.copy()
    cache = T(view)
    key = T(np.arange(3 * 8 * 128, dtype=np.float32).reshape(3, 8, 128).astype(dtype))
    value = T(-key.data)
    slots = T(np.array([2 * 16 + 15, 1 * 16, -1], np.int64))
    assert kv.write_packed(key, value, cache, slots) is cache
    assert np.shares_memory(cache.data, parent)
    expected = np.full_like(view, -7)
    for token, block, offset in [(0, 2, 15), (1, 1, 0)]:
        expected[block, :, offset, :128] = key.data[token]
        expected[block, :, offset, 128:] = value.data[token]
    np.testing.assert_array_equal(view, expected)
    assert not np.array_equal(before, parent)
    if layout == 'layer_gap':
        np.testing.assert_array_equal(parent[:, 0], before[:, 0])
        np.testing.assert_array_equal(parent[:, 2], before[:, 2])


def test_compact_reader_reorders_only_used_blocks_and_preserves_head_order(arrays):
    T = arrays
    data = np.arange(6 * 2 * 4 * 6, dtype=np.float32).reshape(6, 2, 4, 6)
    cache = T(data)
    query = T(np.zeros((3, 4, 3), np.float32))  # GQA:4 query heads /2 KV heads.
    canonical, table = kv.compact_for_attention(query, cache, T(np.array([5, 2], np.int32)),
        T(np.array([[4, 1], [4, 5]], np.int32)))
    assert canonical.shape == (2, 2, 4, 2, 3)  # Only physical blocks4,1 are needed.
    np.testing.assert_array_equal(table.data, [[0, 1], [0, 0]])
    for local, physical in enumerate([4, 1]):
        np.testing.assert_array_equal(canonical.data[local, 0], data[physical, :, :, :3].transpose(1, 0, 2))
        np.testing.assert_array_equal(canonical.data[local, 1], data[physical, :, :, 3:].transpose(1, 0, 2))
    np.testing.assert_array_equal(cache.data, data)


@pytest.mark.parametrize('bad', ['shape', 'dtype', 'ordinal', 'backend', 'slot_dtype', 'slot_oob'])
def test_bad_metadata_rejected_before_cache_mutation(arrays, bad):
    T = arrays
    cache = T(np.zeros((3, 2, 4, 6), np.float32))
    key = T(np.ones((1, 2, 3), np.float32)); value = T(key.data.copy())
    slots = T(np.array([0], np.int64))
    if bad == 'shape': cache = T(np.zeros((3, 3, 4, 6), np.float32))
    elif bad == 'dtype': value = T(value.data.astype(np.float16))
    elif bad == 'ordinal': key.device_id = 1
    elif bad == 'backend': cache.placement_backend = 0
    elif bad == 'slot_dtype': slots = T(np.array([0.0], np.float32))
    else: slots = T(np.array([12], np.int64))
    before = cache.data.copy()
    with pytest.raises((ValueError, RuntimeError, IndexError)):
        kv.write_packed(key, value, cache, slots)
    np.testing.assert_array_equal(cache.data, before)


def test_block_plan_rejects_unallocated_rows():
    with pytest.raises(IndexError): kv.block_plan([[3]], [1], 4, 3)
    with pytest.raises(ValueError): kv.block_plan([[0]], [5], 4, 3)


def test_non_acl_cache_write_keeps_original_provider(arrays, monkeypatch):
    import jittor as jt
    calls = []
    monkeypatch.setattr(buffers, '_acl_active', lambda _: False)
    monkeypatch.setattr(jt, 'nn', NS(reshape_and_cache=lambda *a, **k: calls.append((a, k))), raising=False)
    monkeypatch.setattr(jt, 'sync', lambda ts: calls.append('sync'), raising=False)
    key = arrays(np.zeros((1, 2, 3), np.float32)); cache = arrays(np.zeros((2, 2, 4, 6), np.float32))
    slots = arrays(np.array([0], np.int64))
    flash_attn.reshape_and_cache_kv_v1(key, key, cache, slots)
    assert calls[0] == ((key, key, cache, slots), {'slots': None})
    assert calls[1] == 'sync'


def test_non_acl_reader_and_legacy_5d_keep_original_provider(arrays, monkeypatch):
    import jittor as jt
    calls = []
    monkeypatch.setattr(buffers, '_acl_active', lambda _: False)
    monkeypatch.setattr(jt, 'nn', NS(paged_attention=lambda *a, **k: calls.append((a, k))), raising=False)
    q = arrays(np.zeros((1, 4, 3), np.float32))
    cache = arrays(np.zeros((2, 2, 4, 6), np.float32))
    starts = arrays(np.array([0, 1], np.int32)); lengths = arrays(np.array([1], np.int32))
    table = arrays(np.array([[1]], np.int32))
    flash_attn.flash_attn_varlen_paged(q, cache, starts, lengths, table, .5, True)
    assert calls[0] == ((q, cache, starts, lengths, table),
                        dict(scale=.5, causal=True, query_lengths=None, key_lengths=None))
    monkeypatch.setattr(buffers, '_acl_active', lambda _: True)
    legacy = arrays(np.zeros((2, 2, 4, 2, 3), np.float32))
    flash_attn.flash_attn_varlen_paged(q, legacy, starts, lengths, table, .5, True)
    assert calls[1][0][1] is legacy


def test_acl_router_uses_same_packed_cache_for_write_and_read(arrays, monkeypatch):
    import jittor as jt
    monkeypatch.setattr(buffers, '_acl_active', lambda _: True)
    calls = []
    monkeypatch.setattr(jt, 'sync', lambda ts: calls.append('sync'), raising=False)
    def attention(query, canonical, starts, lengths, table, **kwargs):
        calls.append((canonical, table))
        return query
    monkeypatch.setattr(jt, 'nn', NS(paged_attention=attention), raising=False)
    key = arrays(np.arange(12, dtype=np.float32).reshape(2, 2, 3))
    value = arrays(-key.data)
    cache = arrays(np.zeros((3, 2, 4, 6), np.float32))
    slots = arrays(np.array([8, 9], np.int64))
    flash_attn.reshape_and_cache_kv_v1(key, value, cache, slots)
    q = arrays(np.ones((2, 4, 3), np.float32))
    starts = arrays(np.array([0, 2], np.int32)); lengths = arrays(np.array([2], np.int32))
    table = arrays(np.array([[2]], np.int32))
    assert flash_attn.flash_attn_varlen_paged(q, cache, starts, lengths, table, .5, True) is q
    canonical, local = calls[-1]
    np.testing.assert_array_equal(canonical.data[0, 0, :2], key.data)
    np.testing.assert_array_equal(canonical.data[0, 1, :2], value.data)
    np.testing.assert_array_equal(local.data, [[0]])
    assert calls[0] == 'sync'
