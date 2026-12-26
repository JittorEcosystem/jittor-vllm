"""Storage and lifetime contracts for the vLLM-owned CPU grammar mask."""
import gc
import sys
import types
import weakref

import numpy as np

from jittor_vllm.structured_output import (
    _CPUGrammarBitmask, patch_xgrammar_backend,
)


def test_allocated_rows_keep_writable_numpy_alias_and_independent_owner(monkeypatch):
    class Backend:
        vocab_size = 33

    calls = []

    def shape(rows, vocab):
        calls.append((rows, vocab))
        return rows, 2

    monkeypatch.setitem(sys.modules, 'xgrammar', types.SimpleNamespace(get_bitmask_shape=shape))
    module = types.SimpleNamespace(XgrammarBackend=Backend)
    assert patch_xgrammar_backend(module)
    assert not patch_xgrammar_backend(module)
    mask = Backend().allocate_token_bitmask(3)
    assert calls == [(3, 33)]
    assert mask.dtype == np.int32 and mask.shape == (3, 2)
    assert mask.flags.c_contiguous and mask.flags.writeable
    assert mask.base.flags.owndata
    alias = mask.numpy()
    assert np.shares_memory(mask, alias)
    mask[1:].fill_(np.array(7, dtype=np.int32))
    np.testing.assert_array_equal(alias, [[-1, -1], [7, 7], [7, 7]])
    alias[2, 1] = 19
    assert mask[2, 1] == 19
    second = Backend().allocate_token_bitmask(3)
    assert not np.shares_memory(mask, second)
    np.testing.assert_array_equal(second, np.full((3, 2), -1, np.int32))


def test_dlpack_consumer_pins_owner_until_final_release():
    mask = np.full((2, 2), -1, np.int32).view(_CPUGrammarBitmask)
    owner = mask.base
    owner_ref = weakref.ref(owner)
    pointer = mask.__array_interface__['data'][0]
    consumer = np.from_dlpack(mask)
    assert consumer.__array_interface__['data'][0] == pointer
    mask[1, 0] = 123
    assert consumer[1, 0] == 123
    del owner, mask
    gc.collect()
    assert owner_ref() is not None
    np.testing.assert_array_equal(consumer, [[-1, -1], [123, -1]])
    del consumer
    gc.collect()
    assert owner_ref() is None
