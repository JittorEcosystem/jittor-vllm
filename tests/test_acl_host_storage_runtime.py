"""Exact native allocation/view contracts; requires an authorized ACL session.

Excluded before import from the Host suite. No fake holder or descriptor here.
These tests alone never qualify as Engine/model acceptance.
"""
import gc
import os
import weakref

import numpy as np
import pytest

pytestmark = pytest.mark.runtime


@pytest.fixture
def frontend():
    if not (os.environ.get('JT_BACKEND') == 'acl'
            and os.environ.get('JITTOR_VLLM_PLATFORM') == 'acl'):
        pytest.skip('requires the separately authorized exact-source ACL runtime')
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    assert namespace_owner(torch) is jt
    return jt, torch


def test_public_native_view_alias_writes_and_holder_lifetime(frontend):
    _, torch = frontend
    from jittor_vllm.acl_host_storage import host_array
    tensor = torch.zeros((2, 3), dtype=torch.int32, device='cpu')
    array = host_array(tensor)
    assert array.__array_interface__['data'][0] == tensor.data_ptr()
    array[:] = [[1, 2, 3], [4, 5, 6]]
    np.testing.assert_array_equal(tensor.numpy(), array)
    tensor.fill_(9)
    np.testing.assert_array_equal(array, np.full((2, 3), 9, dtype=np.int32))
    tensor[:, 1:3].copy_(torch.tensor([[7, 8], [5, 6]], dtype=torch.int32, device='cpu'))
    np.testing.assert_array_equal(host_array(tensor), [[9, 7, 8], [9, 5, 6]])
    holder = weakref.ref(tensor)
    del tensor
    gc.collect()
    assert holder() is not None  # The native DataView lease retains the holder.
    array[0, 0] = 11
    assert holder().numpy()[0, 0] == 11


def test_retained_view_keeps_old_allocation_after_public_data_rebind(frontend):
    _, torch = frontend
    from jittor_vllm.acl_host_storage import host_array
    tensor = torch.ones((2, 3), dtype=torch.int32, device='cpu')
    old = host_array(tensor)
    old_pointer = old.__array_interface__['data'][0]
    tensor.data = torch.full((2, 3), 8, dtype=torch.int32, device='cpu')
    current = host_array(tensor)
    assert current.__array_interface__['data'][0] != old_pointer
    np.testing.assert_array_equal(old, np.ones((2, 3), dtype=np.int32))
    np.testing.assert_array_equal(current, np.full((2, 3), 8, dtype=np.int32))
    del tensor
    gc.collect()
    old[:] = 4
    assert np.all(old == 4) and np.all(current == 8)
