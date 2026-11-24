"""Hadacore storage boundaries; paired runs export exact Native CUDA values."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


SHAPES = [(3, width) for width in (1, 2, 8, 128, 256, 512, 1024, 4096, 32768)]
SHAPES += [(256, 1), (128,), (2, 2, 128)]


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape', SHAPES)
def test_hadacore_native_storage_contract(dtype, shape):
    count = int(np.prod(shape))
    values = (np.sin(np.arange(count, dtype=np.float32)) * 3
              + np.cos(np.arange(count, dtype=np.float32) * .17)).reshape(shape)
    backing = torch.full((count + 16,), -11., dtype=dtype, device='cuda')
    x = backing[8:-8].reshape(shape)
    x.copy_(torch.tensor(values, dtype=dtype, device='cuda'))
    alias = backing[8:-8].reshape(shape)
    input_ptr, backing_ptr = x.data_ptr(), backing.data_ptr()
    expected_input = torch.tensor(values, dtype=dtype, device='cuda')
    original = x
    for step in range(2):
        old = x.clone()  # Intentionally pending on Jittor at the call boundary.
        before = expected_input if step == 0 else previous
        pointer = x.data_ptr()
        y = ops.hadacore_transform(x)
        assert tuple(y.shape) == shape and y.dtype == dtype
        assert y.device == x.device
        assert (y.data_ptr() == pointer) == (count % 256 == 0)
        # A fresh CUDA consumer and every pre-existing view observe the result.
        assert np.isfinite(y.float().sum().item())
        torch.testing.assert_close(old, before, atol=0, rtol=0)
        if count % 256:
            torch.testing.assert_close(x, before, atol=0, rtol=0)
        else:
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        if shape[-1] == 1:
            torch.testing.assert_close(y, before, atol=0, rtol=0)
        torch.testing.assert_close(alias, original, atol=0, rtol=0)
        assert (original.data_ptr(), backing.data_ptr()) == (input_ptr, backing_ptr)
        torch.testing.assert_close(backing[:8], torch.full_like(backing[:8], -11.), atol=0, rtol=0)
        torch.testing.assert_close(backing[-8:], torch.full_like(backing[-8:], -11.), atol=0, rtol=0)
        root = os.environ.get('B1_OUT')
        if root:
            name = 'hadacore_' + str(dtype).split('.')[-1] + '_' + 'x'.join(map(str, shape)) + '_' + str(step)
            np.save(Path(root) / (name + '.npy'), y.float().cpu().numpy(), allow_pickle=False)
        # Materialize the expected old contents independently before the next mutation.
        previous = torch.tensor(y.float().cpu().numpy(), dtype=dtype, device='cuda')
        x = y


@pytest.mark.parametrize('case', ['out_of_place', 'noncontiguous', 'unaligned', 'dtype', 'width', 'empty', 'scalar'])
def test_adapter_rejects_unsupported_before_writing(case):
    jt = sys.modules.get('jittor')
    if jt is None or not isinstance(torch.empty(0), jt.Var):
        pytest.skip('Adapter rejection contract; Native unsupported behavior is not an oracle')
    base = torch.arange(272, dtype=torch.float32, device='cuda').to(torch.bfloat16)
    x = base[8:264].reshape(2, 128)
    if case == 'noncontiguous': x = x.T
    if case == 'unaligned': x = base[1:257].reshape(2, 128)
    if case == 'dtype': x = x.float()
    if case == 'width': x = base[:255].reshape(3, 85)
    if case == 'empty': x = base[:0].reshape(0, 128)
    if case == 'scalar': x = base[0].reshape(())
    old, original = x.clone(), base.clone()
    pointer = x.data_ptr()
    with pytest.raises((ValueError, NotImplementedError)):
        ops.hadacore_transform(x, inplace=case != 'out_of_place')
    assert x.data_ptr() == pointer
    torch.testing.assert_close(x, old, atol=0, rtol=0)
    torch.testing.assert_close(base, original, atol=0, rtol=0)
