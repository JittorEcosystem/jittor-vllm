"""Frozen CUDA group quantization, output aliases and immediate consumers."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm import _custom_ops


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('group', [64, 128])
def test_group_quantization_values_storage_and_reuse(dtype, group):
    data = np.random.default_rng(461).standard_normal((4, group*2)).astype(np.float32)*13.75
    data[0] = 0.
    data[1] = np.resize(np.array([127., -127., .5, -.5, 1.5, -1.5, 63.5, -63.5], np.float32), group*2)
    data[3, :group] *= 1e-15; data[3, group:] = -0.
    x = torch.tensor(data, dtype=dtype, device='cuda')
    parents = [torch.full((x.numel()+16,), -99, dtype=torch.int8, device='cuda'),
               torch.full((8+16,), -99., dtype=torch.float32, device='cuda')]
    q, scales = parents[0][8:-8].view(4, group*2), parents[1][8:-8].view(4, 2)
    aliases = [q.view(-1), scales.view(-1)]
    pointers = [t.data_ptr() for t in (x, q, scales, *parents, *aliases)]
    for step in range(2):
        source = x.float().cpu().numpy().copy()
        assert torch.ops._C.per_token_group_quant_int8(x, q, scales, group, 1e-10, -128., 127.) is None
        consumer = q.float() * scales.repeat_interleave(group, dim=1)
        actual_q = q.cpu().numpy().copy(); actual_s = scales.cpu().numpy().copy()
        expected_s = np.maximum(np.max(np.abs(source.reshape(4, 2, group)), axis=-1), np.float32(1e-10)) / np.float32(127.)
        expected_q = np.trunc(np.clip(source / np.repeat(expected_s, group, axis=1), -128., 127.))
        # Retain the fixed official numerical tolerances. Additional exact
        # checks cover the zero groups, unit-scale truncation and visibility.
        np.testing.assert_allclose(actual_q, expected_q, atol=.15, rtol=.15)
        np.testing.assert_allclose(actual_s, expected_s, atol=0., rtol=1e-6)
        assert np.isfinite(actual_s).all() and (actual_s > 0).all()
        row = 1 if step == 0 else 2
        np.testing.assert_array_equal(actual_q[row], np.trunc(source[row]))
        np.testing.assert_array_equal(consumer.cpu().numpy(), actual_q.astype(np.float32)*np.repeat(actual_s, group, axis=1))
        np.testing.assert_array_equal(x.float().cpu().numpy(), source)
        for alias, parent, actual in zip(aliases, parents, (actual_q, actual_s)):
            np.testing.assert_array_equal(alias.cpu().numpy(), actual.reshape(-1))
            full = parent.cpu().numpy()
            np.testing.assert_array_equal(full[:8], -99); np.testing.assert_array_equal(full[-8:], -99)
            np.testing.assert_array_equal(full[8:-8], actual.reshape(-1))
        assert [t.data_ptr() for t in (x, q, scales, *parents, *aliases)] == pointers
        if os.environ.get('B1_OUT'):
            for name, array in [('input', source), ('q', actual_q), ('scale', actual_s)]:
                np.save(Path(os.environ['B1_OUT'])/f'{dtype}_{group}_{step}_{name}.npy', array, allow_pickle=False)
        if step == 0: x.copy_(torch.tensor(data[::-1].copy(), dtype=dtype, device='cuda'))
