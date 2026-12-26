"""Private None-weight RMSNorm, original output storage and real IR layer path."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import vllm.kernels  # Register the unchanged IR provider implementations.
from vllm import _custom_ops as ops, ir
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape,epsilon', [((3, 2048), 1e-6), ((2, 3, 17), 1e-5)])
def test_none_matches_unit_weight_and_preserves_caller_output(dtype, shape, epsilon):
    values = np.linspace(-3., 4., np.prod(shape), dtype=np.float32).reshape(shape)
    x = torch.tensor(values, dtype=dtype, device='cuda')
    unit = torch.ones(shape[-1], dtype=dtype, device=x.device)
    count = int(np.prod(shape))
    offset = 16 if shape[-1] == 2048 else 1
    backing = torch.full((count+2*offset,), -19., dtype=dtype, device='cuda')
    out = backing[offset:offset+count].view(shape)
    alias = out.view(-1)
    pointers = [t.data_ptr() for t in (x, out, backing)]
    # The same tolerance used by the unchanged IR provider test.
    tolerance = ir.ops.rms_norm.get_tolerance(dtype)
    with set_current_vllm_config(VllmConfig()):
        layer = RMSNorm(shape[-1], eps=epsilon, has_weight=False, dtype=dtype)
    assert not layer.has_weight and not layer.pass_weight
    for step in range(2):
        before = x.float().cpu().numpy().copy()
        scale = np.float32(1.) / np.sqrt(
            np.mean(before * before, axis=-1, keepdims=True, dtype=np.float32) + np.float32(epsilon))
        expected = torch.tensor(before * scale, dtype=dtype, device='cpu').float().numpy()
        assert ops.rms_norm(out, x, None, epsilon) is None
        consumed = out.float() + 1
        actual = out.float().cpu().numpy()
        np.testing.assert_allclose(actual, expected, **tolerance)
        np.testing.assert_allclose(consumed.cpu().numpy(), expected+1, **tolerance)
        np.testing.assert_array_equal(alias.float().cpu().numpy(), actual.reshape(-1))
        parent = backing.float().cpu().numpy()
        assert np.all(parent[:offset] == -19.) and np.all(parent[offset+count:] == -19.)
        np.testing.assert_array_equal(parent[offset:offset+count], actual.reshape(-1))
        np.testing.assert_array_equal(x.float().cpu().numpy(), before)
        assert [t.data_ptr() for t in (x, out, backing)] == pointers
        unit_output = torch.empty_like(x)
        assert ops.rms_norm(unit_output, x, unit, epsilon) is None
        torch.testing.assert_close(out, unit_output, atol=0., rtol=0.)
        # Force the actual no-weight class through this provider, without
        # selecting the plain expression or adding any fused residual call.
        with ir.ops.rms_norm.set_priority(['vllm_c']):
            class_output = layer(x)
        torch.testing.assert_close(class_output, out, atol=0., rtol=0.)
        root = os.environ.get('B1_OUT')
        if root:
            suffix = str(dtype).split('.')[-1] + '_' + 'x'.join(map(str, shape)) + '_' + str(step) + '.npy'
            for name, value in (('input', before), ('output', actual),
                                ('unit', unit_output.float().cpu().numpy()),
                                ('class', class_output.float().cpu().numpy())):
                np.save(Path(root) / ('weightless_rmsnorm_' + name + '_' + suffix), value, allow_pickle=False)
        if step == 0:
            x.copy_(torch.tensor(np.ascontiguousarray(before * -.5), dtype=dtype, device='cuda'))
