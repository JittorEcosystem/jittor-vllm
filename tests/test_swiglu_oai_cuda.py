"""Interleaved activation values, Native precision and caller storage on CUDA."""
import os
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SwigluOAIAndMul

_defaults = run_path(str(Path(__file__).resolve().parents[1] /
                         'upstream/vllm/tests/kernels/allclose_default.py'))


def reference(x, alpha, limit, dtype):
    """Independent host oracle for the pinned CUDA formula, one final cast."""
    g = np.fmin(x[..., ::2], np.float32(limit))
    u = np.fmax(np.fmin(x[..., 1::2], np.float32(limit)), -np.float32(limit))
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        value = ((u + np.float32(1.)) * g) / (
            np.float32(1.) + np.exp(-g * np.float32(alpha)))
    return torch.tensor(value, dtype=dtype, device='cpu').float().numpy()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape,parameters,nonfinite', [
    ((2, 128), (), False),
    ((3, 34), (1.25, 3.), False),
    ((2, 2, 1026), (2., 7.), False),
    ((2, 34), (), True)])
def test_interleaved_values_and_original_output(dtype, shape, parameters, nonfinite):
    alpha, limit = parameters or (1.702, 7.)
    values = np.linspace(-20., 20., np.prod(shape), dtype=np.float32).reshape(shape)
    # Different gate/up sequences distinguish interleaved from packed layout.
    values[..., 1::2] = np.linspace(15., -15., values[..., 1::2].size,
                                  dtype=np.float32).reshape(values[..., 1::2].shape)
    values.reshape(-1)[:16] = [-limit-.01, -limit-.01, -limit, -limit,
                              -1., -1., 0., 0., limit-.01, limit-.01,
                              limit, limit, limit+.01, limit+.01, 20., -20.]
    if nonfinite:
        values.reshape(-1)[:12] = [np.nan, 2., 2., np.nan, np.inf, np.inf,
                                   -np.inf, -np.inf, np.nan, np.nan, 0., np.inf]
    x = torch.tensor(values, dtype=dtype, device='cuda')
    output_shape = shape[:-1] + (shape[-1] // 2,)
    count = int(np.prod(output_shape))
    backing = torch.full((count+2,), -99., dtype=dtype, device='cuda')
    out = backing[1:-1].view(output_shape)
    alias = out.view(-1)
    pointers = [t.data_ptr() for t in (x, out, backing)]
    rtol = _defaults['get_default_rtol'](out)
    atol = _defaults['get_default_atol'](out)
    with set_current_vllm_config(VllmConfig()):
        layer = SwigluOAIAndMul(alpha=alpha, limit=limit)
    for step in range(2):
        before = x.float().cpu().numpy().copy()
        expected = reference(before, alpha, limit, dtype)
        assert torch.ops._C.swigluoai_and_mul(out, x, *parameters) is None
        consumed = out.float() + 1
        actual = out.float().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=True)
        np.testing.assert_allclose(consumed.cpu().numpy(), expected+1, atol=atol, rtol=rtol, equal_nan=True)
        np.testing.assert_array_equal(alias.float().cpu().numpy(), actual.reshape(-1))
        parent = backing.float().cpu().numpy()
        assert parent[0] == parent[-1] == -99.
        np.testing.assert_array_equal(parent[1:-1], actual.reshape(-1))
        np.testing.assert_array_equal(x.float().cpu().numpy(), before)
        assert [t.data_ptr() for t in (x, out, backing)] == pointers
        class_output = layer.forward_cuda(x)
        torch.testing.assert_close(class_output, out, atol=0., rtol=0., equal_nan=True)
        root = os.environ.get('B1_OUT')
        if root:
            np.save(Path(root) / ('swiglu_input_' + str(dtype).split('.')[-1] + '_' +
                    'x'.join(map(str, shape)) + '_' + str(nonfinite) + '_' + str(step) + '.npy'),
                    before, allow_pickle=False)
            np.save(Path(root) / ('swiglu_' + str(dtype).split('.')[-1] + '_' +
                    'x'.join(map(str, shape)) + '_' + str(nonfinite) + '_' + str(step) + '.npy'),
                    actual, allow_pickle=False)
            np.save(Path(root) / ('swiglu_class_' + str(dtype).split('.')[-1] + '_' +
                    'x'.join(map(str, shape)) + '_' + str(nonfinite) + '_' + str(step) + '.npy'),
                    class_output.float().cpu().numpy(), allow_pickle=False)
        if step == 0:
            x.copy_(torch.tensor(np.ascontiguousarray(before * -.5), dtype=dtype, device='cuda'))
