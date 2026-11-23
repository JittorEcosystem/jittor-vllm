"""Native packed clamp precision, caller storage and actual class execution."""
import os
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SiluAndMulWithClamp

_defaults = run_path(str(Path(__file__).resolve().parents[1] /
                         'upstream/vllm/tests/kernels/allclose_default.py'))


def round_dtype(value, dtype):
    return torch.tensor(value, dtype=dtype, device='cpu').float().numpy()


def reference(x, limit, alpha, beta, dtype):
    d = x.shape[-1] // 2
    g = round_dtype(np.fmin(x[..., :d], np.float32(limit)), dtype)
    u = np.fmax(np.fmin(x[..., d:], np.float32(limit)), -np.float32(limit))
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        activated = round_dtype(g / (np.float32(1.) + np.exp(-g * np.float32(alpha))), dtype)
        return round_dtype(activated * (u + np.float32(beta)), dtype)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape,parameters,nonfinite', [
    ((2, 128), (7.,), False),
    ((3, 34), (7., 1.702, 1.), False),
    ((2, 2, 1026), (3., 1.25, -.375), False),
    ((2, 34), (7.,), True)])
def test_packed_values_and_original_output(dtype, shape, parameters, nonfinite):
    limit = parameters[0]
    alpha, beta = parameters[1:] or (1., 0.)
    d = shape[-1] // 2
    values = np.linspace(-20., 20., np.prod(shape), dtype=np.float32).reshape(shape)
    gate, up = values[..., :d], values[..., d:]
    up[...] = np.linspace(15., -15., up.size, dtype=np.float32).reshape(up.shape)
    gate[..., :8] = [-limit-.01, -limit, -1., 0., limit-.01, limit, limit+.01, 20.]
    up[..., :8] = [-limit-.01, -limit, -1., 0., limit-.01, limit, limit+.01, -20.]
    # Controlled counterexamples to incorrectly keeping SiLU in FP32 until
    # the final output cast. Each occurs in Native's vector branch as well.
    if shape == (2, 128):
        gate[0, 0], up[0, 0] = ((-1.984375, 1.5) if dtype == torch.float16 else (-2., 2.5))
    if nonfinite:
        gate[0, :6] = [np.nan, 2., np.inf, -np.inf, np.nan, 0.]
        up[0, :6] = [2., np.nan, np.inf, -np.inf, np.nan, np.inf]
    x = torch.tensor(values, dtype=dtype, device='cuda')
    output_shape = shape[:-1] + (d,)
    count = int(np.prod(output_shape))
    # Native's vector path uses aligned stores; scalar widths can test offset1.
    offset = 16 if d == 64 else 1
    backing = torch.full((count+2*offset,), -99., dtype=dtype, device='cuda')
    out = backing[offset:offset+count].view(output_shape)
    alias = out.view(-1)
    pointers = [t.data_ptr() for t in (x, out, backing)]
    atol, rtol = _defaults['get_default_atol'](out), _defaults['get_default_rtol'](out)
    with set_current_vllm_config(VllmConfig()):
        layer = SiluAndMulWithClamp(limit, alpha=alpha, beta=beta, compile_native=False)
    for step in range(2):
        before = x.float().cpu().numpy().copy()
        expected = reference(before, limit, alpha, beta, dtype)
        if step == 0:
            assert torch.ops._C.silu_and_mul_with_clamp(out, x, *parameters) is None
        else:
            # The double neighbor must narrow to exact FP32 before checking
            # the low-dtype limit; also exercise the public ABI keyword names.
            assert torch.ops._C.silu_and_mul_with_clamp(
                result=out, input=x, limit=limit+1e-8, alpha=alpha, beta=beta) is None
        consumed = out.float() + 1
        actual = out.float().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=True)
        np.testing.assert_allclose(consumed.cpu().numpy(), expected+1, atol=atol, rtol=rtol, equal_nan=True)
        np.testing.assert_array_equal(alias.float().cpu().numpy(), actual.reshape(-1))
        parent = backing.float().cpu().numpy()
        assert np.all(parent[:offset] == -99.) and np.all(parent[offset+count:] == -99.)
        np.testing.assert_array_equal(parent[offset:offset+count], actual.reshape(-1))
        np.testing.assert_array_equal(x.float().cpu().numpy(), before)
        assert [t.data_ptr() for t in (x, out, backing)] == pointers
        if step == 0 and shape == (2, 128) and dtype != torch.float32:
            target = -.35986328125 if dtype == torch.float16 else -.59375
            assert actual[0, 0] == target
            g, u = before[0, 0], before[0, d]
            unrounded = round_dtype(g / (np.float32(1.) + np.exp(-g)) * u, dtype).item()
            assert unrounded != target
        class_output = layer.forward_cuda(x)
        torch.testing.assert_close(class_output, out, atol=0., rtol=0., equal_nan=True)
        root = os.environ.get('B1_OUT')
        if root:
            suffix = (str(dtype).split('.')[-1] + '_' + 'x'.join(map(str, shape)) +
                      '_' + str(nonfinite) + '_' + str(step) + '.npy')
            for name, value in (('input', before), ('output', actual),
                                ('class', class_output.float().cpu().numpy())):
                np.save(Path(root) / ('packed_clamp_' + name + '_' + suffix), value, allow_pickle=False)
        if step == 0:
            x.copy_(torch.tensor(np.ascontiguousarray(before * -.5), dtype=dtype, device='cuda'))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_empty_input_does_not_write_backing(dtype):
    x = torch.empty((0, 34), dtype=dtype, device='cuda')
    backing = torch.full((2,), -99., dtype=dtype, device='cuda')
    out = backing[1:1].view(0, 17)
    assert torch.ops._C.silu_and_mul_with_clamp(out, x, 7.) is None
    np.testing.assert_array_equal(backing.float().cpu().numpy(), [-99., -99.])


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_nonexact_limit_backend_acceptance_boundary(dtype):
    x = torch.tensor([[20., 20.]], dtype=dtype, device='cuda')
    out = torch.full((1, 1), -99., dtype=dtype, device='cuda')
    # Jittor tensors expose assign, as in the existing routing CUDA tests.
    # Native accepts this setting; the bounded Adapter rejects before writing.
    if hasattr(x, 'assign'):
        with pytest.raises(NotImplementedError, match='exactly representable'):
            torch.ops._C.silu_and_mul_with_clamp(out, x, 7.1)
        np.testing.assert_array_equal(out.float().cpu().numpy(), [[-99.]])
    else:
        assert torch.ops._C.silu_and_mul_with_clamp(out, x, 7.1) is None
        assert torch.isfinite(out).all()
    np.testing.assert_array_equal(x.float().cpu().numpy(), [[20., 20.]])
