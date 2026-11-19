"""CUDA row selection and caller-owned storage for vLLM batched RMSNorm."""
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('shape', [(3, 17), (3, 2, 5, 17)])
def test_distinct_weight_rows_preserve_storage(dtype, shape):
    # Each token has the same activation; only the OUTERMOST weight row varies.
    # These exactly representable values also avoid backend RNG differences.
    values = np.tile(np.arange(17, dtype=np.float32) / 16 - .5,
                     int(np.prod(shape)) // 17).reshape(shape)
    weights = np.stack([np.full(17, n / 4, dtype=np.float32) for n in (1, 3, 5)])
    x = torch.tensor(values, dtype=dtype, device='cuda')
    w = torch.tensor(weights, dtype=dtype, device='cuda')
    backing = torch.full((int(np.prod(shape)) + 2,), 23, dtype=dtype, device='cuda')
    out = backing[1:-1].view(shape)
    alias = out.view(-1)
    pointer = out.data_ptr()
    reference = torch.empty_like(x)
    for i in range(shape[0]):
        ops.rms_norm(reference[i], x[i], w[i], 1e-6)
    assert ops.rms_norm(out, x, w, 1e-6) is None
    assert out.data_ptr() == pointer
    assert out.dtype == dtype and out.is_cuda
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    torch.testing.assert_close(alias, reference.reshape(-1), rtol=0, atol=0)
    torch.testing.assert_close(x, torch.tensor(values, dtype=dtype, device='cuda'), rtol=0, atol=0)
    torch.testing.assert_close(w, torch.tensor(weights, dtype=dtype, device='cuda'), rtol=0, atol=0)
    assert backing[0].item() == 23 and backing[-1].item() == 23


@pytest.mark.parametrize('shape,weight_shape,out_shape', [
    ((4, 8), (3, 8), (4, 8)),
    ((4, 8), (4, 7), (4, 8)),
    ((4, 8), (4, 8), (2, 2, 8)),
])
def test_invalid_batched_weight_does_not_write_output(shape, weight_shape, out_shape):
    x = torch.ones(shape, device='cuda')
    w = torch.ones(weight_shape, device='cuda')
    out = torch.full(out_shape, 23., device='cuda')
    with pytest.raises(RuntimeError):
        ops.rms_norm(out, x, w, 1e-6)
    assert bool((out == 23).all().item())
