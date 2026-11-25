"""DSV4 original CUDA kernel: values, ties, live outputs and launch rejection."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.fused_moe.router import dsv4_topk as module


def array(tensor):
    return tensor.cpu().numpy().copy()


def reference(raw, bias, scale):
    scores = np.empty_like(raw)
    linear = raw > 20
    scores[linear] = np.sqrt(raw[linear])
    scores[~linear] = np.sqrt(np.log(np.float32(1) + np.exp(raw[~linear])))
    ids = np.argsort(-(scores + bias), axis=1, kind='stable')[:, :6]
    selected = np.take_along_axis(scores, ids, axis=1)
    denominator = selected.sum(axis=1, keepdims=True)
    weights = selected * (np.float32(scale) / np.where(denominator > 0, denominator, 1))
    return weights, ids


@pytest.mark.parametrize('experts', [256, 384])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.uint32, torch.int64])
@pytest.mark.parametrize('scale', [0., 1.5, -1.25])
def test_selection_values_and_live_storage(experts, index_dtype, scale):
    raw = np.random.default_rng(4213 + experts).normal(size=(9, experts)).astype(np.float32)
    raw[0] = 0.
    raw[1] = -1000.
    raw[2] = np.linspace(-30, 30, experts, dtype=np.float32)
    raw[3] = 20.
    raw[8] = -10.
    raw[8, :8] = 3.
    bias = np.linspace(-.01, .01, experts, dtype=np.float32)
    bias[:8] = 0.
    backing = torch.full((raw.size + 6,), -91., dtype=torch.float32, device='cuda')
    logits = backing[3:-3].view(raw.shape)
    logits.copy_(torch.tensor(raw, device='cuda'))
    bias_backing = torch.full((experts + 4,), -92., dtype=torch.float32, device='cuda')
    correction = bias_backing[2:-2]
    correction.copy_(torch.tensor(bias, device='cuda'))
    aliases = [logits.view(-1), correction.view(-1)]
    inputs = [logits, correction, backing, bias_backing]
    pointers = [t.data_ptr() for t in inputs + aliases]
    before = [array(t) for t in inputs]
    old_readers = [t.clone() for t in inputs]
    weights, ids = module.dsv4_topk(logits, correction, index_dtype, scale)
    consumer = weights + 1.
    actual_weights, actual_ids = array(weights), array(ids)
    expected_weights, expected_ids = reference(raw, bias, scale)
    np.testing.assert_array_equal(actual_ids, expected_ids.astype(actual_ids.dtype))
    np.testing.assert_allclose(actual_weights, expected_weights, rtol=2e-5, atol=2e-5)
    assert np.isfinite(actual_weights).all()
    assert weights.dtype == torch.float32 and ids.dtype == index_dtype
    assert tuple(weights.shape) == tuple(ids.shape) == (9, 6)
    assert weights.device == ids.device == logits.device
    next_weights, next_ids = module.dsv4_topk(logits, correction, index_dtype, scale)
    assert next_weights.data_ptr() != weights.data_ptr()
    assert next_ids.data_ptr() != ids.data_ptr()
    np.testing.assert_array_equal(array(next_weights), actual_weights)
    np.testing.assert_array_equal(array(next_ids), actual_ids)
    np.testing.assert_array_equal(array(weights), actual_weights)
    np.testing.assert_array_equal(array(ids), actual_ids)
    np.testing.assert_array_equal(array(consumer), actual_weights + 1.)
    for tensor, previous, reader in zip(inputs, before, old_readers):
        np.testing.assert_array_equal(array(tensor).view(np.uint32), previous.view(np.uint32))
        np.testing.assert_array_equal(array(reader).view(np.uint32), previous.view(np.uint32))
    for alias, previous in zip(aliases, before[:2]):
        np.testing.assert_array_equal(array(alias), previous.reshape(-1))
    assert pointers == [t.data_ptr() for t in inputs + aliases]
    if os.environ.get('B1_OUT'):
        stem = f'dsv4_{experts}_{index_dtype}_{scale}'
        for name, value in [('weights', actual_weights), ('ids', actual_ids),
                            ('input', before[0]), ('bias', before[1])]:
            np.save(Path(os.environ['B1_OUT']) / (stem + '_' + name + '.npy'), value, allow_pickle=False)


@pytest.mark.parametrize('experts', [256, 384])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.uint32, torch.int64])
def test_empty_batch_shape_dtype_and_device(experts, index_dtype):
    logits = torch.empty((0, experts), dtype=torch.float32, device='cuda')
    bias = torch.zeros(experts, dtype=torch.float32, device='cuda')
    weights, ids = module.dsv4_topk(logits, bias, index_dtype, 1.5)
    assert tuple(weights.shape) == tuple(ids.shape) == (0, 6)
    assert weights.dtype == torch.float32 and ids.dtype == index_dtype
    assert weights.device == ids.device == logits.device


@pytest.mark.parametrize('case', ['missing_block', 'missing_experts', 'duplicate_experts'])
def test_invalid_binding_rejected_before_output_write(case):
    logits = torch.ones((1, 256), dtype=torch.float32, device='cuda')
    bias = torch.zeros(256, dtype=torch.float32, device='cuda')
    weights = torch.full((1, 6), -77., dtype=torch.float32, device='cuda')
    ids = torch.full((1, 6), -88, dtype=torch.int32, device='cuda')
    aliases = [weights.view(-1), ids.view(-1)]
    tensors = [logits, bias, weights, ids, *aliases]
    pointers = [t.data_ptr() for t in tensors]
    before = [array(t) for t in tensors]
    args = [logits, bias, weights, ids, 1.5]
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False, num_warps=1)
    if case == 'missing_block':
        kwargs.pop('BLOCK_N')
    if case == 'missing_experts':
        kwargs.pop('NUM_EXPERTS')
    if case == 'duplicate_experts':
        args += [256, 256, False]
    with pytest.raises(TypeError):
        module._dsv4_topk_kernel[(1,)](*args, **kwargs)
    for tensor, previous in zip(tensors, before):
        np.testing.assert_array_equal(array(tensor), previous)
    assert pointers == [t.data_ptr() for t in tensors]
