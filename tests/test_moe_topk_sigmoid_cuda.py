"""Same-input sigmoid captures, repeated writes and original storage guards."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm import _custom_ops


CASES = [(6, 3, False, False, torch.int32, 1.),
         (8, 4, True, True, torch.int64, 2.5),
         (16, 8, False, False, torch.int32, -1.25),
         (192, 6, True, True, torch.int32, 0.),
         (257, 3, True, False, torch.int64, 1.),
         (1024, 3, False, True, torch.int64, 2.5)]


def run_case(dtype, experts, k, has_bias, renorm, idtype, scaling, bias_override=None):
    rows = 8
    data = np.random.default_rng(87).standard_normal((rows, experts)).astype(np.float32)
    data[1] = 0.; data[2] = np.nan; data[3] = np.inf; data[4] = -np.inf
    data[5, 0] = np.nan
    data[6] = np.linspace(-1000., 0., experts, dtype=np.float32)
    data[7] = np.arange(experts, dtype=np.float32) * 0.0001
    x = torch.tensor(data, dtype=dtype, device='cuda')
    bias = None
    if has_bias:
        b = np.linspace(-0.04, 0.06, experts, dtype=np.float32)
        if bias_override is not None: b[:] = bias_override
        bias = torch.tensor(b, dtype=torch.float32, device='cuda')
    pad = torch.tensor([True, False, False, False, False, False, False, True], dtype=torch.bool, device='cuda')
    parents = [torch.full((rows*k+4,), -99, dtype=d, device='cuda')
               for d in (torch.float32, idtype, torch.int32)]
    outputs = [t[2:-2].view(rows, k) for t in parents]
    aliases = [t.view(-1) for t in outputs]
    pointers = [t.data_ptr() for t in [x, *outputs, *parents]]
    for step in range(2):
        assert _custom_ops.topk_sigmoid(*outputs, x, renorm, bias, scaling, pad) is None
        consumer = outputs[0] + 1.
        arrays = [t.cpu().numpy().copy() for t in outputs]
        assert np.isfinite(arrays[0]).all()
        np.testing.assert_array_equal(arrays[1][[0, 7]], -1)
        np.testing.assert_array_equal(arrays[2], np.arange(rows, dtype=np.int32)[:, None] + rows*np.arange(k, dtype=np.int32)[None, :])
        if bias_override is None:
            for row in range(1, 7): assert len(set(arrays[1][row].tolist())) == k
        np.testing.assert_array_equal(consumer.cpu().numpy(), arrays[0] + 1.)
        if renorm:
            total = arrays[0].sum(axis=1)
            np.testing.assert_allclose(total[total != 0.], scaling, rtol=1e-6, atol=1e-6)
        for alias, parent, actual in zip(aliases, parents, arrays):
            np.testing.assert_array_equal(alias.cpu().numpy(), actual.reshape(-1))
            full = parent.cpu().numpy()
            np.testing.assert_array_equal(full[:2], -99)
            np.testing.assert_array_equal(full[-2:], -99)
            np.testing.assert_array_equal(full[2:-2], actual.reshape(-1))
        assert [t.data_ptr() for t in [x, *outputs, *parents]] == pointers
        root = os.environ.get('B1_OUT')
        if root:
            stem = f'router_{dtype}_{experts}_{k}_{has_bias}_{renorm}_{idtype}_{scaling}_{bias_override}_{step}'
            for name, arr in zip(('weights', 'ids', 'sources'), arrays):
                np.save(Path(root)/(stem+'_'+name+'.npy'), arr, allow_pickle=False)
            np.save(Path(root)/(stem+'_input.npy'), x.float().cpu().numpy(), allow_pickle=False)
        if step == 0: x.copy_(torch.tensor(data[::-1].copy(), dtype=dtype, device='cuda'))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('experts,k,has_bias,renorm,idtype,scaling', CASES)
def test_sigmoid_routing_and_backing(dtype, experts, k, has_bias, renorm, idtype, scaling):
    run_case(dtype, experts, k, has_bias, renorm, idtype, scaling)


@pytest.mark.parametrize('experts', [6, 8])
@pytest.mark.parametrize('bias_value', [-2., -20000.])
def test_native_selection_sentinels(experts, bias_value):
    run_case(torch.float32, experts, 3, True, True, torch.int64, 1., bias_value)


@pytest.mark.parametrize('experts,k', [(1, 1), (64, 32)])
def test_expert_and_topk_edges(experts, k):
    run_case(torch.float32, experts, k, False, True, torch.int64, 1.)


def test_nonfinite_bias_rejected_without_overwriting_outputs():
    x = torch.zeros((1, 8), dtype=torch.float32, device='cuda')
    if not hasattr(x, 'assign'):
        pytest.skip('Adapter finite-bias guard; Native makes no such check')
    w = torch.full((1, 2), -99., device='cuda')
    ids = torch.full((1, 2), -99, dtype=torch.int32, device='cuda'); src = ids.clone()
    bias = torch.full((8,), float('nan'), device='cuda', dtype=torch.float32)
    with pytest.raises(NotImplementedError, match='finite correction bias'):
        _custom_ops.topk_sigmoid(w, ids, src, x, False, bias, 1., None)
    for t in (w, ids, src): np.testing.assert_array_equal(t.cpu().numpy(), -99)
