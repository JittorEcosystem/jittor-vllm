"""Frozen-input FA2 output/LSE checks, distinct from official Cascade coverage."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('dim,heads', [(32,4), (128,4), (192,4), (256,4)])
@pytest.mark.parametrize('mask', ['global', 'causal', 'window'])
def test_frozen_paged_output_and_lse(dtype, dim, heads, mask):
    rng = np.random.default_rng(93281)
    q = torch.tensor(rng.normal(0, .3, (7, heads, dim)).astype('float32'), device='cuda', dtype=dtype)
    k = torch.tensor(rng.normal(0, .3, (4, 16, 2, dim)).astype('float32'), device='cuda', dtype=dtype)
    v = torch.tensor(rng.normal(0, .3, (4, 16, 2, dim)).astype('float32'), device='cuda', dtype=dtype)
    cu = torch.tensor([0, 1, 5, 7], device='cuda', dtype=torch.int32)
    used = torch.tensor([17, 2, 1], device='cuda', dtype=torch.int32)
    base = torch.tensor([[999, 3, 1], [999, 2, 0], [999, 1, 0]], device='cuda', dtype=torch.int32)
    table = base[:, 1:]
    backing = torch.full((9, heads, dim), -9., device='cuda', dtype=dtype)
    output = backing[1:8]
    before = [t.float().cpu().numpy().copy() for t in (q, k, v)]
    window = (0, 0) if mask == 'window' else (-1, -1)
    # No intervening readback may eagerly finish this old output reader.
    old = backing.clone()
    result, lse = flash_attn_varlen_func(q=q, k=k, v=v, out=output,
        cu_seqlens_q=cu, seqused_k=used, max_seqlen_q=4, max_seqlen_k=17,
        softmax_scale=dim**-.5, causal=mask != 'global', window_size=window,
        block_table=table, fa_version=2, return_softmax_lse=True)
    torch.cuda.synchronize()
    assert result is output and result.data_ptr() == output.data_ptr()
    assert tuple(lse.shape) == (heads, 7) and lse.dtype == torch.float32
    actual = result.float().cpu().numpy().copy()
    actual_lse = lse.cpu().numpy().copy()
    if os.environ.get('B1_OUT'):
        np.savez(Path(os.environ['B1_OUT']) / f'raw_{str(dtype).split(".")[-1]}_{dim}_{heads}_{mask}.npz',
                 q=before[0], k=before[1], v=before[2], output=actual, lse=actual_lse)
    expected = np.zeros_like(actual)
    expected_lse = np.full((heads, 7), np.inf, np.float32)
    starts, counts, pages = [0, 1, 5, 7], [17, 2, 1], [[3, 1], [2, 0], [1, 0]]
    for seq, count in enumerate(counts):
        for row in range(starts[seq], starts[seq+1]):
            end = count if mask == 'global' else min(count, row-starts[seq]+count-(starts[seq+1]-starts[seq])+1)
            begin = max(0, end-1) if mask == 'window' else 0
            if end <= begin:
                continue
            ids = [(pages[seq][i//16], i%16) for i in range(begin, end)]
            for head in range(heads):
                keys = np.stack([before[1][b, i, head//(heads//2)] for b, i in ids])
                values = np.stack([before[2][b, i, head//(heads//2)] for b, i in ids])
                scores = keys @ before[0][row, head] * dim**-.5
                m = scores.max(); weights = np.exp(scores-m)
                expected[row, head] = weights @ values / weights.sum()
                expected_lse[head, row] = m + np.log(weights.sum())
    np.testing.assert_allclose(actual, expected, atol=1e-2, rtol=1e-2)
    np.testing.assert_array_equal(np.isposinf(actual_lse), np.isposinf(expected_lse))
    finite = np.isfinite(expected_lse)
    np.testing.assert_allclose(actual_lse[finite], expected_lse[finite], atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(backing.float().cpu().numpy()[[0, 8]], -9.)
    np.testing.assert_array_equal(old.float().cpu().numpy(), -9.)
    for t, frozen in zip((q, k, v), before):
        np.testing.assert_array_equal(t.float().cpu().numpy(), frozen)
    if os.environ.get('B1_OUT'):
        name = f'frozen_{str(dtype).split(".")[-1]}_{dim}_{heads}_{mask}.npz'
        np.savez(Path(os.environ['B1_OUT']) / name, q=before[0], k=before[1], v=before[2],
                 output=actual, lse=actual_lse, expected=expected, expected_lse=expected_lse)


@pytest.mark.parametrize('case', ['zero_k', 'negative_k', 'bad_page', 'bad_offsets',
                                  'gqa3', 'table_stride', 'alias', 'fa3', 'dropout', 'training'])
def test_adapter_lse_rejection_preserves_output(case):
    from jittor_vllm.flash_attn import flash_attn_varlen_func as adapter
    heads = 6 if case == 'gqa3' else 4
    q = torch.full((5, heads, 32), .25, device='cuda', dtype=torch.float16)
    k = torch.zeros((4, 16, 2, 32), device='cuda', dtype=torch.float16)
    v = torch.ones_like(k)
    backing = torch.full((7, heads, 32), -9., device='cuda', dtype=torch.float16)
    output = q if case == 'alias' else backing[1:6]
    alias = output.view_as(output)
    cu = torch.tensor([1, 1, 5] if case == 'bad_offsets' else [0, 1, 5], device='cuda', dtype=torch.int32)
    used = torch.tensor([17, {'zero_k':0, 'negative_k':-1}.get(case, 2)], device='cuda', dtype=torch.int32)
    table = torch.tensor([[4 if case == 'bad_page' else 3, 1, 0, 0], [2, 0, 0, 0]], device='cuda', dtype=torch.int32)
    table = table[:, ::2] if case == 'table_stride' else table[:, :2]
    if case == 'training':q.requires_grad_(True)
    tracked = (q,k,v,cu,used,table,backing,output,alias)
    pointers = [t.data_ptr() for t in tracked]
    frozen = output.float().cpu().numpy().copy()
    old = output.clone()
    with pytest.raises((ValueError, NotImplementedError)):
        adapter(q=q, k=k, v=v, out=output, cu_seqlens_q=cu, seqused_k=used,
                max_seqlen_q=4, max_seqlen_k=17, block_table=table, causal=True,
                fa_version=3 if case == 'fa3' else 2,
                dropout_p=.1 if case == 'dropout' else 0., return_softmax_lse=True)
    torch.cuda.synchronize()
    assert pointers == [t.data_ptr() for t in tracked]
    for item in (output, alias, old):
        np.testing.assert_array_equal(item.float().cpu().numpy(), frozen)
    np.testing.assert_array_equal(backing.float().cpu().numpy()[[0, 6]], -9.)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('scores', [(50., 51.), (6000., 6100.)], ids=['cap', 'overflow'])
@pytest.mark.parametrize('return_lse', [False, True])
def test_frozen_paged_softcap(dtype, scores, return_lse):
    """The first pair exposes an ignored cap, the second an unstable exp ratio."""
    query = np.zeros((1, 1, 128), dtype=np.float32)
    keys = np.zeros((1, 16, 1, 128), dtype=np.float32)
    values = np.zeros_like(keys)
    query[0, 0, 0] = 1.
    keys[0, :2, 0, 0] = scores
    values[0, 1, 0, 0] = 1.
    q, k, v = [torch.tensor(x, device='cuda', dtype=dtype) for x in (query, keys, values)]
    cu = torch.tensor([0, 1], device='cuda', dtype=torch.int32)
    used = torch.tensor([2], device='cuda', dtype=torch.int32)
    table = torch.tensor([[0]], device='cuda', dtype=torch.int32)
    backing = torch.full((3, 1, 128), -9., device='cuda', dtype=dtype)
    output = backing[1:2]
    tracked = (q, k, v, cu, used, table)
    before = [t.float().cpu().numpy().copy() for t in tracked]
    pointers = [t.data_ptr() for t in (*tracked, output)]
    old = backing.clone()
    result = flash_attn_varlen_func(
        q=q, k=k, v=v, out=output, cu_seqlens_q=cu, seqused_k=used,
        max_seqlen_q=1, max_seqlen_k=2, softmax_scale=1., causal=True,
        window_size=(-1, -1), block_table=table, fa_version=2,
        softcap=50, return_softmax_lse=return_lse)
    torch.cuda.synchronize()
    assert (result[0] if return_lse else result) is output
    assert pointers == [t.data_ptr() for t in (*tracked, output)]
    actual = output.float().cpu().numpy().copy()
    saved = dict(q=before[0], k=before[1], v=before[2], output=actual)
    if return_lse:
        assert tuple(result[1].shape) == (1, 1) and result[1].dtype == torch.float32
        saved['lse'] = result[1].cpu().numpy().copy()
    if os.environ.get('B1_OUT'):
        name = f'softcap_{str(dtype).split(".")[-1]}_{int(scores[0])}_{return_lse}.npz'
        np.savez(Path(os.environ['B1_OUT']) / name, **saved)
    # Use the actual rounded keys (in particular, BF16 rounds 6000 and 6100).
    logits = before[1][0, :2, 0].astype(np.float64) @ before[0][0, 0]
    capped = 50. * np.tanh(logits / 50.)
    normalizer = np.logaddexp.reduce(capped)
    expected = np.exp(capped - normalizer) @ before[2][0, :2, 0]
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual[0, 0], expected, atol=1e-2, rtol=1e-2)
    if return_lse:
        np.testing.assert_allclose(saved['lse'][0, 0], normalizer, atol=2e-5, rtol=2e-5)
    for tensor, frozen in zip(tracked, before):
        np.testing.assert_array_equal(tensor.float().cpu().numpy(), frozen)
    np.testing.assert_array_equal(old.float().cpu().numpy(), -9.)
    np.testing.assert_array_equal(backing.float().cpu().numpy()[[0, 2]], -9.)
