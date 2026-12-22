"""Frozen same-array Native/Adapter grouped routing and input storage checks."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm import _custom_ops


# (experts, selected groups, K, scoring, renormalize, scale)
CASES = [(16,8,2,2,0,True,1.), (16,8,2,2,1,True,1.),
 (16,8,1,1,0,False,0.), (16,8,1,2,1,True,-1.25),
 (16,8,3,6,0,True,1.1), (16,8,3,5,1,False,2.5),
 (16,8,4,8,0,False,2.5), (16,8,4,8,1,True,1.1),
 (32,4,2,2,0,True,1.), (32,4,1,1,1,True,-1.25),
 (32,4,4,8,0,False,0.), (32,4,2,6,1,False,1.1),
 (64,8,4,4,0,True,1.1), (64,8,4,4,1,True,1.1),
 (64,8,1,1,0,False,2.5), (64,8,1,8,1,False,-1.25),
 (64,8,2,3,1,True,.1), (64,8,4,8,0,False,1.234567890123)]


def array(t):
    return t.float().cpu().numpy().copy()


def key(x, ids):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    ordered = bits ^ np.where(bits & np.uint32(0x80000000), np.uint32(0xffffffff), np.uint32(0x80000000))
    return (ordered.astype(np.uint64) << np.uint64(32)) | (65535 - ids).astype(np.uint64)


def reference(x, b, groups, tg, k, sf, renorm, scale):
    s = x.copy() if sf == 0 else (np.float32(.5) * np.tanh(np.float32(.5) * x) + np.float32(.5))
    c = s + b
    rows, experts = x.shape; width = experts // groups
    ids = np.empty((rows, k), np.int32); weights = np.empty((rows, k), np.float32)
    for row in range(rows):
        ck = key(c[row], np.arange(experts))
        group_scores = np.empty(groups, np.float32)
        for group in range(groups):
            es = np.arange(group * width, (group + 1) * width)
            chosen = es[np.argsort(ck[es])[::-1][:2]]
            group_scores[group] = c[row, chosen[0]] + c[row, chosen[1]]
        chosen_groups = np.argsort(key(group_scores, np.arange(groups)))[::-1][:tg]
        candidates = np.concatenate([np.arange(g * width, (g + 1) * width) for g in chosen_groups])
        chosen = candidates[np.argsort(ck[candidates])[::-1][:k]]
        ids[row] = chosen
        vals = s[row, chosen]
        weights[row] = (vals.astype(np.float64) * scale).astype(np.float32)
        if renorm:
            weights[row] = (weights[row].astype(np.float64) / (float(vals.sum(dtype=np.float32)) + 1e-20)).astype(np.float32)
    return weights, ids


def save(stem, **arrays):
    if os.environ.get('B1_OUT'):
        for name, value in arrays.items():
            np.save(Path(os.environ['B1_OUT']) / (stem + '_' + name + '.npy'), value, allow_pickle=False)


@pytest.mark.parametrize('experts,groups,tg,k,sf,renorm,scale', CASES)
def test_frozen_grouped(experts, groups, tg, k, sf, renorm, scale):
    dtype = btype = torch.float32
    data = np.random.default_rng(184).uniform(0, 1, (7, experts)).astype(np.float32)
    if sf: data = (data - .5) * 12
    data[1] = 0.; data[2] = -0.
    if sf: data[3] = np.linspace(-100., 100., experts)
    else: data[3] = np.linspace(0., 1., experts)
    # Group max favors group0, but top-two sum favors group1.
    if not sf:
        data[4] = 0.; data[4, 0] = .9; data[4, experts // groups:experts // groups + 2] = .6
    bias_data = np.linspace(-.4, .4, experts, dtype=np.float32)
    # Offset-backed contiguous input verifies no allocation/rebinding of inputs.
    parent = torch.full((data.size + 4,), -17., dtype=dtype, device='cuda')
    x = parent[2:-2].view(data.shape); x.copy_(torch.tensor(data, dtype=dtype, device='cuda'))
    bparent = torch.full((experts + 4,), -19., dtype=btype, device='cuda')
    b = bparent[2:-2]; b.copy_(torch.tensor(bias_data, dtype=btype, device='cuda'))
    alias = x.view(-1); balias = b.view(-1)
    pointers = [t.data_ptr() for t in (x, b, parent, bparent, alias, balias)]
    for step in range(2):
        before = [array(t) for t in (x, b, parent, bparent)]
        expected = reference(before[0], before[1], groups, tg, k, sf, renorm, scale)
        old = parent.clone(); bold = bparent.clone()
        w, ids = _custom_ops.grouped_topk(x, groups, tg, k, renorm, scale, b, sf)
        consumer = w + 1.
        assert w.dtype == torch.float32 and ids.dtype == torch.int32
        assert w.device == ids.device == x.device and tuple(w.shape) == tuple(ids.shape) == (7, k)
        assert w.data_ptr() != ids.data_ptr() and all(t.data_ptr() not in pointers for t in (w, ids))
        actual_w, actual_ids = array(w), ids.cpu().numpy().copy()
        np.testing.assert_allclose(actual_w, expected[0], rtol=0, atol=2e-6)
        np.testing.assert_array_equal(actual_ids, expected[1])
        np.testing.assert_array_equal(array(consumer), actual_w + 1.)
        for t, previous in zip((x, b, parent, bparent), before):
            np.testing.assert_array_equal(array(t).view(np.uint32), previous.view(np.uint32))
        np.testing.assert_array_equal(array(old).view(np.uint32), before[2].view(np.uint32))
        np.testing.assert_array_equal(array(bold).view(np.uint32), before[3].view(np.uint32))
        np.testing.assert_array_equal(array(alias), before[0].reshape(-1))
        np.testing.assert_array_equal(array(balias), before[1])
        assert pointers == [t.data_ptr() for t in (x, b, parent, bparent, alias, balias)]
        stem = f'grouped_{dtype}_{btype}_{experts}_{groups}_{tg}_{k}_{sf}_{renorm}_{scale}_{step}'
        save(stem, weights=actual_w, ids=actual_ids, input=before[0], bias=before[1], after_input=array(x), after_bias=array(b))
        # A later call must not reuse returned storage or alter an old consumer.
        x.copy_(torch.tensor(data[::-1].copy(), dtype=dtype, device='cuda'))
        w2, i2 = _custom_ops.grouped_topk(x, groups, tg, k, renorm, scale, b, sf)
        assert w2.data_ptr() != w.data_ptr() and i2.data_ptr() != ids.data_ptr()
        np.testing.assert_array_equal(array(w).view(np.uint32), actual_w.view(np.uint32))
        np.testing.assert_array_equal(ids.cpu().numpy(), actual_ids)
        np.testing.assert_array_equal(array(consumer), actual_w + 1.)


@pytest.mark.parametrize('experts', [16,64])
@pytest.mark.parametrize('renorm', [False, True])
@pytest.mark.parametrize('scale', [0., 2.5, -1.25])
def test_signed_zero_ties_and_unbiased_weights(experts, renorm, scale):
    data = np.full((3,experts), -0., np.float32)
    data[0,2:4]=0.; data[1]=np.arange(experts)/128.
    biases=np.full(experts,-0.,np.float32)
    x=torch.tensor(data,device='cuda'); b=torch.tensor(biases,device='cuda')
    w,ids=_custom_ops.grouped_topk(x,8,2,4,renorm,scale,b,0)
    ew,ei=reference(data,biases,8,2,4,0,renorm,scale)
    np.testing.assert_array_equal(ids.cpu().numpy(),ei)
    np.testing.assert_array_equal(array(w).view(np.uint32),ew.view(np.uint32))
    save(f'zero_{experts}_{renorm}_{scale}',weights=array(w),ids=ids.cpu().numpy(),input=array(x),bias=array(b))


@pytest.mark.parametrize('experts', [16,64])
def test_empty_batch_preserves_typed_shapes(experts):
    # Adapter can safely return an empty allocation without a zero-grid launch.
    if not hasattr(torch.zeros(1,device='cuda'),'assign'):
        pytest.skip('Native zero-grid behavior is not safe to launch; Adapter boundary only')
    x=torch.empty((0,experts),device='cuda');b=torch.zeros(experts,device='cuda')
    w,ids=_custom_ops.grouped_topk(x,8,4,4,True,1.,b,0)
    assert tuple(w.shape)==tuple(ids.shape)==(0,4)
    assert w.dtype==torch.float32 and ids.dtype==torch.int32


@pytest.mark.parametrize('experts', [16,64])
@pytest.mark.parametrize('case',['nan_score','inf_score','nan_bias','inf_bias','large_bias','negative_probability','probability_above_one','scale_inf','fp16','bf16','noncontiguous'])
def test_adapter_rejects_without_touching_inputs(experts, case):
    x=torch.full((2,experts),.1,device='cuda');b=torch.zeros(experts,device='cuda')
    if not hasattr(x,'assign'):pytest.skip('Explicit Adapter admission domain, not Native rejection claim')
    scale=1.
    if case=='nan_score':x[0,0]=float('nan')
    if case=='inf_score':x[0,0]=float('inf')
    if case=='nan_bias':b[0]=float('nan')
    if case=='inf_bias':b[0]=float('inf')
    if case=='large_bias':b[0]=1e38
    if case=='negative_probability':x[0,0]=-.1
    if case=='probability_above_one':x[0,0]=1.1
    if case=='scale_inf':scale=float('inf')
    if case=='fp16':x=x.half()
    if case=='bf16':x=x.bfloat16()
    if case=='noncontiguous':x=torch.zeros((experts,2),device='cuda').t()
    before=[array(t)for t in (x,b)];ptrs=[t.data_ptr()for t in (x,b)];old=[t.clone()for t in (x,b)]
    with pytest.raises((TypeError,ValueError,NotImplementedError)):
        _custom_ops.grouped_topk(x,8,4,4,True,scale,b,0)
    for t,alias,expected in zip((x,b),old,before):
        np.testing.assert_array_equal(array(t).view(np.uint32),expected.view(np.uint32))
        np.testing.assert_array_equal(array(alias).view(np.uint32),expected.view(np.uint32))
    assert [t.data_ptr()for t in (x,b)]==ptrs


@pytest.mark.parametrize('experts', [16,64])
@pytest.mark.parametrize('case',['groups_zero','topg_zero','topg_over_groups','k_zero','k_over_capacity','scoring_invalid'])
def test_native_common_invalid_metadata_does_not_touch_inputs(experts, case):
    x=torch.full((2,experts),.1,device='cuda');b=torch.zeros(experts,device='cuda')
    args=[x,8,4,4,True,1.,b,0]
    if case=='groups_zero':args[1]=0
    if case=='topg_zero':args[2]=0
    if case=='topg_over_groups':args[2]=9
    if case=='k_zero':args[3]=0
    if case=='k_over_capacity':args[2]=1;args[3]=3 if experts==16 else 9
    if case=='scoring_invalid':args[7]=2
    before=[array(t)for t in (x,b)];ptrs=[t.data_ptr()for t in (x,b)]
    with pytest.raises((TypeError,ValueError,RuntimeError,NotImplementedError)):
        _custom_ops.grouped_topk(*args)
    for t,expected in zip((x,b),before):np.testing.assert_array_equal(array(t).view(np.uint32),expected.view(np.uint32))
    assert [t.data_ptr()for t in (x,b)]==ptrs


@pytest.mark.parametrize('experts,k,dtype,bias_dtype,sf,renorm', [
    (512, 9, torch.bfloat16, torch.float32, 1, False),
    (513, 16, torch.bfloat16, torch.float32, 1, True),
    (896, 16, torch.float32, torch.float16, 0, True),
    (897, 9, torch.float16, torch.bfloat16, 0, False),
    (1024, 16, torch.bfloat16, torch.float16, 0, True),
])
def test_single_group_bias_ties_and_storage(experts, k, dtype, bias_dtype, sf, renorm):
    # Negative biased scores must still beat padding. Bias moves the last
    # expert to first place, but its weight comes from its original score.
    data = np.zeros((2, experts), np.float32)
    if sf:
        data[1, -1] = -2.
    else:
        data[1] = .25
        data[1, -1] = .125
    correction = np.full(experts, -2., np.float32)
    correction[-1] = -1.
    parent = torch.full((data.size + 2,), -7., dtype=dtype, device='cuda')
    scores = parent[1:-1].view(data.shape)
    scores.copy_(torch.tensor(data, device='cuda', dtype=dtype))
    bias = torch.tensor(correction, device='cuda', dtype=bias_dtype)
    before, old_bias = array(parent), array(bias)
    ptrs = scores.data_ptr(), bias.data_ptr()
    weights, ids = _custom_ops.grouped_topk(scores, 1, 1, k, renorm, 2.5, bias, sf)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert len({*ptrs, weights.data_ptr(), ids.data_ptr()}) == 4
    expected_ids = np.broadcast_to(np.r_[experts - 1, :k - 1], (2, k))
    unbiased = .5 * np.tanh(.5 * data) + .5 if sf else data
    values = np.take_along_axis(unbiased, expected_ids, axis=1)
    if renorm:
        values /= values.sum(axis=1, keepdims=True) + np.float32(1e-20)
    np.testing.assert_array_equal(ids.cpu().numpy(), expected_ids)
    np.testing.assert_allclose(array(weights), values * 2.5, atol=2e-5, rtol=0)
    assert (scores.data_ptr(), bias.data_ptr()) == ptrs
    np.testing.assert_array_equal(array(parent), before)
    np.testing.assert_array_equal(array(bias), old_bias)


def test_single_group_selection_canonicalizes_negative_zero():
    scores = np.zeros((1, 513), dtype=np.float32)
    scores[0, 0] = -0.
    bias = np.full(513, -0., dtype=np.float32)
    weights, ids = _custom_ops.grouped_topk(
        torch.tensor(scores, device='cuda'), 1, 1, 16, False, 1.,
        torch.tensor(bias, device='cuda'), 0)
    np.testing.assert_array_equal(ids.cpu().numpy(), np.arange(16)[None])
    np.testing.assert_array_equal(array(weights).view(np.uint32), scores[:, :16].view(np.uint32))


@pytest.mark.parametrize('renorm', [False, True])
@pytest.mark.parametrize('rows,experts,k,dtype,bias_dtype,sf,bias_value,warp', [
    (1, 1, 1, torch.float32, torch.float32, 0, 1e30, True),
    (2, 255, 8, torch.float16, torch.bfloat16, 1, -1e30, True),
    (1024, 256, 16, torch.bfloat16, torch.float32, 0, 1e30, False),
    (1025, 256, 16, torch.bfloat16, torch.float32, 0, 1e30, True),
    (1025, 768, 16, torch.float32, torch.float32, 1, -1e30, True),
    (1025, 769, 16, torch.float32, torch.float32, 1, -1e30, False),
    (1025, 1024, 8, torch.float16, torch.float16, 0, 32768., False),
    (1, 17, 8, torch.float16, torch.float16, 0, 32768., True),
])
def test_single_group_bias_rounding(rows, experts, k, dtype, bias_dtype, sf,
                                    bias_value, warp, renorm):
    # Every addition rounds to bias. Native therefore selects the lowest IDs
    # and returns zero on the warp path, including after renormalization.
    score = 0. if sf else (2. ** -10 if bias_dtype == torch.float16 else .25)
    scores = torch.full((rows, experts), score, dtype=dtype, device='cuda')
    bias = torch.full((experts,), bias_value, dtype=bias_dtype, device='cuda')
    before = array(scores), array(bias)
    ptrs = scores.data_ptr(), bias.data_ptr()
    weights, ids = _custom_ops.grouped_topk(scores, 1, 1, k, renorm, 1., bias, sf)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert weights.is_cuda and ids.is_cuda
    assert len({*ptrs, weights.data_ptr(), ids.data_ptr()}) == 4
    expected = .5 if sf else score
    if renorm:
        expected = 1. / k
    np.testing.assert_array_equal(ids.cpu().numpy(), np.broadcast_to(np.arange(k), (rows, k)))
    np.testing.assert_allclose(array(weights), np.full((rows, k), 0. if warp else expected,
                                                       dtype=np.float32), atol=2e-5, rtol=0)
    assert (scores.data_ptr(), bias.data_ptr()) == ptrs
    np.testing.assert_array_equal(array(scores), before[0])
    np.testing.assert_array_equal(array(bias), before[1])
