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


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('tokens,qsize,kvsize,layout',[(0,192,576,'packed'),(1,192,576,'split'),(17,192,576,'split'),(3,7,33,'split'),(257,256,512,'packed')])
def test_qkv_rmsnorm_frozen_inputs(dtype,tokens,qsize,kvsize,layout):
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    rng=np.random.default_rng(4323+tokens)
    raw=rng.uniform(-4,4,(tokens,qsize+kvsize+8)).astype(np.float32)
    if tokens:raw[0]=0
    base=torch.tensor(raw,device='cuda',dtype=dtype)if tokens else torch.empty(raw.shape,device='cuda',dtype=dtype)
    q=base[:,:qsize];kv=base[:,qsize:qsize+kvsize]
    if layout=='packed':q=q.contiguous();kv=kv.contiguous()
    qw=torch.tensor(rng.uniform(-2,2,qsize).astype(np.float32),device='cuda',dtype=dtype)
    kw=torch.tensor(rng.uniform(-2,2,kvsize).astype(np.float32),device='cuda',dtype=dtype)
    inputs=[base,q,kv,qw,kw];aliases=[q[:],kv[:]]
    before=[t.view(torch.int16).cpu().numpy().copy()for t in inputs]
    ptrs=[t.data_ptr()for t in inputs+aliases];old=[t.clone()for t in inputs]
    outputs=[]
    for step in range(2):
        qo,ko=fused_q_kv_rmsnorm(q,kv,qw,kw,1.e-6)
        assert tuple(qo.stride())==(qsize,1)and tuple(ko.stride())==(kvsize,1)
        assert qo.dtype==ko.dtype==dtype and qo.device==ko.device==q.device
        consumer=qo.float()+.75
        def ref(x,w):
            f=x.float();return(f*torch.rsqrt((f*f).mean(dim=-1,keepdim=True)+1.e-6)*w.float()).to(dtype)
        torch.testing.assert_close(qo,ref(q,qw),rtol=1.e-2,atol=1.e-2)
        torch.testing.assert_close(ko,ref(kv,kw),rtol=1.e-2,atol=1.e-2)
        qa,ka=array(qo.float()),array(ko.float())
        assert np.isfinite(qa).all()and np.isfinite(ka).all()
        np.testing.assert_array_equal(array(consumer),qa+.75)
        for out in outputs:
            np.testing.assert_array_equal(array(out[0].float()),out[2]);np.testing.assert_array_equal(array(out[1].float()),out[3])
            if tokens:assert qo.data_ptr()!=out[0].data_ptr()and ko.data_ptr()!=out[1].data_ptr()
        outputs.append((qo,ko,qa,ka))
        if os.environ.get('B1_OUT'):
            stem='qkv_%s_%d_%d_%d_%s_s%d'%(str(dtype).split('.')[-1],tokens,qsize,kvsize,layout,step)
            for name,value in [('qout',qa),('kvout',ka),('qin',array(q.float())),('kvin',array(kv.float())),('qw',array(qw.float())),('kw',array(kw.float()))]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),value,allow_pickle=False)
    for t,b,r in zip(inputs,before,old):
        np.testing.assert_array_equal(t.view(torch.int16).cpu().numpy(),b)
        np.testing.assert_array_equal(r.view(torch.int16).cpu().numpy(),b)
    assert ptrs==[t.data_ptr()for t in inputs+aliases]
    for alias,b in zip(aliases,before[1:3]):np.testing.assert_array_equal(alias.view(torch.int16).cpu().numpy(),b)


@pytest.mark.parametrize('case',['rank','token_count','inner_stride','weight_stride'])
def test_qkv_rmsnorm_invalid_public_inputs_preserve_storage(case):
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    q=torch.ones((2,192),device='cuda',dtype=torch.bfloat16)
    kv=torch.ones((2,576),device='cuda',dtype=torch.bfloat16)
    qw=torch.ones((192,),device='cuda',dtype=torch.bfloat16)
    kw=torch.ones((576,),device='cuda',dtype=torch.bfloat16)
    if case=='rank':q=q.view(-1)
    if case=='token_count':kv=kv[:1]
    if case=='inner_stride':q=q[:,::2]
    if case=='weight_stride':qw=qw[::2]
    tensors=[q,kv,qw,kw];ptrs=[t.data_ptr()for t in tensors];before=[array(t.float())for t in tensors]
    with pytest.raises(AssertionError):fused_q_kv_rmsnorm(q,kv,qw,kw,1.e-6)
    assert ptrs==[t.data_ptr()for t in tensors]
    for t,b in zip(tensors,before):np.testing.assert_array_equal(array(t.float()),b)
