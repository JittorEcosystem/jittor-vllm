"""CUDA default-router semantics, same-input captures and output ownership."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops


CASES=[(6,3,False,False,torch.int32),(6,3,True,True,torch.int64),
       (8,4,False,True,torch.int32),(8,4,True,False,torch.int64),
       (16,8,False,False,torch.int32),(192,6,True,True,torch.int32),
       (257,3,True,False,torch.int64),(512,9,False,True,torch.int64)]


def run_case(dtype,experts,k,has_bias,renorm,idtype,bias_override=None):
    rng=np.random.default_rng(87);rows=8
    data=rng.standard_normal((rows,experts)).astype(np.float32)
    data[1]=0.;data[2]=np.nan;data[3]=np.inf;data[4]=-np.inf
    data[5,0]=np.nan;data[6]=np.linspace(-1000.,0.,experts,dtype=np.float32)
    data[7]=np.arange(experts,dtype=np.float32)*0.0001
    x=torch.tensor(data,dtype=dtype,device='cuda')
    bias=None
    if has_bias:
        b=np.linspace(-0.04,0.06,experts,dtype=np.float32)
        if bias_override is not None:b[:]=bias_override
        bias=torch.tensor(b,dtype=torch.float32,device='cuda')
    pad=torch.tensor([True,False,False,False,False,False,False,True],dtype=torch.bool,device='cuda')
    ds=[torch.float32,idtype,torch.int32]
    parents=[torch.full((rows*k+4,),-99,dtype=d,device='cuda')for d in ds]
    outs=[t[2:-2].view(rows,k)for t in parents];aliases=[t.view(-1)for t in outs]
    pointers=[t.data_ptr()for t in [x,*outs,*parents]]
    for step in range(2):
        assert _custom_ops.topk_softmax(*outs,x,renorm,bias,pad)is None
        read=outs[0]+1.
        arrays=[t.cpu().numpy().copy()for t in outs]
        assert np.isfinite(arrays[0]).all()
        np.testing.assert_array_equal(arrays[1][[0,7]],-1)
        np.testing.assert_array_equal(arrays[2],np.arange(rows,dtype=np.int32)[:,None]+rows*np.arange(k,dtype=np.int32)[None,:])
        if bias_override is None:
            for row in range(1,7):assert len(set(arrays[1][row].tolist()))==k
        np.testing.assert_allclose(read.cpu().numpy(),arrays[0]+1.,rtol=0,atol=0)
        if renorm:
            total=arrays[0].sum(axis=1);np.testing.assert_allclose(total[total>0.],1.,rtol=1e-6,atol=1e-6)
        for alias,parent,actual in zip(aliases,parents,arrays):
            np.testing.assert_array_equal(alias.cpu().numpy(),actual.reshape(-1))
            full=parent.cpu().numpy();np.testing.assert_array_equal(full[:2],-99);np.testing.assert_array_equal(full[-2:],-99)
            np.testing.assert_array_equal(full[2:-2],actual.reshape(-1))
        assert [t.data_ptr()for t in [x,*outs,*parents]]==pointers
        root=os.environ.get('B1_OUT')
        if root:
            stem=f'router_{str(dtype)}_{experts}_{k}_{has_bias}_{renorm}_{str(idtype)}_{bias_override}_{step}'
            for name,arr in zip(['weights','ids','sources'],arrays):np.save(Path(root)/(stem+'_'+name+'.npy'),arr,allow_pickle=False)
            np.save(Path(root)/(stem+'_input.npy'),x.float().cpu().numpy(),allow_pickle=False)
        if step==0:x.copy_(torch.tensor(data[::-1].copy(),dtype=dtype,device='cuda'))


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('experts,k,has_bias,renorm,idtype',CASES)
def test_default_routing_output_and_backing(dtype,experts,k,has_bias,renorm,idtype):
    run_case(dtype,experts,k,has_bias,renorm,idtype)


@pytest.mark.parametrize('experts',[6,8])
@pytest.mark.parametrize('bias_value',[-2.,-20000.])
def test_native_selection_sentinels(experts,bias_value):
    run_case(torch.float32,experts,3,True,True,torch.int64,bias_value)


def test_nonfinite_bias_rejected_without_overwriting_outputs():
    x=torch.zeros((1,8),dtype=torch.float32,device='cuda');w=torch.full((1,2),-99.,device='cuda')
    ids=torch.full((1,2),-99,dtype=torch.int32,device='cuda');src=ids.clone()
    bias=torch.full((8,),float('nan'),device='cuda',dtype=torch.float32)
    # Adapter declares finite bias; Native behavior for NaN bias is unclaimed.
    if not hasattr(x,'assign'):
        pytest.skip('Adapter-only finite-bias rejection; Native makes no such check')
    if hasattr(x,'assign'):
        with pytest.raises(NotImplementedError,match='finite correction bias'):
            _custom_ops.topk_softmax(w,ids,src,x,False,bias,None)
        np.testing.assert_array_equal(w.cpu().numpy(),-99.)


@pytest.mark.parametrize('dtype,experts,k,renormalize,idtype', [
    (torch.float32,4,2,True,torch.int64),
    (torch.float16,6,3,False,torch.int32),
    (torch.bfloat16,192,6,True,torch.int32)])
@pytest.mark.parametrize('offset', [0,3])
def test_pending_output_readers_survive_public_call(dtype,experts,k,renormalize,idtype,offset):
    rows=2
    data=np.arange(experts,dtype=np.float32)*.125-experts/16
    data=np.stack([data,data[::-1]+.03125])
    x=torch.tensor(data,dtype=dtype,device='cuda')
    sentinels=[-7.,-99,-88]
    parents=[torch.full((rows*k+2*offset,),v,dtype=d,device='cuda')
             for v,d in zip(sentinels,[torch.float32,idtype,torch.int32])]
    outputs=[t[offset:offset+rows*k].view(rows,k)for t in parents]
    aliases=[t.view(-1)for t in outputs]
    pointers=[t.data_ptr()for t in [x,*parents,*outputs,*aliases]]
    raw=lambda t:t.detach().cpu().numpy().copy()
    for rep in range(2):
        if rep:
            x.copy_(torch.tensor(data[::-1].copy(),dtype=dtype,device='cuda'))
            for parent,value in zip(parents,sentinels):parent.fill_(value)
        before=[raw(t)for t in parents]
        gate=x.float().cpu().numpy().copy()
        old=[t.clone()for t in parents]
        old_expression=outputs[0]+5.25
        # No extra sync or old-reader materialization between creation and call.
        assert _custom_ops.topk_softmax(*outputs,x,renormalize,None,None)is None
        old_values=[raw(t)for t in old]
        expr=raw(old_expression)
        for value,previous in zip(old_values,before):np.testing.assert_array_equal(value,previous)
        np.testing.assert_array_equal(expr,np.full((rows,k),-1.75,np.float32))
        actual=[raw(t)for t in outputs]
        expected_ids=np.argsort(-gate,axis=1,kind='stable')[:,:k]
        np.testing.assert_array_equal(actual[1],expected_ids)
        np.testing.assert_array_equal(actual[2],np.arange(rows,dtype=np.int32)[:,None]+rows*np.arange(k,dtype=np.int32)[None,:])
        scores=np.exp(gate.astype(np.float64)-gate.max(axis=1,keepdims=True))
        scores/=scores.sum(axis=1,keepdims=True)
        expected=np.take_along_axis(scores,expected_ids,axis=1)
        if renormalize:expected/=expected.sum(axis=1,keepdims=True)
        np.testing.assert_allclose(actual[0],expected,rtol=1e-6,atol=1e-6)
        assert np.isfinite(actual[0]).all()
        for alias,parent,value,previous in zip(aliases,parents,actual,before):
            np.testing.assert_array_equal(raw(alias),value.reshape(-1))
            full=raw(parent)
            np.testing.assert_array_equal(full[:offset],previous[:offset])
            np.testing.assert_array_equal(full[offset+rows*k:],previous[offset+rows*k:])
        np.testing.assert_array_equal(x.float().cpu().numpy(),gate)
        assert pointers==[t.data_ptr()for t in [x,*parents,*outputs,*aliases]]
        if os.environ.get('B1_OUT'):
            tag=f'pending_{dtype}_{experts}_{k}_{renormalize}_{idtype}_{offset}_{rep}'
            values=list(zip(['weights','ids','sources'],actual))+list(zip(['old_weights','old_ids','old_sources'],old_values))+[('old_expr',expr),('input',gate)]
            for name,value in values:np.save(Path(os.environ['B1_OUT'])/(tag+'_'+name+'.npy'),value,allow_pickle=False)
