"""Frozen vLLM private RMSNorm repeatability, values and backing on CUDA."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops
from vllm import ir
import vllm.kernels  # noqa: F401 - register vllm_c IR implementations


def array(t):return t.detach().float().cpu().numpy().copy()
def save(name,a):
    if os.environ.get('B1_OUT'):np.save(Path(os.environ['B1_OUT'])/(name+'.npy'),a)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('rows,hidden,eps,weighted',[(1,8192,1e-5,True),(256,7168,1e-6,True),(32,8192,1e-6,False)])
@torch.inference_mode()
def test_fixed_repeatability_values_and_backing(dtype,rows,hidden,eps,weighted):
    rng=np.random.default_rng(42)
    x=torch.tensor(rng.normal(size=(rows,hidden)).astype(np.float32),dtype=dtype,device='cuda')
    weight=torch.tensor(rng.uniform(.5,1.5,size=hidden).astype(np.float32),dtype=dtype,device='cuda') if weighted else None
    before_x=array(x);before_w=array(weight) if weight is not None else None
    parent=torch.full((x.numel()+32,),7.,dtype=dtype,device='cuda')
    out=parent[16:-16].view(rows,hidden);alias=out.view(-1);ptr=out.data_ptr();identity=id(out)
    expected=before_x.astype(np.float64)
    expected=expected/np.sqrt(np.mean(expected*expected,axis=-1,keepdims=True)+eps)
    if before_w is not None:expected*=before_w.astype(np.float64)
    tol=ir.ops.rms_norm.get_tolerance(dtype)
    tag=f'{str(dtype).split(".")[-1]}_{rows}_{hidden}_{weighted}'
    previous=array(out);outputs=[]
    for step in range(3):
        old=out.clone();consumer=out.float()+3.
        assert ops.rms_norm(out,x,weight,eps) is None
        actual=array(out);outputs.append(actual)
        assert out.data_ptr()==ptr==alias.data_ptr() and id(out)==identity
        np.testing.assert_array_equal(array(alias),actual.reshape(-1))
        np.testing.assert_array_equal(array(old),previous)
        np.testing.assert_array_equal(array(consumer),previous+3.)
        np.testing.assert_array_equal(array(parent)[:16],np.full(16,7.,np.float32))
        np.testing.assert_array_equal(array(parent)[-16:],np.full(16,7.,np.float32))
        np.testing.assert_array_equal(array(x),before_x)
        if weight is not None:np.testing.assert_array_equal(array(weight),before_w)
        np.testing.assert_allclose(actual,expected,**tol)
        assert np.isfinite(actual).all()
        if step:np.testing.assert_array_equal(actual,outputs[0])
        save(f'{tag}_output{step}',actual)
        previous=actual.copy()
    save(f'{tag}_input',before_x)
    if before_w is not None:save(f'{tag}_weight',before_w)


@pytest.mark.parametrize('bad',['missing_epsilon','extra_keyword','extra_positional'])
def test_binding_errors_preserve_output(bad):
    x=torch.ones((1,8192),device='cuda',dtype=torch.float32)
    w=torch.ones((8192,),device='cuda',dtype=torch.float32)
    out=torch.full_like(x,7.);alias=out.view(-1);ptr=out.data_ptr();before=array(out)
    with pytest.raises((TypeError,RuntimeError)):
        if bad=='missing_epsilon':ops.rms_norm(out,x,w)
        elif bad=='extra_keyword':ops.rms_norm(out,x,w,1e-6,unknown=True)
        else:ops.rms_norm(out,x,w,1e-6,object())
    assert out.data_ptr()==ptr==alias.data_ptr()
    np.testing.assert_array_equal(array(out),before)
    np.testing.assert_array_equal(array(alias),before.reshape(-1))


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@torch.inference_mode()
def test_exact_input_output_alias_preserves_old_readers(dtype):
    rng=np.random.default_rng(43)
    x=torch.tensor(rng.normal(size=(1,8192)).astype(np.float32),dtype=dtype,device='cuda')
    w=torch.tensor(rng.uniform(.5,1.5,size=8192).astype(np.float32),dtype=dtype,device='cuda')
    before=array(x);before_w=array(w);old=x.clone();consumer=x.float()+3.
    alias=x.view(-1);ptr=x.data_ptr();identity=id(x)
    expected=before.astype(np.float64)
    expected=expected/np.sqrt(np.mean(expected*expected,axis=-1,keepdims=True)+1e-6)*before_w
    assert ops.rms_norm(x,x,w,1e-6) is None
    actual=array(x)
    assert id(x)==identity and x.data_ptr()==ptr==alias.data_ptr()
    np.testing.assert_allclose(actual,expected,**ir.ops.rms_norm.get_tolerance(dtype))
    np.testing.assert_array_equal(array(alias),actual.reshape(-1))
    np.testing.assert_array_equal(array(old),before)
    np.testing.assert_array_equal(array(consumer),before+3.)
    np.testing.assert_array_equal(array(w),before_w)
    tag=f'alias_{str(dtype).split(".")[-1]}'
    save(tag+'_input',before);save(tag+'_weight',before_w);save(tag+'_output',actual)


@pytest.mark.parametrize('special_weight',[False,True])
@torch.inference_mode()
def test_special_value_masks_and_zero_sign(special_weight):
    values=np.ones((6,8192),dtype=np.float32)
    values[0]=0.;values[0,1::2]=-0.
    values[1,0]=np.nan;values[2,0]=np.inf;values[3,0]=-np.inf
    values[4]=np.float32(1e20);values[4,1::2]*=-1
    weights=np.ones(8192,dtype=np.float32)
    if special_weight:weights[8]=np.inf;weights[9]=np.nan
    x=torch.tensor(values,device='cuda',dtype=torch.float32)
    w=torch.tensor(weights,device='cuda',dtype=torch.float32)
    out=torch.empty_like(x);ptr=out.data_ptr();outputs=[]
    with np.errstate(invalid='ignore',over='ignore',divide='ignore'):
        expected=(values/np.sqrt(np.mean(values*values,axis=-1,keepdims=True,dtype=np.float32)+np.float32(1e-6)))*weights
    for i in range(3):
        assert ops.rms_norm(out,x,w,1e-6) is None
        actual=array(out);outputs.append(actual)
        assert out.data_ptr()==ptr
        for mask in (np.isnan,np.isposinf,np.isneginf):
            np.testing.assert_array_equal(mask(actual),mask(expected))
        finite=np.isfinite(expected)
        np.testing.assert_allclose(actual[finite],expected[finite],**ir.ops.rms_norm.get_tolerance(torch.float32))
        zero=finite&(expected==0)
        np.testing.assert_array_equal(np.signbit(actual[zero]),np.signbit(expected[zero]))
        if i:
            np.testing.assert_array_equal(actual.view(np.uint32),outputs[0].view(np.uint32))
        save(f'special_{special_weight}_output{i}',actual)
    np.testing.assert_array_equal(array(x).view(np.uint32),values.view(np.uint32))
    np.testing.assert_array_equal(array(w).view(np.uint32),weights.view(np.uint32))
    save(f'special_{special_weight}_input',values);save(f'special_{special_weight}_weight',weights)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('rows,hidden',[(1,2048),(3,128),(2,37)])
@torch.inference_mode()
def test_unweighted_fused_values_backing_and_pending_readers(dtype,rows,hidden):
    rng=np.random.default_rng(4697+rows+hidden)
    xp=torch.full((rows*hidden+8,),7.,dtype=dtype,device='cuda');rp=torch.full_like(xp,-9.)
    x=xp[4:-4].view(rows,hidden);r=rp[4:-4].view(rows,hidden)
    if rows:
        x.copy_(torch.tensor(rng.normal(size=(rows,hidden)).astype(np.float32),dtype=dtype,device='cuda'))
        r.copy_(torch.tensor(rng.normal(size=(rows,hidden)).astype(np.float32),dtype=dtype,device='cuda'))
    inputs=[x,r,xp,rp];aliases=[x.view(-1),r.view(-1)];ptr=[t.data_ptr()for t in inputs+aliases];before=[array(t)for t in inputs]
    old=[t.clone()for t in inputs];old_consumer=x.float()+3.
    assert ops.fused_add_rms_norm(x,r,None,1e-6)is None
    actual,carried=array(x),array(r)
    expected_residual=(before[0]+before[1])
    # Match the operation's declared reference and unchanged tolerance.
    ref_total=torch.tensor(expected_residual,device='cuda',dtype=dtype)
    ref_out=ir.ops.rms_norm.impls['native'].impl_fn(ref_total,None,1e-6)
    torch.testing.assert_close(x,ref_out,**ir.ops.fused_add_rms_norm.get_tolerance(dtype))
    expected_residual=array(ref_total)
    np.testing.assert_array_equal(carried,expected_residual)
    for t,b in zip(old,before):np.testing.assert_array_equal(array(t),b)
    np.testing.assert_array_equal(array(old_consumer),before[0]+3.)
    for a,e in zip(aliases,[actual,carried]):np.testing.assert_array_equal(array(a),e.reshape(-1))
    assert ptr==[t.data_ptr()for t in inputs+aliases]
    for p,v in [(xp,7.),(rp,-9.)]:
        np.testing.assert_array_equal(array(p)[:4],np.full(4,v,np.float32));np.testing.assert_array_equal(array(p)[-4:],np.full(4,v,np.float32))
    assert np.isfinite(actual).all()and np.isfinite(carried).all()
    np.testing.assert_array_equal(array(x.float()+1.),actual+1.)
    if rows:
        # Both IR overloads must retain their existing ownership contracts.
        original_x=torch.tensor(before[0],dtype=dtype,device='cuda');original_r=torch.tensor(before[1],dtype=dtype,device='cuda')
        p0=[t.data_ptr()for t in [original_x,original_r]]
        with ir.ops.fused_add_rms_norm.set_priority(['vllm_c','native']):
            d,dr=ir.ops.fused_add_rms_norm(original_x,original_r,None,1e-6)
            assert d.data_ptr()!=p0[0]and dr.data_ptr()!=p0[1]
            np.testing.assert_array_equal(array(original_x),before[0]);np.testing.assert_array_equal(array(original_r),before[1])
            inplace,inplace_r=ir.ops.fused_add_rms_norm.maybe_inplace(original_x,original_r,None,1e-6)
            assert [inplace.data_ptr(),inplace_r.data_ptr()]==p0
            torch.testing.assert_close(d,inplace,atol=0,rtol=0);torch.testing.assert_close(dr,inplace_r,atol=0,rtol=0)
    tag=f'unweighted_fused_{str(dtype).split(".")[-1]}_{rows}_{hidden}'
    for name,value in [('input',before[0]),('residual',before[1]),('output',actual),('carried',carried)]:save(tag+'_'+name,value)


@pytest.mark.parametrize('case',['missing_epsilon','extra_keyword','extra_positional'])
def test_unweighted_fused_binding_errors_leave_storage_unchanged(case):
    x=torch.ones((1,128),device='cuda',dtype=torch.float32);r=torch.full_like(x,3.)
    ts=[x,r,x.view(-1),r.view(-1)];before=[array(t)for t in ts];ptr=[t.data_ptr()for t in ts]
    with pytest.raises((TypeError,RuntimeError)):
        if case=='missing_epsilon':torch.ops._C.fused_add_rms_norm(x,r,None)
        elif case=='extra_keyword':torch.ops._C.fused_add_rms_norm(x,r,None,1e-6,unknown=True)
        else:torch.ops._C.fused_add_rms_norm(x,r,None,1e-6,False)
    for t,b in zip(ts,before):np.testing.assert_array_equal(array(t),b)
    assert ptr==[t.data_ptr()for t in ts]
