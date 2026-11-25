"""New partial-vector RMSNorm domain: actual CUDA values/readers/backing."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops
from vllm import ir


def array(t):
    return t.detach().float().cpu().numpy().copy()


def save(name,a):
    if os.environ.get('B1_OUT'):
        np.save(Path(os.environ['B1_OUT'])/(name+'.npy'),a)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('shape',[(1,5120),(8,5120),(17,5120),(32,5120),(255,5120),
                                (1,7168),(8,7168),(17,7168),(32,7168),(255,7168),
                                (2,3,5120),(2,2,3,7168)])
@pytest.mark.parametrize('weighted',[False,True])
@torch.inference_mode()
def test_partial_block_values_repeats_and_output_readers(dtype,shape,weighted):
    rng=np.random.default_rng(4173)
    x=torch.tensor(rng.normal(size=shape).astype(np.float32),dtype=dtype,device='cuda')
    w=torch.tensor(rng.uniform(.5,1.5,size=shape[-1]).astype(np.float32),dtype=dtype,device='cuda') if weighted else None
    before=array(x);before_w=array(w) if w is not None else None
    parent=torch.full((x.numel()+32,),7.,dtype=dtype,device='cuda')
    out=parent[16:-16].view(*shape);alias=out.view(-1);ptr=out.data_ptr();identity=id(out)
    expected=before.astype(np.float64);expected/=np.sqrt(np.mean(expected*expected,axis=-1,keepdims=True)+1e-6)
    if before_w is not None:expected*=before_w
    tol=ir.ops.rms_norm.get_tolerance(dtype);previous=array(out);outputs=[]
    tag=f'{str(dtype).split(".")[-1]}_{"x".join(map(str,shape))}_{weighted}'
    for step in range(3):
        old=out.clone();consumer=out.float()+3.
        assert ops.rms_norm(out,x,w,1e-6) is None
        y=array(out);outputs.append(y)
        np.testing.assert_allclose(y,expected,**tol);assert np.isfinite(y).all()
        if step:np.testing.assert_array_equal(y,outputs[0])
        assert out.data_ptr()==ptr==alias.data_ptr() and id(out)==identity
        np.testing.assert_array_equal(array(alias),y.reshape(-1))
        np.testing.assert_array_equal(array(old),previous)
        np.testing.assert_array_equal(array(consumer),previous+3.)
        np.testing.assert_array_equal(array(parent)[:16],7.)
        np.testing.assert_array_equal(array(parent)[-16:],7.)
        np.testing.assert_array_equal(array(x),before)
        if w is not None:np.testing.assert_array_equal(array(w),before_w)
        save(tag+f'_output{step}',y);previous=y.copy()
    save(tag+'_input',before)
    if w is not None:save(tag+'_weight',before_w)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('hidden',[5120,7168])
@torch.inference_mode()
def test_partial_block_exact_alias_and_old_readers(dtype,hidden):
    rng=np.random.default_rng(4174)
    x=torch.tensor(rng.normal(size=(17,hidden)).astype(np.float32),dtype=dtype,device='cuda')
    w=torch.tensor(rng.uniform(.5,1.5,size=hidden).astype(np.float32),dtype=dtype,device='cuda')
    before=array(x);bw=array(w);old=x.clone();consumer=x.float()+3.
    alias=x.view(-1);ptr=x.data_ptr();identity=id(x)
    expected=before.astype(np.float64);expected/=np.sqrt(np.mean(expected*expected,axis=-1,keepdims=True)+1e-6);expected*=bw
    assert ops.rms_norm(x,x,w,1e-6) is None
    y=array(x);np.testing.assert_allclose(y,expected,**ir.ops.rms_norm.get_tolerance(dtype))
    assert id(x)==identity and x.data_ptr()==ptr==alias.data_ptr()
    np.testing.assert_array_equal(array(old),before);np.testing.assert_array_equal(array(consumer),before+3.)
    np.testing.assert_array_equal(array(alias),y.reshape(-1));np.testing.assert_array_equal(array(w),bw)
    tag=f'alias_{str(dtype).split(".")[-1]}_{hidden}'
    save(tag+'_input',before);save(tag+'_weight',bw);save(tag+'_output',y)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('hidden',[5120,7168])
@torch.inference_mode()
def test_partial_block_nonfinite_masks_and_zero_sign(dtype,hidden):
    values=np.ones((5,hidden),np.float32);values[0]=0.;values[0,1::2]=-0.
    values[1,0]=np.nan;values[2,0]=np.inf;values[3,0]=-np.inf
    weights=np.ones(hidden,np.float32);weights[5]=-1.;weights[8]=np.inf;weights[9]=np.nan
    x=torch.tensor(values,dtype=dtype,device='cuda');w=torch.tensor(weights,dtype=dtype,device='cuda')
    before=array(x);bw=array(w);out=torch.empty_like(x);ptr=out.data_ptr();outputs=[]
    with np.errstate(invalid='ignore'):
        expected=before/np.sqrt(np.mean(before*before,axis=-1,keepdims=True)+np.float32(1e-6))*bw
    for i in range(2):
        assert ops.rms_norm(out,x,w,1e-6) is None
        y=array(out);outputs.append(y);assert out.data_ptr()==ptr
        for mask in [np.isnan,np.isposinf,np.isneginf]:np.testing.assert_array_equal(mask(y),mask(expected))
        finite=np.isfinite(expected);np.testing.assert_allclose(y[finite],expected[finite],**ir.ops.rms_norm.get_tolerance(dtype))
        zero=finite&(expected==0);np.testing.assert_array_equal(np.signbit(y[zero]),np.signbit(expected[zero]))
        if i:np.testing.assert_array_equal(y.view(np.uint32),outputs[0].view(np.uint32))
        save(f'special_{str(dtype).split(".")[-1]}_{hidden}_{i}',y)
    np.testing.assert_array_equal(array(x).view(np.uint32),before.view(np.uint32))
    np.testing.assert_array_equal(array(w).view(np.uint32),bw.view(np.uint32))


@pytest.mark.parametrize('case',['missing','extra_positional','extra_keyword'])
def test_partial_block_binding_errors_do_not_write(case):
    x=torch.ones((17,5120),dtype=torch.float16,device='cuda');w=torch.ones(5120,dtype=torch.float16,device='cuda');out=torch.full_like(x,7.)
    before=array(out);alias=out.view(-1);ptr=out.data_ptr()
    with pytest.raises((TypeError,RuntimeError)):
        if case=='missing':ops.rms_norm(out,x,w)
        elif case=='extra_positional':ops.rms_norm(out,x,w,1e-6,object())
        else:ops.rms_norm(out,x,w,1e-6,unexpected=True)
    assert ptr==out.data_ptr()==alias.data_ptr()
    np.testing.assert_array_equal(array(out),before);np.testing.assert_array_equal(array(alias),before.reshape(-1))
