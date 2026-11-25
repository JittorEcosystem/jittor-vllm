"""Frozen vLLM private RMSNorm repeatability, values and backing on CUDA."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops
from vllm import ir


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
