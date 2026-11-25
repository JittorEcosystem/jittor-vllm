"""Pending old readers and caller output backing across repeated CUDA writes."""
import os
from pathlib import Path
from runpy import run_path
import numpy as np
import pytest
import torch
from vllm import _custom_ops

_defaults=run_path(str(Path(__file__).resolve().parents[1]/'upstream/vllm/tests/kernels/allclose_default.py'))
def arr(t):return t.detach().float().cpu().numpy().copy()
def save(name,t):
    if os.environ.get('B1_OUT'):np.save(Path(os.environ['B1_OUT'])/(name+'.npy'),t)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('shape',[(2,64),(2,2,34)])
@torch.inference_mode()
def test_pending_readers_repeated_writes_alias_guard(dtype,shape):
    x=torch.zeros(shape,dtype=dtype,device='cuda');outshape=shape[:-1]+(shape[-1]//2,)
    parent=torch.full((int(np.prod(outshape))+16,),-13.,dtype=dtype,device='cuda');out=parent[8:-8].view(outshape);out.fill_(-7.);alias=out.view(-1)
    torch.cuda.synchronize();ptr=out.data_ptr();identity=id(out);previous=arr(out)
    for step in range(2):
        if step:x.copy_(torch.tensor(np.linspace(-10,10,int(np.prod(shape)),dtype=np.float32).reshape(shape),dtype=dtype,device='cuda'))
        inputs=arr(x);old=out.clone();old_expr=out.float()+3.
        assert torch.ops._C.swigluoai_and_mul(out,x,1.702,7.) is None
        consumer=out.float()*2.+1.;actual=arr(out)
        captures={'old':arr(old),'old_expression':arr(old_expr),'new':actual,'new_consumer':arr(consumer),'alias':arr(alias),'parent':arr(parent),'input':arr(x)}
        for name,value in captures.items():save(str(dtype).split('.')[-1]+'_'+'x'.join(map(str,shape))+'_'+str(step)+'_'+name,value)
        np.testing.assert_array_equal(captures['old'],previous)
        np.testing.assert_array_equal(captures['old_expression'],previous+3.)
        np.testing.assert_array_equal(captures['new_consumer'],actual*2.+1.)
        np.testing.assert_array_equal(captures['alias'],actual.reshape(-1))
        np.testing.assert_array_equal(captures['input'],inputs)
        np.testing.assert_array_equal(captures['parent'][:8],np.full(8,-13.))
        np.testing.assert_array_equal(captures['parent'][-8:],np.full(8,-13.))
        assert id(out)==identity and out.data_ptr()==ptr==alias.data_ptr()
        gate=np.fmin(inputs[...,::2],7.);up=np.fmax(np.fmin(inputs[...,1::2],7.),-7.)
        expected=((up+1.)*gate)/(1.+np.exp(-gate*np.float32(1.702)))
        expected=torch.tensor(expected,dtype=dtype,device='cpu').float().numpy()
        np.testing.assert_allclose(actual,expected,atol=_defaults['get_default_atol'](out),rtol=_defaults['get_default_rtol'](out))
        previous=actual.copy()


@pytest.mark.skipif(os.environ.get('B1_ROLE')!='jittor',reason='Adapter unsafe-domain rejection; do not launch Native undefined inputs')
@pytest.mark.parametrize('invalid',['overlap','alpha'])
def test_invalid_calls_preserve_original_output(invalid):
    x=torch.ones((2,64),dtype=torch.float32,device='cuda');out=x.view(-1)[:64].view(2,32)if invalid=='overlap'else torch.full((2,32),-7.,dtype=torch.float32,device='cuda')
    before=arr(out);alias=out.view(-1);ptr=out.data_ptr()
    with pytest.raises(ValueError):torch.ops._C.swigluoai_and_mul(out,x,0. if invalid=='alpha'else 1.702,7.)
    assert ptr==out.data_ptr()==alias.data_ptr()
    np.testing.assert_array_equal(arr(out),before);np.testing.assert_array_equal(arr(alias),before.reshape(-1))
