"""CUDA private NewGELU value/storage checks with unchanged upstream tolerances."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.activation import NewGELU
from vllm.config import VllmConfig, set_current_vllm_config
from runpy import run_path

# Load the unchanged pinned helper by path; this repository also owns a tests
# package, which must not replace upstream's tolerance definitions.
_defaults = run_path(str(Path(__file__).resolve().parents[1] /
                         'upstream/vllm/tests/kernels/allclose_default.py'))
get_default_atol = _defaults['get_default_atol']
get_default_rtol = _defaults['get_default_rtol']


def native_gelu_reference(values,dtype):
    """Independent host oracle for pinned activation_kernels.cu::gelu_new_kernel.

    The old NewGELU casts its intermediates to T. A high-precision GELU or
    Jittor's pow-based forward_native is not the Native low-dtype oracle.
    """
    def cast(x):
        a=np.asarray(x,dtype=np.float32)
        if dtype==torch.float16:return a.astype(np.float16).astype(np.float32)
        if dtype==torch.bfloat16:
            bits=np.ascontiguousarray(a).view(np.uint32)
            rounded=(bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)
            return rounded.view(np.float32).reshape(a.shape)
        return a
    x=cast(values)
    x3=cast(cast(x*x)*x)
    inner=cast(np.float32(.79788456)*cast(x+cast(np.float32(.044715)*x3)))
    t=cast(np.tanh(inner))
    return cast(cast(np.float32(.5)*x)*cast(np.float32(1.)+t))


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('rows,width',[(4,128),(3,17),(2,513)])
def test_new_gelu_keeps_backing_and_matches_native_formula(dtype,rows,width):
    values=np.linspace(-6.,6.,rows*width,dtype=np.float32).reshape(rows,width)
    x=torch.tensor(values,device='cuda',dtype=dtype)
    backing=torch.full((rows+2,width),-11.,device='cuda',dtype=dtype)
    out=backing[1:rows+1];ptrs=(out.data_ptr(),backing.data_ptr(),x.data_ptr())
    with set_current_vllm_config(VllmConfig()):
        layer=NewGELU()
    for step in range(2):
        if step:x.copy_(torch.tensor(-values,device='cuda',dtype=dtype))
        assert torch.ops._C.gelu_new(out,x)is None
        # Force an immediate CUDA consumer before checking the backing view.
        total=out.float().sum().item()
        ref=native_gelu_reference(values if step==0 else -values,dtype)
        np.testing.assert_allclose(out.float().cpu().numpy(),ref,atol=get_default_atol(out),rtol=get_default_rtol(out))
        torch.testing.assert_close(backing[1:rows+1],out,atol=0,rtol=0)
        assert torch.equal(backing[0],torch.full_like(backing[0],-11.))
        assert torch.equal(backing[-1],torch.full_like(backing[-1],-11.))
        assert (out.data_ptr(),backing.data_ptr(),x.data_ptr())==ptrs
        expected=values if step==0 else -values
        np.testing.assert_array_equal(x.float().cpu().numpy(),torch.tensor(expected,dtype=dtype).float().numpy())
        assert np.isfinite(total)
        result=layer.forward_cuda(x)
        torch.testing.assert_close(result,out,atol=0,rtol=0)
        root=os.environ.get('B1_OUT')
        if root:np.save(Path(root)/('gelu_'+str(dtype).split('.')[-1]+'_'+str(rows)+'x'+str(width)+'_step'+str(step)+'.npy'),out.float().cpu().numpy(),allow_pickle=False)
