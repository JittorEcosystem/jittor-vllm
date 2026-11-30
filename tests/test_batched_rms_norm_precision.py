"""Real tensor regression; default CPU, optional device set by independent runner."""
import os
import numpy as np
import pytest
import jittor as jt
import torch
from jittor_vllm.custom_ops import _rms_norm


@pytest.mark.parametrize("shape",[(28,17,128),(1,5,2,128),(28,13,8,128),(6,3,4,769)])
@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16,torch.float32])
def test_outer_row_gamma_is_bitwise_equal_to_original_loop(shape,dtype):
    device=os.environ.get("JITTOR_TEST_DEVICE","cpu")
    rng=np.random.RandomState(42)
    with torch.inference_mode():
        x=torch.tensor(rng.normal(size=shape).astype("float32")*.1,device=device,dtype=dtype)
        weight=torch.tensor(rng.normal(size=(shape[0],shape[-1])).astype("float32")*.1+1,
                            device=device,dtype=dtype)
        out=torch.empty_like(x);reference=torch.empty_like(x);alias=out.view(-1)
        pointer=out.data_ptr()
        for row in range(shape[0]):_rms_norm(reference[row],x[row],weight[row],1e-6)
        _rms_norm(out,x,weight,1e-6)
        torch.testing.assert_close(out,reference,atol=0,rtol=0)
        torch.testing.assert_close(alias,reference.reshape(-1),atol=0,rtol=0)
        assert out.data_ptr()==pointer


@pytest.mark.parametrize("weight_shape",[(3,128),(4,64),(1,128)])
def test_all_invalid_weight_shapes_reject_before_any_output_write(weight_shape):
    device=os.environ.get("JITTOR_TEST_DEVICE","cpu")
    with torch.inference_mode():
        x=torch.ones((4,8,128),device=device);out=torch.zeros_like(x)
        with pytest.raises(RuntimeError):_rms_norm(out,x,torch.ones(weight_shape,device=device),1e-6)
        torch.testing.assert_close(out,torch.zeros_like(x),atol=0,rtol=0)
