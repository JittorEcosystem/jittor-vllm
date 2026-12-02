"""Actual CPU tensors, original vLLM dispatch, no fake kernel or capability."""
import numpy as np
import pytest
import torch
from jittor_vllm import cpu_linear as api
from vllm.model_executor.layers import utils

pytestmark = pytest.mark.runtime

@pytest.mark.parametrize("dtype", [torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize("remove", [True,False])
def test_dense_values_and_live_parameter_replacement(dtype,remove):
    layer=torch.nn.Linear(3,2,bias=False,dtype=dtype)
    layer.weight=torch.nn.Parameter(torch.tensor([[1,2,3],[-1,0,2]],dtype=dtype),requires_grad=False)
    original=layer.weight
    utils.dispatch_cpu_unquantized_gemm(layer,remove)
    assert layer.weight is original and dict(layer.named_parameters())["weight"] is original
    x=torch.tensor([[2,3,4]],dtype=dtype)
    np.testing.assert_array_equal(utils.cpu_unquantized_gemm(layer,x,layer.weight).float().numpy(),[[20,6]])
    layer.weight=torch.nn.Parameter(torch.tensor([[0,1,0],[1,0,0]],dtype=dtype),requires_grad=False)
    np.testing.assert_array_equal(utils.cpu_unquantized_gemm(layer,x,layer.weight).float().numpy(),[[3,2]])
    assert not hasattr(torch.cpu,"_is_amx_tile_supported")

@pytest.mark.parametrize("shape,dtype", [((2,3,4),torch.float32),((3,),torch.float32),((2,3),torch.int64)])
def test_invalid_matrix_refused(shape,dtype):
    layer=torch.nn.Module();layer.weight=torch.nn.Parameter(torch.zeros(shape,dtype=dtype),requires_grad=False)
    with pytest.raises(ValueError,match="floating matrix"):
        utils.dispatch_cpu_unquantized_gemm(layer,False)
    assert not hasattr(layer,"cpu_linear")

def test_meta_refused_without_read_or_materialization():
    layer=torch.nn.Linear(3,2,device="meta");original=layer.weight
    utils.dispatch_cpu_unquantized_gemm(layer,False)
    assert layer.cpu_linear is torch.nn.functional.linear
    assert layer.weight is original and original.is_meta
    with pytest.raises(NotImplementedError):original.cpu()

def test_plain_tensor_is_not_a_parameter():
    layer=torch.nn.Module();layer.weight=torch.zeros((2,3))
    with pytest.raises(TypeError,match="Parameter"):
        utils.dispatch_cpu_unquantized_gemm(layer,False)

def test_wrong_source_refused(monkeypatch):
    monkeypatch.setattr(api,"SOURCE_SHA256","0"*64)
    monkeypatch.delattr(utils,api._MARKER)
    with pytest.raises(RuntimeError,match="source/module"):
        api.patch(utils)

def test_replaced_original_callable_refused(monkeypatch):
    monkeypatch.delattr(utils,api._MARKER)
    monkeypatch.setattr(utils,"dispatch_cpu_unquantized_gemm",lambda *args:None)
    with pytest.raises(RuntimeError):api.patch(utils)
