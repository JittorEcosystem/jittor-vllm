"""Actual source-current CPU frontend math, never the opaque Host carrier."""
import numpy as np
import pytest
import torch
import vllm
from jittor_vllm import acl_jina as api

pytestmark=pytest.mark.runtime


def tensor(values,dtype=torch.float32):
    return torch.tensor(values,dtype=dtype,device="cpu")


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_real_packed_bidirectional_attention(dtype):
    rng=np.random.default_rng(71)
    arrays=[rng.normal(0,.2,(5,2,4)).astype(np.float32)for _ in range(3)]
    q,k,v=[tensor(x,dtype)for x in arrays]
    actual=api.encoder_attention(q,k,v,tensor([0,3,5],torch.int32),.5).float().numpy()
    # Reference actual rounded operands, not unrounded BF16 input literals.
    qq,kk,vv=[x.float().numpy()for x in(q,k,v)];parts=[]
    for start,end in((0,3),(3,5)):
        scores=np.einsum('thd,shd->hts',qq[start:end],kk[start:end])*.5
        scores-=scores.max(-1,keepdims=True);prob=np.exp(scores);prob/=prob.sum(-1,keepdims=True)
        parts.append(np.einsum('hts,shd->thd',prob,vv[start:end]))
    expected=np.concatenate(parts)
    np.testing.assert_allclose(actual,expected,rtol=1e-5 if dtype==torch.float32 else .02,atol=1e-6 if dtype==torch.float32 else .002)


@pytest.mark.parametrize("starts",[[1,3,5],[0,3,4],[0,3,3,5],[0]])
def test_bad_sequence_boundaries_refused(starts):
    x=tensor(np.ones((5,2,4),np.float32))
    with pytest.raises(ValueError,match="boundaries"):
        api.encoder_attention(x,x,x,tensor(starts,torch.int32),.5)


def test_dtype_and_foreign_tensor_refused():
    x=tensor(np.ones((2,1,4),np.float32));cu=tensor([0,2],torch.int32)
    with pytest.raises(ValueError,match="dtype"):
        api.encoder_attention(x,x.to(torch.bfloat16),x,cu,.5)
    class Foreign:
        device="cpu"
        placement_backend=0
    with pytest.raises(TypeError):api.frontend(Foreign())


def test_unpacked_cpu_gemm_keeps_actual_parameter():
    from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm
    layer=torch.nn.Linear(3,2)
    original=layer.weight
    dispatch_cpu_unquantized_gemm(layer,True)
    assert layer.weight is original
    x=tensor([[1.,2.,3.]])
    np.testing.assert_allclose(layer.cpu_linear(x,layer.weight,layer.bias).numpy(),torch.nn.functional.linear(x,layer.weight,layer.bias).numpy())


def test_wrong_live_source_is_refused(monkeypatch):
    monkeypatch.setitem(api.SOURCES,'vllm/model_executor/models/roberta.py','0'*64)
    with pytest.raises(RuntimeError,match="source changed"):api.verify_sources()
