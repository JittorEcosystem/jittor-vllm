"""Actual original EngineCoreOutput Tensor protocol and lifetime semantics."""
import gc,json
from pathlib import Path
import numpy as np
import pytest
import torch
import jittor as jt
from jittor_vllm import msgpack_tensor as api
from vllm.v1.engine import EngineCoreOutput
from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
pytestmark=pytest.mark.runtime
CASES=json.loads((Path(__file__).parent/"fixtures/msgpack_native_wire.json").read_text())["cases"]

@pytest.mark.parametrize("case",CASES)
def test_wire_is_byte_identical_to_actual_native_torch_original_vllm(case):
    tensor=torch.tensor([[0,1,0],[1,0,1]],dtype=getattr(torch,case["dtype"]),device="cpu")
    encoded=MsgpackEncoder(size_threshold=case["threshold"]).encode(EngineCoreOutput(request_id="original-wire",new_token_ids=[],pooling_output=tensor))
    assert [bytes(x).hex()for x in encoded]==case["frames_hex"]
    decoded=MsgpackDecoder(EngineCoreOutput).decode(encoded)
    assert tuple(decoded.pooling_output.shape)==(2,3)
    assert decoded.pooling_output.dtype==tensor.dtype
    np.testing.assert_array_equal(decoded.pooling_output.numpy(),tensor.numpy())
    del tensor,encoded;gc.collect()
    np.testing.assert_array_equal(decoded.pooling_output.to(torch.int32).numpy(),[[0,1,0],[1,0,1]])

@pytest.mark.parametrize("shape",[(),(0,2),(2,3)])
def test_scalar_empty_and_noncontiguous_layout(shape):
    x=torch.tensor(2.,device="cpu")if not shape else torch.zeros(shape,device="cpu")
    if shape==(2,3):x=torch.arange(6,dtype=torch.float32,device="cpu").reshape(3,2).transpose(0,1)
    encoded=MsgpackEncoder(size_threshold=0).encode(EngineCoreOutput(request_id="edge",new_token_ids=[],pooling_output=x))
    out=MsgpackDecoder(EngineCoreOutput).decode(encoded).pooling_output
    assert tuple(out.shape)==shape
    np.testing.assert_array_equal(x.numpy(),out.numpy())

def test_forged_shape_property_is_refused_before_byte_encoding(monkeypatch):
    obj=torch.zeros((2,3),device="cpu")
    monkeypatch.setattr(torch.Tensor,"shape",property(lambda self:(6,)))
    with pytest.raises(RuntimeError,match="getter disagrees"):
        MsgpackEncoder().encode(EngineCoreOutput(request_id="bad",new_token_ids=[],pooling_output=obj))

def test_wrong_original_source_is_refused(monkeypatch):
    import vllm.v1.serial_utils as module
    monkeypatch.setattr(module,api._MARKER,False)
    monkeypatch.setattr(api,"SOURCE_SHA256","0"*64)
    with pytest.raises(RuntimeError,match="source SHA"):api.patch_msgpack(module)

def test_oob_provider_sees_the_original_scalar_and_receives_original_metadata():
    from vllm.v1.serial_utils import OOBTensorConsumer
    scalar=torch.tensor(2.,device="cpu")
    seen=[]
    class Store(OOBTensorConsumer):
        def new_message(self):seen.clear()
        def __call__(self,tensor):
            seen.append(tensor)
            return {"slot":0}
    frames=MsgpackEncoder(size_threshold=0,oob_tensor_consumer=Store()).encode(EngineCoreOutput(request_id="oob",new_token_ids=[],pooling_output=scalar))
    assert seen==[scalar]and tuple(seen[0].shape)==()
    def provider(dtype,shape,meta):
        assert shape==[]and meta=={"slot":0}  # Original Msgpack decoder uses a list.
        return seen[0]
    output=MsgpackDecoder(EngineCoreOutput,oob_tensor_provider=provider).decode(frames)
    assert output.pooling_output is scalar
