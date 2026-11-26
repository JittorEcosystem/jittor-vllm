"""Pooling wire round trips and lifetime; model CUDA use is tested separately."""
import gc
import struct
import numpy as np
import pytest
import torch
from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder


@pytest.mark.parametrize('value',[3.25,-0.0,-4.5])
@pytest.mark.parametrize('threshold',[0,256])
def test_cpu_fp32_scalar_roundtrip_wire_shape_and_lifetime(value,threshold):
    tensor=torch.tensor(value,dtype=torch.float32,device='cpu')
    original_shape=tuple(tensor.shape);ptr=tensor.data_ptr()
    view=tensor.reshape(1)
    assert view.data_ptr()==ptr
    parts=MsgpackEncoder(size_threshold=threshold).encode(tensor)
    assert tuple(tensor.shape)==original_shape==() and tensor.data_ptr()==ptr
    decoded=MsgpackDecoder(torch.Tensor).decode(parts)
    assert tuple(decoded.shape)==() and decoded.dtype==torch.float32
    assert decoded.numpy().tobytes()==struct.pack('f',value)
    if threshold==0:
        del tensor,view;gc.collect()
        assert bytes(parts[1])==struct.pack('f',value)


@pytest.mark.parametrize('shape',[(1,),(2,3)])
def test_non_scalar_and_strided_export_unchanged(shape):
    n=__import__('math').prod(shape)
    tensor=torch.arange(1,n+1,dtype=torch.float32,device='cpu').reshape(shape)
    if len(shape)==2:tensor=tensor.transpose(0,1)
    expected=tensor.numpy().copy();parts=MsgpackEncoder().encode(tensor)
    decoded=MsgpackDecoder(torch.Tensor).decode(parts)
    assert tuple(decoded.shape)==tuple(tensor.shape)
    np.testing.assert_array_equal(decoded.numpy(),expected)


def test_out_of_band_consumer_keeps_original_scalar_object():
    class Consumer:
        def __init__(self):self.seen=[];self.messages=0
        def new_message(self):self.messages+=1
        def __call__(self,tensor):
            self.seen.append(tensor)
            return {'test_owner':'original-scalar'}
    tensor=torch.tensor(3.25,dtype=torch.float32,device='cpu');consumer=Consumer()
    encoder=MsgpackEncoder(size_threshold=0,oob_tensor_consumer=consumer)
    parts=encoder.encode(tensor)
    assert consumer.messages==1 and consumer.seen==[tensor]
    assert tuple(consumer.seen[0].shape)==() and len(parts)==1


@pytest.mark.parametrize('value',[500,0,-1,2**63-1,-2**63])
@pytest.mark.parametrize('threshold',[0,256])
def test_cpu_int64_audio_scalar_roundtrip_wire_shape_and_lifetime(value,threshold):
    tensor=torch.tensor(value,dtype=torch.int64,device='cpu')
    original_shape=tuple(tensor.shape);ptr=tensor.data_ptr()
    view=tensor.reshape(1)
    assert view.data_ptr()==ptr
    parts=MsgpackEncoder(size_threshold=threshold).encode(tensor)
    assert tuple(tensor.shape)==original_shape==() and tensor.data_ptr()==ptr
    decoded=MsgpackDecoder(torch.Tensor).decode(parts)
    assert tuple(decoded.shape)==() and decoded.dtype==torch.int64
    assert decoded.numpy().tobytes()==struct.pack('q',value)
    assert tensor.item()==value
    if threshold==0:
        del tensor,view;gc.collect()
        assert bytes(parts[1])==struct.pack('q',value)


def test_int64_out_of_band_consumer_keeps_original_scalar_object():
    class Consumer:
        def __init__(self):self.seen=[];self.messages=0
        def new_message(self):self.messages+=1
        def __call__(self,tensor):
            self.seen.append(tensor)
            return {'test_owner':'original-int64-audio-scalar'}
    tensor=torch.tensor(500,dtype=torch.int64,device='cpu');consumer=Consumer()
    parts=MsgpackEncoder(size_threshold=0,oob_tensor_consumer=consumer).encode(tensor)
    assert consumer.messages==1 and len(consumer.seen)==1 and consumer.seen[0] is tensor
    assert tuple(consumer.seen[0].shape)==() and len(parts)==1
