"""Ordinary MoE private ABI guards; no CUDA allocation in Host checks."""
from types import SimpleNamespace
import pytest
from jittor_vllm import moe_ops as ops
from test_batched_moe_alignment_contract import Tensor


def inputs():
    route=Tensor(6,1000);route.shape=(3,2)
    route.numel=lambda:6
    return [route,Tensor(192,2000),Tensor(6,4000),Tensor(1,5000)]


def test_route_buffers_and_optional_map_forwarded(monkeypatch):
    args=inputs();mapping=Tensor(32,6000);calls=[]
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    monkeypatch.setattr(ops,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append((name,xs))))
    assert ops.moe_align_block_size(args[0],32,32,*args[1:],mapping)is None
    assert calls==[('jittor_vllm.cuda_moe_alignment',(args[0],32,32,*args[1:],mapping))]


@pytest.mark.parametrize('case,error',[
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('route_dtype',NotImplementedError),('out_dtype',ValueError),('rank',ValueError),
 ('stride',ValueError),('experts',NotImplementedError),('zero_block',ValueError),
 ('bool_block',ValueError),('capacity',ValueError),('expert_size',ValueError),
 ('total_size',ValueError),('map_dtype',ValueError),('map_shape',ValueError),
 ('map_device',ValueError),('overlap_input',ValueError),('overlap_outputs',ValueError),
 ('overlap_map',ValueError)])
def test_invalid_metadata_never_launches(monkeypatch,case,error):
    args=inputs();mapping=Tensor(32,6000);experts,block=32,32
    monkeypatch.setattr(ops,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('invalid metadata launched')
    monkeypatch.setattr(ops,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[1].device='cuda:1'
    if case=='route_dtype':args[0].dtype='float32'
    if case=='out_dtype':args[1].dtype='int64'
    if case=='rank':args[0].shape=(6,)
    if case=='stride':args[1].contiguous=False
    if case=='experts':experts=993
    if case=='zero_block':block=0
    if case=='bool_block':block=True
    if case=='capacity':args[1].shape=(191,)
    if case=='expert_size':args[2].shape=(5,)
    if case=='total_size':args[3].shape=(2,)
    if case=='map_dtype':mapping.dtype='int64'
    if case=='map_shape':mapping.shape=(31,)
    if case=='map_device':mapping.device='cuda:1'
    if case=='overlap_input':args[1].ptr=1004
    if case=='overlap_outputs':args[2].ptr=2012
    if case=='overlap_map':mapping.ptr=2100
    with pytest.raises(error):ops.moe_align_block_size(args[0],experts,block,*args[1:],mapping)
