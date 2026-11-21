"""Batched MoE binding ABI validation without allocating real tensors."""
from types import SimpleNamespace
import jittor as jt
import pytest
from jittor.compat.transaction import TransactionConflict
from jittor_vllm import moe_ops as ops


class Tensor(jt.Var):
    def __init__(self, size, ptr):
        self.shape=(size,);self.ptr=ptr;self.dtype='int32'
        self.device='cuda:0';self.is_cuda=True;self.contiguous=True
    def is_contiguous(self):return self.contiguous
    def data_ptr(self):return self.ptr
    def numel(self):return self.shape[0]
    def element_size(self):return 4


def inputs():return [Tensor(5,1000),Tensor(40,2000),Tensor(10,3000),Tensor(1,4000)]


def test_exact_original_buffers_forwarded_to_cuda(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    monkeypatch.setattr(ops,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append((name,xs))))
    assert ops.batched_moe_align_block_size(8,4,*args)is None
    assert calls==[('jittor_vllm.cuda_batched_moe_alignment',(8,4,*args))]
    assert [t.data_ptr()for t in args]==[1000,2000,3000,4000]


@pytest.mark.parametrize('case,error',[
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('dtype',ValueError),('rank',ValueError),('stride',ValueError),
 ('negative_max',ValueError),('zero_block',ValueError),('bool_block',ValueError),
 ('empty_experts',NotImplementedError),('many_experts',NotImplementedError),
 ('overflow',ValueError),('sorted_size',ValueError),('expert_size',ValueError),
 ('total_size',ValueError),('overlap_counts',ValueError),('overlap_outputs',ValueError)])
def test_invalid_metadata_never_launches(monkeypatch,case,error):
    args=inputs();maximum,block=8,4
    monkeypatch.setattr(ops,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('invalid ABI reached CUDA')
    monkeypatch.setattr(ops,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[2].device='cuda:1'
    if case=='dtype':args[0].dtype='int64'
    if case=='rank':args[0].shape=(1,5)
    if case=='stride':args[1].contiguous=False
    if case=='negative_max':maximum=-1
    if case=='zero_block':block=0
    if case=='bool_block':block=True
    if case=='empty_experts':args[0].shape=(0,)
    if case=='many_experts':args[0].shape=(1025,)
    if case=='overflow':maximum=2147483647
    if case=='sorted_size':args[1].shape=(39,)
    if case=='expert_size':args[2].shape=(11,)
    if case=='total_size':args[3].shape=(2,)
    if case=='overlap_counts':args[1].ptr=1004
    if case=='overlap_outputs':args[2].ptr=2004
    with pytest.raises(error):ops.batched_moe_align_block_size(maximum,block,*args)


def test_foreign_batched_registration_is_not_overwritten():
    foreign=object();namespace=SimpleNamespace(_ops={'batched_moe_align_block_size':foreign})
    target=SimpleNamespace(ops=SimpleNamespace(_namespaces={'_moe_C':namespace}))
    with pytest.raises(TransactionConflict):ops.register(target)
    assert namespace._ops=={'batched_moe_align_block_size':foreign}
