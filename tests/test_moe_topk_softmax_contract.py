"""Default MoE router ABI validation and owned registry guards."""
from types import SimpleNamespace
import jittor as jt
import pytest
from jittor_vllm import moe_ops as ops
from jittor.compat.transaction import TransactionConflict


class Tensor(jt.Var):
    def __init__(self,shape,dtype,ptr):
        self.shape,self.dtype,self.ptr=shape,dtype,ptr
        self.device,self.is_cuda,self.contiguous='cuda:0',True,True
    def is_contiguous(self):return self.contiguous
    def data_ptr(self):return self.ptr
    def numel(self):
        n=1
        for x in self.shape:n*=x
        return n
    def element_size(self):return 8 if self.dtype=='int64'else 4


def args():return [Tensor((2,3),'float32',1000),Tensor((2,3),'int64',2000),Tensor((2,3),'int32',3000),Tensor((2,6),'bfloat16',4000),False,None,None]


def test_exact_buffers_and_scalar_options_forwarded(monkeypatch):
    xs=args();calls=[]
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    monkeypatch.setattr(ops.jt,'sync_all',lambda wait:calls.append(('sync',wait)),raising=False)
    monkeypatch.setattr(ops,'import_module',lambda n:SimpleNamespace(launch=lambda *a:calls.append((n,a))))
    assert ops.topk_softmax(*xs)is None
    assert calls==[('sync',True),('jittor_vllm.cuda_topk_softmax',tuple(xs))]


@pytest.mark.parametrize('case,error',[
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('stride',NotImplementedError),('gate_dtype',NotImplementedError),
 ('weight_dtype',ValueError),('id_dtype',NotImplementedError),('source_dtype',ValueError),
 ('rank',ValueError),('shape',ValueError),('experts',NotImplementedError),
 ('k',NotImplementedError),('overflow',ValueError),('bias',ValueError),
 ('padding',ValueError),('renorm',TypeError),('overlap_input',ValueError),('overlap_outputs',ValueError)])
def test_invalid_metadata_never_launches(monkeypatch,case,error):
    xs=args();monkeypatch.setattr(ops,'_native_cuda',lambda:case!='backend')
    monkeypatch.setattr(ops.jt,'sync_all',lambda *a:pytest.fail('invalid metadata must not synchronize'),raising=False)
    def refuse(n):raise AssertionError('invalid metadata launched routing')
    monkeypatch.setattr(ops,'import_module',refuse)
    if case=='cpu':xs[0].is_cuda=False
    if case=='device':xs[1].device='cuda:1'
    if case=='stride':xs[3].contiguous=False
    if case=='gate_dtype':xs[3].dtype='int32'
    if case=='weight_dtype':xs[0].dtype='float16'
    if case=='id_dtype':xs[1].dtype='float32'
    if case=='source_dtype':xs[2].dtype='int64'
    if case=='rank':xs[3].shape=(12,)
    if case=='shape':xs[1].shape=(2,2)
    if case=='experts':xs[3].shape=(2,1025)
    if case=='k':xs[0].shape=(2,7)
    if case=='overflow':
        for x in xs[:3]:x.shape=(2147483647,3)
        xs[3].shape=(2147483647,6)
    if case=='bias':xs[5]=Tensor((6,),'float16',6000)
    if case=='padding':xs[6]=Tensor((1,),'bool',7000)
    if case=='renorm':xs[4]=1
    if case=='overlap_input':xs[0].ptr=4004
    if case=='overlap_outputs':xs[1].ptr=1004
    with pytest.raises(error):ops.topk_softmax(*xs)


def test_foreign_router_not_overwritten():
    op=object();ns=SimpleNamespace(_ops={'topk_softmax':op})
    with pytest.raises(TransactionConflict):ops.register(SimpleNamespace(ops=SimpleNamespace(_namespaces={'_moe_C':ns})))
    assert ns._ops=={'topk_softmax':op}


def test_empty_rows_neither_synchronize_nor_launch(monkeypatch):
    xs=args()
    for value in xs[:4]:value.shape=(0,value.shape[1])
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    def refuse(*args):raise AssertionError('empty routing must not synchronize or launch')
    monkeypatch.setattr(ops.jt,'sync_all',refuse,raising=False)
    monkeypatch.setattr(ops,'import_module',refuse)
    assert ops.topk_softmax(*xs)is None


def test_sync_failure_propagates_before_kernel_import(monkeypatch):
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    def fail(wait):
        assert wait is True
        raise RuntimeError('synchronization failed')
    def refuse(name):raise AssertionError('failed synchronization reached kernel import')
    monkeypatch.setattr(ops.jt,'sync_all',fail,raising=False)
    monkeypatch.setattr(ops,'import_module',refuse)
    with pytest.raises(RuntimeError,match='synchronization failed'):ops.topk_softmax(*args())
