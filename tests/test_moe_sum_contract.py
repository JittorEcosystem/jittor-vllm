"""Validation and transaction ownership for the private MoE reduction ABI."""
from types import SimpleNamespace
import jittor as jt
import pytest
from jittor_vllm import moe_ops as ops
from jittor.compat.transaction import TransactionConflict


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', ptr=1000):
        self.shape,self.dtype,self.ptr=shape,dtype,ptr
        self.device,self.is_cuda,self.contiguous='cuda:0',True,True
        self.strides=[];s=1
        for n in reversed(shape):self.strides.insert(0,s);s*=n
    def stride(self):return tuple(self.strides)
    def is_contiguous(self):return self.contiguous
    def numel(self):
        n=1
        for v in self.shape:n*=v
        return n
    def data_ptr(self):return self.ptr
    def element_size(self):return 8 if self.dtype=='int64'else 4


def args():return [Tensor((2,3,4)),Tensor((2,4),ptr=10000),Tensor((2,3),'int64',20000),Tensor((5,),'int32',30000)]


def test_exact_strided_inputs_and_persistent_output_are_forwarded(monkeypatch):
    xs=args();xs[0].strides=[24,4,1];calls=[]
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    monkeypatch.setattr(ops,'import_module',lambda n:SimpleNamespace(launch=lambda *v:calls.append((n,v))))
    assert ops.moe_sum(*xs)is None
    assert calls==[('jittor_vllm.cuda_moe_sum',tuple(xs))]
    assert xs[1].data_ptr()==10000


@pytest.mark.parametrize('case,error',[
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('dtype',NotImplementedError),('shape',ValueError),('output_stride',ValueError),
 ('route_shape',ValueError),('route_dtype',ValueError),('map_dtype',ValueError),
 ('negative_stride',NotImplementedError),('overlap_input',ValueError),
 ('overlap_routes',ValueError),('overlap_strided_tail',ValueError)])
def test_invalid_metadata_never_launches(monkeypatch,case,error):
    xs=args();monkeypatch.setattr(ops,'_native_cuda',lambda:case!='backend')
    def refuse(n):raise AssertionError('invalid metadata reached kernel')
    monkeypatch.setattr(ops,'import_module',refuse)
    if case=='cpu':xs[0].is_cuda=False
    if case=='device':xs[1].device='cuda:1'
    if case=='dtype':xs[1].dtype='float16'
    if case=='shape':xs[1].shape=(2,5)
    if case=='output_stride':xs[1].contiguous=False
    if case=='route_shape':xs[2].shape=(3,2)
    if case=='route_dtype':xs[2].dtype='float32'
    if case=='map_dtype':xs[3].dtype='float32'
    if case=='negative_stride':xs[0].strides[0]=-12
    if case=='overlap_input':xs[1].ptr=1004
    if case=='overlap_routes':xs[1].ptr=20004
    if case=='overlap_strided_tail':xs[0].strides[0]=3000;xs[1].ptr=13000
    with pytest.raises(error):ops.moe_sum(*xs)


def test_map_without_routes_is_unused_as_in_native(monkeypatch):
    x,out,*_=args();calls=[]
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    monkeypatch.setattr(ops,'import_module',lambda n:SimpleNamespace(launch=lambda *v:calls.append(v)))
    ignored=object();assert ops.moe_sum(x,out,None,ignored)is None
    assert calls==[(x,out,None,ignored)]


def test_foreign_reduction_is_not_overwritten():
    op=object();ns=SimpleNamespace(_ops={'moe_sum':op})
    with pytest.raises(TransactionConflict):ops.register(SimpleNamespace(ops=SimpleNamespace(_namespaces={'_moe_C':ns})))
    assert ns._ops=={'moe_sum':op}


@pytest.mark.parametrize('routes', [False, True])
@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_meta_preserves_shapes_dtype_strides_storage_and_aliases(routes, dtype):
    xs = args()
    xs[0].dtype = xs[1].dtype = dtype
    xs[0].strides = [24, 4, 1]
    xs = xs if routes else xs[:2]
    before = [dict(vars(t)) for t in xs]
    assert ops._moe_sum_meta(*xs) is None
    assert [vars(t) for t in xs] == before
    assert xs[0] is not xs[1] and xs[0].data_ptr() != xs[1].data_ptr()


def test_meta_does_not_read_values_or_materialize_storage():
    class Opaque:
        def __getattribute__(self, name):
            raise AssertionError('Meta accessed tensor data or metadata: ' + name)
    assert ops._moe_sum_meta(Opaque(), Opaque(), Opaque(), Opaque()) is None
