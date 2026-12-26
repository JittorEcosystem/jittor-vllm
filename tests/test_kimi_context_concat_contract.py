"""Metadata/ABI checks only; real bitwise/storage checks are in CUDA tests."""
from types import SimpleNamespace
import math

import jittor as jt
import pytest
from jittor_vllm import custom_ops, kimi_context_concat as ops


class Tensor(jt.Var):
    def __init__(self, shape, ptr=65536, dtype='bfloat16'):
        self.shape, self.ptr, self.dtype = shape, ptr, dtype
        self.is_cuda, self.device = True, 'cuda:0'
        self.strides = tuple(math.prod(shape[i+1:]) for i in range(len(shape)))
        self.contiguous = True
    def stride(self, dim=None): return self.strides if dim is None else self.strides[dim]
    def is_contiguous(self): return self.contiguous
    def numel(self): return math.prod(self.shape)
    def data_ptr(self): return self.ptr
    def element_size(self): return 2


def inputs(tokens=3):
    return [Tensor((tokens,3,128)), Tensor((tokens,64),131072), Tensor((tokens,3,192),262144)]


def activate(monkeypatch):
    monkeypatch.setattr(ops,'_native_cuda',lambda: True)


def test_exact_private_schema_and_original_views(monkeypatch):
    activate(monkeypatch); args=inputs();calls=[]
    args[0].strides=(768,256,1);args[1].strides=(576,1)
    monkeypatch.setattr(ops,'import_module',lambda name: SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert ops.concat(*args) is None
    assert calls==[tuple(args)]
    assert ('fused_kimi_k3_mla_kv_concat',ops.SCHEMA) in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['fused_kimi_k3_mla_kv_concat'] is ops.concat
    assert ops.SCHEMA=='fused_kimi_k3_mla_kv_concat(Tensor k_nope, Tensor k_pe, Tensor! k_out) -> ()'


@pytest.mark.parametrize('case,error',[
    ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
    ('dtype',NotImplementedError),('mixed',NotImplementedError),('rank',ValueError),
    ('nope_dim',ValueError),('pe_tokens',ValueError),('pe_dim',ValueError),
    ('out_heads',ValueError),('out_dim',ValueError),('out_stride',ValueError),
    ('inner_stride',NotImplementedError),('negative_stride',NotImplementedError),
    ('alignment',NotImplementedError),('row_alignment',NotImplementedError),
    ('overlap_nope',ValueError),('overlap_pe',ValueError)])
def test_bad_metadata_does_not_launch(monkeypatch,case,error):
    activate(monkeypatch);args=inputs()
    def refuse(name): raise AssertionError('invalid metadata reached CUDA import')
    monkeypatch.setattr(ops,'import_module',refuse)
    if case=='backend':monkeypatch.setattr(ops,'_native_cuda',lambda: False)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[1].device='cuda:1'
    if case=='dtype':args[0].dtype='float32'
    if case=='mixed':args[1].dtype='float16'
    if case=='rank':args[0].shape=(9,128)
    if case=='nope_dim':args[0].shape=(3,3,256)
    if case=='pe_tokens':args[1].shape=(2,64)
    if case=='pe_dim':args[1].shape=(3,32)
    if case=='out_heads':args[2].shape=(3,4,192)
    if case=='out_dim':args[2].shape=(3,3,128)
    if case=='out_stride':args[2].contiguous=False
    if case=='inner_stride':args[0].strides=(768,256,2)
    if case=='negative_stride':args[1].strides=(-64,1)
    if case=='alignment':args[2].ptr+=2
    if case=='row_alignment':args[1].strides=(65,1)
    if case=='overlap_nope':args[2].ptr=args[0].ptr
    if case=='overlap_pe':args[2].ptr=args[1].ptr
    with pytest.raises(error):ops.concat(*args)


def test_empty_inputs_do_not_launch(monkeypatch):
    activate(monkeypatch)
    def refuse(name):raise AssertionError('empty input launched')
    monkeypatch.setattr(ops,'import_module',refuse)
    assert ops.concat(*inputs(0)) is None
