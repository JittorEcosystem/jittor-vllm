"""Metadata/owned ABI checks; device selection and alias tests are separate."""
from types import SimpleNamespace
import math
import jittor as jt
import pytest
from jittor_vllm import custom_ops,dsa_decode_topk as api


class Tensor(jt.Var):
    def __init__(self,shape,ptr,dtype='float32'):
        self.shape,self.ptr,self.dtype=shape,ptr,dtype
        self.device,self.is_cuda,self.contiguous='cuda:0',True,True
        self.strides=tuple(math.prod(shape[i+1:])for i in range(len(shape)))
    def stride(self,i=None):return self.strides if i is None else self.strides[i]
    def data_ptr(self):return self.ptr
    def numel(self):return math.prod(self.shape)
    def element_size(self):return 4
    def is_contiguous(self):return self.contiguous


def inputs(rows=4,nn=2,two_d=True):
    return [Tensor((rows,73),65536),nn,Tensor((rows//nn,nn)if two_d else(rows//nn,),131072,'int32'),Tensor((rows,3),262144,'int32'),rows,73,1,3]


@pytest.mark.parametrize('two_d',[False,True])
def test_exact_abi_and_original_views(monkeypatch,two_d):
    args=inputs(two_d=two_d);calls=[];args[0].strides=(160,2);args[5:7]=[160,2]
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert api.decode(*args)is None
    assert calls==[(args[0],args[2],args[3],2,3)]
    assert ('top_k_per_row_decode',api.SCHEMA)in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['top_k_per_row_decode']is api.decode
    assert api.SCHEMA==('top_k_per_row_decode(Tensor logits, int next_n, Tensor seq_lens, '
                        'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')


@pytest.mark.parametrize('case,error',[
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('dtype',NotImplementedError),('length_dtype',NotImplementedError),('out_dtype',NotImplementedError),
 ('nn_zero',ValueError),('rows',ValueError),('bool_nn',ValueError),('float_rows',ValueError),
 ('topk_zero',ValueError),('too_wide',NotImplementedError),('too_large_k',NotImplementedError),
 ('rank',ValueError),('logit_rows',ValueError),('stride0',ValueError),('stride1',ValueError),
 ('negative_stride',ValueError),('length_shape',ValueError),('length_stride',ValueError),
 ('out_shape',ValueError),('out_stride',ValueError),('alias_logits',ValueError),('alias_lengths',ValueError)])
def test_bad_metadata_rejected_before_kernel(monkeypatch,case,error):
    args=inputs();monkeypatch.setattr(api,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('bad metadata reached kernel import')
    monkeypatch.setattr(api,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[2].device='cuda:1'
    if case=='dtype':args[0].dtype='float16'
    if case=='length_dtype':args[2].dtype='int64'
    if case=='out_dtype':args[3].dtype='int64'
    if case=='nn_zero':args[1]=0
    if case=='rows':args[4]=3
    if case=='bool_nn':args[1]=True
    if case=='float_rows':args[4]=4.0
    if case=='topk_zero':args[7]=0
    if case=='too_wide':args[0].shape=(4,api.MAX_COLUMNS+1)
    if case=='too_large_k':args[7]=4097
    if case=='rank':args[0].shape=(292,)
    if case=='logit_rows':args[0].shape=(3,73)
    if case=='stride0':args[5]=74
    if case=='stride1':args[6]=2
    if case=='negative_stride':args[0].strides=(-73,1);args[5]=-73
    if case=='length_shape':args[2].shape=(4,)
    if case=='length_stride':args[2].contiguous=False
    if case=='out_shape':args[3].shape=(4,4)
    if case=='out_stride':args[3].contiguous=False
    if case=='alias_logits':args[3].ptr=args[0].ptr
    if case=='alias_lengths':args[3].ptr=args[2].ptr
    with pytest.raises(error):api.decode(*args)


def test_empty_rows_do_not_import_kernel(monkeypatch):
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    def refuse(name):raise AssertionError('empty launch')
    monkeypatch.setattr(api,'import_module',refuse)
    assert api.decode(*inputs(rows=0))is None


@pytest.mark.parametrize('cols,k',[(32769,1),(65536,2048),(276298,4096),(300000,4096)])
def test_wide_dimensions_reach_exact_launch(monkeypatch,cols,k):
    args=inputs(rows=2,nn=1);args[0]=Tensor((2,cols),65536)
    args[3]=Tensor((2,k),16_000_000,'int32');args[5]=cols;args[7]=k
    # Place metadata beyond the full logits storage interval.
    args[2].ptr=8_000_000
    calls=[];monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert api.decode(*args)is None
    assert calls==[(args[0],args[2],args[3],1,k)]


def test_decode_launch_validates_before_ranks_power_of_two(monkeypatch):
    import importlib, sys
    triton_calls = []
    def next_pow2(n):
        triton_calls.append(n)
        if len(triton_calls) == 2:
            raise RuntimeError('pow2 failed')
        p = 1
        while p < n:
            p <<= 1
        return p
    fake_triton = SimpleNamespace(jit=lambda fn: fn, next_power_of_2=next_pow2)
    fake_tl = SimpleNamespace(constexpr=object)
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(triton_utils=SimpleNamespace(tl=fake_tl, triton=fake_triton)))
    monkeypatch.setitem(sys.modules, 'vllm.triton_utils', SimpleNamespace(tl=fake_tl, triton=fake_triton))
    monkeypatch.delitem(sys.modules, 'jittor_vllm.cuda_dsa_decode_topk', raising=False)
    mod = importlib.import_module('jittor_vllm.cuda_dsa_decode_topk')
    monkeypatch.setitem(sys.modules, 'jittor_vllm.cuda_dsa_decode_topk', mod)
    monkeypatch.setattr(mod.jt, 'sync_all', lambda *a: None, raising=False)
    class _Kernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: None
    monkeypatch.setattr(mod, '_validate', _Kernel())
    flags = SimpleNamespace(max=lambda: SimpleNamespace(item=lambda: 1))
    logits = Tensor((2, 16), 65536)
    lengths = Tensor((1,), 131072, 'int32')
    lengths.new_empty = lambda shape: flags
    output = Tensor((2, 2), 262144, 'int32')
    with pytest.raises(ValueError, match='DSA decode TopK requires finite valid logits'):
        mod.launch(logits, lengths, output, 2, 2)
    assert triton_calls == [16]
