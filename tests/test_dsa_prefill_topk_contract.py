"""Metadata/owned ABI checks; device selection and alias tests are separate."""
from types import SimpleNamespace
import math
import jittor as jt
import pytest
from jittor_vllm import custom_ops,dsa_prefill_topk as api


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


def inputs(rows=4):
    return [Tensor((rows,73),65536),Tensor((rows,),98304,'int32'),Tensor((rows,),131072,'int32'),Tensor((rows,3),262144,'int32'),rows,73,1,3]


def test_exact_abi_and_original_views(monkeypatch):
    args=inputs();calls=[];args[0].strides=(160,2);args[5:7]=[160,2]
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert api.prefill(*args)is None
    assert calls==[(*args[:4],3)]
    assert ('top_k_per_row_prefill',api.SCHEMA)in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['top_k_per_row_prefill']is api.prefill
    assert api.SCHEMA==('top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds, '
                        'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')


@pytest.mark.parametrize('case,error',[
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('dtype',NotImplementedError),('length_dtype',NotImplementedError),('out_dtype',NotImplementedError),
 ('rows_negative',ValueError),('rows',ValueError),('bool_rows',ValueError),('float_rows',ValueError),
 ('topk_zero',ValueError),('too_wide',NotImplementedError),('too_large_k',NotImplementedError),
 ('rank',ValueError),('logit_rows',ValueError),('stride0',ValueError),('stride1',ValueError),
 ('negative_stride',ValueError),('length_shape',ValueError),('length_stride',ValueError),
 ('out_shape',ValueError),('out_stride',ValueError),('alias_logits',ValueError),('alias_lengths',ValueError),('alias_starts',ValueError),('start_dtype',NotImplementedError),('start_shape',ValueError),('start_stride',ValueError)])
def test_bad_metadata_rejected_before_kernel(monkeypatch,case,error):
    args=inputs();monkeypatch.setattr(api,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('bad metadata reached kernel import')
    monkeypatch.setattr(api,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[2].device='cuda:1'
    if case=='dtype':args[0].dtype='float16'
    if case=='length_dtype':args[2].dtype='int64'
    if case=='out_dtype':args[3].dtype='int64'
    if case=='rows_negative':args[4]=-1
    if case=='rows':args[4]=3
    if case=='bool_rows':args[4]=True
    if case=='float_rows':args[4]=4.0
    if case=='topk_zero':args[7]=0
    if case=='too_wide':args[0].shape=(4,32769)
    if case=='too_large_k':args[7]=4097
    if case=='rank':args[0].shape=(292,)
    if case=='logit_rows':args[0].shape=(3,73)
    if case=='stride0':args[5]=74
    if case=='stride1':args[6]=2
    if case=='negative_stride':args[0].strides=(-73,1);args[5]=-73
    if case=='length_shape':args[2].shape=(2,2)
    if case=='length_stride':args[2].contiguous=False
    if case=='out_shape':args[3].shape=(4,4)
    if case=='out_stride':args[3].contiguous=False
    if case=='alias_logits':args[3].ptr=args[0].ptr
    if case=='alias_lengths':args[3].ptr=args[2].ptr
    if case=='alias_starts':args[3].ptr=args[1].ptr
    if case=='start_dtype':args[1].dtype='int64'
    if case=='start_shape':args[1].shape=(2,2)
    if case=='start_stride':args[1].contiguous=False
    with pytest.raises(error):api.prefill(*args)


def test_empty_rows_do_not_import_kernel(monkeypatch):
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    def refuse(name):raise AssertionError('empty launch')
    monkeypatch.setattr(api,'import_module',refuse)
    assert api.prefill(*inputs(rows=0))is None


def test_prefill_launch_validates_before_ranks_power_of_two(monkeypatch):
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
    monkeypatch.delitem(sys.modules, 'jittor_vllm.cuda_dsa_prefill_topk', raising=False)
    mod = importlib.import_module('jittor_vllm.cuda_dsa_prefill_topk')
    monkeypatch.setitem(sys.modules, 'jittor_vllm.cuda_dsa_decode_topk', sys.modules['jittor_vllm.cuda_dsa_decode_topk'])
    monkeypatch.setitem(sys.modules, 'jittor_vllm.cuda_dsa_prefill_topk', mod)
    monkeypatch.setattr(mod.jt, 'sync_all', lambda *a: None, raising=False)
    class _Kernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: None
    monkeypatch.setattr(mod, '_validate', _Kernel())
    flags = SimpleNamespace(max=lambda: SimpleNamespace(item=lambda: 1))
    logits = Tensor((2, 16), 65536)
    starts = Tensor((2,), 98304, 'int32')
    ends = Tensor((2,), 131072, 'int32')
    starts.new_empty = lambda shape: flags
    output = Tensor((2, 2), 262144, 'int32')
    with pytest.raises(ValueError, match='DSA prefill TopK requires finite valid logits'):
        mod.launch(logits, starts, ends, output, 2)
    assert triton_calls == [16]
