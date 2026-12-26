"""Metadata guards for the private MLA cache gather ABI."""
from types import SimpleNamespace

import jittor as jt
import pytest

from jittor_vllm import mla_cache_gather as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float16', ptr=10000, device='cuda:0'):
        self.shape, self.dtype, self.ptr, self.device = shape, dtype, ptr, device
        self.is_cuda, self.contiguous = device.startswith('cuda'), True
        n=1; strides=[]
        for size in shape[::-1]: strides.insert(0,n); n*=size
        self.strides=tuple(strides)
    def stride(self, dim=None): return self.strides if dim is None else self.strides[dim]
    def is_contiguous(self): return self.contiguous
    def numel(self):
        import math
        return math.prod(self.shape)
    def data_ptr(self): return self.ptr
    def element_size(self): return 2 if self.dtype in ('float16','bfloat16') else 4


def inputs():
    return [Tensor((5,64,576)), Tensor((80,576),ptr=1000000),
            Tensor((3,2),'int32',2000000),Tensor((4,),'int32',3000000),
            Tensor((1,),'int64',device='cpu'),73,'auto',Tensor((),device='cpu'),None]


def activate(monkeypatch):
    monkeypatch.setattr(jt,'capability',SimpleNamespace(accelerator=lambda name:
        SimpleNamespace(enabled=True,evidence={'build_backend':'cuda'})))
    monkeypatch.setattr(jt,'sync_all',lambda wait:None,raising=False)


@pytest.mark.parametrize('starts',[False,True])
def test_padded_rows_and_unused_arguments_forward_original_buffers(monkeypatch,starts):
    activate(monkeypatch);args=inputs();calls=[]
    monkeypatch.setattr(jt,'sync_all',lambda wait:calls.append(('sync',wait)))
    args[0].strides=(64*592,592,1);args[1].strides=(592,1)
    if starts:args[-1]=Tensor((3,),'int32',4000000)
    monkeypatch.setattr(ops,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert ops.gather(*args)is None
    assert calls==[('sync',True),(args[0],args[1],args[2],args[3],73,args[-1])]


@pytest.mark.parametrize('case,error',[
    ('backend',NotImplementedError),('quantized',NotImplementedError),
    ('cpu',NotImplementedError),('device',ValueError),('dtype',NotImplementedError),
    ('mixed_dtype',NotImplementedError),('src_rank',ValueError),('dst_rank',ValueError),
    ('width',ValueError),('dst_width',ValueError),('tokens',ValueError),
    ('bool_tokens',ValueError),('table_rank',ValueError),('cu_shape',ValueError),
    ('starts_shape',ValueError),('metadata_dtype',NotImplementedError),
    ('metadata_stride',NotImplementedError),('src_stride',NotImplementedError),
    ('dst_stride',NotImplementedError),('overlap',ValueError),('map_type',TypeError)])
def test_invalid_metadata_does_not_launch(monkeypatch,case,error):
    activate(monkeypatch);args=inputs()
    def refuse(name):raise AssertionError('invalid metadata reached kernel')
    monkeypatch.setattr(ops,'import_module',refuse)
    if case=='backend':
        monkeypatch.setattr(jt,'capability',SimpleNamespace(accelerator=lambda name:
            SimpleNamespace(enabled=False,evidence={})))
    if case=='quantized':args[6]='fp8'
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[1].device='cuda:1'
    if case=='dtype':args[0].dtype='int8'
    if case=='mixed_dtype':args[1].dtype='bfloat16'
    if case=='src_rank':args[0].shape=(320,576)
    if case=='dst_rank':args[1].shape=(80,1,576)
    if case=='width':args[0].shape=(5,64,128)
    if case=='dst_width':args[1].shape=(80,320)
    if case=='tokens':args[5]=81
    if case=='bool_tokens':args[5]=True
    if case=='table_rank':args[2].shape=(6,)
    if case=='cu_shape':args[3].shape=(3,)
    if case=='starts_shape':args[-1]=Tensor((2,),'int32',4000000)
    if case=='metadata_dtype':args[3].dtype='int64'
    if case=='metadata_stride':args[2].contiguous=False
    if case=='src_stride':args[0].strides=(64*576,576,2)
    if case=='dst_stride':args[1].strides=(575,1)
    if case=='overlap':args[1].ptr=args[0].ptr+16
    if case=='map_type':args[4]=None
    with pytest.raises(error):ops.gather(*args)


def test_zero_tokens_preserves_buffers_without_launch(monkeypatch):
    activate(monkeypatch);args=inputs();args[5]=0
    def refuse(name):raise AssertionError('zero-token operation launched')
    monkeypatch.setattr(ops,'import_module',refuse)
    assert ops.gather(*args)is None
