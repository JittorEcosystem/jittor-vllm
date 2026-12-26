"""Host source, registration and domain forwarding; real bytes require CUDA."""
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
from jittor_vllm import indexer_cache as op


class Tensor:
    def __init__(self,shape,dtype,ptr,device='cuda:0'):
        self.shape,self.dtype,self.ptr,self.device=shape,dtype,ptr,device
        self.is_cuda=device.startswith('cuda');self.dense=True
        self.strides=tuple(__import__('math').prod(shape[i+1:]) for i in range(len(shape)))
    def is_contiguous(self):return self.dense
    def stride(self):return self.strides
    def data_ptr(self):return self.ptr
    def numel(self):return __import__('math').prod(self.shape)
    def element_size(self):return {'bfloat16':2,'uint8':1,'int64':8}[self.dtype]


@pytest.mark.parametrize('case',['backend','disabled','cpu','mixed_device','key_dtype','cache_dtype','q','format','key_shape','key_stride','cache_shape','page','cache_stride','slot_dtype','slot_shape','format_type'])
def test_rejected_metadata_never_imports_or_writes(case,monkeypatch):
    cap=SimpleNamespace(enabled=True,evidence={'build_backend':'cuda'})
    monkeypatch.setattr(op.jt,'capability',SimpleNamespace(accelerator=lambda name:cap),raising=False)
    monkeypatch.setattr(op.jt,'Var',Tensor)
    k=Tensor((2,128),'bfloat16',1024);cache=Tensor((2,4,132),'uint8',8192);slots=Tensor((2,),'int64',16384);q=128;fmt='ue8m0'
    monkeypatch.setattr(op,'import_module',lambda *a:pytest.fail('must reject before launch'))
    if case=='backend':cap.evidence={'build_backend':'rocm'}
    elif case=='disabled':cap.enabled=False
    elif case=='cpu':k.is_cuda=False
    elif case=='mixed_device':cache.device='cuda:1'
    elif case=='key_dtype':k.dtype='float16'
    elif case=='cache_dtype':cache.dtype='int8'
    elif case=='q':q=64
    elif case=='format':fmt='fp8'
    elif case=='format_type':fmt=7
    elif case=='key_shape':k.shape=(2,64)
    elif case=='key_stride':k.dense=False
    elif case=='cache_shape':cache.shape=(2,4,128)
    elif case=='page':cache.shape=(2,3,132)
    elif case=='cache_stride':cache.strides=(100,132,1)
    elif case=='slot_dtype':slots.dtype='int32'
    elif case=='slot_shape':slots.shape=(1,)
    with pytest.raises((TypeError,ValueError,NotImplementedError)):op.write(k,cache,slots,q,fmt)


def test_kernel_does_not_allocate_or_claim_framework_fp8():
    import jittor_vllm
    path=Path(jittor_vllm.__file__).parent/'cuda_indexer_cache.py'
    source=path.read_text();ast.parse(source)
    assert 'cvt.rn.satfinite.e4m3x2.f32' in source
    assert 'libdevice.exp2(libdevice.ceil(libdevice.log2(s0)))' in source
    assert 'tl.div_rn' in source
    assert 'torch.float8' not in source and '.clone(' not in source
