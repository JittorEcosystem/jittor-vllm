"""NewGELU preserves legacy dtype rounding and output ownership."""
from types import SimpleNamespace
import jittor as jt
import pytest
from jittor_vllm import custom_ops as ops


class Tensor(jt.Var):
    def __init__(self,dtype='float32'):
        self.dtype,self.device,self.is_cuda,self.shape=dtype,'cuda:0',True,(2,128)
        self.contiguous=True;self.copies=[];self.float_calls=0;self.compute=object()
    def is_contiguous(self):return self.contiguous
    def float(self):self.float_calls+=1;return self.compute
    def copy_(self,value):self.copies.append(value);return self


@pytest.mark.parametrize('dtype',['float32','float16','bfloat16'])
def test_new_gelu_delegates_tanh_and_retains_output(monkeypatch,dtype):
    x,out=Tensor(dtype),Tensor(dtype);calls=[];code_calls=[];stored=object()
    def gelu(value,*,approximate):calls.append((value,approximate));return stored
    def code(shape,dt,inputs,**kw):code_calls.append((shape,dt,inputs,kw));return stored
    monkeypatch.setattr(jt,'capability',SimpleNamespace(accelerator=lambda name:SimpleNamespace(enabled=True,evidence={'build_backend':'cuda'})))
    monkeypatch.setattr(jt,'nn',SimpleNamespace(gelu=gelu),raising=False)
    monkeypatch.setattr(jt,'code',code,raising=False)
    assert ops._gelu_new(out,x)is None
    if dtype=='float32':
        assert calls==[(x,'tanh')] and code_calls==[]
    else:
        assert calls==[] and len(code_calls)==1
        assert code_calls[0][:3]==((2,128),dtype,[x])
        assert 'gelu_new_legacy_kernel' in code_calls[0][3]['cuda_src']
    assert x.float_calls==0
    assert out.copies==[stored] and x.copies==[]
    assert ('gelu_new','gelu_new(Tensor! out, Tensor input) -> ()')in ops._OPERATORS
    assert ops._IMPLEMENTATIONS['gelu_new'] is ops._gelu_new


@pytest.mark.parametrize('case,error',[('backend',NotImplementedError),('cpu',NotImplementedError),('dtype',NotImplementedError),('out_dtype',ValueError),('shape',ValueError),('device',ValueError),('stride',NotImplementedError)])
def test_invalid_gelu_metadata_never_computes(monkeypatch,case,error):
    x,out=Tensor(),Tensor()
    monkeypatch.setattr(jt,'capability',SimpleNamespace(accelerator=lambda name:SimpleNamespace(enabled=case!='backend',evidence={'build_backend':'cuda'})))
    def refuse(*args,**kwargs):raise AssertionError('invalid input computed')
    monkeypatch.setattr(jt,'nn',SimpleNamespace(gelu=refuse),raising=False)
    monkeypatch.setattr(jt,'code',refuse,raising=False)
    if case=='cpu':x.is_cuda=False
    if case=='dtype':x.dtype='float64'
    if case=='out_dtype':out.dtype='float16'
    if case=='shape':out.shape=(1,128)
    if case=='device':out.device='cuda:1'
    if case=='stride':out.contiguous=False
    with pytest.raises(error):ops._gelu_new(out,x)
    assert not out.copies and not x.copies


def test_activation_patch_preserves_new_gelu_cuda_binding():
    from jittor_vllm import layers
    name='vllm.model_executor.layers.activation'
    class New:
        def forward_native(self,x):return 'plain expression'
        def forward_cuda(self,x):return 'private binding'
    class Other:
        def forward_native(self,x):return 'other expression'
        def forward_cuda(self,x):return 'unavailable kernel'
    New.__module__=Other.__module__=name
    original=New.forward_cuda
    module=SimpleNamespace(__name__=name,NewGELU=New,Other=Other)
    assert layers.patch_activations(module)
    assert New.forward_cuda is original
    assert Other.forward_cuda is Other.forward_native
    assert not layers.patch_activations(module)
