"""Host domain/forwarding contracts; actual math/storage run on CUDA."""
from contextlib import nullcontext
from types import SimpleNamespace
import pytest
from jittor_vllm import custom_ops as ops
from jittor_vllm import cuda_rms_norm as cuda


class Tensor:
    def __init__(self, shape=(32, 8192), dtype='float32', device='cuda:0', dense=True):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.is_cuda, self.dense, self.copies = device.startswith('cuda'), dense, []
    def numel(self):
        import math
        return math.prod(self.shape)
    def is_contiguous(self): return self.dense
    def copy_(self, value): self.copies.append(value); return self


@pytest.fixture
def call(monkeypatch):
    monkeypatch.delenv('VLLM_BATCH_INVARIANT', raising=False)
    monkeypatch.setattr(ops.jt, 'Var', Tensor)
    monkeypatch.setattr(ops.jt, 'no_grad', nullcontext, raising=False)
    monkeypatch.setattr(ops.jt, 'capability', SimpleNamespace(accelerator=lambda name:
        SimpleNamespace(enabled=True, evidence={'build_backend':'cuda'})), raising=False)
    return [Tensor(), Tensor(), Tensor((8192,)), 1e-6]


@pytest.mark.parametrize('dtype', ['float32','float16','bfloat16'])
def test_real_cuda_domain_forwards_original_tensors_and_copy_target(call, monkeypatch, dtype):
    for t in call[:3]: t.dtype=dtype
    result=object();seen=[]
    monkeypatch.setattr(cuda,'cuda_rms_norm',lambda x,w,eps:seen.append((x,w,eps)) or result)
    monkeypatch.setattr(ops,'_rms_norm_value',lambda *args:pytest.fail('must use CUDA kernel'))
    assert ops._rms_norm(*call) is None
    assert seen==[(call[1],call[2],call[3])]
    assert call[0].copies==[result]


@pytest.mark.parametrize('case', ['backend','disabled','cpu_input','cpu_output','cpu_weight',
 'output_dtype','output_device','output_shape','weight_dtype','weight_device','weight_shape',
 'input_strided','output_strided','weight_strided','empty','rank1','rank5','too_small',
 'too_large','unaligned','unverified_partial','integer','batched_weight','batch_invariant',
 'zero_eps','negative_eps','nan_eps','inf_eps','bool_eps','non_scalar_eps'])
def test_unverified_domains_keep_original_path(call, monkeypatch, case):
    out,x,w,eps=call
    if case=='backend':monkeypatch.setattr(ops.jt,'capability',SimpleNamespace(accelerator=lambda n:SimpleNamespace(enabled=True,evidence={'build_backend':'rocm'})))
    elif case=='disabled':monkeypatch.setattr(ops.jt,'capability',SimpleNamespace(accelerator=lambda n:SimpleNamespace(enabled=False,evidence={'build_backend':'cuda'})))
    elif case.startswith('cpu_'):call[{'input':1,'output':0,'weight':2}[case[4:]]].is_cuda=False
    elif case=='output_dtype':out.dtype='float16'
    elif case=='output_device':out.device='cuda:1'
    elif case=='output_shape':out.shape=(1,8192)
    elif case=='weight_dtype':w.dtype='float16'
    elif case=='weight_device':w.device='cuda:1'
    elif case=='weight_shape':w.shape=(8191,)
    elif case.endswith('_strided'):call[{'input':1,'output':0,'weight':2}[case[:-8]]].dense=False
    elif case=='empty':x.shape=out.shape=(0,8192)
    elif case=='rank1':x.shape=out.shape=(8192,)
    elif case=='rank5':x.shape=out.shape=(1,1,1,32,8192)
    elif case=='too_small':x.shape=out.shape=(32,4096);w.shape=(4096,)
    elif case=='too_large':x.shape=out.shape=(32,16384);w.shape=(16384,)
    elif case=='unaligned':x.shape=out.shape=(32,8191);w.shape=(8191,)
    elif case=='unverified_partial':x.shape=out.shape=(1,6144);w.shape=(6144,);x.dtype=out.dtype=w.dtype='float16'
    elif case=='integer':x.dtype=out.dtype=w.dtype='int32'
    elif case=='batched_weight':w.shape=(32,8192)
    elif case=='batch_invariant':monkeypatch.setenv('VLLM_BATCH_INVARIANT','1')
    elif case=='zero_eps':call[3]=0.
    elif case=='negative_eps':call[3]=-1.
    elif case=='nan_eps':call[3]=float('nan')
    elif case=='inf_eps':call[3]=float('inf')
    elif case=='bool_eps':call[3]=True
    elif case=='non_scalar_eps':call[3]=object()
    assert not ops._rms_norm_cuda_supported(*call)
    assert not out.copies


def test_weight_none_is_admitted_only_in_same_valid_domain(call):
    call[2]=None
    assert ops._rms_norm_cuda_supported(*call)


def test_declined_non_batched_call_preserves_old_function_and_storage(call, monkeypatch):
    call[1].dense=False
    token=object();seen=[]
    monkeypatch.setattr(ops,'_rms_norm_value',lambda *args:seen.append(args) or token)
    monkeypatch.setattr(cuda,'cuda_rms_norm',lambda *args:pytest.fail('outside CUDA domain'))
    assert ops._rms_norm(*call) is None
    assert seen==[tuple(call[1:])]
    assert call[0].copies==[token]


@pytest.mark.parametrize('hidden',[5120,7168])
@pytest.mark.parametrize('dtype',['float16','bfloat16'])
def test_partial_tile_private_op_is_admitted(call,hidden,dtype):
    out,x,w,_=call
    x.shape=out.shape=(17,hidden);w.shape=(hidden,)
    x.dtype=out.dtype=w.dtype=dtype
    assert ops._rms_norm_cuda_supported(*call)


@pytest.mark.parametrize('hidden',[5120,7168])
def test_partial_tile_launches_complete_block_without_changing_math(monkeypatch,hidden):
    calls=[]
    monkeypatch.setattr(cuda.jt,'code',lambda *a,**kw:calls.append((a,kw)) or object(),raising=False)
    x=Tensor((17,hidden),'float16');w=Tensor((hidden,),'float16')
    cuda.cuda_rms_norm(x,w,1e-6)
    src=calls[0][1]['cuda_src']
    assert 'cub::BlockReduce<float, 1024>' in src
    assert 'norm<<<out0->num / '+str(hidden)+', 1024>>>' in src


@pytest.mark.parametrize('dtype',['float32','float16','bfloat16'])
def test_unweighted_fused_identity_weight_and_copy_targets(call,monkeypatch,dtype):
    import sys
    x,residual=Tensor((3,128),dtype),Tensor((3,128),dtype)
    weight=object();normalized=object();carried=object();seen=[]
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(ones=lambda size,**kwargs:seen.append(('ones',size,kwargs))or weight))
    monkeypatch.setattr(ops.jt,'nn',SimpleNamespace(fused_add_rms_norm=lambda *args:seen.append(('fused',args))or(normalized,carried)),raising=False)
    assert ops._fused_add_rms_norm(x,residual,None,1e-6)is None
    assert seen==[('ones',128,dict(dtype=dtype,device='cuda:0')),('fused',(x,residual,weight,1e-6))]
    assert x.copies==[normalized]and residual.copies==[carried]


@pytest.mark.parametrize('case',['weighted','backend','cpu','dtype','device','shape','strided','rank','epsilon','empty'])
def test_unweighted_fused_unverified_domain_keeps_primitive(call,monkeypatch,case):
    x,residual=Tensor((3,128)),Tensor((3,128));weight=None;eps=1e-6
    if case=='weighted':weight=object()
    if case=='backend':monkeypatch.setattr(ops.jt,'capability',SimpleNamespace(accelerator=lambda n:SimpleNamespace(enabled=True,evidence={'build_backend':'rocm'})))
    if case=='cpu':x.is_cuda=False
    if case=='dtype':x.dtype=residual.dtype='int32'
    if case=='device':residual.device='cuda:1'
    if case=='shape':residual.shape=(4,128)
    if case=='strided':x.dense=False
    if case=='rank':x.shape=residual.shape=(2,3,128)
    if case=='epsilon':eps=-1.
    if case=='empty':x.shape=residual.shape=(0,128)
    seen=[]
    def original(*args):seen.append(args);raise RuntimeError('original primitive')
    monkeypatch.setattr(ops.jt,'nn',SimpleNamespace(fused_add_rms_norm=original),raising=False)
    with pytest.raises(RuntimeError,match='original primitive'):ops._fused_add_rms_norm(x,residual,weight,eps)
    assert seen==[(x,residual,weight,eps)]and x.copies==residual.copies==[]
