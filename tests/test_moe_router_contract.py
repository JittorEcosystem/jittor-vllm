"""Generic MoE routing ABI and owned registration contracts; no Host math."""
from types import SimpleNamespace
from uuid import uuid4
import pytest
import jittor as jt
from jittor.compat import transaction as tx
from jittor_vllm import moe_router as router,moe_ops
from test_kimi_decode_contract import Tensor


def inputs():
    return [Tensor((3,6),100000,'float32'),Tensor((3,6),200000,'int32'),
            Tensor((3,6),300000,'int32'),Tensor((3,128),400000),
            True,1.,Tensor((128,),500000,'float32'),None,None,
            Tensor((3,),600000,'bool')]


def test_original_buffers_and_options_forwarded(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(router,'_native_cuda',lambda:True)
    monkeypatch.setattr(router,'_calculate',lambda *a:calls.append(a))
    assert router.topk_softplus_sqrt(*args)is None
    assert calls==[tuple(args[:4])+tuple(args[4:7])+(args[9],)]


@pytest.mark.parametrize('case,error',[
 ('hash_ids',NotImplementedError),('hash_table',NotImplementedError),
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('strided',NotImplementedError),('logit_dtype',NotImplementedError),
 ('weight_dtype',ValueError),('source_dtype',ValueError),('id_dtype',NotImplementedError),
 ('rank',ValueError),('empty',NotImplementedError),('experts',NotImplementedError),
 ('k',ValueError),('output_shape',ValueError),('capacity',ValueError),
 ('bias_shape',ValueError),('bias_dtype',ValueError),('mask_shape',ValueError),
 ('mask_dtype',ValueError),('renorm',TypeError),('scale_type',TypeError),
 ('scale_nan',ValueError),('scale_overflow',ValueError),
 ('alias_input',ValueError),('alias_output',ValueError)])
def test_invalid_call_does_not_compute(monkeypatch,case,error):
    a=inputs();monkeypatch.setattr(router,'_native_cuda',lambda:case!='backend')
    def refuse(*args):raise AssertionError('invalid call computed')
    monkeypatch.setattr(router,'_calculate',refuse)
    if case=='hash_ids':a[7]=object()
    if case=='hash_table':a[8]=object()
    if case=='cpu':a[3].is_cuda=False
    if case=='device':a[6].device='cuda:1'
    if case=='strided':a[3].contiguous=False
    if case=='logit_dtype':a[3].dtype='float64'
    if case=='weight_dtype':a[0].dtype='float16'
    if case=='source_dtype':a[2].dtype='int64'
    if case=='id_dtype':a[1].dtype='uint32'
    if case=='rank':a[3].shape=(3,2,64)
    if case=='empty':a[3].shape=(0,128)
    if case=='experts':a[3].shape=(3,127)
    if case=='k':a[0].shape=(3,129)
    if case=='output_shape':a[1].shape=(2,6)
    if case=='capacity':
        a[3].shape=(2**25,128)
        for t in a[:3]:t.shape=(2**25,6)
    if case=='bias_shape':a[6].shape=(127,)
    if case=='bias_dtype':a[6].dtype='bfloat16'
    if case=='mask_shape':a[9].shape=(2,)
    if case=='mask_dtype':a[9].dtype='int32'
    if case=='renorm':a[4]=1
    if case=='scale_type':a[5]='1'
    if case=='scale_nan':a[5]=float('nan')
    if case=='scale_overflow':a[5]=1e300
    if case=='alias_input':a[0].ptr=a[3].ptr
    if case=='alias_output':a[0].ptr=a[1].ptr
    with pytest.raises(error):router.topk_softplus_sqrt(*a)


def test_nonfinite_bias_rejected_before_output_write(monkeypatch):
    # Control-flow contract only; real finite-bias CUDA math is tested separately.
    flag=SimpleNamespace(all=lambda:SimpleNamespace(item=lambda:False))
    monkeypatch.setattr(router,'import_module',lambda _:SimpleNamespace(isfinite=lambda _:flag))
    with pytest.raises(NotImplementedError,match='finite correction bias'):
        router._calculate(None,None,None,None,True,1.,object(),None)


@pytest.mark.parametrize('collision',[True,False])
def test_registry_collision_and_failed_publication_leave_no_owned_ops(monkeypatch,collision):
    monkeypatch.setattr(jt,'Function',type('NoAutograd',(),{}),raising=False)
    from jittor.compat.torch import library as api
    dispatcher=api._OpsDispatcher(None)
    monkeypatch.setattr(api,'_library_state',lambda:{'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher,library=api)
    if collision:
        foreign=object();dispatcher._namespaces['_moe_C']=SimpleNamespace(_ops={'topk_softplus_sqrt':foreign})
        with pytest.raises(tx.TransactionConflict):moe_ops.register(target)
        assert dispatcher._namespaces['_moe_C']._ops=={'topk_softplus_sqrt':foreign}
    else:
        original=api.Library.impl
        def fail(self,name,*args,**kwargs):
            if name=='topk_softplus_sqrt':raise RuntimeError('injected router publication failure')
            return original(self,name,*args,**kwargs)
        monkeypatch.setattr(api.Library,'impl',fail)
        with pytest.raises(RuntimeError,match='injected router'):
            with tx.runtime_hook('router-'+uuid4().hex):moe_ops.register(target)
        assert dispatcher._namespaces=={}


def hash_inputs(index_dtype='int32', output_dtype='int32'):
    args=inputs()
    args[7]=Tensor((3,),700000,index_dtype)
    args[8]=Tensor((9,6),800000,index_dtype)
    args[1].dtype=output_dtype
    return args


@pytest.mark.parametrize('index_dtype',['int32','int64'])
@pytest.mark.parametrize('output_dtype',['int32','int64'])
def test_hash_forwards_table_without_source_or_bias(monkeypatch,index_dtype,output_dtype):
    args=hash_inputs(index_dtype,output_dtype);calls=[]
    monkeypatch.setattr(router,'_native_cuda',lambda:True)
    monkeypatch.setattr(router,'_calculate_hash',lambda *a:calls.append(a))
    monkeypatch.setattr(router,'_calculate',lambda *a:pytest.fail('nonhash path'))
    assert router.topk_softplus_sqrt(*args) is None
    assert calls==[(args[0],args[1],args[3],args[4],args[5],args[7],args[8],args[9])]


@pytest.mark.parametrize('case,error',[
 ('mixed_dtype',ValueError),('float_indices',ValueError),('token_rank',ValueError),
 ('token_rows',ValueError),('table_rank',ValueError),('empty_table',ValueError),
 ('table_k',ValueError),('table_device',ValueError),('table_cpu',NotImplementedError),
 ('token_stride',NotImplementedError),('table_stride',NotImplementedError),
 ('alias_table',ValueError),('alias_tokens',ValueError),('alias_source',ValueError)])
def test_hash_invalid_metadata_does_not_compute(monkeypatch,case,error):
    a=hash_inputs();monkeypatch.setattr(router,'_native_cuda',lambda:True)
    monkeypatch.setattr(router,'_calculate_hash',lambda *a:pytest.fail('invalid hash computed'))
    if case=='mixed_dtype':a[7].dtype='int64'
    if case=='float_indices':a[7].dtype=a[8].dtype='float32'
    if case=='token_rank':a[7].shape=(3,1)
    if case=='token_rows':a[7].shape=(2,)
    if case=='table_rank':a[8].shape=(54,)
    if case=='empty_table':a[8].shape=(0,6)
    if case=='table_k':a[8].shape=(9,7)
    if case=='table_device':a[8].device='cuda:1'
    if case=='table_cpu':a[8].is_cuda=False
    if case=='token_stride':a[7].contiguous=False
    if case=='table_stride':a[8].contiguous=False
    if case=='alias_table':a[0].ptr=a[8].ptr
    if case=='alias_tokens':a[1].ptr=a[7].ptr
    if case=='alias_source':a[2].ptr=a[8].ptr
    with pytest.raises(error):router.topk_softplus_sqrt(*a)


class RangeFlag:
    # Opaque device reduction contract; no Host numerical implementation.
    def __init__(self,bad,shape):self.bad=bad;self.shape=shape
    def __lt__(self,other):return self
    def __ge__(self,other):return self
    def __or__(self,other):return self
    def any(self):return self
    def item(self):return self.bad


@pytest.mark.parametrize('bad_token',[True,False])
def test_hash_range_rejection_precedes_kernel_and_output_access(monkeypatch,bad_token):
    token=RangeFlag(bad_token,(3,));table=RangeFlag(not bad_token,(9,6))
    monkeypatch.setattr(router,'import_module',lambda name:None if name=='torch' else pytest.fail('kernel imported'))
    monkeypatch.setattr(router.jt,'sync_all',lambda *a:pytest.fail('invalid call synchronized'),raising=False)
    with pytest.raises(ValueError,match='token ID' if bad_token else 'expert ID'):
        router._calculate_hash(None,None,SimpleNamespace(shape=(3,128)),True,1.,token,table,None)


@pytest.mark.parametrize('dtype,experts,k,renorm,fast',[
 ('float32',256,6,True,True),('float32',384,6,True,True),
 ('float32',128,6,True,False),('float32',512,6,True,False),
 ('float32',256,6,False,False),('float32',256,8,True,False),
 ('float16',256,6,True,False),('bfloat16',384,6,True,False)])
def test_hash_dispatch_uses_public_copy_without_forced_sync(monkeypatch,dtype,experts,k,renorm,fast):
    order=[];logits=Tensor((3,experts),1,dtype);weights=Tensor((3,k),2,'float32')
    indices=Tensor((3,k),3,'int64');raw=object();new_weights=object();new_indices=object()
    weights.copy_=lambda value:order.append(('copy_weights',value))
    indices.copy_=lambda value:order.append(('copy_ids',value))
    tokens=RangeFlag(False,(3,));table=RangeFlag(False,(9,k))
    kernels=SimpleNamespace(launch=lambda *a:order.append(('score',a)),
                            launch_hash=lambda *a:order.append(('hash',a)))
    torch=SimpleNamespace(float32='float32',empty_like=lambda tensor,**kw:
                          raw if tensor is logits else new_weights if tensor is weights else new_indices)
    monkeypatch.setattr(router,'import_module',lambda name:torch if name=='torch' else kernels)
    monkeypatch.setattr(router.jt,'sync_all',lambda *a:pytest.fail('forced sync'),raising=False)
    router._calculate_hash(weights,indices,logits,renorm,1.5,tokens,table,None)
    assert [x[0] for x in order]==(['hash','copy_weights','copy_ids'] if fast else ['score','hash','copy_weights','copy_ids'])
    assert order[-3][1]==(logits if fast else raw,new_weights,new_indices,tokens,table,None,renorm,1.5,logits.element_size(),fast)
    assert order[-2:]==[('copy_weights',new_weights),('copy_ids',new_indices)]


@pytest.mark.parametrize('fast',[False,True])
def test_hash_launch_binds_with_formal_framework_options(fast):
    # Reproduce formal 2e's strict signature binding after consuming its two
    # supported launch options. No kernel or device execution is simulated.
    import ast
    import inspect
    from pathlib import Path
    tree=ast.parse((Path(__file__).parents[1]/'jittor_vllm/cuda_moe_router_scores.py').read_text())
    kernel=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_hash')
    launch=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='launch_hash')
    signature=inspect.Signature([inspect.Parameter(a.arg,inspect.Parameter.POSITIONAL_OR_KEYWORD) for a in kernel.args.args])
    calls=[]
    class StrictKernel:
        def __getitem__(self,grid):
            def bind(*args,**kwargs):
                assert kwargs.pop('num_warps')==1
                kwargs.pop('num_stages',None)
                calls.append(signature.bind(*args,**kwargs))
            return bind
    scope={'_hash':StrictKernel()}
    exec(compile(ast.Module(body=[launch],type_ignores=[]),'<hash launch>','exec'),scope)
    scope['launch_hash'](SimpleNamespace(shape=(4,256)),SimpleNamespace(shape=(4,6)),
                         object(),object(),object(),None,True,1.5,4,fast)
    assert len(calls)==1
