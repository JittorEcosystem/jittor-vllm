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
