"""MoE-local ReLU2 dispatch, invalid-write guards and owned rollback."""
import hashlib
from types import SimpleNamespace
from uuid import uuid4
import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import moe_relu2 as ops
from test_moe_topk_softmax_contract import Tensor


def xs(): return Tensor((2,3),'float32',1000), Tensor((2,3),'float32',2000)


def test_writes_order_after_old_readers(monkeypatch):
    output,input = xs(); calls=[]
    monkeypatch.setattr(ops.jt,'sync_all',lambda *a:calls.append(('sync',a)),raising=False)
    monkeypatch.setattr(ops,'import_module',lambda n:SimpleNamespace(launch=lambda *a:calls.append((n,a))))
    assert ops.relu2(output,input) is output
    assert calls==[('sync',(True,)),('jittor_vllm.cuda_moe_relu2',(input,output,False))]


def test_exact_alias_and_empty_matrix(monkeypatch):
    out,inp=xs();calls=[]
    monkeypatch.setattr(ops.jt,'sync_all',lambda *a:None,raising=False)
    monkeypatch.setattr(ops,'import_module',lambda n:SimpleNamespace(launch=lambda *a:calls.append(a)))
    assert ops.relu2(inp,inp) is inp and calls==[(inp,inp,True)]
    calls.clear();out.shape=inp.shape=(0,3)
    assert ops.relu2(out,inp) is out and calls==[]


@pytest.mark.parametrize('case,error',[('cpu',NotImplementedError),('input_dtype',NotImplementedError),
 ('output_dtype',NotImplementedError),('device',ValueError),('rank',ValueError),
 ('shape',ValueError),('stride',ValueError),('overlap',ValueError)])
def test_invalid_metadata_rejected_before_either_write(monkeypatch,case,error):
    out,inp=xs()
    def refuse(*a):raise AssertionError('invalid call reached write boundary')
    monkeypatch.setattr(ops.jt,'sync_all',refuse,raising=False);monkeypatch.setattr(ops,'import_module',refuse)
    if case=='cpu':inp.is_cuda=False
    if case=='input_dtype':inp.dtype='int32'
    if case=='output_dtype':out.dtype='float16'
    if case=='device':out.device='cuda:1'
    if case=='rank':inp.shape=(6,)
    if case=='shape':out.shape=(1,3)
    if case=='stride':out.contiguous=False
    if case=='overlap':out.ptr=inp.ptr+4
    with pytest.raises(error):ops.relu2(out,inp)


def fixture(monkeypatch):
    calls=[];src='fixed apply MoE source\n'
    def original(activation,output,input,*,activation_config=None,topk_ids=None,expert_map=None,valid_rows=None):
        calls.append((activation,output,input,activation_config,topk_ids,expert_map,valid_rows));return 'original'
    mod=SimpleNamespace(apply_moe_activation=original,MoEActivation=SimpleNamespace(RELU2_NO_MUL='relu2'))
    monkeypatch.setattr(ops.inspect,'getsource',lambda f:src)
    monkeypatch.setattr(ops,'_SOURCE',hashlib.sha256(src.encode()).hexdigest())
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    return mod,original,calls


def test_owned_dispatch_and_rollback(monkeypatch):
    mod,original,calls=fixture(monkeypatch);out,inp=xs()
    monkeypatch.setattr(ops,'relu2',lambda o,i:('relu2',o,i))
    with runtime_hook(('moe-relu2',uuid4().hex))as owner:
        assert ops.patch_activation(mod);wrapper=mod.apply_moe_activation
        assert not ops.patch_activation(mod) and mod.apply_moe_activation is wrapper
        assert wrapper('relu2',out,inp)==('relu2',out,inp)
        assert wrapper('other',out,inp,activation_config=1,topk_ids=2,expert_map=3,valid_rows=4)=='original'
        assert calls==[('other',out,inp,1,2,3,4)]
        owner.rollback()
    assert mod.apply_moe_activation is original and not hasattr(mod,ops._MARKER)


@pytest.mark.parametrize('case',['source','signature'])
def test_drift_rejected_without_mutation(monkeypatch,case):
    mod,original,calls=fixture(monkeypatch)
    if case=='source':monkeypatch.setattr(ops.inspect,'getsource',lambda f:'drift')
    else:
        def changed(a,b,c):pass
        mod.apply_moe_activation=changed
    before=mod.apply_moe_activation
    with pytest.raises(RuntimeError,match='source/signature changed'):ops.patch_activation(mod)
    assert mod.apply_moe_activation is before and not hasattr(mod,ops._MARKER)
