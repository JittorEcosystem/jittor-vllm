"""Bert helper ownership, source guards and exact routing with opaque doubles."""
from types import SimpleNamespace
from uuid import uuid4

import jittor as jt
import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import bert_tokens as patch

SOURCE = 'def _decode_token_type_ids(input_ids: torch.Tensor) -> torch.Tensor:\n    ids_mask = 1 << TOKEN_TYPE_SHIFT\n    tokens_mask = ~ids_mask\n\n    token_type_ids = (input_ids & ids_mask) >> TOKEN_TYPE_SHIFT\n\n    input_ids.bitwise_and_(tokens_mask)\n\n    return token_type_ids\n'


class Expr:
    def __init__(self,trace):self.trace=trace
    def __rshift__(self,shift):
        self.trace.append(('shift',shift));return 'token-type-expression'


class Tensor(jt.Var):
    def __init__(self,trace,dtype='i32',device='cuda',shape=(7,)):
        self.trace,self.dtype,self.is_cuda,self.shape=trace,dtype,device=='cuda',shape
    def __and__(self,mask):self.trace.append(('mask',mask));return Expr(self.trace)
    def copy_(self,source):self.trace.append(('copy_to_original',self,source));return self


def module_fixture(monkeypatch):
    trace=[]
    def original(input_ids):trace.append(('original',input_ids));return 'upstream-result'
    torch=SimpleNamespace(Tensor=Tensor,int32='i32',int64='i64')
    module=SimpleNamespace(torch=torch,_decode_token_type_ids=original,TOKEN_TYPE_SHIFT=30)
    monkeypatch.setattr(patch.inspect,'getsource',lambda fn: SOURCE)
    monkeypatch.setattr(patch,'_native_cuda',lambda: True)
    return module,trace,original


@pytest.mark.parametrize('dtype',['i32','i64'])
def test_owned_model_patch_keeps_tensor_namespace_and_rolls_back(monkeypatch,dtype):
    module,trace,original=module_fixture(monkeypatch);tensor_type_members=dict(vars(Tensor))
    x=Tensor(trace,dtype=dtype)
    with runtime_hook(('bert-decode',uuid4().hex))as owner:
        assert patch.patch_bert_token_decode(module)
        wrapper=module._decode_token_type_ids
        assert not patch.patch_bert_token_decode(module)
        assert module._decode_token_type_ids is wrapper
        assert wrapper(x)=='token-type-expression'
        assert trace[:3]==[('mask',1<<30),('shift',30),('mask',~(1<<30))]
        assert trace[3][0]=='copy_to_original' and trace[3][1]is x
        assert dict(vars(Tensor))==tensor_type_members
        owner.rollback()
    assert module._decode_token_type_ids is original
    assert not hasattr(module,patch._MARKER)


@pytest.mark.parametrize('case',['cpu','float','rank','backend','foreign_tensor'])
def test_outside_model_decode_scope_delegates(monkeypatch,case):
    module,trace,original=module_fixture(monkeypatch)
    x=Tensor(trace,dtype='fp32'if case=='float'else'i32',device='cpu'if case=='cpu'else'cuda',shape=(2,2)if case=='rank'else(4,))
    if case=='foreign_tensor':x=SimpleNamespace(is_cuda=True,dtype='i32',shape=(4,))
    if case=='backend':monkeypatch.setattr(patch,'_native_cuda',lambda: False)
    with runtime_hook(('bert-outside',uuid4().hex))as owner:
        assert patch.patch_bert_token_decode(module)
        assert module._decode_token_type_ids(x)=='upstream-result'
        assert trace==[('original',x)]
        owner.rollback()


@pytest.mark.parametrize('case',['signature','source','shift'])
def test_upstream_drift_rejected_without_mutation(monkeypatch,case):
    module,trace,original=module_fixture(monkeypatch)
    if case=='signature':
        def changed(input_ids,new_argument):pass
        module._decode_token_type_ids=changed
    if case=='source':monkeypatch.setattr(patch.inspect,'getsource',lambda fn: SOURCE+'#changed')
    if case=='shift':module.TOKEN_TYPE_SHIFT=31
    before=module._decode_token_type_ids
    with pytest.raises(RuntimeError,match='source/signature changed'):patch.patch_bert_token_decode(module)
    assert module._decode_token_type_ids is before and not hasattr(module,patch._MARKER)


def test_native_method_availability_keeps_original(monkeypatch):
    module,trace,original=module_fixture(monkeypatch)
    module.torch.Tensor=type('NativeTensor',(),{'bitwise_and_':object()})
    assert not patch.patch_bert_token_decode(module)
    assert module._decode_token_type_ids is original and not hasattr(module,patch._MARKER)
