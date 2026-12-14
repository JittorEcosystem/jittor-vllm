"""Admission and real owned registration of the quantized repack ABI."""
from types import SimpleNamespace
from uuid import uuid4
import sys

import jittor as jt
import pytest
from jittor.compat import transaction as tx
from jittor_vllm import custom_ops, marlin_repack as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype='int32'):
        self.shape, self.dtype = shape, dtype
        self.device, self.is_cuda, self.contiguous = 'cuda:0', True, True
    def is_contiguous(self): return self.contiguous
    def numel(self):
        count = 1
        for n in self.shape: count *= n
        return count


def inputs():
    return [Tensor((2,64)), Tensor((0,)), 16, 64, 4, False]


def cuda(monkeypatch):
    monkeypatch.setattr(jt.capability, 'accelerator', lambda name:
                        SimpleNamespace(enabled=True, evidence={'build_backend':'cuda'}))


def test_real_launch_receives_original_input_and_new_output(monkeypatch):
    cuda(monkeypatch); args = inputs(); output = Tensor((1,128)); calls = []
    monkeypatch.setattr(sys.modules['torch'], 'empty', lambda shape,**kw:
                        (calls.append((shape,kw)) or output), raising=False)
    monkeypatch.setattr(ops, 'import_module', lambda name:
                        SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert ops.repack(*args) is output
    assert calls == [((1,128),{'dtype':'int32','device':'cuda:0'}),
                     (args[0],output,16,64,4)]


@pytest.mark.parametrize('case,error',[
    ('cpu',NotImplementedError),('device',ValueError),('dtype',ValueError),
    ('perm_dtype',ValueError),('strides',ValueError),('k',ValueError),
    ('n',ValueError),('bits',ValueError),('rank',ValueError),('shape',ValueError),
    ('perm_rank',ValueError),('act_order',NotImplementedError),
    ('a8',NotImplementedError),('bool',ValueError),('a8_type',ValueError)])
def test_invalid_metadata_never_allocates_or_launches(monkeypatch, case, error):
    cuda(monkeypatch); args = inputs()
    def reject(*a,**k): pytest.fail('Invalid repack input reached allocation or kernel')
    monkeypatch.setattr(sys.modules['torch'], 'empty', reject, raising=False)
    monkeypatch.setattr(ops, 'import_module', reject)
    if case=='cpu': args[0].is_cuda=False
    if case=='device': args[1].device='cuda:1'
    if case=='dtype': args[0].dtype='float32'
    if case=='perm_dtype': args[1].dtype='int64'
    if case=='strides': args[0].contiguous=False
    if case=='k': args[2]=17
    if case=='n': args[3]=65
    if case=='bits': args[4]=3
    if case=='rank': args[0].shape=(128,)
    if case=='shape': args[0].shape=(2,128)
    if case=='perm_rank': args[1].shape=(1,0)
    if case=='act_order': args[1].shape=(16,)
    if case=='a8': args[5]=True
    if case=='bool': args[2]=True
    if case=='a8_type': args[5]=0
    with pytest.raises(error): ops.repack(*args)


def test_registration_identity_and_rollback(monkeypatch):
    monkeypatch.setattr(jt,'Function',type('NoAutograd',(),{}),raising=False)
    from jittor.compat.torch import library as api
    dispatcher=api._OpsDispatcher(None)
    monkeypatch.setattr(api,'_library_state',lambda:{'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher,library=api); name='marlin-'+uuid4().hex
    with tx.runtime_hook(name):
        assert 'gptq_marlin_repack' in custom_ops.register(target)
    bound=dispatcher._C.gptq_marlin_repack
    assert bound._schema=='_C::'+ops.SCHEMA
    assert bound._implementations['CompositeExplicitAutograd'] is ops.repack
    tx.release_runtime_hooks(name)
    assert dispatcher._namespaces=={}
