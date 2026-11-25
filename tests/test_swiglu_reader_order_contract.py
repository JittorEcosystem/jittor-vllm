"""The private writer completes pending readers only after validation."""
from types import SimpleNamespace
import pytest
from test_swiglu_oai_contract import Tensor, activate
from jittor_vllm import swiglu_oai as ops


def make_case(monkeypatch):
    activate(monkeypatch)
    events=[]
    monkeypatch.setattr(ops.jt,'sync_all',lambda *args:events.append(('sync',args)),raising=False)
    monkeypatch.setattr(ops,'import_module',lambda name:SimpleNamespace(launch=lambda *args:events.append(('launch',args))))
    return events,Tensor((2,17),ptr=10000),Tensor((2,34))


def test_completion_precedes_original_kernel_and_arguments(monkeypatch):
    events,out,x=make_case(monkeypatch)
    assert ops.swigluoai_and_mul(out,x,1.25,3.) is None
    assert events==[('sync',(True,)),('launch',(out,x,1.25,3.))]


def test_invalid_shape_rejected_before_completion_or_launch(monkeypatch):
    events,out,x=make_case(monkeypatch);out.shape=(2,18)
    with pytest.raises(ValueError):ops.swigluoai_and_mul(out,x)
    assert events==[]


def test_legal_empty_output_neither_completes_nor_launches(monkeypatch):
    events,out,x=make_case(monkeypatch);out.shape=(0,17);x.shape=(0,34)
    assert ops.swigluoai_and_mul(out,x) is None
    assert events==[]


def test_completion_failure_does_not_launch_or_replace_output(monkeypatch):
    events,out,x=make_case(monkeypatch);identity=id(out);pointer=out.data_ptr()
    def fail(*args):events.append(('sync',args));raise RuntimeError('completion failed')
    monkeypatch.setattr(ops.jt,'sync_all',fail)
    with pytest.raises(RuntimeError,match='completion failed'):ops.swigluoai_and_mul(out,x)
    assert events==[('sync',(True,))] and id(out)==identity and out.data_ptr()==pointer
