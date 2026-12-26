"""Pure source/policy contracts; no numerical runtime claims."""
import ast
from importlib import metadata
from pathlib import Path
import pytest
from jittor_vllm import trace_replay as api


def source():
    return Path(metadata.distribution("vllm").locate_file("vllm/v1/worker/gpu/states.py")).read_text()


def test_source_bound_request_allocation_transform_preserves_other_methods():
    raw=source()
    api.request_state_source(raw,"fixed_v2_states.py")
    cls=next(x for x in ast.parse(raw).body if isinstance(x,ast.ClassDef)and x.name=="RequestState")
    assert {x.name for x in cls.body if isinstance(x,ast.FunctionDef)}>={"add_request","remove_request","apply_staged_writes"}


@pytest.mark.parametrize("before,after", [
    ("self.prompt_len.copy_to_uva()","self.prompt_len.copy_to_gpu()"),
    ("self.prefill_len.copy_to_uva()","self.prefill_len.copy_to_uva(1)"),
    ("uva_instead_of_gpu=True","uva_instead_of_gpu=False"),
    ("UvaBackedTensor(self.max_num_reqs","ForeignTensor(self.max_num_reqs"),
])
def test_request_state_ast_drift_is_rejected(before,after):
    raw=source();assert before in raw
    with pytest.raises(RuntimeError):api.request_state_source(raw.replace(before,after),"changed.py")


def test_opt_in_does_not_enable_other_platforms(monkeypatch):
    monkeypatch.setenv(api.FLAG,"1")
    monkeypatch.setenv("JT_BACKEND","cuda")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM","acl")
    assert api.selected()is False
    assert api.patch_trace(None)is False
    assert api.patch_request_state(None)is False
    assert api.patch_logprobs(None)is False


def test_without_opt_in_does_not_patch(monkeypatch):
    monkeypatch.delenv(api.FLAG,raising=False)
    assert api.selected()is False and api.patch_trace(None)is False


def test_no_uva_or_v2_engine_capability_is_fabricated():
    root=Path(__file__).resolve().parents[1]
    text=(root/"jittor_vllm/trace_replay.py").read_text()
    assert "set_attr(torch"not in text
    assert "is_uva_available ="not in text
    gate=(root/"jittor_vllm/acl_greedy.py").read_text()
    assert '"VLLM_USE_V2_MODEL_RUNNER": "0"'in gate
    assert "config.use_v2_model_runner is not False"in gate


def test_publication_profile_does_not_use_uva_pool_optimizations(monkeypatch):
    monkeypatch.setenv(api.FLAG,"1");monkeypatch.setenv("JT_BACKEND","cpu");monkeypatch.setenv("JITTOR_VLLM_PLATFORM","cpu")
    values={"vllm.v1.worker.gpu.sample.states":object(),"vllm.v1.worker.gpu.sample.sampler":object(),"vllm.v1.worker.gpu.input_batch":object(),"other":object()}
    assert api.buffer_patches(values)=={"other":values["other"]}
    monkeypatch.delenv(api.FLAG)
    assert api.buffer_patches(values)is values
