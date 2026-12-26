"""The stateless component must never advertise complete Engine or RNG support."""
import ast
from pathlib import Path
from jittor_vllm import trace_replay as api

def test_default_and_foreign_platform_remain_unselected(monkeypatch):
    monkeypatch.delenv(api.FLAG,raising=False)
    assert not api.selected() and api.patch_greedy_gumbel(None)is False
    monkeypatch.setenv(api.FLAG,"1");monkeypatch.setenv("JT_BACKEND","cuda");monkeypatch.setenv("JITTOR_VLLM_PLATFORM","cuda")
    assert not api.selected()

def test_stateless_implementation_does_not_call_global_rng_or_inject_namespaces():
    source=(Path(__file__).resolve().parents[1]/"jittor_vllm/trace_philox.py").read_text()
    forbidden={"Generator","rand","randn","randint","manual_seed","exponential_","set_rng_state","set_offset"}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute):
            assert node.func.attr not in forbidden

def test_complete_engine_and_unsupported_protocols_remain_explicit():
    import json
    root=Path(__file__).resolve().parents[1]
    info=json.loads((root/"compatibility.json").read_text())["experimental_v2_trace_components"]
    assert not info["V2_Engine_admitted"] and not info["Support58_acceptance"]
    assert not info["NPU_validated"]
