"""Offline selection contracts; no tensor execution or accelerator claim."""
import pytest
from jittor_vllm import cpu_generation as api, register_acl_platform

@pytest.mark.parametrize("backend,platform",[("acl","acl"),("cuda","cuda"),("cpu","acl"),("acl","cpu")])
def test_mixed_or_accelerator_profile_not_selected(monkeypatch,backend,platform):
    monkeypatch.setenv(api.FLAG,"1")
    monkeypatch.setenv("JT_BACKEND",backend)
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM",platform)
    assert not api.selected()
    with pytest.raises(RuntimeError,match="explicit CPU causal"):api.frontend()


def test_explicit_public_cpu_platform_selection(monkeypatch):
    monkeypatch.setenv(api.FLAG,"1")
    monkeypatch.setenv("JT_BACKEND","cpu")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM","cpu")
    assert api.selected()
    assert register_acl_platform()=="jittor_vllm.cpu_causal_platform.CPUCausalPlatform"


def test_unselected_cpu_retains_upstream_selection(monkeypatch):
    monkeypatch.delenv(api.FLAG,raising=False)
    monkeypatch.setenv("JT_BACKEND","cpu")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM","cpu")
    assert not api.selected() and register_acl_platform() is None
