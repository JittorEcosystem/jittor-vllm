import pytest
from jittor_vllm import cpu_linear as api

@pytest.mark.parametrize("backend,platform", [("acl","acl"),("cuda","cuda"),("cpu","acl"),("acl","cpu")])
def test_non_cpu_profile_never_selected(backend,platform):
    assert not api.selected({api.FLAG:"1","JT_BACKEND":backend,"JITTOR_VLLM_PLATFORM":platform})

@pytest.mark.parametrize("flag", [api.FLAG,"JITTOR_VLLM_ACL_JINA_V3"])
def test_explicit_cpu_profiles(flag):
    assert api.selected({flag:"1","JT_BACKEND":"cpu","JITTOR_VLLM_PLATFORM":"cpu"})
    assert not api.selected({flag:"0","JT_BACKEND":"cpu","JITTOR_VLLM_PLATFORM":"cpu"})

def test_default_does_not_patch(monkeypatch):
    monkeypatch.delenv(api.FLAG,raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_JINA_V3",raising=False)
    assert api.patch(None) is False
