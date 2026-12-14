"""Owned bootstrap selection only; no runtime or grammar computation."""
import pytest
from jittor.compat.transaction import InstallTransaction
from jittor_vllm import acl_v1_grammar as api, bootstrap


@pytest.mark.parametrize('profile,enabled', [('v1', True), ('v2', False), ('private', False), ('cpu', False)])
def test_bootstrap_registers_existing_v1_provider_only_in_its_profile(monkeypatch, profile, enabled):
    for name, value in {'JT_BACKEND': 'acl', 'JITTOR_VLLM_PLATFORM': 'acl',
                        'JITTOR_VLLM_ACL_BASIC_ENGINE': '1',
                        'VLLM_USE_V2_MODEL_RUNNER': '0'}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('JITTOR_VLLM_ACL_PRIVATE_GENERATOR', raising=False)
    if profile == 'v2': monkeypatch.setenv('VLLM_USE_V2_MODEL_RUNNER', '1')
    if profile == 'private': monkeypatch.setenv('JITTOR_VLLM_ACL_PRIVATE_GENERATOR', '1')
    if profile == 'cpu':
        monkeypatch.setenv('JT_BACKEND', 'cpu')
        monkeypatch.setenv('JITTOR_VLLM_PLATFORM', 'cpu')
    registered = {}
    tx = InstallTransaction('v1-grammar-selection-test')
    try:
        bootstrap.arm(transaction=tx, register_callback=lambda path, patch: registered.setdefault(path, patch))
        assert (api.TARGET in registered) is enabled
        if enabled: assert registered[api.TARGET] is api.patch
    finally:
        tx.rollback()
