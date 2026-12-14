"""Actual frozen wheel source contracts only; no Runtime or module substitutes."""
import hashlib
import os
from pathlib import Path
import sys

import pytest

from jittor_vllm import acl_installation, acl_scope, acl_single_rank


@pytest.fixture(autouse=True)
def actual_profile(monkeypatch):
    monkeypatch.setenv("JT_BACKEND", "acl")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "acl")
    monkeypatch.setenv("JITTOR_VLLM_ACL_PRIVATE_GENERATOR", "0")
    yield
    assert not any(n in sys.modules for n in ("jittor", "jittor_core", "torch", "acl"))


@pytest.mark.parametrize("private", ["0", "1"])
def test_actual_meta_cohort_precedes_legacy_generator_profile(monkeypatch, private):
    monkeypatch.setenv("JITTOR_VLLM_ACL_PRIVATE_GENERATOR", private)
    assert acl_scope.meta_profile_selected()
    assert acl_single_rank._framework_sources() == acl_single_rank.META_FRAMEWORK_SOURCES


@pytest.mark.parametrize("relative", sorted(acl_single_rank.META_FRAMEWORK_SOURCES))
def test_actual_frozen_distributed_wheel_source(relative):
    from importlib.metadata import distribution
    role = "jittor-compat" if relative.startswith("compat/") else "jittor"
    path = Path(distribution(role).locate_file("jittor/" + relative))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == acl_single_rank._framework_sources()[relative]
    assert acl_installation.META_SOURCE_SHA256["jittor/" + relative] == digest


def test_actual_public_bootstrap_installation_preflight_checks_distributed_files():
    report = acl_installation.verify()
    assert report["critical_source_files_checked"] == len(acl_installation.META_SOURCE_SHA256)
    assert report["Core_imported"] is False
    for relative in acl_single_rank.META_FRAMEWORK_SOURCES:
        assert "jittor/" + relative in acl_installation.META_SOURCE_SHA256


def test_unknown_framework_scope_is_rejected(monkeypatch):
    from jittor_vllm.runtime import PrerequisiteError
    monkeypatch.setattr(acl_scope, "FRAMEWORK_COMMIT", "0" * 40)
    with pytest.raises(PrerequisiteError, match="declaration differs"):
        acl_installation.verify()
    assert not acl_scope.meta_profile_selected()


def test_historical_profile_contract_is_preserved(monkeypatch):
    monkeypatch.setattr(acl_scope, "FRAMEWORK_COMMIT", "0" * 40)
    assert acl_single_rank._framework_sources() == acl_single_rank.FRAMEWORK_SOURCES
    monkeypatch.setenv("JITTOR_VLLM_ACL_PRIVATE_GENERATOR", "1")
    expected = dict(acl_single_rank.FRAMEWORK_SOURCES)
    expected["compat/torch/installers/distributed.py"] = acl_single_rank.PRIVATE_DISTRIBUTED_SHA256
    assert acl_single_rank._framework_sources() == expected


def test_actual_callable_code_and_defaults_gate_preserved():
    module = acl_single_rank
    path = Path(module.__file__).resolve()
    source = path.read_bytes()
    assert module._verify_function(module, "_selected", source, path) is module._selected
    changed = source.replace(b"def _selected():", b"def _selected(extra=None):")
    with pytest.raises(RuntimeError, match="code changed"):
        module._verify_function(module, "_selected", changed, path)
    with pytest.raises(RuntimeError, match="owner changed"):
        module._verify_function(module, "_selected", source, path.parent / "unknown.py")


@pytest.mark.parametrize("relative", sorted(acl_single_rank.META_FRAMEWORK_SOURCES))
def test_real_canonical_wheel_RECORD_and_origin_provider_gate(relative):
    from importlib.metadata import distribution
    from jittor_vllm.acl_doctor import _private_wheel_source
    role = "jittor-compat" if relative.startswith("compat/") else "jittor"
    path = _private_wheel_source(role, "jittor/" + relative,
                                 acl_single_rank._framework_sources()[relative])
    expected = Path(distribution(role).locate_file("jittor/" + relative)).resolve()
    assert path == expected
    with pytest.raises(RuntimeError):
        _private_wheel_source(role, "jittor/" + relative, "0" * 64)
