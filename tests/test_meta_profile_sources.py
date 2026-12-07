"""Pinned Meta source coupling only, no native/ACL execution."""
import ast
import hashlib
from pathlib import Path
import pytest
from jittor_vllm import acl_scope

def values(name):
    root=Path(__file__).resolve().parents[1]
    tree=ast.parse((root/"jittor_vllm"/name).read_text())
    return {node.targets[0].id:ast.literal_eval(node.value) for node in tree.body
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
            and isinstance(node.value,(ast.Constant,ast.Dict))}

def test_new_profile_is_not_a_private_rng_selection(monkeypatch):
    monkeypatch.setenv("JT_BACKEND","acl");monkeypatch.setenv("JITTOR_VLLM_PLATFORM","acl")
    monkeypatch.delenv("JITTOR_VLLM_ACL_PRIVATE_GENERATOR",raising=False)
    assert acl_scope.meta_profile_selected()
    monkeypatch.setenv("JT_BACKEND","cuda")
    assert not acl_scope.meta_profile_selected()

def test_exact_meta_provider_source_hashes_match_declared_framework():
    from importlib.metadata import distribution
    # Explicit source-bound regression input; never infer from the default
    # installation, which may be a different frozen Framework.
    import os
    root=Path(os.environ["JITTOR_VLLM_TEST_META_SOURCE"])
    expected=values("acl_host_storage.py")["META_SOURCE_GUARDS"]
    assert len(expected)==3
    for relative,digest in expected.items():
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==digest
    getter=values("acl_doctor.py")
    actual=hashlib.sha256((root/"compat/torch/installers/tensor/method_api.py").read_bytes()).hexdigest()
    assert getter["PRIVATE_DEVICE_GETTER_SHA256"] == actual
    # The public historical getter is a separate, unchanged source contract.
    assert getter["DEVICE_GETTER_SHA256"] == "75a70d6d7fe00e0087893ddb2b188f5dbd2d176aa84a293945c056231e0dfc80"

def test_meta_profile_keeps_native_and_wheel_protection():
    root=Path(__file__).resolve().parents[1]/"jittor_vllm"
    host=(root/"acl_host_storage.py").read_text()
    doctor=(root/"acl_doctor.py").read_text()
    assert "_private_provider_source(jt, relative, expected)" in host
    assert "core_build_is_current()" in host and "has_acl" in host
    assert "_private_getter_source(jt, distribution)" in doctor
    assert "getter.__code__ != originals[0]" in doctor
    assert "tensor_identity(tensor)" in doctor


def test_actual_installed_host_storage_source_guards_without_core(monkeypatch):
    from importlib.metadata import distribution
    from types import ModuleType
    from jittor_vllm import acl_host_storage
    package = Path(distribution("jittor").locate_file("jittor/__init__.py"))
    monkeypatch.setenv("JT_BACKEND", "acl")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "acl")
    monkeypatch.delenv("JITTOR_VLLM_ACL_PRIVATE_GENERATOR", raising=False)
    native_source = ModuleType("jittor_source_witness")
    native_source.__file__ = str(package)
    from jittor_vllm.acl_doctor import _private_provider_source
    # Exercise the real source admission only. Full provider admission also
    # requires an actual source-current ACL Core, outside this Host suite.
    for relative, expected in acl_host_storage.META_SOURCE_GUARDS.items():
        checked = _private_provider_source(native_source, relative, expected)
        assert checked == (package.parent / relative).resolve(strict=True)
