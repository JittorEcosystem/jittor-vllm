"""Import-only contracts; no fake wait implementation or tensor execution."""

import hashlib
import importlib.util
import sys
import types

import pytest

from jittor_vllm import bootstrap, transformers_imports as adapter


# Original fixture, not a vendored dependency. Production source is checked
# separately against the installed, SHA-bound Transformers distribution.
SOURCE = b'''from availability import is_torch_distributed_available
import torch
if is_torch_distributed_available():
    from torch.distributed._functional_collectives import wait_tensor
    from torch.distributed.tensor import DTensor
if is_torch_distributed_available():
    class _WaitTensor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return wait_tensor(x)
        @staticmethod
        def backward(ctx, grad):
            return grad
'''


@pytest.fixture
def boundary(monkeypatch):
    monkeypatch.setattr(adapter, "SOURCE_SHA256", hashlib.sha256(SOURCE).hexdigest())
    availability = types.ModuleType("availability")
    availability.is_torch_distributed_available = lambda: True
    monkeypatch.setitem(sys.modules, "availability", availability)
    monkeypatch.setattr(sys.modules["torch"], "autograd",
                        types.SimpleNamespace(Function=type("Function", (), {})), raising=False)
    collectives = types.ModuleType("torch.distributed._functional_collectives")
    tensor = types.ModuleType("torch.distributed.tensor")
    tensor.DTensor = type("DTensor", (), {})
    monkeypatch.setitem(sys.modules, collectives.__name__, collectives)
    monkeypatch.setitem(sys.modules, tensor.__name__, tensor)
    return collectives


def test_missing_wait_import_is_deferred_and_real_consumer_still_rejects(boundary):
    with pytest.raises(ImportError, match="wait_tensor") as before:
        exec(compile(SOURCE, "fixture.py", "exec"), {})
    namespace = {}
    original_exports = dict(vars(boundary))
    exec(adapter._compile_source(SOURCE, "fixture.py", "5.22.1"), namespace)
    assert "wait_tensor" not in namespace
    assert vars(boundary) == original_exports
    with pytest.raises(ImportError, match="wait_tensor") as after:
        namespace["_WaitTensor"].forward(None, object())
    assert str(before.value) == str(after.value)
    value = object()
    assert namespace["_WaitTensor"].backward(None, value) is value


def test_available_api_called_with_same_input_and_failure_propagates(boundary):
    value, result = object(), object()
    calls = []

    def provider(arg):
        calls.append(arg)
        return result

    boundary.wait_tensor = provider
    before, after = {}, {}
    exec(compile(SOURCE, "fixture.py", "exec"), before)
    exec(adapter._compile_source(SOURCE, "fixture.py", "5.22.1"), after)
    assert before["_WaitTensor"].forward(None, value) is result
    assert after["_WaitTensor"].forward(None, value) is result
    assert calls == [value, value]

    def failure(arg):
        raise RuntimeError("real provider failure")

    boundary.wait_tensor = failure
    with pytest.raises(RuntimeError, match="real provider failure"):
        after["_WaitTensor"].forward(None, value)


@pytest.mark.parametrize("version", [None, "5.22.0", "5.22.1+local", "5.23.0"])
def test_unknown_transformers_version_rejected(boundary, version):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="requires Transformers"):
        adapter._compile_source(SOURCE, "fixture.py", version)


def test_source_change_rejected(boundary):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="SHA256 changed"):
        adapter._compile_source(SOURCE + b"\n", "fixture.py", "5.22.1")


@pytest.mark.parametrize("changed", [
    SOURCE + b"\nother = wait_tensor\n",
    SOURCE.replace(b"import wait_tensor", b"import wait_tensor as other"),
    SOURCE.replace(b"return wait_tensor(x)", b"return x"),
    SOURCE.replace(b"is_torch_distributed_available():", b"True:"),
])
def test_changed_shape_rejected_even_with_rebound_fixture_digest(monkeypatch, changed):
    monkeypatch.setattr(adapter, "SOURCE_SHA256", hashlib.sha256(changed).hexdigest())
    with pytest.raises(adapter.UnsupportedDistributedImport, match="shape changed|unexpected consumers"):
        adapter._compile_source(changed, "fixture.py", "5.22.1")


@pytest.fixture
def active_acl(monkeypatch):
    monkeypatch.setenv("JT_BACKEND", "acl")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "acl")
    monkeypatch.setattr(bootstrap, "_installed", True)
    for name, version in (("vllm", "0.29.0"), ("transformers", "5.22.1")):
        module = types.ModuleType(name)
        module.__version__ = version
        monkeypatch.setitem(sys.modules, name, module)
    versions = {"vllm": "0.29.0+cpu", "transformers": "5.22.1"}
    monkeypatch.setattr(adapter.metadata, "version", versions.__getitem__)
    domain = sys.modules["jittor.compat.torch"]
    monkeypatch.setattr(domain, "namespace_owner", lambda value: sys.modules["jittor"], raising=False)
    return versions


def test_owned_finder_executes_source_loader_and_preserves_provenance(
        boundary, active_acl, tmp_path):
    source = tmp_path / "parallel_utils.py"
    source.write_bytes(SOURCE)
    spec = bootstrap._ArmOnFirstImport().find_spec(adapter.TARGET_MODULE, [str(tmp_path)])
    assert spec.origin == str(source)
    assert isinstance(spec.loader, adapter._LazyWaitImport)
    assert spec.loader.get_source(adapter.TARGET_MODULE).encode() == SOURCE
    assert spec.loader.get_filename(adapter.TARGET_MODULE) == str(source)
    namespace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(namespace)
    with pytest.raises(ImportError, match="wait_tensor"):
        namespace._WaitTensor.forward(None, object())


@pytest.mark.parametrize("name,value", [("vllm", "0.29.1"), ("transformers", "5.22.0")])
def test_distribution_pair_rejected(active_acl, name, value):
    active_acl[name] = value
    with pytest.raises(adapter.UnsupportedDistributedImport, match="module/distribution"):
        adapter._require_integration()


@pytest.mark.parametrize("name", ["vllm", "transformers"])
def test_module_pair_rejected(active_acl, monkeypatch, name):
    monkeypatch.setattr(sys.modules[name], "__version__", "unreviewed")
    with pytest.raises(adapter.UnsupportedDistributedImport, match="module/distribution"):
        adapter._require_integration()


def test_missing_distribution_rejected(active_acl, monkeypatch):
    def missing(name):
        raise adapter.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(adapter.metadata, "version", missing)
    with pytest.raises(adapter.UnsupportedDistributedImport, match="metadata is required"):
        adapter._require_integration()


def test_native_torch_owner_rejected(active_acl, monkeypatch):
    monkeypatch.setattr(sys.modules["jittor.compat.torch"], "namespace_owner", lambda value: None)
    with pytest.raises(adapter.UnsupportedDistributedImport, match="Jittor-owned"):
        adapter._require_integration()


def test_original_source_loader_required(active_acl):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="source loader"):
        adapter.find_spec(adapter.TARGET_MODULE, [])


@pytest.mark.parametrize("installed,backend,platform", [
    (False, "acl", "acl"), (True, "cuda", "cuda"), (True, "acl", "cuda"),
    (True, "cuda", "acl"), (True, "", ""),
])
def test_inactive_and_cuda_imports_not_intercepted(monkeypatch, installed, backend, platform):
    monkeypatch.setattr(bootstrap, "_installed", installed)
    monkeypatch.setenv("JT_BACKEND", backend)
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", platform)

    def forbidden(*args):
        raise AssertionError("non-target import touched the dependency loader")

    monkeypatch.setattr(adapter, "find_spec", forbidden)
    assert bootstrap._ArmOnFirstImport().find_spec(adapter.TARGET_MODULE, []) is None


def test_other_transformers_module_not_intercepted(active_acl, monkeypatch):
    def forbidden(*args):
        raise AssertionError("unrelated import touched the dependency loader")
    monkeypatch.setattr(adapter, "find_spec", forbidden)
    assert bootstrap._ArmOnFirstImport().find_spec("transformers.distributed.pipeline_parallel", []) is None
