"""Import timing contracts, not communication/storage implementations."""
import hashlib
import importlib.util
import sys
import types

import pytest

from jittor_vllm import bootstrap, transformers_imports as adapter
from test_transformers_imports import active_acl

EP = b'''def is_torch_distributed_available(): return True
if is_torch_distributed_available():
    from torch.distributed._functional_collectives import all_to_all_single_autograd
    enabled = True
class EpDispatchExpertsParallel:
    def _dispatch_tokens(self, value, recv, send, group):
        """Dispatch using the real operation."""
        return all_to_all_single_autograd(value, recv, send, group)
    def _combine_tokens(self, value, send, recv, group):
        return all_to_all_single_autograd(value, send, recv, group)
'''

CHECKPOINT = b'''def _check_distributed_checkpointing_available(): return available
if _check_distributed_checkpointing_available():
    from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader, HuggingFaceStorageWriter
    from torch.distributed.tensor import Shard
    from torch.distributed.tensor.placement_types import _StridedShard
def _redistribute_state_dict(state_dict, reference_state_dict=None):
    if not _check_distributed_checkpointing_available():
        raise OSError("DCP unavailable")
    def redistribute(value, reference=None):
        if not is_dtensor(value):
            return value
        if reference is not None:
            placements = reference.placements
        else:
            placements = tuple(Shard(p.dim) if isinstance(p, _StridedShard) else p for p in value.placements)
        return value, placements
    return redistribute(state_dict, reference_state_dict)
def _save_model_checkpoint_distributed(model, path):
    """Preserve the availability error."""
    if not _check_distributed_checkpointing_available():
        raise OSError("DCP unavailable")
    return HuggingFaceStorageWriter(path=path)
def consolidate_distributed_checkpoint(path):
    if not _check_distributed_checkpointing_available() or not is_torch_greater_or_equal("2.9"):
        raise OSError("consolidation unavailable")
    return HuggingFaceStorageReader(path)
def _load_model_checkpoint_distributed(model, path):
    if not _check_distributed_checkpointing_available():
        raise OSError("DCP unavailable")
    return HuggingFaceStorageReader(path)
'''


@pytest.fixture
def boundary(monkeypatch):
    monkeypatch.setattr(adapter, "EP_SOURCE_SHA256", hashlib.sha256(EP).hexdigest())
    monkeypatch.setattr(adapter, "CHECKPOINT_SOURCE_SHA256", hashlib.sha256(CHECKPOINT).hexdigest())
    modules = {}
    for name in ("torch.distributed._functional_collectives", "torch.distributed.checkpoint",
                 "torch.distributed.tensor", "torch.distributed.tensor.placement_types"):
        module = types.ModuleType(name)
        if name == "torch.distributed.checkpoint":
            module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    monkeypatch.delitem(sys.modules, "torch.distributed.checkpoint.hf_storage", raising=False)
    return modules


def checkpoint_namespace():
    namespace = {"available": True, "is_torch_greater_or_equal": lambda value: True,
                 "is_dtensor": lambda value: hasattr(value, "placements")}
    exec(adapter._compile_checkpoint_source(CHECKPOINT, "checkpoint.py", "5.22.1"), namespace)
    return namespace


def test_collective_original_error_delayed_and_never_implemented(boundary):
    with pytest.raises(ImportError, match="all_to_all_single_autograd") as original:
        exec(compile(EP, "ep.py", "exec"), {})
    exports = dict(vars(boundary["torch.distributed._functional_collectives"]))
    namespace = {}
    exec(adapter._compile_expert_parallel_source(EP, "ep.py", "5.22.1"), namespace)
    obj = namespace["EpDispatchExpertsParallel"]()
    for method in (obj._dispatch_tokens, obj._combine_tokens):
        with pytest.raises(ImportError) as error:
            method(object(), [], [], object())
        assert str(error.value) == str(original.value)
    assert vars(boundary["torch.distributed._functional_collectives"]) == exports


def test_collective_provider_arguments_identity_and_error_propagation(boundary):
    arguments, result = (object(), [], [], object()), object()
    calls = []
    def provider(*args):
        calls.append(args)
        return result
    boundary["torch.distributed._functional_collectives"].all_to_all_single_autograd = provider
    before, after = {}, {}
    exec(compile(EP, "ep.py", "exec"), before)
    exec(adapter._compile_expert_parallel_source(EP, "ep.py", "5.22.1"), after)
    for method in ("_dispatch_tokens", "_combine_tokens"):
        assert getattr(before["EpDispatchExpertsParallel"](), method)(*arguments) is result
        assert getattr(after["EpDispatchExpertsParallel"](), method)(*arguments) is result
    assert len(calls) == 4 and all(all(x is y for x, y in zip(call, arguments)) for call in calls)
    def failure(*args):
        raise RuntimeError("real collective failed")
    boundary["torch.distributed._functional_collectives"].all_to_all_single_autograd = failure
    with pytest.raises(RuntimeError, match="real collective failed"):
        after["EpDispatchExpertsParallel"]()._dispatch_tokens(*arguments)


def test_dcp_original_error_defers_to_all_storage_consumers(boundary):
    with pytest.raises(ModuleNotFoundError, match="hf_storage") as original:
        exec(compile(CHECKPOINT, "checkpoint.py", "exec"), {"available": True})
    ns = checkpoint_namespace()
    for call in (lambda: ns["_save_model_checkpoint_distributed"](object(), "unused"),
                 lambda: ns["_load_model_checkpoint_distributed"](object(), "unused"),
                 lambda: ns["consolidate_distributed_checkpoint"]("unused")):
        with pytest.raises(ModuleNotFoundError) as error:
            call()
        assert str(error.value) == str(original.value)
    assert "HuggingFaceStorageReader" not in ns and "HuggingFaceStorageWriter" not in ns
    assert "torch.distributed.checkpoint.hf_storage" not in sys.modules


def test_dcp_unavailability_predicates_still_win_before_import(boundary):
    ns = checkpoint_namespace()
    ns["available"] = False
    for name in ("_save_model_checkpoint_distributed", "_load_model_checkpoint_distributed"):
        with pytest.raises(OSError, match="DCP unavailable"):
            ns[name](object(), "unused")
    with pytest.raises(OSError, match="consolidation unavailable"):
        ns["consolidate_distributed_checkpoint"]("unused")
    ns["available"] = True
    ns["is_torch_greater_or_equal"] = lambda value: False
    with pytest.raises(OSError, match="consolidation unavailable"):
        ns["consolidate_distributed_checkpoint"]("unused")


def test_checkpoint_plain_values_and_reference_branch_do_not_resolve_strided(boundary):
    ns = checkpoint_namespace()
    marker = object()
    assert ns["_redistribute_state_dict"](marker) is marker
    value = types.SimpleNamespace(placements=(object(),))
    ref = types.SimpleNamespace(placements=(object(),))
    assert ns["_redistribute_state_dict"](value, ref) == (value, ref.placements)
    with pytest.raises(ImportError, match="Shard"):
        ns["_redistribute_state_dict"](value)
    boundary["torch.distributed.tensor"].Shard = object()
    with pytest.raises(ImportError, match="_StridedShard"):
        ns["_redistribute_state_dict"](value)
    assert not hasattr(boundary["torch.distributed.tensor.placement_types"], "_StridedShard")


def test_storage_provider_call_and_failure_preserved(boundary, monkeypatch):
    storage = types.ModuleType("torch.distributed.checkpoint.hf_storage")
    calls, result = [], object()
    def reader(path):
        calls.append(("reader", path)); return result
    def writer(**kwargs):
        calls.append(("writer", kwargs)); return result
    storage.HuggingFaceStorageReader = reader
    storage.HuggingFaceStorageWriter = writer
    monkeypatch.setitem(sys.modules, storage.__name__, storage)
    ns = checkpoint_namespace()
    assert ns["_save_model_checkpoint_distributed"](object(), "p") is result
    assert ns["_load_model_checkpoint_distributed"](object(), "p") is result
    assert ns["consolidate_distributed_checkpoint"]("p") is result
    assert calls == [("writer", {"path": "p"}), ("reader", "p"), ("reader", "p")]
    def failure(*args):
        raise OSError("real storage failed")
    storage.HuggingFaceStorageReader = failure
    with pytest.raises(OSError, match="real storage failed"):
        ns["consolidate_distributed_checkpoint"]("p")


@pytest.mark.parametrize("compiler,source", [("_compile_expert_parallel_source", EP), ("_compile_checkpoint_source", CHECKPOINT)])
@pytest.mark.parametrize("version", [None, "5.22.0", "5.22.1+local"])
def test_versions_rejected(boundary, compiler, source, version):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="requires Transformers"):
        getattr(adapter, compiler)(source, "fixture.py", version)


@pytest.mark.parametrize("compiler,source", [("_compile_expert_parallel_source", EP), ("_compile_checkpoint_source", CHECKPOINT)])
def test_changed_source_rejected(boundary, compiler, source):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="SHA256 changed"):
        getattr(adapter, compiler)(source + b"\n", "fixture.py", "5.22.1")


@pytest.mark.parametrize("source,constant,compiler", [
    (EP + b"\nextra = all_to_all_single_autograd\n", "EP_SOURCE_SHA256", "_compile_expert_parallel_source"),
    (EP.replace(b"import all_to_all_single_autograd", b"import all_to_all_single_autograd as other"), "EP_SOURCE_SHA256", "_compile_expert_parallel_source"),
    (CHECKPOINT + b"\nextra = HuggingFaceStorageWriter\n", "CHECKPOINT_SOURCE_SHA256", "_compile_checkpoint_source"),
    (CHECKPOINT.replace(b"if reference is not None:", b"if reference:"), "CHECKPOINT_SOURCE_SHA256", "_compile_checkpoint_source"),
    (CHECKPOINT.replace(b'not is_torch_greater_or_equal("2.9")', b'not is_torch_greater_or_equal("2.8")'), "CHECKPOINT_SOURCE_SHA256", "_compile_checkpoint_source"),
    (CHECKPOINT.replace(b"if _check_distributed_checkpointing_available():", b"if True:"), "CHECKPOINT_SOURCE_SHA256", "_compile_checkpoint_source"),
])
def test_ast_drift_rejected_even_after_fixture_digest_rebinding(monkeypatch, source, constant, compiler):
    monkeypatch.setattr(adapter, constant, hashlib.sha256(source).hexdigest())
    with pytest.raises(adapter.UnsupportedDistributedImport, match="changed|consumers"):
        getattr(adapter, compiler)(source, "fixture.py", "5.22.1")


@pytest.mark.parametrize("target,filename,source", [("EP_MODULE", "expert_parallel.py", EP), ("CHECKPOINT_MODULE", "checkpoint.py", CHECKPOINT)])
def test_owned_finder_loader_routes_new_targets(boundary, active_acl, tmp_path, target, filename, source):
    path = tmp_path / filename
    path.write_bytes(source)
    spec = bootstrap._ArmOnFirstImport().find_spec(getattr(adapter, target), [str(tmp_path)])
    assert spec.loader.get_source(getattr(adapter, target)).encode() == source
    module = importlib.util.module_from_spec(spec)
    module.available = True
    spec.loader.exec_module(module)


@pytest.mark.parametrize("target", ["EP_MODULE", "CHECKPOINT_MODULE"])
@pytest.mark.parametrize("installed,backend,platform", [(False, "acl", "acl"), (True, "cuda", "cuda"), (True, "acl", "cuda"), (True, "cuda", "acl")])
def test_cuda_and_inactive_paths_remain_unintercepted(monkeypatch, target, installed, backend, platform):
    monkeypatch.setattr(bootstrap, "_installed", installed)
    monkeypatch.setenv("JT_BACKEND", backend)
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", platform)
    monkeypatch.setattr(adapter, "find_spec", lambda *args: pytest.fail("must not intercept"))
    assert bootstrap._ArmOnFirstImport().find_spec(getattr(adapter, target), []) is None
