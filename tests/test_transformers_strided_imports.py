"""Branch-preserving import contracts; no DTensor or placement substitute."""
import hashlib
import importlib.util
import sys
import types

import pytest

from jittor_vllm import bootstrap, transformers_imports as adapter
from test_transformers_imports import active_acl  # Explicit metadata-only fixture.


SOURCE = b'''def is_torch_distributed_available(): return True
if is_torch_distributed_available():
    from torch.distributed.tensor.placement_types import _StridedShard
    distributed_imported = True
class PackedColwiseParallel:
    def shard_param(self, module, param, mesh):
        meta = module._parameters.get(param)
        if meta is None:
            return
        shard_dim = meta.ndim - 2
        if meta.ndim == 1:
            placement = Shard(shard_dim)
        else:
            placement = _StridedShard(dim=shard_dim, split_factor=self.split_factor)
        return placement
    def transform_output_post_forward(self, module, output, mesh):
        if output is None or self.use_local_output:
            return output
        return DTensor.from_local(output, mesh, (_StridedShard(dim=-1, split_factor=self.split_factor),), run_check=False)
class PackedRowwiseParallel:
    def shard_param(self, module, param, mesh):
        meta = module._parameters.get(param)
        if meta is None:
            return
        placement = Replicate() if meta.ndim == 1 else _StridedShard(dim=-1, split_factor=self.split_factor)
        return placement
'''


@pytest.fixture
def boundary(monkeypatch):
    monkeypatch.setattr(adapter, "TP_SOURCE_SHA256", hashlib.sha256(SOURCE).hexdigest())
    placements = types.ModuleType("torch.distributed.tensor.placement_types")
    monkeypatch.setitem(sys.modules, placements.__name__, placements)
    return placements


def load():
    # Import/branch boundary values only; never arithmetic or real placements.
    namespace = {"Shard": lambda dim: ("plain", dim), "Replicate": lambda: "replicate",
                 "DTensor": types.SimpleNamespace(from_local=lambda *args, **kw: (args, kw))}
    exec(adapter._compile_tensor_parallel_source(SOURCE, "fixture.py", "5.22.1"), namespace)
    return namespace


def instance(namespace, cls):
    value = namespace[cls]()
    value.split_factor = 2
    value.use_local_output = False
    return value


def test_original_error_and_missing_api_preserved_in_all_three_consumers(boundary):
    with pytest.raises(ImportError, match="_StridedShard") as original:
        exec(compile(SOURCE, "fixture.py", "exec"), {})
    before = dict(vars(boundary))
    ns = load()
    col, row = instance(ns, "PackedColwiseParallel"), instance(ns, "PackedRowwiseParallel")
    module = types.SimpleNamespace(_parameters={"weight": types.SimpleNamespace(ndim=2)})
    for call in (lambda: col.shard_param(module, "weight", None),
                 lambda: row.shard_param(module, "weight", None),
                 lambda: col.transform_output_post_forward(None, object(), None)):
        with pytest.raises(ImportError) as error:
            call()
        assert str(error.value) == str(original.value)
    assert vars(boundary) == before
    assert "_StridedShard" not in ns


def test_early_returns_and_plain_branches_do_not_require_strided_api(boundary):
    ns = load()
    col, row = instance(ns, "PackedColwiseParallel"), instance(ns, "PackedRowwiseParallel")
    empty = types.SimpleNamespace(_parameters={})
    for value in (col, row):
        assert value.shard_param(empty, "absent", None) is None
    module = types.SimpleNamespace(_parameters={"bias": types.SimpleNamespace(ndim=1)})
    assert col.shard_param(module, "bias", None) == ("plain", -1)
    assert row.shard_param(module, "bias", None) == "replicate"
    assert col.transform_output_post_forward(None, None, None) is None
    marker = object()
    col.use_local_output = True
    assert col.transform_output_post_forward(None, marker, None) is marker


def test_real_provider_arguments_output_identity_and_failure_preserved(boundary):
    calls, placement = [], object()
    def provider(*, dim, split_factor):
        calls.append((dim, split_factor))
        return placement
    boundary._StridedShard = provider
    ns = load()
    col, row = instance(ns, "PackedColwiseParallel"), instance(ns, "PackedRowwiseParallel")
    module = types.SimpleNamespace(_parameters={"w": types.SimpleNamespace(ndim=3)})
    assert col.shard_param(module, "w", None) is placement
    assert row.shard_param(module, "w", None) is placement
    marker, mesh = object(), object()
    args, kwargs = col.transform_output_post_forward(None, marker, mesh)
    assert args == (marker, mesh, (placement,)) and kwargs == {"run_check": False}
    assert calls == [(1, 2), (-1, 2), (-1, 2)]
    def fail(**kwargs):
        raise RuntimeError("original placement rejected")
    boundary._StridedShard = fail
    with pytest.raises(RuntimeError, match="original placement rejected"):
        row.shard_param(module, "w", mesh)


@pytest.mark.parametrize("version", [None, "5.22.0", "5.22.1+local"])
def test_version_rejected(boundary, version):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="requires Transformers"):
        adapter._compile_tensor_parallel_source(SOURCE, "fixture.py", version)


def test_changed_sha_rejected(boundary):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="SHA256 changed"):
        adapter._compile_tensor_parallel_source(SOURCE + b"\n", "fixture.py", "5.22.1")


@pytest.mark.parametrize("changed", [
    SOURCE + b"\nadditional_consumer = _StridedShard\n",
    SOURCE.replace(b"import _StridedShard", b"import _StridedShard as fake"),
    SOURCE.replace(b"PackedRowwiseParallel", b"OtherRowwise"),
    SOURCE.replace(b"dim=shard_dim", b"dim=0"),
    SOURCE.replace(b"run_check=False", b"run_check=True"),
    SOURCE.replace(b"Replicate() if meta.ndim == 1", b"Replicate() if meta.ndim == 2"),
])
def test_consumer_drift_rejected_even_after_fixture_digest_update(monkeypatch, changed):
    monkeypatch.setattr(adapter, "TP_SOURCE_SHA256", hashlib.sha256(changed).hexdigest())
    with pytest.raises(adapter.UnsupportedDistributedImport, match="shape changed|consumers|branch changed"):
        adapter._compile_tensor_parallel_source(changed, "fixture.py", "5.22.1")


def test_owned_loader_routes_new_module_and_retains_original_source(boundary, active_acl, tmp_path):
    source = tmp_path / "tensor_parallel.py"
    source.write_bytes(SOURCE)
    spec = bootstrap._ArmOnFirstImport().find_spec(adapter.TP_MODULE, [str(tmp_path)])
    assert spec.loader.fullname == adapter.TP_MODULE
    assert spec.loader.get_source(adapter.TP_MODULE).encode() == SOURCE
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "PackedRowwiseParallel")


@pytest.mark.parametrize("installed,backend,platform", [
    (False, "acl", "acl"), (True, "cuda", "cuda"), (True, "acl", "cuda"), (True, "cuda", "acl"),
])
def test_cuda_and_inactive_paths_unchanged(monkeypatch, installed, backend, platform):
    monkeypatch.setattr(bootstrap, "_installed", installed)
    monkeypatch.setenv("JT_BACKEND", backend)
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", platform)
    monkeypatch.setattr(adapter, "find_spec", lambda *args: pytest.fail("must not intercept"))
    assert bootstrap._ArmOnFirstImport().find_spec(adapter.TP_MODULE, []) is None
