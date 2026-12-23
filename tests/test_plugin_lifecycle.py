"""Exercise real discovery/finders/ledgers with controlled external modules."""
import builtins
import importlib
import os
import sys
import types

import pytest

from _support.child_process import run_python_child
from jittor.compat import module_patcher as patcher
from jittor.compat import transaction
from jittor_vllm import bootstrap, register
from jittor_vllm import backend, cache_ops, cuda_utils_ops, custom_ops, flash_attn, layers, moe_ops


class EntryPoint:
    group = "jittor.module_patches"
    value = "jittor_vllm:register"

    def __init__(self, name, loader):
        self.name, self.loader = name, loader

    def load(self):
        return self.loader()


def test_adapter_does_not_register_framework_reshape():
    from jittor_vllm import aten_ops

    definitions = []
    implementations = {}

    class Fragment:
        def define(self, schema):
            definitions.append(schema.split("(", 1)[0])

        def impl(self, name, impl):
            implementations[name] = impl

    def library(namespace, kind):
        assert (namespace, kind) == ("aten", "FRAGMENT")
        return Fragment()

    frontend = types.SimpleNamespace(library=types.SimpleNamespace(Library=library))
    registered = aten_ops.register(frontend)
    assert tuple(definitions) == registered == tuple(implementations)
    assert {"reshape", "reshape.default"}.isdisjoint(registered)
    for name in ("_scaled_dot_product_flash_attention",
                 "_scaled_dot_product_efficient_attention"):
        with pytest.raises(NotImplementedError, match=name):
            implementations[name]()


def test_cumem_is_not_published_as_an_empty_extension():
    assert "vllm.cumem_allocator" not in bootstrap._EXTENSION_MODULES


def test_cumem_rejects_native_extension_fallback_with_named_missing_module(monkeypatch):
    # This is a capability rejection, not a replacement allocator or init.
    monkeypatch.setattr(bootstrap, "install", lambda: False)
    finder = bootstrap._ArmOnFirstImport()
    with pytest.raises(ModuleNotFoundError) as caught:
        finder.find_spec("vllm.cumem_allocator", [])
    assert caught.value.name == "vllm.cumem_allocator"
    assert "Jittor backend" in str(caught.value)
    assert "vllm.cumem_allocator" not in sys.modules


@pytest.fixture(autouse=True)
def isolated_hooks(monkeypatch):
    # This module uses controlled vLLM source doubles, not an installed engine.
    # Individual rejection cases override the metadata seam below.
    monkeypatch.setattr(bootstrap.metadata, "version", lambda name: "0.29.0")
    original_meta = list(sys.meta_path)
    registry = {key: list(value) for key, value in patcher._REGISTRY.items()}
    loaded = set(patcher._ENTRY_POINTS_LOADED)
    original_finder = patcher._FINDER
    original_installed = bootstrap._installed
    # Release before stripping, not only after. An earlier file in the same
    # process may have left these owners' hooks installed, and a hook's
    # rollback expects to find the module it published: deleting the module
    # first and releasing at teardown made every one of them report "runtime
    # hook lost module". Releasing here restores what they replaced, which is
    # the clean slate this fixture strips down to anyway, and leaves teardown
    # releasing only what the test itself installed.
    try:
        transaction.release_runtime_hooks("vllm.activation")
        transaction.release_runtime_hooks("vllm.flash_attention")
    except transaction.TransactionConflict as error:
        # Another file replaced the permissive finder these hooks published
        # and left it replaced; `release_runtime_hooks` has already forgotten
        # the hooks, and this fixture replaces `sys.meta_path` wholesale below,
        # so there is nothing of theirs left to restore. Any other conflict is
        # a real rollback failure and stays fatal.
        if "permissive finder moved or replaced externally" not in str(error):
            raise
    existing = {k: v for k, v in sys.modules.items() if k == "vllm" or k.startswith("vllm.")}
    for key in existing:
        del sys.modules[key]
    bootstrap._installed = False
    patcher._REGISTRY.clear()
    patcher._ENTRY_POINTS_LOADED.clear()
    try:
        yield
    finally:
        patcher.release_module_patch_hooks()
        transaction.release_runtime_hooks("vllm.activation")
        transaction.release_runtime_hooks("vllm.flash_attention")
        sys.meta_path[:] = original_meta
        patcher._REGISTRY.clear()
        patcher._REGISTRY.update(registry)
        patcher._ENTRY_POINTS_LOADED.clear()
        patcher._ENTRY_POINTS_LOADED.update(loaded)
        patcher._FINDER = original_finder
        bootstrap._installed = original_installed
        for key in list(sys.modules):
            if key == "vllm" or key.startswith("vllm."):
                del sys.modules[key]
        sys.modules.update(existing)


def test_importing_distribution_does_not_activate_backend():
    # `env=os.environ.copy()` used to leave the child importing whichever
    # jittor_vllm the environment resolved -- in a development checkout, an
    # editable install pointing at another tree. The child would still import
    # cleanly and the test would pass having proved nothing about this one.
    result = run_python_child(
        ["-c", "import sys; import jittor_vllm as jittor_vllm; "
               "assert not {'jittor', 'torch', 'vllm'} & sys.modules.keys()"],
        text=True)
    assert result.returncode == 0, result.stderr


def test_named_discovery_skips_other_plugins_and_missing_is_optional(monkeypatch):
    def poison():
        raise AssertionError("unselected adapter was imported")
    monkeypatch.setattr(patcher, "_entry_points", lambda group: [EntryPoint("unrelated", poison)])
    before = list(sys.meta_path)
    report = patcher.install_module_patches(expected_entry_points=("jittor_vllm",), entry_point_names=("jittor_vllm",))
    assert report.ok
    assert any(item.name == "jittor_vllm" and item.status == "unavailable" for item in report.results)
    assert "vllm" not in sys.modules
    assert not any(isinstance(f, bootstrap._ArmOnFirstImport) for f in sys.meta_path if f not in before)


def test_before_import_extensions_after_import_patch_and_rollback(tmp_path, monkeypatch):
    events = []
    torch = types.ModuleType("torch")
    torch.events = events
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(custom_ops, "register", lambda target: events.append("before"))
    monkeypatch.setattr(cache_ops, "register", lambda target: events.append("cache"))
    monkeypatch.setattr(moe_ops, "register", lambda target: events.append("moe"))
    monkeypatch.setattr(cuda_utils_ops, "register", lambda target: None)
    monkeypatch.setattr(flash_attn, "install", lambda: None)
    def after(module):
        assert module.body_finished
        events.append("after")
        transaction.set_attr(module, "patched", True)
    monkeypatch.setattr(backend, "PATCHES", {"vllm": after})
    monkeypatch.setattr(layers, "PATCHES", {})
    monkeypatch.setattr(flash_attn, "PATCHES", {})
    folder = tmp_path / "vllm"
    folder.mkdir()
    (folder / "__init__.py").write_text("import torch\nimport vllm._C\ntorch.events.append('body')\nbody_finished = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(patcher, "_entry_points", lambda group: [EntryPoint("jittor_vllm", lambda: register)])
    original_import = builtins.__import__
    tx = transaction.InstallTransaction("vllm entrypoint")
    tx.acquire()
    try:
        report = patcher.install_module_patches(transaction=tx, expected_entry_points=("jittor_vllm",))
        assert report.ok
        assert "vllm" not in sys.modules
        module = importlib.import_module("vllm")
        assert events == ["before", "cache", "moe", "body", "after"]
        assert module.patched
        assert builtins.__import__ is original_import
        tx.rollback()
        assert not hasattr(module, "patched")
        assert "vllm._C" not in sys.modules
        assert bootstrap._installed is False
    finally:
        tx.release()


def test_failed_preimport_install_restores_extensions(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    def fail(target):
        assert "vllm._C" in sys.modules
        raise ValueError("operator setup failed")
    monkeypatch.setattr(custom_ops, "register", fail)
    with pytest.raises(ValueError, match="operator setup failed"):
        bootstrap.install()
    assert not bootstrap._installed
    assert not set(bootstrap._EXTENSION_MODULES) & sys.modules.keys()


@pytest.mark.parametrize("version", ["0.28.0", "0.29.1", "0.29.0+unverified"])
def test_wrong_upstream_version_rejected_before_any_publication(monkeypatch, version):
    monkeypatch.setattr(bootstrap.metadata, "version", lambda name: version)
    torch = types.ModuleType("torch")
    calls = []
    torch.compat_report_torch_api_version = lambda value: calls.append(value)
    monkeypatch.setitem(sys.modules, "torch", torch)
    modules, finders = dict(sys.modules), list(sys.meta_path)
    with pytest.raises(RuntimeError, match=r"requires vllm==0\.29\.0; found"):
        bootstrap.install()
    assert calls == []
    assert not bootstrap._installed
    assert dict(sys.modules) == modules
    assert sys.meta_path == finders


def test_missing_upstream_metadata_rejected_before_any_publication(monkeypatch):
    def missing(name):
        assert name == "vllm"
        raise bootstrap.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(bootstrap.metadata, "version", missing)
    modules, finders = dict(sys.modules), list(sys.meta_path)
    with pytest.raises(RuntimeError, match=r"requires installed vllm==0\.29\.0 metadata"):
        bootstrap.install()
    assert not bootstrap._installed
    assert dict(sys.modules) == modules
    assert sys.meta_path == finders


def test_entrypoint_callback_contract_returns_none(monkeypatch):
    calls = []
    monkeypatch.setattr(bootstrap, "arm", lambda **kwargs: calls.append(kwargs))
    callback = object()
    tx = transaction.InstallTransaction("registrar contract")
    tx.acquire()
    try:
        assert register(callback) is None
    finally:
        tx.release()
    assert calls[0]["register_callback"] is callback


def test_arming_disables_the_triton_bounce_guard(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_TRITON_GUARD", raising=False)
    monkeypatch.setenv("JITTOR_TRITON_GUARD_ENABLE", "1")
    bootstrap.arm()
    assert os.environ["JITTOR_TRITON_GUARD_ENABLE"] == "0"


def test_the_triton_bounce_guard_can_be_kept(monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_TRITON_GUARD", "1")
    monkeypatch.setenv("JITTOR_TRITON_GUARD_ENABLE", "1")
    bootstrap.arm()
    assert os.environ["JITTOR_TRITON_GUARD_ENABLE"] == "1"
