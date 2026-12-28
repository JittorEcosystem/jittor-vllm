"""Contract tests for shared guards, non-PDL short-circuiting, and atomic arming."""
import importlib
import sys
from types import SimpleNamespace

import jittor as jt
import pytest

from jittor_vllm import (
    _guards,
    bootstrap,
    dspark_markov,
    dsv4_topk_launch,
    kda_metadata_launch,
    qkv_rmsnorm_launch,
)


def test_native_cuda_requires_enabled_cuda_build(monkeypatch):
    def set_cap(enabled, backend):
        cap = SimpleNamespace(enabled=enabled, evidence={"build_backend": backend})
        monkeypatch.setattr(
            jt, "capability", SimpleNamespace(accelerator=lambda name: cap), raising=False
        )

    set_cap(True, "cuda")
    assert _guards.native_cuda() is True
    set_cap(True, "rocm")
    assert _guards.native_cuda() is False
    set_cap(True, "acl")
    assert _guards.native_cuda() is False
    set_cap(False, "cuda")
    assert _guards.native_cuda() is False


def test_module_level_jt_replacement_is_respected_by_native_cuda_wrapper(monkeypatch):
    fake_jt = SimpleNamespace(
        capability=SimpleNamespace(
            accelerator=lambda name: SimpleNamespace(
                enabled=True, evidence={"build_backend": "cuda"}
            )
        )
    )
    monkeypatch.setattr(dspark_markov, "jt", fake_jt)
    assert dspark_markov._native_cuda() is True

    fake_jt_rocm = SimpleNamespace(
        capability=SimpleNamespace(
            accelerator=lambda name: SimpleNamespace(
                enabled=True, evidence={"build_backend": "rocm"}
            )
        )
    )
    monkeypatch.setattr(dspark_markov, "jt", fake_jt_rocm)
    assert dspark_markov._native_cuda() is False


def test_partially_overlaps_handles_disjoint_exact_alias_partial_and_empty():
    class Buf:
        def __init__(self, ptr, count, elem=4):
            self._ptr, self._count, self._elem = ptr, count, elem

        def data_ptr(self):
            return self._ptr

        def numel(self):
            return self._count

        def element_size(self):
            return self._elem

    a = Buf(1000, 8)
    assert _guards.partially_overlaps(a, Buf(1000, 8)) is False
    assert _guards.partially_overlaps(a, Buf(1032, 8)) is False
    assert _guards.partially_overlaps(a, Buf(1004, 8)) is True
    assert _guards.partially_overlaps(a, Buf(996, 8)) is True
    assert _guards.partially_overlaps(a, Buf(1004, 0)) is False


def test_non_pdl_contract_short_circuits_before_accessing_missing_tl():
    bad_dsv4 = SimpleNamespace(_dsv4_topk_kernel=SimpleNamespace(signature=None, fn=None))
    with pytest.raises(RuntimeError, match="source/signature changed"):
        dsv4_topk_launch.patch_dsv4_launch(bad_dsv4)

    bad_qkv = SimpleNamespace(_fused_q_kv_rmsnorm_kernel=SimpleNamespace(signature=None, fn=None))
    with pytest.raises(RuntimeError, match="source/signature changed"):
        qkv_rmsnorm_launch.patch_qkv_rmsnorm_launch(bad_qkv)

    bad_gather = SimpleNamespace(_gather_initial_states_kernel=SimpleNamespace(signature=None, fn=None))
    with pytest.raises(RuntimeError, match="source/signature changed"):
        kda_metadata_launch.patch_gather_initial_states_launch(bad_gather)


def test_non_pdl_wrapper_classes_are_distinct_per_module():
    assert dsv4_topk_launch._KernelLaunch is not qkv_rmsnorm_launch._KernelLaunch
    assert dsv4_topk_launch._KernelLaunch is not kda_metadata_launch._KernelLaunch
    assert qkv_rmsnorm_launch._KernelLaunch is not kda_metadata_launch._KernelLaunch
    foreign = dsv4_topk_launch._KernelLaunch(
        SimpleNamespace(signature=None, fn=None),
        SimpleNamespace(is_arch_support_pdl=lambda: False),
        (),
    )
    qkv_mod = SimpleNamespace(_fused_q_kv_rmsnorm_kernel=foreign)
    with pytest.raises(RuntimeError, match="source/signature changed"):
        qkv_rmsnorm_launch.patch_qkv_rmsnorm_launch(qkv_mod)


def test_non_pdl_launch_skips_signature_when_pdl_not_false_and_respects_module_jt(monkeypatch):
    class NoSigKernel:
        def __init__(self):
            self.calls = []

        @property
        def signature(self):
            raise AssertionError("signature must not be accessed when launch_pdl != False")

        def __getitem__(self, grid):
            return lambda *a, **kw: self.calls.append((grid, a, kw)) or "ok"

    k = NoSigKernel()
    wrapped = dsv4_topk_launch._KernelLaunch(
        k, SimpleNamespace(is_arch_support_pdl=lambda: False), (),
    )
    assert wrapped[(1,)](1, launch_pdl=True) == "ok"
    assert k.calls == [((1,), (1,), {"launch_pdl": True})]

    class LocalVar:
        is_cuda = True

    monkeypatch.setattr(
        dsv4_topk_launch,
        "jt",
        SimpleNamespace(
            Var=LocalVar,
            capability=SimpleNamespace(
                accelerator=lambda name: SimpleNamespace(
                    enabled=True, evidence={"build_backend": "cuda"}
                )
            ),
        ),
    )
    assert dsv4_topk_launch._native_cuda() is True


def test_bootstrap_patch_registry_atomic_on_import_or_patches_failure(monkeypatch):
    assert len(bootstrap._PATCH_MODULES) == len(set(bootstrap._PATCH_MODULES))
    orig_meta_path = list(sys.meta_path)
    orig_installed = bootstrap._installed
    orig_import = importlib.import_module
    recorded = []

    def fail_late(name, package=None):
        if name == ".qwen35":
            raise ImportError("simulated provider import failure")
        return orig_import(name, package)

    def missing_patches(name, package=None):
        if name == ".qwen35":
            return SimpleNamespace()
        return orig_import(name, package)

    for hook, exc_type in ((fail_late, ImportError), (missing_patches, AttributeError)):
        try:
            bootstrap._installed = False
            sys.meta_path[:] = [
                f for f in sys.meta_path if not isinstance(f, bootstrap._ArmOnFirstImport)
            ]
            monkeypatch.delenv("JITTOR_TRITON_GUARD_ENABLE", raising=False)
            monkeypatch.setattr(importlib, "import_module", hook)
            with pytest.raises(exc_type):
                bootstrap.arm(register_callback=lambda p, fn: recorded.append((p, fn)))
            assert recorded == []
            assert not any(isinstance(f, bootstrap._ArmOnFirstImport) for f in sys.meta_path)
            assert "JITTOR_TRITON_GUARD_ENABLE" not in bootstrap.os.environ
        finally:
            sys.meta_path[:] = orig_meta_path
            bootstrap._installed = orig_installed
