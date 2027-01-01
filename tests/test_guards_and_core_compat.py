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


def test_strided_byte_span_and_check_disjoint_outputs():
    class Buf:
        def __init__(self, ptr, shape, strides=None, elem=2):
            self._ptr, self.shape, self._strides, self._elem = ptr, shape, strides, elem

        def data_ptr(self):
            return self._ptr

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def element_size(self):
            return self._elem

        def stride(self):
            if self._strides is None:
                raise AssertionError("stride should not be called")
            return self._strides

    empty = Buf(9999, (0, 4), (4, 1))
    assert _guards.strided_byte_span(empty) == (0, 0)

    # Non-contiguous strided view: shape (2, 3), strides (10, 1), elem=2 -> span 1 + 10 + 2 = 13 -> 26 bytes
    s_view = Buf(1000, (2, 3), (10, 1), elem=2)
    assert _guards.strided_byte_span(s_view) == (1000, 1026)

    # Disjoint outputs and inputs pass
    out1 = Buf(1026, (2, 3), (3, 1), elem=2)
    out2 = Buf(1040, (2, 3), (3, 1), elem=2)
    _guards.check_disjoint_outputs((out1, out2), (s_view, empty), "overlap", strided=True)

    # Output overlapping input raises
    bad_out = Buf(1020, (2, 3), (3, 1), elem=2)
    with pytest.raises(ValueError, match="overlap"):
        _guards.check_disjoint_outputs((bad_out,), (s_view,), "overlap", strided=True)

    # Output overlapping another output raises
    with pytest.raises(ValueError, match="overlap"):
        _guards.check_disjoint_outputs((out1, out1), (empty,), "overlap", strided=False)

    # Short-circuit: once first input overlaps output, later inputs are never inspected
    class BoomBuf:
        def numel(self):
            raise AssertionError("should have short-circuited before inspecting later input")

    with pytest.raises(ValueError, match="overlap"):
        _guards.check_disjoint_outputs((bad_out,), (s_view, BoomBuf()), "overlap", strided=True)

    # require_source_contract honors custom inspect_module override
    def sample_fn(tensor):
        return tensor

    src_text = "def sample_fn(tensor): return tensor\n"
    import hashlib
    sha = hashlib.sha256(src_text.encode()).hexdigest()
    fake_inspect = SimpleNamespace(
        signature=lambda fn: SimpleNamespace(parameters={"tensor": None}),
        getsource=lambda fn: src_text,
    )
    _guards.require_source_contract(
        sample_fn, ("tensor",), sha, "demo", inspect_module=fake_inspect
    )


def test_require_native_cuda_tensors_align16_and_register_library_fragment():
    from jittor.compat.transaction import TransactionConflict

    class FakeVar:
        def __init__(self, cuda=True, device="cuda:0", contig=True, offset=0):
            self.is_cuda = cuda
            self.device = device
            self._contig = contig
            self._offset = offset
            self.cloned = False

        def is_contiguous(self):
            return self._contig

        def storage_offset(self):
            return self._offset

        def clone(self):
            c = FakeVar(self.is_cuda, self.device, True, 0)
            c.cloned = True
            return c

    fake_jt = SimpleNamespace(
        Var=FakeVar,
        capability=SimpleNamespace(
            accelerator=lambda name: SimpleNamespace(
                enabled=True, evidence={"build_backend": "cuda"}
            )
        ),
    )
    a, b = FakeVar(), FakeVar()
    _guards.require_native_cuda_tensors(
        (a, b), "need cuda", "same dev", jittor_module=fake_jt,
    )
    with pytest.raises(NotImplementedError, match="need cuda"):
        _guards.require_native_cuda_tensors(
            (a, FakeVar(cuda=False)), "need cuda", "same dev", jittor_module=fake_jt,
        )
    with pytest.raises(ValueError, match="same dev"):
        _guards.require_native_cuda_tensors(
            (a, FakeVar(device="cuda:1")), "need cuda", "same dev", jittor_module=fake_jt,
        )

    aligned = FakeVar(contig=True, offset=8)
    assert _guards.align16_bf16(aligned, fake_jt) is aligned
    unaligned = FakeVar(contig=True, offset=1)
    assert _guards.align16_bf16(unaligned, fake_jt).cloned is True
    noncontig = FakeVar(contig=False, offset=0)
    assert _guards.align16_bf16(noncontig, fake_jt).cloned is True

    # Transactional fragment registration
    ops_table = {}
    defined = []

    class FakeFragment:
        def __init__(self, owned=True):
            self._transactional_registry = owned

        def define(self, schema):
            defined.append(schema)

        def impl(self, name, fn):
            ops_table[name] = fn

    fake_torch = SimpleNamespace(
        ops=SimpleNamespace(_namespaces={"_demo": SimpleNamespace(_ops=ops_table)}),
        library=SimpleNamespace(Library=lambda ns, mode: FakeFragment(owned=True)),
    )
    fn = lambda: None
    assert _guards.register_library_fragment(
        fake_torch, "_demo", (("op1", "op1() -> ()", fn),),
        conflict_message="conflict", owner_message="owner",
    ) == ("op1",)
    assert ops_table["op1"] is fn and defined == ["op1() -> ()"]
    with pytest.raises(TransactionConflict, match="conflict"):
        _guards.register_library_fragment(
            fake_torch, "_demo", (("op1", "op1() -> ()", fn),),
            conflict_message="conflict", owner_message="owner",
        )
    unowned_torch = SimpleNamespace(
        ops=SimpleNamespace(_namespaces={}),
        library=SimpleNamespace(Library=lambda ns, mode: FakeFragment(owned=False)),
    )
    with pytest.raises(RuntimeError, match="owner"):
        _guards.register_library_fragment(
            unowned_torch, "_demo", (("op2", "op2() -> ()", fn),),
            conflict_message="conflict", owner_message="owner",
        )


def test_source_sha256_helper():
    import hashlib

    src = "def dummy(a): return a\n"
    fake_inspect = SimpleNamespace(getsource=lambda obj: src)
    assert _guards.source_sha256(object(), inspect_module=fake_inspect) == hashlib.sha256(
        src.encode()
    ).hexdigest()


def test_host_numpy_moves_device_and_grad_tensors_without_extra_cpu_on_host():
    import numpy as np

    events = []

    class FakeTensor:
        def __init__(self, arr, *, is_cuda=False, dev_type="cpu", requires_grad=False):
            self._arr = np.asarray(arr)
            self.is_cuda = is_cuda
            self.device = SimpleNamespace(type=dev_type)
            self.requires_grad = requires_grad

        def detach(self):
            events.append(("detach", self.device.type))
            return FakeTensor(
                self._arr,
                is_cuda=self.is_cuda,
                dev_type=self.device.type,
                requires_grad=False,
            )

        def cpu(self):
            events.append(("cpu", self.device.type))
            return FakeTensor(
                self._arr,
                is_cuda=False,
                dev_type="cpu",
                requires_grad=self.requires_grad,
            )

        def numpy(self):
            if self.is_cuda or self.device.type != "cpu":
                raise TypeError(f"can't convert {self.device.type} tensor to numpy")
            if self.requires_grad:
                raise RuntimeError("Can't call numpy() on Tensor that requires grad")
            events.append(("numpy", self.device.type))
            return self._arr

    assert _guards.host_numpy(None) is None
    raw = np.array([1, 2], dtype=np.int32)
    assert _guards.host_numpy(raw) is raw

    host = FakeTensor([3, 4])
    np.testing.assert_array_equal(_guards.host_numpy(host), [3, 4])
    assert events == [("numpy", "cpu")]

    events.clear()
    host_grad = FakeTensor([5, 6], requires_grad=True)
    np.testing.assert_array_equal(_guards.host_numpy(host_grad), [5, 6])
    assert events == [("detach", "cpu"), ("numpy", "cpu")]

    events.clear()
    cuda_t = FakeTensor([7, 8], is_cuda=True, dev_type="cuda", requires_grad=True)
    np.testing.assert_array_equal(_guards.host_numpy(cuda_t), [7, 8])
    assert events == [("detach", "cuda"), ("cpu", "cuda"), ("numpy", "cpu")]

    events.clear()
    npu_t = FakeTensor([9, 10], is_cuda=False, dev_type="npu")
    np.testing.assert_array_equal(_guards.host_numpy(npu_t), [9, 10])
    assert events == [("detach", "npu"), ("cpu", "npu"), ("numpy", "cpu")]


def test_cpu_storage_ndarray_supports_ndarray_and_tensor_data_views():
    import numpy as np
    from jittor_vllm.buffers import _cpu_storage_ndarray

    arr_old = np.zeros(4, dtype=np.int32)
    legacy = SimpleNamespace(data=arr_old)
    view_old = _cpu_storage_ndarray(legacy)
    assert view_old is arr_old
    view_old[:2] = [11, 22]
    assert arr_old.tolist() == [11, 22, 0, 0]

    arr_new = np.zeros(4, dtype=np.int32)

    class TensorDataView:
        def __init__(self, buf, requires_grad=False):
            self._buf = buf
            self.requires_grad = requires_grad

        @property
        def data(self):
            return TensorDataView(self._buf, requires_grad=False)

        def detach(self):
            return TensorDataView(self._buf, requires_grad=False)

        def numpy(self):
            if self.requires_grad:
                raise RuntimeError("Can't call numpy() on Tensor that requires grad")
            return self._buf

    strict_tensor = TensorDataView(arr_new, requires_grad=True)
    view_new = _cpu_storage_ndarray(strict_tensor)
    assert view_new is arr_new
    view_new[1:3] = [33, 44]
    assert arr_new.tolist() == [0, 33, 44, 0]


def test_custom_ops_registers_scaled_fp4_quant_out_overload():
    from jittor.compat import transaction as tx
    from jittor_vllm import custom_ops
    import uuid

    assert "scaled_fp4_quant.out" in custom_ops._UNSUPPORTED_COMPUTE_OPS
    reject = custom_ops._unsupported_compute("scaled_fp4_quant.out")
    with pytest.raises(NotImplementedError, match="scaled_fp4_quant\\.out"):
        reject()

    class Packet:
        def __init__(self):
            self._overloads = {}

    class Dispatcher:
        def __init__(self):
            self._namespaces = {}

        def __getattr__(self, name):
            return self._namespaces.setdefault(name, SimpleNamespace(_ops={}))

    dispatcher = Dispatcher()

    defined_schemas = []

    class Library:
        def __init__(self, namespace, kind):
            self.namespace = getattr(dispatcher, namespace)

        def define(self, schema):
            defined_schemas.append(schema)
            full = schema.split("(")[0]
            base, _, ov = full.partition(".")
            pkt = self.namespace._ops.setdefault(base, Packet())
            pkt._overloads[ov or "default"] = None

        def impl(self, name, fn):
            base, _, ov = name.partition(".")
            self.namespace._ops[base]._overloads[ov or "default"] = fn

    target = SimpleNamespace(ops=dispatcher, library=SimpleNamespace(Library=Library))
    hook_name = "custom-ops-overload-" + uuid.uuid4().hex
    with tx.runtime_hook(hook_name):
        registered = custom_ops.register(target)
        assert "scaled_fp4_quant" in registered
        assert "scaled_fp4_quant.out" in registered
        pkt = dispatcher._namespaces["_C"]._ops["scaled_fp4_quant"]
        assert set(pkt._overloads) == {"default", "out"}
        with pytest.raises(NotImplementedError, match="scaled_fp4_quant\\.out"):
            pkt._overloads["out"]()
    try:
        # Hook-less repeat call must recognize overload presence without redefining.
        define_calls_before = len(defined_schemas)
        again = custom_ops.register(target)
        assert again == registered
        assert len(defined_schemas) == define_calls_before
    finally:
        tx.release_runtime_hooks(hook_name)
    assert dispatcher._namespaces == {}
