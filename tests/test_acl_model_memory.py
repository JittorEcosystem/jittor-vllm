"""Host contracts with fake SDK/Core counters, not accelerator execution."""
import hashlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from jittor.compat.transaction import InstallTransaction, TransactionConflict
from jittor_vllm import acl_model_memory as memory, bootstrap


@pytest.fixture
def source_module(tmp_path, monkeypatch):
    source = "class MemorySnapshot:\n    def measure(self):\n        self.original_called = True\n"
    path = tmp_path / "mem_utils.py"
    path.write_text(source)
    module = ModuleType(memory.TARGET_MODULE)
    module.__file__ = str(path)
    module.time = SimpleNamespace(time=lambda: 42.25)
    exec(compile(source, str(path), "exec", dont_inherit=True), vars(module))
    monkeypatch.setattr(memory, "MEM_UTILS_SOURCE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setenv("JT_BACKEND", "acl")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "acl")
    return module


@pytest.fixture
def native(monkeypatch):
    events = []
    state = dict(index=3, fallback=0, allocated=40, reserved=128, peak=96)
    core = SimpleNamespace(current_device=lambda: state["index"],
                           backend_fallback_count=lambda: state["fallback"])
    for api, name in (("device_memory_used", "allocated"),
                      ("device_memory_reserved", "reserved"),
                      ("device_memory_peak", "peak")):
        def read(index, name=name):
            events.append((name, index))
            return state[name]
        setattr(core, api, read)
    jt = ModuleType("jittor")
    jt.core = core
    jt.flags = SimpleNamespace(use_sfrl_allocator=1)
    monkeypatch.setitem(sys.modules, "jittor", jt)
    platform = ModuleType("jittor_vllm.acl_platform")
    def current_memory(device):
        events.append(("SDK", device))
        if device != "cuda:3":
            raise ValueError("wrong admitted current device")
        return 100, 1000
    platform._current_memory = current_memory
    monkeypatch.setitem(sys.modules, "jittor_vllm.acl_platform", platform)
    return SimpleNamespace(state=state, jt=jt, platform=platform, events=events)


def install(module):
    tx = InstallTransaction("ACL MemorySnapshot host contract")
    tx.acquire()
    try:
        assert memory.patch_memory_snapshot(module)
    finally:
        tx.release()
    return tx


def test_uses_real_device_counter_interfaces_without_generic_memory_calls(source_module, native):
    tx = install(source_module)
    try:
        snapshot = source_module.MemorySnapshot()
        snapshot.device_ = "cuda:3"
        snapshot.measure()
        assert vars(snapshot) == dict(device_="cuda:3", torch_peak=96, torch_allocated=40,
            free_memory=100, total_memory=1000, cuda_memory=900, torch_memory=128,
            non_torch_memory=772, timestamp=42.25)
        assert native.events == [("SDK", "cuda:3"), ("allocated", 3), ("reserved", 3), ("peak", 3)]
        assert not memory.patch_memory_snapshot(source_module)
    finally:
        tx.rollback()
    assert not hasattr(source_module.MemorySnapshot, memory._MARKER)
    original = source_module.MemorySnapshot()
    original.measure()
    assert original.original_called is True


@pytest.mark.parametrize("fault", ["sdk", "wrong_device", "pool_disabled", "missing_counter",
    "negative", "non_integer", "boolean", "peak_below_current", "reserved_below_current",
    "fallback_before", "fallback_during", "device_drift", "bad_driver", "clock"])
def test_failure_never_commits_partial_snapshot(source_module, native, monkeypatch, fault):
    tx = install(source_module)
    try:
        snapshot = source_module.MemorySnapshot()
        snapshot.device_ = "cuda:3"
        snapshot.free_memory = 777
        before = vars(snapshot).copy()
        def error(*args):
            raise RuntimeError("injected failure")
        if fault == "sdk":
            native.platform._current_memory = error
        elif fault == "wrong_device":
            snapshot.device_ = "cuda:6"
            before = vars(snapshot).copy()
        elif fault == "pool_disabled":
            native.jt.flags.use_sfrl_allocator = 0
        elif fault == "missing_counter":
            del native.jt.core.device_memory_peak
        elif fault in ("negative", "non_integer", "boolean"):
            native.state["allocated"] = {"negative": -1, "non_integer": 3.5, "boolean": True}[fault]
        elif fault == "peak_below_current":
            native.state["peak"] = 20
        elif fault == "reserved_below_current":
            native.state["reserved"] = 20
        elif fault == "fallback_before":
            native.state["fallback"] = 1
        elif fault in ("fallback_during", "device_drift"):
            def peak(index):
                native.state["fallback" if fault == "fallback_during" else "index"] = 1
                return 96
            native.jt.core.device_memory_peak = peak
        elif fault == "bad_driver":
            native.platform._current_memory = lambda device: (1001, 1000)
        elif fault == "clock":
            source_module.time.time = error
        with pytest.raises((RuntimeError, AttributeError, ValueError)):
            snapshot.measure()
        assert vars(snapshot) == before
    finally:
        tx.rollback()


@pytest.mark.parametrize("fault", ["payload", "module", "class", "callable", "defaults", "code"])
def test_source_or_loaded_method_drift_is_rejected_without_mutation(source_module, fault):
    cls = source_module.MemorySnapshot
    original = cls.measure
    if fault == "payload":
        Path(source_module.__file__).write_text("# changed\n" + Path(source_module.__file__).read_text())
    elif fault == "module":
        source_module.__name__ = "vllm.other"
    elif fault == "class":
        cls.__module__ = "foreign"
    elif fault == "callable":
        cls.measure = lambda self: None
    elif fault == "defaults":
        original.__defaults__ = (None,)
    elif fault == "code":
        original.__code__ = original.__code__.replace(co_consts=(None, False))
    before = vars(cls).copy()
    with pytest.raises(RuntimeError, match="identity changed|source SHA changed|method code changed"):
        memory.patch_memory_snapshot(source_module)
    assert vars(cls) == before


def test_foreign_replacement_is_preserved_on_rollback(source_module, native):
    tx = install(source_module)
    replacement = lambda self: None
    source_module.MemorySnapshot.measure = replacement
    with pytest.raises(RuntimeError, match="replaced externally"):
        memory.patch_memory_snapshot(source_module)
    with pytest.raises(TransactionConflict):
        tx.rollback()
    assert source_module.MemorySnapshot.measure is replacement


def test_cuda_and_partial_acl_selection_leave_original_untouched(source_module, monkeypatch):
    original = source_module.MemorySnapshot.measure
    for env in (("cuda", "acl"), ("acl", "cuda"), ("cuda", "cuda")):
        monkeypatch.setenv("JT_BACKEND", env[0])
        monkeypatch.setenv("JITTOR_VLLM_PLATFORM", env[1])
        assert memory.patch_memory_snapshot(source_module) is False
        assert source_module.MemorySnapshot.measure is original


@pytest.mark.parametrize("backend,platform,registered", [("cuda", "cuda", False), ("cuda", "acl", False), ("acl", "acl", True)])
def test_callback_is_registered_only_for_explicit_acl(monkeypatch, backend, platform, registered):
    monkeypatch.setenv("JT_BACKEND", backend)
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", platform)
    tx = InstallTransaction("ACL callback registration")
    callbacks = {}
    try:
        bootstrap.arm(transaction=tx, register_callback=lambda path, fn: callbacks.setdefault(path, fn))
        assert (memory.TARGET_MODULE in callbacks) is registered
    finally:
        tx.rollback()


@pytest.mark.parametrize('user', [0, 1])
def test_masked_user_ordinal_indexes_pool_counters(source_module, native, user):
    # Controlled SDK metadata only; this checks that pool indexing never uses
    # an unrelated physical device number or a hardcoded ordinal.
    native.state['index'] = user
    native.platform._current_memory = lambda device: (100, 1000) if device == 'cuda:%d' % user else (_ for _ in ()).throw(ValueError('wrong user'))
    tx = install(source_module)
    try:
        snapshot = source_module.MemorySnapshot()
        snapshot.device_ = 'cuda:%d' % user
        snapshot.measure()
        assert native.events == [('allocated', user), ('reserved', user), ('peak', user)]
        assert snapshot.torch_allocated == 40 and snapshot.torch_memory == 128
    finally:
        tx.rollback()


def test_model_admission_stays_blocked_after_snapshot_preparation():
    from jittor_vllm.acl_scope import reject_model_benchmark
    with pytest.raises(RuntimeError, match='ACL_MODEL_BLOCKED_IN_STOCK_FRAMEWORK') as error:
        reject_model_benchmark()
    for text in ('ACL_PRIVATE_GENERATOR_UNAVAILABLE', 'ACL_WRITABLE_HOST_VIEW_NATIVE_UNVERIFIED',
                 'ACL_MODEL_MEMORY_SNAPSHOT_DEVICE_UNVERIFIED'):
        assert text in str(error.value)
