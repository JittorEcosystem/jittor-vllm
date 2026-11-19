"""ACL doctor metadata/control-flow tests, never native execution evidence.

The getter code is the exact pinned source. Native holder fields, SDK outputs
and arithmetic stage results are explicit test inputs; no NPU is initialized.
"""
import hashlib
import sys
import types
from types import SimpleNamespace as NS

import pytest

from _support.paths import compat_source
from jittor_vllm import acl_doctor, runtime
from test_acl_platform import platform, acl_env, fake_runtime  # noqa: F401


@pytest.fixture
def tensors(platform, acl_env, monkeypatch):
    torch = sys.modules["torch"]
    source = compat_source() / "torch/installers/tensor/method_api.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == acl_doctor.DEVICE_GETTER_SHA256
    compiled = compile(source.read_bytes(), str(source), "exec", dont_inherit=True)
    code = next(c for c in compiled.co_consts if isinstance(c, types.CodeType) and c.co_name == "_device")
    module = types.ModuleType(acl_doctor.DEVICE_GETTER_MODULE)
    module.__file__ = str(source)
    getter = types.FunctionType(code, vars(module), "_device")
    module._device = getter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    class Device:
        def __init__(self, kind, index=None):
            self.type, self.index = kind, index
        def __str__(self):
            return self.type if self.index is None else "%s:%d" % (self.type, self.index)
    module._owner = NS(device=Device, _DEVICE_CTX_STACK=[])
    events = []
    class Tensor(platform.jt.Var):
        device = property(getter)
        placement_backend = 2
        device_id = 0
        dtype = "float32"
        _location = "device"
        def sync(self):
            events.append(("sync", self))
        def location(self):
            return self._location
        def tolist(self):
            return [3.0, 5.0]
        def __mul__(self, other):
            assert other == 2
            events.append(("multiply_stage", self))
            class Stage:
                def __add__(step, number):
                    assert number == 1
                    events.append(("add_stage", self))
                    return result
            return Stage()
    result = Tensor()
    monkeypatch.setattr(torch, "Tensor", Tensor)
    monkeypatch.setattr(torch, "device", Device, raising=False)
    monkeypatch.setattr(torch, "float32", "float32", raising=False)
    monkeypatch.setattr(torch, "int32", "int32", raising=False)
    def factory(values, *, dtype, device):
        events.append(("factory", values, dtype, device))
        return Tensor()
    monkeypatch.setattr(torch, "tensor", factory, raising=False)
    monkeypatch.setattr(acl_doctor.metadata, "distribution", lambda name: NS(
        version="2.0.2", locate_file=lambda relative: source))
    monkeypatch.setattr(sys.modules["jittor.compat.torch"], "namespace_owner", lambda module: platform.jt, raising=False)
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", "3")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3")
    core = NS(current_device=lambda: 0, backend_device_count=lambda backend: 1,
              set_device=lambda index: events.append(("set_device", index)),
              backend_fallback_count=lambda: 0)
    monkeypatch.setattr(platform.jt, "core", core, raising=False)
    monkeypatch.setattr(platform.jt, "compiler", NS(has_acl=True, build_config=NS(backend="acl")), raising=False)
    monkeypatch.setattr(platform.jt, "capability", NS(accelerator=lambda backend: NS(
        enabled=True, evidence={"build_backend": "acl"})), raising=False)
    monkeypatch.setattr(platform, "_require_acl", lambda: 1)
    calls = []
    monkeypatch.setattr(platform, "_runtime", lambda: fake_runtime(calls=calls))
    return NS(jt=platform.jt, torch=torch, platform=platform, module=module, getter=getter,
              Tensor=Tensor, result=result, source=source, core=core, events=events, sdk_calls=calls)


def checked(fixture, tensor=None, user=0):
    return acl_doctor.checked_tensor(fixture.jt, fixture.torch,
                                    fixture.result if tensor is None else tensor, user_device=user)


def test_acl_uses_pinned_getter_and_real_mapping_composition(tensors):
    identity = checked(tensors)
    assert identity["device"] == "npu:0"
    assert identity["api_device"] == "cuda:0"
    assert [identity[k] for k in ("user_device", "logical_device", "physical_device")] == [0, 3, 3]
    assert identity["location"] == "device" and identity["placement_backend"] == 2
    assert identity["device_getter_sha256"] == acl_doctor.DEVICE_GETTER_SHA256
    assert tensors.sdk_calls == [("user_to_logical", 0), ("legacy_user_to_physical", 0),
                                 ("logical_to_user", 3), ("legacy_physical_to_user", 3)]


def test_another_user_and_physical_device_are_not_hardcoded(tensors, monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", "3,6")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,6")
    tensors.result.device_id = 1
    tensors.core.current_device = lambda: 1
    monkeypatch.setattr(tensors.platform, "_runtime", lambda: fake_runtime(user=1, logical=6, physical=6))
    identity = checked(tensors, user=1)
    assert identity["device"] == "npu:1" and identity["physical_device"] == 6


@pytest.mark.parametrize("location,backend,ordinal", [
    ("cpu", 2, 0), ("device", 0, 0), ("device", 1, 0),
    ("device", -1, 0), ("device", 2, 1),
])
def test_cpu_wrong_backend_and_ordinal_are_still_rejected(tensors, location, backend, ordinal):
    tensors.result._location = location
    tensors.result.placement_backend = backend
    tensors.result.device_id = ordinal
    with pytest.raises(RuntimeError, match="resident"):
        checked(tensors)


@pytest.mark.parametrize("bad", ["physical", "inverse", "sdk_error"])
def test_sdk_mismatch_and_error_never_become_label_pass(tensors, monkeypatch, bad):
    library = fake_runtime(physical=6 if bad == "physical" else 3, inverse_bad=bad == "inverse")
    if bad == "sdk_error":
        library.aclrtGetPhyDevIdByLogicDevId = lambda *args: 107001
    monkeypatch.setattr(tensors.platform, "_runtime", lambda: library)
    with pytest.raises(RuntimeError, match="mapping|failed"):
        checked(tensors)


def test_expected_user_must_match_sdk_current_user(tensors):
    with pytest.raises(RuntimeError, match="requested ordinal"):
        checked(tensors, user=1)


@pytest.mark.parametrize("user", [True, -1, "0"])
def test_user_ordinal_not_coerced(tensors, user):
    with pytest.raises(ValueError, match="user ordinal"):
        checked(tensors, user=user)


def test_frontend_ownership_mismatch_rejected(tensors, monkeypatch):
    monkeypatch.setattr(sys.modules["jittor.compat.torch"], "namespace_owner", lambda module: None)
    with pytest.raises(RuntimeError, match="owned"):
        checked(tensors)


def test_arbitrary_subclass_and_plain_object_cannot_spoof_metadata(tensors):
    class Subclass(tensors.Tensor):
        pass
    for obj in (Subclass(), NS(device="npu:0", placement_backend=2, device_id=0)):
        with pytest.raises(RuntimeError, match="exact frontend"):
            checked(tensors, obj)


@pytest.mark.parametrize("kind", ["constant", "property"])
def test_forged_device_attribute_source_rejected_before_sync(tensors, monkeypatch, kind):
    value = tensors.torch.device("npu", 0)
    monkeypatch.setattr(tensors.Tensor, "device", value if kind == "constant" else property(lambda self: value))
    with pytest.raises(RuntimeError, match="loaded compat getter"):
        checked(tensors)
    assert tensors.events == [] and tensors.sdk_calls == []


def test_same_module_path_but_replaced_getter_code_is_rejected(tensors, monkeypatch):
    code = compile("def _device(self): return 'npu:0'", str(tensors.source), "exec").co_consts[0]
    forged = types.FunctionType(code, vars(tensors.module), "_device")
    monkeypatch.setattr(tensors.module, "_device", forged)
    monkeypatch.setattr(tensors.Tensor, "device", property(forged))
    with pytest.raises(RuntimeError, match="code differs"):
        checked(tensors)
    assert tensors.events == []


def test_same_code_with_unowned_globals_is_rejected(tensors, monkeypatch):
    forged = types.FunctionType(tensors.getter.__code__, dict(vars(tensors.module)), "_device")
    monkeypatch.setattr(tensors.module, "_device", forged)
    monkeypatch.setattr(tensors.Tensor, "device", property(forged))
    with pytest.raises(RuntimeError, match="loaded compat getter"):
        checked(tensors)


def test_wrong_loaded_source_path_is_rejected(tensors, monkeypatch, tmp_path):
    copy = tmp_path / "method_api.py"
    copy.write_bytes(tensors.source.read_bytes())
    monkeypatch.setattr(tensors.module, "__file__", str(copy))
    with pytest.raises(RuntimeError, match="source differs"):
        checked(tensors)


def test_changed_source_hash_is_rejected(tensors, monkeypatch, tmp_path):
    copy = tmp_path / "method_api.py"
    copy.write_bytes(tensors.source.read_bytes() + b"\n")
    compiled = compile(copy.read_bytes(), str(copy), "exec", dont_inherit=True)
    code = next(c for c in compiled.co_consts if isinstance(c, types.CodeType) and c.co_name == "_device")
    getter = types.FunctionType(code, vars(tensors.module), "_device")
    monkeypatch.setattr(tensors.module, "__file__", str(copy))
    monkeypatch.setattr(tensors.module, "_device", getter)
    monkeypatch.setattr(tensors.Tensor, "device", property(getter))
    monkeypatch.setattr(acl_doctor.metadata, "distribution", lambda name: NS(version="2.0.2", locate_file=lambda relative: copy))
    with pytest.raises(RuntimeError, match="SHA256"):
        checked(tensors)


def test_wrong_distribution_version_rejected(tensors, monkeypatch):
    monkeypatch.setattr(acl_doctor.metadata, "distribution", lambda name: NS(version="2.0.3"))
    with pytest.raises(RuntimeError, match="pinned compat"):
        checked(tensors)


def test_correct_label_requires_actual_device_object(tensors, monkeypatch):
    # The original getter really calls _owner.device; a counterfeit provider
    # returning only a matching string must not satisfy the public property.
    monkeypatch.setattr(tensors.module._owner, "device", lambda *args: "npu:0")
    with pytest.raises(RuntimeError, match="label disagrees"):
        checked(tensors)


def test_probe_factory_alias_and_output_and_physical_record_are_distinct(tensors):
    identity = runtime._probe_device(tensors.jt, tensors.torch, "npu", 0)
    assert identity["api_device"] == "cuda:0" and identity["device"] == "npu:0"
    assert identity["physical_device"] == 3
    assert ("factory", [1.0, 2.0], "float32", "cuda:0") in tensors.events


def test_cumsum_keeps_request_alias_and_checks_both_tensors(tensors, monkeypatch):
    tensors.result.dtype = "int32"
    monkeypatch.setattr(tensors.Tensor, "cpu", lambda self: NS(tolist=lambda: [0, 1, 3, 6]), raising=False)
    monkeypatch.setattr(tensors.torch, "cumsum", lambda value, **kwargs: tensors.result, raising=False)
    from functools import partial
    report = runtime._cumsum_contract(tensors.torch, "cuda:0",
        check_tensor=partial(acl_doctor.checked_tensor, tensors.jt, tensors.torch, user_device=0))
    assert report["device"] == "npu:0" and report["api_device"] == "cuda:0"
    assert report["acl_identity"]["physical_device"] == 3
    assert len(tensors.sdk_calls) == 8


def test_cumsum_rejects_cpu_result_even_with_cuda_factory_request(tensors, monkeypatch):
    tensors.result.placement_backend = 0
    monkeypatch.setattr(tensors.torch, "cumsum", lambda *args, **kwargs: tensors.result, raising=False)
    with pytest.raises(RuntimeError, match="resident"):
        runtime._cumsum_contract(tensors.torch, "cuda:0",
            check_tensor=lambda tensor: checked(tensors, tensor))


@pytest.mark.parametrize("stage", ["base", "source", "view"])
def test_dtype_view_uses_strict_checker_for_each_existing_alias(tensors, monkeypatch, stage):
    base, source, viewed = (tensors.Tensor() for _ in range(3))
    for tensor in (base, source, viewed):
        tensor.data_ptr = lambda: 10
        tensor.storage_offset = lambda: 0
    source.shape = (3, 2, 16)
    source.stride = lambda: (16, 48, 1)
    source.is_contiguous = lambda: False
    source.view = lambda dtype: viewed
    viewed.dtype = "float32"
    viewed.shape = (3, 2, 4)
    viewed.stride = lambda: (4, 12, 1)
    base.transpose = lambda *args: source
    base.reshape = lambda *args: NS(permute=lambda *args: source)
    monkeypatch.setattr(tensors.torch, "uint8", "uint8", raising=False)
    monkeypatch.setattr(tensors.torch, "zeros", lambda *args, **kwargs: base, raising=False)
    {"base": base, "source": source, "view": viewed}[stage].placement_backend = 0
    with pytest.raises(RuntimeError, match="resident"):
        runtime._dtype_view_contract(tensors.torch, "cuda:0",
            check_tensor=lambda tensor: checked(tensors, tensor))


def test_dtype_view_accepts_valid_acl_labels_then_preserves_alias_rejection(tensors, monkeypatch):
    # Reach the original pointer-copy refusal after accepting three authentic
    # metadata samples. No memory/view implementation or write is simulated.
    base, source, viewed = (tensors.Tensor() for _ in range(3))
    base.data_ptr = source.data_ptr = lambda: 10
    viewed.data_ptr = lambda: 11
    for tensor in (base, source, viewed):
        tensor.storage_offset = lambda: 0
    source.shape, viewed.shape, viewed.dtype = (3, 2, 16), (3, 2, 4), "float32"
    source.stride, viewed.stride = lambda: (16, 48, 1), lambda: (4, 12, 1)
    source.is_contiguous = lambda: False
    source.view = lambda dtype: viewed
    base.transpose = lambda *args: source
    base.reshape = lambda *args: NS(permute=lambda *args: source)
    monkeypatch.setattr(tensors.torch, "uint8", "uint8", raising=False)
    monkeypatch.setattr(tensors.torch, "zeros", lambda *args, **kwargs: base, raising=False)
    with pytest.raises(runtime.PrerequisiteError, match="copied storage"):
        runtime._dtype_view_contract(tensors.torch, "cuda:0",
            check_tensor=lambda tensor: checked(tensors, tensor))
    assert len(tensors.sdk_calls) == 12


def test_runtime_dispatch_passes_checker_and_retains_identity(tensors, monkeypatch):
    identities = []
    def contract(torch, target, *, check_tensor):
        assert target == "cuda:0"
        identity = check_tensor(tensors.result)
        identities.append(identity)
        return {"status": "passed", "device": identity["device"]}
    monkeypatch.setattr(runtime, "_memory_contract", lambda *args: {"status": "passed"})
    monkeypatch.setattr(runtime, "_cumsum_contract", contract)
    monkeypatch.setattr(runtime, "_dtype_view_contract", contract)
    report = runtime._runtime_contracts(tensors.jt, tensors.torch, "npu", 0)
    assert report["ok"] and report["device"] == "npu:0"
    assert report["checks"][0]["api_device"] == "cuda:0"
    assert report["checks"][0]["acl_identity"]["physical_device"] == 3
    assert len(identities) == 2
    tensors.core.backend_fallback_count = lambda: 1
    assert not runtime._runtime_contracts(tensors.jt, tensors.torch, "npu", 0)["ok"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_non_acl_probe_preserves_old_label_and_avoids_acl_getter(device, monkeypatch):
    monkeypatch.setattr(acl_doctor, "checked_tensor", lambda *args, **kwargs: pytest.fail("not ACL"))
    target = "cuda:0" if device == "cuda" else "cpu"
    location = "device" if device == "cuda" else "cpu"
    result = NS(device=target, location=lambda: location, sync=lambda: None, tolist=lambda: [3.0, 5.0])
    class Step:
        def __add__(self, value):
            return result
    class Input:
        def __mul__(self, value):
            return Step()
    requests = []
    torch = NS(float32="float32", tensor=lambda values, **kwargs: requests.append(kwargs) or Input(),
               cuda=NS(is_available=lambda: True, device_count=lambda: 1, set_device=lambda index: None))
    jt = NS(capability=NS(accelerator=lambda name: NS(enabled=True, evidence={"build_backend": "cuda"})))
    assert runtime._probe_device(jt, torch, device, 0) == target
    assert requests == [{"dtype": "float32", "device": target}]
