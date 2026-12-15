"""Real Native CPU objects test only the source-qualified vLLM subclass gate.

The owner/Runtime/ACL placement gates remain separate and are not CPU acceptance.
No Jittor, model, distributed process group or accelerator is initialized here.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("JITTOR_VLLM_NATIVE_PARAMETER_CPU") != "1",
                                reason="explicit genuine Native CPU source-contract probe")


@pytest.fixture(scope="module")
def native():
    source = Path(importlib.util.find_spec("torch").origin)
    assert "jittor" not in source.read_text().lower(), source
    rejected = []
    def audit(event, args):
        if event == "import" and (args[0] == "jittor" or args[0].startswith(
                ("jittor.", "jittor_core", "torch_npu"))):
            rejected.append(args[0])
            raise AssertionError("Native CPU test refuses " + args[0])
        if event == "ctypes.dlopen" and args[0] and any(
                part in Path(str(args[0])).name.lower()
                for part in ("ascend", "libacl", "jittor", "jit_utils_core")):
            rejected.append(str(args[0]))
            raise AssertionError("Native CPU test refuses " + str(args[0]))
    sys.addaudithook(audit)
    import torch
    import vllm.model_executor.parameter as parameter
    from jittor_vllm import acl_doctor
    assert torch.__version__ == "2.13.0+cpu"
    # The real original allocator returns the actual Native Tensor subclass.
    # Original __init__ needs vLLM's distributed group, unrelated to this gate.
    value = parameter.ModelWeightParameter.__new__(parameter.ModelWeightParameter,
                                                   data=torch.zeros((2, 3), dtype=torch.bfloat16))
    assert isinstance(value, torch.nn.Parameter) and value.device.type == "cpu"
    assert not value.requires_grad
    yield torch, parameter, acl_doctor, value
    acl_doctor._require_vllm_parameter_type(torch, value)
    forbidden = [name for name in sys.modules if name == "jittor" or name.startswith(
                 ("jittor.", "jittor_core", "torch_npu"))]
    assert not forbidden and not rejected, (forbidden, rejected)
    receipt = os.environ.get("JITTOR_VLLM_NATIVE_PARAMETER_RECEIPT")
    if receipt:
        Path(receipt).write_text(json.dumps({"status": "PASS_SOURCE_CONTRACT_ONLY",
            "torch": torch.__version__, "torch_init": str(source),
            "type": type(value).__module__ + "." + type(value).__qualname__,
            "source": parameter.__file__,
            "source_sha256": hashlib.sha256(Path(parameter.__file__).read_bytes()).hexdigest(),
            "constructor": "actual original __new__; distributed-dependent __init__ NOT_RUN",
            "baseline_exact_type_predicate": type(value) is torch.nn.Parameter,
            "forbidden_import_attempts": rejected, "forbidden_modules": forbidden,
            "proc_maps": Path("/proc/self/maps").read_text().splitlines(),
            "ACL_Runtime_owner_placement": "NOT_RUN; source-contract tests do not replace them"}, indent=2) + "\n")


def test_actual_model_weight_parameter_admitted(native):
    torch, parameter, doctor, value = native
    assert type(value) is not torch.nn.Parameter  # Original exact-type condition fails.
    doctor._require_vllm_parameter_type(torch, value)


@pytest.mark.parametrize("base_name", ["Parameter", "ModelWeightParameter"])
def test_unowned_subclass_rejected(native, base_name):
    torch, parameter, doctor, value = native
    base = torch.nn.Parameter if base_name == "Parameter" else parameter.ModelWeightParameter
    foreign = type("ModelWeightParameter", (base,), {"__module__": parameter.__name__})
    object_ = foreign.__new__(foreign, data=torch.zeros(2), requires_grad=False)
    with pytest.raises(RuntimeError, match="installed owner Parameter"):
        doctor._require_vllm_parameter_type(torch, object_)


def test_plain_native_tensor_rejected(native):
    torch, _, doctor, _ = native
    with pytest.raises(RuntimeError, match="installed owner Parameter"):
        doctor._require_vllm_parameter_type(torch, torch.zeros(2))


@pytest.mark.parametrize("name", ["ModelWeightParameter", "BasevLLMParameter", "Parameter"])
def test_rebound_real_module_export_rejected(native, monkeypatch, name):
    torch, parameter, doctor, value = native
    monkeypatch.setattr(parameter, name, object())
    with pytest.raises(RuntimeError):
        doctor._require_vllm_parameter_type(torch, value)


@pytest.mark.parametrize("class_name", ["ModelWeightParameter", "_ColumnvLLMParameter", "RowvLLMParameter", "BasevLLMParameter"])
def test_mutated_class_slot_rejected(native, monkeypatch, class_name):
    torch, parameter, doctor, value = native
    monkeypatch.setattr(getattr(parameter, class_name), "device", property(lambda self: "npu:0"), raising=False)
    with pytest.raises(RuntimeError, match="identity/bases/slots"):
        doctor._require_vllm_parameter_type(torch, value)


def test_forged_original_filename_live_code_rejected(native, monkeypatch):
    torch, parameter, doctor, value = native
    original = parameter.BasevLLMParameter.__init__
    compiled = compile("def __init__(self, data, weight_loader): return None", original.__code__.co_filename,
                       "exec", dont_inherit=True)
    changed = next(c for c in compiled.co_consts if isinstance(c, types.CodeType))
    monkeypatch.setattr(original, "__code__", changed.replace(co_qualname=original.__qualname__))
    with pytest.raises(RuntimeError, match="live method differs"):
        doctor._require_vllm_parameter_type(torch, value)


def test_changed_defaults_rejected(native, monkeypatch):
    torch, parameter, doctor, value = native
    function = vars(parameter.BasevLLMParameter)["__torch_function__"].__func__
    monkeypatch.setattr(function, "__defaults__", (None, None))
    with pytest.raises(RuntimeError, match="live method differs"):
        doctor._require_vllm_parameter_type(torch, value)


def test_real_module_path_rebound_rejected(native, monkeypatch, tmp_path):
    torch, parameter, doctor, value = native
    changed = tmp_path / "parameter.py"
    changed.write_bytes(Path(parameter.__file__).read_bytes())
    monkeypatch.setattr(parameter, "__file__", str(changed))
    with pytest.raises(RuntimeError, match="source ownership changed"):
        doctor._require_vllm_parameter_type(torch, value)


def test_wrong_source_digest_rejected(native, monkeypatch):
    torch, _, doctor, value = native
    monkeypatch.setattr(doctor, "VLLM_PARAMETER_SOURCE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="wheel RECORD changed"):
        doctor._require_vllm_parameter_type(torch, value)


def test_inherited_initializer_rejected(native, monkeypatch):
    torch, parameter, doctor, value = native
    monkeypatch.delattr(parameter._ColumnvLLMParameter, "__init__")
    with pytest.raises(RuntimeError, match="identity/bases/slots"):
        doctor._require_vllm_parameter_type(torch, value)


def test_reordered_original_bases_rejected(native):
    torch, parameter, doctor, value = native
    original = parameter.ModelWeightParameter.__bases__
    try:
        parameter.ModelWeightParameter.__bases__ = tuple(reversed(original))
        with pytest.raises(RuntimeError, match="identity/bases/slots"):
            doctor._require_vllm_parameter_type(torch, value)
    finally:
        parameter.ModelWeightParameter.__bases__ = original


def test_added_property_setter_rejected(native, monkeypatch):
    torch, parameter, doctor, value = native
    original = parameter.RowvLLMParameter.input_dim
    monkeypatch.setattr(parameter.RowvLLMParameter, "input_dim", original.setter(lambda self, value: None))
    with pytest.raises(RuntimeError, match="property slots changed"):
        doctor._require_vllm_parameter_type(torch, value)


@pytest.mark.parametrize("name", ["BasevLLMParameter", "RowvLLMParameter", "GroupQuantScaleParameter"])
def test_other_real_vllm_parameter_types_remain_rejected(native, name):
    torch, parameter, doctor, _ = native
    cls = getattr(parameter, name)
    value = cls.__new__(cls, data=torch.zeros(2))
    assert isinstance(value, torch.nn.Parameter)
    with pytest.raises(RuntimeError, match="installed owner Parameter"):
        doctor._require_vllm_parameter_type(torch, value)
