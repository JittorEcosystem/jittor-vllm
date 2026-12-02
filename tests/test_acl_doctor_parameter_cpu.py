"""Actual CPU ownership tests. These never attest ACL execution or load its SDK."""
import hashlib
import json
import os
from pathlib import Path
import types

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("JITTOR_DOCTOR_PARAMETER_CPU") != "1",
                                reason="requires an explicitly activated actual CPU frontend")


@pytest.fixture
def actual():
    import jittor as jt
    import torch
    from jittor_vllm import acl_doctor
    assert jt.compiler.build_config.backend == "cpu"
    assert jt.compiler.core_build_is_current()
    value = torch.nn.Parameter(torch.tensor([1., 2.], device="cpu"))
    return jt, torch, acl_doctor, value


def test_actual_parameter_owned_getter_and_strict_factory(actual):
    jt, torch, doctor, value = actual
    assert type(value) is torch.nn.Module._nn_frontend_owner.Parameter
    assert type(value) is not torch.Tensor
    with pytest.raises(RuntimeError, match="exact frontend Tensor type"):
        doctor._require_device_getter(jt, torch, value)
    assert doctor._require_device_getter(jt, torch, value, allow_parameter=True) == doctor.DEVICE_GETTER_SHA256
    assert doctor._require_device_getter(jt, torch, value.detach()) == doctor.DEVICE_GETTER_SHA256


@pytest.mark.parametrize("base", ["Tensor", "Parameter"])
def test_subclasses_rejected(actual, base):
    jt, torch, doctor, value = actual
    parent = torch.Tensor if base == "Tensor" else torch.nn.Parameter
    foreign = type("Parameter", (parent,), {"__module__": "torch.nn.parameter"})
    value = foreign._make_subclass(foreign, value)
    with pytest.raises(RuntimeError, match="installed owner Parameter"):
        doctor._require_device_getter(jt, torch, value, allow_parameter=True)


@pytest.mark.parametrize("attribute", ["Parameter", "backend", "tensor_type", "Module"])
def test_owner_mutation_rejected(actual, monkeypatch, attribute):
    jt, torch, doctor, value = actual
    owner = torch.nn.Module._nn_frontend_owner
    monkeypatch.setattr(owner, attribute, object())
    with pytest.raises(RuntimeError, match="installed owner Parameter"):
        doctor._require_device_getter(jt, torch, value, allow_parameter=True)


def test_rebound_export_rejected(actual, monkeypatch):
    jt, torch, doctor, value = actual
    monkeypatch.setattr(torch.nn, "Parameter", type("Foreign", (torch.Tensor,), {}))
    with pytest.raises(RuntimeError, match="installed owner Parameter"):
        doctor._require_device_getter(jt, torch, value, allow_parameter=True)


@pytest.mark.parametrize("name", ["sync", "location", "placement_backend", "device_id", "device"])
def test_instance_placement_shadow_rejected(actual, name):
    jt, torch, doctor, value = actual
    vars(value)[name] = lambda: "device"
    with pytest.raises(RuntimeError, match="placement accessors were replaced"):
        doctor._require_device_getter(jt, torch, value, allow_parameter=True)


def test_borrowed_constructor_filename_rejected(actual, monkeypatch):
    jt, torch, doctor, value = actual
    import jittor.compat.torch.frontend as frontend
    original = frontend.parameter_new
    altered = compile("def parameter_new(cls, data=None, requires_grad=True): return data", original.__code__.co_filename, "exec")
    code = next(c for c in altered.co_consts if isinstance(c, types.CodeType))
    replacement = types.FunctionType(code, original.__globals__, "parameter_new", (None, True))
    monkeypatch.setattr(frontend, "parameter_new", replacement)
    monkeypatch.setattr(type(value), "__new__", staticmethod(replacement))
    with pytest.raises(RuntimeError, match="constructor differs"):
        doctor._require_device_getter(jt, torch, value, allow_parameter=True)


def test_coordinated_owner_and_export_replacement_rejected(actual, monkeypatch):
    jt, torch, doctor, value = actual
    from jittor.compat.torch.frontend import make_parameter_type
    impostor = make_parameter_type(jt, torch.Tensor)
    foreign = impostor(value)
    monkeypatch.setattr(torch.nn.Module._nn_frontend_owner, "Parameter", impostor)
    monkeypatch.setattr(torch.nn, "Parameter", impostor)
    monkeypatch.setattr(torch.nn.parameter, "Parameter", impostor)
    with pytest.raises(RuntimeError, match="installed owner Parameter"):
        doctor._require_device_getter(jt, torch, foreign, allow_parameter=True)


def test_parameter_record_digest_rejected(actual):
    jt, torch, doctor, value = actual
    with pytest.raises(RuntimeError, match="RECORD differs"):
        doctor._private_wheel_source("jittor-compat", "jittor/compat/torch/frontend.py", "0" * 64)


def test_cpu_placement_still_rejected_with_metadata(actual):
    jt, torch, doctor, value = actual
    from jittor_vllm import acl_async
    model = torch.nn.Module()
    model.register_parameter("weight", value)
    state = {"acl_mapping": {"user_device": 0, "physical_device": 5}, "target": "npu:0"}
    with pytest.raises(RuntimeError, match="requires an actual ACL Core") as error:
        acl_async.model_evidence(model, jt, torch, state)
    text = str(error.value)
    assert '"type": "torch.nn.parameter.Parameter"' in text
    assert '"shape": [2]' in text and '"dtype": "torch.float32"' in text
    assert '"parameter_index": 0' in text and "frontend.py" in text


def test_parameter_original_getter_code_still_required(actual, monkeypatch):
    jt, torch, doctor, value = actual
    import sys
    module = sys.modules[doctor.DEVICE_GETTER_MODULE]
    original = module._device
    compiled = compile("def _device(self): return None", original.__code__.co_filename, "exec")
    code = next(c for c in compiled.co_consts if isinstance(c, types.CodeType))
    replacement = types.FunctionType(code, vars(module), "_device")
    monkeypatch.setattr(module, "_device", replacement)
    monkeypatch.setattr(torch.Tensor, "device", property(replacement))
    with pytest.raises(RuntimeError, match="loaded device getter code differs"):
        doctor._require_device_getter(jt, torch, value, allow_parameter=True)


def test_diagnostic_never_reads_device_or_loses_bad_metadata(actual):
    _, _, doctor, _ = actual
    class Foreign:
        shape = [object()]
        @property
        def dtype(self):
            raise ValueError("no dtype")
        @property
        def device(self):
            pytest.fail("untrusted device label must not be read")
    result = doctor.parameter_diagnostic(Foreign())
    assert result["shape_error"] == "TypeError" and result["dtype_error"] == "ValueError"
    json.dumps(result)


def test_tensorizer_actual_150_parameters(actual):
    jt, torch, doctor, value = actual
    from tensorizer import TensorDeserializer
    from tensorizer.serialization import TensorType
    asset = Path(os.environ["JITTOR_DOCTOR_TENSORIZER_ASSET"])
    reference = json.loads(Path(os.environ["JITTOR_DOCTOR_TENSORIZER_REFERENCE"]).read_text())["payloads"]
    with TensorDeserializer(str(asset), device="cpu", lazy_load=True, num_readers=1, verify_hash=True) as reader:
        model = torch.nn.Module()
        for path, entry in reader._metadata.items():
            parts = path.normalize_().split(".")
            module = model
            for part in parts[:-1]:
                if part:
                    if not hasattr(module, part):
                        module.add_module(part, torch.nn.Module())
                    module = getattr(module, part)
            tensor = torch.empty(list(entry.shape), device="meta")
            if entry.type == TensorType.PARAM:
                module.register_parameter(parts[-1], torch.nn.Parameter(tensor))
            else:
                module.register_buffer(parts[-1], tensor)
        count = reader.load_into_module(model, verify_hash=True)
    parameters = list(model.named_parameters())
    assert count == len(parameters) == 150
    records = []
    for name, parameter in parameters:
        assert not parameter.is_meta and parameter.device.type == "cpu"
        digest = doctor._require_device_getter(jt, torch, parameter, allow_parameter=True)
        # The original doctor rejects each exact, genuinely deserialized Parameter.
        with pytest.raises(RuntimeError, match="exact frontend Tensor type"):
            doctor._require_device_getter(jt, torch, parameter)
        raw = parameter.detach().cpu().view(torch.uint8).numpy()
        payload = dict(shape=list(parameter.shape), dtype=str(parameter.dtype),
                       bytes=int(raw.nbytes), sha256=hashlib.sha256(raw.tobytes(order="C")).hexdigest())
        assert payload == reference[name]
        records.append(dict(doctor.parameter_diagnostic(parameter), name=name, getter_sha256=digest, **payload))
    Path(os.environ["JITTOR_DOCTOR_PARAMETER_RECEIPT"]).write_text(json.dumps(
        dict(status="PASS", scope="actual CPU TensorDeserializer objects; no ACL execution", parameters=records,
             tensor_count=count, asset=str(asset), core_current=bool(jt.compiler.core_build_is_current()),
             fallback_count=int(jt.core.backend_fallback_count())), indent=2) + "\n")
