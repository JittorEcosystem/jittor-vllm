"""Experimental offline engine execution with explicit backend evidence.

Importing this module is host-only. Native Jittor and vLLM are loaded only by
``generate`` or an explicitly requested runtime doctor. Failures never select
a replacement backend.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from functools import partial
import hashlib
import importlib.machinery
import json
import math
import os
from pathlib import Path

from . import cpu_wheel
from .version_contract import acl_variant_selected, supported_distribution
import shutil
import struct
import sys

try:
    from importlib import metadata
except ImportError:  # Python 3.7 uses the frontend's backport dependency.
    import importlib_metadata as metadata

ENGINE_API_VERSION = "0.29.0"
FRAMEWORK_VERSION = "2.0.2"
ENTRY_POINT = "jittor_vllm:register"
DISTRIBUTIONS = ("jittor", "jittor-compat", "jittor-vllm", "vllm", "transformers")


class PrerequisiteError(RuntimeError):
    """A required installation, identity or device contract was not met."""


def _entry_points():
    found = metadata.entry_points()
    if hasattr(found, "select"):
        return list(found.select(group="jittor.module_patches", name="jittor_vllm"))
    return [item for item in found.get("jittor.module_patches", ())
            if item.name == "jittor_vllm"]


def _compiler(names, defaults):
    for name in names:
        if name in os.environ:
            value = os.environ[name]
            return shutil.which(value) if value else None
    for command in defaults:
        found = shutil.which(command)
        if found:
            return found
    return None


def _model_info(model):
    root = Path(model).expanduser().resolve()
    if not root.is_dir():
        raise PrerequisiteError("--model must be an existing local checkpoint directory: %s" % root)
    config = root / "config.json"
    if not config.is_file():
        raise PrerequisiteError("Local model is missing config.json: %s" % root)
    try:
        raw = config.read_bytes()
        settings = json.loads(raw)
    except (OSError, ValueError) as error:
        raise PrerequisiteError("Cannot read model config.json: %s" % error) from error
    if not isinstance(settings, dict):
        raise PrerequisiteError("config.json must contain a JSON object")
    weights = sorted(set(root.glob("*.safetensors")) | set(root.glob("pytorch_model*.bin")))
    if not weights:
        raise PrerequisiteError("Local model has no .safetensors or pytorch_model*.bin weights")
    return {
        "path": str(root), "config_sha256": hashlib.sha256(raw).hexdigest(),
        "model_type": settings.get("model_type"), "architectures": settings.get("architectures", []),
        "vocab_size": settings.get("vocab_size"),
        "weights": [{"name": path.name, "bytes": path.stat().st_size} for path in weights],
        "weight_content_hashes_verified": False,
    }


def doctor(model=None, device="cuda", runtime=False, device_index=0):
    """Read host metadata by default; execute contracts only with runtime=True."""
    if device not in ("cpu", "cuda", "npu"):
        raise ValueError("device must be cpu, cuda or npu")
    if device_index < 0:
        raise ValueError("device_index must be nonnegative")
    versions, issues = {}, []
    for name in DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
            issues.append("Missing distribution: %s" % name)
    for name in ("jittor", "jittor-compat"):
        if versions[name] is not None and versions[name] != FRAMEWORK_VERSION:
            issues.append("Adapter requires %s==%s; found %s. Install the adapter with its pinned framework dependencies." %
                          (name, FRAMEWORK_VERSION, versions[name]))
    version = versions["vllm"]
    if version is not None and not (
            cpu_wheel.verified_cpu_wheel(version) if device == "cpu" and cpu_wheel.requested()
            else supported_distribution(version, acl_mode=device == "npu" and acl_variant_selected())):
        issues.append("Experimental engine CLI requires vllm==%s; found %s" %
                      (ENGINE_API_VERSION, versions["vllm"]))
    entries = _entry_points()
    if len(entries) != 1 or entries[0].value != ENTRY_POINT:
        issues.append("Install exactly one jittor_vllm plugin pointing to %s; remove conflicting adapter packages" % ENTRY_POINT)
    # PathFinder does not execute vLLM's package body (unlike importing it).
    spec = importlib.machinery.PathFinder.find_spec("vllm", sys.path)
    origin = getattr(spec, "origin", None)
    if not origin:
        issues.append("vllm Python package cannot be located")
    cxx = _compiler(("JT_BUILD_CC_PATH", "cc_path", "CXX"), ("g++", "clang++"))
    nvcc = _compiler(("JT_BUILD_NVCC_PATH", "nvcc_path"), ("nvcc",))
    if not cxx:
        issues.append("C++ compiler not found; configure JT_BUILD_CC_PATH")
    if device == "cuda" and not nvcc:
        issues.append("CUDA nvcc not found; configure JT_BUILD_NVCC_PATH or PATH")
    if device == "npu":
        cann = os.environ.get("ASCEND_TOOLKIT_HOME", "")
        if not cann or not (Path(cann) / "lib64/libascendcl.so").is_file():
            issues.append("NPU requires ASCEND_TOOLKIT_HOME/lib64/libascendcl.so")
        if not acl_variant_selected():
            issues.append("NPU requires JT_BACKEND=acl and JITTOR_VLLM_PLATFORM=acl")
    model_info = None
    if model is not None:
        try:
            model_info = _model_info(model)
        except PrerequisiteError as error:
            issues.append(str(error))
    report = {
        "command": "doctor", "experimental_engine_api": ENGINE_API_VERSION,
        "preflight_ok": not issues, "runtime_requested": runtime, "runtime_executed": False,
        "engine_validated": False,
        "engine_support": "experimental; metadata checks do not establish engine support",
        "versions": versions, "vllm_source": origin,
        "entry_points": [{"name": ep.name, "value": ep.value} for ep in entries],
        "requested_device": device, "device_availability": "not probed (no JIT)",
        "toolchain": {"cxx": cxx, "nvcc": nvcc}, "model": model_info, "issues": issues,
    }
    if runtime and not issues:
        _run_runtime_doctor(report, device, device_index)
    elif runtime:
        report["runtime_checks"] = []
        report["runtime_blocked_reason"] = "Resolve metadata/toolchain prerequisites before runtime initialization"
    return report


@contextmanager
def _environment(device):
    values = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
              "JITTOR_TORCH_SHIM": "1",
              "JITTOR_VLLM_EXPERIMENTAL_ENGINE": "1", "JITTOR_TORCH_KEEP_HOME": "1",
              "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_NO_USAGE_STATS": "1",
              "DO_NOT_TRACK": "1", "TVM_FFI_DISABLE_TORCH_C_DLPACK": "1"}
    if device == "cpu":
        values["JT_BACKEND"] = "cpu"
    elif device == "npu":
        values.update(JT_BACKEND="acl", JITTOR_VLLM_PLATFORM="acl")
    else:
        values["JT_BACKEND"] = "cuda"
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _require_fresh_process():
    loaded = [name for name in sys.modules
              if name in ("torch", "jittor", "vllm") or name.startswith(("torch.", "vllm."))]
    if loaded:
        raise PrerequisiteError("Run generate or doctor --runtime in a fresh process before importing Torch, Jittor or vLLM")


def _assert_frontend(jt, torch):
    from jittor.compat.shim import activation_status
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt or not activation_status(jt).active:
        raise PrerequisiteError("torch is not the active Jittor frontend; refusing PyTorch execution")


def _activate_frontend():
    if acl_variant_selected():
        from .acl_scope import require_single_rank_environment
        require_single_rank_environment(os.environ)
        from .acl_worker import validate_user_device
        try:
            validate_user_device(int(os.environ["JT_HCCL_LOCAL_RANK"]))
        except (KeyError, ValueError) as error:
            raise PrerequisiteError("Bind an admitted ACL user ordinal before framework import") from error
    import jittor as jt
    from jittor.compat.shim import activate
    activate(strict=True, auto_scan_extensions=False, build_extensions=False, local_home=False)
    import torch
    _assert_frontend(jt, torch)
    _install_adapter_patches()
    return jt, torch


def _install_adapter_patches():
    """Verify the exact adapter without reactivating an existing frontend.

    A live vLLM worker may legitimately extend the Torch module graph after
    bootstrap. Discovery and ownership checks must not attempt activation again.
    """
    from jittor.compat.module_patcher import install_module_patches
    report = install_module_patches(expected_entry_points=("jittor_vllm",),
                                    entry_point_names=("jittor_vllm",))
    selected = [item for item in report.results
                if item.kind == "entry_point" and item.name == "jittor_vllm"]
    if not report.ok or len(selected) != 1 or selected[0].status not in ("loaded", "already_loaded"):
        raise PrerequisiteError("vLLM adapter discovery failed or was unavailable: %r" % (report.results,))
    return report


def _probe_device(jt, torch, device, device_index):
    if device == "cuda":
        capability = jt.capability.accelerator("cuda")
        if not capability.enabled or capability.evidence.get("build_backend") != "cuda":
            raise PrerequisiteError("Requested CUDA is not the active native CUDA backend")
        if not torch.cuda.is_available() or torch.cuda.device_count() <= device_index:
            raise PrerequisiteError("Requested CUDA device is unavailable")
        torch.cuda.set_device(device_index)
    elif device == "npu":
        from .acl_worker import validate_user_device
        validate_user_device(device_index)
        capability = jt.capability.accelerator("acl")
        if (not capability.enabled or capability.evidence.get("build_backend") != "acl"
                or not jt.compiler.has_acl or jt.compiler.build_config.backend != "acl"):
            raise PrerequisiteError("Requested NPU is not the native ACL Core")
        if not 0 <= device_index < int(jt.core.backend_device_count("acl")):
            raise PrerequisiteError("Requested ACL user device is unavailable")
        jt.core.set_device(device_index)
        from .acl_platform import device_identity
        device_identity(device_index)
    target = "cuda:%d" % device_index if device != "cpu" else "cpu"
    value = torch.tensor([1.0, 2.0], dtype=torch.float32, device=target)
    if device == "npu":
        from .acl_doctor import checked_tensor
        checked_tensor(jt, torch, value, user_device=device_index)
    result = value * 2 + 1
    result.sync()
    if device == "npu":
        identity = checked_tensor(jt, torch, result, user_device=device_index)
    elif str(result.device) != target or result.location() != ("device" if device != "cpu" else "cpu"):
        raise PrerequisiteError("Probe tensor did not execute on the requested device")
    if result.tolist() != [3.0, 5.0]:
        raise PrerequisiteError("Device probe returned an incorrect result")
    return identity if device == "npu" else target



# These failures are retained as named, failing diagnostic records; unexpected
# exceptions still propagate. Neither path turns a failed check into a skip.
_CONTRACT_ERRORS = (AttributeError, ImportError, RuntimeError, TypeError, ValueError,
                    AssertionError, IndexError, OSError)


def _memory_contract(torch, device, device_index):
    if device == "cpu":
        return {"status": "not_applicable", "reason": "CPU has no accelerator memory query; no free/total values are fabricated"}
    if device == "npu":
        from .acl_platform import _current_memory
        free, total = _current_memory(device_index)
    else:
        free, total = torch.accelerator.get_memory_info(device_index)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (free, total)):
        raise PrerequisiteError("get_memory_info must return integer free/total byte counts")
    if total <= 0 or free < 0 or free > total:
        raise PrerequisiteError("get_memory_info returned invalid free/total byte counts")
    return {"status": "passed", "free_bytes": free, "total_bytes": total}


def _cumsum_contract(torch, target, *, check_tensor=None):
    value = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=target)
    if check_tensor is not None:
        check_tensor(value)
    result = torch.cumsum(value, dim=0, dtype=torch.int32)
    identity = check_tensor(result) if check_tensor is not None else None
    if ((check_tensor is None and str(result.device) != target) or result.dtype != torch.int32):
        raise PrerequisiteError("int32 cumsum changed device or dtype")
    observed = result.cpu().tolist()
    if observed != [0, 1, 3, 6]:
        raise PrerequisiteError("int32 cumsum produced %r, expected [0, 1, 3, 6]" % observed)
    report = {"status": "passed", "device": target, "dtype": "int32", "values": observed}
    if identity is not None:
        report.update(device=identity["device"], api_device=target, acl_identity=identity)
    return report


def _dtype_view_contract(torch, target, *, check_tensor=None):
    # Both inputs are noncontiguous but legally reinterpret as float32: last
    # stride is one, every other stride and storage offset is divisible by four.
    # No contiguous() call is permitted: vLLM relies on aliasing its KV buffer.
    # Materialize the byte owners before making aliases so pointer checks
    # observe physical storage. A dense permutation supplies the exact KV
    # strides without involving the separate pending/general-as_strided issue;
    # this probe does not claim that general as_strided has been repaired.
    transpose_base = torch.zeros((2, 3, 16), dtype=torch.uint8, device=target)
    transpose_base.data_ptr()
    transposed = transpose_base.transpose(0, 1)
    backing = torch.zeros(192, dtype=torch.uint8, device=target)
    backing.data_ptr()
    strided = backing.reshape(2, 4, 3, 8).permute(0, 2, 1, 3)
    records = []
    for name, base, source, shape, strides in (
            ("transpose", transpose_base, transposed, (3, 2, 16), (16, 48, 1)),
            ("kv_dense_permutation", backing, strided, (2, 3, 4, 8), (96, 8, 24, 1))):
        if tuple(source.shape) != shape or tuple(source.stride()) != strides:
            raise PrerequisiteError("dtype-view probe source did not retain its requested shape/strides")
        # These fixtures have zero byte offsets. Compare the tensors' real
        # pointers, not Storage-facade identities: this probes physical aliasing
        # and does not claim to validate the separate Storage.data_ptr contract.
        if base.storage_offset() != 0 or source.storage_offset() != 0:
            raise PrerequisiteError("dtype-view probe source changed its zero storage offset")
        if source.data_ptr() != base.data_ptr():
            raise PrerequisiteError("dtype-view probe source copied storage instead of aliasing the byte buffer")
        if source.is_contiguous():
            raise PrerequisiteError("dtype-view probe input unexpectedly became contiguous")
        source_shape, source_stride = tuple(source.shape), tuple(source.stride())
        viewed = source.view(torch.float32)
        expected_shape = source_shape[:-1] + (source_shape[-1] // 4,)
        expected_stride = tuple(step // 4 for step in source_stride[:-1]) + (1,)
        if viewed.dtype != torch.float32:
            raise PrerequisiteError("dtype-view did not reinterpret as float32")
        if check_tensor is not None:
            check_tensor(base)
            check_tensor(source)
            identity = check_tensor(viewed)
        elif str(source.device) != target or str(viewed.device) != target:
            raise PrerequisiteError("dtype-view changed device")
        if tuple(viewed.shape) != expected_shape or tuple(viewed.stride()) != expected_stride:
            raise PrerequisiteError("dtype-view did not preserve scaled noncontiguous shape/strides")
        if (viewed.data_ptr() != source.data_ptr() or viewed.data_ptr() != base.data_ptr()
                or viewed.storage_offset() != source.storage_offset() // 4):
            raise PrerequisiteError("dtype-view copied storage or changed its byte offset")
        prefix = (1,) * (len(source_shape) - 1)
        float_index, byte_index = prefix + (1,), prefix + (slice(4, 8),)
        viewed[float_index] = 1.25
        observed_bytes = source[byte_index].cpu().tolist()
        if observed_bytes != list(struct.pack("=f", 1.25)):
            raise PrerequisiteError("float32 view writes did not reach the original uint8 storage")
        replacement = torch.tensor(list(struct.pack("=f", -2.5)), dtype=torch.uint8, device=target)
        if check_tensor is not None:
            check_tensor(replacement)
        source[byte_index].copy_(replacement)
        if viewed[float_index].item() != -2.5:
            raise PrerequisiteError("uint8 storage writes did not reach the existing float32 view")
        records.append({"layout": name, "source_shape": source_shape,
                        "source_stride": source_stride, "view_shape": expected_shape,
                        "view_stride": expected_stride, "storage_shared": True,
                        "bidirectional_write_through": True})
        if check_tensor is not None:
            records[-1]["acl_identity"] = identity
    report = {"status": "passed", "device": target, "layouts": records}
    if check_tensor is not None:
        report.update(device=identity["device"], api_device=target)
    return report


def _failed_check(name, error):
    return {"name": name, "status": "failed", "error_type": type(error).__name__, "error": str(error)}


def _runtime_contracts(jt, torch, device, device_index):
    """One shared set of small preconditions, not a model or engine test."""
    target = "cuda:%d" % device_index if device != "cpu" else "cpu"
    reported_device = "npu:%d" % device_index if device == "npu" else target
    tensor_checks = {}
    if device == "npu":
        from .acl_doctor import checked_tensor
        tensor_checks["check_tensor"] = partial(checked_tensor, jt, torch, user_device=device_index)
    before = int(jt.core.backend_fallback_count())
    checks = []
    try:
        observed = _probe_device(jt, torch, device, device_index)
        if device == "npu":
            checks.append({"name": "device_execution", "status": "passed",
                           "device": observed["device"], "api_device": target,
                           "acl_identity": observed})
        else:
            checks.append({"name": "device_execution", "status": "passed", "device": observed})
    except _CONTRACT_ERRORS as error:
        checks.append(_failed_check("device_execution", error))
        for name in ("accelerator_memory_info", "int32_cumsum", "noncontiguous_dtype_view"):
            checks.append({"name": name, "status": "blocked", "reason": "device_execution failed"})
        return {"ok": False, "device": reported_device, "checks": checks}
    for name, check in (
            ("accelerator_memory_info", lambda: _memory_contract(torch, device, device_index)),
            ("int32_cumsum", lambda: _cumsum_contract(torch, target, **tensor_checks)),
            ("noncontiguous_dtype_view", lambda: _dtype_view_contract(torch, target, **tensor_checks))):
        try:
            record = check()
            checks.append(dict(record, name=name))
        except _CONTRACT_ERRORS as error:
            checks.append(_failed_check(name, error))
    after = int(jt.core.backend_fallback_count())
    checks.append({"name": "backend_fallback", "status": "passed" if before == after and (device != "npu" or after == 0) else "failed",
                   "count_before": before, "count_after": after, "delta": after - before})
    return {"ok": all(check["status"] in ("passed", "not_applicable") for check in checks),
            "device": reported_device, "checks": checks}


def _run_runtime_doctor(report, device, device_index):
    report["engine_support"] = "experimental; passing runtime contracts does not validate a vLLM engine"
    stage = "frontend_identity_and_adapter"
    try:
        _require_fresh_process()
        with _environment(device):
            if device == "npu":
                from .acl_scope import require_single_rank_environment
                require_single_rank_environment(os.environ)
                from .acl_worker import validate_user_device
                validate_user_device(device_index)
            jt, torch = _activate_frontend()
            report["runtime_executed"] = True
            stage = "runtime_contract_execution"
            with jt.runtime.scope(use_cuda=int(device != "cpu"), device_id=device_index,
                                  backend_fallback="error"):
                outcome = _runtime_contracts(jt, torch, device, device_index)
            report["runtime_checks"] = [
                {"name": "frontend_identity_and_adapter", "status": "passed", "frontend": "jittor"},
            ] + outcome["checks"]
            report["preflight_ok"] = outcome["ok"]
            device_passed = any(check["name"] == "device_execution" and check["status"] == "passed"
                                for check in outcome["checks"])
            report["device_availability"] = ("confirmed by a real operation on " + outcome["device"]
                                             if device_passed else "runtime device probe failed")
            for check in outcome["checks"]:
                if check["status"] == "failed":
                    report["issues"].append("%s: %s" % (check["name"], check.get("error", "nonzero fallback count")))
    except _CONTRACT_ERRORS as error:
        report["preflight_ok"] = False
        report["runtime_checks"] = [_failed_check(stage, error)]
        report["issues"].append(stage + ": " + str(error))


def _model_evidence(model, target, expected_pid):
    """Executed by upstream LLM.apply_model on the actual model worker."""
    jt, torch = sys.modules.get("jittor"), sys.modules.get("torch")
    if jt is None or torch is None:
        raise PrerequisiteError("Model worker did not activate the Jittor frontend")
    _assert_frontend(jt, torch)
    if os.getpid() != expected_pid:
        raise PrerequisiteError("Experimental CLI currently requires an in-process single-device worker")
    jt.sync_all(True)
    devices, parameters = set(), 0
    for parameter in model.parameters():
        if not isinstance(parameter, jt.Var):
            raise PrerequisiteError("Model contains a parameter that is not a Jittor Var: %s.%s" %
                                    (type(parameter).__module__, type(parameter).__name__))
        devices.add(str(parameter.device))
        parameters += int(parameter.numel())
    if not parameters or devices != {target}:
        raise PrerequisiteError("Model parameters are not resident on %s: %r" % (target, sorted(devices)))
    return {"pid": os.getpid(), "frontend": "jittor", "device": target,
            "parameter_count": parameters, "parameter_devices": sorted(devices),
            "parameters_are_jittor_vars": True,
            "model_class": type(model).__module__ + "." + type(model).__name__,
            "fallback_count": int(jt.core.backend_fallback_count())}


def _worker_evidence(llm, target):
    result = llm.apply_model(partial(_model_evidence, target=target, expected_pid=os.getpid()))
    if not isinstance(result, list) or len(result) != 1:
        raise PrerequisiteError("Expected evidence from exactly one model worker")
    return result[0]



def _completion_data(item, requested_logprobs, vocab_size):
    """Serialize only reported probabilities, with one complete row per token."""
    tokens = list(item.token_ids)
    result = {"text": item.text, "token_ids": tokens, "finish_reason": item.finish_reason}
    cumulative = getattr(item, "cumulative_logprob", None)
    if cumulative is not None:
        cumulative = float(cumulative)
        if not math.isfinite(cumulative):
            raise PrerequisiteError("vLLM returned nonfinite cumulative_logprob")
        result["cumulative_logprob"] = cumulative
    if requested_logprobs is None:
        return result
    rows = getattr(item, "logprobs", None)
    if rows is None or len(rows) != len(tokens):
        raise PrerequisiteError("Requested logprobs are missing or do not match the generated token count")
    serialized = []
    for token, row in zip(tokens, rows):
        if not isinstance(row, Mapping) or not row or token not in row:
            raise PrerequisiteError("A requested logprobs row is missing its sampled token")
        values = {}
        for identifier, record in row.items():
            if isinstance(identifier, bool) or not isinstance(identifier, int) or identifier < 0:
                raise PrerequisiteError("A logprobs row contains an invalid token ID")
            try:
                value = float(record.logprob)
            except (AttributeError, TypeError, ValueError) as error:
                raise PrerequisiteError("A logprobs entry has no numeric logprob") from error
            if not math.isfinite(value):
                raise PrerequisiteError("vLLM returned a nonfinite logprob")
            values[str(identifier)] = value
        if requested_logprobs == -1 and set(row) != set(range(vocab_size)):
            raise PrerequisiteError("Full-vocabulary logprobs are incomplete")
        expected = max(1, min(requested_logprobs, vocab_size)) if isinstance(vocab_size, int) else max(1, requested_logprobs)
        if requested_logprobs >= 0 and len(row) < expected:
            raise PrerequisiteError("A requested logprobs row is shorter than the requested top-k")
        serialized.append(values)
    result["logprobs"] = serialized
    return result


def generate(model, prompt=None, prompt_token_ids=None, device="cuda", device_index=0,
             dtype="float32", max_tokens=8, max_model_len=128, seed=0,
             gpu_memory_utilization=0.5, kv_cache_memory_bytes=None,
             attention_backend="TRITON_ATTN", ignore_eos=False, experimental=False, logprobs=None):
    """Load a local checkpoint through the real upstream engine and generate."""
    if not experimental:
        raise PrerequisiteError("Engine generation is experimental; pass --experimental explicitly")
    if attention_backend is None:
        attention_backend = "TRITON_ATTN"
    if not isinstance(attention_backend, str) or not attention_backend.strip():
        raise ValueError("attention_backend must be a nonempty backend name")
    attention_backend = attention_backend.strip().upper()
    if attention_backend == "FLASH_ATTN":
        raise PrerequisiteError("vLLM 0.29 FLASH_ATTN uses a 4D KV layout but this bridge expects legacy 5D; use TRITON_ATTN")
    if (prompt is None) == (prompt_token_ids is None):
        raise ValueError("Provide exactly one of prompt or prompt_token_ids")
    if prompt is not None and not prompt.strip():
        raise ValueError("prompt must not be empty")
    if prompt_token_ids is not None and (not prompt_token_ids or any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in prompt_token_ids)):
        raise ValueError("prompt_token_ids must be a nonempty list of nonnegative integers")
    if max_tokens < 1 or max_model_len <= max_tokens or device_index < 0:
        raise ValueError("Require positive max_tokens, max_model_len > max_tokens and nonnegative device_index")
    if not 0 < gpu_memory_utilization < 1 or (kv_cache_memory_bytes is not None and kv_cache_memory_bytes < 1):
        raise ValueError("Invalid GPU memory utilization or KV cache size")
    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("Unsupported dtype")
    if logprobs is not None and (isinstance(logprobs, bool) or not isinstance(logprobs, int) or logprobs < -1):
        raise ValueError("logprobs must be a nonnegative integer or -1 for the full vocabulary")
    checks = doctor(model, device)
    if not checks["preflight_ok"]:
        raise PrerequisiteError("; ".join(checks["issues"]))
    info = checks["model"]
    vocab_size = info.get("vocab_size")
    if logprobs == -1 and (isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1):
        raise PrerequisiteError("--logprobs -1 requires a positive vocab_size in model config.json")
    if prompt_token_ids is not None:
        if len(prompt_token_ids) + max_tokens > max_model_len:
            raise ValueError("Prompt plus requested tokens exceeds max_model_len")
        vocab = info.get("vocab_size")
        if isinstance(vocab, int) and max(prompt_token_ids) >= vocab:
            raise ValueError("A prompt token ID is outside the model vocabulary")
    _require_fresh_process()
    with _environment(device):
        jt, torch = _activate_frontend()
        with jt.runtime.scope(use_cuda=int(device == "cuda"), device_id=device_index,
                              backend_fallback="error"):
            baseline = int(jt.core.backend_fallback_count())
            contracts = _runtime_contracts(jt, torch, device, device_index)
            if not contracts["ok"]:
                failures = ["%s: %s" % (check["name"], check.get("error", check["status"]))
                            for check in contracts["checks"] if check["status"] not in ("passed", "not_applicable")]
                raise PrerequisiteError("Runtime contracts failed: " + "; ".join(failures))
            target = contracts["device"]
            from vllm import LLM, SamplingParams
            from vllm.platforms import current_platform
            if current_platform.device_type != device:
                raise PrerequisiteError("vLLM selected platform %s, requested %s" %
                                        (current_platform.device_type, device))
            kwargs = dict(model=info["path"], skip_tokenizer_init=prompt_token_ids is not None,
                          dtype=dtype, tensor_parallel_size=1, enforce_eager=True,
                          compilation_config=0, trust_remote_code=False, seed=seed,
                          max_model_len=max_model_len, max_num_seqs=1,
                          max_num_batched_tokens=max_model_len, enable_chunked_prefill=False,
                          enable_prefix_caching=False, disable_custom_all_reduce=True,
                          async_scheduling=False, gpu_memory_utilization=gpu_memory_utilization)
            if logprobs is not None:
                kwargs["max_logprobs"] = vocab_size if logprobs == -1 else logprobs
            if attention_backend:
                kwargs["attention_config"] = {"backend": attention_backend}
            if kv_cache_memory_bytes is not None:
                kwargs["kv_cache_memory_bytes"] = kv_cache_memory_bytes
            llm = LLM(**kwargs)
            before = _worker_evidence(llm, target)
            if before["fallback_count"] != baseline:
                raise PrerequisiteError("Backend fallback occurred while loading the model")
            request = {"prompt_token_ids": list(prompt_token_ids)} if prompt_token_ids is not None else prompt
            sampling = dict(temperature=0.0, max_tokens=max_tokens, seed=seed,
                            ignore_eos=ignore_eos, detokenize=prompt is not None)
            if logprobs is not None:
                sampling["logprobs"] = logprobs
            params = SamplingParams(**sampling)
            outputs = llm.generate([request], params, use_tqdm=False)
            jt.sync_all(True)
            after = _worker_evidence(llm, target)
            if after["fallback_count"] != baseline or int(jt.core.backend_fallback_count()) != baseline:
                raise PrerequisiteError("Backend fallback occurred during generation")
            if len(outputs) != 1 or not outputs[0].outputs:
                raise PrerequisiteError("vLLM returned no completion")
            completions = [_completion_data(item, logprobs, vocab_size)
                           for item in outputs[0].outputs]
            if any(not item["token_ids"] or len(item["token_ids"]) > max_tokens or any(
                    isinstance(token, bool) or not isinstance(token, int) or token < 0
                    for token in item["token_ids"]) for item in completions):
                raise PrerequisiteError("vLLM returned an empty, invalid or oversized token sequence")
            return {"command": "generate", "experimental": True, "runtime_executed": True,
                    "versions": checks["versions"], "vllm_source": checks["vllm_source"],
                    "model": info, "device": target, "frontend": "jittor",
                    "runtime_checks": contracts["checks"],
                    "worker_before": before, "worker_after": after,
                    "backend_fallback_count_delta": after["fallback_count"] - baseline,
                    "prompt_token_ids": list(outputs[0].prompt_token_ids), "outputs": completions}
