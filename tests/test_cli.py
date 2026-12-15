"""CLI assembly/failure tests with explicit fakes, never engine acceptance."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from jittor_vllm import cli, runtime


@pytest.fixture
def model(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": 32}))
    (root / "model.safetensors").write_bytes(b"not real weights; host fixture only")
    return root


@pytest.fixture
def installed(monkeypatch):
    versions = {name: "2.0.0" for name in runtime.DISTRIBUTIONS}
    versions.update({"jittor": "2.0.2", "jittor-compat": "2.0.2", "vllm": "0.29.0"})
    monkeypatch.setattr(runtime.metadata, "version", versions.__getitem__)
    entries = [SimpleNamespace(name="jittor_vllm", value=runtime.ENTRY_POINT)]
    monkeypatch.setattr(runtime, "_entry_points", lambda: entries)
    monkeypatch.setattr(runtime.importlib.machinery.PathFinder, "find_spec",
                        lambda *args: SimpleNamespace(origin="/fixture/vllm/__init__.py"))
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "/fixture/bin/" + name)
    return versions, entries


def test_doctor_only_reads_metadata_without_runtime_import(model, installed):
    before = set(sys.modules)
    report = runtime.doctor(model, "cuda")
    assert report["preflight_ok"]
    assert report["runtime_executed"] is False
    assert report["model"]["config_sha256"]
    assert report["device_availability"].startswith("not probed")
    assert not set(sys.modules) - before


def test_importing_cli_in_fresh_process_does_not_import_frameworks():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-B", "-c",
        "import sys; import jittor_vllm.cli; "
        "assert not {'torch','jittor','jittor_core','vllm'} & sys.modules.keys()"],
        cwd=root, env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_doctor_reports_missing_dependencies_tools_model_and_duplicate_plugin(tmp_path, installed, monkeypatch):
    _, entries = installed
    entries.append(entries[0])
    def missing(name):
        raise runtime.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(runtime.metadata, "version", missing)
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)
    report = runtime.doctor(tmp_path / "absent", "cuda")
    assert not report["preflight_ok"]
    assert any("Missing distribution: vllm" in issue for issue in report["issues"])
    assert any("exactly one" in issue for issue in report["issues"])
    assert any("nvcc" in issue for issue in report["issues"])
    assert any("checkpoint directory" in issue for issue in report["issues"])


def test_uninspected_engine_version_and_missing_weights_are_rejected(model, installed):
    versions, _ = installed
    versions["vllm"] = "0.30.0"
    (model / "model.safetensors").unlink()
    report = runtime.doctor(model, "cpu")
    assert any("requires vllm==0.29.0" in issue for issue in report["issues"])
    assert any("weights" in issue for issue in report["issues"])


@pytest.mark.parametrize("distribution", ["jittor", "jittor-compat"])
@pytest.mark.parametrize("version", ["2.0.0", "2.0.1", "2.0.3"])
def test_framework_version_mismatch_blocks_runtime_before_initialization(
        model, installed, monkeypatch, distribution, version):
    versions, _ = installed
    versions[distribution] = version
    monkeypatch.setattr(runtime, "_run_runtime_doctor",
                        lambda *args: pytest.fail("mismatched framework must not initialize"))
    report = runtime.doctor(model, "cuda", runtime=True)
    assert report["preflight_ok"] is False
    assert report["runtime_executed"] is False
    assert any("requires %s==2.0.2; found %s" % (distribution, version) in issue
               for issue in report["issues"])
    assert "runtime_blocked_reason" in report


@pytest.mark.parametrize("value", ["[]", "[true]", "[-1]", "[1.2]", "a,b"])
def test_token_ids_reject_invalid_input(value):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.token_ids(value)


def test_token_id_input_supports_json_and_commas():
    assert cli.token_ids("[1, 7, 13]") == [1, 7, 13]
    assert cli.token_ids("1,7,13") == [1, 7, 13]


def test_generate_requires_experimental_and_fresh_process(model):
    with pytest.raises(runtime.PrerequisiteError, match="experimental"):
        runtime.generate(model, prompt="hello")
    with pytest.raises(runtime.PrerequisiteError, match="fresh process"):
        runtime._require_fresh_process()  # The host suite deliberately installed opaque roots.


@pytest.fixture
def engine(model, installed, monkeypatch):
    events = []
    count = [0]
    jt = ModuleType("jittor")
    torch = ModuleType("torch")
    class OpaqueVar:
        device = "cuda:0"
        def numel(self):
            return 16
    jt.Var = OpaqueVar
    @contextmanager
    def scope(**kwargs):
        events.append(("scope", kwargs))
        yield
    jt.runtime = SimpleNamespace(scope=scope)
    jt.core = SimpleNamespace(backend_fallback_count=lambda: count[0])
    jt.sync_all = lambda *args: None
    shim = ModuleType("jittor.compat.shim")
    shim.activation_status = lambda root: SimpleNamespace(active=True)
    domain = ModuleType("jittor.compat.torch")
    domain.namespace_owner = lambda module: jt if module is torch else None
    monkeypatch.setitem(sys.modules, "jittor.compat.shim", shim)
    monkeypatch.setitem(sys.modules, "jittor.compat.torch", domain)
    monkeypatch.setitem(sys.modules, "jittor", jt)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(runtime, "_require_fresh_process", lambda: None)
    monkeypatch.setattr(runtime, "_activate_frontend", lambda: (jt, torch))
    monkeypatch.setattr(runtime, "_probe_device", lambda *args: "cuda:0")
    monkeypatch.setattr(runtime, "_runtime_contracts", lambda *args: {
        "ok": True, "device": "cuda:0", "checks": [
            {"name": "fixture_only_contracts", "status": "passed"}]})
    model_obj = SimpleNamespace(parameters=lambda: [OpaqueVar()])
    class LLM:
        def __init__(self, **kwargs):
            assert os.environ["JITTOR_VLLM_EXPERIMENTAL_ENGINE"] == "1"
            assert os.environ["JT_BACKEND"] == "cuda"
            events.append(("LLM", kwargs))
        def apply_model(self, callback):
            events.append(("apply_model", None))
            return [callback(model_obj)]
        def generate(self, requests, params, **kwargs):
            events.append(("generate", requests, vars(params), kwargs))
            return [SimpleNamespace(prompt_token_ids=[1, 2], outputs=[
                SimpleNamespace(text="fixture response", token_ids=[3, 4], finish_reason="length")])]
    vllm = ModuleType("vllm")
    vllm.LLM = LLM
    vllm.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(device_type="cuda")
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    return SimpleNamespace(events=events, count=count, jt=jt, torch=torch, vllm=vllm,
                           model=model_obj, domain=domain, shim=shim)


def test_generate_uses_real_engine_api_and_checks_actual_worker(engine, model):
    result = runtime.generate(model, prompt_token_ids=[1, 2], experimental=True,
                              kv_cache_memory_bytes=1024, max_model_len=16)
    config = next(item[1] for item in engine.events if item[0] == "LLM")
    assert config["model"] == str(model)
    assert config["skip_tokenizer_init"] is True
    assert config["enforce_eager"] is True and config["compilation_config"] == 0
    assert config["tensor_parallel_size"] == 1
    assert config["kv_cache_memory_bytes"] == 1024
    assert config["attention_config"] == {"backend": "TRITON_ATTN"}
    generation = next(item for item in engine.events if item[0] == "generate")
    assert generation[1] == [{"prompt_token_ids": [1, 2]}]
    assert generation[2]["detokenize"] is False
    assert generation[3] == {"use_tqdm": False}
    assert sum(item[0] == "apply_model" for item in engine.events) == 2
    assert result["outputs"][0]["token_ids"] == [3, 4]
    assert result["worker_after"]["parameter_devices"] == ["cuda:0"]
    assert result["backend_fallback_count_delta"] == 0


def test_text_generation_keeps_tokenizer_enabled(engine, model):
    result = runtime.generate(model, prompt="hello", experimental=True)
    config = next(item[1] for item in engine.events if item[0] == "LLM")
    generation = next(item for item in engine.events if item[0] == "generate")
    assert not config["skip_tokenizer_init"]
    assert generation[1] == ["hello"] and generation[2]["detokenize"] is True
    assert result["outputs"][0]["text"] == "fixture response"


@pytest.mark.parametrize("fault", ["native_torch", "cpu_parameters", "child_process"])
def test_worker_must_prove_frontend_and_residency(engine, monkeypatch, fault):
    if fault == "native_torch":
        engine.domain.namespace_owner = lambda module: None
    elif fault == "cpu_parameters":
        parameter = engine.jt.Var()
        parameter.device = "cpu"
        engine.model.parameters = lambda: [parameter]
    expected_pid = os.getpid() + int(fault == "child_process")
    message = {"native_torch": "active Jittor frontend", "cpu_parameters": "not resident",
               "child_process": "in-process"}[fault]
    with pytest.raises(runtime.PrerequisiteError, match=message):
        runtime._model_evidence(engine.model, "cuda:0", expected_pid)


def test_backend_failure_propagates_without_fake_output(engine, model, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("actual backend failure")
    monkeypatch.setattr(engine.vllm, "LLM", fail)
    with pytest.raises(RuntimeError, match="actual backend failure"):
        runtime.generate(model, prompt="hello", experimental=True)
    assert not any(item[0] == "generate" for item in engine.events)


def test_loading_fallback_prevents_generation(engine, model, monkeypatch):
    original = engine.vllm.LLM
    def load(**kwargs):
        engine.count[0] += 1
        return original(**kwargs)
    monkeypatch.setattr(engine.vllm, "LLM", load)
    with pytest.raises(runtime.PrerequisiteError, match="loading"):
        runtime.generate(model, prompt="hello", experimental=True)
    assert not any(item[0] == "generate" for item in engine.events)


def test_doctor_exit_status_and_json(model, installed, capsys):
    assert cli.main(["doctor", "--model", str(model), "--device", "cpu"]) == 0
    assert json.loads(capsys.readouterr().out)["runtime_executed"] is False


def test_cli_no_output_on_failed_prerequisite(model, tmp_path, capsys):
    output = tmp_path / "result.json"
    assert cli.main(["generate", "--model", str(model), "--prompt", "hello", "--output", str(output)]) == 2
    assert "experimental" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("status,ok,accepted", [("loaded", True, True),
    ("already_loaded", True, True), ("unavailable", True, False), ("failed", False, False)])
def test_activation_requires_present_adapter_not_just_ok(monkeypatch, status, ok, accepted):
    jt, torch = sys.modules["jittor"], sys.modules["torch"]
    shim = ModuleType("jittor.compat.shim")
    shim.activate = lambda **kwargs: None
    shim.activation_status = lambda owner: SimpleNamespace(active=True)
    domain = ModuleType("jittor.compat.torch")
    domain.namespace_owner = lambda module: jt if module is torch else None
    patcher = ModuleType("jittor.compat.module_patcher")
    calls = []
    def install(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(ok=ok, results=[SimpleNamespace(kind="entry_point",
            name="jittor_vllm", status=status)])
    patcher.install_module_patches = install
    for module in (shim, domain, patcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    if accepted:
        assert runtime._activate_frontend() == (jt, torch)
    else:
        with pytest.raises(runtime.PrerequisiteError, match="discovery"):
            runtime._activate_frontend()
    assert calls == [{"expected_entry_points": ("jittor_vllm",),
                      "entry_point_names": ("jittor_vllm",)}]


def test_explicit_missing_compiler_is_not_hidden_by_path_default(monkeypatch):
    monkeypatch.setenv("JT_BUILD_NVCC_PATH", "/absent/nvcc")
    monkeypatch.setattr(runtime.shutil, "which", lambda value: None if value.startswith("/absent") else "/found/nvcc")
    assert runtime._compiler(("JT_BUILD_NVCC_PATH",), ("nvcc",)) is None


def test_generation_fallback_is_failure_even_when_tokens_exist(engine, model, monkeypatch):
    original = engine.vllm.LLM.generate
    def execute(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        engine.count[0] += 1
        return output
    monkeypatch.setattr(engine.vllm.LLM, "generate", execute)
    with pytest.raises(runtime.PrerequisiteError, match="during generation"):
        runtime.generate(model, prompt="hello", experimental=True)


def test_wrong_vllm_platform_is_not_allowed_to_run(engine, model):
    sys.modules["vllm.platforms"].current_platform.device_type = "cpu"
    with pytest.raises(runtime.PrerequisiteError, match="selected platform cpu"):
        runtime.generate(model, prompt="hello", experimental=True)
    assert not any(item[0] == "LLM" for item in engine.events)


@pytest.mark.parametrize("requested", [0, 2, -1])
def test_logprobs_pass_through_engine_limits_and_report_actual_values(engine, model, monkeypatch, requested):
    original = engine.vllm.LLM.generate
    def execute(self, requests, params, **kwargs):
        outputs = original(self, requests, params, **kwargs)
        completion = outputs[0].outputs[0]
        completion.logprobs = [
            {token: SimpleNamespace(logprob=-float(token + 1))
             for token in (range(32) if requested == -1 else [3, 4])}
            for _ in completion.token_ids]
        completion.cumulative_logprob = -9.0
        return outputs
    monkeypatch.setattr(engine.vllm.LLM, "generate", execute)
    result = runtime.generate(model, prompt_token_ids=[1, 2], experimental=True, logprobs=requested)
    options = next(event[1] for event in engine.events if event[0] == "LLM")
    sampled = next(event[2] for event in engine.events if event[0] == "generate")
    assert options["max_logprobs"] == (32 if requested == -1 else requested)
    assert sampled["logprobs"] == requested
    completion = result["outputs"][0]
    assert len(completion["logprobs"]) == len(completion["token_ids"]) == 2
    assert completion["logprobs"][0]["3"] == -4.0
    assert completion["cumulative_logprob"] == -9.0
    if requested == -1:
        assert set(completion["logprobs"][0]) == {str(index) for index in range(32)}


def test_default_does_not_request_or_invent_logprobs(engine, model):
    result = runtime.generate(model, prompt="hello", experimental=True)
    options = next(event[1] for event in engine.events if event[0] == "LLM")
    sampled = next(event[2] for event in engine.events if event[0] == "generate")
    assert "max_logprobs" not in options and "logprobs" not in sampled
    assert "logprobs" not in result["outputs"][0]
    assert "cumulative_logprob" not in result["outputs"][0]


@pytest.mark.parametrize("fault", ["missing", "length", "nan", "infinity", "cumulative", "missing_token", "full_vocab", "top_k"])
def test_requested_invalid_logprobs_never_produce_success(engine, model, monkeypatch, fault):
    original = engine.vllm.LLM.generate
    def execute(self, requests, params, **kwargs):
        outputs = original(self, requests, params, **kwargs)
        item = outputs[0].outputs[0]
        rows = [{3: SimpleNamespace(logprob=-1.0), 4: SimpleNamespace(logprob=-2.0)} for _ in item.token_ids]
        if fault == "missing":
            item.logprobs = None
        elif fault == "length":
            item.logprobs = rows[:1]
        elif fault == "nan":
            rows[0][3].logprob = float("nan")
            item.logprobs = rows
        elif fault == "infinity":
            rows[0][3].logprob = float("-inf")
            item.logprobs = rows
        elif fault == "cumulative":
            item.logprobs = rows
            item.cumulative_logprob = float("inf")
        elif fault == "missing_token":
            item.logprobs = [{5: SimpleNamespace(logprob=-1.0)} for _ in item.token_ids]
        else:
            item.logprobs = rows
        return outputs
    monkeypatch.setattr(engine.vllm.LLM, "generate", execute)
    requested = -1 if fault == "full_vocab" else 3 if fault == "top_k" else 0
    with pytest.raises(runtime.PrerequisiteError, match="logprob"):
        runtime.generate(model, prompt="hello", experimental=True, logprobs=requested)


@pytest.mark.parametrize("value", [-2, 1.5, True])
def test_invalid_logprobs_argument_fails_before_runtime(model, value):
    with pytest.raises(ValueError, match="logprobs"):
        runtime.generate(model, prompt="hello", experimental=True, logprobs=value)


def test_cli_parses_logprobs(monkeypatch, capsys, model):
    calls = []
    def execute(**kwargs):
        calls.append(kwargs)
        return {"command": "generate", "fixture_only": True}
    monkeypatch.setattr(cli, "generate", execute)
    assert cli.main(["generate", "--experimental", "--model", str(model),
                     "--prompt-token-ids", "1,2", "--logprobs", "-1"]) == 0
    assert calls[0]["logprobs"] == -1
    assert json.loads(capsys.readouterr().out)["fixture_only"]


def test_metadata_doctor_never_calls_runtime_checks(installed, monkeypatch):
    monkeypatch.setattr(runtime, "_run_runtime_doctor", lambda *args: pytest.fail("implicit JIT"))
    result = runtime.doctor(device="cpu")
    assert result["preflight_ok"] and not result["runtime_requested"]
    assert not result["runtime_executed"] and not result["engine_validated"]


def test_runtime_doctor_reports_contracts_but_not_engine_acceptance(engine, model):
    result = runtime.doctor(model, runtime=True)
    assert result["preflight_ok"] and result["runtime_executed"]
    assert not result["engine_validated"]
    assert result["runtime_checks"][0]["name"] == "frontend_identity_and_adapter"
    assert not any(event[0] == "LLM" for event in engine.events)


def test_runtime_doctor_activation_failure_is_named(installed, monkeypatch):
    monkeypatch.setattr(runtime, "_require_fresh_process", lambda: None)
    def fail():
        raise runtime.PrerequisiteError("wrong backend identity")
    monkeypatch.setattr(runtime, "_activate_frontend", fail)
    result = runtime.doctor(device="cpu", runtime=True)
    assert not result["preflight_ok"] and not result["runtime_executed"]
    assert result["runtime_checks"] == [{"name": "frontend_identity_and_adapter", "status": "failed",
        "error_type": "PrerequisiteError", "error": "wrong backend identity"}]


def test_runtime_doctor_missing_metadata_blocks_initialization(installed, monkeypatch):
    installed[1].clear()
    monkeypatch.setattr(runtime, "_activate_frontend", lambda: pytest.fail("must not initialize"))
    result = runtime.doctor(device="cpu", runtime=True)
    assert not result["preflight_ok"] and not result["runtime_executed"]
    assert result["runtime_checks"] == [] and result["runtime_blocked_reason"]


@pytest.fixture
def contract_fakes(monkeypatch):
    calls = []
    counter = [0]
    jt = SimpleNamespace(core=SimpleNamespace(backend_fallback_count=lambda: counter[0]))
    def device_probe(jt, torch, device, index):
        calls.append("device")
        return "cuda:%d" % index if device == "cuda" else "cpu"
    monkeypatch.setattr(runtime, "_probe_device", device_probe)
    monkeypatch.setattr(runtime, "_memory_contract", lambda *args: calls.append("memory") or {"status": "passed"})
    monkeypatch.setattr(runtime, "_cumsum_contract", lambda *args: calls.append("cumsum") or {"status": "passed"})
    monkeypatch.setattr(runtime, "_dtype_view_contract", lambda *args: calls.append("view") or {"status": "passed"})
    return jt, calls, counter


def test_contracts_execute_once_and_report_named_failures(contract_fakes, monkeypatch):
    jt, calls, _ = contract_fakes
    def broken_view(*args):
        calls.append("view")
        raise RuntimeError("noncontiguous view is not implemented")
    monkeypatch.setattr(runtime, "_dtype_view_contract", broken_view)
    outcome = runtime._runtime_contracts(jt, object(), "cuda", 0)
    assert calls == ["device", "memory", "cumsum", "view"]
    assert not outcome["ok"]
    failed, = [item for item in outcome["checks"] if item["status"] == "failed"]
    assert failed["name"] == "noncontiguous_dtype_view"
    assert "not implemented" in failed["error"]


def test_failed_device_probe_blocks_dependent_tensor_execution(contract_fakes, monkeypatch):
    jt, calls, _ = contract_fakes
    def missing(*args):
        raise runtime.PrerequisiteError("no CUDA device")
    monkeypatch.setattr(runtime, "_probe_device", missing)
    outcome = runtime._runtime_contracts(jt, object(), "cuda", 0)
    assert not outcome["ok"] and not calls
    assert outcome["checks"][0]["name"] == "device_execution"
    assert all(item["status"] == "blocked" for item in outcome["checks"][1:])


def test_contract_fallback_counter_is_a_failure(contract_fakes, monkeypatch):
    jt, _, count = contract_fakes
    def fallback(*args):
        count[0] += 1
        return {"status": "passed"}
    monkeypatch.setattr(runtime, "_cumsum_contract", fallback)
    outcome = runtime._runtime_contracts(jt, object(), "cpu", 0)
    assert not outcome["ok"]
    assert outcome["checks"][-1]["name"] == "backend_fallback"
    assert outcome["checks"][-1]["delta"] == 1


def test_cpu_memory_query_is_explicitly_not_applicable():
    assert runtime._memory_contract(object(), "cpu", 0)["status"] == "not_applicable"


@pytest.mark.parametrize("memory", [(10, 100), (0, 100), (-1, 100), (101, 100), (1.5, 100), (0, 0)])
def test_memory_contract_uses_actual_accelerator_values(memory):
    calls = []
    api = SimpleNamespace(accelerator=SimpleNamespace(get_memory_info=lambda index: calls.append(index) or memory))
    if memory in ((10, 100), (0, 100)):
        assert runtime._memory_contract(api, "cuda", 2)["total_bytes"] == 100
    else:
        with pytest.raises(runtime.PrerequisiteError):
            runtime._memory_contract(api, "cuda", 2)
    assert calls == [2]


def test_runtime_doctor_failed_contract_exits_nonzero(engine, monkeypatch, capsys):
    monkeypatch.setattr(runtime, "_runtime_contracts", lambda *args: {"ok": False, "device": "cuda:0",
        "checks": [{"name": "int32_cumsum", "status": "failed", "error": "wrong result"}]})
    assert cli.main(["doctor", "--runtime", "--device", "cuda"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["runtime_checks"][-1]["name"] == "int32_cumsum"
    assert not result["engine_validated"]


def test_generate_contract_failure_precedes_model_loading(engine, model, monkeypatch):
    calls = []
    def fail(*args):
        calls.append("contracts")
        return {"ok": False, "device": "cuda:0", "checks": [
            {"name": "noncontiguous_dtype_view", "status": "failed", "error": "stride lost"}]}
    monkeypatch.setattr(runtime, "_runtime_contracts", fail)
    with pytest.raises(runtime.PrerequisiteError, match="noncontiguous_dtype_view"):
        runtime.generate(model, prompt="hello", experimental=True)
    assert calls == ["contracts"]
    assert not any(event[0] == "LLM" for event in engine.events)


@pytest.mark.parametrize("fault", ["values", "device", "dtype"])
def test_cumsum_contract_rejects_incorrect_tensor_result(fault):
    calls = []
    api = SimpleNamespace(int32="int32")
    api.tensor = lambda values, **kwargs: calls.append((values, kwargs)) or object()
    result = SimpleNamespace(device="cpu" if fault == "device" else "cuda:0",
                             dtype="int64" if fault == "dtype" else "int32")
    result.cpu = lambda: SimpleNamespace(tolist=lambda: [0, 1, 2, 3] if fault == "values" else [0, 1, 3, 6])
    api.cumsum = lambda value, **kwargs: calls.append(kwargs) or result
    with pytest.raises(runtime.PrerequisiteError, match="cumsum"):
        runtime._cumsum_contract(api, "cuda:0")
    assert calls == [([0, 1, 2, 3], {"dtype": "int32", "device": "cuda:0"}),
                     {"dim": 0, "dtype": "int32"}]


@pytest.mark.parametrize("fault", ["source_stride", "view_stride", "copied_storage", "copied_source", "source_offset", "view_offset"])
def test_dtype_view_contract_rejects_metadata_repairs_or_copies(fault):
    viewed = SimpleNamespace(
        dtype="float32", device="cuda:0", shape=(3, 2, 4),
        stride=lambda: (8, 4, 1) if fault == "view_stride" else (4, 12, 1),
        data_ptr=lambda: 2 if fault == "copied_storage" else 1,
        storage_offset=lambda: 1 if fault == "view_offset" else 0)
    source = SimpleNamespace(
        shape=(3, 2, 16), stride=lambda: (32, 16, 1) if fault == "source_stride" else (16, 48, 1),
        device="cuda:0", is_contiguous=lambda: False,
        data_ptr=lambda: 2 if fault == "copied_source" else 1,
        storage_offset=lambda: 4 if fault == "source_offset" else 0, view=lambda dtype: viewed)
    preparation = []
    def materialize():
        preparation.append("materialize")
        return 1
    def transpose(*axes):
        assert preparation[-1] == "materialize"
        preparation.append(("transpose", axes))
        return source
    def reshape(*shape):
        assert preparation[-1] == "materialize"
        preparation.append(("reshape", shape))
        def permute(*axes):
            preparation.append(("permute", axes))
            return source
        return SimpleNamespace(permute=permute)
    base = SimpleNamespace(data_ptr=materialize, transpose=transpose, reshape=reshape,
                           storage_offset=lambda: 0)
    api = SimpleNamespace(uint8="uint8", float32="float32", zeros=lambda *args, **kwargs: base)
    with pytest.raises(runtime.PrerequisiteError, match="stride|storage"):
        runtime._dtype_view_contract(api, "cuda:0")
    assert preparation[:5] == ["materialize", ("transpose", (0, 1)), "materialize",
                               ("reshape", (2, 4, 3, 8)), ("permute", (0, 2, 1, 3))]
    assert all(step == "materialize" for step in preparation[5:])


def test_experimental_environment_disables_telemetry_and_torch_abi_bridge(monkeypatch):
    names = ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "TVM_FFI_DISABLE_TORCH_C_DLPACK")
    for name in names:
        monkeypatch.setenv(name, "previous")
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    with runtime._environment("cpu"):
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
        assert all(os.environ[name] == "1" for name in names)
        assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["JT_BACKEND"] == "cpu"
    assert all(os.environ[name] == "previous" for name in names)
    assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "1"


def test_model_evidence_rejects_foreign_parameters_even_with_matching_device(engine):
    own = engine.jt.Var()
    foreign = SimpleNamespace(device="cuda:0", numel=lambda: 16)
    engine.model.parameters = lambda: [own, foreign]
    with pytest.raises(runtime.PrerequisiteError, match="not a Jittor Var"):
        runtime._model_evidence(engine.model, "cuda:0", os.getpid())


def test_adapter_discovery_does_not_reactivate_live_torch(monkeypatch):
    shim = ModuleType("jittor.compat.shim")
    shim.activate = lambda **kwargs: pytest.fail("adapter discovery must not reactivate")
    monkeypatch.setitem(sys.modules, shim.__name__, shim)
    patcher = ModuleType("jittor.compat.module_patcher")
    report = SimpleNamespace(ok=True, results=[SimpleNamespace(
        kind="entry_point", name="jittor_vllm", status="already_loaded")])
    patcher.install_module_patches = lambda **kwargs: report
    monkeypatch.setitem(sys.modules, patcher.__name__, patcher)
    assert runtime._install_adapter_patches() is report


@pytest.mark.parametrize("backend", ["FLASH_ATTN", "flash_attn", " FLASH_ATTN "])
def test_flash_attention_layout_mismatch_is_rejected_before_initialization(model, monkeypatch, backend):
    monkeypatch.setattr(runtime, "_activate_frontend", lambda: pytest.fail("unsafe backend initialized"))
    with pytest.raises(runtime.PrerequisiteError, match="4D.*5D"):
        runtime.generate(model, prompt="hello", experimental=True, attention_backend=backend)


def test_generate_cli_defaults_to_validated_triton_backend(monkeypatch, capsys, model):
    calls = []
    monkeypatch.setattr(cli, "generate", lambda **kwargs: calls.append(kwargs) or {"fixture_only": True})
    assert cli.main(["generate", "--experimental", "--model", str(model), "--prompt", "hello"]) == 0
    assert calls[0]["attention_backend"] == "TRITON_ATTN"
    assert json.loads(capsys.readouterr().out)["fixture_only"]


def test_an_explicit_alternative_backend_is_forwarded_as_experimental(engine, model):
    runtime.generate(model, prompt="hello", experimental=True, attention_backend="TORCH_SDPA")
    config = next(item[1] for item in engine.events if item[0] == "LLM")
    assert config["attention_config"] == {"backend": "TORCH_SDPA"}


@pytest.mark.parametrize("stream", [False, True])
def test_official_sdk_chat_example_assembly_only(monkeypatch, capsys, stream):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "examples/chat_client.py"
    spec = importlib.util.spec_from_file_location("adapter_chat_client_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    calls = []
    class FakeClient:
        def __init__(self, **kwargs):
            calls.append(("client", kwargs))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        def __enter__(self):
            return self
        def __exit__(self, *args):
            calls.append(("closed", None))
        def create(self, **kwargs):
            calls.append(("request", kwargs))
            if kwargs["stream"]:
                return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part))])
                        for part in (None, "你", "好")]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="你好"))])
    sdk = ModuleType("openai")
    sdk.OpenAI = FakeClient
    monkeypatch.setitem(sys.modules, "openai", sdk)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    arguments = ["--base-url", "http://127.0.0.1:8123/v1", "--model", "tiny", "--message", "你好"]
    if stream:
        arguments.append("--stream")
    assert example.main(arguments) == 0
    assert capsys.readouterr().out == "你好\n"
    assert calls[0][1]["api_key"] == "fixture-api-key"
    assert calls[1][1]["model"] == "tiny" and calls[1][1]["stream"] is stream
    assert calls[1][1]["messages"] == [{"role": "user", "content": "你好"}]
    assert calls[-1] == ("closed", None)


@pytest.mark.parametrize("device,backend,platform,accepted", [
    ("cpu","cpu","cpu",True), ("cpu","cpu","acl",False),
    ("cpu","acl","cpu",False), ("cuda","cpu","cpu",False),
    ("cpu","cuda","cuda",False)])
def test_doctor_cpu_distribution_requires_exact_explicit_cpu_profile(
        installed, monkeypatch, device,backend,platform,accepted):
    installed[0]["vllm"]="0.29.0+cpu"
    monkeypatch.setenv("JT_BACKEND",backend)
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM",platform)
    report=runtime.doctor(device=device)
    assert report["preflight_ok"] is accepted
    assert report["runtime_executed"] is False
