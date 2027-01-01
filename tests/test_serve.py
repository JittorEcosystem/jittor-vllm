"""Serve assembly and refusal contracts with explicit host fakes, not HTTP/GPU acceptance."""
import asyncio
from contextlib import asynccontextmanager, contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from jittor_vllm import cli, runtime, serve, worker


CHECKS = ("device_execution", "core_api_surface", "accelerator_memory_info", "int32_cumsum",
          "noncontiguous_dtype_view", "backend_fallback")


def evidence(session="session", parent_pid=100, pid=200):
    return {"session": session, "pid": pid, "guard_pid": pid, "parent_pid": parent_pid,
            "start_method": "spawn", "frontend": "jittor", "device": "cuda:0",
            "parameter_devices": ["cuda:0"], "parameter_count": 16, "model_class": "fixture.Model",
            "fallback_count": 0, "fallback_baseline": 0,
            "runtime_checks": [{"name": name, "status": "passed"} for name in CHECKS],
            "versions": {"vllm": "0.29.0"}}


def test_importing_worker_and_serve_is_inert():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-B", "-c",
        "import sys; import jittor_vllm.serve; import jittor_vllm.worker; "
        "assert not {'jittor','torch','jittor_core','vllm'} & sys.modules.keys()"],
        cwd=root, env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_general_plugin_does_nothing_without_serve_opt_in(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_SERVE", raising=False)
    monkeypatch.setattr(runtime, "_assert_frontend", lambda *args: pytest.fail("unexpected activation"))
    assert worker.bootstrap() is None


def test_general_plugin_rejects_invalid_opt_in(monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_SERVE", "yes")
    with pytest.raises(runtime.PrerequisiteError, match="must be 0 or 1"):
        worker.bootstrap()


def test_general_plugin_cannot_late_bootstrap_a_worker(monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_SERVE", "1")
    monkeypatch.setenv("JITTOR_VLLM_SERVE_SESSION", "session")
    monkeypatch.setenv("JITTOR_VLLM_SERVE_PARENT_PID", "100")
    monkeypatch.delitem(sys.modules, "jittor")
    with pytest.raises(runtime.PrerequisiteError, match="first Torch import"):
        worker.bootstrap()


@pytest.fixture
def child(monkeypatch):
    monkeypatch.setattr(worker, "_STATE", None)
    monkeypatch.setattr(worker, "_SCOPE", None)
    monkeypatch.setattr(worker.os, "getpid", lambda: 200)
    monkeypatch.setattr(worker.atexit, "register", lambda callback: None)
    monkeypatch.setenv("JITTOR_VLLM_SERVE", "1")
    monkeypatch.setenv("JITTOR_VLLM_SERVE_SESSION", "session")
    monkeypatch.setenv("JITTOR_VLLM_SERVE_PARENT_PID", "100")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    count, events = [0], []
    jt, torch = ModuleType("jittor"), ModuleType("torch")
    class OpaqueVar:
        device = "cuda:0"
        def numel(self):
            return 16
    jt.Var = OpaqueVar
    @contextmanager
    def scope(**kwargs):
        events.append(("scope", kwargs))
        jt.runtime.backend_fallback = kwargs["backend_fallback"]
        try:
            yield
        finally:
            events.append(("close", None))
            jt.runtime.backend_fallback = "warn"
    jt.runtime = SimpleNamespace(scope=scope, backend_fallback="warn")
    jt.core = SimpleNamespace(backend_fallback_count=lambda: count[0])
    jt.sync_all = lambda *args: None
    shim, domain = ModuleType("jittor.compat.shim"), ModuleType("jittor.compat.torch")
    shim.activation_status = lambda owner: SimpleNamespace(active=True)
    domain.namespace_owner = lambda module: jt if module is torch else None
    for module in (jt, torch, shim, domain):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(runtime, "doctor", lambda **kwargs: {"preflight_ok": True, "versions": {"vllm": "0.29.0"}})
    monkeypatch.setattr(runtime, "_activate_frontend", lambda: pytest.fail("live worker must not reactivate Torch"))
    monkeypatch.setattr(runtime, "_install_adapter_patches", lambda: events.append(("adapter-discovery", None)))
    def contracts(*args):
        events.append(("contracts", None))
        return {"ok": True, "device": "cuda:0", "checks": evidence()["runtime_checks"]}
    monkeypatch.setattr(runtime, "_runtime_contracts", contracts)
    model = SimpleNamespace(parameters=lambda: [OpaqueVar()])
    class FakeWorker(worker.RuntimeEvidenceExtension):
        def get_model(self):
            return model
    yield SimpleNamespace(jt=jt, torch=torch, count=count, events=events, model=model,
                          instance=FakeWorker(), domain=domain)
    worker._close_scope()


def test_worker_guard_holds_policy_and_rpc_attests_actual_model(child):
    worker.bootstrap()
    worker.bootstrap()
    assert sum(event[0] == "contracts" for event in child.events) == 1
    assert sum(event[0] == "adapter-discovery" for event in child.events) == 1
    report = child.instance.jittor_runtime_evidence()
    assert serve._validate_workers([report], "session", 100) == [report]
    assert child.jt.runtime.backend_fallback == "error"
    worker._close_scope()
    assert child.jt.runtime.backend_fallback == "warn"
    with pytest.raises(runtime.PrerequisiteError, match="required serving guard"):
        child.instance.jittor_runtime_evidence()


@pytest.mark.parametrize("fault", ["native_torch", "fallback", "policy"])
def test_worker_rpc_rejects_identity_or_policy_drift(child, fault):
    worker.bootstrap()
    if fault == "native_torch":
        child.domain.namespace_owner = lambda value: None
    elif fault == "fallback":
        child.count[0] = 1
    else:
        child.jt.runtime.backend_fallback = "warn"
    with pytest.raises(runtime.PrerequisiteError):
        child.instance.jittor_runtime_evidence()


def test_failed_guard_propagates_and_releases_scope(child, monkeypatch):
    monkeypatch.setattr(runtime, "_runtime_contracts", lambda *args: {"ok": False, "checks": ["failed fixture"]})
    with pytest.raises(runtime.PrerequisiteError, match="runtime contracts failed"):
        worker.bootstrap()
    assert worker._STATE is None and worker._SCOPE is None
    assert child.jt.runtime.backend_fallback == "warn"


@pytest.mark.parametrize("field,value", [("pid", 100), ("pid", None), ("guard_pid", 201),
    ("session", "foreign"), ("frontend", "pytorch"), ("device", "cpu"),
    ("parameter_devices", ["cpu"]), ("parameter_count", 0), ("parameter_count", True),
    ("model_class", None), ("fallback_count", 1), ("fallback_count", False),
    ("fallback_baseline", None), ("runtime_checks", []), ("runtime_checks", ["bad"]),
    ("versions", None), ("versions", {"vllm": "0.30.0"})])
def test_parent_refuses_incomplete_or_foreign_worker_evidence(field, value):
    report = evidence()
    report[field] = value
    with pytest.raises(runtime.PrerequisiteError):
        serve._validate_workers([report], "session", 100)


@pytest.fixture
def official(monkeypatch):
    events = []
    state = SimpleNamespace(reports=[evidence()])
    client = SimpleNamespace()
    async def rpc(method, timeout):
        events.append(("rpc", method, timeout))
        return state.reports
    client.collective_rpc = rpc
    @asynccontextmanager
    async def client_context(args):
        events.append(("engine-enter", None))
        try:
            yield client
        finally:
            events.append(("engine-exit", None))
    async def build_and_serve(actual_client, address, sock, args):
        assert actual_client is client
        events.append(("http", address))
        async def shutdown():
            events.append(("shutdown", None))
        return shutdown()
    entry = ModuleType("vllm.entrypoints.launchers.api_server.entry")
    entry.build_async_engine_client = client_context
    entry.build_and_serve = build_and_serve
    launcher = ModuleType("vllm.entrypoints.launchers.launcher")
    sock = SimpleNamespace(close=lambda: events.append(("socket-close", None)))
    def setup(args, reuse_port):
        assert reuse_port is False
        events.append(("socket", None))
        return "http://127.0.0.1:8000", sock
    launcher.setup_server = setup
    monkeypatch.setitem(sys.modules, entry.__name__, entry)
    monkeypatch.setitem(sys.modules, launcher.__name__, launcher)
    return state, events


def test_verified_official_server_starts_only_after_worker_handshake(official, tmp_path):
    state, events = official
    output = tmp_path / "evidence.json"
    report = asyncio.run(serve._serve_verified(object(), "session", 100, 10, output))
    assert [event[0] for event in events] == ["socket", "engine-enter", "rpc", "http", "engine-exit", "shutdown", "socket-close"]
    assert report["phase"] == "stopped"
    assert json.loads(output.read_text())["phase"] == "worker_verified"


def test_failed_rpc_identity_closes_engine_and_socket_without_http(official, tmp_path):
    state, events = official
    state.reports = []
    with pytest.raises(runtime.PrerequisiteError):
        asyncio.run(serve._serve_verified(object(), "session", 100, 10, tmp_path / "absent.json"))
    assert [event[0] for event in events] == ["socket", "engine-enter", "rpc", "engine-exit", "socket-close"]
    assert not (tmp_path / "absent.json").exists()


def test_official_parser_receives_explicit_single_device_eager_options(monkeypatch):
    parsed = []
    parser = SimpleNamespace(parse_args=lambda values: parsed.extend(values) or SimpleNamespace())
    args_module = ModuleType("vllm.entrypoints.launchers.cli_args")
    args_module.make_arg_parser = lambda value: parser
    args_module.validate_parsed_serve_args = lambda args: None
    argparse_module = ModuleType("vllm.utils.argparse_utils")
    argparse_module.FlexibleArgumentParser = lambda **kwargs: parser
    for module in (args_module, argparse_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    serve._official_args("/local/model", "127.0.0.1", 8000, 32, 16384, .5, "TRITON_ATTN", "tiny", True, 7)
    def value(name):
        return parsed[parsed.index(name) + 1]
    assert value("--model") == "/local/model"
    assert value("--worker-extension-cls") == worker.EXTENSION
    assert value("--dtype") == "float32" and value("--tensor-parallel-size") == "1"
    assert "--enforce-eager" in parsed and json.loads(value("--compilation-config")) == {"mode": 0}
    assert json.loads(value("--attention-config")) == {"backend": "TRITON_ATTN"}
    assert "--skip-tokenizer-init" in parsed


def test_child_import_path_requires_real_deployed_shim(tmp_path, monkeypatch):
    shim = ModuleType("jittor.compat.shim")
    shim.activation_status = lambda jt: SimpleNamespace(result={"shim_site": str(tmp_path)})
    monkeypatch.setitem(sys.modules, shim.__name__, shim)
    with pytest.raises(runtime.PrerequisiteError, match="deploy"):
        serve._child_pythonpath(object())
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch/__init__.py").write_text("# file-location fixture only\n")
    monkeypatch.setattr(serve.inspect, "getfile", lambda jt: "/installed/jittor/__init__.py")
    assert serve._child_pythonpath(object()).split(os.pathsep)[:3] == [
        str(tmp_path), str(Path(serve.__file__).resolve().parents[1]), "/installed"]


def test_cli_routes_serve_without_running_a_fake_server(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "serve", lambda **kwargs: calls.append(kwargs) or {"fixture_only": True})
    assert cli.main(["serve", "--experimental", "--model", "/local/model", "--port", "8123"]) == 0
    assert calls[0]["host"] == "127.0.0.1" and calls[0]["port"] == 8123
    assert calls[0]["attention_backend"] == "TRITON_ATTN"
    assert json.loads(capsys.readouterr().out)["fixture_only"]


@pytest.mark.parametrize("values", [[], ["wrong:guard"], [worker.GUARD_ENTRY_POINT, worker.GUARD_ENTRY_POINT]])
def test_missing_wrong_or_duplicate_general_plugin_is_refused(monkeypatch, values):
    group = SimpleNamespace(select=lambda **kwargs: [SimpleNamespace(value=value) for value in values])
    monkeypatch.setattr(runtime.metadata, "entry_points", lambda: group)
    with pytest.raises(runtime.PrerequisiteError, match="exactly one"):
        serve._require_guard_installation()


def test_serve_sets_spawn_and_passes_parent_preflight_before_official_start(monkeypatch):
    events = []
    @contextmanager
    def scope(**kwargs):
        events.append("scope")
        yield
        events.append("scope-close")
    jt = SimpleNamespace(runtime=SimpleNamespace(scope=scope))
    monkeypatch.setattr(runtime, "doctor", lambda **kwargs: events.append("doctor") or {
        "preflight_ok": True, "model": {"path": "/local/model"}})
    monkeypatch.setattr(serve, "_require_guard_installation", lambda: events.append("guard-entry"))
    monkeypatch.setattr(runtime, "_require_fresh_process", lambda: events.append("fresh"))
    monkeypatch.setattr(runtime, "_activate_frontend", lambda: events.append("activate") or (jt, object()))
    monkeypatch.setattr(runtime, "_runtime_contracts", lambda *args: events.append("contracts") or {"ok": True})
    monkeypatch.setattr(serve, "_child_pythonpath", lambda owner: events.append("child-path") or "/shim:/backend:/adapter")
    def parse(*args):
        events.append("official-args")
        assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
        assert os.environ["VLLM_PLUGINS"] == worker.GUARD_NAME
        assert os.environ["PYTHONPATH"] == "/shim:/backend:/adapter"
        return object()
    monkeypatch.setattr(serve, "_official_args", parse)
    async def start(args, session, parent, timeout, output):
        events.append("official-server")
        assert session == os.environ["JITTOR_VLLM_SERVE_SESSION"]
        assert parent == os.getpid() == int(os.environ["JITTOR_VLLM_SERVE_PARENT_PID"])
        return {"phase": "stopped", "fixture_only": True}
    monkeypatch.setattr(serve, "_serve_verified", start)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "original")
    result = serve.serve("/local/model", experimental=True)
    assert result["fixture_only"]
    assert events == ["doctor", "guard-entry", "fresh", "activate", "scope", "contracts", "child-path", "official-args", "official-server", "scope-close"]
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "original"


def test_serve_metadata_failure_precedes_activation(monkeypatch):
    monkeypatch.setattr(runtime, "doctor", lambda **kwargs: {"preflight_ok": False, "issues": ["wrong vllm version"]})
    monkeypatch.setattr(runtime, "_activate_frontend", lambda: pytest.fail("unexpected runtime import"))
    with pytest.raises(runtime.PrerequisiteError, match="wrong vllm version"):
        serve.serve("/local/model", experimental=True)


def test_worker_adapter_discovery_failure_is_fatal_without_reactivation(child, monkeypatch):
    def missing():
        raise runtime.PrerequisiteError("adapter discovery unavailable")
    monkeypatch.setattr(runtime, "_install_adapter_patches", missing)
    with pytest.raises(runtime.PrerequisiteError, match="discovery unavailable"):
        worker.bootstrap()
    assert worker._STATE is None and worker._SCOPE is None
    assert not child.events


def test_worker_rejects_a_foreign_model_parameter(child):
    worker.bootstrap()
    child.model.parameters = lambda: [SimpleNamespace(device="cuda:0", numel=lambda: 16)]
    with pytest.raises(runtime.PrerequisiteError, match="not a Jittor Var"):
        child.instance.jittor_runtime_evidence()


def test_child_resolves_parent_adapter_checkout_before_an_older_wheel(tmp_path, monkeypatch):
    from importlib.machinery import PathFinder
    shim_root, checkout, site = tmp_path / "shim", tmp_path / "checkout", tmp_path / "site-packages"
    for root, package in ((shim_root, "torch"), (checkout, "jittor_vllm"),
                          (site, "jittor_vllm"), (site, "jittor")):
        directory = root / package
        directory.mkdir(parents=True)
        (directory / "__init__.py").write_text("# import-location fixture; no execution\n")
    shim = ModuleType("jittor.compat.shim")
    shim.activation_status = lambda jt: SimpleNamespace(result={"shim_site": str(shim_root)})
    monkeypatch.setitem(sys.modules, shim.__name__, shim)
    monkeypatch.setattr(serve, "__file__", str(checkout / "jittor_vllm/serve.py"))
    monkeypatch.setattr(serve.inspect, "getfile", lambda jt: str(site / "jittor/__init__.py"))
    paths = serve._child_pythonpath(object()).split(os.pathsep)
    assert paths[:3] == [str(shim_root), str(checkout), str(site)]
    assert PathFinder.find_spec("jittor_vllm", paths).origin == str(checkout / "jittor_vllm/__init__.py")
    assert PathFinder.find_spec("jittor", paths).origin == str(site / "jittor/__init__.py")
    assert PathFinder.find_spec("torch", paths).origin == str(shim_root / "torch/__init__.py")
def test_unsafe_flash_attention_layout_is_rejected_before_bootstrap(monkeypatch):
    monkeypatch.setattr(runtime, "doctor", lambda **kwargs: pytest.fail("must reject before runtime setup"))
    with pytest.raises(runtime.PrerequisiteError, match="4-D KV cache"):
        serve.serve("/local/model", experimental=True, attention_backend="FLASH_ATTN")


def test_upstream_plugin_needs_no_wrapper_session(child, monkeypatch):
    for key in ("JITTOR_VLLM_SERVE", "JITTOR_VLLM_SERVE_SESSION", "JITTOR_VLLM_SERVE_PARENT_PID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("JITTOR_VLLM_EXPERIMENTAL_ENGINE", "1")
    worker.bootstrap()
    worker.bootstrap()
    report = child.instance.jittor_runtime_evidence()
    assert report["frontend"] == "jittor"
    assert report["session"] is None
    assert sum(event[0] == "scope" for event in child.events) == 1


@pytest.mark.parametrize("process,initial,expected", [
    ("EngineCore", 0.005, 0.0005),
    ("EngineCore_DP1", 0.005, 0.0005),
    ("EngineCore", 0.002, 0.002),
    ("MainProcess", 0.005, 0.005),
])
def test_upstream_plugin_tunes_only_default_engine_thread_interval(
        child, monkeypatch, process, initial, expected):
    monkeypatch.delenv("JITTOR_VLLM_SERVE", raising=False)
    monkeypatch.setenv("JITTOR_VLLM_EXPERIMENTAL_ENGINE", "1")
    monkeypatch.setattr(worker, "current_process", lambda: SimpleNamespace(name=process))
    interval = [initial]
    monkeypatch.setattr(sys, "getswitchinterval", lambda: interval[0])
    monkeypatch.setattr(sys, "setswitchinterval", lambda value: interval.__setitem__(0, value))
    worker.bootstrap()
    assert interval[0] == expected
    worker._close_scope()
    assert interval[0] == initial


def test_upstream_plugin_rejects_native_torch(child, monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_SERVE")
    monkeypatch.setenv("JITTOR_VLLM_EXPERIMENTAL_ENGINE", "1")
    monkeypatch.setattr(child.domain, "namespace_owner", lambda module: None)
    with pytest.raises(runtime.PrerequisiteError, match="not the active Jittor frontend"):
        worker.bootstrap()
    assert worker._STATE is None


def test_validate_workers_requires_core_api_surface_and_matches_npu_target():
    ascend_report = evidence()
    ascend_report["device"] = "npu:0"
    ascend_report["parameter_devices"] = ["npu:0"]
    assert serve._validate_workers([ascend_report], "session", 100, target="npu:0") == [ascend_report]
    with pytest.raises(runtime.PrerequisiteError, match="requested Jittor device"):
        serve._validate_workers([ascend_report], "session", 100, target="cuda:0")
    with pytest.raises(runtime.PrerequisiteError, match="requested Jittor device"):
        serve._validate_workers([evidence()], "session", 100, target="npu:0")
    missing_core_api = evidence()
    missing_core_api["runtime_checks"] = [
        item for item in missing_core_api["runtime_checks"] if item["name"] != "core_api_surface"
    ]
    with pytest.raises(runtime.PrerequisiteError, match="required runtime contracts"):
        serve._validate_workers([missing_core_api], "session", 100, target="cuda:0")


def test_cli_routes_serve_ascend_device_and_dtype(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "serve", lambda **kwargs: calls.append(kwargs) or {"fixture_only": True})
    assert cli.main(["serve", "--experimental", "--model", "/local/model",
                     "--device", "ascend", "--dtype", "bfloat16"]) == 0
    assert calls[0]["device"] == "ascend" and calls[0]["dtype"] == "bfloat16"
    assert json.loads(capsys.readouterr().out)["fixture_only"]


def test_serve_ascend_sets_acl_backend_and_passes_npu_target(monkeypatch):
    events = []
    @contextmanager
    def scope(**kwargs):
        events.append(("scope", kwargs))
        yield
        events.append(("scope-close", None))
    jt = SimpleNamespace(runtime=SimpleNamespace(scope=scope))
    monkeypatch.setattr(runtime, "doctor", lambda **kwargs: events.append(("doctor", kwargs)) or {
        "preflight_ok": True, "model": {"path": "/local/model"}})
    monkeypatch.setattr(serve, "_require_guard_installation", lambda: None)
    monkeypatch.setattr(runtime, "_require_fresh_process", lambda: None)
    monkeypatch.setattr(runtime, "_activate_frontend", lambda: (jt, object()))
    def contracts(owner, torch_mod, device, device_index):
        events.append(("contracts", device, device_index))
        assert os.environ["JT_BACKEND"] == "acl"
        assert os.environ["JITTOR_VLLM_DEVICE"] == "ascend"
        return {"ok": True, "device": "npu:0", "checks": evidence()["runtime_checks"]}
    monkeypatch.setattr(runtime, "_runtime_contracts", contracts)
    monkeypatch.setattr(serve, "_child_pythonpath", lambda owner: "/shim:/backend:/adapter")
    def parse(*args):
        events.append(("official-args", args[-1]))
        return object()
    monkeypatch.setattr(serve, "_official_args", parse)
    async def start(args, session, parent, timeout, output, target="cuda:0"):
        events.append(("official-server", target))
        return {"phase": "stopped", "target": target}
    monkeypatch.setattr(serve, "_serve_verified", start)
    result = serve.serve("/local/model", experimental=True, device="ascend", dtype="bfloat16")
    assert result["target"] == "npu:0"
    assert ("doctor", {"model": "/local/model", "device": "ascend"}) in events
    assert ("contracts", "ascend", 0) in events
    assert ("official-args", "bfloat16") in events
    assert ("official-server", "npu:0") in events


@pytest.mark.parametrize("mode", ["env_device", "jt_backend", "acl_capability"])
def test_worker_resolves_ascend_device_and_validates_npu_evidence(child, monkeypatch, mode):
    monkeypatch.delenv("JITTOR_VLLM_DEVICE", raising=False)
    monkeypatch.delenv("JT_BACKEND", raising=False)
    if mode == "env_device":
        monkeypatch.setenv("JITTOR_VLLM_DEVICE", "ascend")
    elif mode == "jt_backend":
        monkeypatch.setenv("JT_BACKEND", "acl")
    else:
        child.jt.capability = SimpleNamespace(
            accelerator=lambda name: SimpleNamespace(
                enabled=(name == "acl"), evidence={"build_backend": "acl"}
            )
        )
    seen = []
    monkeypatch.setattr(runtime, "doctor", lambda **kwargs: seen.append(("doctor", kwargs["device"])) or {
        "preflight_ok": True, "versions": {"vllm": "0.29.0"}})
    def contracts(jt_mod, torch_mod, device, device_index):
        seen.append(("contracts", device, device_index))
        return {"ok": True, "device": "npu:0", "checks": evidence()["runtime_checks"]}
    monkeypatch.setattr(runtime, "_runtime_contracts", contracts)
    npu_var = child.jt.Var()
    npu_var.device = "npu:0"
    child.model.parameters = lambda: [npu_var]
    worker.bootstrap()
    assert seen == [("doctor", "ascend"), ("contracts", "ascend", 0)]
    report = child.instance.jittor_runtime_evidence()
    assert serve._validate_workers([report], "session", 100, target="npu:0") == [report]


def test_worker_rejects_unknown_device_env(child, monkeypatch):
    for bad in ("tpu", "   "):
        monkeypatch.setenv("JITTOR_VLLM_DEVICE", bad)
        with pytest.raises(runtime.PrerequisiteError, match="JITTOR_VLLM_DEVICE"):
            worker.bootstrap()


def test_worker_explicit_cuda_backend_not_overridden_by_acl_capability(child, monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_DEVICE", raising=False)
    monkeypatch.setenv("JT_BACKEND", "cuda")
    child.jt.capability = SimpleNamespace(
        accelerator=lambda name: SimpleNamespace(
            enabled=(name == "acl"), evidence={"build_backend": "acl"}
        )
    )
    assert worker._resolve_worker_device(child.jt) == "cuda"
