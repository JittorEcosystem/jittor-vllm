"""Bounded ACL EngineCore spawn admission and independently checked receipts.

The original vLLM AsyncMP transport, scheduler, Worker, model and warmup run.
This module owns only launch identity and the real child runtime handshake.
"""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import uuid

FLAG = "JITTOR_VLLM_ACL_HTTP"
SESSION = "JITTOR_VLLM_SERVE_SESSION"
PARENT = "JITTOR_VLLM_SERVE_PARENT_PID"
PARENT_TICKS = "JITTOR_VLLM_ACL_HTTP_PARENT_TICKS"
SOURCES = {
    "vllm/model_executor/models/registry.py": "fef8293fe19cef01768a4c5bd8adc05e120202f1c1597eb264d090672894fbd7",
    'vllm/entrypoints/cli/serve.py': '1eacebf2b301302d91e4244a7c3846cb5954778a49e0f3a6789216b2751697e0',
    'vllm/entrypoints/cli/main.py': '70f8b27493fd62b8675434b08a90c7379a8c4732a68b505fd08b43c35c60ecbb',
    "vllm/v1/engine/core_client.py": "969832582303057621f5c3ced4561a6bcc2ecc73d4d79b4dd97da0e84cb43e6c",
    "vllm/v1/engine/core.py": "f990e260cebf0826d08cfd30955c0c7a85b9af00504841b91759ca5bc7b036f6",
    "vllm/v1/engine/utils.py": "d09f86b107b3c63b62f40a6590036be5b711778ea997fc5a6af6de94fdd2ccd3",
    "vllm/entrypoints/launchers/api_server/entry.py": "db689f8486e5d2c9eb59d347e03a27ce837d014f8d3d7f84d55a0e382813ca84",
    "vllm/v1/executor/uniproc_executor.py": "3cb039b80fe9b03dc1122f93c1f8a4098ef1355104b317ff6df25358f4349494",
}


def selected(environment=None):
    env = os.environ if environment is None else environment
    return (env.get(FLAG) == "1" and env.get("JT_BACKEND") == "acl"
            and env.get("JITTOR_VLLM_PLATFORM") == "acl")


def process_identity(pid=None):
    """Read kernel identity without importing any tensor runtime."""
    pid = os.getpid() if pid is None else pid
    if type(pid) is not int or pid <= 0:
        raise ValueError("Expected a positive process PID")
    root = Path("/proc") / str(pid)
    stat = (root / "stat").read_text()
    fields = stat[stat.rindex(")") + 2:].split()
    return {"pid": pid, "uid": root.stat().st_uid, "start_ticks": int(fields[19])}


def require_environment(environment=None):
    env = os.environ if environment is None else environment
    expected = {FLAG: "1", "JT_BACKEND": "acl", "JITTOR_VLLM_PLATFORM": "acl",
                "JITTOR_VLLM_ACL_GREEDY_ENGINE": "1",
                "VLLM_USE_V2_MODEL_RUNNER": "0", "VLLM_ENABLE_V1_MULTIPROCESSING": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "JITTOR_VLLM_EXPERIMENTAL_ENGINE": "1"}
    from . import acl_pooling_engine
    pooling = acl_pooling_engine.selected(env)
    basic = env.get("JITTOR_VLLM_ACL_BASIC_ENGINE") == "1"
    if pooling == basic:
        raise RuntimeError("ACL HTTP requires exactly one explicit basic or pooling model profile")
    if pooling and env.get("JITTOR_VLLM_ACL_TENSORIZER") == "1":
        raise RuntimeError("ACL HTTP pooling does not admit the separate OPT Tensorizer profile")
    if any(env.get(key) != value for key, value in expected.items()):
        raise RuntimeError("ACL HTTP requires explicit one-device V1 spawn/uni execution")
    if env.get("JITTOR_VLLM_SERVE") not in (None, "", "0", "1"):
        raise RuntimeError("Invalid serving selection")
    if env.get("JITTOR_VLLM_ACL_PRIVATE_GENERATOR") == "1":
        raise RuntimeError("ACL HTTP initial profile does not admit the separate private RNG stack")
    from .acl_worker import admitted_devices
    if len(admitted_devices()) != 1:
        raise RuntimeError("ACL HTTP requires exactly one admitted physical device")


def prepare_identity():
    require_environment()
    keys = (SESSION, PARENT, PARENT_TICKS)
    if not any(key in os.environ for key in keys):
        if multiprocessing.current_process().name != "MainProcess":
            raise RuntimeError("A spawned worker cannot invent its API parent identity")
        parent = process_identity()
        os.environ.update({SESSION: uuid.uuid4().hex, PARENT: str(parent["pid"]),
                           PARENT_TICKS: str(parent["start_ticks"])})
    validate_identity()
    return {key: os.environ[key] for key in keys}


def _identity_parent():
    session, pid, ticks = (os.environ.get(key, "") for key in (SESSION, PARENT, PARENT_TICKS))
    if (len(session) != 32 or any(c not in "0123456789abcdef" for c in session)
            or not pid.isascii() or not pid.isdecimal()
            or not ticks.isascii() or not ticks.isdecimal()):
        raise RuntimeError("ACL HTTP parent/session identity is missing or malformed")
    parent = process_identity(int(pid))
    if parent["uid"] != os.getuid() or parent["start_ticks"] != int(ticks):
        raise RuntimeError("ACL HTTP API parent was replaced or belongs to another UID")
    return session, parent


def validate_identity():
    session, parent = _identity_parent()
    if os.getpid() != parent["pid"] and (
            os.getppid() != parent["pid"]
            or multiprocessing.get_start_method(allow_none=True) != "spawn"):
        raise RuntimeError("ACL EngineCore must be a fresh spawn child of the API parent")
    return session, parent


def registry_inspection():
    """Authenticate the original exec-based architecture inspector, not a Worker.

    vLLM uses subprocess.run(python -m registry), not multiprocessing.spawn.
    This role cannot acquire a Worker scope or attest for an EngineCore.
    """
    import inspect
    from importlib import metadata
    import sys
    from types import CodeType
    target = "vllm.model_executor.models.registry"
    main = sys.modules.get("__main__")
    spec = getattr(main, "__spec__", None)
    if getattr(spec, "name", None) != target:
        return False
    require_environment()
    _, parent = _identity_parent()
    if os.getpid() == parent["pid"] or os.getppid() != parent["pid"]:
        raise RuntimeError("ACL registry must be an actual child of the authenticated API parent")
    root = Path(metadata.distribution("vllm").locate_file("")).resolve(strict=True)
    verify_sources(root)
    path = (root / "vllm/model_executor/models/registry.py").resolve(strict=True)
    loader = getattr(main, "__loader__", None)
    if (not callable(getattr(loader, "get_filename", None))
            or Path(loader.get_filename(target)).resolve(strict=True) != path
            or Path(main.__file__).resolve(strict=True) != path
            or Path(spec.origin).resolve(strict=True) != path):
        raise RuntimeError("ACL registry source/loader owner changed")
    expected = [str(Path(sys.executable).resolve(strict=True)), "-m", target]
    actual = [os.fsdecode(x) for x in Path("/proc/self/cmdline").read_bytes().split(b"\0") if x]
    recorded = list(sys.orig_argv)
    for argv in (actual, recorded):
        if (len(argv) != 3 or argv[1:] != expected[1:]
                or str(Path(argv[0]).resolve(strict=True)) != expected[0]):
            raise RuntimeError("ACL registry is not the original exec command")
    source = path.read_bytes()
    compiled = compile(source, str(path), "exec", dont_inherit=True)
    original_code = next(x for x in compiled.co_consts
                         if isinstance(x, CodeType) and x.co_name == "_run")
    entry = getattr(main, "_run", None)
    if (not inspect.isfunction(entry) or entry.__code__ != original_code
            or entry.__globals__ is not vars(main)):
        raise RuntimeError("ACL registry entry callable changed")
    frame = inspect.currentframe()
    active = False
    try:
        while frame is not None:
            if frame.f_code is entry.__code__ and frame.f_globals is vars(main):
                active = True
                break
            frame = frame.f_back
    finally:
        del frame
    if not active:
        raise RuntimeError("ACL registry is outside its original inspection entry")
    return True


def verify_sources(root):
    root = Path(root).resolve(strict=True)
    for relative, expected in SOURCES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("ACL AsyncMP source changed: " + relative)


def configure(config):
    """Use public vLLM configuration fields; never replace Worker/warmup."""
    from importlib import metadata
    from .worker import EXTENSION
    prepare_identity()
    verify_sources(metadata.distribution("vllm").locate_file(""))
    parallel = config.parallel_config
    if (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
            parallel.data_parallel_size) != (1, 1, 1):
        raise RuntimeError("ACL HTTP does not admit distributed model execution")
    if parallel.worker_extension_cls not in ("", None, EXTENSION):
        raise RuntimeError("ACL HTTP cannot replace a foreign Worker extension")
    parallel.worker_extension_cls = EXTENSION


def core_receipt(jt):
    """Read the actual loaded compiler's checked binary/stamp provenance."""
    if not jt.compiler.core_build_is_current():
        raise RuntimeError("Worker Core is stale for its installed source")
    core = Path(jt.compiler.core_output_path).resolve(strict=True)
    stamp = Path(jt.compiler.core_build_stamp_path()).resolve(strict=True)
    return {"path": str(core), "sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
            "stamp_path": str(stamp), "stamp_sha256": hashlib.sha256(stamp.read_bytes()).hexdigest(),
            "backend": jt.compiler.build_config.backend, "source_current": True}


def bootstrap():
    """Verify the original process role; scope only an actual EngineCore."""
    from contextlib import ExitStack
    import atexit
    import sys
    from . import runtime, worker
    from .acl_worker import worker_device
    require_environment()
    if registry_inspection():
        jt, torch = sys.modules.get("jittor"), sys.modules.get("torch")
        if jt is None or torch is None:
            raise runtime.PrerequisiteError("ACL registry must activate the original Jittor shim")
        runtime._assert_frontend(jt, torch)
        # General plugins also run in this metadata-only inspector. It cannot
        # install model runtime state or emit a false EngineCore receipt.
        return
    prepare_identity()
    session, parent = validate_identity()
    jt, torch = sys.modules.get("jittor"), sys.modules.get("torch")
    if jt is None or torch is None:
        raise runtime.PrerequisiteError("ACL EngineCore must activate the original Jittor shim")
    runtime._assert_frontend(jt, torch)
    if os.getpid() == parent["pid"]:
        return  # Parent cannot attest for the model child.
    if worker._STATE is not None:
        if (worker._STATE["pid"] != os.getpid() or worker._STATE["session"] != session):
            raise runtime.PrerequisiteError("ACL EngineCore inherited foreign runtime state")
        return
    from .acl_platform import device_identity
    checks = runtime.doctor(device="npu")
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("; ".join(checks["issues"]))
    runtime._install_adapter_patches()
    ordinal = worker_device(0)
    scope = ExitStack()
    try:
        scope.enter_context(jt.runtime.scope(use_cuda=1, device_id=ordinal, backend_fallback="error"))
        baseline = int(jt.core.backend_fallback_count())
        if baseline != 0:
            raise runtime.PrerequisiteError("ACL initialization observed backend fallback")
        contracts = runtime._runtime_contracts(jt, torch, "npu", ordinal)
        if not contracts["ok"]:
            raise runtime.PrerequisiteError("ACL child runtime contracts failed: %r" % contracts["checks"])
        mapping = device_identity(ordinal)
        core = core_receipt(jt)
    except BaseException:
        scope.close()
        raise
    worker._SCOPE = scope
    worker._STATE = dict(process_identity(), session=session, parent_pid=parent["pid"],
                        parent_start_ticks=parent["start_ticks"], fallback_baseline=baseline,
                        runtime_checks=contracts["checks"], versions=checks["versions"],
                        target="npu:%d" % ordinal, api_target="cuda:%d" % ordinal,
                        acl_mapping=mapping, start_method="spawn", physical_backend="acl",
                        core_identity=core)
    atexit.register(worker._close_scope)


def model_evidence(model, jt, torch, state):
    """Verify real resident parameters; a string or context alone is insufficient."""
    from . import runtime
    from .acl_doctor import checked_tensor, parameter_diagnostic
    runtime._assert_frontend(jt, torch)
    jt.sync_all(True)
    parameters, devices = 0, set()
    identities = []
    for index, parameter in enumerate(model.parameters()):
        try:
            identity = checked_tensor(jt, torch, parameter,
                                      user_device=state["acl_mapping"]["user_device"],
                                      allow_parameter=True)
        except Exception as error:
            diagnostic = dict(parameter_diagnostic(parameter), parameter_index=index)
            raise runtime.PrerequisiteError(
                "ACL model parameter rejected: %s; parameter=%s" %
                (error, json.dumps(diagnostic, sort_keys=True))) from error
        if identity["physical_device"] != state["acl_mapping"]["physical_device"]:
            raise runtime.PrerequisiteError("ACL model parameter physical device changed")
        parameters += int(parameter.numel())
        devices.add(str(parameter.device))
        if not identities:
            identities.append(identity)
    if not parameters or devices != {state["target"]}:
        raise runtime.PrerequisiteError("ACL model has no correctly resident parameters")
    return dict(pid=os.getpid(), frontend="jittor", device=state["target"],
                parameter_count=parameters, parameter_devices=sorted(devices),
                parameters_are_jittor_vars=True,
                model_class=type(model).__module__ + "." + type(model).__name__,
                fallback_count=int(jt.core.backend_fallback_count()),
                parameter_acl_identity=identities[0])


def validate_reports(reports, session, parent_pid):
    from .acl_worker import admitted_devices, worker_device
    from .runtime import PrerequisiteError
    if not isinstance(reports, list) or len(reports) != 1 or not isinstance(reports[0], dict):
        raise PrerequisiteError("ACL serving requires exactly one model child receipt")
    report = reports[0]
    try:
        live = process_identity(report["pid"])
        mapping = report["acl_mapping"]
        core = report["core_identity"]
        core_good = (core["source_current"] is True and core["backend"] == "acl"
                     and hashlib.sha256(Path(core["path"]).read_bytes()).hexdigest() == core["sha256"]
                     and hashlib.sha256(Path(core["stamp_path"]).read_bytes()).hexdigest() == core["stamp_sha256"])
        user, physical = worker_device(0), admitted_devices()[0]
        expected_checks = {"device_execution", "accelerator_memory_info", "int32_cumsum",
                           "noncontiguous_dtype_view", "backend_fallback"}
        checks = report["runtime_checks"]
        good = (
            core_good and type(report["pid"]) is int and report["pid"] != parent_pid
            and live["uid"] == os.getuid() and live["start_ticks"] == report["start_ticks"]
            and report["uid"] == live["uid"] and report["guard_pid"] == report["pid"]
            and report["parent_pid"] == parent_pid
            and process_identity(parent_pid)["start_ticks"] == report["parent_start_ticks"]
            and report["session"] == session and report["start_method"] == "spawn"
            and report["physical_backend"] == "acl" and report["frontend"] == "jittor"
            and report["device"] == "npu:%d" % user
            and report["api_target"] == "cuda:%d" % user
            and report["parameter_devices"] == [report["device"]]
            and type(report["parameter_count"]) is int and report["parameter_count"] > 0
            and report["parameters_are_jittor_vars"] is True
            and isinstance(report["model_class"], str) and bool(report["model_class"])
            and mapping["backend"] == "acl" and mapping["api_device_type"] == "cuda"
            and mapping["user_device"] == user and mapping["physical_device"] == physical
            and report["parameter_acl_identity"]["physical_device"] == physical
            and report["parameter_acl_identity"]["user_device"] == user
            and report["parameter_acl_identity"]["backend"] == "acl"
            and report["parameter_acl_identity"]["location"] == "device"
            and report["parameter_acl_identity"]["placement_backend"] == 2
            and report["parameter_acl_identity"]["tensor_device_id"] == user
            and type(report["fallback_baseline"]) is int and type(report["fallback_count"]) is int
            and report["fallback_baseline"] == report["fallback_count"] == 0
            and len(checks) == len(expected_checks)
            and {c["name"] for c in checks} == expected_checks
            and all(c["status"] == "passed" for c in checks)
            and report["versions"]["vllm"] == "0.29.0"
        )
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise PrerequisiteError("ACL Worker receipt is incomplete or no longer live") from exc
    if not good:
        raise PrerequisiteError("ACL Worker identity/runtime/physical parameter receipt failed")
    return reports
