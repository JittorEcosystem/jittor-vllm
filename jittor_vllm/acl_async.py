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


def _receipt_json_value(value, ancestors=()):
    """Keep JSON receipts intact; describe malformed values without calling repr."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        import math
        return value if math.isfinite(value) else {"unserializable_float": str(value)}
    if isinstance(value, (dict, list, tuple)):
        if id(value) in ancestors:
            return {"unserializable": "cycle"}
        if len(ancestors) >= 40:
            return {"unserializable": "depth"}
        ancestors = (*ancestors, id(value))
        if isinstance(value, dict):
            return {key if isinstance(key, str) else "<key:%s>" % type(key).__name__:
                    _receipt_json_value(item, ancestors) for key, item in value.items()}
        return [_receipt_json_value(item, ancestors) for item in value]
    return {"unserializable_type": type(value).__module__ + "." + type(value).__name__}


def _reject_reports(message, reports, checks, errors, parent_versions, cause=None):
    from .runtime import PrerequisiteError
    # Carry the complete diagnostic through the existing exception/log channel.
    # A new output path or its permissions must never become an admission gate.
    payload = dict(reports=reports, checks=checks, errors=errors,
                   parent_versions=parent_versions)
    encoded = json.dumps(_receipt_json_value(payload), sort_keys=True, allow_nan=False)
    error = PrerequisiteError(message + "; receipt=" + encoded)
    error.receipt_json = encoded
    raise error from cause


def validate_reports(reports, session, parent_pid):
    from importlib import metadata
    import sys
    from .acl_worker import admitted_devices, worker_device
    from .version_contract import acl_variant_selected, supported_version_pair
    checks, errors, parent_versions = {}, {}, {}
    if not isinstance(reports, list) or len(reports) != 1 or not isinstance(reports[0], dict):
        _reject_reports("ACL serving requires exactly one model child receipt", reports,
                        {"single_child_receipt": False}, errors, parent_versions)
    report = reports[0]
    observations, causes = {}, []

    def check(name, probe):
        try:
            checks[name] = bool(probe())
        except (KeyError, TypeError, OSError, ValueError, IndexError, AttributeError,
                RuntimeError, metadata.PackageNotFoundError) as exc:
            checks[name] = None  # Unknown is never admitted as a passed condition.
            errors[name] = type(exc).__name__ + ": " + str(exc)
            causes.append(exc)

    def observe(name, probe):
        observations[name] = probe()
        return True

    def installed_parent():
        distribution = metadata.distribution("vllm")
        module = sys.modules["vllm"]  # Authenticate the already-loaded API parent.
        root = Path(distribution.locate_file("")).resolve(strict=True)
        parent_versions.update(distribution=distribution.version, module=module.__version__,
                               source_root=str(root))
        observations.update(parent_root=root)
        return True

    check("parent_installation", installed_parent)
    check("parent_version_pair", lambda: supported_version_pair(
        parent_versions["distribution"], parent_versions["module"],
        acl_mode=acl_variant_selected()))
    check("parent_sources", lambda: verify_sources(observations["parent_root"]) is None)
    check("child_version_pair", lambda: supported_version_pair(
        report["versions"]["vllm"], parent_versions["module"],
        acl_mode=acl_variant_selected()))
    check("child_distribution_matches_parent", lambda:
          report["versions"]["vllm"] == parent_versions["distribution"])
    check("live_child", lambda: observe("live", lambda: process_identity(report["pid"])))
    check("live_parent", lambda: observe("parent", lambda: process_identity(parent_pid)))
    check("allocation", lambda: observe("allocation", lambda:
          (worker_device(0), admitted_devices()[0])))
    probes = {
        "core_source_current": lambda: report["core_identity"]["source_current"] is True,
        "core_backend": lambda: report["core_identity"]["backend"] == "acl",
        "core_sha256": lambda: hashlib.sha256(Path(report["core_identity"]["path"]).read_bytes()).hexdigest() == report["core_identity"]["sha256"],
        "stamp_sha256": lambda: hashlib.sha256(Path(report["core_identity"]["stamp_path"]).read_bytes()).hexdigest() == report["core_identity"]["stamp_sha256"],
        "child_pid_type": lambda: type(report["pid"]) is int,
        "child_is_not_parent": lambda: report["pid"] != parent_pid,
        "live_uid": lambda: observations["live"]["uid"] == os.getuid(),
        "child_start_ticks": lambda: observations["live"]["start_ticks"] == report["start_ticks"],
        "reported_uid": lambda: report["uid"] == observations["live"]["uid"],
        "guard_pid": lambda: report["guard_pid"] == report["pid"],
        "parent_pid": lambda: report["parent_pid"] == parent_pid,
        "parent_start_ticks": lambda: observations["parent"]["start_ticks"] == report["parent_start_ticks"],
        "session": lambda: report["session"] == session,
        "start_method": lambda: report["start_method"] == "spawn",
        "physical_backend": lambda: report["physical_backend"] == "acl",
        "frontend": lambda: report["frontend"] == "jittor",
        "device": lambda: report["device"] == "npu:%d" % observations["allocation"][0],
        "api_target": lambda: report["api_target"] == "cuda:%d" % observations["allocation"][0],
        "parameter_devices": lambda: report["parameter_devices"] == [report["device"]],
        "parameter_count": lambda: type(report["parameter_count"]) is int and report["parameter_count"] > 0,
        "parameters_are_jittor_vars": lambda: report["parameters_are_jittor_vars"] is True,
        "model_class": lambda: isinstance(report["model_class"], str) and bool(report["model_class"]),
        "mapping_backend": lambda: report["acl_mapping"]["backend"] == "acl",
        "mapping_api_device": lambda: report["acl_mapping"]["api_device_type"] == "cuda",
        "mapping_user_device": lambda: report["acl_mapping"]["user_device"] == observations["allocation"][0],
        "mapping_physical_device": lambda: report["acl_mapping"]["physical_device"] == observations["allocation"][1],
        "parameter_physical_device": lambda: report["parameter_acl_identity"]["physical_device"] == observations["allocation"][1],
        "parameter_user_device": lambda: report["parameter_acl_identity"]["user_device"] == observations["allocation"][0],
        "parameter_backend": lambda: report["parameter_acl_identity"]["backend"] == "acl",
        "parameter_location": lambda: report["parameter_acl_identity"]["location"] == "device",
        "parameter_placement": lambda: report["parameter_acl_identity"]["placement_backend"] == 2,
        "parameter_tensor_device": lambda: report["parameter_acl_identity"]["tensor_device_id"] == observations["allocation"][0],
        "fallback_types": lambda: type(report["fallback_baseline"]) is int and type(report["fallback_count"]) is int,
        "zero_fallback": lambda: report["fallback_baseline"] == report["fallback_count"] == 0,
        "runtime_check_count": lambda: len(report["runtime_checks"]) == 5,
        "runtime_check_names": lambda: {c["name"] for c in report["runtime_checks"]} == {
            "device_execution", "accelerator_memory_info", "int32_cumsum",
            "noncontiguous_dtype_view", "backend_fallback"},
        "runtime_check_statuses": lambda: all(c["status"] == "passed" for c in report["runtime_checks"]),
    }
    for name, probe in probes.items():
        check(name, probe)
    if not all(value is True for value in checks.values()):
        _reject_reports("ACL Worker identity/runtime/physical parameter receipt failed",
                        reports, checks, errors, parent_versions, causes[0] if causes else None)
    return reports
