"""Runtime guard shared by official vLLM entry points and legacy validation.

The Torch shim activates first; this plugin verifies ownership and runtime
contracts. Import is inert. Native Torch is never replaced by this plugin.
"""
import atexit
from contextlib import ExitStack
from multiprocessing import current_process
import os
import sys

from . import runtime

GUARD_NAME = "jittor_vllm_runtime_guard"
GUARD_ENTRY_POINT = "jittor_vllm.worker:bootstrap"
EXTENSION = "jittor_vllm.worker.RuntimeEvidenceExtension"
_STATE = None
_SCOPE = None


def _close_scope():
    global _SCOPE, _STATE
    if _SCOPE is not None:
        _SCOPE.close()
    _SCOPE = None
    _STATE = None


def _configure_engine_thread_scheduling(scope):
    """Allow vLLM's socket threads to run during Python-heavy submission."""
    name = current_process().name
    if name != "EngineCore" and not (
            name.startswith("EngineCore_DP") and name.removeprefix("EngineCore_DP").isdigit()):
        return
    previous = sys.getswitchinterval()
    if previous != 0.005:
        return
    interval = 0.0005
    sys.setswitchinterval(interval)

    def restore():
        if sys.getswitchinterval() == interval:
            sys.setswitchinterval(previous)

    scope.callback(restore)


def bootstrap():
    """Called by vLLM in EngineCore before model construction; errors escape."""
    global _STATE, _SCOPE
    from . import acl_async
    if acl_async.selected():
        return acl_async.bootstrap()
    flag = os.environ.get("JITTOR_VLLM_SERVE")
    if flag in (None, "", "0"):
        if os.environ.get("JITTOR_VLLM_EXPERIMENTAL_ENGINE") == "1":
            return _bootstrap_upstream()
        return
    if os.environ.get("JITTOR_VLLM_PLATFORM") == "acl":
        raise runtime.PrerequisiteError("ACL candidate is limited to count/attention; model and serve execution are blocked")
    if flag != "1":
        raise runtime.PrerequisiteError("JITTOR_VLLM_SERVE must be 0 or 1")
    session = os.environ.get("JITTOR_VLLM_SERVE_SESSION")
    parent = os.environ.get("JITTOR_VLLM_SERVE_PARENT_PID", "")
    if not session or not parent.isdigit():
        raise runtime.PrerequisiteError("Serving worker has no explicit parent/session identity")
    jt, torch = sys.modules.get("jittor"), sys.modules.get("torch")
    if jt is None or torch is None:
        raise runtime.PrerequisiteError("Worker's first Torch import did not bootstrap the Jittor shim")
    runtime._assert_frontend(jt, torch)
    if os.getpid() == int(parent):
        return  # Parent has its own preflight; it cannot attest for a model worker.
    if _STATE is not None:
        if _STATE["session"] != session or _STATE["pid"] != os.getpid():
            raise runtime.PrerequisiteError("Cannot reuse serving state inherited from another process/session")
        return
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        raise runtime.PrerequisiteError("Serving workers require spawn, not inherited CUDA state")
    checks = runtime.doctor(device="cuda")
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("Worker installation preflight failed: " + "; ".join(checks["issues"]))
    # Torch is already active and vLLM has extended its module graph. Verify
    # ownership and the adapter registration without trying to activate again.
    runtime._install_adapter_patches()
    runtime._assert_frontend(jt, torch)
    scope = ExitStack()
    try:
        scope.enter_context(jt.runtime.scope(use_cuda=1, device_id=0, backend_fallback="error"))
        baseline = int(jt.core.backend_fallback_count())
        contracts = runtime._runtime_contracts(jt, torch, "cuda", 0)
        if not contracts["ok"]:
            raise runtime.PrerequisiteError("Worker runtime contracts failed: %r" % contracts["checks"])
        _configure_engine_thread_scheduling(scope)
    except BaseException:
        scope.close()
        raise
    _SCOPE = scope
    _STATE = {"pid": os.getpid(), "session": session, "parent_pid": int(parent),
              "fallback_baseline": baseline, "runtime_checks": contracts["checks"],
              "versions": checks["versions"], "target": contracts["device"]}
    atexit.register(_close_scope)


def _bootstrap_upstream():
    """Verify the official launcher/API; the Torch shim must activate first."""
    global _STATE, _SCOPE
    # Humming's import-time background builds start CUDA subprocesses. Their
    # exit can increase free GPU memory between vLLM's profiling snapshots.
    # Keep on-demand Humming compilation available in this worker.
    os.environ["HUMMING_DISABLE_PARALLEL_BUILD"] = "1"
    jt, torch = sys.modules.get("jittor"), sys.modules.get("torch")
    if jt is None or torch is None:
        raise runtime.PrerequisiteError("Install the Jittor Torch shim before launching vLLM")
    runtime._assert_frontend(jt, torch)
    from .cpu_generation import selected as causal_selected
    cpu_causal = causal_selected()
    cpu_pooling = os.environ.get("JITTOR_VLLM_CPU_POOLING_ENGINE") == "1"
    cpu_profile = cpu_pooling or cpu_causal
    if cpu_causal:
        from .cpu_generation import frontend
        frontend()
    if cpu_pooling:
        from . import cpu_pooling_metadata, cpu_linear
        if not cpu_pooling_metadata.selected():
            raise runtime.PrerequisiteError("CPU pooling requires its explicit CPU/Jina profile")
        cpu_linear.frontend()
        if jt.flags.auto_graph_replay:
            raise runtime.PrerequisiteError("CPU pooling requires eager execution without graph replay")
    if _STATE is not None:
        if cpu_profile and _STATE["target"] != "cpu":
            raise runtime.PrerequisiteError("CPU worker cannot reuse another device's guard")
        if _STATE["pid"] != os.getpid():
            raise runtime.PrerequisiteError("Inherited Jittor runtime state; use spawn workers")
        return
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        raise runtime.PrerequisiteError("Set VLLM_WORKER_MULTIPROC_METHOD=spawn")
    from .version_contract import acl_variant_selected
    requested = "cpu" if cpu_profile else ("npu" if acl_variant_selected() else "cuda")
    if os.environ.get("JITTOR_VLLM_PLATFORM") == "acl" and requested != "npu":
        raise runtime.PrerequisiteError("ACL platform requires JT_BACKEND=acl")
    checks = runtime.doctor(device=requested)
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("; ".join(checks["issues"]))
    runtime._install_adapter_patches()
    scope = ExitStack()
    try:
        index = int(jt.core.current_device()) if requested == "npu" else 0
        if cpu_profile:
            scope.enter_context(jt.runtime.scope(use_cuda=0, backend_fallback="error"))
        else:
            scope.enter_context(jt.runtime.scope(use_cuda=1, device_id=index, backend_fallback="error"))
        baseline = int(jt.core.backend_fallback_count())
        if requested == "npu" and baseline != 0:
            raise runtime.PrerequisiteError("ACL initialization already observed backend fallback")
        if cpu_profile and baseline != 0:
            raise runtime.PrerequisiteError("CPU worker initialization observed backend fallback")
        contracts = runtime._runtime_contracts(jt, torch, requested, index)
        if not contracts["ok"]:
            raise runtime.PrerequisiteError("Runtime contracts failed: %r" % contracts["checks"])
        _configure_engine_thread_scheduling(scope)
    except BaseException:
        scope.close()
        raise
    _SCOPE = scope
    _STATE = {"pid": os.getpid(), "session": None, "parent_pid": os.getppid(),
              "fallback_baseline": baseline, "runtime_checks": contracts["checks"],
              "versions": checks["versions"], "target": contracts["device"],
              "start_method": "in_process" if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0" else "spawn"}
    atexit.register(_close_scope)


class RuntimeEvidenceExtension:
    """Added by vLLM's --worker-extension-cls; does not replace the worker."""

    def jittor_runtime_evidence(self):
        state = _STATE
        if state is None or _SCOPE is None or state["pid"] != os.getpid():
            raise runtime.PrerequisiteError("The model worker did not execute its required serving guard")
        if state["session"] != os.environ.get("JITTOR_VLLM_SERVE_SESSION"):
            raise runtime.PrerequisiteError("Worker serving session changed")
        jt = sys.modules.get("jittor")
        if jt is None or jt.runtime.backend_fallback != "error":
            raise runtime.PrerequisiteError("Worker's fail-closed backend policy is no longer active")
        if state.get("physical_backend") == "acl":
            from . import acl_async
            acl_async.validate_identity()
            evidence = acl_async.model_evidence(self.get_model(), jt, sys.modules["torch"], state)
        else:
            evidence = runtime._model_evidence(self.get_model(), state["target"], state["pid"])
        if evidence["fallback_count"] != state["fallback_baseline"]:
            raise runtime.PrerequisiteError("Worker observed a backend fallback during model initialization")
        evidence.update(session=state["session"], guard_pid=state["pid"],
                        parent_pid=state["parent_pid"], fallback_baseline=state["fallback_baseline"],
                        runtime_checks=state["runtime_checks"], versions=state["versions"],
                        start_method=state.get("start_method", "spawn"))
        if state.get("physical_backend") == "acl":
            evidence.update({key: state[key] for key in (
                "uid", "start_ticks", "parent_start_ticks", "api_target",
                "acl_mapping", "physical_backend", "core_identity")})
        return evidence
