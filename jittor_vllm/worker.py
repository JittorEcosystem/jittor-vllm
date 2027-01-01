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


def _resolve_worker_device(jt):
    explicit = os.environ.get("JITTOR_VLLM_DEVICE")
    if explicit is not None and explicit != "":
        device = explicit.strip().lower()
        if device not in ("cuda", "ascend"):
            raise runtime.PrerequisiteError(
                "JITTOR_VLLM_DEVICE must be cuda or ascend; got %r" % (explicit,)
            )
        return device
    backend = os.environ.get("JT_BACKEND", "").strip().lower()
    if backend in ("acl", "npu"):
        return "ascend"
    if backend == "cuda":
        return "cuda"
    cap_mod = getattr(jt, "capability", None)
    accel_fn = getattr(cap_mod, "accelerator", None) if cap_mod is not None else None
    if callable(accel_fn):
        try:
            acl_cap = accel_fn("acl")
            if getattr(acl_cap, "enabled", False) and (
                getattr(acl_cap, "evidence", None) or {}
            ).get("build_backend") == "acl":
                return "ascend"
        except Exception:
            pass
    return "cuda"


def _activate_worker_scope(jt, torch, checks, *, error_prefix, session,
                           parent_pid, extra_factory=None, device="cuda"):
    global _STATE, _SCOPE
    scope = ExitStack()
    try:
        scope.enter_context(jt.runtime.scope(use_cuda=1, device_id=0, backend_fallback="error"))
        baseline = int(jt.core.backend_fallback_count())
        contracts = runtime._runtime_contracts(jt, torch, device, 0)
        if not contracts["ok"]:
            raise runtime.PrerequisiteError(error_prefix + ": %r" % contracts["checks"])
        _configure_engine_thread_scheduling(scope)
    except BaseException:
        scope.close()
        raise
    _SCOPE = scope
    state = {"pid": os.getpid(), "session": session,
             "parent_pid": parent_pid() if callable(parent_pid) else parent_pid,
             "fallback_baseline": baseline, "runtime_checks": contracts["checks"],
             "versions": checks["versions"], "target": contracts["device"]}
    if extra_factory is not None:
        state.update(extra_factory())
    _STATE = state
    atexit.register(_close_scope)


def bootstrap():
    """Called by vLLM in EngineCore before model construction; errors escape."""
    flag = os.environ.get("JITTOR_VLLM_SERVE")
    if flag in (None, "", "0"):
        if os.environ.get("JITTOR_VLLM_EXPERIMENTAL_ENGINE") == "1":
            return _bootstrap_upstream()
        return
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
    device = _resolve_worker_device(jt)
    checks = runtime.doctor(device=device)
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("Worker installation preflight failed: " + "; ".join(checks["issues"]))
    # Torch is already active and vLLM has extended its module graph. Verify
    # ownership and the adapter registration without trying to activate again.
    runtime._install_adapter_patches()
    runtime._assert_frontend(jt, torch)
    _activate_worker_scope(
        jt, torch, checks,
        error_prefix="Worker runtime contracts failed",
        session=session, parent_pid=int(parent), device=device,
    )


def _bootstrap_upstream():
    """Verify the official launcher/API; the Torch shim must activate first."""
    # Humming's import-time background builds start CUDA subprocesses. Their
    # exit can increase free GPU memory between vLLM's profiling snapshots.
    # Keep on-demand Humming compilation available in this worker.
    os.environ["HUMMING_DISABLE_PARALLEL_BUILD"] = "1"
    jt, torch = sys.modules.get("jittor"), sys.modules.get("torch")
    if jt is None or torch is None:
        raise runtime.PrerequisiteError("Install the Jittor Torch shim before launching vLLM")
    runtime._assert_frontend(jt, torch)
    if _STATE is not None:
        if _STATE["pid"] != os.getpid():
            raise runtime.PrerequisiteError("Inherited Jittor runtime state; use spawn workers")
        return
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        raise runtime.PrerequisiteError("Set VLLM_WORKER_MULTIPROC_METHOD=spawn")
    device = _resolve_worker_device(jt)
    checks = runtime.doctor(device=device)
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("; ".join(checks["issues"]))
    runtime._install_adapter_patches()
    _activate_worker_scope(
        jt, torch, checks,
        error_prefix="Runtime contracts failed",
        session=None, parent_pid=os.getppid, device=device,
        extra_factory=lambda: {
            "start_method": (
                "in_process"
                if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
                else "spawn"
            )
        },
    )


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
        evidence = runtime._model_evidence(self.get_model(), state["target"], state["pid"])
        if evidence["fallback_count"] != state["fallback_baseline"]:
            raise runtime.PrerequisiteError("Worker observed a backend fallback during model initialization")
        evidence.update(session=state["session"], guard_pid=state["pid"],
                        parent_pid=state["parent_pid"], fallback_baseline=state["fallback_baseline"],
                        runtime_checks=state["runtime_checks"], versions=state["versions"],
                        start_method=state.get("start_method", "spawn"))
        return evidence
