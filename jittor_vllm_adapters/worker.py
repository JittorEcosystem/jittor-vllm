"""Opt-in serving worker guard and official collective-RPC evidence extension.

Import is inert: the general plugin runs only for the explicit serve session.
No framework namespace is rewritten, and a native PyTorch worker is rejected.
"""
import atexit
from contextlib import ExitStack
import os
import sys

from . import runtime

GUARD_NAME = "jittor_vllm_runtime_guard"
GUARD_ENTRY_POINT = "jittor_vllm_adapters.worker:bootstrap"
EXTENSION = "jittor_vllm_adapters.worker.RuntimeEvidenceExtension"
_STATE = None
_SCOPE = None


def _close_scope():
    global _SCOPE, _STATE
    if _SCOPE is not None:
        _SCOPE.close()
    _SCOPE = None
    _STATE = None


def bootstrap():
    """Called by vLLM in EngineCore before model construction; errors escape."""
    global _STATE, _SCOPE
    flag = os.environ.get("JITTOR_VLLM_SERVE")
    if flag in (None, "", "0"):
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
    except BaseException:
        scope.close()
        raise
    _SCOPE = scope
    _STATE = {"pid": os.getpid(), "session": session, "parent_pid": int(parent),
              "fallback_baseline": baseline, "runtime_checks": contracts["checks"],
              "versions": checks["versions"], "target": contracts["device"]}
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
        evidence = runtime._model_evidence(self.get_model(), state["target"], state["pid"])
        if evidence["fallback_count"] != state["fallback_baseline"]:
            raise runtime.PrerequisiteError("Worker observed a backend fallback during model initialization")
        evidence.update(session=state["session"], guard_pid=state["pid"],
                        parent_pid=state["parent_pid"], fallback_baseline=state["fallback_baseline"],
                        runtime_checks=state["runtime_checks"], versions=state["versions"],
                        start_method="spawn")
        return evidence
