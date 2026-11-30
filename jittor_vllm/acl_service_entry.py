"""Guard the original public vLLM service context via the owned patch API."""
from contextlib import asynccontextmanager
from functools import wraps
import inspect
import json
import os
from types import CodeType
from pathlib import Path
from . import acl_async, runtime


def _original_client_source(original):
    from importlib.metadata import distribution
    actual = inspect.unwrap(original)
    source = Path(distribution("vllm").locate_file(
        "vllm/entrypoints/launchers/api_server/entry.py")).resolve(strict=True)
    if (actual.__code__.co_name != "build_async_engine_client"
            or Path(actual.__code__.co_filename).resolve(strict=True) != source):
        raise runtime.PrerequisiteError("Original vLLM service context has a foreign implementation")
    expected = next(value for value in compile(source.read_bytes(), actual.__code__.co_filename,
        "exec", dont_inherit=True).co_consts
        if isinstance(value, CodeType) and value.co_name == "build_async_engine_client")
    if actual.__code__ != expected:
        raise runtime.PrerequisiteError("Original vLLM service context bytecode changed")


def guard_client(module):
    if not acl_async.selected():
        return False
    from importlib.metadata import distribution
    from jittor.compat.transaction import set_attr
    acl_async.verify_sources(distribution("vllm").locate_file(""))
    original = module.build_async_engine_client
    if getattr(original, "_jittor_acl_guarded_client", False):
        return False
    _original_client_source(original)

    @asynccontextmanager
    @wraps(original)
    async def guarded(*args, **kwargs):
        acl_async.require_environment()
        session, parent = acl_async.validate_identity()
        async with original(*args, **kwargs) as client:
            reports = await client.collective_rpc("jittor_runtime_evidence",
                timeout=float(os.environ.get("JITTOR_VLLM_SERVE_HANDSHAKE_TIMEOUT", "120")))
            acl_async.validate_reports(reports, session, parent["pid"])
            evidence = {"phase": "original_service_worker_verified",
                        "session": session, "api_parent_pid": parent["pid"], "workers": reports}
            output = os.environ.get("JITTOR_VLLM_SERVE_EVIDENCE")
            if output:
                destination = Path(output)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
            print(json.dumps(evidence), flush=True)
            yield client
    guarded._jittor_acl_guarded_client = True
    set_attr(module, "build_async_engine_client", guarded)
    return True


PATCHES = {"vllm.entrypoints.launchers.api_server.entry": guard_client}
