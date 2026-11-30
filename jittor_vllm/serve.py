"""Verified launch glue for vLLM 0.29's official OpenAI-compatible server.

The upstream async client owns EngineCore, model loading and request lifetime;
upstream build_and_serve owns HTTP. This module verifies spawned workers before
handing that client to the official server. Importing it never starts a runtime.
"""
import asyncio
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import uuid

from . import runtime
from .worker import EXTENSION, GUARD_ENTRY_POINT, GUARD_NAME


@contextmanager
def _environ(values):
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


def _require_guard_installation():
    entries = runtime.metadata.entry_points()
    if hasattr(entries, "select"):
        found = list(entries.select(group="vllm.general_plugins", name=GUARD_NAME))
    else:
        found = [item for item in entries.get("vllm.general_plugins", ()) if item.name == GUARD_NAME]
    if len(found) != 1 or found[0].value != GUARD_ENTRY_POINT:
        raise runtime.PrerequisiteError("Install exactly one serving guard entry point: " + GUARD_ENTRY_POINT)


def _child_pythonpath(jt):
    from jittor.compat.shim import activation_status
    status = activation_status(jt)
    result = status.result or {}
    shim = Path(result.get("shim_site") or "").expanduser().resolve()
    if not result.get("shim_site") or not (shim / "torch/__init__.py").is_file():
        raise runtime.PrerequisiteError("Frontend activation did not deploy a child-process Torch shim")
    # A source-run parent may coexist with an older wheel in the core's
    # site-packages. Preserve this adapter's actual owner before that directory.
    roots = [str(shim), str(Path(__file__).resolve().parents[1]),
             str(Path(inspect.getfile(jt)).resolve().parent.parent)]
    roots += [part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part]
    return os.pathsep.join(dict.fromkeys(roots))


def _official_args(model, host, port, max_model_len, kv_cache_memory_bytes,
                   gpu_memory_utilization, attention_backend, served_model_name,
                   skip_tokenizer_init, seed):
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    parser = make_arg_parser(FlexibleArgumentParser(description="Jittor vLLM experimental server"))
    argv = ["--model", str(model), "--host", host, "--port", str(port),
            "--dtype", "float32", "--tensor-parallel-size", "1", "--pipeline-parallel-size", "1",
            "--data-parallel-size", "1", "--api-server-count", "1", "--enforce-eager",
            "--compilation-config", json.dumps({"mode": 0}), "--max-model-len", str(max_model_len),
            "--max-num-seqs", "1", "--max-num-batched-tokens", str(max_model_len),
            "--no-enable-chunked-prefill", "--no-enable-prefix-caching", "--no-async-scheduling",
            "--disable-custom-all-reduce", "--worker-extension-cls", EXTENSION,
            "--gpu-memory-utilization", str(gpu_memory_utilization), "--seed", str(seed),
            "--attention-config", json.dumps({"backend": attention_backend})]
    if kv_cache_memory_bytes is not None:
        argv += ["--kv-cache-memory-bytes", str(kv_cache_memory_bytes)]
    if served_model_name:
        argv += ["--served-model-name", served_model_name]
    if skip_tokenizer_init:
        argv.append("--skip-tokenizer-init")
    args = parser.parse_args(argv)
    validate_parsed_serve_args(args)
    return args


def _validate_workers(reports, session, parent_pid, target="cuda:0"):
    from . import acl_async
    if acl_async.selected():
        return acl_async.validate_reports(reports, session, parent_pid)
    if not isinstance(reports, list) or len(reports) != 1:
        raise runtime.PrerequisiteError("Single-device serve requires evidence from exactly one model worker")
    for report in reports:
        if not isinstance(report, dict):
            raise runtime.PrerequisiteError("Worker evidence is not a structured record")
        pid = report.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or pid == parent_pid:
            raise runtime.PrerequisiteError("Worker evidence must come from the spawned engine, not the API parent")
        if (report.get("guard_pid") != pid or report.get("parent_pid") != parent_pid
                or report.get("session") != session or report.get("start_method") != "spawn"):
            raise runtime.PrerequisiteError("Worker guard/session identity is missing or mismatched")
        if report.get("frontend") != "jittor" or report.get("device") != target:
            raise runtime.PrerequisiteError("Worker is not executing the requested Jittor device")
        count = report.get("parameter_count")
        if (report.get("parameter_devices") != [target] or isinstance(count, bool)
                or not isinstance(count, int) or count < 1 or not isinstance(report.get("model_class"), str)
                or not report["model_class"]):
            raise runtime.PrerequisiteError("Worker has no resident model parameters on the requested device")
        baseline, current = report.get("fallback_baseline"), report.get("fallback_count")
        if (any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in (baseline, current)) or current != baseline):
            raise runtime.PrerequisiteError("Worker fallback evidence is missing or nonzero")
        checks = report.get("runtime_checks", [])
        expected = {"device_execution", "accelerator_memory_info", "int32_cumsum",
                    "noncontiguous_dtype_view", "backend_fallback"}
        if (not isinstance(checks, list) or len(checks) != len(expected)
                or any(not isinstance(check, dict) for check in checks)
                or {check.get("name") for check in checks} != expected
                or any(check.get("status") != "passed" for check in checks)):
            raise runtime.PrerequisiteError("Worker did not pass all required CUDA runtime contracts")
        if not isinstance(report.get("versions"), dict) or report["versions"].get("vllm") != runtime.ENGINE_API_VERSION:
            raise runtime.PrerequisiteError("Worker vLLM version differs from the inspected engine API")
    return reports


async def _serve_verified(args, session, parent_pid, handshake_timeout, evidence_output=None):
    from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client, build_and_serve
    from vllm.entrypoints.launchers.launcher import setup_server
    listen_address, sock = setup_server(args, reuse_port=False)
    evidence = None
    try:
        async with build_async_engine_client(args) as client:
            reports = await client.collective_rpc("jittor_runtime_evidence", timeout=handshake_timeout)
            reports = _validate_workers(reports, session, parent_pid)
            evidence = {"command": "serve", "phase": "worker_verified", "experimental": True,
                        "api_parent_pid": parent_pid, "listen_address": listen_address, "workers": reports}
            if evidence_output is not None:
                path = Path(evidence_output)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
            print(json.dumps(evidence), flush=True)
            # No server is started until every real worker passed the handshake.
            shutdown_task = await build_and_serve(client, listen_address, sock, args)
        await shutdown_task
    finally:
        sock.close()
    return dict(evidence, phase="stopped")


def serve(model, host="127.0.0.1", port=8000, max_model_len=128,
          kv_cache_memory_bytes=None, gpu_memory_utilization=0.5,
          attention_backend="TRITON_ATTN", served_model_name=None,
          skip_tokenizer_init=False, seed=0, handshake_timeout=120,
          evidence_output=None, experimental=False, load_format="auto",
          model_loader_extra_config=None):
    """Run one official async engine and HTTP frontend; never reload per request."""
    from . import acl_async
    if acl_async.selected():
        from .acl_serve import serve as acl_serve
        return acl_serve(model, host, port, max_model_len, kv_cache_memory_bytes,
                         gpu_memory_utilization, attention_backend, served_model_name,
                         skip_tokenizer_init, seed, handshake_timeout, evidence_output,
                         experimental, load_format, model_loader_extra_config)
    if load_format != "auto" or model_loader_extra_config is not None:
        raise runtime.PrerequisiteError("Explicit loaders require the selected ACL service profile")
    if not experimental:
        raise runtime.PrerequisiteError("HTTP serving is experimental; pass --experimental explicitly")
    if str(attention_backend).upper() == "FLASH_ATTN":
        raise runtime.PrerequisiteError(
            "FLASH_ATTN is not admitted: vLLM 0.29 uses a 4-D KV cache, "
            "while the legacy adapter expects 5-D; use TRITON_ATTN")
    if not host or not 1 <= port <= 65535 or max_model_len < 1 or handshake_timeout <= 0:
        raise ValueError("Invalid host, port, model context length or handshake timeout")
    if not 0 < gpu_memory_utilization < 1 or (kv_cache_memory_bytes is not None and kv_cache_memory_bytes < 1):
        raise ValueError("Invalid GPU memory utilization or KV cache size")
    checks = runtime.doctor(model=model, device="cuda")
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("; ".join(checks["issues"]))
    _require_guard_installation()
    runtime._require_fresh_process()
    session, parent_pid = uuid.uuid4().hex, os.getpid()
    # Distinct from synchronous generation: AsyncLLM always uses EngineCore MP.
    values = {"JITTOR_VLLM_SERVE": "1", "JITTOR_VLLM_SERVE_SESSION": session,
              "JITTOR_VLLM_SERVE_PARENT_PID": str(parent_pid),
              "VLLM_ENABLE_V1_MULTIPROCESSING": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
              "VLLM_PLUGINS": GUARD_NAME}
    with runtime._environment("cuda"), _environ(values):
        jt, torch = runtime._activate_frontend()
        with jt.runtime.scope(use_cuda=1, device_id=0, backend_fallback="error"):
            contracts = runtime._runtime_contracts(jt, torch, "cuda", 0)
            if not contracts["ok"]:
                raise runtime.PrerequisiteError("API parent runtime contracts failed: %r" % contracts["checks"])
            with _environ({"PYTHONPATH": _child_pythonpath(jt)}):
                args = _official_args(checks["model"]["path"], host, port, max_model_len,
                    kv_cache_memory_bytes, gpu_memory_utilization, attention_backend,
                    served_model_name, skip_tokenizer_init, seed)
                previous_handler = signal.getsignal(signal.SIGTERM)
                def interrupt_initialization(signum, frame):
                    raise KeyboardInterrupt("serving terminated")
                signal.signal(signal.SIGTERM, interrupt_initialization)
                try:
                    return asyncio.run(_serve_verified(args, session, parent_pid,
                                                       handshake_timeout, evidence_output))
                finally:
                    signal.signal(signal.SIGTERM, previous_handler)
