"""Real vLLM HTTP/AsyncMP launcher for the explicit single-card ACL profile."""
import asyncio
import json
import os
import signal
import uuid
from . import acl_async, runtime


def official_args(model, host, port, max_model_len, kv_cache_memory_bytes,
                  gpu_memory_utilization, served_model_name, skip_tokenizer_init, seed):
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from .worker import EXTENSION
    parser = make_arg_parser(FlexibleArgumentParser(description="Experimental ACL HTTP"))
    argv = ["--model", str(model), "--host", host, "--port", str(port),
            "--dtype", "bfloat16", "--tensor-parallel-size", "1",
            "--pipeline-parallel-size", "1", "--data-parallel-size", "1",
            "--api-server-count", "1", "--distributed-executor-backend", "uni",
            "--worker-cls", "vllm.v1.worker.gpu_worker.Worker",
            "--worker-extension-cls", EXTENSION, "--enforce-eager",
            "--compilation-config", json.dumps({"mode": 0}),
            "--max-model-len", str(max_model_len), "--max-num-seqs", "1",
            "--max-num-batched-tokens", str(max_model_len),
            "--no-enable-chunked-prefill", "--no-enable-prefix-caching",
            "--no-async-scheduling", "--disable-custom-all-reduce",
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--seed", str(seed), "--attention-config", json.dumps({"backend": "FLASH_ATTN"})]
    if kv_cache_memory_bytes is not None:
        argv += ["--kv-cache-memory-bytes", str(kv_cache_memory_bytes)]
    if served_model_name:
        argv += ["--served-model-name", served_model_name]
    if skip_tokenizer_init:
        argv.append("--skip-tokenizer-init")
    args = parser.parse_args(argv)
    validate_parsed_serve_args(args)
    return args


def serve(model, host="127.0.0.1", port=8000, max_model_len=128,
          kv_cache_memory_bytes=None, gpu_memory_utilization=0.5,
          attention_backend="FLASH_ATTN", served_model_name=None,
          skip_tokenizer_init=False, seed=0, handshake_timeout=120,
          evidence_output=None, experimental=False):
    from . import serve as shared
    from .acl_worker import worker_device
    from .worker import GUARD_NAME
    if not experimental:
        raise runtime.PrerequisiteError("ACL HTTP is experimental; explicit admission is required")
    acl_async.require_environment()
    if attention_backend != "FLASH_ATTN":
        raise ValueError("ACL HTTP requires the real FLASH_ATTN ACL implementation")
    if (not host or type(port) is not int or not 1 <= port <= 65535
            or type(max_model_len) is not int or max_model_len < 1
            or not 0 < gpu_memory_utilization < 1 or handshake_timeout <= 0
            or (kv_cache_memory_bytes is not None and kv_cache_memory_bytes < 1)):
        raise ValueError("Invalid ACL server address/context/memory/handshake configuration")
    checks = runtime.doctor(model=model, device="npu")
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("; ".join(checks["issues"]))
    shared._require_guard_installation()
    runtime._require_fresh_process()
    parent_identity = acl_async.process_identity()
    values = {"JITTOR_VLLM_SERVE": "1",
              "VLLM_PLUGINS": GUARD_NAME + ",jittor_vllm_acl",
              acl_async.SESSION: uuid.uuid4().hex,
              acl_async.PARENT: str(parent_identity["pid"]),
              acl_async.PARENT_TICKS: str(parent_identity["start_ticks"])}
    with shared._environ(values):
        acl_async.prepare_identity()
        session = os.environ[acl_async.SESSION]
        jt, torch = runtime._activate_frontend()
        ordinal = worker_device(0)
        # Source and real runtime checks happen before binding HTTP. Parent
        # checks do not replace the independent spawned worker's handshake.
        with jt.runtime.scope(use_cuda=1, device_id=ordinal, backend_fallback="error"):
            contracts = runtime._runtime_contracts(jt, torch, "npu", ordinal)
            if not contracts["ok"]:
                raise runtime.PrerequisiteError("ACL API parent runtime checks failed: %r" % contracts["checks"])
            with shared._environ({"PYTHONPATH": shared._child_pythonpath(jt)}):
                args = official_args(checks["model"]["path"], host, port, max_model_len,
                    kv_cache_memory_bytes, gpu_memory_utilization, served_model_name,
                    skip_tokenizer_init, seed)
                previous = signal.getsignal(signal.SIGTERM)
                def interrupt_initialization(signum, frame):
                    raise KeyboardInterrupt("ACL serving terminated")
                signal.signal(signal.SIGTERM, interrupt_initialization)
                try:
                    return asyncio.run(shared._serve_verified(
                        args, session, parent_identity["pid"], handshake_timeout, evidence_output))
                finally:
                    signal.signal(signal.SIGTERM, previous)
