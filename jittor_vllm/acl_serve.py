"""Real vLLM HTTP/AsyncMP launcher for the explicit single-card ACL profile."""
import asyncio
import json
import os
import signal
import sys
import uuid
from . import acl_async, runtime


def launch_environment(*, original_serialize=False):
    """Set local-asset/shim policy before HF import, without selecting MP0.

    HF caches its policy at import. Ordinary serving stays offline; only the
    explicit original serialize metadata profile admits online metadata.
    Never mutate the dependency's cached constants.
    """
    from . import acl_tensorizer_metadata
    policy = acl_tensorizer_metadata.launch_environment(original_serialize=original_serialize)
    if policy is not None:
        values = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                  "JITTOR_TORCH_SHIM": "1", "JITTOR_TORCH_KEEP_HOME": "1",
                  "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_NO_USAGE_STATS": "1",
                  "DO_NOT_TRACK": "1", "TVM_FFI_DISABLE_TORCH_C_DLPACK": "1",
                  "VLLM_ENABLE_V1_MULTIPROCESSING": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        values.update(policy)
        return values
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and not constants.HF_HUB_OFFLINE:
        raise runtime.PrerequisiteError(
            "ACL HTTP needs a fresh process or HF_HUB_OFFLINE=1 before importing huggingface_hub")
    return {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "JITTOR_TORCH_SHIM": "1", "JITTOR_TORCH_KEEP_HOME": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1", "TVM_FFI_DISABLE_TORCH_C_DLPACK": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}


def official_args(model, host, port, max_model_len, kv_cache_memory_bytes,
                  gpu_memory_utilization, served_model_name, skip_tokenizer_init, seed,
                  load_format="auto", model_loader_extra_config=None):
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
    argv += ["--load-format", load_format]
    if model_loader_extra_config is not None:
        argv += ["--model-loader-extra-config", json.dumps(model_loader_extra_config)]
    args = parser.parse_args(argv)
    validate_parsed_serve_args(args)
    return args


def serve(model, host="127.0.0.1", port=8000, max_model_len=128,
          kv_cache_memory_bytes=None, gpu_memory_utilization=0.5,
          attention_backend="FLASH_ATTN", served_model_name=None,
          skip_tokenizer_init=False, seed=0, handshake_timeout=120,
          evidence_output=None, experimental=False, load_format="auto",
          model_loader_extra_config=None):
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
    if load_format not in ("auto", "tensorizer"):
        raise ValueError("ACL serving supports auto or the original tensorizer loader")
    if load_format == "tensorizer":
        from . import acl_tensorizer
        if not acl_tensorizer.selected():
            raise runtime.PrerequisiteError("Select the exact ACL Tensorizer profile explicitly")
    checks = runtime.doctor(model=None if load_format == "tensorizer" else model, device="npu")
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("; ".join(checks["issues"]))
    shared._require_guard_installation()
    runtime._require_fresh_process()
    parent_identity = acl_async.process_identity()
    values = launch_environment()
    values.update({"JITTOR_VLLM_SERVE": "1",
              "VLLM_PLUGINS": GUARD_NAME + ",jittor_vllm_acl",
              acl_async.SESSION: uuid.uuid4().hex,
              acl_async.PARENT: str(parent_identity["pid"]),
              acl_async.PARENT_TICKS: str(parent_identity["start_ticks"])})
    with shared._environ(values):
        if load_format == "tensorizer":
            from .acl_installation import verify as verify_installation
            checks["source_identity"] = verify_installation()
            checks["model"] = acl_tensorizer.inspect_checkpoint(model)
            checks["tensorizer_dependencies"] = acl_tensorizer.dependency_preflight()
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
                    skip_tokenizer_init, seed, load_format, model_loader_extra_config)
                previous = signal.getsignal(signal.SIGTERM)
                def interrupt_initialization(signum, frame):
                    raise KeyboardInterrupt("ACL serving terminated")
                signal.signal(signal.SIGTERM, interrupt_initialization)
                try:
                    return asyncio.run(shared._serve_verified(
                        args, session, parent_identity["pid"], handshake_timeout, evidence_output))
                finally:
                    signal.signal(signal.SIGTERM, previous)
