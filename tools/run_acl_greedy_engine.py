#!/usr/bin/env python3
"""One real Engine/request; caller owns existing resource lease and supervision.

Default is CPU plan only. --execute is not resource permission. This entry adds
no controller, retry, signal, warmup replacement or random implementation.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def model_identity(model):
    path = Path(model).resolve(strict=True)
    config = json.loads((path / "config.json").read_text())
    if config.get("architectures") != ["Qwen3ForCausalLM"]:
        raise ValueError("Use the existing local Qwen3 checkpoint")
    if not list(path.glob("*.safetensors")):
        raise ValueError("Local checkpoint weights are missing")
    return path


def parameter_evidence(model):
    # Executed by original LLM.apply_model on the actual single-card worker.
    import jittor as jt
    import torch
    from jittor_vllm.runtime import _assert_frontend
    from jittor_vllm.acl_platform import device_identity
    _assert_frontend(jt, torch)
    jt.sync_all(True)
    mapping = device_identity()
    count = tensors = 0
    for p in model.parameters():
        if (not isinstance(p, jt.Var) or p.location() != "device"
                or int(p.placement_backend) != 2 or int(p.device_id) != mapping["user_device"]):
            raise RuntimeError("Model parameter is not resident on the actual ACL allocation")
        tensors += 1
        count += int(p.numel())
    if not count or int(jt.core.backend_fallback_count()) != 0:
        raise RuntimeError("Missing model parameters or nonzero fallback")
    return dict(pid=os.getpid(), mapping=mapping, parameters=count, tensors=tensors)


def execute(model):
    from importlib import metadata
    from jittor_vllm.acl_greedy import engine_kwargs, require_request, require_environment, verify_sources
    require_environment()  # reject CLI/environment mistakes before Core import.
    verify_sources(metadata.distribution("vllm").locate_file(""))
    from jittor_vllm import runtime
    from jittor_vllm.acl_worker import admitted_devices, validate_user_device
    if len(admitted_devices()) != 1:
        raise RuntimeError("Admit exactly one physical ACL device")
    index = validate_user_device(int(os.environ["JT_HCCL_LOCAL_RANK"]))
    runtime._require_fresh_process()
    jt, torch = runtime._activate_frontend()
    llm = None
    with jt.runtime.scope(use_cuda=1, device_id=index, backend_fallback="error"):
        if int(jt.core.backend_fallback_count()) != 0:
            raise RuntimeError("Nonzero initial ACL fallback")
        from vllm import LLM, SamplingParams
        from vllm.platforms import current_platform
        from jittor_vllm._acl_platform import AclPlatform
        if type(current_platform) is not AclPlatform:
            raise RuntimeError("The actual platform is not the product ACL implementation")
        try:
            print(json.dumps({"stage": "ENGINE_INIT", "pid": os.getpid()}), flush=True)
            llm = LLM(**engine_kwargs(model))
            evidence = llm.apply_model(parameter_evidence)
            if len(evidence) != 1 or evidence[0]["pid"] != os.getpid():
                raise RuntimeError("Expected the original in-process single-card model Worker")
            print(json.dumps({"stage": "ENGINE_READY", "model": evidence}), flush=True)
            params = SamplingParams(temperature=0.0, seed=None, n=1, max_tokens=1)
            require_request(params)
            output = llm.generate(["The capital of France is"], params, use_tqdm=False)
            jt.sync_all(True)
            if len(output) != 1 or len(output[0].outputs) != 1:
                raise RuntimeError("Expected exactly one original Engine completion")
            result = output[0].outputs[0]
            tokens = list(result.token_ids)
            if len(tokens) != 1 or any(type(t) is not int or t < 0 for t in tokens):
                raise RuntimeError("Engine did not generate one actual token")
            if int(jt.core.backend_fallback_count()) != 0:
                raise RuntimeError("ACL fallback during model generation")
            print(json.dumps({"stage": "TOKEN_GENERATED", "token_ids": tokens,
                              "text": result.text, "fallback": 0,
                              "native_acl_history": jt.core.async_launch_history("acl", index)}), flush=True)
        finally:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()  # original API; no extra timeout/signal
                if int(jt.core.backend_fallback_count()) != 0:
                    raise RuntimeError("ACL fallback during original shutdown")
                print(json.dumps({"stage": "ORIGINAL_SHUTDOWN_RETURNED"}), flush=True)
    print(json.dumps({"status": "ENGINE_GENERATED_SHUTDOWN_RETURNED",
                      "process_exit": "EXTERNAL_CALLER_MUST_VERIFY_NATURAL_EXIT0",
                      "official_example": "NOT_RUN", "Support_groups_added": 0}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    model = model_identity(args.model)
    from jittor_vllm.acl_greedy import engine_kwargs
    if not args.execute:
        print(json.dumps({"status": "NOT_RUN", "model": str(model), "kwargs": engine_kwargs(model),
                          "request": {"temperature": 0, "seed": None, "max_tokens": 1},
                          "required_environment": {"JITTOR_VLLM_ACL_GREEDY_ENGINE": "1",
                              "VLLM_USE_V2_MODEL_RUNNER": "0", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                              "JT_BACKEND": "acl", "JITTOR_VLLM_PLATFORM": "acl"},
                          "warmup": "ORIGINAL_GLOBAL_RNG_WARMUP_RETAINED", "device_calls": 0}, indent=2))
        return 0
    execute(model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
