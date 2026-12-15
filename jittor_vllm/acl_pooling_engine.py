"""Explicit pooling policy on the original single-device ACL AsyncMP service.

No model, pooler, warmup, request, response encoder or Torch namespace is
replaced. The matched Framework supplies genuine meta storage for vLLM's
source-qualified no_init_weights path. The two value-discarding transfers
use the real public Module.to_empty(meta) protocol; legacy reference-only
retirement is not used.
"""
import os

FLAG = "JITTOR_VLLM_ACL_POOLING_ENGINE"
SOURCES = {
    "vllm/model_executor/models/adapters.py": "cac8e153a149ca962a856f8c937ef6845b5dc276cf741cd9333f72317919dbd9",
    "vllm/model_executor/models/utils.py": "745e79363f54b16666ea40e8ac84bf9ddcba630bd04710e305a1dc1d74333954",
    "vllm/model_executor/models/qwen3.py": "6ade9b12f4c7a4d670fe2e4dd778049bbe0a94fe2ba61a149d9706587a280e28",
    "vllm/model_executor/layers/pooler/seqwise/poolers.py": "0c3cdfacea9131913510bbf627fed585ffadac490a2beb35cfc6fcf8d3fd793e",
    "vllm/model_executor/layers/pooler/seqwise/heads.py": "6c9f51997f6bb7d6fb94cf2f159f5710a80a2e5d7ea1e1dee9eb100220188cb4",
    "vllm/model_executor/layers/pooler/seqwise/methods.py": "420d1e1beaf848044030c6c7efac3b309cded7d7e3884bcae0fbc1925a7f758f",
    "vllm/entrypoints/pooling/embed/serving.py": "2fdbe8ccb0c9cf36d3b56d9d2cd31b33029bc3e597f1b038872024e5b52dfba8",
    "vllm/entrypoints/pooling/base/serving.py": "f0d4c02b91ca939e18e7b329617137f3b1dbf660f866d2cdfa89ff9ebd902de1",
    "vllm/pooling_params.py": "347944c7d762dda23393f478bd90db24c6f86a66c163ba5d162b9ee540d71819",
    "vllm/utils/serial_utils.py": "f41af4faeb71229109a1909b9ef4f6f24e6e9d2f30e3e8cd83b741f60546043e"
}


def selected(environment=None):
    env = os.environ if environment is None else environment
    return (env.get(FLAG) == "1" and env.get("JT_BACKEND") == "acl"
            and env.get("JITTOR_VLLM_PLATFORM") == "acl")


def verify_sources(root):
    from . import acl_jina
    if acl_jina.production_selected():
        acl_jina.verify_sources()
    import hashlib
    from pathlib import Path
    root = Path(root).resolve(strict=True)
    for relative, expected in SOURCES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("ACL HTTP pooling source changed: " + relative)


def require_model(config):
    from . import acl_async, acl_jina
    from .acl_scope import meta_profile_selected
    if acl_jina.production_selected():
        if not meta_profile_selected():raise RuntimeError("Jina needs the matched Meta Framework")
        return acl_jina.require_model(config)
    acl_async.require_environment()
    model, parallel = config.model_config, config.parallel_config
    if (not selected() or not acl_async.selected() or not meta_profile_selected()
            or model.runner_type != "pooling" or model.convert_type != "embed"
            or list(model.architectures) != ["Qwen3ForCausalLM"]
            or str(model.dtype) not in ("bfloat16", "torch.bfloat16")
            or model.quantization is not None or config.quant_config is not None
            or config.lora_config is not None or config.speculative_config is not None
            or model.hf_overrides or config.use_v2_model_runner is not False
            or (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
                parallel.data_parallel_size) != (1, 1, 1)):
        raise RuntimeError("ACL HTTP pooling requires the matched Meta framework and unquantized single-device BF16 Qwen3 embed")
    # Matryoshka dimensions, normalization and supported task checks remain in
    # the original PoolingParams/Pooler. Do not rewrite model capabilities.


def apply_defaults(config):
    if not selected():
        return False
    require_model(config)
    from . import acl_async
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from . import acl_jina
    if acl_jina.production_selected() and not acl_async.selected():
        from .worker import EXTENSION
        if config.parallel_config.worker_extension_cls not in (None,"",EXTENSION):
            raise RuntimeError("Jina cannot replace a foreign Worker extension")
        config.parallel_config.worker_extension_cls = EXTENSION
    else:
        acl_async.configure(config)
    model, parallel, scheduler = config.model_config, config.parallel_config, config.scheduler_config
    model.enforce_eager = True
    parallel.worker_cls = "vllm.v1.worker.gpu_worker.Worker"
    parallel.distributed_executor_backend = "uni"
    parallel.disable_custom_all_reduce = True
    scheduler.async_scheduling = False
    scheduler.max_num_seqs = 1
    scheduler.enable_chunked_prefill = False
    scheduler.max_num_batched_tokens = model.max_model_len
    config.compilation_config.mode = CompilationMode.NONE
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
    return True


def require_config(config):
    require_model(config)
    parallel, scheduler = config.parallel_config, config.scheduler_config
    if (config.model_config.enforce_eager is not True
            or config.use_v2_model_runner is not False
            or parallel.worker_cls != "vllm.v1.worker.gpu_worker.Worker"
            or parallel.distributed_executor_backend != "uni"
            or parallel.disable_custom_all_reduce is not True
            or scheduler.async_scheduling is not False or scheduler.max_num_seqs != 1
            or scheduler.enable_chunked_prefill is not False
            or scheduler.max_num_batched_tokens != config.model_config.max_model_len
            or config.compilation_config.mode != 0
            or getattr(config.attention_config.backend, "name", None) != "FLASH_ATTN"):
        raise RuntimeError("ACL HTTP pooling execution policy was not applied")


def serve_arguments(argv):
    """Validate, but never rewrite, the original public serve arguments."""
    import argparse
    from pathlib import Path
    from .runtime import PrerequisiteError
    if len(argv) < 2 or argv[0] != "serve" or argv[1].startswith("-"):
        raise ValueError("Use original serve <local model> --runner pooling --convert embed arguments")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--runner", default="auto")
    parser.add_argument("--convert", default="auto")
    parser.add_argument("--load-format", default="auto")
    known, _ = parser.parse_known_args(argv[2:])
    from . import acl_jina
    if acl_jina.production_selected():
        if known.runner not in ("auto","pooling") or known.convert not in ("auto","none") or known.load_format != "auto":
            raise PrerequisiteError("Keep original Jina pooling/auto conversion and loader")
        acl_jina.require_source_arguments(argv[2:])
        root = acl_jina.cached_model_root(argv[1])
        acl_jina.inspect_assets(root,require_weights=True)
        return root
    if (known.runner != "pooling" or known.convert != "embed"
            or known.load_format != "auto"):
        raise PrerequisiteError("ACL HTTP pooling needs explicit runner=pooling, convert=embed and the original auto loader")
    return Path(argv[1]).resolve(strict=True)
