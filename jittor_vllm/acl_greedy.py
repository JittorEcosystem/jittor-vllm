"""Narrow experimental Engine admission; no warmup or RNG implementation."""
import hashlib
import os
from pathlib import Path

FLAG = "JITTOR_VLLM_ACL_GREEDY_ENGINE"
SOURCES = {
    "vllm/config/model.py": "de2309f4f710f04588ac0835e1cfd215e1310bcb136bf53142685c926256a27c",
    "vllm/v1/worker/gpu_model_runner.py": "3970d7b764f80847842e10fc20f0e3f4f3da84cd97d042bb92db6e99147337e2",
    "vllm/v1/sample/sampler.py": "f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216",
    "vllm/v1/sample/ops/topk_topp_sampler.py": "60d816d829797436240bada454dd66d6ab583522656e5db5d6ed3342c109eefc",
    "vllm/sampling_params.py": "2aba9ebd1c3921d601dcf94ac6a1f726e5172fe991e313cd5a69d3eaa02013fa",
}


def verify_sources(distribution_root):
    root = Path(distribution_root).resolve(strict=True)
    for relative, expected in SOURCES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("ACL greedy Engine source changed: " + relative)


def require_environment(environment=None):
    env = os.environ if environment is None else environment
    from . import acl_async
    if acl_async.selected(env):
        return acl_async.require_environment(env)
    expected = {FLAG: "1", "JT_BACKEND": "acl", "JITTOR_VLLM_PLATFORM": "acl",
                "VLLM_USE_V2_MODEL_RUNNER": "0", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if any(env.get(k) != v for k, v in expected.items()):
        raise RuntimeError("ACL greedy Engine requires explicit single-process old-Runner selection")
    if env.get("JITTOR_VLLM_SERVE") not in (None, "", "0"):
        raise RuntimeError("ACL diagnostic is not a serving mode")


def require_config(config, environment=None):
    require_environment(environment)
    model, parallel, scheduler = config.model_config, config.parallel_config, config.scheduler_config
    if (model.logprobs_mode != "processed_logits" or model.enforce_eager is not True
            or model.use_fp64_gumbel is not False or model.quantization is not None
            or str(model.dtype) not in ("bfloat16", "torch.bfloat16")
            or list(model.architectures) != ["Qwen3ForCausalLM"]):
        raise RuntimeError("ACL greedy Engine currently admits eager BF16 Qwen3 processed_logits only")
    if (parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1 or parallel.worker_cls != "vllm.v1.worker.gpu_worker.Worker"
            or parallel.distributed_executor_backend != "uni"
            or parallel.disable_custom_all_reduce is not True):
        raise RuntimeError("ACL greedy Engine requires explicit single-card uni GPU Worker")
    if (config.use_v2_model_runner is not False or config.speculative_config is not None
            or scheduler.async_scheduling is not False or scheduler.max_num_seqs != 1
            or scheduler.enable_chunked_prefill is not False
            or config.compilation_config.mode != 0):
        raise RuntimeError("ACL greedy Engine does not admit async/speculative/compiled scheduling")
    if getattr(config.attention_config.backend, "name", None) != "FLASH_ATTN":
        raise RuntimeError("ACL greedy Engine requires the existing FLASH_ATTN adapter")


def require_request(params):
    # No provider or Generator substitution: unsupported requests fail explicitly.
    if (params.temperature != 0.0 or params.seed is not None or params.n != 1
            or params.logprobs is not None or params.prompt_logprobs is not None):
        raise RuntimeError("ACL diagnostic requires greedy n=1, no request seed or logprobs")


def engine_kwargs(model):
    return dict(model=str(model), dtype="bfloat16", tensor_parallel_size=1,
                worker_cls="vllm.v1.worker.gpu_worker.Worker", distributed_executor_backend="uni",
                logprobs_mode="processed_logits", enforce_eager=True, compilation_config=0,
                attention_config={"backend": "FLASH_ATTN"},
                max_model_len=128, max_num_seqs=1, max_num_batched_tokens=128,
                async_scheduling=False, speculative_config=None,
                enable_chunked_prefill=False, enable_prefix_caching=False,
                disable_custom_all_reduce=True, gpu_memory_utilization=0.25,
                generation_config="vllm", trust_remote_code=False, seed=0)
