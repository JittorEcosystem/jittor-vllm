"""Opt-in OPT basic workflow policy and isolated, ephemeral sampler warmup.

This is not a private Generator implementation. The second native sampler
warmup still runs, with a scoped default RNG snapshot instead of a persistent
owner. It is equivalent only for one warmup row whose output is discarded.
"""
import ast
import copy
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
import threading

FLAG = "JITTOR_VLLM_ACL_BASIC_ENGINE"
MODEL_ID = "facebook/opt-125m"
MODEL_REVISION = "27dcfa74d334bc871f3234de431e71c6eeba5dd6"
RUNNER_SHA256 = "3970d7b764f80847842e10fc20f0e3f4f3da84cd97d042bb92db6e99147337e2"
_warmup_lock = threading.RLock()


def selected():
    return (os.environ.get(FLAG) == "1" and os.environ.get("JT_BACKEND") == "acl"
            and os.environ.get("JITTOR_VLLM_PLATFORM") == "acl")


def _original_model_identity(model):
    """Accept the ID or its pinned public HF offline cache resolution.

    This verifies cache identity, not asset contents. Asset provenance remains
    the receiver's separate contract; never download or rewrite model fields.
    """
    if model.revision not in (None, "main", MODEL_REVISION):
        return False
    if (model.model_weights not in ("", model.model)
            or model.hf_config_path not in (None, model.model)
            or model.hf_overrides):
        return False
    if model.model == MODEL_ID:
        return True
    from huggingface_hub import constants, snapshot_download
    if not constants.HF_HUB_OFFLINE:
        return False
    try:
        # Same public operation as pinned vLLM get_model_path, but always
        # local-only and with the exact repository rather than a caller path.
        expected = Path(snapshot_download(
            repo_id=MODEL_ID, revision=model.revision,
            local_files_only=True, ignore_patterns="*"))
        return (expected.name == MODEL_REVISION and expected.is_dir()
                and Path(model.model).absolute() == expected.absolute())
    except (OSError, ValueError):
        return False


def _require_model(config):
    from .acl_greedy import require_environment
    require_environment()
    m, p = config.model_config, config.parallel_config
    from . import acl_tensorizer
    original_model = _original_model_identity(m)
    if not original_model and acl_tensorizer.selected():
        original_model = acl_tensorizer.model_identity(config)
    if (not original_model or list(m.architectures) != ["OPTForCausalLM"]
            or m.logprobs_mode != "raw_logprobs" or m.quantization is not None
            or m.use_fp64_gumbel is not False
            or str(m.dtype) not in ("bfloat16", "torch.bfloat16")
            or (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) != (1, 1, 1)
            or config.speculative_config is not None):
        raise RuntimeError("ACL basic profile requires unquantized BF16 OPT-125m/raw_logprobs on one device")


def apply_defaults(config):
    """vLLM's public platform-default hook selects supported execution policy.

    Keep model, tokenizer, context length, logprobs and request sampling intact.
    Four queued prompts execute one at a time, retaining the normal scheduler.
    """
    if not selected():
        return False
    _require_model(config)
    from . import acl_async
    if acl_async.selected():
        acl_async.configure(config)
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    m, p, s = config.model_config, config.parallel_config, config.scheduler_config
    from .acl_private_generator import selected as private_generator_selected
    private = private_generator_selected()
    if private and type(s.enable_chunked_prefill) is not bool:
        raise RuntimeError("ACL private chunked prefill requires a boolean public selection")
    chunked = private and s.enable_chunked_prefill is True
    if chunked and (any(type(value) is not int for value in
                        (m.max_model_len, s.max_num_batched_tokens, s.max_num_seqs))
                    or (m.max_model_len, s.max_num_batched_tokens, s.max_num_seqs) != (128, 16, 1)
                    or s.async_scheduling is not False):
        raise RuntimeError("ACL private chunked prefill requires sync model_len=128, token budget=16, max_seqs=1")
    m.enforce_eager = True
    p.worker_cls = "vllm.v1.worker.gpu_worker.Worker"
    p.distributed_executor_backend = "uni"
    p.disable_custom_all_reduce = True
    s.async_scheduling = False
    s.max_num_seqs = 1
    if not chunked:
        s.enable_chunked_prefill = False
        s.max_num_batched_tokens = m.max_model_len
    config.compilation_config.mode = CompilationMode.NONE
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
    return True


def require_config(config):
    _require_model(config)
    p, s = config.parallel_config, config.scheduler_config
    from .acl_private_generator import selected as private_generator_selected
    private = private_generator_selected()
    if private and type(s.enable_chunked_prefill) is not bool:
        raise RuntimeError("ACL private chunked prefill requires a boolean public selection")
    chunked = private and s.enable_chunked_prefill is True
    if private and not chunked and (type(config.model_config.max_model_len) is not int
                                   or type(s.max_num_batched_tokens) is not int
                                   or config.model_config.max_model_len <= 0
                                   or s.max_num_batched_tokens != config.model_config.max_model_len):
        raise RuntimeError("ACL private full prefill requires the complete integer model-length budget")
    if chunked and (any(type(value) is not int for value in
                        (config.model_config.max_model_len, s.max_num_batched_tokens, s.max_num_seqs))
                    or (config.model_config.max_model_len, s.max_num_batched_tokens, s.max_num_seqs) != (128, 16, 1)):
        raise RuntimeError("ACL private chunked prefill requires model_len=128, token budget=16, max_seqs=1")
    if (not selected() or config.model_config.enforce_eager is not True
            or config.use_v2_model_runner is not False
            or p.worker_cls != "vllm.v1.worker.gpu_worker.Worker"
            or p.distributed_executor_backend != "uni" or p.disable_custom_all_reduce is not True
            or s.async_scheduling is not False or s.max_num_seqs != 1
            or (not chunked and s.enable_chunked_prefill is not False)
            or config.compilation_config.mode != 0
            or getattr(config.attention_config.backend, "name", None) != "FLASH_ATTN"):
        raise RuntimeError("ACL basic profile execution policy was not applied")


def isolated_sampler_warmup(sampler, logits, metadata):
    """Execute the real second sampler call, restoring RNG even on failure.

    No Generator object is fabricated and no request-time sampling is replaced.
    For rows>1, upstream also consumes the default RNG for the other rows;
    restoring the whole stream would be wrong, so reject before any RNG draw.
    """
    if not selected() or tuple(logits.shape[:1]) != (1,) or len(logits.shape) != 2:
        raise RuntimeError("Scoped ACL sampler warmup requires exactly one row")
    if metadata.generators or metadata.all_greedy is not False:
        raise RuntimeError("Scoped ACL sampler warmup metadata changed")
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Scoped ACL sampler warmup requires the initialization thread")
    import torch
    from .acl_platform import tensor_identity
    identity = tensor_identity(logits)
    ordinal = identity["user_device"]
    # Drain Jittor's lazy draws before snapshot and before restoration. In
    # particular, do not assume the ACL state setter itself flushes a graph.
    # Engine initialization has not admitted requests; no concurrent inference.
    with _warmup_lock:
        torch.cuda.synchronize(ordinal)
        with torch.random.fork_rng(devices=[ordinal], device_type="cuda"):
            torch.cuda.manual_seed(0)
            try:
                return sampler(logits=logits, sampling_metadata=metadata)
            finally:
                torch.cuda.synchronize(ordinal)


def transformed_warmup(source):
    """Replace only the second, single-row warmup call in the pinned function."""
    if hashlib.sha256(source).hexdigest() != RUNNER_SHA256:
        raise RuntimeError("ACL basic Runner source changed")
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner")
    fn = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                            and n.name == "_dummy_sampler_run"))
    branches = [n for n in ast.walk(fn) if isinstance(n, ast.If)
                and ast.unparse(n.test) == "self.sampler.logprobs_mode not in PROCESSED_LOGPROBS_MODES"]
    if len(branches) != 1:
        raise RuntimeError("ACL basic warmup condition changed")
    branch = branches[0]
    expected = ast.parse("self.sampler(logits=logits, sampling_metadata=replace(dummy_metadata, generators={0: torch.Generator(device=self.device).manual_seed(0)}))").body
    if (branch.orelse or [ast.dump(n) for n in branch.body] != [ast.dump(n) for n in expected]):
        raise RuntimeError("ACL basic private warmup call changed")
    replacement = ast.parse("_jittor_acl_basic_warmup(self.sampler, logits, dummy_metadata)").body[0]
    branch.body = [ast.copy_location(replacement, branch.body[0])]
    return ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))


def patch_runner(module):
    from .acl_private_generator import selected as private_generator_selected
    if private_generator_selected():
        return False
    if not selected():
        return False
    from .acl_greedy import require_environment
    require_environment()
    cls = module.GPUModelRunner
    if getattr(cls, "_jittor_basic_warmup", False):
        return False
    original = cls._dummy_sampler_run
    path = Path(module.__file__).resolve(strict=True)
    inner = inspect.unwrap(original)
    if (module.__name__ != "vllm.v1.worker.gpu_model_runner"
            or Path(inspect.getfile(inner)).resolve() != path
            or inner.__globals__ is not vars(module)):
        raise RuntimeError("ACL basic Runner callable/source changed")
    source = path.read_bytes()
    # Verify both the on-disk source and the actual callable code, including
    # changes made after the module was loaded, before constructing a variant.
    whole = compile(source, inner.__code__.co_filename, "exec", dont_inherit=True)
    class_code = next(c for c in whole.co_consts if inspect.iscode(c) and c.co_name == "GPUModelRunner")
    method_code = next(c for c in class_code.co_consts if inspect.iscode(c) and c.co_name == "_dummy_sampler_run")
    if inner.__code__ != method_code:
        raise RuntimeError("ACL basic loaded warmup code changed")
    namespace = dict(vars(module), _jittor_acl_basic_warmup=isolated_sampler_warmup)
    exec(compile(transformed_warmup(source), str(path), "exec", dont_inherit=True), namespace)
    replacement = namespace["_dummy_sampler_run"]

    @wraps(original)
    def warmup(self, *args, **kwargs):
        if not selected():
            return original(self, *args, **kwargs)
        require_config(self.vllm_config)
        return replacement(self, *args, **kwargs)

    from jittor.compat.transaction import set_attr
    set_attr(cls, "_dummy_sampler_run", warmup)
    set_attr(cls, "_jittor_basic_warmup", True)
    return True
