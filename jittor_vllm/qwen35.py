"""Pinned, text-only Qwen3.5 CUDA inference through the normal vLLM engine."""
from contextvars import ContextVar
from functools import lru_cache, wraps
import hashlib
from inspect import signature
import os
from pathlib import Path

from jittor.compat.transaction import set_attr


# The fast path binds private kernels and model layouts of vLLM 0.29.0.
# Reject drift before any engine state is written.
_SOURCES = {
    "v1/attention/backends/utils.py":
        "8fa9cbdec4b0327d34a243b7beb3783983d0fcb70a90a05a2f5217b4fed325eb",
    "model_executor/models/qwen3_5.py":
        "3abeac36180df7bd1bd96b1a7c698a8f212d92c063026420cbdd16d1980e90e6",
    "model_executor/models/qwen3_next.py":
        "4a27cf7b065c2097688421e6ea849704cef946f347978fb426abbc72b77f00b2",
    "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py":
        "cb819264c1e791177d866f484ca0579a7d57141926705a1f75dd4a79de4d0125",
    "model_executor/layers/mamba/ops/causal_conv1d.py":
        "044d005cfe59fd0818ed421274e04f3e8dd679b8cdb64fca9f4422f2643484b2",
    "model_executor/layers/fused_qk_norm_rope.py":
        "182a13b20ac5857674a368d030268161ae0d4f358a38114cded804c1791abcaa",
    "model_executor/layers/layernorm.py":
        "ef94ccd617c284e0fcd01b92a741b9262d343a02110cefc71dbf3e4c22356c44",
    "model_executor/layers/logits_processor.py":
        "6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f",
    "v1/attention/ops/triton_unified_attention.py":
        "992a2bc892e2e2b43fbd3c8163816ccf7e97ced56cb542bd827adb0ddb2df9fa",
    "v1/attention/backends/triton_attn.py":
        "fe15ef175705a18203ff2c75eeb04d471b45beefd6b816f3b2358f3c834aaf9d",
    "v1/attention/backends/gdn_attn.py":
        "c65552d9aad86472544033d44ad8a872221a83e6b60ba9918cc049ab0c580c7c",
    "third_party/flash_linear_attention/ops/chunk.py":
        "c105ead259e86aedc248c53e7c4cef07034d0ff12da608d80265d1dd0990803f",
    "third_party/flash_linear_attention/ops/chunk_delta_h.py":
        "1b3ad391f939d9443c6b7adb19e57fe381bd5dccea064e8417a4f85b0e713b26",
    "third_party/flash_linear_attention/ops/chunk_o.py":
        "3b63b836a8cc561723c23db5a528a0b474d9cd78508d610f0b348c585a889a19",
    "third_party/flash_linear_attention/ops/chunk_scaled_dot_kkt.py":
        "7ae41df3755acc7e925a134d848f78bb5fc00b90069039d86403c5853323ea42",
    "third_party/flash_linear_attention/ops/wy_fast.py":
        "c9fc8259db0a8746dc04f1d799cb73333457118cf89a0bdce8dde8a80a28cd96",
    "third_party/flash_linear_attention/ops/cumsum.py":
        "d818215669b451868823202ac0bcea77e7a9d75957254c7c1060a73a55dc39b6",
    "third_party/flash_linear_attention/ops/solve_tril.py":
        "d1a4ff27623a938825052500afa7e2aa24fadd2fa4c9be6376c9128824f86f82",
    "third_party/flash_linear_attention/ops/layernorm_guard.py":
        "0ca5e46aab408b80d673561b91cf7bff7987c71d798d3bdacac75b7e29416f49",
    "third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py":
        "590717b2107abc90d72548de06b5d315229eb2775c94614f3f545df11cc2b5df",
    "third_party/flash_linear_attention/ops/fused_recurrent.py":
        "fe6f1311014809040497aa0a623e7fa97f4b3457cdc7ee1f1f8aed21f326f755",
}


_RUNNING = ContextVar("qwen35_active", default=False)


def active():
    return _RUNNING.get()


def _during_execution(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        enabled = getattr(getattr(self, "model", None), "_jittor_qwen35_mode", None)
        token = _RUNNING.set(enabled in ("eager", "graph"))
        try:
            return fn(self, *args, **kwargs)
        finally:
            _RUNNING.reset(token)
    return call


def install_runner(module):
    """Confine metadata and asynchronous readback to the owning V2 runner."""
    if mode() not in ("eager", "graph"):
        return False
    runner = module.GPUModelRunner
    if getattr(runner, "_jittor_qwen35_runner", False):
        return False
    set_attr(runner, "sample_tokens", _during_execution(runner.sample_tokens))
    set_attr(runner, "execute_model", _during_execution(runner.execute_model))
    set_attr(runner, "_jittor_qwen35_runner", True)
    return True


def mode():
    return os.environ.get("JITTOR_VLLM_QWEN35_MODE", "off")


@lru_cache(maxsize=1)
def _check_sources(root, version):
    if version != "0.29.0":
        raise RuntimeError("Qwen3.5 CUDA plans require vLLM 0.29.0")
    for name, expected in _SOURCES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Qwen3.5 CUDA source changed: {name}")


def _eligible(config):
    model = config.model_config
    parallel = config.parallel_config
    text = model.hf_text_config
    if (getattr(text, "model_type", None) != "qwen3_5_text"
            or not getattr(model.multimodal_config, "language_model_only", False)
            or not config.use_v2_model_runner or not model.enforce_eager
            or config.lora_config is not None or config.speculative_config is not None
            or config.quant_config is not None or config.cache_config.enable_prefix_caching
            or (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
                parallel.data_parallel_size) != (1, 1, 1)
            or str(model.dtype) not in ("bfloat16", "torch.bfloat16")
            or getattr(config.attention_config.backend, "name", None) != "TRITON_ATTN"):
        return False
    expected = dict(hidden_size=2560, intermediate_size=9216, num_hidden_layers=32,
                    num_attention_heads=16, num_key_value_heads=4, head_dim=256,
                    linear_num_key_heads=16, linear_num_value_heads=32,
                    linear_key_head_dim=128, linear_value_head_dim=128,
                    linear_conv_kernel_dim=4, vocab_size=248320,
                    rms_norm_eps=1e-6, hidden_act="silu")
    return all(getattr(text, key, None) == value for key, value in expected.items())


# Number of interleaved FP32 accumulators for a single input row.
# Limit this to projections where both the reduction order and benefit
# were checked. Down and attention output projections keep cuBLAS GEMV.
_VECTOR_LANES = {
    (18432, 2560): 32,
    (12352, 2560): 32,
    (10240, 2560): 32,
    (248320, 2560): 16,
}


def choose_projection_layout(kernels, cuda, max_tokens, max_seqs):
    """Pick a stable layout and whether to use explicit vector reductions."""
    policy = os.environ.get("JITTOR_VLLM_QWEN35_PACKED", "auto")
    if policy not in ("auto", "0"):
        raise ValueError("JITTOR_VLLM_QWEN35_PACKED must be auto or 0")
    prepare = getattr(kernels, "prepare_bf16_linear", None)
    if policy == "0" or prepare is None or cuda.get_device_capability() != (8, 9):
        return "dense", False
    vector = (cuda.get_device_properties(0).multi_processor_count == 128
              and "vector_lanes" in signature(prepare).parameters)
    if max_seqs == 1 and not vector:
        return "dense", False

    # Count only layouts this decoder will own. A single-request
    # engine never needs a second layout for the long reductions.
    estimate = getattr(kernels, "prepared_bf16_linear_bytes", None)
    if estimate is None:
        # Earlier prepared projections use a sign plane and row headers.
        def estimate(n, k):
            return n * k * 13 // 8 + (n // 8) * 4

    short_bytes = (24 * estimate(12352, 2560) + 8 * estimate(10240, 2560)
                   + 32 * estimate(18432, 2560) + estimate(248320, 2560))
    extra_bytes = 32 * (estimate(2560, 4096) + estimate(2560, 9216))
    free, _ = cuda.mem_get_info()
    available = free - (2 << 30) - (int(max_tokens) << 20)
    if max_seqs > 1 and available >= short_bytes + extra_bytes:
        return "packed", vector
    if available >= short_bytes:
        return "partial", vector
    return "dense", False


def install(module):
    selected = mode()
    if selected == "off":
        return False
    if selected not in ("eager", "graph"):
        raise ValueError("JITTOR_VLLM_QWEN35_MODE must be off, eager or graph")
    cls = module.Qwen3_5ForConditionalGeneration
    if getattr(cls, "_jittor_qwen35_installed", False):
        return False

    init, forward = cls.__init__, cls.forward
    compute_logits = cls.compute_logits
    load_weights = cls.load_weights

    @wraps(init)
    def initialize(self, *, vllm_config, prefix="model"):
        init(self, vllm_config=vllm_config, prefix=prefix)
        if type(self) is not cls or not _eligible(vllm_config):
            return
        import jittor as jt
        import vllm
        from jittor import kernels
        from .buffers import _native_cuda_active

        if not _native_cuda_active(jt):
            return
        if not all(hasattr(kernels, name) for name in (
                "prepare_triton_call", "storage_window", "cublas_linear", "InitializedOutput")):
            raise RuntimeError("The Qwen3.5 fast path requires the corresponding Jittor kernel APIs")
        if jt.flags.auto_graph_replay:
            raise RuntimeError("Set JT_AUTO_GRAPH_REPLAY=0 for explicit Qwen3.5 state management")
        _check_sources(Path(vllm.__file__).resolve().parent, vllm.__version__)
        self.__dict__["_jittor_qwen35_mode"] = selected
        scheduler = vllm_config.scheduler_config
        self.__dict__["_jittor_qwen35_max_tokens"] = scheduler.max_num_batched_tokens
        self.__dict__["_jittor_qwen35_max_seqs"] = scheduler.max_num_seqs

    @wraps(forward)
    def run(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        state = self.__dict__
        if ("_jittor_qwen35_mode" in state and input_ids is not None
                and inputs_embeds is None and intermediate_tensors is None):
            import jittor as jt
            from vllm.forward_context import get_forward_context
            if jt.flags.no_grad and input_ids.is_cuda:
                metadata = get_forward_context().attn_metadata
                if isinstance(metadata, dict) and metadata:
                    from .qwen35_step import Decoder
                    decoder = state.get("_jittor_qwen35_decoder")
                    if decoder is None:
                        decoder = Decoder(self.language_model.model, selected == "graph",
                                          state["_jittor_qwen35_max_tokens"],
                                          state["_jittor_qwen35_max_seqs"])
                        state["_jittor_qwen35_decoder"] = decoder
                    return decoder(input_ids, positions, metadata)
        return forward(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    @wraps(compute_logits)
    def logits(self, hidden_states):
        if "_jittor_qwen35_decoder" in self.__dict__ and hidden_states is not None:
            import jittor as jt
            processor = self.language_model.logits_processor
            head = self.language_model.lm_head
            if (jt.flags.no_grad and processor.scale == 1.0 and processor.soft_cap is None
                    and processor.head_dtype in (None, hidden_states.dtype)
                    and hidden_states.ndim == 2 and hidden_states.shape[0] > 0
                    and tuple(head.weight.shape) == (248320, 2560)):
                return self.__dict__["_jittor_qwen35_decoder"].logits(hidden_states, head.weight)
        return compute_logits(self, hidden_states)

    @wraps(load_weights)
    def reload(self, weights):
        decoder = self.__dict__.pop("_jittor_qwen35_decoder", None)
        if decoder is not None:
            decoder.close()
        return load_weights(self, weights)

    set_attr(cls, "__init__", initialize)
    set_attr(cls, "forward", run)
    set_attr(cls, "compute_logits", logits)
    set_attr(cls, "load_weights", reload)
    set_attr(cls, "_jittor_qwen35_installed", True)
    return True


PATCHES = {"vllm.model_executor.models.qwen3_5": install}
