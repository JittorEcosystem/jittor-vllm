"""vLLM's decoder-layer primitives, routed to Jittor's fused kernels.

vLLM writes each of these layers twice: a ``forward_native`` that spells the
maths out in elementwise operations, and a ``forward_cuda`` that calls its
compiled kernel. Neither is what we want -- the compiled kernel is absent, and
the spelled-out version turns one fused pass into a dozen graph nodes, several
times per decoder layer.

So both are pointed at the matching :mod:`jittor.nn` primitive, which picks its
own fused path and falls back to the same maths when it cannot. Patching both
matters: which one vLLM calls depends on a compilation setting, and the answer
should not.

Each patch keeps vLLM's guard conditions and defers to the original method when
they do not hold, so a configuration these primitives do not cover still runs.
"""

from functools import lru_cache
import os

import jittor as jt
from jittor.compat.transaction import set_attr

from .cuda_rms_norm import HAS_KERNEL_FRONTEND, cuda_rms_norm, kernel_api
from .buffers import _acl_active, _native_cuda_active, _rocm_active

_VLLM_NORM_DTYPES = ("bfloat16", "torch.bfloat16", "float32", "torch.float32")
_PATCHED = "_jittor_fused_forward"


def patch_rms_norm(module):
    """Route RMSNorm, with and without the residual, through jt.nn."""

    layer = getattr(module, "RMSNorm", None)
    if layer is None or getattr(layer, _PATCHED, False):
        return False
    original = layer.forward_native

    invariant = os.environ.get("VLLM_BATCH_INVARIANT") == "1"

    def forward(self, x, residual=None):
        # variance_size_override normalises over part of the last axis, and a
        # layer may hold no weight at all; neither is what jt.nn.rms_norm means.
        if (self.variance_size_override is None
                and getattr(self, "has_weight", True)
                and getattr(self, "pass_weight", True)):
            # The norm kernel only reads the parameter. ``.data`` in the
            # torch shim is deliberately a detached tensor view, so touching
            # it here creates a fresh Var on every decoder layer and token.
            # Keep the registered parameter itself for the read-only kernel.
            weight = self.weight
            if (HAS_KERNEL_FRONTEND and str(x.dtype) in _VLLM_NORM_DTYPES and weight.dtype == x.dtype
                    and _native_cuda_active(jt) and jt.flags.no_grad
                    and tuple(weight.shape) == (int(x.shape[-1]),)
                    and (residual is None or (residual.dtype == x.dtype
                         and tuple(residual.shape) == tuple(x.shape)))
                    and x.numel() and int(x.shape[-1]) % 8 == 0
                    and len(x.shape) in (2, 3, 4)):
                if invariant and residual is None:
                    from vllm.model_executor.determinism.batch_invariant import _rms_norm_kernel
                    width = int(x.shape[-1])
                    flat = x.reshape(-1, width).contiguous()
                    spec = kernel_api.TensorSpec(flat.shape, flat.dtype)
                    out = kernel_api.triton_call(
                        _rms_norm_kernel, flat, weight, spec, width, width, width,
                        self.variance_epsilon, grid=(int(flat.shape[0]),),
                        BLOCK_SIZE=1024, HAS_WEIGHT=True)
                    return out.reshape(x.shape)
                return cuda_rms_norm(x, weight, self.variance_epsilon, residual, invariant)
            if residual is None:
                return jt.nn.rms_norm(x, weight, self.variance_epsilon)
            return jt.nn.fused_add_rms_norm(
                x, residual, weight, self.variance_epsilon)
        return original(self, x, residual)

    set_attr(layer, "forward_native", forward)
    set_attr(layer, "forward_cuda", forward)
    set_attr(layer, "forward_hip", forward)
    set_attr(layer, _PATCHED, True)

    gemma = getattr(module, "GemmaRMSNorm", None)
    if gemma is not None and not getattr(gemma, _PATCHED, False):
        gemma_orig = gemma.forward_native

        def gemma_forward(self, x, residual=None):
            if (_rocm_active(jt) and getattr(jt.flags, "no_grad", 0)
                    and isinstance(x, jt.Var) and isinstance(self.weight, jt.Var)
                    and (residual is None or isinstance(residual, jt.Var))):
                if residual is None:
                    return jt.nn.serving_ops.rms_norm(
                        x, self.weight, self.variance_epsilon,
                        round_before_weight=False, weight_offset=1.0)
                return jt.nn.serving_ops.fused_add_rms_norm(
                    x, residual, self.weight, self.variance_epsilon,
                    round_before_weight=False, weight_offset=1.0)
            return gemma_orig(self, x, residual)

        set_attr(gemma, "forward_native", gemma_forward)
        set_attr(gemma, "forward_cuda", gemma_forward)
        set_attr(gemma, "forward_hip", gemma_forward)
        set_attr(gemma, _PATCHED, True)

    gated_norm = getattr(module, "RMSNormGated", None)
    if gated_norm is not None and not getattr(gated_norm, _PATCHED, False):
        gated_orig_cuda = gated_norm.forward_cuda
        gated_orig_native = gated_norm.forward_native

        def gated_forward(self, x, z=None):
            if (_rocm_active(jt) and z is not None
                    and getattr(jt.flags, "no_grad", 0)
                    and self.group_size is None
                    and self.norm_before_gate
                    and self.activation in ("silu", "swish")
                    and getattr(self, "bias", None) is None
                    and isinstance(x, jt.Var) and isinstance(z, jt.Var)
                    and isinstance(self.weight, jt.Var)):
                return jt.nn.serving_ops.rms_norm_gated(
                    x, self.weight, z, self.eps, round_before_weight=False)
            return gated_orig_cuda(self, x, z) if jt.flags.use_cuda else gated_orig_native(self, x, z)

        set_attr(gated_norm, "forward_native", gated_forward)
        set_attr(gated_norm, "forward_cuda", gated_forward)
        set_attr(gated_norm, "forward_hip", gated_forward)
        set_attr(gated_norm, _PATCHED, True)

    return True


_ROPE_INV_FREQ_SRC = """
__global__ static void inv_freq(@ARGS_DEF) {
    @PRECALC
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in0_shape0)
        out0_p[i] = 1.0f / powf(in1_p[0], in0_p[i]);
}
inv_freq<<<(in0_shape0 + 127) / 128, 128>>>(@ARGS);
"""


def patch_rotary_embedding(module):
    """Route rotary position embedding through jt.nn."""

    layer = getattr(module, "RotaryEmbedding", None)
    if layer is None or getattr(layer, _PATCHED, False):
        return False
    original = layer.forward_native

    def forward(self, positions, query, key=None):
        if key is not None:
            # The helper aligns the cache with the query's device and dtype.
            # Older vLLM only mutates the attribute and returns nothing; newer
            # versions hand the aligned cache back to avoid re-reading it.
            cache = self._match_cos_sin_cache_dtype(query)
            if cache is None:
                cache = self.cos_sin_cache
            # vLLM accepts explicit Head axes as well as packed token rows.
            # jt.nn interprets the last axis as heads * head_size; passing
            # [B,S,H,D] unchanged would turn H into extra token positions.
            # Preserve the position grid; only collapse explicit Head axes,
            # leaving existing packed-layout dispatch and rounding unchanged.
            token_count = int(positions.numel())

            def packed(value):
                if token_count and value.numel() != token_count * int(value.shape[-1]):
                    return value.reshape(tuple(positions.shape) + (-1,))
                return value

            packed_query, packed_key = packed(query), packed(key)
            rotated_query, rotated_key = jt.nn.rotary_embedding(
                positions, packed_query, packed_key, cache,
                head_size=self.head_size, rotary_dim=self.rotary_dim,
                is_neox=self.is_neox_style)
            if packed_query is not query:
                rotated_query = rotated_query.reshape(query.shape)
            if packed_key is not key:
                rotated_key = rotated_key.reshape(key.shape)
            return rotated_query, rotated_key
        return original(self, positions, query, key)

    original_inv_freq = getattr(layer, "_compute_inv_freq", None)
    if original_inv_freq is not None and HAS_KERNEL_FRONTEND:
        def inverse_frequency(self, base):
            if (type(self) is not layer or str(self.dtype) not in _VLLM_NORM_DTYPES
                    or not _native_cuda_active(jt)):
                return original_inv_freq(self, base)
            # vLLM initializes its default CUDA RoPE table with FP32 power.
            # A double power rounded to float differs before sine and cosine.
            with jt.no_grad():
                exponent = jt.arange(0, self.rotary_dim, 2, dtype="float32") / self.rotary_dim
                base_tensor = jt.array([base], dtype="float32")
                return jt.code(exponent.shape, jt.float32, [exponent, base_tensor],
                               cuda_src=_ROPE_INV_FREQ_SRC)

        set_attr(layer, "_compute_inv_freq", inverse_frequency)

    set_attr(layer, "forward_native", forward)
    set_attr(layer, "forward_cuda", forward)
    set_attr(layer, "forward_hip", forward)
    set_attr(layer, _PATCHED, True)
    return True


def _silu_and_mul_forward_cuda(x):
    # vLLM's private CUDA operator writes an inference output without an
    # autograd formula. Keep its native forward's differentiable route intact.
    with jt.no_grad():
        return jt.nn.silu_and_mul(x)


def patch_activations(module):
    """Route the gated activation through jt.nn, and the rest to plain torch.

    Keep CUDA methods with a real private binding; route other unavailable
    activation kernels to their plain Torch expression. SiluAndMul uses the
    existing fused Jittor primitive once per decoder layer.
    """

    changed = False
    gated = getattr(module, "SiluAndMul", None)
    if gated is not None and not getattr(gated, _PATCHED, False):
        set_attr(gated, "forward_cuda", staticmethod(_silu_and_mul_forward_cuda))
        set_attr(gated, "forward_hip", staticmethod(_silu_and_mul_forward_cuda))
        set_attr(gated, _PATCHED, True)
        changed = True
    new_gelu = getattr(module, 'NewGELU', None)
    packed_clamp = getattr(module, 'SiluAndMulWithClamp', None)

    swiglu_oai = getattr(module, 'SwigluOAIAndMul', None)
    for activation in vars(module).values():
        # Only the activations this module defines. Classes it merely imports
        # belong to their own module's patch, and taking their CUDA path away
        # from here disables fused paths that have nothing to do with
        # activations -- measurably, on the decode step.
        if (isinstance(activation, type)
                and getattr(activation, "__module__", None) == module.__name__
                # NewGELU now has a real private CUDA binding; preserve its
                # output-buffer and Native dtype-rounding path instead of the old
                # low-precision plain-Torch compatibility fallback.
                and activation is not new_gelu
                # Preserve the packed clamp binding's low-dtype rounding.
                and activation is not packed_clamp

                # This class shares the real interleaved MoE output binding.
                and activation is not swiglu_oai
                and hasattr(activation, "forward_native")
                and hasattr(activation, "forward_cuda")
                and not getattr(activation, _PATCHED, False)):
            set_attr(activation, "forward_cuda", activation.forward_native)
            set_attr(activation, _PATCHED, True)
            changed = True
    return changed


_FLOAT_DTYPES = ("float32", "torch.float32", "float16", "torch.float16",
                 "bfloat16", "torch.bfloat16")


def _is_float_dtype(dtype):
    return str(dtype) in _FLOAT_DTYPES


def _out_dtype(dtype):
    name = str(dtype)
    if "bfloat16" in name:
        return jt.bfloat16
    if "float16" in name:
        return jt.float16
    return jt.float32


_QK_ONE_SRC = """
__global__ static void qk_one(@ARGS_DEF) {
    @PRECALC
    extern __shared__ float smem[];
    int D = in1_shape0;
    int H = in0_shape1 / D;
    int t = blockIdx.x / H;
    int h = blockIdx.x % H;
    int d = threadIdx.x;
    int base = h * D;
    float val = (float)@in0(t, base + d);
    float* red = smem + D;
    red[d] = val * val;
    __syncthreads();
    for (int step = D >> 1; step > 0; step >>= 1) {
        if (d < step) red[d] += red[d + step];
        __syncthreads();
    }
    float nv = val * rsqrtf(red[0] / D + __EPS__) * (float)@in1(d);
    smem[d] = nv;
    __syncthreads();
    int rotary = in2_shape1;
    int half = rotary >> 1;
    if (d < half) {
        float x1 = smem[d], x2 = smem[d + half];
        long p = (long)@in3(t);
        float c = (float)@in2(p, d), s = (float)@in2(p, half + d);
        @out0(t, base + d) = (out0_type)(x1 * c - x2 * s);
        @out0(t, base + d + half) = (out0_type)(x2 * c + x1 * s);
    } else if (d >= rotary) {
        @out0(t, base + d) = (out0_type)(nv);
    }
}
qk_one<<<in0_shape0 * (in0_shape1 / in1_shape0), in1_shape0, 2 * in1_shape0 * sizeof(float)>>>(@ARGS);
"""


def _qk_norm_rope(positions, query, key, q_weight, k_weight, cache,
                  head_dim, rotary_dim, is_neox, eps):
    """RMS-normalise each head of q and of k, then rotate, one pass each.

    The reference path runs two RMSNorm kernels plus the rotary module's
    gather-and-multiply chain; this kernel does each half in one launch.
    ``None`` means the caller should keep that reference path.
    """
    if os.environ.get("JITTOR_VLLM_QK_FUSED", "1") == "0":
        return None
    if not jt.flags.use_cuda:
        return None
    if not (is_neox and rotary_dim == head_dim and head_dim <= 256):
        return None
    if head_dim & (head_dim - 1):
        return None
    if not _is_float_dtype(query.dtype):
        return None
    source = _QK_ONE_SRC.replace("__EPS__", repr(float(eps)))
    rotated = []
    for packed, weight in ((query, q_weight), (key, k_weight)):
        rotated.append(jt.code(list(packed.shape), _out_dtype(query.dtype),
                               [packed, weight, cache, positions],
                               cuda_src=source))
    return rotated[0], rotated[1]


_QKV_SRC = """
__global__ static void qkv_fused(@ARGS_DEF) {
    @PRECALC
    extern __shared__ float smem[];
    const int D = __D__;
    const int HQ = __HQ__;
    const int HK = __HK__;
    const int ROT = __ROT__;
    int slots = HQ + 2 * HK;
    int t = blockIdx.x / slots;
    int h = blockIdx.x % slots;
    int d = threadIdx.x;
    bool is_q = h < HQ;
    bool is_k = h >= HQ && h < HQ + HK;
    int kh = is_k ? h - HQ : h - HQ - HK;
    int src = (is_q ? h : (is_k ? HQ + kh : HQ + HK + kh)) * D;
    float val = (float)@in0(t, src + d);
    if (h >= HQ + HK) {
        @out2(t, kh * D + d) = (out2_type)(val);
        return;
    }
    float* red = smem + D;
    #ifdef VLLM_VECTOR_WIDTH
    // Native Q/K RMSNorm assigns one aligned 16-byte vector to each lane.
    // Keep that accumulation order when folding the standalone op into RoPE.
    using Reduce = cub::BlockReduce<float, 1024>;
    __shared__ typename Reduce::TempStorage scratch;
    float part = 0.0f;
    if (d < D / VLLM_VECTOR_WIDTH) {
        #pragma unroll
        for (int i = 0; i < VLLM_VECTOR_WIDTH; ++i) {
            float v = float(@in0(t, src + VLLM_VECTOR_WIDTH * d + i));
            part = fmaf(v, v, part);
        }
    }
    float total = Reduce(scratch).Sum(part, D / VLLM_VECTOR_WIDTH);
    if (d == 0) red[0] = total;
    __syncthreads();
    #else
    red[d] = val * val;
    __syncthreads();
    for (int step = D >> 1; step > 0; step >>= 1) {
        if (d < step) red[d] += red[d + step];
        __syncthreads();
    }
    #endif
    float nv = val * rsqrtf(red[0] / D + __EPS__)
               * (is_q ? (float)@in1(d) : (float)@in2(d));
    // The reference path writes the normalised value in the model dtype and
    // the rotation reads it back; rounding here keeps the same low bits.
    nv = (float)(in0_type)(nv);
    smem[d] = nv;
    __syncthreads();
    int half = ROT >> 1;
    long p = (long)@in3(t);
    if (d < half) {
        float x1 = smem[d], x2 = smem[d + half];
        float c = (float)@in4(p, d), s = (float)@in4(p, half + d);
        #if VLLM_VECTOR_WIDTH == 4
        float left = fmaf(x1, c, -(x2 * s)), right = fmaf(x1, s, x2 * c);
        #else
        float left = x1 * c - x2 * s, right = x2 * c + x1 * s;
        #endif
        if (is_q) {
            @out0(t, h * D + d) = (out0_type)left;
            @out0(t, h * D + d + half) = (out0_type)right;
        } else {
            @out1(t, kh * D + d) = (out1_type)left;
            @out1(t, kh * D + d + half) = (out1_type)right;
        }
    } else if (d >= ROT) {
        if (is_q) @out0(t, h * D + d) = (out0_type)(nv);
        else @out1(t, kh * D + d) = (out1_type)(nv);
    }
}
qkv_fused<<<in0_shape0 * (__HQ__ + 2 * __HK__), __D__, 2 * __D__ * sizeof(float)>>>(@ARGS);
"""


@lru_cache(maxsize=64)
def _qkv_norm_rope_source(head_dim, q_heads, kv_heads, rotary_dim, epsilon):
    return (_QKV_SRC.replace("__D__", str(head_dim))
                    .replace("__HQ__", str(q_heads))
                    .replace("__HK__", str(kv_heads))
                    .replace("__ROT__", str(rotary_dim))
                    .replace("__EPS__", epsilon))


def _qkv_norm_rope(qkv, q_weight, k_weight, positions, cache,
                   head_dim, q_heads, kv_heads, rotary_dim, is_neox, eps):
    """Split packed qkv and normalise/rotate q and k in one kernel."""
    if os.environ.get("JITTOR_VLLM_QKV_FUSED", "1") == "0":
        return None
    if not jt.flags.use_cuda:
        return None
    if not (is_neox and rotary_dim == head_dim and head_dim <= 256):
        return None
    if head_dim & (head_dim - 1):
        return None
    if not _is_float_dtype(qkv.dtype):
        return None
    tokens = int(qkv.shape[0])
    expected = (q_heads + 2 * kv_heads) * head_dim
    if int(qkv.shape[-1]) != expected:
        return None
    header = ""
    epsilon = repr(float(eps))
    if (HAS_KERNEL_FRONTEND and str(qkv.dtype) in _VLLM_NORM_DTYPES
            and head_dim % 8 == 0 and _native_cuda_active(jt)):
        width = 4 if str(qkv.dtype).endswith("float32") else 8
        if width == 4:
            epsilon += "f"
        header = f"#include <cub/block/block_reduce.cuh>\n#define VLLM_VECTOR_WIDTH {width}\n"
    source = _qkv_norm_rope_source(head_dim, q_heads, kv_heads, rotary_dim, epsilon)
    return jt.code([(tokens, q_heads * head_dim),
                    (tokens, kv_heads * head_dim),
                    (tokens, kv_heads * head_dim)],
                   [_out_dtype(qkv.dtype)] * 3,
                   [qkv, q_weight, k_weight, positions, cache],
                   cuda_header=header, cuda_src=source)


def patch_qwen3_attention(module):
    """Group Qwen3's paired Q/K RMSNorm calls on accelerator inference."""

    layer = getattr(module, "Qwen3Attention", None)
    if layer is None or getattr(layer, _PATCHED, False):
        return False
    original = layer.forward
    invariant = os.environ.get("VLLM_BATCH_INVARIANT") == "1"
    static_cache_enabled = (
        os.environ.get("JITTOR_VLLM_QK_STATIC_CACHE", "1") != "0"
    )

    def forward(self, positions, hidden_states):
        # Qwen3-VL supplies three M-RoPE position channels.  The fused CUDA
        # path below indexes one scalar position per token; retain vLLM's
        # original attention path for this different position layout.
        if len(positions.shape) != 1 or (HAS_KERNEL_FRONTEND and invariant):
            return original(self, positions, hidden_states)
        state = (self.__dict__.get("_jittor_qk_static_state")
                 if static_cache_enabled else None)
        if state is None:
            q_weight = getattr(getattr(self, "q_norm", None), "weight", None)
            k_weight = getattr(getattr(self, "k_norm", None), "weight", None)
            values = hidden_states, q_weight, k_weight
            accelerator = _acl_active(jt) or _native_cuda_active(jt) or _rocm_active(jt)
            if not (
                accelerator and jt.flags.use_cuda
                and getattr(jt.flags, "no_grad", 0)
                and all(isinstance(value, jt.Var) for value in values)
                and all(str(value.dtype) in (
                    "float16", "torch.float16",
                    "bfloat16", "torch.bfloat16",
                    "float32", "torch.float32") for value in values)
                and hasattr(self, "head_dim")
                and hasattr(self, "q_size")
                and hasattr(self, "kv_size")
            ):
                return original(self, positions, hidden_states)
            acl_active = _acl_active(jt)
            tp_size = max(
                1,
                int(getattr(self, "total_num_heads", self.num_heads))
                // int(self.num_heads),
            )
            state = (
                q_weight,
                k_weight,
                acl_active,
                tp_size,
                jt.nn.has_qk_rms_norm_rotary(),
            )
            if static_cache_enabled:
                self.__dict__["_jittor_qk_static_state"] = state
        else:
            # CUDA/no-grad are dynamic process state; keep these two cheap
            # guards even though the loaded parameters and model geometry are
            # fixed for the lifetime of a vLLM model runner.
            if not (jt.flags.use_cuda and getattr(jt.flags, "no_grad", 0)):
                return original(self, positions, hidden_states)
        q_weight, k_weight, acl_active, tp_size, grouped_available = state

        qkv, _ = self.qkv_proj(hidden_states)
        rope_cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)
        if rope_cache is None:
            rope_cache = self.rotary_emb.cos_sin_cache
        packed = _qkv_norm_rope(
            qkv, q_weight, k_weight, positions, rope_cache,
            self.head_dim, self.q_size // self.head_dim,
            self.kv_size // self.head_dim,
            self.rotary_emb.rotary_dim, self.rotary_emb.is_neox_style,
            self.q_norm.variance_epsilon)
        if packed is not None:
            q, k, v = packed
            return self.o_proj(self.attn(q, k, v))[0]
        q, k, v = qkv.split(
            [self.q_size, self.kv_size, self.kv_size], dim=-1)
        if HAS_KERNEL_FRONTEND and str(qkv.dtype) in _VLLM_NORM_DTYPES and not acl_active:
            q = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim)).view(q.shape)
            k = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim)).view(k.shape)
            q, k = self.rotary_emb(positions, q, k)
            return self.o_proj(self.attn(q, k, v))[0]
        grouped = None
        # The CUDA kernel covers batched decode and prefill, but TP>2 batch
        # measurements regress from changed lazy-graph/collective scheduling;
        # keep that case on the split path.  ACL also retains its established
        # single-token contract until independently validated at larger sizes.
        single_token = True
        if acl_active or tp_size > 2:
            single_token = int(positions.numel()) == 1
        if (
            grouped_available
            and (not acl_active or single_token)
            and (tp_size <= 2 or single_token)
        ):
            cache = (self.__dict__.get("_jittor_qk_rope_cache")
                     if static_cache_enabled else None)
            if cache is None:
                cache = self.rotary_emb._match_cos_sin_cache_dtype(q)
                if cache is None:
                    cache = self.rotary_emb.cos_sin_cache
                if static_cache_enabled:
                    self.__dict__["_jittor_qk_rope_cache"] = cache
            grouped = jt.nn.qk_rms_norm_rotary(
                positions,
                q,
                k,
                q_weight,
                k_weight,
                cache,
                self.head_dim,
                self.rotary_emb.rotary_dim,
                self.rotary_emb.is_neox_style,
                self.q_norm.variance_epsilon,
            )
        if grouped is not None:
            q, k = grouped
            output, _ = self.o_proj(self.attn(q, k, v))
            return output
        rope_cache = self.rotary_emb._match_cos_sin_cache_dtype(q)
        if rope_cache is None:
            rope_cache = self.rotary_emb.cos_sin_cache
        fused = _qk_norm_rope(
            positions, q, k, q_weight, k_weight, rope_cache,
            self.head_dim, self.rotary_emb.rotary_dim,
            self.rotary_emb.is_neox_style, self.q_norm.variance_epsilon)
        if fused is not None:
            q, k = fused
            return self.o_proj(self.attn(q, k, v))[0]
        q_shape, k_shape = q.shape, k.shape
        q = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
        k = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
        q, k = jt.nn.dual_rms_norm(
            q,
            k,
            q_weight,
            k_weight,
            self.q_norm.variance_epsilon,
        )
        q, k = q.view(q_shape), k.view(k_shape)
        q, k = self.rotary_emb(positions, q, k)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output

    set_attr(layer, "forward", forward)
    set_attr(layer, _PATCHED, True)

    return True


#: Module path -> the patch that runs once that module has defined its classes.
def _sampling_is_plain_greedy(sampler, idx_mapping_np, return_logprobs):
    """Every active request is greedy with default parameters.

    Then ``sample`` is an argmax: no penalty, bias, bad-word, min-p, top-k or
    top-p processing runs, and the Triton gumbel sampler would compute the
    argmax through a launch of its own. Only the host mirrors of the request
    state are read, so the check costs a few numpy compares.
    """
    if return_logprobs or idx_mapping_np.size == 0:
        return False
    states = sampler.sampling_states
    active = idx_mapping_np
    if sampler.needs_logits_processing[active].any():
        return False
    if not (states.temperature.np[active] == 0).all():
        return False
    return True


def patch_greedy_sampler(module):
    """Sample plain greedy decode with one argmax instead of the gumbel launch."""
    if os.environ.get("JITTOR_VLLM_GREEDY_SAMPLER", "1") == "0":
        return False
    cls = getattr(module, "Sampler", None)
    if cls is None or getattr(cls, _PATCHED, False):
        return False
    original = cls.sample

    def sample(self, logits, expanded_idx_mapping, idx_mapping,
               idx_mapping_np, pos, input_ids, expanded_local_pos,
               return_logprobs=False):
        if _sampling_is_plain_greedy(self, idx_mapping_np, return_logprobs):
            return logits.argmax(dim=-1).to(jt.int64), logits
        return original(self, logits, expanded_idx_mapping, idx_mapping,
                        idx_mapping_np, pos, input_ids, expanded_local_pos,
                        return_logprobs)

    set_attr(cls, "sample", sample)
    set_attr(cls, _PATCHED, True)
    return True


def patch_invariant_logprobs(module):
    """Honor vLLM's alternate log-softmax when the Torch shim runs the sampler."""
    cls = getattr(module, "Sampler", None)
    if (cls is None or os.environ.get("VLLM_BATCH_INVARIANT") != "1"
            or getattr(cls, "_jittor_invariant_logprobs", False)
            or not HAS_KERNEL_FRONTEND or not _native_cuda_active(jt)):
        return False
    from vllm.model_executor.determinism.batch_invariant import _log_softmax_kernel

    def compute_logprobs(logits):
        x = logits.float().contiguous()
        width = int(x.shape[-1])
        flat = x.reshape(-1, width)
        output = kernel_api.triton_call(
            _log_softmax_kernel, flat, kernel_api.TensorSpec(flat.shape, flat.dtype),
            width, width, width, grid=(int(flat.shape[0]),), BLOCK_SIZE=1024)
        return output.reshape(x.shape)

    set_attr(cls, "compute_logprobs", staticmethod(compute_logprobs))
    set_attr(cls, "_jittor_invariant_logprobs", True)
    return True


def patch_vllm_parameter(module):
    """Avoid redundant __torch_function__ double-dispatch on BasevLLMParameter.

    BasevLLMParameter.__torch_function__ merely calls super().__torch_function__,
    which on nn.Parameter is torch._C._disabled_torch_function_impl. Setting the
    disabled sentinel directly lets Jittor's fast path recognize vLLM weights as
    plain Parameters without double-dispatching every linear/embedding op.
    """
    cls = getattr(module, "BasevLLMParameter", None)
    if cls is None or getattr(cls, _PATCHED, False):
        return False
    import torch
    base_tf = vars(torch.nn.Parameter).get("__torch_function__")
    if base_tf is None:
        return False
    if not isinstance(base_tf, staticmethod):
        base_tf = staticmethod(base_tf)
    set_attr(cls, "__torch_function__", base_tf)
    set_attr(cls, _PATCHED, True)
    return True


PATCHES = {
    "vllm.model_executor.parameter": patch_vllm_parameter,
    "vllm.v1.sample.sampler": patch_invariant_logprobs,
    "vllm.model_executor.layers.layernorm": patch_rms_norm,
    "vllm.model_executor.layers.rotary_embedding.base": patch_rotary_embedding,
    "vllm.model_executor.layers.activation": patch_activations,
    "vllm.model_executor.models.qwen3": patch_qwen3_attention,
    "vllm.v1.worker.gpu.sample.sampler": patch_greedy_sampler,
}
