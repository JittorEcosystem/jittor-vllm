"""Executor-owned launches for vLLM 0.29's dense Qwen3.5 Gated DeltaNet.

The linear attention pages hold three BF16 convolution rows and a strided
FP32 recurrent matrix per block. The two aliases below retain the actual vLLM
storage. Only the page indices supplied by the scheduler may be updated.
"""
import jittor as jt
from jittor.kernels import (
    BoundOutput, InitializedOutput, TensorSpec, cublas_linear,
    prepare_triton_call, storage_window, triton_call,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    _causal_conv1d_fwd_kernel, _causal_conv1d_update_kernel,
)
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from vllm.third_party.flash_linear_attention.ops.chunk_o import chunk_fwd_kernel_o
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd_kernel,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum_scalar_kernel
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (
    _fused_post_conv_kernel,
)
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode_kernel,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layer_norm_fwd_kernel
from vllm.third_party.flash_linear_attention.ops.solve_tril import (
    merge_16x16_to_64x64_inverse_kernel,
)
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd_kernel
from vllm.triton_utils import tl, triton


def bf16(*shape):
    return TensorSpec(shape, "bfloat16")


def fp32(*shape):
    return TensorSpec(shape, "float32")


@triton.jit
def _publish_state(source, indices, state, STRIDE: tl.constexpr):
    sequence = tl.program_id(1)
    offset = tl.program_id(0) * 512 + tl.arange(0, 512)
    block = tl.load(indices + sequence).to(tl.int64)
    if block > 0:
        # One state has 32 value heads and 128 x 128 entries per head.
        values = tl.load(source + sequence * 524288 + offset)
        tl.store(state + block * STRIDE + offset, values)


# The layout is [Q,K,V,Z,B,A]. Keep the upstream explicitly aligned
# reduction kernels, passing offsets into one projection instead of slicing
# and materializing three temporary gates at every layer.
_normalize = layer_norm_fwd_kernel.fn


@triton.jit
def _recurrent(projected, packed, a_log, dt_bias, output, state, blocks,
               scale, state_stride: tl.constexpr):
    fused_recurrent_gated_delta_rule_packed_decode_kernel(
        projected, packed + 12320, packed + 12288, a_log, dt_bias, output,
        state, state, blocks, scale, 8192, 12352, 12352, state_stride,
        state_stride, 1, 16, 32, 128, 128, 128, 32, 20., True, False,
    )


@triton.jit
def _normalize_packed(hidden, output, weight, packed, rstd, rows, eps,
                      activation: tl.constexpr, pitch: tl.constexpr, block_rows: tl.constexpr):
    # Each token contributes 32 rows of 128 channels. A program never
    # straddles two tokens. The original kernel already adds row * 128.
    token = tl.program_id(0) * block_rows // 32
    gate = packed + 8192 + token * (pitch - 4096)
    _normalize(hidden, output, weight, None, gate, None, rstd,
               128, 128, 128, rows, 128, eps, 128, block_rows,
               False, True, True, True, activation)


class DeltaNet:
    def __init__(self, layer, projection):
        self.name = layer.prefix
        self.conv, self.state = layer.kv_cache
        if (tuple(self.conv.shape[1:]) != (3, 8192)
                or tuple(self.conv.stride()[1:]) != (8192, 1)
                or tuple(self.state.shape[1:]) != (32, 128, 128)
                or tuple(self.state.stride()[1:]) != (16384, 128, 1)
                or self.state.shape[0] != self.conv.shape[0]
                or self.conv.stride(0) < 3 * 8192 or self.state.stride(0) < 524288
                or str(self.conv.dtype) != "torch.bfloat16"
                or str(self.state.dtype) != "torch.float32"
                or layer.conv1d.bias is not None or layer.gqa_interleaved_layout
                or layer.norm.activation not in ("silu", "swish")
                or not layer.norm.norm_before_gate):
            raise ValueError("Incompatible Qwen3.5 convolution or recurrent state layout")
        jt.sync([self.conv, self.state], True, False)
        self.conv_pages = storage_window(self.conv)
        self.state_pages = storage_window(self.state)
        self.conv_weight = layer.conv1d.weight
        self.a_log = layer.A_log
        self.dt_bias = layer.dt_bias
        self.norm = layer.norm.weight
        self.epsilon = layer.norm.eps
        self.activation = layer.norm.activation
        self.qkvz = layer.in_proj_qkvz.weight
        self.ba = layer.in_proj_ba.weight
        self.out = projection(layer.out_proj.weight)
        if (tuple(self.qkvz.shape) != (12288, 2560) or tuple(self.ba.shape) != (64, 2560)
                or tuple(self.conv_weight.shape) != (8192, 1, 4)
                or tuple(self.norm.shape) != (128,)
                or not self.conv_weight.is_contiguous()):
            raise ValueError("Incompatible Qwen3.5 projection or convolution weights")
        self.packed_weight = jt.concat([self.qkvz, self.ba], dim=0)
        self.packed_weight.sync()
        # Keep the original registered parameters and their loading metadata,
        # with disjoint storage windows into the packed projection. The decoder
        # is built once, after loading and before capture.
        self.qkvz.data = self.packed_weight.narrow(0, 0, 12288)
        self.ba.data = self.packed_weight.narrow(0, 12288, 64)
        self.decode_projection = projection(self.packed_weight)
        self.plans = {}

    def _prepare(self, packed, indices):
        batch = packed.shape[0]
        # Supplying original page strides avoids making a contiguous copy of
        # the complete recurrent cache on each single-token step.
        conv = prepare_triton_call(
            _causal_conv1d_update_kernel, packed, self.conv_weight, None,
            BoundOutput(self.conv_pages), indices, None, None, None, None,
            bf16(batch, 8192), batch, 8192, 1, 3, self.conv.shape[0],
            12352, 1, 1, 4, 1, self.conv.stride(0), 1, 8192, 1, 8192, 1, 1, 0,
            HAS_BIAS=False, KERNEL_WIDTH=4, SILU_ACTIVATION=True,
            IS_VARLEN=False, IS_APC_ENABLED=False, IS_SPEC_DECODING=False,
            NP2_STATELEN=4, HAS_NULL_BLOCK=True, BLOCK_N=256, launch_pdl=False,
            grid=(batch, 32), align_16=True,
        )
        projected = jt.empty((batch, 8192), dtype="bfloat16")
        hidden = jt.empty((batch, 4096), dtype="bfloat16")
        # Match the upstream aligned specialization. Changing the Triton
        # vector width can change the FP32 reductions feeding the BF16 stores.
        recurrent = prepare_triton_call(
            _recurrent, projected, packed, self.a_log, self.dt_bias, bf16(batch, 4096),
            BoundOutput(self.state_pages), indices, 128**-0.5, self.state.stride(0),
            grid=(4, batch * 32), num_warps=1, num_stages=3, align_16=True,
        )
        norm = prepare_triton_call(
            _normalize_packed, hidden, bf16(batch, 4096), self.norm,
            packed, fp32(batch * 32), batch * 32, self.epsilon, self.activation, 12352, 1,
            grid=(batch * 32, 1), num_warps=1, align_16=True,
        )
        return conv, recurrent, norm

    def decode(self, x, indices):
        batch = x.shape[0]
        packed = self.decode_projection(x)
        if batch not in self.plans:
            jt.sync([self.conv_pages, self.state_pages])
            self.plans[batch] = self._prepare(packed, indices)
        conv, recurrent, norm = self.plans[batch]
        if not self.conv_pages.is_finished:
            self.conv_pages.sync()
        _, projected = conv(packed, self.conv_weight, self.conv_pages, indices)
        hidden, _ = recurrent(projected, packed, self.a_log, self.dt_bias, self.state_pages, indices)
        gated, _ = norm(hidden, self.norm, packed)
        return self.out(gated)

    def prefill(self, x, indices, starts, chunks, offsets, batch_ids, tile_ids, initial):
        """Fresh sequences only. All chunk and cache indices are live inputs."""
        tokens = x.shape[0]
        batch = indices.numel()
        count = chunks.shape[0]
        packed = cublas_linear(x, self.qkvz)
        gates = cublas_linear(x, self.ba)
        a, beta = gates[:, 32:].contiguous(), gates[:, :32].contiguous()
        _, convolved = triton_call(
            _causal_conv1d_fwd_kernel, packed, self.conv_weight, None,
            BoundOutput(self.conv_pages), indices, initial, starts, batch_ids, tile_ids,
            None, None, None, None, bf16(tokens, 8192), 8192, self.conv.shape[0],
            1, 12288, 4, 1, self.conv.stride(0), 1, 8192, 1, 1, 8192, 0, -1, 0,
            False, 4, True, False, True, 4, 8, 256, False,
            grid=(batch_ids.numel(), 32), num_stages=2,
        )
        q, k, v, decay, beta = triton_call(
            _fused_post_conv_kernel, convolved, a, beta, self.a_log, self.dt_bias,
            bf16(tokens, 16, 128), bf16(tokens, 16, 128), bf16(tokens, 32, 128),
            fp32(tokens, 32), fp32(tokens, 32), 8192, 32, 32, 2048, 2048, 4096,
            tokens, 16, 32, 128, 128, True, 1e-6, False, 20., 16, 128, 128,
            grid=((tokens + 15) // 16, 48), num_warps=4, num_stages=2,
        )
        grid = (count, 32)
        # Bind the original FLA kernels below the heuristics/autotune wrappers
        # so capture uses a fixed reduction order across independent runs.
        decay = triton_call(
            chunk_local_cumsum_scalar_kernel.fn.fn, decay, fp32(tokens, 32),
            starts, chunks, tokens, 1, 32, 64, False, True, False,
            grid=grid, num_warps=8, num_stages=3,
        )
        gram = triton_call(
            chunk_scaled_dot_kkt_fwd_kernel.fn.fn, k, beta, decay, fp32(tokens, 32, 64),
            starts, chunks, tokens, 32, 16, 128, 64, 64, True, True, False,
            grid=grid, num_warps=8, num_stages=3,
        )
        # The triangular kernel leaves upper tiles untouched.
        inverse = triton_call(
            merge_16x16_to_64x64_inverse_kernel.fn.fn, gram,
            InitializedOutput(jt.zeros((tokens, 32, 64), "bfloat16")),
            starts, chunks, tokens, 32, 64, False, True, "ieee",
            grid=grid, num_warps=4, num_stages=3,
        )
        w, u = triton_call(
            recompute_w_u_fwd_kernel.fn.fn, k, v, beta, bf16(tokens, 32, 128),
            bf16(tokens, 32, 128), inverse, decay, starts, chunks, tokens, 32, 16,
            128, 128, 64, 64, 64, True, grid=grid, num_warps=2, num_stages=4,
        )
        new_value, h, final = triton_call(
            chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn.fn, k, u, w,
            bf16(tokens, 32, 128), decay, None, bf16(count, 32, 128, 128), None,
            fp32(batch, 32, 128, 128), starts, offsets, tokens, 32, 16, 128, 128,
            64, 32, True, False, False, True, True, True, False,
            grid=(4, batch * 32), num_warps=4, num_stages=3,
        )
        triton_call(_publish_state, final, indices, BoundOutput(self.state_pages),
                    self.state.stride(0), grid=(1024, batch))
        hidden = triton_call(
            chunk_fwd_kernel_o.fn.fn, q, k, new_value, h, decay, bf16(tokens, 4096),
            starts, chunks, 128**-0.5, tokens, 32, 16, 128, 128, 64, 64, 32, True, True,
            grid=(4, count, 32), num_warps=4, num_stages=2,
        )
        gated, _ = triton_call(
            _normalize_packed, hidden, bf16(tokens, 4096), self.norm, packed,
            fp32(tokens * 32), tokens * 32, self.epsilon, self.activation, 12288, 4,
            grid=(tokens * 8, 1), num_warps=1,
        )
        return self.out(gated)
