"""Paged Triton attention plans for the text-only Qwen3.5-4B decoder."""
import jittor as jt
from jittor.kernels import BoundOutput, prepare_triton_call, storage_window
from vllm.model_executor.layers.fused_qk_norm_rope import _fused_qk_rmsnorm_rope_gate_kernel
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_unified_attention import kernel_unified_attention, reduce_segments

from .qwen35_gdn import bf16, fp32


@triton.jit
def _rotate(packed, q, k, gate, q_norm, k_norm, table, positions, stride):
    # Q and gate are interleaved per head. Keys begin after 16 * 2 * 256.
    _fused_qk_rmsnorm_rope_gate_kernel(
        packed, packed + 8192, q, k, gate, q_norm, k_norm, table, positions,
        10240, 10240, 4096, 1024, 4096, 64, stride, 1, 16, 4, 256, 64, 32,
        1e-6, 1., tl.bfloat16, 256, 32, True, True, 11, 10,
    )


# The slot table is a row slice of the scheduler's int64 arena. An odd
# token capacity can put that row at an eight-byte offset. Only this scalar
# lookup lacks a 16-byte guarantee. Keep the data and cache paths vectorized.
@triton.jit(do_not_specialize_on_alignment=["slots"])
def _store_kv(key, packed, slots, cache):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + token).to(tl.int64)
    if slot >= 0:
        channel = tl.arange(0, 256)
        k = tl.load(key + token * 1024 + head * 256 + channel)
        # Q and its output gate take 8192 elements, followed by 1024 keys.
        v = tl.load(packed + token * 10240 + 9216 + head * 256 + channel)
        target = cache + slot * 2048 + head * 512 + channel
        tl.store(target, k)
        tl.store(target + 256, v)


class GatedAttention:
    def __init__(self, layer, projection):
        self.name = layer.attn.layer_name
        self.rotary = layer.rotary_emb.cos_sin_cache
        cache = layer.attn.kv_cache
        if (cache.ndim != 4 or cache.shape[1] != 4 or cache.shape[3] != 512
                or tuple(cache.stride()) != (cache.shape[2] * 2048, 512, 2048, 1)
                or str(cache.dtype) != "torch.bfloat16"
                or not layer.use_fused_qk_norm_rope_gate
                or layer.rotary_emb.rotary_dim != 64
                or tuple(layer.rotary_emb.mrope_section) != (11, 11, 10)
                or not layer.rotary_emb.mrope_interleaved
                or self.rotary.shape[1] != 64):
            raise ValueError("Incompatible Qwen3.5 attention cache or rotary layout")
        self.cache = cache
        self.block_size = cache.shape[2]
        value_view = cache[:, :, :, 256:]
        jt.sync([cache, value_view], True, False)
        self.keys = storage_window(cache)
        self.values = storage_window(value_view)
        self.q_norm = layer.q_norm.weight
        self.k_norm = layer.k_norm.weight
        self.qkv = projection(layer.qkv_proj.weight)
        self.out = projection(layer.o_proj.weight)
        self.plans = {}

    def _prepare(self, packed, positions, starts, lengths, blocks, slots):
        tokens = packed.shape[0]
        requests = lengths.numel()
        prefill = tokens != requests
        query = jt.empty((tokens, 4096), dtype="bfloat16")
        key = jt.empty((tokens, 1024), dtype="bfloat16")
        query_out = bf16(tokens, 4096)
        rotate = prepare_triton_call(
            _rotate, packed, query_out, bf16(tokens, 1024), query_out,
            self.q_norm, self.k_norm, self.rotary, positions, tokens,
            grid=(tokens, 20), num_warps=4, num_stages=2, align_16=True,
        )
        store = prepare_triton_call(
            _store_kv, key, packed, slots, BoundOutput(self.keys),
            grid=(tokens, 4), num_warps=1, align_16=True,
        )
        # Upstream 3D attention writes per-segment FP32 accumulators. Its
        # output_ptr is unused until the reduction, so bind the query there.
        segments = fp32(tokens, 16, 16, 256)
        statistics = fp32(tokens, 16, 16)
        grid = (tokens // 4 + requests, 4)
        args = dict(
            output_ptr=query_out if prefill else query, query_ptr=query,
            key_cache_ptr=self.keys, value_cache_ptr=self.values, sink_ptr=None,
            block_tables_ptr=blocks, seq_lens_ptr=lengths, alibi_slopes_ptr=None,
            qq_bias_ptr=None, scale=0.0625, q_scale=None, k_scale=None, v_scale=None,
            out_scale=1., softcap=0., num_query_heads=16, num_queries_per_kv=4,
            block_table_stride=blocks.stride(0), query_stride_0=4096, query_stride_1=256,
            output_stride_0=4096, output_stride_1=256, qq_bias_stride_0=0,
            BLOCK_SIZE=self.block_size, TILE_SIZE=32 if prefill else 16,
            HEAD_SIZE=256, HEAD_SIZE_PADDED=256, USE_ALIBI_SLOPES=False,
            USE_ALIBI_SQRT=False, USE_QQ_BIAS=False, USE_SOFTCAP=False,
            USE_SINKS=False, SLIDING_WINDOW=0, USE_CAUSAL=True,
            USE_PER_SEQ_CAUSAL=False, per_seq_causal_ptr=None, USE_MM_PREFIX=False,
            MAX_MM_RANGES=0, mm_prefix_range_ptr=None, rswa_prefix_lens_ptr=lengths,
            R_SWA_WINDOW=0, USE_R_SWA=False, query_start_len_ptr=starts,
            BLOCK_Q=4, num_seqs=requests, BLOCK_M=16,
            NUM_SEGMENTS_PER_SEQ=1 if prefill else 16, USE_FP8=False, IS_3D=not prefill,
            segm_output_ptr=None if prefill else segments,
            segm_max_ptr=None if prefill else statistics,
            segm_expsum_ptr=None if prefill else statistics,
        )
        for cache in ("k", "v"):
            for axis, stride in enumerate((2048 * self.block_size, 2048, 512, 1)):
                args[f"stride_{cache}_cache_{axis}"] = stride
        bound = kernel_unified_attention.signature.bind(**args)
        bound.apply_defaults()
        attention = prepare_triton_call(
            kernel_unified_attention, *bound.args,
            grid=grid if prefill else (*grid, 16), align_16=True,
        )
        if prefill:
            return rotate, store, attention, None
        partial = jt.empty(segments.shape, dtype="float32")
        stats = jt.empty(statistics.shape, dtype="float32")
        reduce = prepare_triton_call(
            getattr(reduce_segments, "kernel", reduce_segments),
            query_out, partial, stats, stats, lengths, requests, 16, 1.,
            4096, 256, blocks.stride(0), 16, 256, 256, starts, 4, 16, False,
            grid=(tokens, 16), align_16=True,
        )
        return rotate, store, attention, reduce

    def run(self, x, positions, starts, lengths, blocks, slots):
        packed = self.qkv(x)
        shape = (x.shape[0], lengths.numel(), tuple(blocks.shape))
        if shape not in self.plans:
            self.plans[shape] = self._prepare(packed, positions, starts, lengths, blocks, slots)
        rotate, store, attention, reduce = self.plans[shape]
        q, k, gate = rotate(packed, self.q_norm, self.k_norm, self.rotary, positions)
        updated = store(k, packed, slots, self.keys)
        if reduce is None:
            result = attention(q, updated, self.values, blocks, lengths, lengths, starts)
        else:
            partial, maxima, sums = attention(q, q, updated, self.values, blocks,
                                              lengths, lengths, starts)
            result = reduce(partial, maxima, sums, lengths, starts)
        return self.out(result * jt.sigmoid(gate))
