"""Actual ACL paged attention for V2's original head-major KV allocation.

CUSTOM is an out-of-tree attention provider, not a FlashAttention capability.
All K/V and attention arithmetic stays on ACL; only integer metadata is read
on Host. The public Jittor paged-attention API supplies the actual kernel.
"""
import torch
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl, AttentionType, MultipleOf
from vllm.v1.kv_cache_interface import KVCacheLayout
from .trace_attention import Builder, Metadata
from . import trace_replay as api


def validate_geometry(query, cache, output, metadata, heads, kv_heads, dim):
    """Validate V2 logical geometry before either a write or attention call."""
    if (query.ndim != 3 or tuple(query.shape[1:]) != (heads, dim)
            or tuple(output.shape) != tuple(query.shape) or cache.ndim != 4
            or cache.shape[1] != kv_heads or cache.shape[3] != 2 * dim
            or query.dtype != cache.dtype or query.dtype != output.dtype
            or query.dtype != torch.float32
            or type(metadata) is not Metadata
            or metadata.query_start_loc.ndim != 1 or metadata.seq_lens.ndim != 1
            or metadata.block_table.ndim != 2 or metadata.slot_mapping.ndim != 1
            or any(t.dtype not in (torch.int32, torch.int64) for t in (
                metadata.query_start_loc, metadata.seq_lens, metadata.block_table, metadata.slot_mapping))
            or metadata.num_actual_tokens > query.shape[0]
            or metadata.num_actual_tokens < 0):
        raise ValueError('ACL V2 attention shape/dtype/metadata contract changed')


class Implementation(AttentionImpl):
    supports_dcp = False
    supports_pcp = False

    def __init__(self, num_heads, head_size, scale, num_kv_heads=None,
                 alibi_slopes=None, sliding_window=None, kv_cache_dtype='auto',
                 logits_soft_cap=None, attn_type=AttentionType.DECODER,
                 kv_sharing_target_layer_name=None, sinks=None):
        if (attn_type != AttentionType.DECODER or alibi_slopes is not None
                or sliding_window is not None or kv_cache_dtype != 'auto'
                or logits_soft_cap is not None or kv_sharing_target_layer_name is not None
                or sinks is not None):
            raise NotImplementedError('ACL V2 supports plain unquantized causal attention only')
        self.num_heads = num_heads
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.kv_sharing_target_layer_name = None
        self.attn_type = attn_type
        self.kv_cache_dtype = kv_cache_dtype
        if min(num_heads, self.num_kv_heads, head_size) <= 0 or num_heads % self.num_kv_heads:
            raise ValueError('ACL V2 head geometry is invalid')

    def _check(self, *tensors):
        from .trace_acl_engine import selected
        if not selected():
            raise RuntimeError('ACL V2 attention requires the explicit ACL provider')
        jt, torch = api._tensors(*tensors)
        if jt.flags.auto_graph_replay != 0:
            raise RuntimeError('V2 forward-context KV metadata requires JT_AUTO_GRAPH_REPLAY=0')
        if jt.core.backend_fallback_count() != 0:
            raise RuntimeError('ACL V2 attention observed backend fallback')
        return jt

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        self._check(key, value, kv_cache, slot_mapping)
        from .acl_kv_cache import write_packed
        write_packed(key, value, kv_cache, slot_mapping)
        kv_cache.sync()

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError('ACL V2 attention output quantization is unsupported')
        # This is the upstream profiler's no-KV pass. Original formal warmup
        # supplies real metadata and takes the complete path below.
        if attn_metadata is None:
            self._check(query, output)
            return output.fill_(0)
        m = attn_metadata
        jt = self._check(query, kv_cache, output, m.query_start_loc, m.seq_lens,
                         m.block_table, m.slot_mapping)
        validate_geometry(query, kv_cache, output, m, self.num_heads, self.num_kv_heads, self.head_size)
        starts = [int(x) for x in m.query_start_loc]
        lengths = [int(x) for x in m.seq_lens]
        if (len(starts) != len(lengths) + 1 or not starts or starts[0] != 0
                or starts[-1] != m.num_actual_tokens
                or any(b < a or n < b - a or n <= 0
                       for a, b, n in zip(starts, starts[1:], lengths))):
            raise ValueError('ACL V2 query offsets and key lengths disagree')
        from .acl_kv_cache import compact_for_attention
        packed, table = compact_for_attention(query, kv_cache, m.seq_lens,
                                              m.block_table, key_lengths=lengths)
        result = jt.nn.paged_attention(query[:m.num_actual_tokens], packed,
            m.query_start_loc, m.seq_lens, table, scale=self.scale, causal=True,
            query_lengths=starts, key_lengths=lengths)
        result.sync()
        # Preserve the original allocation and trailing profiler padding.
        output[:m.num_actual_tokens].copy_(result.reshape(
            (m.num_actual_tokens, self.num_heads, self.head_size)))
        output.sync()
        self._check(output)
        return output


class TraceACLAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update = False
    supported_dtypes = [torch.float32]
    supported_kv_cache_dtypes = ['auto']

    @staticmethod
    def get_name(): return 'CUSTOM'
    @staticmethod
    def get_impl_cls(): return Implementation
    @staticmethod
    def get_builder_cls(): return Builder
    @staticmethod
    def get_supported_kernel_block_sizes(): return [MultipleOf(32)]
    @classmethod
    def supported_kv_cache_layouts(cls): return (KVCacheLayout.LBHNC,)
    @classmethod
    def supports_non_causal(cls): return False
    @classmethod
    def supports_sliding_window(cls): return False
    @classmethod
    def supports_attn_type(cls, attn_type): return attn_type == AttentionType.DECODER
