"""Decode attention in Jittor operations for vLLM 0.29's Triton backend.

vLLM 0.29 stores the cache as ``[blocks, kv_heads, block_size, 2 * head_dim]``
and decodes with CUDA kernels compiled from Triton. Under the Jittor frontend
those launches are opaque: graph replay refuses a trace that contains one, so
every decode step rebuilds and fuses the whole decoder graph again. The same
work is expressible as tensor operations, which a replay can record.

The translation is exact but padded: one step attends over the blocks the
block table names, not over a host-known sequence length, and masks the
positions past ``seq_lens``. That keeps every shape fixed across steps, which
is what a replay needs, and leaves the amount of extra work bounded by the
block table's width.

Prefill and every configuration outside the shapes handled here keep vLLM's
own implementation; the patch defers to it.
"""

import os

import jittor as jt
from jittor.compat.transaction import set_attr

_PATCHED = "_jittor_decode_attention"
_ORIGINAL = "_jittor_original_forward"
_ORIGINAL_UPDATE = "_jittor_original_kv_update"

#: Whether the cache write is forced before attention reads it. Set to 0 to
#: measure the ordering the lazy graph already provides.
_SYNC_KV = os.environ.get("JITTOR_VLLM_KV_SYNC", "1") != "0"

#: The smallest logit a masked position can take. Scores are float32.
_MASKED = -1.0e30


def _scatter_kv(key, value, kv_cache, slot_mapping):
    """Write this step's key/value rows into the paged cache, in place.

    ``slot_mapping`` names one flat slot per token; the cache spells a slot as
    a block and an offset inside it. Both index tensors are device values, so
    nothing is read back to the host.
    """
    block_size = int(kv_cache.shape[2])
    blocks = slot_mapping // block_size
    offsets = slot_mapping % block_size
    rows = jt.concat([key, value], dim=-1)
    kv_cache[blocks, :, offsets, :] = rows
    # The attention that follows reads this cache through a different call.
    # Force the write now so the read cannot be scheduled ahead of it: the
    # dependency vLLM expresses for its own kernels as a dummy tensor has no
    # meaning in a lazy graph that was handed two independent statements.
    if _SYNC_KV:
        jt.sync([kv_cache])
    return kv_cache


def _decode_attention(query, kv_cache, seq_lens, block_table, scale):
    """Single-token attention over the paged cache, padded to the block table.

    ``query`` is ``[requests, heads, head_dim]``; the returned tensor has the
    same shape. Keys and values live in the last axis of the cache, key half
    first, so a gathered page is split there.
    """
    requests, heads, head_dim = (int(size) for size in query.shape)
    kv_heads = int(kv_cache.shape[1])
    block_size = int(kv_cache.shape[2])
    max_blocks = int(block_table.shape[1])
    # A padded block-table entry names no allocation; read block 0 in its
    # place and let the position mask below discard those positions.
    safe_table = jt.where(block_table >= 0, block_table,
                          jt.zeros_like(block_table))
    pages = kv_cache[safe_table]
    # [requests, blocks, kv_heads, block_size, 2 * head_dim] -> one position
    # axis, in block-then-offset order.
    pages = pages.permute(0, 1, 3, 2, 4).reshape(
        (requests, max_blocks * block_size, kv_heads, 2 * head_dim))
    keys = pages[..., :head_dim]
    values = pages[..., head_dim:]
    repeat = heads // kv_heads
    if repeat > 1:
        keys = keys.repeat_interleave(repeat, dim=2)
        values = values.repeat_interleave(repeat, dim=2)
    q = query.reshape((requests, 1, heads, head_dim)).transpose(1, 2)
    k = keys.permute(0, 2, 3, 1)
    v = values.transpose(1, 2)
    scores = jt.nn.matmul(q, k) * scale
    positions = jt.arange(k.shape[-1]).reshape((1, 1, 1, -1))
    mask = positions < seq_lens.reshape((requests, 1, 1, 1))
    scores = jt.where(mask, scores, jt.full_like(scores, _MASKED))
    probs = jt.nn.softmax(scores, dim=-1)
    attended = jt.nn.matmul(probs, v)
    return attended.reshape((requests, heads, head_dim))


def _decode_shapes(attn_metadata, query, kv_cache):
    """Whether this call is a plain decode these operations answer for."""
    if kv_cache.ndim != 4 or getattr(attn_metadata, "use_cascade", False):
        return False
    if getattr(attn_metadata, "max_query_len", None) != 1:
        return False
    requests = int(attn_metadata.seq_lens.numel())
    heads, kv_heads = int(query.shape[1]), int(kv_cache.shape[1])
    return (requests == attn_metadata.num_actual_tokens
            and int(query.shape[0]) == requests
            and kv_heads > 0 and heads % kv_heads == 0)


def patch_triton_attention_impl(module):
    """Route the Triton backend's decode step through Jittor operations.

    Opt-in (``JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1``): the translation has
    only been measured on one checkpoint, and automatic graph replay must stay
    off while it is active. vLLM keeps attention metadata in a context object
    rather than in the module call's arguments, so a replayed graph freezes the
    first step's block table and slot mapping and then decodes from stale
    cache positions. The eager path is the only correct one here.
    """

    if os.environ.get("JITTOR_VLLM_JITTOR_DECODE_ATTENTION", "0") != "1":
        return False
    # This path is only correct without automatic replay; see the docstring.
    # The adapter may not write a framework flag, so a launch that leaves
    # replay on is refused instead of silently replaying stale metadata.
    if jt.flags.auto_graph_replay:
        raise RuntimeError(
            "JITTOR_VLLM_JITTOR_DECODE_ATTENTION requires automatic graph "
            "replay to be off: launch with JT_AUTO_GRAPH_REPLAY=0 (or set "
            "jittor.flags.auto_graph_replay=0) because a replay freezes the "
            "attention metadata vLLM keeps in its forward context")
    impl = getattr(module, "TritonAttentionImpl", None)
    if impl is None or getattr(impl, _PATCHED, False):
        return False
    original = impl.forward
    original_update = impl.do_kv_cache_update
    set_attr(impl, _ORIGINAL, original)
    set_attr(impl, _ORIGINAL_UPDATE, original_update)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        if attn_metadata is not None and output_block_scale is None:
            if _decode_shapes(attn_metadata, query, kv_cache):
                tokens = attn_metadata.num_actual_tokens
                attended = _decode_attention(
                    query[:tokens], kv_cache, attn_metadata.seq_lens,
                    attn_metadata.block_table, self.scale)
                output[:tokens] = attended.reshape(
                    (tokens,) + tuple(output.shape[1:]))
                return output
        return original(self, layer, query, key, value, kv_cache,
                        attn_metadata, output, output_scale,
                        output_block_scale)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        """The same write, with the slot mapping left on the device.

        A padded or per-token-head-quantised write keeps vLLM's kernel: the
        first needs negative slots dropped, the second a different dtype
        layout, and neither is on the decode path this module replaces.
        """
        plain = (
            getattr(self, "attn_type", None) is not None
            and int(key.shape[0]) == int(slot_mapping.numel())
            and kv_cache.ndim == 4
            and int(kv_cache.shape[-1]) == 2 * int(key.shape[-1])
            and not getattr(self, "_is_per_token_head_quant", False)
        )
        if plain:
            _scatter_kv(key, value, kv_cache, slot_mapping)
            return
        return original_update(self, layer, key, value, kv_cache,
                               slot_mapping)

    set_attr(impl, "forward", forward)
    set_attr(impl, "do_kv_cache_update", do_kv_cache_update)
    set_attr(impl, _PATCHED, True)
    return True


PATCHES = {
    "vllm.v1.attention.backends.triton_attn": patch_triton_attention_impl,
}
