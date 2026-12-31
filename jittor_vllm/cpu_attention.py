"""Dense CPU attention for the verified vLLM CPU wheel, using the Jittor frontend."""

import math
import os
from pathlib import Path

from . import cpu_pages


def _cpu(*values):
    for x in values:
        if x is not None and x.device.type != "cpu":
            raise ValueError("Expected CPU tensors")


def _check_cache(dtype, k_scale=1., v_scale=1.):
    if dtype != "auto" or k_scale != 1. or v_scale != 1.:
        raise NotImplementedError("Only unquantized CPU KV caches are supported")


def _memory(nodes):
    """Support first-touch allocation within a single pinned NUMA domain."""
    if len(nodes) != 1:
        raise NotImplementedError("Multi-node CPU memory binding")
    node = Path("/sys/devices/system/node") / ("node%d" % nodes[0])
    if not all((node / ("cpu%d" % c)).exists() for c in os.sched_getaffinity(0)):
        raise RuntimeError("CPU affinity is outside the requested memory domain")
    allowed = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                   if line.startswith("Mems_allowed:"))
    if not (int(allowed.replace(",", ""), 16) & (1 << nodes[0])):
        raise RuntimeError("Requested memory node is unavailable")


def _slots(starts, positions, block_table, slot_mapping, block_size):
    import torch
    _cpu(starts, positions, block_table, slot_mapping)
    slots = cpu_pages.map_slots(starts, positions, block_table, slot_mapping, block_size)
    if slots:
        slot_mapping[:len(slots)].copy_(torch.tensor(slots, dtype=slot_mapping.dtype))


def _schedule(num_reqs, num_heads, num_kv_heads, head_dim, seq_lens, dtype, query_start_loc,
              causal, sliding_window_size, isa, enable_kv_split, dynamic_causal=None,
              kv_cache_dtype="auto"):
    import torch
    _cpu(seq_lens, query_start_loc, dynamic_causal)
    _check_cache(kv_cache_dtype)
    if min(num_heads, num_kv_heads, head_dim) < 1 or num_heads % num_kv_heads:
        raise ValueError("Invalid attention heads")
    rows = cpu_pages.schedule_rows(query_start_loc, seq_lens)
    if len(rows) != num_reqs:
        raise ValueError("Batch metadata mismatch")
    return torch.tensor(rows, dtype=torch.int64).reshape(num_reqs, 4)


def _store(key, value, key_cache, value_cache, slot_mapping, isa,
           k_scale=1., v_scale=1., kv_cache_dtype="auto"):
    import jittor as jt
    _cpu(key, value, key_cache, value_cache, slot_mapping)
    _check_cache(kv_cache_dtype, k_scale, v_scale)
    pages, heads, block, width = cpu_pages.cache_shape(key_cache, value_cache)
    if (value.shape != key.shape or tuple(key.shape[1:]) != (heads, width)
            or not (key.dtype == value.dtype == key_cache.dtype)):
        raise ValueError("Incompatible KV shapes or dtypes")
    spans = cpu_pages.write_spans(slot_mapping, len(key), pages, block)
    # K/V projections can share a lazy fused output. Finish both reads before
    # mutating either half of the paged storage, then publish the updated views.
    jt.sync([key, value], True, False)
    for page, start, lo, hi in spans:
        for cache, source in ((key_cache, key), (value_cache, value)):
            cache[page, :, start:start + hi - lo, :].copy_(source[lo:hi].transpose(0, 1))
    jt.sync([key_cache, value_cache], True, False)


def _read(cache, indices, count):
    pages = cache.index_select(0, indices)
    heads, width = cache.shape[1], cache.shape[3]
    return pages.permute(0, 2, 1, 3).reshape(-1, heads, width)[:count].transpose(0, 1)


def _grouped_attention(query, key, value, scale, causal):
    """Use one batch per KV head and right-align queries with any cached prefix."""
    import torch
    heads, count, width = key.shape
    length, query_heads, _ = query.shape
    group = query_heads // heads
    q = query.transpose(0, 1).reshape(heads, group * length, width).float()
    logits = torch.bmm(q, key.float().transpose(1, 2)) * scale
    if causal and length > 1:
        mask = torch.arange(count)[None, :] > (torch.arange(length)[:, None] + count - length)
        logits = logits.reshape(query_heads, length, count).masked_fill(mask, float("-inf"))
        logits = logits.reshape(heads, group * length, count)
    scores = torch.softmax(logits, dim=-1)
    values = torch.bmm(scores, value.float()).reshape(query_heads, length, width)
    return values.transpose(0, 1)


def _attend(query, key_cache, value_cache, output, query_start_loc, seq_lens, scale, causal,
            alibi_slopes, sliding_window, block_table, softcap, scheduler_metadata, s_aux,
            dynamic_causal=None, k_scale=1., v_scale=1., kv_cache_dtype="auto"):
    import jittor as jt
    _cpu(query, key_cache, value_cache, output, query_start_loc, seq_lens, block_table,
         scheduler_metadata, dynamic_causal)
    _check_cache(kv_cache_dtype, k_scale, v_scale)
    if alibi_slopes is not None or s_aux is not None or softcap or sliding_window != -1:
        raise NotImplementedError("This backend supports global attention without bias or sinks")
    pages, heads, block, width = cpu_pages.cache_shape(key_cache, value_cache)
    if (len(query.shape) != 3 or query.shape[-1] != width or query.shape[1] < 1
            or query.shape[1] % heads or output.shape != query.shape
            or not (key_cache.dtype == query.dtype == output.dtype)
            or not math.isfinite(scale)):
        raise ValueError("Incompatible attention inputs")
    plan = cpu_pages.read_plan(query_start_loc, seq_lens, scheduler_metadata, block_table,
                               len(query), pages, block, causal, dynamic_causal)
    for lo, hi, count, masked, ids in plan:
        key = _read(key_cache, ids, count)
        value = _read(value_cache, ids, count)
        result = _grouped_attention(query[lo:hi], key, value, scale, masked)
        output[lo:hi].copy_(result.to(output.dtype))
    # The operator returns no tensor, so its caller cannot carry a dependency.
    jt.sync([output], True, False)


def _mla_decode_kvcache(out, query, kv_cache, scale, block_tables, seq_lens):
    """Compute one compressed-cache attention query per sequence."""
    import torch

    _cpu(out, query, kv_cache, block_tables, seq_lens)
    if (len(query.shape) != 3 or len(kv_cache.shape) != 3 or len(out.shape) != 3
            or tuple(out.shape[:2]) != tuple(query.shape[:2])
            or kv_cache.shape[-1] != query.shape[-1] or not 0 < out.shape[-1] <= query.shape[-1]
            or not query.is_floating_point() or not out.dtype == query.dtype == kv_cache.dtype
            or not math.isfinite(scale)):
        raise ValueError("Incompatible CPU MLA inputs")
    pages, block, width = kv_cache.shape
    plan = cpu_pages.mla_plan(seq_lens, block_tables, len(query), pages, block)
    if not plan:
        return

    results = []
    for row, (count, ids) in enumerate(plan):
        if not count:
            results.append(torch.zeros_like(out[row]))
            continue
        # All heads share one latent KV vector per token. Only keys use
        # the trailing rotary dimensions. Never score padded cache rows.
        kv = kv_cache.index_select(0, ids).reshape(-1, width)[:count].float()
        scores = torch.matmul(query[row].float(), kv.t()) * scale
        weights = torch.softmax(scores, dim=-1)
        results.append(torch.matmul(weights, kv[:, :out.shape[-1]]).to(out.dtype))
    out.copy_(torch.stack(results))


SCHEMAS = (
    ("mla_decode_kvcache",
     "mla_decode_kvcache(Tensor! out, Tensor query, Tensor kv_cache, float scale, "
     "Tensor block_tables, Tensor seq_lens) -> ()"),
    ("init_cpu_memory_env", "init_cpu_memory_env(int[] nodes) -> ()"),
    ("compute_slot_mapping_kernel_impl",
     "compute_slot_mapping_kernel_impl(Tensor query_start_loc, Tensor positions, Tensor block_table, "
     "Tensor! slot_mapping, int block_size) -> ()"),
    ("get_scheduler_metadata",
     "get_scheduler_metadata(int num_reqs, int num_heads, int num_kv_heads, int head_dim, "
     "Tensor seq_lens, ScalarType dtype, Tensor query_start_loc, bool causal, int sliding_window_size, "
     "str isa, bool enable_kv_split, Tensor? dynamic_causal=None, str kv_cache_dtype='auto') -> Tensor"),
    ("cpu_attn_reshape_and_cache",
     "cpu_attn_reshape_and_cache(Tensor key, Tensor value, Tensor! key_cache, Tensor! value_cache, "
     "Tensor slot_mapping, str isa, float k_scale=1., float v_scale=1., str kv_cache_dtype='auto') -> ()"),
    ("cpu_attention_with_kv_cache",
     "cpu_attention_with_kv_cache(Tensor query, Tensor key_cache, Tensor value_cache, Tensor! output, "
     "Tensor query_start_loc, Tensor seq_lens, float scale, bool causal, Tensor? alibi_slopes, "
     "int sliding_window, Tensor block_table, float softcap, Tensor scheduler_metadata, Tensor? s_aux, "
     "Tensor? dynamic_causal=None, float k_scale=1., float v_scale=1., str kv_cache_dtype='auto') -> ()"),
)

IMPLEMENTATIONS = {
    "mla_decode_kvcache": _mla_decode_kvcache,
    "init_cpu_memory_env": _memory,
    "compute_slot_mapping_kernel_impl": _slots,
    "get_scheduler_metadata": _schedule,
    "cpu_attn_reshape_and_cache": _store,
    "cpu_attention_with_kv_cache": _attend,
}
