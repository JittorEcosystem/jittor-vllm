"""Bridge vLLM's logical [B,H,N,2*D] cache to public Jittor attention.

Writes keep vLLM's original strided allocation. Reads copy only blocks used
by this batch, then form Jittor's [B,2,N,H,D] input. No whole-cache reshape,
replacement storage or Host key/value arithmetic is involved.
"""
import json


def geometry(cache_shape, heads, dim):
    if (len(cache_shape) != 4 or any(int(n) <= 0 for n in cache_shape)
            or int(cache_shape[1]) != heads or int(cache_shape[3]) != 2 * dim):
        raise ValueError("ACL vLLM KV cache requires [blocks,kv_heads,tokens,2*head_dim]")
    return int(cache_shape[2])


def _device_contract(tensors):
    import jittor as jt
    from .acl_platform import _require_acl
    _require_acl()
    current = int(jt.core.current_device())
    for tensor in tensors:
        if (not isinstance(tensor, jt.Var) or int(tensor.placement_backend) != 2
                or int(tensor.device_id) != current):
            raise RuntimeError("KV cache bridge requires the current ACL user device")


def write_packed(key, value, cache, slot_mapping, slots=None):
    from .flash_attn import host_lengths
    _device_contract((key, value, cache, slot_mapping))
    if len(key.shape) != 3 or tuple(value.shape) != tuple(key.shape):
        raise ValueError("ACL KV keys and values require matching [tokens,heads,dim]")
    tokens, heads, dim = map(int, key.shape)
    block_size = geometry(tuple(cache.shape), heads, dim)
    if key.dtype != value.dtype or key.dtype != cache.dtype:
        raise ValueError("ACL KV cache and key/value dtypes must match")
    if str(slot_mapping.dtype).removeprefix('torch.') not in ('int32', 'int64'):
        raise ValueError("ACL KV slot mapping must be integer")
    slots = host_lengths(slot_mapping) if slots is None else list(slots)
    if len(slots) < tokens:
        raise ValueError("ACL KV slot mapping is shorter than the token batch")
    capacity = int(cache.shape[0]) * block_size
    if any(type(s) is not int or s >= capacity or s < -1 for s in slots[:tokens]):
        raise IndexError("ACL KV slot is outside the allocated cache")
    # Log metadata only; location=none may describe a lazy graph, not residency.
    def metadata(tensor):
        stride = getattr(tensor, 'stride', None)
        return dict(shape=list(tensor.shape), stride=list(stride()) if callable(stride) else 'UNKNOWN',
                    dtype=str(tensor.dtype), device=str(getattr(tensor, 'device', 'UNKNOWN')),
                    backend=int(tensor.placement_backend), user_device=int(tensor.device_id))
    print(json.dumps(dict(stage="ACL_KV_PACKED_LAYOUT", key=metadata(key),
                          value=metadata(value), cache=metadata(cache),
                          slot_mapping=metadata(slot_mapping))), flush=True)
    for token, slot in enumerate(slots[:tokens]):
        if slot < 0:
            continue
        block, offset = divmod(slot, block_size)
        # Preserve all four logical axes and the existing K/V concatenation.
        cache[block, :, offset, :dim].copy_(key[token])
        cache[block, :, offset, dim:].copy_(value[token])
    return cache


def block_plan(table, lengths, block_size, capacity):
    """Unique physical rows and a local table; operates on integer metadata."""
    import numpy as np
    table = np.asarray(table)
    if table.ndim != 2 or table.shape[0] < len(lengths):
        raise ValueError("ACL KV block table does not cover the request batch")
    unique, mapping = [], {}
    remapped = np.zeros_like(table[:len(lengths)], dtype=np.int32)
    for request, length in enumerate(lengths):
        if length <= 0:
            raise ValueError("ACL KV key length must be positive")
        used = (length + block_size - 1) // block_size
        if used > table.shape[1]:
            raise ValueError("ACL KV block table is shorter than the sequence")
        for column in range(used):
            physical = int(table[request, column])
            if not 0 <= physical < capacity:
                raise IndexError("ACL KV physical block is outside the allocation")
            if physical not in mapping:
                mapping[physical] = len(unique)
                unique.append(physical)
            remapped[request, column] = mapping[physical]
    return unique, remapped


def compact_for_attention(query, cache, seq_lens, block_table, key_lengths=None):
    import jittor as jt
    import torch
    from .flash_attn import host_lengths
    _device_contract((query, cache, seq_lens, block_table))
    if len(query.shape) != 3 or len(cache.shape) != 4:
        raise ValueError("ACL packed cache attention requires rank3 queries and rank4 cache")
    dim, heads = int(query.shape[2]), int(cache.shape[1])
    block_size = geometry(tuple(cache.shape), heads, dim)
    if int(query.shape[1]) % heads:
        raise ValueError("ACL query heads must be a multiple of KV heads")
    lengths = host_lengths(seq_lens) if key_lengths is None else list(key_lengths)
    if not lengths or any(n <= 0 for n in lengths):
        raise ValueError("ACL packed cache attention requires nonempty key sequences")
    width = max((n + block_size - 1) // block_size for n in lengths)
    table = block_table[:len(lengths), :width].cpu().numpy()
    rows, local = block_plan(table, lengths, block_size, int(cache.shape[0]))
    device = "cuda:%d" % int(cache.device_id)  # API spelling, certified user ordinal.
    # ACL basic slicing is a view under no_grad. Concat materializes only
    # these used rows, avoiding gather's whole strided-cache dense input.
    with jt.no_grad():
        packed = jt.concat([cache[row:row + 1] for row in rows], dim=0)
    # This is a read-only compact conversion, never a view used for cache writes.
    keys = packed[:, :, :, :dim].transpose(0, 2, 1, 3)
    values = packed[:, :, :, dim:].transpose(0, 2, 1, 3)
    canonical = jt.stack((keys, values), dim=1)
    local_table = torch.tensor(local, device=device, dtype=torch.int32)
    return canonical, local_table
