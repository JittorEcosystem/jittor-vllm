"""CPU page addressing and scheduling. Validate a batch before publishing any writes."""


def _indices(tensor, rank, *, wide=False):
    import torch

    allowed = (torch.int64,) if wide else (torch.int32, torch.int64)
    if len(tensor.shape) != rank or tensor.dtype not in allowed:
        raise ValueError("Invalid CPU index tensor rank or integer dtype")


def _ranges(starts):
    _indices(starts, 1)
    offsets = starts.tolist()
    if not offsets or offsets[0] != 0 or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Invalid query offsets")
    return list(zip(offsets, offsets[1:]))


def _table(block_table, requests):
    _indices(block_table, 2)
    if block_table.shape[0] < requests:
        raise ValueError("Insufficient block table rows")


def map_slots(starts, positions, block_table, destination, block):
    # The wheel's block_table and slot_mapping are capacity buffers. Only the
    # live prefix is defined. In particular, unused columns can contain -1.
    if type(block) is not int or block <= 0:
        raise ValueError("Expected a positive cache block size")
    ranges = _ranges(starts)
    _table(block_table, len(ranges))
    _indices(positions, 1)
    _indices(destination, 1, wide=True)
    count = ranges[-1][1] if ranges else 0
    if count > min(len(positions), len(destination)):
        raise ValueError("Slot mapping exceeds token capacity")
    slots = []
    for i, (lo, hi) in enumerate(ranges):
        if lo == hi:
            continue
        blocks = block_table[i].tolist()
        for position in positions[lo:hi].tolist():
            page, offset = divmod(position, block)
            if not 0 <= page < len(blocks) or blocks[page] < 0:
                raise ValueError("Invalid cache address")
            slot = blocks[page] * block + offset
            if slot >= 1 << 63:
                raise ValueError("Cache address overflows int64")
            slots.append(slot)
    return slots


def schedule_rows(starts, sizes):
    """One partition per sequence, including any cached prefix."""
    _indices(sizes, 1)
    ranges = _ranges(starts)
    if len(ranges) != len(sizes):
        raise ValueError("Batch metadata mismatch")
    rows = []
    for i, ((lo, hi), count) in enumerate(zip(ranges, sizes.tolist())):
        if count < 0:
            raise ValueError("Invalid context length")
        rows.append([i, lo, hi, count])
    return rows


def cache_shape(key, value):
    if len(key.shape) != 4 or key.shape != value.shape or key.dtype != value.dtype:
        raise ValueError("Incompatible KV cache shapes or dtypes")
    pages, heads, block, width = key.shape
    if min(heads, block, width) < 1:
        raise ValueError("Invalid KV cache layout")
    return pages, heads, block, width


def write_spans(mapping, tokens, pages, block):
    """Return contiguous writes within a page, preserving the -1 padding sentinel."""
    _indices(mapping, 1, wide=True)
    slots = mapping.tolist()
    if len(slots) > tokens or any(s < -1 or s >= pages * block for s in slots):
        raise ValueError("Invalid KV slot")
    spans = []
    lo = 0
    while lo < len(slots):
        if slots[lo] == -1:
            lo += 1
            continue
        page, start = divmod(slots[lo], block)
        hi = lo + 1
        while (hi < len(slots) and hi - lo < block - start
               and slots[hi] == slots[hi - 1] + 1):
            hi += 1
        spans.append((page, start, lo, hi))
        lo = hi
    return spans


def _live_pages(block_table, row, count, pages, block):
    num = (count + block - 1) // block
    if num > block_table.shape[1]:
        raise ValueError("Insufficient block table columns")
    ids = block_table[row, :num]
    if any(n < 0 or n >= pages for n in ids.tolist()):
        raise ValueError("Invalid cache page")
    return ids.long()


def mla_plan(sizes, block_table, requests, pages, block):
    """Check all live pages before the caller publishes any decode output."""
    _indices(sizes, 1)
    _table(block_table, requests)
    if len(sizes) != requests or block < 1:
        raise ValueError("Incompatible MLA batch or block size")
    plan = []
    for i, count in enumerate(sizes.tolist()):
        if count < 0:
            raise ValueError("Invalid context length")
        ids = _live_pages(block_table, i, count, pages, block) if count else None
        plan.append((count, ids))
    return plan


def read_plan(starts, sizes, metadata, block_table, capacity, pages, block, causal, dynamic):
    import torch

    rows = schedule_rows(starts, sizes)
    _indices(metadata, 2, wide=True)
    if tuple(metadata.shape) != (len(rows), 4) or metadata.tolist() != rows:
        raise ValueError("Stale CPU attention schedule")
    _table(block_table, len(rows))
    if dynamic is not None and (dynamic.dtype != torch.bool or tuple(dynamic.shape) != (len(rows),)):
        raise ValueError("Invalid dynamic causal mask")
    modes = dynamic.tolist() if dynamic is not None else [causal] * len(rows)
    plan = []
    for i, lo, hi, count in rows:
        if hi > capacity:
            raise ValueError("Query exceeds token capacity")
        if lo == hi:
            continue
        if count == 0 or (modes[i] and hi - lo > count):
            raise ValueError("Inconsistent query and context lengths")
        ids = _live_pages(block_table, i, count, pages, block)
        plan.append((lo, hi, count, modes[i], ids))
    return plan
