"""Deterministic CUDA grouping for vLLM's ordinary MoE alignment ABI.

Pinned Native: csrc/libtorch_stable/moe/moe_align_sum_kernels.cu,
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
55f31ad76b78bb9c5bad7f4bca11555585eb813fe78c82fc37324d883b8b299e.
Only routing metadata is read; activations, weights and GEMM are not changed.
"""
from vllm.triton_utils import tl, triton


def launch(routes, experts, block_size, sorted_ids, expert_ids, total, expert_map):
    n = routes.numel()
    offsets = sorted_ids.new_empty((experts,))
    mapping = routes if expert_map is None else expert_map
    _count[(experts,)](routes, mapping, offsets, n, experts, block_size,
                       HAS_MAP=expert_map is not None, TILE=256)
    capacity = int(sorted_ids.shape[0])
    _prefix_initialize[(max(1, triton.cdiv(capacity, 256)),)](
        offsets, sorted_ids, expert_ids, total, n, experts, block_size,
        capacity, int(expert_ids.shape[0]), EXPERT_TILE=triton.next_power_of_2(experts), TILE=256)
    if n:
        _group[(experts,)](routes, mapping, offsets, sorted_ids, expert_ids,
                           n, experts, block_size, HAS_MAP=expert_map is not None, TILE=256)


@triton.jit
def _read_experts(ROUTES, MAP, i, n, experts, HAS_MAP: tl.constexpr):
    e = tl.load(ROUTES + i, mask=i < n, other=-1).to(tl.int64)
    valid = (i < n) & (e >= 0) & (e < experts)
    if HAS_MAP:
        e = tl.load(MAP + e, mask=valid, other=-1).to(tl.int64)
    return tl.where(valid & (e >= 0) & (e < experts), e, -1)


@triton.jit
def _count(ROUTES, MAP, OFFSETS, n, experts, block_size,
           HAS_MAP: tl.constexpr, TILE: tl.constexpr):
    e = tl.program_id(0)
    count = tl.full((), 0, tl.int64)
    for start in range(0, n, TILE):
        i = start + tl.arange(0, TILE)
        ids = _read_experts(ROUTES, MAP, i, n, experts, HAS_MAP)
        count += tl.sum((ids == e).to(tl.int64), 0)
    padded = ((count + block_size - 1) // block_size) * block_size
    tl.store(OFFSETS + e, padded)


@triton.jit
def _prefix_initialize(OFFSETS, SORTED, EXPERT_IDS, TOTAL, n, experts,
                       block_size, capacity, blocks, EXPERT_TILE: tl.constexpr,
                       TILE: tl.constexpr):
    pid = tl.program_id(0)
    i = pid.to(tl.int64) * TILE + tl.arange(0, TILE)
    tl.store(SORTED + i, n, mask=i < capacity)
    tl.store(EXPERT_IDS + i, -1, mask=i < blocks)
    if pid == 0:
        e = tl.arange(0, EXPERT_TILE)
        padded = tl.load(OFFSETS + e, mask=e < experts, other=0).to(tl.int64)
        end = tl.cumsum(padded, 0)
        tl.store(OFFSETS + e, end - padded, mask=e < experts)
        tl.store(TOTAL, tl.sum(padded, 0))


@triton.jit
def _group(ROUTES, MAP, OFFSETS, SORTED, EXPERT_IDS, n, experts, block_size,
           HAS_MAP: tl.constexpr, TILE: tl.constexpr):
    e = tl.program_id(0)
    base = tl.load(OFFSETS + e).to(tl.int64)
    used = tl.full((), 0, tl.int64)
    for start in range(0, n, TILE):
        i = start + tl.arange(0, TILE)
        ids = _read_experts(ROUTES, MAP, i, n, experts, HAS_MAP)
        match = ids == e
        ranks = used + tl.cumsum(match.to(tl.int32), 0) - 1
        dest = base + ranks
        tl.store(SORTED + dest, i, mask=match)
        tl.store(EXPERT_IDS + dest // block_size, e,
                 mask=match & (ranks % block_size == 0))
        used += tl.sum(match.to(tl.int64), 0)
