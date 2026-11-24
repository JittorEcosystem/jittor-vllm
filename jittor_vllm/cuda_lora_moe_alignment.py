"""CUDA LoRA route grouping for pinned vLLM 0.29, not LoRA numerical math.

Reference csrc/libtorch_stable/moe/moe_align_sum_kernels.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206; SHA256
55f31ad76b78bb9c5bad7f4bca11555585eb813fe78c82fc37324d883b8b299e.
Native does not prescribe within-expert ordering. This implementation is stable.
"""
from vllm.triton_utils import tl, triton


def launch(routes, token_lora, experts, block, slots, capacity, blocks,
           sorted_ids, expert_ids, total, enabled, active_ids, expert_map):
    offsets = sorted_ids.new_empty((slots, experts))
    mapping = routes if expert_map is None else expert_map
    common = dict(HAS_MAP=expert_map is not None, ACTIVE_TILE=triton.next_power_of_2(slots + 1), TILE=256)
    _count[(experts, slots)](routes, token_lora, mapping, offsets, enabled, active_ids,
        routes.numel(), int(routes.shape[1]), experts, block, slots, **common)
    _initialize[(max(1, triton.cdiv(max(capacity, blocks), 256)), slots)](
        offsets, sorted_ids, expert_ids, total, enabled, active_ids, routes.numel(),
        experts, capacity, blocks, slots, EXPERT_TILE=triton.next_power_of_2(experts),
        ACTIVE_TILE=common['ACTIVE_TILE'], TILE=256)
    if routes.numel():
        _group[(experts, slots)](routes, token_lora, mapping, offsets, sorted_ids,
            expert_ids, enabled, active_ids, routes.numel(), int(routes.shape[1]),
            experts, block, capacity, blocks, slots, **common)


@triton.jit
def _active(ENABLED, ACTIVE_IDS, slot, slots, ACTIVE_TILE: tl.constexpr):
    i = tl.arange(0, ACTIVE_TILE)
    ids = tl.load(ACTIVE_IDS + i, mask=i < slots + 1, other=-1)
    return (tl.sum((ids == slot).to(tl.int32), 0) > 0) & (tl.load(ENABLED + slot) != 0)


@triton.jit
def _read_experts(ROUTES, MAP, i, n, experts, HAS_MAP: tl.constexpr):
    # Native get_local_expert_id first assigns scalar_t to a CUDA C++ int.
    # Keep this local: changing ordinary MoE alignment is outside this ABI.
    e = tl.load(ROUTES + i, mask=i < n, other=-1).to(tl.int32).to(tl.int64)
    valid = (i < n) & (e >= 0) & (e < experts)
    if HAS_MAP:
        e = tl.load(MAP + e, mask=valid, other=-1).to(tl.int64)
    return tl.where(valid & (e >= 0) & (e < experts), e, -1)


@triton.jit
def _count(ROUTES, TOKEN_LORA, MAP, OFFSETS, ENABLED, ACTIVE_IDS, n, topk,
           experts, block, slots, HAS_MAP: tl.constexpr, ACTIVE_TILE: tl.constexpr,
           TILE: tl.constexpr):
    e, slot = tl.program_id(0), tl.program_id(1)
    count = tl.full((), 0, tl.int64)
    if _active(ENABLED, ACTIVE_IDS, slot, slots, ACTIVE_TILE):
        for start in range(0, n, TILE):
            i = start + tl.arange(0, TILE)
            ids = _read_experts(ROUTES, MAP, i, n, experts, HAS_MAP)
            lora = tl.load(TOKEN_LORA + i // topk, mask=i < n, other=-1)
            count += tl.sum(((ids == e) & (lora == slot)).to(tl.int64), 0)
    tl.store(OFFSETS + slot * experts + e, ((count + block - 1) // block) * block)


@triton.jit
def _initialize(OFFSETS, SORTED, EXPERT_IDS, TOTAL, ENABLED, ACTIVE_IDS,
                n, experts, capacity, blocks, slots, EXPERT_TILE: tl.constexpr,
                ACTIVE_TILE: tl.constexpr, TILE: tl.constexpr):
    pid, slot = tl.program_id(0), tl.program_id(1)
    if _active(ENABLED, ACTIVE_IDS, slot, slots, ACTIVE_TILE):
        i = pid.to(tl.int64) * TILE + tl.arange(0, TILE)
        tl.store(SORTED + slot * capacity + i, n, mask=i < capacity)
        tl.store(EXPERT_IDS + slot * blocks + i, -1, mask=i < blocks)
        if pid == 0:
            e = tl.arange(0, EXPERT_TILE)
            padded = tl.load(OFFSETS + slot * experts + e, mask=e < experts, other=0).to(tl.int64)
            tl.store(OFFSETS + slot * experts + e, tl.cumsum(padded, 0) - padded, mask=e < experts)
            tl.store(TOTAL + slot, tl.sum(padded, 0))


@triton.jit
def _group(ROUTES, TOKEN_LORA, MAP, OFFSETS, SORTED, EXPERT_IDS, ENABLED,
           ACTIVE_IDS, n, topk, experts, block, capacity, blocks, slots,
           HAS_MAP: tl.constexpr, ACTIVE_TILE: tl.constexpr, TILE: tl.constexpr):
    e, slot = tl.program_id(0), tl.program_id(1)
    if _active(ENABLED, ACTIVE_IDS, slot, slots, ACTIVE_TILE):
        base = tl.load(OFFSETS + slot * experts + e).to(tl.int64)
        used = tl.full((), 0, tl.int64)
        for start in range(0, n, TILE):
            i = start + tl.arange(0, TILE)
            ids = _read_experts(ROUTES, MAP, i, n, experts, HAS_MAP)
            lora = tl.load(TOKEN_LORA + i // topk, mask=i < n, other=-1)
            match = (ids == e) & (lora == slot)
            ranks = used + tl.cumsum(match.to(tl.int32), 0) - 1
            dest = base + ranks
            tl.store(SORTED + slot * capacity + dest, i, mask=match)
            tl.store(EXPERT_IDS + slot * blocks + dest // block, e,
                     mask=match & (ranks % block == 0))
            used += tl.sum(match.to(tl.int64), 0)
