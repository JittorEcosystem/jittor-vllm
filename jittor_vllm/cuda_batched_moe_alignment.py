"""Integer CUDA layout for the pinned vLLM batched MoE alignment ABI.

Native reference: csrc/libtorch_stable/moe/moe_align_sum_kernels.cu,
at vLLM commit 98dff2a81d747d1dba01a47f939f48c3526d4206.
Counts are valid-prefix lengths, one per expert, in [0, max_tokens].
No router policy, token data, global Tensor API or MoE GEMM is replaced.
"""
from vllm.triton_utils import tl, triton


def launch(max_tokens, block_size, counts, sorted_ids, expert_ids, total):
    experts = int(counts.shape[0])
    capacity = int(sorted_ids.shape[0])
    # At most 4 KiB scratch; no rebinding or output-sized temporary copy.
    offsets = counts.new_empty((experts,))
    _initialize_and_prefix[(max(1, triton.cdiv(capacity, 256)),)](
        counts, offsets, sorted_ids, expert_ids, total,
        experts, max_tokens, block_size, capacity,
        EXPERTS_TILE=triton.next_power_of_2(experts), TILE=256)
    if max_tokens:
        _populate[(triton.cdiv(max_tokens, 256), experts)](
            counts, offsets, sorted_ids, expert_ids,
            max_tokens, block_size, TILE=256)


@triton.jit
def _initialize_and_prefix(COUNTS, OFFSETS, SORTED, EXPERT_IDS, TOTAL,
                           experts, max_tokens, block_size, capacity,
                           EXPERTS_TILE: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    i = pid.to(tl.int64) * TILE + tl.arange(0, TILE)
    tl.store(SORTED + i, experts * max_tokens, mask=i < capacity)
    tl.store(EXPERT_IDS + i, -1, mask=i < capacity // block_size)
    if pid == 0:
        e = tl.arange(0, EXPERTS_TILE)
        n = tl.load(COUNTS + e, mask=e < experts, other=0).to(tl.int64)
        padded = ((n + block_size - 1) // block_size) * block_size
        end = tl.cumsum(padded, 0)
        tl.store(OFFSETS + e, end - padded, mask=e < experts)
        tl.store(TOTAL, tl.sum(padded, 0))


@triton.jit
def _populate(COUNTS, OFFSETS, SORTED, EXPERT_IDS,
              max_tokens, block_size, TILE: tl.constexpr):
    e = tl.program_id(1)
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    n = tl.load(COUNTS + e).to(tl.int64)
    start = tl.load(OFFSETS + e).to(tl.int64)
    tl.store(SORTED + start + i, e * max_tokens + i, mask=i < n)
    blocks = (n + block_size - 1) // block_size
    tl.store(EXPERT_IDS + start // block_size + i, e, mask=i < blocks)
