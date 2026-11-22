"""Ordered CUDA reduction for the fixed vLLM moe_sum ABI.

Native csrc/libtorch_stable/moe/moe_align_sum_kernels.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
55f31ad76b78bb9c5bad7f4bca11555585eb813fe78c82fc37324d883b8b299e.
Each output element sums experts sequentially in FP32, then casts once.
No activation-sized temporary, CPU computation or output rebinding.
"""
from vllm.triton_utils import tl, triton


def launch(input, output, topk_ids, expert_map):
    tokens, topk, hidden = (int(n) for n in input.shape)
    routes = input if topk_ids is None else topk_ids
    mapping = input if expert_map is None or topk_ids is None else expert_map
    route_strides = (0, 0) if topk_ids is None else tuple(topk_ids.stride())
    _sum[(tokens, triton.cdiv(hidden, 256))](
        input, output, routes, mapping, hidden, topk,
        *input.stride(), *route_strides,
        HAS_ROUTES=topk_ids is not None,
        HAS_MAP=topk_ids is not None and expert_map is not None,
        TILE=256)


@triton.jit
def _sum(INPUT, OUTPUT, ROUTES, MAP, hidden, topk,
         stride_t, stride_k, stride_h, route_t, route_k,
         HAS_ROUTES: tl.constexpr, HAS_MAP: tl.constexpr, TILE: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    acc = tl.full((TILE,), 0., tl.float32)
    for k in range(topk):
        valid = tl.full((), True, tl.int1)
        if HAS_ROUTES:
            expert = tl.load(ROUTES + token * route_t + k * route_k).to(tl.int64)
            valid = expert >= 0
            if HAS_MAP:
                local = tl.load(MAP + expert, mask=valid, other=-1)
                valid = valid & (local >= 0)
        # Skip the load for padding, including NaN/Inf in unrouted slots.
        value = tl.load(INPUT + token * stride_t + k * stride_k + h * stride_h,
                        mask=(h < hidden) & valid, other=0.).to(tl.float32)
        acc = acc + value
    tl.store(OUTPUT + token * hidden + h, acc, mask=h < hidden)
