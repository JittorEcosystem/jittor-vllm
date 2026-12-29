"""FP32 default MoE routing for the pinned vLLM private CUDA ABI.

Reference: csrc/libtorch_stable/moe/topk_softmax_kernels.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
5e0eae8dbd76f04f9ddabb587dab1cfc2fdae48cf1966775bb9cf0b8ad6b432a.
The Native specialized and workspace paths have different selection sentinels
and padding removal behavior. Preserve both rather than silently fixing Native.
"""
from vllm.triton_utils import tl, triton

_SPECIALIZED = frozenset((1, 2, 4, 8, 16, 32, 64, 128, 192, 256,
                          320, 384, 448, 512, 576))


def launch(weights, ids, sources, logits, renormalize, bias, padding):
    rows, experts = (int(n) for n in logits.shape)
    k = int(weights.shape[1])
    _route[(rows,)](
        weights, ids, sources, logits,
        logits if bias is None else bias, logits if padding is None else padding,
        rows, experts, k, 1.0, RENORM=renormalize, HAS_BIAS=bias is not None,
        HAS_PADDING=padding is not None, SLOW=experts not in _SPECIALIZED,
        IS_SIGMOID=False,
        EXPERT_TILE=triton.next_power_of_2(experts), K_TILE=triton.next_power_of_2(k))


@triton.jit
def _route(WEIGHTS, IDS, SOURCES, LOGITS, BIAS, PADDING, rows, experts, k, scaling,
           RENORM: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_PADDING: tl.constexpr,
           SLOW: tl.constexpr, IS_SIGMOID: tl.constexpr,
           EXPERT_TILE: tl.constexpr, K_TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, EXPERT_TILE)
    x = tl.load(LOGITS + row * experts + e, mask=e < experts,
                other=-float('inf')).to(tl.float32)
    if IS_SIGMOID:
        scores = 1. / (1. + tl.exp(-x))
    else:
        numerator = tl.where(e < experts, tl.exp(x - tl.max(x, 0)), 0.)
        scores = numerator / tl.sum(numerator, 0)
    # Native clamps nonfinite post-activation scores, never the input logits.
    scores = tl.where((scores == scores) & (tl.abs(scores) != float('inf')), scores, 0.)
    choice = scores
    if HAS_BIAS:
        choice += tl.load(BIAS + e, mask=e < experts, other=0.)
    choice = tl.where(e < experts, choice, -float('inf'))
    padded = tl.full((), False, tl.int1)
    if HAS_PADDING:
        padded = tl.load(PADDING + row)
    rank = tl.arange(0, K_TILE)
    chosen_weights = tl.full((K_TILE,), 0., tl.float32)
    chosen_ids = tl.full((K_TILE,), 0, tl.int64)
    total = tl.full((), 0., tl.float32)
    for r in range(k):
        maximum = tl.max(choice, 0)
        winner = tl.min(tl.where(choice == maximum, e, experts), 0)
        if SLOW:
            # CUB's initial ArgMax is key=0,value=-1 on the workspace path.
            winner = tl.where(maximum <= -1., 0, winner)
        weight = tl.sum(tl.where(e == winner, scores, 0.), 0)
        chosen_weights = tl.where(rank == r, weight, chosen_weights)
        chosen_ids = tl.where(rank == r, tl.where(padded, -1, winner), chosen_ids)
        total += weight
        if SLOW:
            # Native consults stored IDs; padded IDs are -1 and remove nothing.
            choice = tl.where((e == winner) & ~padded, -float('inf'), choice)
        else:
            choice = tl.where(e == winner, -10000., choice)
    if IS_SIGMOID:
        scale = scaling.to(tl.float32)
        if RENORM:
            scale = scale / tl.where(total > 0., total, 1.)
    else:
        scale = tl.full((), 1., tl.float32)
        if RENORM:
            scale = 1. / tl.where(total > 0., total, 1.)
    offset = row * k + rank
    tl.store(WEIGHTS + offset, chosen_weights * scale, mask=rank < k)
    tl.store(IDS + offset, chosen_ids, mask=rank < k)
    tl.store(SOURCES + offset, rank * rows + row, mask=rank < k)
