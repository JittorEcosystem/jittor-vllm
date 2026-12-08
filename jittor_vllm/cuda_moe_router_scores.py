"""Fixed vLLM generic Router score math on CUDA.

Native reference: topk_softplus_sqrt_kernels.cu at vLLM98dff2a,
SHA256e1c9ada378e923e45e3f19b0fca888865ee8ce329771e9348da2f8982c16ac67.
Only the private score producer is specialized; selection uses public Tensor ops.
"""
from vllm.triton_utils import tl, triton
from triton.language.extra.cuda import libdevice


def launch(logits, scores):
    count = logits.numel()
    _scores[(triton.cdiv(count, 256),)](logits, scores, count, BLOCK=256)


@triton.jit
def _scores(LOGITS, SCORES, count, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(LOGITS + i, mask=i < count, other=0).to(tl.float32)
    # Match Native's explicit __expf / __logf intrinsics and sqrtf. Public
    # exp/log composites can round a near tie to a different FP32 level.
    # Native sqrtf uses the rounded result, rather than sqrt.approx.ftz.
    softplus = tl.where(x > 20., x,
                       libdevice.fast_logf(1. + libdevice.fast_expf(x)))
    value = libdevice.sqrt_rn(softplus)
    value = tl.where(value == value, value, 0.)
    tl.store(SCORES + i, value, mask=i < count)


def launch_hash(scores, weights, indices, input_ids, table, padding,
                renorm, factor, input_bytes, fast):
    experts = scores.shape[1]
    # Native TopkConstants: 16-byte loads for powers of two, otherwise two
    # elements; each expert's lane is (expert // elements) % threads.
    elements = min(16 // input_bytes, experts) if experts & (experts - 1) == 0 else 2
    threads = experts // (max(1, experts // (elements * 32)) * elements)
    lanes = 32 if fast else threads
    _hash[(scores.shape[0],)](
        scores, weights, indices, input_ids, table, padding, float(factor),
        EXPERTS=experts, K=weights.shape[1], ELEMENTS=elements,
        LANES=lanes, STEPS=lanes.bit_length()-1, RENORM=renorm,
        PAD=padding is not None, FAST=fast, num_warps=1)


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", constraints="=f,f,f",
        args=[a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
        args=[a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _hash(SCORES, WEIGHTS, INDICES, TOKENS, TABLE, PADDING, factor,
          EXPERTS: tl.constexpr, K: tl.constexpr, ELEMENTS: tl.constexpr,
          LANES: tl.constexpr, STEPS: tl.constexpr, RENORM: tl.constexpr,
          PAD: tl.constexpr, FAST: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(TOKENS + row).to(tl.int64)
    padded = tl.full((), False, tl.int1)
    if PAD:
        padded = tl.load(PADDING + row) != 0
    lane = tl.arange(0, LANES)
    # Formal Framework 2e accepts only num_warps/num_stages launch options.
    # Explicit no-FTZ rounded add/multiply retain the Native FP32 sequence without
    # relying on the unsupported enable_fp_fusion launch keyword.
    if FAST:
        expert = tl.load(TABLE + token * K + lane, mask=(lane < K) & ~padded, other=0)
        x = tl.load(SCORES + row * EXPERTS + expert,
                    mask=(lane < K) & ~padded, other=0).to(tl.float32)
        # Fixed Native sm89: __logf is lg2 * ln(2), fused with fmaxf.
        # Preserve that explicit FMA and its FP32 ln(2) constant.
        logarithm = libdevice.fast_log2f(_add_rn(1., libdevice.fast_expf(-tl.abs(x))))
        value = libdevice.sqrt_rn(tl.fma(
                    logarithm, 0.693147182464599609375,
                    tl.maximum(x, 0., propagate_nan=tl.PropagateNan.NONE)))
        value = tl.where((lane < K) & ~padded & (value == value), value, 0.)
        total = value
    else:
        total = tl.full((LANES,), 0., tl.float32)
        # Each lane adds only its own experts, in table order, duplicates intact.
        for rank in range(K):
            expert = tl.load(TABLE + token * K + rank).to(tl.int32)
            value = tl.load(SCORES + row * EXPERTS + expert, mask=~padded, other=0.)
            owner = (expert // ELEMENTS) % LANES
            total = _add_rn(total, tl.where(lane == owner, value, 0.))
    if RENORM:
        for step in tl.static_range(0, STEPS):
            mask = LANES >> (step + 1)
            total = _add_rn(total, tl.gather(total, lane ^ mask, axis=0))
    denom = tl.where(total > 0., total, 1.)
    if FAST:
        # Native fast path multiplies first; generic divides the scale first.
        result = tl.div_rn(_mul_rn(value, factor), denom)
        tl.store(WEIGHTS + row * K + lane, result, mask=lane < K)
        tl.store(INDICES + row * K + lane, tl.where(padded, -1, expert), mask=lane < K)
    else:
        scale = tl.full((LANES,), factor, tl.float32)
        if RENORM:
            scale = tl.div_rn(scale, denom)
        for rank in range(K):
            expert = tl.load(TABLE + token * K + rank).to(tl.int32)
            value = tl.load(SCORES + row * EXPERTS + expert, mask=~padded, other=0.)
            owner = (expert // ELEMENTS) % LANES
            tl.store(WEIGHTS + row * K + rank + tl.zeros((LANES,), tl.int32), _mul_rn(value, scale), mask=lane == owner)
            tl.store(INDICES + row * K + rank + tl.zeros((LANES,), tl.int32), tl.where(padded, -1, expert), mask=lane == owner)
