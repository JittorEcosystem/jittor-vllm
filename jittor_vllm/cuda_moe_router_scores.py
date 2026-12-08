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
