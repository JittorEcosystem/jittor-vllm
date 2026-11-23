"""Interleaved SwiGLU-OAI with Native FP32 arithmetic and original output.

Independent Triton implementation of vLLM 0.29's private ABI at commit
98dff2a81d747d1dba01a47f939f48c3526d4206. Reference:
csrc/libtorch_stable/activation_kernels.cu, SHA256
d6510ee0271fb6c41b14aae501da53bcd6d5ec3707288c8644c4d3c120f0f4d0.
No activation-sized temporary, host computation or output rebinding.
"""
from vllm.triton_utils import tl, triton


def launch(out, input, alpha, limit):
    _activate[(triton.cdiv(out.numel(), 256),)](
        out, input, out.numel(), alpha, limit, TILE=256)


@triton.jit
def _activate(OUT, INPUT, count, alpha, limit, TILE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    gate = tl.load(INPUT + 2 * i, mask=i < count, other=0.).to(tl.float32)
    up = tl.load(INPUT + 2 * i + 1, mask=i < count, other=0.).to(tl.float32)
    # C fminf/fmaxf select the numeric operand when the other is NaN.
    gate = tl.minimum(gate, limit, propagate_nan=tl.PropagateNan.NONE)
    up = tl.maximum(tl.minimum(up, limit, propagate_nan=tl.PropagateNan.NONE),
                    -limit, propagate_nan=tl.PropagateNan.NONE)
    # Preserve Native's multiply-before-divide order and one final dtype cast.
    value = ((up + 1.) * gate) / (1. + tl.exp(-gate * alpha))
    tl.store(OUT + i, value, mask=i < count)
