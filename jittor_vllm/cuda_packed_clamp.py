"""Packed gate/up activation with Native low-dtype intermediate rounding.

Independent Triton implementation of the private vLLM 0.29 ABI at commit
98dff2a81d747d1dba01a47f939f48c3526d4206. Reference:
csrc/libtorch_stable/activation_kernels.cu, SHA256
d6510ee0271fb6c41b14aae501da53bcd6d5ec3707288c8644c4d3c120f0f4d0.
The handler bounds limit so Native scalar/vector rounding paths agree.
Stores retain caller storage; no full activation temporary is allocated.
"""
from vllm.triton_utils import tl, triton


def launch(result, input, limit, alpha, beta):
    _activate[(triton.cdiv(result.numel(), 256),)](
        result, input, result.numel(), int(result.shape[-1]),
        limit, alpha, beta, TILE=256)


@triton.jit
def _activate(OUT, INPUT, count, width, limit, alpha, beta, TILE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    offset = (i // width) * (2 * width) + i % width
    gate = tl.load(INPUT + offset, mask=i < count, other=0.).to(tl.float32)
    up = tl.load(INPUT + offset + width, mask=i < count, other=0.).to(tl.float32)
    gate = tl.minimum(gate, limit, propagate_nan=tl.PropagateNan.NONE)
    gate = gate.to(INPUT.dtype.element_ty).to(tl.float32)
    up = tl.maximum(tl.minimum(up, limit, propagate_nan=tl.PropagateNan.NONE),
                    -limit, propagate_nan=tl.PropagateNan.NONE)
    # Native ACT_FN returns input dtype before multiplying by FP32 (up+beta).
    activated = (gate / (1. + tl.exp(-gate * alpha))).to(INPUT.dtype.element_ty)
    value = activated.to(tl.float32) * (up + beta)
    tl.store(OUT + i, value, mask=i < count)
