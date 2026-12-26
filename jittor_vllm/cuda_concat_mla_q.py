"""Copy the two MLA query components directly into caller-owned CUDA rows.

Implements the private vLLM 0.29 ABI at commit
98dff2a81d747d1dba01a47f939f48c3526d4206. Reference semantics:
csrc/libtorch_stable/concat_mla_q.cuh (SHA256
08f08cd7dbfba9337b73b2e34760419fc6bbb647f1222bdb89168fee17fcc98b).
This is an independent Triton implementation, not a CUDA source translation.
"""
from vllm.triton_utils import tl, triton


def launch(nope, pe, output):
    _copy_rows[(int(nope.shape[0]), int(nope.shape[1]))](
        nope, pe, output, nope.stride(0), nope.stride(1),
        pe.stride(0), pe.stride(1), output.stride(0), output.stride(1))


@triton.jit
def _copy_rows(NOPE, PE, OUT, ns0, ns1, ps0, ps1, os0, os1):
    token = tl.program_id(0)
    head = tl.program_id(1)
    # Integer loads/stores preserve all 16 bits, including NaN payloads,
    # infinities and signed zero; no floating-point conversion is performed.
    nope = NOPE.to(tl.pointer_type(tl.uint16)) + token * ns0 + head * ns1
    pe = PE.to(tl.pointer_type(tl.uint16)) + token * ps0 + head * ps1
    out = OUT.to(tl.pointer_type(tl.uint16)) + token * os0 + head * os1
    x = tl.arange(0, 512)
    y = tl.arange(0, 64)
    tl.store(out + x, tl.load(nope + x))
    tl.store(out + 512 + y, tl.load(pe + y))
