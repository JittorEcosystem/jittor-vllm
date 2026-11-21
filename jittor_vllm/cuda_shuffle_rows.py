"""Independent Triton copy for the pinned vLLM 0.29 shuffle_rows ABI.

Reference wrapper and sentinel contract at upstream commit
98dff2a81d747d1dba01a47f939f48c3526d4206:
vllm/_custom_ops.py::shuffle_rows and tests/kernels/test_shuffle_rows.py.
Reference CUDA: csrc/libtorch_stable/moe/moe_permute_unpermute_op.cu
SHA256 fb4c22b45aed5bbe91cf6d3a5c455d6e81259a3d78059e5162c0e648af711df7.
No general Tensor operation or MoE routing policy is replaced here.
"""
from vllm.triton_utils import tl, triton


def launch(source, row_map, output):
    width = int(source.shape[1])
    _copy_rows[(triton.cdiv(width, 256), int(output.shape[0]))](
        source, row_map, output, int(source.shape[0]), width,
        BITS=32 if source.element_size() == 4 else 16, BLOCK=256)


@triton.jit
def _copy_rows(SOURCE, ROW_MAP, OUTPUT, source_rows, width,
               BITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source_row = tl.load(ROW_MAP + row).to(tl.int64)
    # Negative and positive out-of-range sentinels both produce zero rows.
    valid = (source_row >= 0) & (source_row < source_rows)
    if BITS == 32:
        src = SOURCE.to(tl.pointer_type(tl.uint32))
        dst = OUTPUT.to(tl.pointer_type(tl.uint32))
    else:
        src = SOURCE.to(tl.pointer_type(tl.uint16))
        dst = OUTPUT.to(tl.pointer_type(tl.uint16))
    # Integer copies retain NaN payloads, infinities and signed zero exactly.
    bits = tl.load(src + source_row * width + col,
                   mask=valid & (col < width), other=0)
    tl.store(dst + row * width + col, bits, mask=col < width)

