"""One direct write reproducing ReLU_(input), then square(input, out=output)."""
from vllm.triton_utils import tl, triton


def launch(input, output, same):
    n = input.numel()
    _apply[(triton.cdiv(n, 256),)](input, output, n, SAME=same, BLOCK=256)


@triton.jit
def _apply(INPUT, OUTPUT, n, SAME: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(INPUT + i, mask=i < n, other=0.).to(tl.float32)
    # Native CUDA ReLU clamps negative zero to positive zero, preserving NaN.
    x = tl.where(x <= 0., 0., x)
    if not SAME:
        tl.store(INPUT + i, x, mask=i < n)
    tl.store(OUTPUT + i, x * x, mask=i < n)
