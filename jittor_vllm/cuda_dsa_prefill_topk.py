"""Direct FP32-interval TopK selection, not persistent/cooperative TopK.

Native reference: csrc/libtorch_stable/sampler.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206; SHA256
25e1b8e34019794383b6147cebe040a34da9fc41b285229c01887118fac6321c.
Independent Triton implementation. Native leaves selected-index order and tie
membership unspecified; this implementation sorts by score, then lower index.

Selection streams tiles through an exact TopK merge. Each merge sorts at most
8192 uint64 keys, independently of the row width (up to 32768). The retained
tile has at least K elements: discarding a key below its tile's TopK cannot
discard a global TopK key. No full-row sort or global selection scratch is used.
"""
import jittor as jt
from vllm.triton_utils import tl, triton

from .cuda_dsa_decode_topk import _select, _select_block_warps, _select_tile_shape


def launch(logits, starts, ends, output, topk):
    rows, cols = (int(n) for n in logits.shape)
    block, warps = _select_block_warps(cols, topk)
    # Finish pending old readers before external writes. No output rebind.
    jt.sync_all(True)
    flags = starts.new_empty((rows,))
    _validate[(rows,)](logits, starts, ends, flags, cols, logits.stride(0), logits.stride(1),
                       K=topk, BLOCK=block, num_warps=warps)
    # A small status read refuses unsupported numerical input before mutating
    # output; no host TopK computation or CPU fallback is performed.
    if int(flags.max().item()) != 0:
        raise ValueError('DSA prefill TopK requires finite valid logits and 0 <= rowStart <= rowEnd <= columns')
    ranks, tile = _select_tile_shape(block, topk)
    _select[(rows,)](logits, starts, ends, output, cols, logits.stride(0), logits.stride(1),
                     NEXT=1, TWO_D=False, IS_PREFILL=True,
                     K=topk, RANKS=ranks, TILE=tile, num_warps=warps)


@triton.jit
def _validate(LOGITS,STARTS,ENDS,FLAGS,cols,s0,s1,K:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    begin=tl.load(STARTS+row).to(tl.int64)
    end=tl.load(ENDS+row).to(tl.int64)
    length=end-begin
    col=tl.arange(0,BLOCK)
    valid=(col>=begin)&(col<end)&(col<cols)&(length>K)
    value=tl.load(LOGITS+row*s0+col*s1,mask=valid,other=0.)
    nonfinite=tl.max(tl.where(valid & ~(tl.abs(value)<float('inf')),1,0),0)
    tl.store(FLAGS+row,tl.where((begin<0)|(end<begin)|(end>cols)|(nonfinite!=0),1,0))
