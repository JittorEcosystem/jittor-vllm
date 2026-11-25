"""Sequential FP32 FMA reduction for the pinned BF16 EP1 unpermute ABI.

Reference: vLLM98dff2a, libtorch_stable/moe/permute_unpermute_kernels/
moe_permute_unpermute_kernel.inl SHA256
c8ab004e96fa61c9fc7f5cc1bde1f5c272031991e341a93812c6889721b8c7b5.
The fixed Native build's FMA choice is verified by a cancellation discriminator.
"""
from vllm.triton_utils import triton,tl


def launch(source,weights,inverse,output,topk):
    _reduce[(int(output.shape[0]),triton.cdiv(int(output.shape[1]),256))](
        source,weights,inverse,output,WIDTH=int(output.shape[1]),TOPK=topk,BLOCK=256)


@triton.jit
def _reduce(SRC,W,INV,OUT,WIDTH:tl.constexpr,TOPK:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    acc=tl.full((BLOCK,),0,tl.float32)
    for k in tl.static_range(TOPK):
        index=tl.load(INV+row*TOPK+k).to(tl.int64)
        value=tl.load(SRC+index*WIDTH+d,mask=d<WIDTH,other=0).to(tl.float32)
        weight=tl.load(W+row*TOPK+k)
        acc=tl.fma(weight,value,acc)
    tl.store(OUT+row*WIDTH+d,acc,mask=d<WIDTH)
