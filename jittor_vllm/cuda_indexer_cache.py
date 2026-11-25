"""BF16/H=128 derivative of the pinned vLLM indexer cache ABI.

Reference: vLLM98dff2a81d747d1dba01a47f939f48c3526d4206,
csrc/libtorch_stable/cache_kernels.cu SHA256
112754557072f09e4e0d5e56366a4217ae42cb2c50f6e7ea699af7633fcb9995.
Independent Triton implementation; FP8 is an actual E4M3 byte encoding,
not a substitute Tensor dtype. Scale storage remains four FP32 bytes.
"""
from vllm.triton_utils import triton,tl
from triton.language.extra.cuda import libdevice


def launch(k,cache,slots):
    _write[(int(k.shape[0]),)](k,cache,slots,int(cache.stride(0)),
                              PAGE=int(cache.shape[1]),num_warps=4,enable_fp_fusion=False)


@triton.jit
def _write(K,CACHE,SLOTS,stride,PAGE:tl.constexpr):
    token=tl.program_id(0).to(tl.int64)
    slot=tl.load(SLOTS+token).to(tl.int64)
    if slot>=0:
        d=tl.arange(0,128)
        value=tl.load(K+token*128+d).to(tl.float32)
        amax=tl.max(tl.abs(value),axis=0)
        s0=tl.div_rn(tl.maximum(amax,1.0e-4),448.0)
        scale=libdevice.exp2(libdevice.ceil(libdevice.log2(s0)))
        scaled=tl.div_rn(value,scale)
        # PTX operand order packs input a into the upper byte and b into the
        # lower byte. Supply zero as a and the real value as b, keep low byte.
        bits=tl.inline_asm_elementwise(
            "{ .reg .b16 v; cvt.rn.satfinite.e4m3x2.f32 v, 0.0, $1; cvt.u32.u16 $0, v; }",
            constraints="=r,f",args=[scaled],dtype=tl.uint32,is_pure=True,pack=1)
        block=slot//PAGE;offset=slot%PAGE
        tl.store(CACHE+block*stride+offset*128+d,bits.to(tl.uint8))
        scale_ptr=CACHE.to(tl.pointer_type(tl.float32))
        tl.store(scale_ptr+(block*stride+PAGE*128+offset*4)//4,scale)
