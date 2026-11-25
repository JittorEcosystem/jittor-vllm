"""Independent Triton DS-MLA byte layout from vLLM 98dff2a8.

Native cache_kernels.cu and fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu
store 512 E4M3 bytes, four FP32 absmax/448 scales and 64 raw BF16 RoPE
values per 656-byte row. No Framework FP8 dtype/view is created.
"""
from vllm.triton_utils import triton, tl


def launch(latent,pe,cache,slots,tokens,nope=None,out=None):
    fused = nope is not None
    heads = int(nope.shape[1]) if fused else 0
    _write[(tokens,heads+1)](
        latent,pe,cache,slots,nope if fused else latent,out if fused else latent,
        int(latent.stride(0)),int(pe.stride(0)),int(cache.stride(0)),int(cache.stride(1)),
        int(cache.shape[1]),heads,
        int(nope.stride(0)) if fused else 0,int(nope.stride(1)) if fused else 0,
        int(out.stride(0)) if fused else 0,int(out.stride(1)) if fused else 0,
        num_warps=4)


@triton.jit
def _write(LATENT,PE,CACHE,SLOTS,NOPE,OUT,ls0,ps0,cs0,cs1,page,heads,ns0,ns1,os0,os1):
    token=tl.program_id(0).to(tl.int64)
    head=tl.program_id(1).to(tl.int64)
    rope=tl.arange(0,64)
    p=PE.to(tl.pointer_type(tl.uint16))
    if head<heads:
        n=NOPE.to(tl.pointer_type(tl.uint16))
        o=OUT.to(tl.pointer_type(tl.uint16))
        d=tl.arange(0,128)
        tl.store(o+token*os0+head*os1+d,tl.load(n+token*ns0+head*ns1+d))
        tl.store(o+token*os0+head*os1+128+rope,tl.load(p+token*ps0+rope))
    else:
        slot=tl.load(SLOTS+token).to(tl.int64)
        if slot>=0:
            row=CACHE+(slot//page)*cs0+(slot%page)*cs1
            d=tl.arange(0,512)
            values=tl.load(LATENT+token*ls0+d).to(tl.float32).reshape(4,128)
            amax=tl.max(tl.abs(values),axis=1)
            scale=tl.maximum(tl.div_rn(amax,448.0),1.1754943508222875e-38)
            scaled=tl.div_rn(values,scale[:,None]).reshape(512)
            bits=tl.inline_asm_elementwise(
                "{ .reg .b16 v; cvt.rn.satfinite.e4m3x2.f32 v, 0.0, $1; cvt.u32.u16 $0, v; }",
                constraints="=r,f",args=[scaled],dtype=tl.uint32,is_pure=True,pack=1)
            tl.store(row+d,bits.to(tl.uint8))
            tl.store((row+512).to(tl.pointer_type(tl.float32))+tl.arange(0,4),scale)
            tl.store((row+528).to(tl.pointer_type(tl.uint16))+rope,tl.load(p+token*ps0+rope))
