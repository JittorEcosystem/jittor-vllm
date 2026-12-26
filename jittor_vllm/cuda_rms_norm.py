"""Weighted normalization for vLLM's CUDA operator."""
import os
import sys

import jittor as jt

try:
    import jittor.kernels as kernel_api
except ModuleNotFoundError as error:
    if error.name != "jittor.kernels":
        raise
    kernel_api = None

# Keep the pinned legacy core on its validated decoder path. The precision
# path pairs the CUDA normalization with executor-owned Triton outputs.
HAS_KERNEL_FRONTEND = callable(getattr(kernel_api, "triton_call", None))



def _align16_bf16(tensor):
    contig_fn = getattr(tensor, "is_contiguous", None)
    off_fn = getattr(tensor, "storage_offset", None)
    if contig_fn is not None and off_fn is not None:
        if not contig_fn() or (int(off_fn()) & 7) != 0:
            return tensor.clone()
        return tensor
    if isinstance(tensor, jt.Var):
        torch_mod = sys.modules.get("torch")
        tensor_cls = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
        if isinstance(tensor_cls, type) and issubclass(tensor_cls, jt.Var):
            if not tensor_cls.is_contiguous(tensor) or (int(tensor_cls.storage_offset(tensor)) & 7) != 0:
                return tensor.clone()
            return tensor
    return tensor.clone()


def _cuda_bf16_rms_norm_vec(x, weight, epsilon, residual):
    size = int(x.shape[-1])
    if size <= 0 or (size % 8) != 0:
        return None
    rows = x.numel() // size
    if rows <= 0:
        return None
    if not (str(x.dtype).endswith("bfloat16") and str(weight.dtype).endswith("bfloat16")):
        return None
    if int(weight.numel()) != size:
        return None
    if residual is not None:
        if not str(residual.dtype).endswith("bfloat16") or tuple(residual.shape) != tuple(x.shape):
            return None
    vec_width = size // 8  # 8 BF16 elements per uint4 (16 bytes)
    if vec_width <= 32:
        threads = 32
    elif rows >= 256:
        threads = min(vec_width, 256)
        threads = ((threads + 31) // 32) * 32
    else:
        threads = min(vec_width, 512)
        threads = ((threads + 31) // 32) * 32
    max_reg = (vec_width + threads - 1) // threads
    if max_reg > 4:
        return None
    x = _align16_bf16(x)
    weight = _align16_bf16(weight)
    if residual is not None:
        residual = _align16_bf16(residual)

    src = r"""
    __global__ static void norm_bf16_vec(@ARGS_DEF) {
        @PRECALC
        constexpr int VEC_W = __VEC_W__;
        constexpr int MAX_REG = __MAX_REG__;
        using Reduce = cub::BlockReduce<float, __THREADS__>;
        __shared__ typename Reduce::TempStorage scratch;
        __shared__ float scale;
        const int64_t row_v = int64_t(blockIdx.x) * VEC_W;
        const uint4* __restrict__ in0_v = reinterpret_cast<const uint4*>(in0_p) + row_v;
        const uint4* __restrict__ in1_v = reinterpret_cast<const uint4*>(in1_p);
        uint4* __restrict__ out0_v = reinterpret_cast<uint4*>(out0_p) + row_v;
        #ifdef RESIDUAL
        const uint4* __restrict__ in2_v = reinterpret_cast<const uint4*>(in2_p) + row_v;
        uint4* __restrict__ out1_v = reinterpret_cast<uint4*>(out1_p) + row_v;
        #endif

        uint4 reg_v[MAX_REG];
        float sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < MAX_REG; ++c) {
            const int vi = threadIdx.x + c * __THREADS__;
            if (vi < VEC_W) {
                uint4 x_raw = in0_v[vi];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
                #ifdef RESIDUAL
                uint4 r_raw = in2_v[vi];
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
                uint4 res_raw;
                __nv_bfloat162* resp = reinterpret_cast<__nv_bfloat162*>(&res_raw);
                float part = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(xp[j]);
                    const float2 rf = __bfloat1622float2(rp[j]);
                    const __nv_bfloat162 s2 = __floats2bfloat162_rn(xf.x + rf.x, xf.y + rf.y);
                    resp[j] = s2;
                    const float2 sf = __bfloat1622float2(s2);
                    part += fmaf(sf.x, sf.x, sf.y * sf.y);
                }
                out1_v[vi] = res_raw;
                reg_v[c] = res_raw;
                sum += part;
                #else
                reg_v[c] = x_raw;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(xp[j]);
                    sum = fmaf(xf.x, xf.x, sum);
                    sum = fmaf(xf.y, xf.y, sum);
                }
                #endif
            }
        }
        const float total = Reduce(scratch).Sum(sum);
        if (!threadIdx.x) scale = rsqrtf(total / float(__WIDTH__) + __EPS__);
        __syncthreads();
        const float sc = scale;
        #pragma unroll
        for (int c = 0; c < MAX_REG; ++c) {
            const int vi = threadIdx.x + c * __THREADS__;
            if (vi < VEC_W) {
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&reg_v[c]);
                const uint4 w_raw = in1_v[vi];
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
                uint4 y_raw;
                __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&y_raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf = __bfloat1622float2(vp[j]);
                    const float2 wf = __bfloat1622float2(wp[j]);
                    yp[j] = __floats2bfloat162_rn(vf.x * sc * wf.x, vf.y * sc * wf.y);
                }
                out0_v[vi] = y_raw;
            }
        }
    }
    if (out0->num > 0) norm_bf16_vec<<<out0->num / __WIDTH__, __THREADS__>>>(@ARGS);
    CHECK(0 == cudaGetLastError());
    """
    header = "#include <cuda_bf16.h>\n#include <cub/block/block_reduce.cuh>\n"
    src = (src.replace("__WIDTH__", str(size))
              .replace("__VEC_W__", str(vec_width))
              .replace("__MAX_REG__", str(max_reg))
              .replace("__THREADS__", str(threads))
              .replace("__EPS__", repr(float(epsilon)) + "f"))
    if residual is None:
        return jt.code(x.shape, x.dtype, [x, weight],
                       cuda_header=header, cuda_src=src)
    return tuple(jt.code([x.shape, x.shape], [x.dtype, x.dtype],
                         [x, weight, residual],
                         cuda_header=header + "#define RESIDUAL\n", cuda_src=src))


def cuda_rms_norm(x, weight, epsilon, residual=None, invariant=False):
    """Match vLLM 0.29's CUDA reduction and affine rounding.

    The fused residual path rounds the sum before normalization and groups
    squares in pairs. Batch-invariant residuals use the scalar reduction.
    Ordinary standalone normalization reads 16 bytes per lane.
    """
    size = int(x.shape[-1])
    rows = x.numel() // size
    if (not invariant and rows > 0 and size > 0 and size % 8 == 0
            and str(x.dtype).endswith("bfloat16")
            and os.environ.get("JITTOR_VLLM_VEC_RMS_NORM", "1") != "0"):
        vec_out = _cuda_bf16_rms_norm_vec(x, weight, epsilon, residual)
        if vec_out is not None:
            return vec_out
    limit = 1024 if invariant or rows < 256 else 256
    width = 4 if residual is None and str(x.dtype).endswith("float32") else 8
    if invariant:
        width = 1
    threads = min(size if residual is not None else size // width, limit)
    # The checked small-row 5120/7168 low-precision domain has only
    # 640/896 contributing vector lanes. Launch the full CUB block; idle
    # lanes contribute zero. Existing 256/1024 and residual paths are unchanged.
    if (residual is None and not invariant and rows < 256
            and size in (5120, 7168) and width == 8):
        threads = 1024
    src = r"""
    __global__ static void norm(@ARGS_DEF) {
        @PRECALC
        using Reduce = cub::BlockReduce<float, 1024>;
        __shared__ typename Reduce::TempStorage scratch;
        __shared__ float scale;
        int64_t row = int64_t(blockIdx.x) * WIDTH;
        float sum = 0;
        for (int i = threadIdx.x * VECTOR; i < WIDTH; i += blockDim.x * VECTOR) {
            float part = 0;
            #ifdef SCALAR_RESIDUAL
            float value = float(out1_type(float(in0_p[row + i]) + float(in2_p[row + i])));
            out1_p[row + i] = out1_type(value);
            sum = fmaf(value, value, sum);
            #else
            #pragma unroll
            for (int j = 0; j < VECTOR; j += 2) {
                int64_t a = row + i + j, b = a + 1;
                float u = float(in0_p[a]), v = float(in0_p[b]);
                #ifdef RESIDUAL
                u = float(out1_type(u + float(in2_p[a])));
                v = float(out1_type(v + float(in2_p[b])));
                out1_p[a] = out1_type(u);
                out1_p[b] = out1_type(v);
                part += fmaf(u, u, v * v);
                #else
                sum = fmaf(u, u, sum);
                sum = fmaf(v, v, sum);
                #endif
            }
            #endif
            sum += part;
        }
        float total = Reduce(scratch).Sum(sum, blockDim.x);
        if (!threadIdx.x) scale = rsqrtf(total / float(WIDTH) + EPSILON);
        __syncthreads();
        for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) {
            #ifdef RESIDUAL
            float x = float(out1_p[row + i]);
            #else
            float x = float(in0_p[row + i]);
            #endif
            out0_p[row + i] = out0_type(x * scale * float(in1_p[i]));
        }
    }
    norm<<<out0->num / WIDTH, THREADS>>>(@ARGS);
    CHECK(0 == cudaGetLastError());
    """
    header = '#include <cub/block/block_reduce.cuh>\n'
    src = (src.replace("WIDTH", str(size)).replace("VECTOR", str(width))
              .replace("EPSILON", repr(float(epsilon)) + "f")
              .replace("THREADS", str(threads)))
    if residual is None:
        return jt.code(x.shape, x.dtype, [x, weight],
                       cuda_header=header, cuda_src=src)
    if invariant:
        header += "#define SCALAR_RESIDUAL\n"
    return tuple(jt.code([x.shape, x.shape], [x.dtype, x.dtype],
                         [x, weight, residual],
                         cuda_header=header + "#define RESIDUAL\n", cuda_src=src))
