"""Weighted normalization for vLLM's CUDA operator."""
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


def cuda_rms_norm(x, weight, epsilon, residual=None, invariant=False):
    """Match vLLM 0.29's CUDA reduction and affine rounding.

    The fused residual path rounds the sum before normalization and groups
    squares in pairs. Batch-invariant residuals use the scalar reduction.
    Ordinary standalone normalization reads 16 bytes per lane.
    """
    size = int(x.shape[-1])
    rows = x.numel() // size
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
