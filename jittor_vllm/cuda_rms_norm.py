"""BF16 weighted normalization for vLLM's CUDA operator."""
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


def cuda_bf16_rms_norm(x, weight, epsilon, residual=None):
    """Match vLLM 0.29's eight-wide CUDA reduction and affine rounding.

    The fused residual path rounds the sum before normalization and groups
    squares in pairs. Both kernels round the weighted result only once.
    """
    size = int(x.shape[-1])
    rows = x.numel() // size
    limit = 1024 if rows < 256 else 256
    threads = min(size if residual is not None else size // 8, limit)
    src = r"""
    __global__ static void norm(@ARGS_DEF) {
        @PRECALC
        using Reduce = cub::BlockReduce<float, 1024>;
        __shared__ typename Reduce::TempStorage scratch;
        __shared__ float scale;
        int64_t row = int64_t(blockIdx.x) * WIDTH;
        float sum = 0;
        for (int i = threadIdx.x * 8; i < WIDTH; i += blockDim.x * 8) {
            float part = 0;
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                int64_t a = row + i + j, b = a + 1;
                float u = float(in0_p[a]), v = float(in0_p[b]);
                #ifdef RESIDUAL
                u = float(out1_type(u + float(in2_p[a])));
                v = float(out1_type(v + float(in2_p[b])));
                out1_p[a] = out1_type(u);
                out1_p[b] = out1_type(v);
                part += u * u + v * v;
                #else
                sum += u * u;
                sum += v * v;
                #endif
            }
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
    src = (src.replace("WIDTH", str(size))
              .replace("EPSILON", repr(float(epsilon)) + "f")
              .replace("THREADS", str(threads)))
    if residual is None:
        return jt.code(x.shape, x.dtype, [x, weight],
                       cuda_header=header, cuda_src=src)
    return tuple(jt.code([x.shape, x.shape], [x.dtype, x.dtype],
                         [x, weight, residual],
                         cuda_header=header + "#define RESIDUAL\n", cuda_src=src))
