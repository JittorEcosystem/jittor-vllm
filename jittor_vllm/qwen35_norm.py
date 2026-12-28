"""FP32 Gemma RMSNorm and BF16 residual for 2,560-wide Qwen3.5 activations."""
import jittor as jt

from ._guards import core_nn_op, core_op_accepts


# For four requests the native reduction uses 128 lanes summing vectors
# of four floats. Split each vector across four physical lanes, preserving
# its original four independent sums and their reduction order. The five
# values and weights per thread can stay in registers across the reduction.
_FOUR_ROWS = r"""
__global__ static void norm(@ARGS_DEF) {
    @PRECALC
    __shared__ float sums[128];
    int tid = threadIdx.x;
    float acc = 0.f;
    float values[5], weights[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        int col = tid + 512 * j;
        int i = blockIdx.x * 2560 + col;
        float x = float(in0_p[i]);
        #ifdef ADD_RESIDUAL
        x += float(in2_p[i]);
        out1_p[i] = out1_type(x);
        #endif
        values[j] = x;
        weights[j] = float(in1_p[col]) + 1.f;
        acc += __fmul_rn(x, x);
    }
    float total = acc;
    #pragma unroll
    for (int j = 1; j < 4; ++j)
        total += __shfl_down_sync(0xffffffffu, acc, j);
    if ((tid & 3) == 0) sums[tid / 4] = total;
    __syncthreads();
    if (tid < 32) {
        total = (sums[tid] + sums[tid + 64]) + (sums[tid + 32] + sums[tid + 96]);
        #pragma unroll
        for (int j = 16; j > 0; j /= 2)
            total += __shfl_down_sync(0xffffffffu, total, j);
        if (tid == 0) sums[0] = rsqrtf(__fmul_rn(total, 1.f / 2560.f) + EPSILON);
    }
    __syncthreads();
    float scale = sums[0];
    #pragma unroll
    for (int j = 0; j < 5; ++j)
        out0_p[blockIdx.x * 2560 + tid + 512 * j] = out0_type((values[j] * scale) * weights[j]);
}
norm<<<4, 512>>>(@ARGS);
CHECK(0 == cudaGetLastError());
"""


def fused_norm(x, weight, epsilon, residual=None):
    # Native reductions use contiguous float4 loads, choosing lane count
    # from the number of independent rows. Match their partial-sum order.
    if x.ndim != 2 or x.shape[1] != 2560 or x.shape[0] <= 0:
        raise ValueError("Qwen3.5 RMSNorm requires a nonempty [tokens, 2560] matrix")
    if residual is None:
        core_fn = core_nn_op("rms_norm", jt)
        if core_op_accepts(core_fn, "weight_offset"):
            return core_fn(
                x, weight, eps=float(epsilon), round_before_weight=False, weight_offset=1.0
            )
    else:
        core_fn = core_nn_op("fused_add_rms_norm", jt)
        if core_op_accepts(core_fn, "weight_offset") and core_op_accepts(core_fn, "fp32_residual"):
            return core_fn(
                x, residual, weight, eps=float(epsilon),
                round_before_weight=False, fp32_residual=True, weight_offset=1.0,
            )
    rows = int(x.shape[0])
    lanes = 512 // min(16, 1 << (rows.bit_length() - 1))
    src = _FOUR_ROWS if rows == 4 else r"""
    __global__ static void q35_norm(@ARGS_DEF) {
        @PRECALC
        constexpr int W = 2560;
        constexpr int L = LANES;
        int row = blockIdx.x, tid = threadIdx.x;
        int base = row * W;
        float sum[4] = {};
        __shared__ float scratch[L];
        for (int c=4*tid; c<W; c+=4*L) {
            #pragma unroll
            for (int j=0; j<4; j++) {
                int i = base+c+j;
                float v = float(in0_p[i]);
                #ifdef ADD_RESIDUAL
                v += float(in2_p[i]);
                out1_p[i] = out1_type(v);
                #endif
                sum[j] += __fmul_rn(v, v);
            }
        }
        float total = ((sum[0]+sum[1])+sum[2])+sum[3];
        scratch[tid] = total;
        #pragma unroll
        for (int step=L/2; step>=32; step/=2) {
            __syncthreads();
            if (tid<step) {
                total += scratch[tid+step];
                scratch[tid] = total;
            }
        }
        if (tid < 32) {
            #pragma unroll
            for (int offset=16; offset>0; offset/=2) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
        }
        if (tid == 0)
            scratch[0] = rsqrtf(__fmul_rn(total, 1.f/W) + EPSILON);
        __syncthreads();
        float scale = scratch[0];
        for (int c=tid; c<W; c+=L) {
            int i = base+c;
            float v = float(in0_p[i]);
            #ifdef ADD_RESIDUAL
            v += float(in2_p[i]);
            #endif
            out0_p[i] = out0_type((v * scale) * (1.f+float(in1_p[c])));
        }
    }
    q35_norm<<<out0->num/2560, LANES>>>(@ARGS);
    CHECK(0 == cudaGetLastError());
    """
    src = src.replace("LANES", str(lanes)).replace("EPSILON", repr(float(epsilon)) + "f")
    if residual is None:
        return jt.code(x.shape, x.dtype, [x, weight], cuda_src=src)
    return tuple(jt.code([x.shape, x.shape], [x.dtype, x.dtype], [x, weight, residual],
                         cuda_header="#define ADD_RESIDUAL\n", cuda_src=src))
