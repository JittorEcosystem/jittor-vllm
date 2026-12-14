"""CUDA binding for vLLM 0.29's symmetric GPTQ MoE Marlin GEMM.

The packaged Apache-2.0 sources come from vllm-project/vllm at
98dff2a81d747d1dba01a47f939f48c3526d4206:
  csrc/libtorch_stable/moe/marlin_moe_wna16/marlin_template.h
  csrc/libtorch_stable/quantization/marlin/{marlin,marlin_dtypes}.cuh
  csrc/libtorch_stable/quantization/marlin/{dequant,marlin_mma}.h
  csrc/core/scalar_type.hpp

The adapter uses adjacent includes and std::invalid_argument for scalar
type checks. The original kernel operates on the packed U4B8 weights.
"""
import hashlib
from functools import lru_cache
from pathlib import Path

import jittor as jt


SCHEMA = (
    'moe_wna16_marlin_gemm(Tensor! a, Tensor? c_or_none, Tensor! b_q_weight, '
    'Tensor? b_bias_or_none, Tensor! b_scales, Tensor? a_scales, Tensor? global_scale, '
    'Tensor? b_zeros_or_none, Tensor? g_idx_or_none, Tensor? perm_or_none, '
    'Tensor! workspace, Tensor sorted_token_ids, Tensor! expert_ids, '
    'Tensor! num_tokens_past_padded, Tensor! topk_weights, int moe_block_size, '
    'int top_k, bool mul_topk_weights, int b_type_id, int size_m, int size_n, '
    'int size_k, bool is_full_k, bool use_atomic_add, bool use_fp32_reduce, '
    'bool is_zp_float, int thread_k, int thread_n, int blocks_per_sm) -> Tensor'
)


@lru_cache(maxsize=1)
def _cuda_header():
    directory = Path(__file__).resolve().parent / 'csrc' / 'marlin'
    # Header dependencies live outside the generated jt.code source. Include
    # their identity in the source key so a rebuilt package cannot reuse stale JIT code.
    digest = hashlib.sha256()
    for name in ('launch.cuh', 'marlin_template.h', 'marlin.cuh', 'marlin_dtypes.cuh',
                 'dequant.h', 'marlin_mma.h', 'scalar_type.hpp'):
        digest.update((directory / name).read_bytes())
    header = directory / 'launch.cuh'
    if any(ch in str(header) for ch in '"\n\r@'):
        raise ValueError('Marlin header path cannot be represented in jt.code')
    return f'// Marlin headers {digest.hexdigest()}\n#include "{header}"\n'


def _validate_routes(sorted_ids, expert_ids, total, rows, experts, block):
    """Check the compact alignment metadata before any CUDA output write."""
    if total < rows or total > len(sorted_ids) or total % block:
        raise ValueError('Marlin requires a whole number of padded routing blocks')
    if len(expert_ids) < total // block:
        raise ValueError('Marlin expert_ids is too short for the routing blocks')
    seen = bytearray(rows)
    for start in range(0, total, block):
        if not 0 <= expert_ids[start // block] < experts:
            raise ValueError('Marlin routing block contains an invalid expert')
        padding = False
        for index in sorted_ids[start:start + block]:
            if index == rows:
                padding = True
            elif padding or not 0 <= index < rows or seen[index]:
                raise ValueError('Marlin requires unique valid routes before block padding')
            else:
                seen[index] = 1
    if not all(seen):
        raise ValueError('Marlin requires all routed tokens on the local device')


def _check_storage(regions):
    """Intervals in kernel input order, followed by output and lock storage."""
    # A, packed B, scales, sorted IDs and C use int4 global transactions.
    if any(regions[i][0] % 16 for i in (0, 1, 2, 3, -2)):
        raise ValueError('Marlin requires 16-byte alignment for vector accesses')
    for i in (len(regions) - 2, len(regions) - 1):
        lo, hi = regions[i]
        if any(i != j and lo < end and begin < hi
               for j, (begin, end) in enumerate(regions)):
            raise ValueError('Marlin output and workspace cannot overlap other operands')


def _launch(inputs, output, workspace, scratch, block, grouped, multiply):
    group_blocks = 2 if grouped else -1
    source = f"""
        auto status = jittor_vllm_marlin::launch<{block}, {group_blocks}>(
            in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p,
            out0_p, out1_p, out2_p, in0_shape0, out0_shape1, in0_shape1,
            out0_shape0 / in0_shape0, {str(multiply).lower()}, in2_shape1,
            in3_shape0, out1_shape0, out2_shape0, cudaStreamPerThread);
        CHECK(status == cudaSuccess) << cudaGetErrorString(status);
    """
    # ScalarType::from_id and id() are host constexpr functions used in device
    # code by upstream Marlin. Restrict the required NVCC flag to this CodeOp.
    with jt.flag_scope(compile_options={'FLAGS: --expt-relaxed-constexpr': 1}):
        jt.code(inputs=list(inputs), outputs=[output, workspace, scratch],
                cuda_header=_cuda_header(), cuda_src=source)
        output.sync()


def moe_wna16_marlin_gemm(
        a, c_or_none, b_q_weight, b_bias_or_none, b_scales, a_scales, global_scale,
        b_zeros_or_none, g_idx_or_none, perm_or_none, workspace, sorted_token_ids,
        expert_ids, num_tokens_past_padded, topk_weights, moe_block_size, top_k,
        mul_topk_weights, b_type_id, size_m, size_n, size_k, is_full_k,
        use_atomic_add, use_fp32_reduce, is_zp_float, thread_k, thread_n, blocks_per_sm):
    """Full-K FP16 x U4B8, channel or group-32 scales, local routing."""
    cap = jt.capability.accelerator('cuda')
    inputs = (a, b_q_weight, b_scales, sorted_token_ids, expert_ids,
              num_tokens_past_padded, topk_weights)
    tensors = (*inputs, workspace) if c_or_none is None else (*inputs, workspace, c_or_none)
    if (not cap.enabled or cap.evidence.get('build_backend') != 'cuda'
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors)):
        raise NotImplementedError('Marlin MoE requires native CUDA tensors')
    if any(t.device != a.device for t in tensors):
        raise ValueError('Marlin tensors must share one CUDA device')
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('Marlin requires contiguous tensors')
    if any(v is not None for v in (b_bias_or_none, a_scales, global_scale, b_zeros_or_none,
                                    g_idx_or_none, perm_or_none)):
        raise NotImplementedError('Marlin U4B8 requires no bias, extra scales, zeros or act-order')
    if (is_full_k is not True or use_atomic_add is not False or use_fp32_reduce is not True
            or is_zp_float is not False or (thread_k, thread_n, blocks_per_sm) != (-1, -1, -1)):
        raise NotImplementedError('Marlin requires full K, FP32 reduction and default launch options')
    if type(mul_topk_weights) is not bool or any(type(n) is not int for n in (
            size_m, size_n, size_k, moe_block_size, top_k, b_type_id, thread_k, thread_n,
            blocks_per_sm)):
        raise TypeError('Marlin dimensions, type ID and launch parameters require integer values')

    import torch
    from vllm.scalar_type import scalar_types

    if b_type_id != scalar_types.uint4b8.id or torch.cuda.get_device_capability(a.device)[0] < 8:
        raise NotImplementedError('Marlin MoE requires uint4b8 on SM80 or newer')
    m, n, k, block = size_m, size_n, size_k, moe_block_size
    if min(m, n, k, top_k) <= 0:
        raise ValueError('Marlin requires positive dimensions and top_k')
    if block not in (16, 32) or k % 64 or n % 128:
        raise NotImplementedError('Marlin requires block M 16 or 32, K divisible by 64 and N by 128')
    dtypes = ['float16', 'int32', 'float16', 'int32', 'int32', 'int32', 'float32', 'int32']
    if c_or_none is not None:
        dtypes.append('float16')
    if any(str(t.dtype).removeprefix('torch.') != dtype for t, dtype in zip(tensors, dtypes)):
        raise ValueError('Marlin requires FP16 A/C/scales, int32 weights/routes/locks and FP32 router weights')
    if len(b_q_weight.shape) != 3 or len(b_scales.shape) != 3:
        raise ValueError('Marlin requires rank-three expert weights and scales')
    experts, groups = int(b_q_weight.shape[0]), int(b_scales.shape[1])
    rows = m * top_k
    if (experts < 1 or top_k > experts or tuple(a.shape) != (m, k)
            or tuple(b_q_weight.shape) != (experts, k // 16, 2 * n)
            or tuple(b_scales.shape) != (experts, groups, n)
            or (c_or_none is not None and tuple(c_or_none.shape) != (rows, n))):
        raise ValueError('Marlin activation, packed weight, scale or output shape mismatch')
    if groups not in (1, k // 32):
        raise NotImplementedError('Marlin requires per-channel or group-32 scales')
    # In the down projection the same router matrix is read flattened with top_k=1.
    if (topk_weights.numel() != rows or len(sorted_token_ids.shape) != 1
            or len(expert_ids.shape) != 1 or tuple(num_tokens_past_padded.shape) != (1,)
            or len(workspace.shape) != 1):
        raise ValueError('Marlin routing or workspace shape mismatch')
    capacity = int(sorted_token_ids.numel())
    if max(experts * n * k, capacity * n, m * k, rows * n,
           capacity * (n // 128) * (k // 64), workspace.numel()) > 2147483647:
        raise NotImplementedError('Marlin tensor indexing exceeds int32')
    sms = int(torch.cuda.get_device_properties(a.device).multi_processor_count)
    minimum = min((n // 64) * (capacity // block), 4 * sms)
    if capacity < rows or capacity < block or workspace.numel() == 0:
        raise ValueError('Marlin requires padded routing entries and split-K workspace')
    if sms < 1 or workspace.numel() < minimum:
        raise ValueError('Marlin workspace is too small for split-K locks')
    output = c_or_none
    if output is None:
        output = torch.empty((rows, n), dtype=a.dtype, device=a.device)
    regions = []
    for t in (*inputs, output, workspace):
        lo = t.data_ptr()
        regions.append((lo, lo + t.numel() * t.element_size()))
    _check_storage(regions)

    # Finish lazy readers of the shared output cache before mutating it.
    # Copy only the routing metadata and lock state to check unsafe offsets
    # and stale barrier values. Activations, weights and reduction stay on CUDA.
    jt.sync_all(True)
    _validate_routes(sorted_token_ids.detach().cpu().numpy().tolist(),
                     expert_ids.detach().cpu().numpy().tolist(),
                     int(num_tokens_past_padded.item()), rows, experts, block)
    if workspace[:minimum].detach().cpu().numpy().any():
        raise ValueError('Marlin split-K workspace must be zero initialized')
    scratch_size = min(n * capacity, 4 * sms * block * 256)
    scratch = torch.empty((scratch_size,), dtype=torch.float32, device=a.device)
    _launch(inputs, output, workspace, scratch, block, groups != 1, mul_topk_weights)
    return output
