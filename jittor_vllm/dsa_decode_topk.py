"""Bounded FP32 CUDA implementation of vLLM's Decode TopK private ABI."""
from importlib import import_module

import jittor as jt

SCHEMA = ('top_k_per_row_decode(Tensor logits, int next_n, Tensor seq_lens, '
          'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')
MAX_COLUMNS = 300000
MAX_TOPK = 4096


from ._guards import (
    check_disjoint_outputs,
    core_nn_op,
    dtype_name,
    native_cuda,
    require_native_cuda_tensors,
)


def _native_cuda():
    return native_cuda(jt)


def validate_dsa_topk(
    op_name,
    tensors,
    expected_dtypes,
    logits,
    inputs,
    indices,
    numRows,
    stride0,
    stride1,
    topK,
    max_columns,
    max_topk,
    *,
    native_cuda_fn,
    jittor_module,
    check_dims,
    check_metadata,
):
    """Validate shared vLLM DSA TopK ABI checks in exact contract order."""
    require_native_cuda_tensors(
        tensors,
        f'{op_name} requires native CUDA tensors',
        f'{op_name} tensors must share a CUDA device',
        native_cuda_fn=native_cuda_fn,
        jittor_module=jittor_module,
    )
    if tuple(dtype_name(t) for t in tensors) != expected_dtypes:
        raise NotImplementedError(f'{op_name} requires FP32 logits and int32 metadata/output')
    check_dims()
    if len(logits.shape) != 2 or logits.shape[0] != numRows:
        raise ValueError('logits must have [numRows,columns] shape')
    cols = int(logits.shape[1])
    if cols > max_columns or topK > max_topk:
        raise NotImplementedError(
            f'{op_name} currently supports <={max_columns} columns and <={max_topk} selections'
        )
    if (stride0 != logits.stride(0) or stride1 != logits.stride(1)
            or stride0 < 0 or stride1 <= 0):
        raise ValueError(f'{op_name} explicit strides must match actual nonnegative tensor strides')
    check_metadata()
    if tuple(indices.shape) != (numRows, topK) or not indices.is_contiguous():
        raise ValueError('indices must be contiguous [numRows,topK]')
    check_disjoint_outputs(
        (indices,), inputs,
        f'{op_name} output must not overlap inputs',
        strided=True,
    )


def decode(logits, next_n, seq_lens, indices, numRows, stride0, stride1, topK):
    def check_dims():
        if (any(type(n) is not int for n in (next_n, numRows, stride0, stride1, topK))
                or next_n <= 0 or numRows < 0 or numRows % next_n or topK <= 0):
            raise ValueError('invalid DSA decode TopK integer dimensions')

    def check_metadata():
        batch = numRows // next_n
        if (tuple(seq_lens.shape) not in ((batch,), (batch, next_n))
                or not seq_lens.is_contiguous()):
            raise ValueError('lengths must be contiguous [batch] or [batch,next_n]')

    validate_dsa_topk(
        'DSA decode TopK',
        (logits, seq_lens, indices),
        ('float32', 'int32', 'int32'),
        logits,
        (logits, seq_lens),
        indices,
        numRows,
        stride0,
        stride1,
        topK,
        MAX_COLUMNS,
        MAX_TOPK,
        native_cuda_fn=_native_cuda,
        jittor_module=jt,
        check_dims=check_dims,
        check_metadata=check_metadata,
    )
    if not numRows:
        return None
    core_fn = core_nn_op('ragged_topk_indices', jt)
    sort_n = 1 << (topK - 1).bit_length()
    if (
        core_fn is not None
        and numRows * sort_n <= (1 << 27)
        and not getattr(logits, 'requires_grad', False)
        and not getattr(seq_lens, 'requires_grad', False)
    ):
        try:
            result = core_fn(
                logits,
                topK,
                lengths=seq_lens,
                next_n=next_n,
                pad_value=-1,
                relative_indices=True,
                check_bounds=True,
            )
        except ValueError as exc:
            if 'ragged_topk_indices' in str(exc):
                raise ValueError(
                    'DSA decode TopK requires finite valid logits and effective lengths within columns'
                ) from exc
            raise
        indices.copy_(result)
        return None
    import_module('jittor_vllm.cuda_dsa_decode_topk').launch(
        logits, seq_lens, indices, next_n, topK)
    return None
