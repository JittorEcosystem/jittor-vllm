"""Bounded FP32 CUDA implementation of vLLM's Prefill TopK private ABI."""
from importlib import import_module

import jittor as jt

SCHEMA = ('top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds, '
          'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')
MAX_COLUMNS = 32768
MAX_TOPK = 4096


from ._guards import core_nn_op, native_cuda
from .dsa_decode_topk import validate_dsa_topk


def _native_cuda():
    return native_cuda(jt)


def prefill(logits, rowStarts, rowEnds, indices, numRows, stride0, stride1, topK):
    def check_dims():
        if (any(type(n) is not int for n in (numRows, stride0, stride1, topK))
                or numRows < 0 or topK <= 0):
            raise ValueError('invalid DSA prefill TopK integer dimensions')

    def check_metadata():
        if any(tuple(t.shape) != (numRows,) or not t.is_contiguous()
               for t in (rowStarts, rowEnds)):
            raise ValueError('row bounds must be contiguous [numRows] vectors')

    validate_dsa_topk(
        'DSA prefill TopK',
        (logits, rowStarts, rowEnds, indices),
        ('float32', 'int32', 'int32', 'int32'),
        logits,
        (logits, rowStarts, rowEnds),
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
        and not getattr(rowStarts, 'requires_grad', False)
        and not getattr(rowEnds, 'requires_grad', False)
    ):
        try:
            result = core_fn(
                logits,
                topK,
                starts=rowStarts,
                ends=rowEnds,
                pad_value=-1,
                relative_indices=True,
                check_bounds=True,
            )
        except ValueError as exc:
            if 'ragged_topk_indices' in str(exc):
                raise ValueError(
                    'DSA prefill TopK requires finite valid logits and 0 <= rowStart <= rowEnd <= columns'
                ) from exc
            raise
        indices.copy_(result)
        return None
    import_module('jittor_vllm.cuda_dsa_prefill_topk').launch(
        logits, rowStarts, rowEnds, indices, topK)
    return None
