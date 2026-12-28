"""Bounded FP32 CUDA implementation of vLLM's Prefill TopK private ABI."""
from importlib import import_module

import jittor as jt

SCHEMA = ('top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds, '
          'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')
MAX_COLUMNS = 32768
MAX_TOPK = 4096


from ._guards import native_cuda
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
    import_module('jittor_vllm.cuda_dsa_prefill_topk').launch(
        logits, rowStarts, rowEnds, indices, topK)
    return None
