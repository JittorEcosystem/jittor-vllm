"""CUDA binding for vLLM's private MoE row permutation/expansion ABI."""
from importlib import import_module

import jittor as jt
from jittor.compat.transaction import TransactionConflict

_SCHEMA = 'shuffle_rows(Tensor input_tensor, Tensor dst2src_map, Tensor! output_tensor) -> ()'


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def shuffle_rows(input_tensor, dst2src_map, output_tensor):
    tensors = (input_tensor, dst2src_map, output_tensor)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('vLLM shuffle_rows requires native CUDA tensors')
    if any(t.device != input_tensor.device for t in tensors):
        raise ValueError('shuffle_rows tensors must share a CUDA device')
    dtype = str(input_tensor.dtype).removeprefix('torch.')
    if dtype not in ('float16', 'bfloat16', 'float32') or str(output_tensor.dtype).removeprefix('torch.') != dtype:
        raise NotImplementedError('shuffle_rows requires matching FP16/BF16/FP32 data')
    if str(dst2src_map.dtype).removeprefix('torch.') != 'int32':
        raise ValueError('shuffle_rows requires an int32 row map')
    if (len(input_tensor.shape) != 2 or len(dst2src_map.shape) != 1
            or len(output_tensor.shape) != 2
            or output_tensor.shape[0] != dst2src_map.shape[0]
            or output_tensor.shape[1] != input_tensor.shape[1]):
        raise ValueError('shuffle_rows requires [input_rows, width], [output_rows], [output_rows, width]')
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('shuffle_rows requires contiguous tensors')
    rows, width = (int(n) for n in output_tensor.shape)
    # Match the pinned Native 128-bit row-copy width restriction.
    if width % (16 // input_tensor.element_size()):
        raise RuntimeError('num_cols must be divisible by 128 / input_tensor.element_size() / 8')
    if rows == 0 or width == 0:
        return None
    # The output must not overwrite an input/map that another program reads.
    # Use public Tensor pointers, never Storage.data_ptr or a temporary copy.
    start = output_tensor.data_ptr()
    end = start + output_tensor.numel() * output_tensor.element_size()
    for source in (input_tensor, dst2src_map):
        lo = source.data_ptr()
        hi = lo + source.numel() * source.element_size()
        if start < hi and lo < end:
            raise ValueError('shuffle_rows output must not overlap its inputs')
    import_module('jittor_vllm.cuda_shuffle_rows').launch(input_tensor, dst2src_map, output_tensor)
    return None


def register(torch_module):
    namespaces = vars(torch_module.ops).get('_namespaces', {})
    namespace = namespaces.get('_moe_C')
    if namespace is not None and 'shuffle_rows' in vars(namespace).get('_ops', {}):
        raise TransactionConflict('vLLM cannot replace an existing MoE row operator')
    fragment = torch_module.library.Library('_moe_C', 'FRAGMENT')
    if not getattr(fragment, '_transactional_registry', False):
        raise RuntimeError('vLLM MoE registration requires an owned registry')
    fragment.define(_SCHEMA)
    fragment.impl('shuffle_rows', shuffle_rows)
    return ('shuffle_rows',)
