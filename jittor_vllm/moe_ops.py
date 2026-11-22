"""CUDA bindings for vLLM's private MoE row and batched-layout ABIs."""
from importlib import import_module

import jittor as jt
from jittor.compat.transaction import TransactionConflict

from .moe_router import topk_softplus_sqrt

_SCHEMA = 'shuffle_rows(Tensor input_tensor, Tensor dst2src_map, Tensor! output_tensor) -> ()'
_BATCHED_SCHEMA = ('batched_moe_align_block_size(int max_tokens_per_batch, int block_size, '
                   'Tensor expert_num_tokens, Tensor! sorted_token_ids, '
                   'Tensor! experts_ids, Tensor! num_tokens_post_pad) -> ()')

_ALIGN_SCHEMA = ('moe_align_block_size(Tensor topk_ids, int num_experts, int block_size, '
                 'Tensor! sorted_token_ids, Tensor! experts_ids, '
                 'Tensor! num_tokens_post_pad, Tensor? maybe_expert_map) -> ()')

_ROUTER_SCHEMA = ('topk_softplus_sqrt(Tensor! topk_weights, Tensor! topk_indices, '
                  'Tensor! token_expert_indices, Tensor gating_output, bool renormalize, '
                  'float routed_scaling_factor, Tensor? bias, Tensor? input_ids, '
                  'Tensor? tid2eid, Tensor? is_padding) -> ()')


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


def moe_align_block_size(topk_ids, num_experts, block_size, sorted_token_ids,
                         experts_ids, num_tokens_post_pad, maybe_expert_map):
    """Ordinary vLLM route grouping ABI; not the batched counts interface."""
    tensors = (topk_ids, sorted_token_ids, experts_ids, num_tokens_post_pad)
    if maybe_expert_map is not None:
        tensors += (maybe_expert_map,)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('MoE alignment requires native CUDA tensors')
    if any(t.device != topk_ids.device for t in tensors):
        raise ValueError('MoE alignment tensors must share a CUDA device')
    if str(topk_ids.dtype).removeprefix('torch.') not in ('int32', 'int64'):
        raise NotImplementedError('MoE alignment supports int32/int64 routes')
    if any(str(t.dtype).removeprefix('torch.') != 'int32' for t in tensors[1:]):
        raise ValueError('MoE alignment output and expert map dtype must be int32')
    if (len(topk_ids.shape) != 2 or int(topk_ids.shape[1]) < 1
            or any(len(t.shape) != 1 for t in tensors[1:])
            or any(not t.is_contiguous() for t in tensors)):
        raise ValueError('MoE alignment requires contiguous [tokens,topk] and vectors')
    if (type(num_experts) is not int or num_experts <= 0
            or ((num_experts + 31) // 32) * 32 >= 1024):
        raise NotImplementedError('MoE alignment requires 1..992 experts (Native limit)')
    if type(block_size) is not int or not 1 <= block_size <= 2147483647:
        raise ValueError('MoE alignment requires a positive int32 block size')
    n = topk_ids.numel()
    minimum = n + num_experts * (block_size - 1)
    if n < num_experts:
        minimum = min(minimum, n * block_size)
    capacity = int(sorted_token_ids.shape[0])
    if (not minimum <= capacity <= 2147483647 or n > 2147483647
            or tuple(experts_ids.shape) != ((capacity + block_size - 1) // block_size,)
            or tuple(num_tokens_post_pad.shape) != (1,)
            or (maybe_expert_map is not None and tuple(maybe_expert_map.shape) != (num_experts,))):
        raise ValueError('MoE alignment output/map shape or capacity differs from Native ABI')
    # Native uses restrict buffers; never initialize over routes/maps or aliases.
    regions = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors]
    for i in (1, 2, 3):
        lo, hi = regions[i]
        for j, (other_lo, other_hi) in enumerate(regions):
            if i != j and lo < hi and other_lo < other_hi and lo < other_hi and other_lo < hi:
                raise ValueError('MoE alignment outputs must not overlap inputs or each other')
    import_module('jittor_vllm.cuda_moe_alignment').launch(
        topk_ids, num_experts, block_size, sorted_token_ids, experts_ids,
        num_tokens_post_pad, maybe_expert_map)
    return None


def batched_moe_align_block_size(max_tokens_per_batch, block_size,
                                 expert_num_tokens, sorted_token_ids,
                                 experts_ids, num_tokens_post_pad):
    """Pinned CUDA batched layout ABI; counts must be in [0, max_tokens]."""
    tensors = (expert_num_tokens, sorted_token_ids, experts_ids, num_tokens_post_pad)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('batched MoE alignment requires native CUDA tensors')
    if any(t.device != expert_num_tokens.device for t in tensors):
        raise ValueError('batched MoE alignment tensors must share a CUDA device')
    if any(str(t.dtype).removeprefix('torch.') != 'int32' for t in tensors):
        raise ValueError('batched MoE alignment requires int32 counts and outputs')
    if any(len(t.shape) != 1 or not t.is_contiguous() for t in tensors):
        raise ValueError('batched MoE alignment requires contiguous vectors')
    if (type(max_tokens_per_batch) is not int or type(block_size) is not int
            or max_tokens_per_batch < 0 or block_size <= 0
            or max_tokens_per_batch > 2147483647 or block_size > 2147483647):
        raise ValueError('batched MoE alignment requires nonnegative max tokens and positive block size')
    experts = int(expert_num_tokens.shape[0])
    # The pinned Native kernel uses one 1024-thread BlockScan.
    if not 1 <= experts <= 1024:
        raise NotImplementedError('batched MoE alignment supports 1..1024 experts')
    capacity = experts * ((max_tokens_per_batch + block_size - 1) // block_size) * block_size
    if capacity > 2147483647:
        raise ValueError('batched MoE alignment capacity exceeds its int32 ABI')
    if (tuple(sorted_token_ids.shape) != (capacity,)
            or tuple(experts_ids.shape) != (capacity // block_size,)
            or tuple(num_tokens_post_pad.shape) != (1,)):
        raise ValueError('batched MoE alignment output shapes differ from the Native ABI')
    # restrict inputs/outputs: initialization must not erase counts or aliases.
    regions = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors]
    for i, (lo, hi) in enumerate(regions):
        for other_lo, other_hi in regions[:i]:
            if lo < hi and other_lo < other_hi and lo < other_hi and other_lo < hi:
                raise ValueError('batched MoE alignment tensors must not overlap')
    import_module('jittor_vllm.cuda_batched_moe_alignment').launch(
        max_tokens_per_batch, block_size, *tensors)
    return None


def register(torch_module):
    operators = (('topk_softplus_sqrt', _ROUTER_SCHEMA, topk_softplus_sqrt),
                 ('shuffle_rows', _SCHEMA, shuffle_rows),
                 ('moe_align_block_size', _ALIGN_SCHEMA, moe_align_block_size),
                 ('batched_moe_align_block_size', _BATCHED_SCHEMA, batched_moe_align_block_size))
    namespaces = vars(torch_module.ops).get('_namespaces', {})
    namespace = namespaces.get('_moe_C')
    if namespace is not None and any(name in vars(namespace).get('_ops', {}) for name, _, _ in operators):
        raise TransactionConflict('vLLM cannot replace an existing MoE operator')
    fragment = torch_module.library.Library('_moe_C', 'FRAGMENT')
    if not getattr(fragment, '_transactional_registry', False):
        raise RuntimeError('vLLM MoE registration requires an owned registry')
    for name, schema, implementation in operators:
        fragment.define(schema)
        fragment.impl(name, implementation)
    return tuple(name for name, _, _ in operators)
