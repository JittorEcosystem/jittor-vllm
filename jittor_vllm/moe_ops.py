"""CUDA bindings for vLLM's private MoE layout and reduction ABIs."""
from importlib import import_module

import jittor as jt
from jittor.compat.transaction import TransactionConflict

from .moe_router import topk_softplus_sqrt
from .moe_permute import OPERATORS as _PERMUTE_OPERATORS
from .moe_sigmoid import SCHEMA as TOPK_SIGMOID_SCHEMA, topk_sigmoid
from .fp32_grouped_topk import SCHEMA as GROUPED_TOPK_SCHEMA, grouped_topk
from .lora_moe_ops import SCHEMA as LORA_ALIGN_SCHEMA, moe_lora_align_block_size

_SCHEMA = 'shuffle_rows(Tensor input_tensor, Tensor dst2src_map, Tensor! output_tensor) -> ()'
_BATCHED_SCHEMA = ('batched_moe_align_block_size(int max_tokens_per_batch, int block_size, '
                   'Tensor expert_num_tokens, Tensor! sorted_token_ids, '
                   'Tensor! experts_ids, Tensor! num_tokens_post_pad) -> ()')

_ALIGN_SCHEMA = ('moe_align_block_size(Tensor topk_ids, int num_experts, int block_size, '
                 'Tensor! sorted_token_ids, Tensor! experts_ids, '
                 'Tensor! num_tokens_post_pad, Tensor? maybe_expert_map) -> ()')

_SUM_SCHEMA = ('moe_sum(Tensor input, Tensor! output, Tensor? topk_ids=None, '
               'Tensor? expert_map=None) -> ()')

_TOPK_SOFTMAX_SCHEMA = ('topk_softmax(Tensor! topk_weights, Tensor! topk_indices, '
                        'Tensor! token_expert_indices, Tensor gating_output, '
                        'bool renormalize, Tensor? bias, Tensor? is_padding) -> ()')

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


def moe_sum(input, output, topk_ids=None, expert_map=None):
    """Dense output, ordered FP32 accumulation; optional pad-aware routes.

    With a map, nonnegative route IDs must index that map, as in Native.
    Input/output restrict regions must not overlap; no input copy is made.
    """
    tensors = (input, output)
    if topk_ids is not None:
        tensors += (topk_ids,)
        if expert_map is not None:
            tensors += (expert_map,)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('moe_sum requires native CUDA tensors')
    if any(t.device != input.device for t in tensors):
        raise ValueError('moe_sum tensors must share a CUDA device')
    dtype = str(input.dtype).removeprefix('torch.')
    if dtype not in ('float16', 'bfloat16', 'float32') or str(output.dtype).removeprefix('torch.') != dtype:
        raise NotImplementedError('moe_sum requires matching FP16/BF16/FP32 input and output')
    if (len(input.shape) != 3 or len(output.shape) != 2
            or tuple(output.shape) != (input.shape[0], input.shape[2])):
        raise ValueError('moe_sum requires [tokens,topk,hidden] and [tokens,hidden]')
    if not output.is_contiguous():
        raise ValueError('moe_sum expects a contiguous output')
    if topk_ids is not None:
        if tuple(topk_ids.shape) != tuple(input.shape[:2]):
            raise ValueError('moe_sum: topk_ids must have shape [num_tokens, topk]')
        if str(topk_ids.dtype).removeprefix('torch.') not in ('int32', 'int64'):
            raise ValueError('moe_sum topk_ids must be int32/int64')
        if expert_map is not None and (len(expert_map.shape) != 1
                or not expert_map.is_contiguous()
                or str(expert_map.dtype).removeprefix('torch.') != 'int32'):
            raise ValueError('moe_sum expert_map must be a contiguous int32 vector')
    # Bound each actual strided read region, rather than numel * itemsize.
    if any(any(s < 0 for s in t.stride()) for t in tensors):
        raise NotImplementedError('moe_sum does not support negative strides')
    lo = output.data_ptr()
    hi = lo + output.numel() * output.element_size()
    for source in (t for t in tensors if t is not output):
        if source.numel():
            start = source.data_ptr()
            end = start + (1 + sum((int(n)-1)*int(s)
                                  for n, s in zip(source.shape, source.stride()))) * source.element_size()
            if lo < hi and lo < end and start < hi:
                raise ValueError('moe_sum output must not overlap input or routing metadata')
    if output.numel():
        import_module('jittor_vllm.cuda_moe_sum').launch(input, output, topk_ids, expert_map)
    return None


def _moe_sum_meta(input, output, topk_ids=None, expert_map=None):
    """Describe the caller-output mutation without reading tensor values.

    The reduction returns nothing and preserves every argument's shape,
    strides, dtype, device, storage and alias relationships.
    """
    return None


def topk_softmax(topk_weights, topk_indices, token_expert_indices,
                 gating_output, renormalize, bias, is_padding):
    """Default MoE softmax router; preserve pinned Native selection semantics."""
    outputs = (topk_weights, topk_indices, token_expert_indices)
    tensors = outputs + (gating_output,)
    if bias is not None:
        tensors += (bias,)
    if is_padding is not None:
        tensors += (is_padding,)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('topk_softmax requires native CUDA tensors')
    if any(t.device != gating_output.device for t in tensors):
        raise ValueError('topk_softmax tensors must share a CUDA device')
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('topk_softmax requires contiguous tensors')
    dtype = lambda t: str(t.dtype).removeprefix('torch.')
    if dtype(gating_output) not in ('float32', 'float16', 'bfloat16'):
        raise NotImplementedError('topk_softmax logits require FP32/FP16/BF16')
    if dtype(topk_weights) != 'float32' or dtype(token_expert_indices) != 'int32':
        raise ValueError('topk_softmax weights/source rows require FP32/int32')
    if dtype(topk_indices) not in ('int32', 'int64'):
        raise NotImplementedError('topk_softmax expert IDs require int32/int64')
    if len(gating_output.shape) != 2 or len(topk_weights.shape) != 2:
        raise ValueError('topk_softmax logits and outputs must be matrices')
    rows, experts = (int(n) for n in gating_output.shape)
    k = int(topk_weights.shape[1])
    shape = (rows, k)
    if not 1 <= experts <= 1024 or not 1 <= k <= min(experts, 32):
        raise NotImplementedError('topk_softmax supports 1..1024 experts and TopK up to 32')
    if (any(tuple(t.shape) != shape for t in outputs)
            or rows * max(k, experts) > 2147483647):
        raise ValueError('topk_softmax output shape or int32 capacity differs from Native ABI')
    if bias is not None and (dtype(bias) != 'float32' or tuple(bias.shape) != (experts,)):
        raise ValueError('topk_softmax bias must be an FP32 expert vector')
    if is_padding is not None and (dtype(is_padding) != 'bool' or tuple(is_padding.shape) != (rows,)):
        raise ValueError('topk_softmax padding must be a bool row vector')
    if type(renormalize) is not bool:
        raise TypeError('topk_softmax renormalize must be bool')
    regions = [(t.data_ptr(), t.data_ptr()+t.numel()*t.element_size()) for t in tensors]
    for i in range(3):
        lo, hi = regions[i]
        if any(i != j and lo < hi and a < b and lo < b and a < hi
               for j, (a, b) in enumerate(regions)):
            raise ValueError('topk_softmax outputs must not overlap inputs or other outputs')
    if bias is not None:
        torch = import_module('torch')
        if not bool(torch.isfinite(bias).all().item()):
            raise NotImplementedError('topk_softmax requires finite correction bias')
    if rows:
        # The opaque kernel writes caller storage outside the lazy graph.
        # Complete pre-existing clones/consumers before those writes.
        jt.sync_all(True)
        import_module('jittor_vllm.cuda_topk_softmax').launch(
            *outputs, gating_output, renormalize, bias, is_padding)
    return None


def register(torch_module):
    operators = (('topk_softplus_sqrt', _ROUTER_SCHEMA, topk_softplus_sqrt),
                 ('shuffle_rows', _SCHEMA, shuffle_rows),
                 ('moe_lora_align_block_size', LORA_ALIGN_SCHEMA, moe_lora_align_block_size),
                 ('moe_align_block_size', _ALIGN_SCHEMA, moe_align_block_size),
                 ('batched_moe_align_block_size', _BATCHED_SCHEMA, batched_moe_align_block_size),
                 ('moe_sum', _SUM_SCHEMA, moe_sum),
                 ('topk_softmax', _TOPK_SOFTMAX_SCHEMA, topk_softmax),
                 ('topk_sigmoid', TOPK_SIGMOID_SCHEMA, topk_sigmoid),
                 ('grouped_topk', GROUPED_TOPK_SCHEMA, grouped_topk)) + _PERMUTE_OPERATORS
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
        if name == "moe_sum":
            fragment.impl(name, _moe_sum_meta, "Meta")
    return tuple(name for name, _, _ in operators)
