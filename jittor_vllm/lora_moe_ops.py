"""Pinned vLLM LoRA-specific MoE alignment ABI; no general Tensor patch."""
from importlib import import_module

import jittor as jt

SCHEMA = ('moe_lora_align_block_size(Tensor topk_ids, Tensor token_lora_mapping, '
          'int num_experts, int block_size, int max_loras, '
          'int max_num_tokens_padded, int max_num_m_blocks, '
          'Tensor! sorted_token_ids, Tensor! experts_ids, Tensor! num_tokens_post_pad, '
          'Tensor! adapter_enabled, Tensor! lora_ids, Tensor? maybe_expert_map) -> ()')


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def moe_lora_align_block_size(topk_ids, token_lora_mapping, num_experts, block_size,
                             max_loras, max_num_tokens_padded, max_num_m_blocks,
                             sorted_token_ids, experts_ids, num_tokens_post_pad,
                             adapter_enabled, lora_ids, maybe_expert_map):
    inputs = (topk_ids, token_lora_mapping, adapter_enabled, lora_ids)
    if maybe_expert_map is not None:
        inputs += (maybe_expert_map,)
    outputs = (sorted_token_ids, experts_ids, num_tokens_post_pad)
    tensors = inputs + outputs
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('LoRA MoE alignment requires native CUDA tensors')
    if any(t.device != topk_ids.device for t in tensors):
        raise ValueError('LoRA MoE alignment requires one CUDA device')
    if str(topk_ids.dtype).removeprefix('torch.') not in ('int32', 'int64'):
        raise NotImplementedError('LoRA MoE routes must be int32/int64')
    if any(str(t.dtype).removeprefix('torch.') != 'int32' for t in tensors[1:]):
        raise ValueError('LoRA MoE metadata and outputs must be int32')
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError('LoRA MoE alignment requires contiguous tensors')
    if (len(topk_ids.shape) != 2 or int(topk_ids.shape[1]) < 1
            or any(len(t.shape) != 1 for t in tensors[1:])):
        raise ValueError('LoRA MoE alignment requires [tokens,topk] routes and vectors')
    if type(num_experts) is not int or not 1 <= num_experts <= 992:
        raise NotImplementedError('LoRA MoE alignment supports 1..992 experts')
    if type(max_loras) is not int or not 1 <= max_loras <= 64:
        raise NotImplementedError('LoRA MoE alignment supports 1..64 slots')
    if (any(type(x) is not int for x in (block_size, max_num_tokens_padded, max_num_m_blocks))
            or not 1 <= block_size <= 2147483647):
        raise ValueError('LoRA MoE alignment requires positive int32 block size and integer capacities')
    n = topk_ids.numel()
    minimum = min(n + num_experts * (block_size - 1), n * block_size)
    if (not minimum <= max_num_tokens_padded <= 2147483647
            or n > 2147483647 or max_loras * max_num_tokens_padded > 2147483647
            or max_num_m_blocks != (max_num_tokens_padded + block_size - 1) // block_size
            or tuple(token_lora_mapping.shape) != (int(topk_ids.shape[0]),)
            or tuple(sorted_token_ids.shape) != (max_loras * max_num_tokens_padded,)
            or tuple(experts_ids.shape) != (max_loras * max_num_m_blocks,)
            or tuple(num_tokens_post_pad.shape) != (max_loras,)
            or int(adapter_enabled.shape[0]) < max_loras
            or int(lora_ids.shape[0]) < max_loras + 1
            or (maybe_expert_map is not None and tuple(maybe_expert_map.shape) != (num_experts,))):
        raise ValueError('LoRA MoE alignment shapes/capacities differ from the pinned ABI')
    # Native restrict buffers: do not initialize over a route/map or another output.
    spans = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors]
    for i in range(len(inputs), len(tensors)):
        lo, hi = spans[i]
        if any(i != j and lo < hi and a < b and lo < b and a < hi
               for j, (a, b) in enumerate(spans)):
            raise ValueError('LoRA MoE alignment outputs must not overlap inputs or each other')
    # External stores must follow pending lazy consumers of the caller's outputs.
    # Also orders repeated calls after routing/enable-state updates.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_lora_moe_alignment').launch(
        topk_ids, token_lora_mapping, num_experts, block_size, max_loras,
        max_num_tokens_padded, max_num_m_blocks, *outputs,
        adapter_enabled, lora_ids, maybe_expert_map)
    return None
