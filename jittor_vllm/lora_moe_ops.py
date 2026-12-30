"""Pinned vLLM LoRA-specific MoE alignment ABI; no general Tensor patch."""
from importlib import import_module

import jittor as jt

SCHEMA = ('moe_lora_align_block_size(Tensor topk_ids, Tensor token_lora_mapping, '
          'int num_experts, int block_size, int max_loras, '
          'int max_num_tokens_padded, int max_num_m_blocks, '
          'Tensor! sorted_token_ids, Tensor! experts_ids, Tensor! num_tokens_post_pad, '
          'Tensor! adapter_enabled, Tensor! lora_ids, Tensor? maybe_expert_map) -> ()')


from ._guards import (
    check_disjoint_outputs,
    core_nn_op,
    dtype_name,
    native_cuda,
    require_native_cuda_tensors,
)


def _native_cuda():
    return native_cuda(jt)


def moe_lora_align_block_size(topk_ids, token_lora_mapping, num_experts, block_size,
                             max_loras, max_num_tokens_padded, max_num_m_blocks,
                             sorted_token_ids, experts_ids, num_tokens_post_pad,
                             adapter_enabled, lora_ids, maybe_expert_map):
    inputs = (topk_ids, token_lora_mapping, adapter_enabled, lora_ids)
    if maybe_expert_map is not None:
        inputs += (maybe_expert_map,)
    outputs = (sorted_token_ids, experts_ids, num_tokens_post_pad)
    tensors = inputs + outputs
    require_native_cuda_tensors(tensors, 'LoRA MoE alignment requires native CUDA tensors',
        'LoRA MoE alignment requires one CUDA device', native_cuda_fn=_native_cuda, jittor_module=jt)
    if dtype_name(topk_ids) not in ('int32', 'int64'):
        raise NotImplementedError('LoRA MoE routes must be int32/int64')
    if any(dtype_name(t) != 'int32' for t in tensors[1:]):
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
    check_disjoint_outputs(outputs, inputs, 'LoRA MoE alignment outputs must not overlap inputs or each other')
    core_fn = core_nn_op('moe_grouped_align_block_size', jt)
    if (core_fn is not None
            and dtype_name(topk_ids) == 'int32'
            and not any(getattr(t, 'requires_grad', False) for t in tensors)
            and all(callable(getattr(t, 'copy_', None)) for t in outputs)):
        enabled_slice = adapter_enabled[:max_loras]
        active_slice = lora_ids[:max_loras + 1]
        s_ids, e_ids, totals = core_fn(
            topk_ids,
            token_lora_mapping,
            num_experts,
            block_size,
            max_loras,
            enabled_groups=enabled_slice,
            active_groups=active_slice,
            expert_map=maybe_expert_map,
        )
        torch = import_module('torch')
        dev = topk_ids.device
        slot_ids = torch.arange(max_loras, dtype=torch.int32, device=dev).reshape(max_loras, 1)
        active_mask = (enabled_slice != 0) & (active_slice.reshape(1, -1) == slot_ids).any(dim=1)
        if max_num_tokens_padded > 0:
            s_len = int(s_ids.shape[1])
            if s_len == 0:
                s_padded = torch.full((max_loras, max_num_tokens_padded), n, dtype=torch.int32, device=dev)
            elif s_len < max_num_tokens_padded:
                s_pad = torch.full((max_loras, max_num_tokens_padded - s_len), n, dtype=torch.int32, device=dev)
                s_padded = torch.cat([s_ids, s_pad], dim=1)
            elif s_len > max_num_tokens_padded:
                s_padded = s_ids[:, :max_num_tokens_padded]
            else:
                s_padded = s_ids
            sorted_2d = sorted_token_ids.reshape(max_loras, max_num_tokens_padded)
            sorted_token_ids.copy_(
                torch.where(active_mask.reshape(max_loras, 1), s_padded, sorted_2d).reshape(-1)
            )
        if max_num_m_blocks > 0:
            e_len = int(e_ids.shape[1])
            if e_len == 0:
                e_padded = torch.full((max_loras, max_num_m_blocks), -1, dtype=torch.int32, device=dev)
            elif e_len < max_num_m_blocks:
                e_pad = torch.full((max_loras, max_num_m_blocks - e_len), -1, dtype=torch.int32, device=dev)
                e_padded = torch.cat([e_ids, e_pad], dim=1)
            elif e_len > max_num_m_blocks:
                e_padded = e_ids[:, :max_num_m_blocks]
            else:
                e_padded = e_ids
            experts_2d = experts_ids.reshape(max_loras, max_num_m_blocks)
            experts_ids.copy_(
                torch.where(active_mask.reshape(max_loras, 1), e_padded, experts_2d).reshape(-1)
            )
        num_tokens_post_pad.copy_(torch.where(active_mask, totals, num_tokens_post_pad))
        return None
    # External stores must follow pending lazy consumers of the caller's outputs.
    # Also orders repeated calls after routing/enable-state updates.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_lora_moe_alignment').launch(
        topk_ids, token_lora_mapping, num_experts, block_size, max_loras,
        max_num_tokens_padded, max_num_m_blocks, *outputs,
        adapter_enabled, lora_ids, maybe_expert_map)
    return None
