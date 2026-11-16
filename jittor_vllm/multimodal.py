"""Multimodal embedding write for the pinned Jittor CUDA frontend."""

import numpy as np

from jittor.compat.transaction import set_attr


def patch_qwen3_vl(module):
    """Use integer rows when Jittor's CUDA boolean index cannot compile."""
    if getattr(module, "_jittor_mm_index_copy", False):
        return False

    import torch
    from vllm.model_executor.models.utils import _flatten_embeddings

    original = module._merge_multimodal_embeddings

    def merge(inputs_embeds, multimodal_embeddings, is_multimodal):
        if len(multimodal_embeddings) == 0:
            return inputs_embeds
        if (inputs_embeds.ndim != 2 or is_multimodal.ndim != 1
                or inputs_embeds.device.type != "cuda"
                or is_multimodal.dtype != torch.bool
                or is_multimodal.numel() != inputs_embeds.shape[0]):
            return original(inputs_embeds, multimodal_embeddings, is_multimodal)

        flat = _flatten_embeddings(multimodal_embeddings)
        rows = np.flatnonzero(is_multimodal.detach().cpu().numpy()).astype(np.int64)
        if len(rows) != len(flat):
            raise ValueError(
                f"Attempted to assign {len(flat)} multimodal tokens "
                f"to {len(rows)} placeholders"
            )
        index = torch.tensor(rows, device=inputs_embeds.device)
        inputs_embeds.index_copy_(0, index, flat.to(dtype=inputs_embeds.dtype))
        return inputs_embeds

    set_attr(module, "_merge_multimodal_embeddings", merge)
    set_attr(module, "_jittor_mm_index_copy", True)
    return True


PATCHES = {"vllm.model_executor.models.qwen3_vl": patch_qwen3_vl}
