"""Multimodal embedding write for the pinned Jittor CUDA frontend."""

import numpy as np

from jittor.compat.transaction import set_attr


def patch_qwen3_vl(module):
    """Adapt Qwen3-VL's embedding write and host position-id assembly."""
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

    def rot_pos_emb(self, grid_thw):
        # The upstream path concatenates CPU position IDs into a pinned CPU
        # tensor.  Inside a CUDA model call, Jittor's generic cat may allocate
        # its temporary on CUDA before copying to that host tensor.  Assemble
        # this small host metadata array on the host, then perform the same
        # explicit transfer to the vision module's device.
        max_grid_size = max(max(h, w) for _, h, w in grid_thw)
        host_ids = []
        for t, h, w in grid_thw:
            ids = self.rot_pos_ids(h, w, self.spatial_merge_size).cpu().numpy()
            host_ids.append(ids if t == 1 else np.tile(ids, (t, 1)))
        pos_ids = torch.from_numpy(np.concatenate(host_ids, axis=0)).to(
            self.device)
        cos, sin = self.rotary_pos_emb.get_cos_sin(max_grid_size)
        return cos[pos_ids].flatten(1), sin[pos_ids].flatten(1)

    set_attr(module.Qwen3_VisionTransformer, "rot_pos_emb", rot_pos_emb)
    set_attr(module, "_jittor_mm_index_copy", True)
    return True


PATCHES = {"vllm.model_executor.models.qwen3_vl": patch_qwen3_vl}
