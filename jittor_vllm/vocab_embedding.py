"""Bounded CUDA binding for the pinned vLLM vocabulary-shard copy ABI.

Reference csrc/libtorch_stable/vocab_parallel_embedding_kernels.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
c0fecb062b43fe33c024b01a88524a276ad2bae76f2a5a1fbc99e5d6e63dcd2b.
The reference is Apache-2.0, Copyright contributors to the vLLM project.
"""
from importlib import import_module

import jittor as jt

SCHEMA = ('vocab_parallel_embedding(Tensor! out, Tensor input_ids, Tensor weight, '
          'int org_vocab_start_index, int org_vocab_end_index, '
          'int num_org_vocab_padding, int added_vocab_start_index, '
          'int added_vocab_end_index) -> ()')


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def embedding(out, input_ids, weight, org_vocab_start_index,
              org_vocab_end_index, num_org_vocab_padding,
              added_vocab_start_index, added_vocab_end_index):
    tensors = (out, input_ids, weight)
    if not _native_cuda():
        if getattr(getattr(jt, 'compiler', None), 'has_acl', 0) and all(isinstance(t, jt.Var) for t in tensors):
            if not out.numel():
                return None
            x = input_ids.cast('int64')
            org_mask = (x >= org_vocab_start_index) & (x < org_vocab_end_index)
            added_mask = (x >= added_vocab_start_index) & (x < added_vocab_end_index)
            added_offset = (
                added_vocab_start_index
                - (org_vocab_end_index - org_vocab_start_index)
                - num_org_vocab_padding
            )
            valid_offset = (org_vocab_start_index * org_mask.cast('int64')) + (
                added_offset * added_mask.cast('int64')
            )
            valid = org_mask | added_mask
            idx = valid.cast('int64') * (x - valid_offset)
            gathered = weight[idx]
            res = jt.ternary(valid.unsqueeze(-1), gathered, jt.zeros_like(gathered))
            out.update(res)
            return None
        raise NotImplementedError('vocab embedding requires native CUDA tensors')
    if any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('vocab embedding requires native CUDA tensors')
    if any(t.device != out.device for t in tensors):
        raise ValueError('vocab embedding tensors must share a CUDA device')
    dtype = str(weight.dtype).removeprefix('torch.')
    if dtype not in ('float16', 'bfloat16', 'float32') or str(out.dtype).removeprefix('torch.') != dtype:
        raise NotImplementedError('vocab embedding requires matching FP16/BF16/FP32 data')
    if str(input_ids.dtype).removeprefix('torch.') not in ('int32', 'int64'):
        raise ValueError('vocab embedding ids must be int32/int64')
    if (len(weight.shape) != 2 or len(out.shape) != 2 or len(input_ids.shape) != 1
            or out.shape[0] != input_ids.numel() or out.shape[1] != weight.shape[1]):
        raise ValueError('vocab embedding requires weight [V,H], ids [T], out [T,H]')
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('vocab embedding requires contiguous tensors')
    metadata = (org_vocab_start_index, org_vocab_end_index, num_org_vocab_padding,
                added_vocab_start_index, added_vocab_end_index)
    # Adapter-only safety guards: Native does not validate metadata capacity.
    # Check with Python integers before narrowing or computing device addresses.
    if any(type(v) is not int or not 0 <= v <= 2**63-1 for v in metadata):
        raise ValueError('vocab embedding metadata must be nonnegative int64 integers')
    org_rows = org_vocab_end_index - org_vocab_start_index
    added_rows = added_vocab_end_index - added_vocab_start_index
    if (org_rows < 0 or added_rows < 0 or org_rows > int(weight.shape[0])
            or (added_rows and org_rows + num_org_vocab_padding + added_rows > int(weight.shape[0]))
            or org_rows + num_org_vocab_padding > 2**63-1):
        raise ValueError('vocab embedding metadata exceeds weight row capacity')
    if input_ids.numel() and int(weight.shape[1]) == 0:
        raise ValueError('vocab embedding nonempty ids require a positive hidden dimension')
    programs = ((int(weight.shape[1]) + 255) // 256) * int(out.shape[0])
    if programs > 2**31-1:
        raise ValueError('vocab embedding launch exceeds CUDA grid capacity')
    if out.numel():
        start = out.data_ptr()
        end = start + out.numel() * out.element_size()
        for source in (input_ids, weight):
            if not source.numel():
                continue
            lo = source.data_ptr()
            hi = lo + source.numel() * source.element_size()
            if start < hi and lo < end:
                raise ValueError('vocab embedding output must not overlap inputs')
    if not out.numel():
        return None
    # Triton writes caller storage externally; complete pending old readers.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_vocab_embedding').launch(
        out, input_ids, weight, *metadata)
    return None
