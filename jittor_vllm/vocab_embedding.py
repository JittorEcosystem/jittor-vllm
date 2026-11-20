"""vLLM private CUDA rank-local vocabulary lookup, without global Tensor patches."""
from importlib import import_module

import jittor as jt


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def _dtype(tensor):return str(tensor.dtype).removeprefix('torch.')


def vocab_parallel_embedding(out, input_ids, weight, org_vocab_start_index,
                             org_vocab_end_index, num_org_vocab_padding,
                             added_vocab_start_index, added_vocab_end_index):
    tensors=(out,input_ids,weight)
    if not _native_cuda() or any(not isinstance(t,jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('vocab_parallel_embedding requires native CUDA tensors')
    if any(t.device!=out.device for t in tensors):
        raise ValueError('vocab_parallel_embedding requires the same CUDA device')
    if _dtype(weight) not in ('float32','float16','bfloat16') or _dtype(out)!=_dtype(weight):
        raise NotImplementedError('vocab_parallel_embedding requires matching FP32/FP16/BF16 weights and output')
    if _dtype(input_ids) not in ('int32','int64'):
        raise ValueError('vocab_parallel_embedding input_ids must be int32 or int64')
    if len(input_ids.shape)!=1 or len(weight.shape)!=2 or tuple(out.shape)!=(input_ids.shape[0],weight.shape[1]):
        raise ValueError('vocab_parallel_embedding requires IDs[T],weight[R,H],output[T,H]')
    if not all(t.is_contiguous() for t in tensors):
        raise NotImplementedError('vocab_parallel_embedding requires contiguous tensors')
    bounds=(org_vocab_start_index,org_vocab_end_index,num_org_vocab_padding,
            added_vocab_start_index,added_vocab_end_index)
    if any(type(n)is not int for n in bounds):
        raise TypeError('vocab_parallel_embedding shard metadata must be integers')
    start,end,padding,added_start,added_end=bounds
    if min(start,padding,added_start)<0 or end<start or added_end<added_start:
        raise ValueError('vocab_parallel_embedding invalid shard ranges')
    if (int(weight.shape[1])<=0 or end-start+padding+added_end-added_start>weight.shape[0]):
        raise ValueError('vocab_parallel_embedding shard exceeds weight rows')
    if int(input_ids.shape[0])==0:
        return None
    # Same allocation/byte-copy semantics as the Native restrict kernel.
    # Input IDs, weights and output must not overlap; callers own metadata.
    import_module('jittor_vllm.cuda_vocab_embedding').launch(
        out,input_ids,weight,start,end,padding,added_start,added_end)
    return None
