"""Check PyTorch-compatible tiled BF16 and FP64 paged attention oracles."""
import os
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest

from jittor_vllm.triton_attn import _attn_update_inplace


def _tiled_bf16_reference(scores, values):
    tile_size, max_segments = 16, 16
    tile_count = (len(scores) + tile_size - 1) // tile_size
    span = ((tile_count + max_segments - 1) // max_segments) * tile_size
    parts = []
    for start in range(0, len(scores), span):
        maximum = -np.inf
        numerator = np.zeros(values.shape[-1], dtype=np.float64)
        denominator = 0.0
        stop = min(start + span, len(scores))
        for position in range(start, stop, tile_size):
            end = min(position + tile_size, stop)
            block = scores[position:end]
            updated_maximum = max(maximum, block.max())
            scale = np.exp(maximum - updated_maximum)
            weights = np.exp(block - updated_maximum)
            bits = weights.astype(np.float32).view(np.uint32)
            rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)
            numerator = numerator * scale + rounded @ values[position:end]
            denominator = denominator * scale + weights.sum()
            maximum = updated_maximum
        parts.append((maximum, denominator, numerator))

    maximum = max(local for local, _, _ in parts)
    weights = [np.exp(local - maximum) for local, _, _ in parts]
    return (sum(weight * numerator for weight, (_, _, numerator) in zip(weights, parts))
            / sum(weight * denominator for weight, (_, denominator, _) in zip(weights, parts)))


@pytest.mark.parametrize('warps,requests,length,dtype', [
    (warps, requests, length, dtype)
    for warps in (4, 8, 16)
    for requests, length in ((1, 1), (8, 17), (8, 64), (4, 257))
    for dtype in ('float32', 'bfloat16')
] + [(16, 1, 2049, 'bfloat16'), (16, 2, 2080, 'bfloat16'), (16, 4, 1025, 'bfloat16')])
def test_paged_attention_and_all_cache_bytes(warps, requests, length, dtype):
    if not jt.flags.use_cuda:
        pytest.skip('real CUDA execution required')
    rng=np.random.default_rng(189099)
    heads,kv_heads,dim,block_size=16,8,128,16
    pages=(length+block_size-1)//block_size
    table=rng.permutation(requests*pages).reshape(requests,pages).astype('int32')
    lengths=np.maximum(1,length-np.arange(requests,dtype='int32'))
    slots=table[np.arange(requests),(lengths-1)//block_size]*block_size+(lengths-1)%block_size
    query=rng.normal(size=(requests,heads,dim)).astype('float32')*.2
    key=rng.normal(size=(requests,kv_heads,dim)).astype('float32')*.2
    value=rng.normal(size=(requests,kv_heads,dim)).astype('float32')
    cache=rng.normal(size=(requests*pages,kv_heads,block_size,2*dim)).astype('float32')*.2
    if dtype == 'bfloat16':
        # Round the inputs independently before computing the FP64 oracle.
        for array in (query, key, value, cache):
            bits = array.view(np.uint32)
            bits[:] = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    expected_cache=cache.copy()
    for request,slot in enumerate(slots):
        expected_cache[slot//block_size,:,slot%block_size,:dim]=key[request]
        expected_cache[slot//block_size,:,slot%block_size,dim:]=value[request]
    expected=np.zeros_like(query,dtype='float64')
    for request,length_ in enumerate(lengths):
        positions=np.arange(length_)
        blocks=table[request,positions//block_size]
        for head in range(heads):
            keys=expected_cache[blocks,head//(heads//kv_heads),positions%block_size,:dim].astype('float64')
            values=expected_cache[blocks,head//(heads//kv_heads),positions%block_size,dim:].astype('float64')
            scores=keys@query[request,head].astype('float64')/np.sqrt(dim)
            if dtype == 'bfloat16' and os.environ.get('JITTOR_VLLM_GQA_DECODE_VEC', '1') == '0':
                expected[request,head] = _tiled_bf16_reference(scores, values)
            else:
                probabilities = np.exp(scores - np.max(scores))
                probabilities /= probabilities.sum()
                expected[request,head] = probabilities @ values
    operands = [jt.array(x).cast(dtype).cuda() for x in (query, key, value, cache)]
    operands.extend(jt.array(x).cuda() for x in (table, lengths, slots))
    with patch.dict(os.environ,{'JITTOR_VLLM_ATTN_KEY_WARPS':str(warps)}), \
            patch.object(jt,'code',wraps=jt.code) as submitted:
        result=_attn_update_inplace(*operands,1/np.sqrt(dim))
    kernels = [call.kwargs['cuda_src'] for call in submitted.call_args_list]
    if dtype == 'bfloat16':
        assert any(('decode_bf16_gqa_vec_' in source or 'decode_bf16_tiled<<<' in source)
                   for source in kernels)
    else:
        assert any('attn_key_warps<<<' in source for source in kernels)
    assert any('merge_segments' in source for source in kernels) == (dtype == 'bfloat16')
    assert result is not None
    result.sync(True)
    assert result.location()=='device'
    assert str(result.dtype).split('.')[-1] == dtype
    relative = 2**-8 if dtype == 'bfloat16' else 2e-5
    np.testing.assert_allclose(result.float32().numpy(), expected, atol=2e-6, rtol=relative)
    np.testing.assert_array_equal(operands[3].float32().numpy(), expected_cache)
