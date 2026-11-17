"""Key-sharded attention matches an independent FP64 paged-cache oracle."""
import os
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest

from jittor_vllm.triton_attn import _attn_update_inplace


@pytest.mark.parametrize('warps', [4,8,16])
@pytest.mark.parametrize('requests,length', [(1,1),(8,17),(8,64),(4,257)])
def test_paged_attention_and_all_cache_bytes(warps,requests,length):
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
            probabilities=np.exp(scores-np.max(scores));probabilities/=probabilities.sum()
            expected[request,head]=probabilities@values
    operands=[jt.array(x).cuda() for x in [query,key,value,cache,table,lengths,slots]]
    with patch.dict(os.environ,{'JITTOR_VLLM_ATTN_KEY_WARPS':str(warps)}), \
            patch.object(jt,'code',wraps=jt.code) as submitted:
        result=_attn_update_inplace(*operands,1/np.sqrt(dim))
    assert 'attn_key_warps<<<' in submitted.call_args.kwargs['cuda_src']
    assert result is not None
    result.sync(True)
    assert result.location()=='device'
    np.testing.assert_allclose(result.numpy(),expected,atol=2e-6,rtol=2e-5)
    np.testing.assert_array_equal(operands[3].numpy(),expected_cache)
