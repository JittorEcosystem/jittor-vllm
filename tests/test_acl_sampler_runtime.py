"""Original V1 logprob gather on actual source-current CPU Tensors.

This validates eager metadata consumption, not Dynamo graph compilation or ACL.
"""
import hashlib
import inspect

import pytest
import torch
import jittor as jt
from vllm.v1.sample.sampler import Sampler

pytestmark = pytest.mark.runtime

@pytest.mark.parametrize('batch',[1,2,3])
@pytest.mark.parametrize('topk',[0,1,3])
def test_original_vllm_gather_logprobs_real_tensors(batch,topk):
    assert hashlib.sha256(open(inspect.getfile(Sampler),'rb').read()).hexdigest()=='f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216'
    values=[[0.,-1.,-2.,-3.],[3.,2.,1.,0.],[-2.,3.,1.,0.]][:batch]
    selected=[1,2,0][:batch]
    x=torch.tensor(values,dtype=torch.float32,device='cpu')
    ids=torch.tensor(selected,dtype=torch.int64,device='cpu')
    out=Sampler.gather_logprobs(x,topk,ids)
    ordered=[sorted(range(4),key=lambda j:row[j],reverse=True)[:topk]for row in values]
    expected_indices=[[i]+k for i,k in zip(selected,ordered)]
    expected_values=[[row[i]]+[row[k]for k in kk]for row,i,kk in zip(values,selected,ordered)]
    assert out.logprob_token_ids.tolist()==expected_indices
    assert out.logprobs.tolist()==expected_values
    assert out.selected_token_ranks.tolist()==[sum(v>=row[i]for v in row)for row,i in zip(values,selected)]
    assert out.logprob_token_ids.dtype==torch.int32
    assert x._dynamo_unbacked_indices=={0}
    assert x._has_dynamo_dim_marking
    assert int(jt.core.backend_fallback_count())==0

