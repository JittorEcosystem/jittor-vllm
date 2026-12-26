"""Original grammar worker, actual masks and real logit allocations."""
import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm.v1.worker.gpu.input_batch import InputBatch,InputBuffers

pytestmark=pytest.mark.runtime


def batch():
    b=InputBatch.make_dummy(2,2,InputBuffers(2,2,torch.device('cpu')))
    b.req_ids=['a','b'];return b


def test_actual_grammar_masks_reorder_requests_and_signed_bit31():
    b=batch();worker=StructuredOutputsWorker(2,33,torch.device('cpu'),1,1)
    logits=torch.arange(66,dtype=torch.float32,device='cpu').reshape(2,33)
    original=logits.clone()
    masks=np.array([[-2147483647,1],[2,0]],dtype=np.int32)
    worker.apply_grammar_bitmask(logits,b,['b','a'],masks)
    assert torch.isfinite(logits[0]).nonzero().flatten().tolist()==[1]
    assert torch.isfinite(logits[1]).nonzero().flatten().tolist()==[0,31,32]
    assert float(logits[1,31])==float(original[1,31]) and float(logits[0,1])==1.
    assert worker.logits_indices.tolist()==[1,0]


def test_all_allowed_warmup_mask_preserves_real_logits_without_provider_bypass():
    b=batch();worker=StructuredOutputsWorker(2,33,torch.device('cpu'),1,1)
    logits=torch.arange(66,dtype=torch.float32,device='cpu').reshape(2,33)
    worker.apply_grammar_bitmask(logits,b,['a','b'],np.full((2,2),-1,dtype=np.int32))
    assert logits.flatten().tolist()==list(range(66))
    assert worker.grammar_bitmask.tolist()==[[-1,-1],[-1,-1]]


def test_wrong_grammar_source_is_refused_before_logit_mutation():
    b=batch();worker=StructuredOutputsWorker(2,33,torch.device('cpu'),1,1)
    logits=torch.ones(2,33,device='cpu')
    with pytest.raises(ValueError):worker.apply_grammar_bitmask(logits,b,['a','b'],np.ones((2,2),dtype=np.float32))
    assert logits.tolist()==[[1.]*33]*2
