"""Actual CPU snapshots retain upstream output conversion semantics."""
import pytest
import numpy as np
import torch
from vllm.v1.outputs import ModelRunnerOutput,LogprobsTensors
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from jittor_vllm.trace_cpu_output import SynchronousOutput,CPUFence,method_source

pytestmark=pytest.mark.runtime


def t(x,dtype=torch.int64):return torch.tensor(x,dtype=dtype,device='cpu')


def sample():
    scores=LogprobsTensors(t([[3,1],[2,0]]),t([[-.5,-1.],[-.7,-2.]],torch.float32),t([1,2]))
    return SamplerOutput(t([[3,4],[2,1]]),scores,t([0,0],torch.int32),t([1,1],torch.int32),t([0,0],torch.int32))


def test_cpu_output_uses_original_get_output_and_independent_real_snapshots():
    source=sample();count=t([1,1],torch.int32)
    model=ModelRunnerOutput(req_ids=['a','b'],req_id_to_index={'a':0,'b':1},sampled_token_ids=None,prompt_logprobs_dict={})
    publication=SynchronousOutput(model,source,count)
    assert type(publication.copy_event)is CPUFence and publication.copy_event.backend=='cpu'
    source.sampled_token_ids.fill_(99);source.logprobs_tensors.logprobs.fill_(5.);count.zero_()
    actual=publication.get_output()
    assert actual is model and actual.sampled_token_ids==[[3],[2]]
    np.testing.assert_array_equal(actual.logprobs.logprobs,np.array([[-.5,-1.],[-.7,-2.]],dtype=np.float32))
    assert actual.logprobs.sampled_token_ranks.tolist()==[1,2]
    assert actual.num_nans_in_logits=={'a':0,'b':0}


def test_unsupported_ep_output_not_silently_dropped():
    model=ModelRunnerOutput(req_ids=['a','b'],req_id_to_index={'a':0,'b':1},sampled_token_ids=None,prompt_logprobs_dict={})
    with pytest.raises(NotImplementedError):SynchronousOutput(model,sample(),t([1,1],torch.int32),check_ep_fault=True)


def test_cpu_publication_ast_refuses_changed_stream_arguments():
    from importlib import metadata
    from pathlib import Path
    source=Path(metadata.distribution('vllm').locate_file('vllm/v1/worker/gpu/model_runner.py')).read_bytes()
    method_source(source,'original.py')
    with pytest.raises(RuntimeError,match='stream arguments'):method_source(source.replace(b'main_stream=self.main_stream',b'main_stream=self.other_stream'),'changed.py')


def test_invalid_output_counts_rejected_instead_of_silently_trimming():
    model=ModelRunnerOutput(req_ids=['a','b'],req_id_to_index={'a':0,'b':1},sampled_token_ids=None,prompt_logprobs_dict={})
    with pytest.raises(ValueError):SynchronousOutput(model,sample(),t([-1,1],torch.int32))
