"""Real Host Tensor transport and ACL-route refusal tests; no ACL execution.

Configuration projections check policy, not hardware availability. No SDK is
loaded and no CPU Tensor is represented as an ACL Tensor.
"""
import ast
import copy
from importlib import metadata
from pathlib import Path
import os
import numpy as np
import pytest
import torch
import jittor as jt
from jittor_vllm import trace_acl_engine as engine, trace_replay as api

pytestmark = pytest.mark.runtime


def t(x, dtype=torch.int64):
    return torch.tensor(x, dtype=dtype, device='cpu')


@pytest.fixture
def policy_config():
    from vllm.engine.arg_utils import EngineArgs
    from jittor_vllm.trace_cpu_engine import WORKER
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    config = EngineArgs(model=os.environ['JITTOR_TRACE_OPT_MODEL'], dtype='float32',
        max_model_len=32, max_num_seqs=2, max_num_batched_tokens=32,
        enforce_eager=True, compilation_config={'mode':0}, async_scheduling=False,
        enable_prefix_caching=False, enable_trace_replay=True, worker_cls=WORKER,
        distributed_executor_backend='uni', kv_cache_memory_bytes=64*1024**2).create_engine_config()
    # Only policy fields are projected. require_config below still refuses
    # this actual CPU Core, regardless of these configuration values.
    config = copy.copy(config)
    for name in ('model_config', 'parallel_config', 'device_config', 'attention_config'):
        setattr(config, name, copy.copy(getattr(config, name)))
    config.model_config.model = 'facebook/opt-125m'
    config.model_config.model_weights = ''
    config.model_config.hf_config_path = None
    config.parallel_config.worker_cls = engine.WORKER
    config.parallel_config.disable_custom_all_reduce = True
    config.device_config.device_type = 'cuda'
    config.attention_config.backend = AttentionBackendEnum.CUSTOM
    return config


def test_policy_is_not_hardware_attestation(policy_config, monkeypatch):
    assert engine.require_policy(policy_config, torch)
    monkeypatch.setenv(engine.FLAG, '1')
    monkeypatch.delenv('JITTOR_VLLM_TRACE_CPU_ENGINE')
    for k,v in {'JT_BACKEND':'acl', 'JITTOR_VLLM_PLATFORM':'acl',
                'VLLM_USE_V2_MODEL_RUNNER':'1','VLLM_ENABLE_V1_MULTIPROCESSING':'0',
                'JT_AUTO_GRAPH_REPLAY':'0', 'JITTOR_VLLM_ACL_PHYSICAL_DEVICES':'17',
                'ASCEND_RT_VISIBLE_DEVICES':'17', 'JT_HCCL_LOCAL_RANK':'0'}.items(): monkeypatch.setenv(k,v)
    with pytest.raises(RuntimeError, match='Core backend changed'):
        engine.require_config(policy_config)
    assert jt.compiler.build_config.backend == 'cpu'


@pytest.mark.parametrize('section,field,value', [
    ('parallel_config','worker_cls','vllm.v1.worker.gpu_worker.Worker'),
    ('parallel_config','worker_extension_cls','foreign.Worker'),
    ('parallel_config','tensor_parallel_size',2),
    ('parallel_config','distributed_executor_backend','mp'),
    ('parallel_config','enable_expert_parallel',True),
    ('scheduler_config','async_scheduling',True),
    ('cache_config','enable_prefix_caching',True),
    ('model_config','enforce_eager',False),
    ('model_config','dtype',torch.bfloat16),
    ('model_config','enable_trace_replay',False),
    ('model_config','use_fp64_gumbel',True),
])
def test_unsupported_policy_refused(policy_config, section, field, value):
    with pytest.raises(NotImplementedError):
        setattr(getattr(policy_config,section),field,value)
        engine.require_policy(policy_config,torch)


def test_acl_attention_refuses_cpu_before_cache_write():
    from jittor_vllm.trace_acl_attention import Implementation,TraceACLAttentionBackend
    from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
    impl=Implementation(2,4,.5,1)
    cache=torch.full((2,1,4,8),-9.,device='cpu');cache.sync()
    with pytest.raises(RuntimeError,match='explicit ACL provider'):
        impl.do_kv_cache_update(None,torch.ones(1,1,4),torch.ones(1,1,4),cache,t([0]))
    assert cache.tolist()==torch.full_like(cache,-9.).tolist()
    assert TraceACLAttentionBackend.get_name()=='CUSTOM'
    assert TraceACLAttentionBackend.get_builder_cls()._cudagraph_support==AttentionCGSupport.NEVER
    assert not TraceACLAttentionBackend.supports_non_causal()
    for kw in ({'sliding_window':4},{'kv_cache_dtype':'fp8'}, {'attn_type':AttentionType.ENCODER}):
        with pytest.raises(NotImplementedError):Implementation(2,4,.5,1,**kw)


def test_acl_metadata_shape_contract_on_real_host_tensors():
    from jittor_vllm.trace_acl_attention import validate_geometry, Metadata
    q=torch.ones(2,2,4);cache=torch.zeros(2,1,4,8);out=torch.zeros_like(q)
    m=Metadata(2,t([0,2],torch.int32),t([2],torch.int32),t([[0]],torch.int32),t([0,1]))
    validate_geometry(q,cache,out,m,2,1,4)
    with pytest.raises(ValueError):validate_geometry(q,cache.reshape(2,4,1,8),out,m,2,1,4)
    m.slot_mapping=t([0,1],torch.float32)
    with pytest.raises(ValueError):validate_geometry(q,cache,out,m,2,1,4)


def sample():
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    scores=LogprobsTensors(t([[3,1],[2,0]]),t([[-.5,-1.],[-.7,-2.]],torch.float32),t([1,2]))
    return SamplerOutput(t([[3,4],[2,1]]),scores,t([0,0],torch.int32),t([1,1],torch.int32),t([0,0],torch.int32))


def model():
    from vllm.v1.outputs import ModelRunnerOutput
    return ModelRunnerOutput(req_ids=['a','b'],req_id_to_index={'a':0,'b':1},sampled_token_ids=None,prompt_logprobs_dict={})


def test_completed_transport_real_host_snapshots_and_original_get_output():
    from vllm.v1.worker.gpu.async_utils import AsyncOutput
    from jittor_vllm.trace_acl_output import publish_completed
    from jittor_vllm.trace_cpu_output import CPUFence
    source=sample();count=t([1,1],torch.int32);result=model()
    output=object.__new__(AsyncOutput)
    publish_completed(output,result,source,count,validate=api._tensors,fence=CPUFence())
    source.sampled_token_ids.fill_(99);source.logprobs_tensors.logprobs.fill_(5.);count.zero_()
    assert output.get_output() is result
    assert result.sampled_token_ids==[[3],[2]]
    np.testing.assert_array_equal(result.logprobs.logprobs,np.array([[-.5,-1.],[-.7,-2.]],np.float32))
    assert result.logprobs.sampled_token_ranks.tolist()==[1,2]
    assert all(x.location()=='cpu' and x.placement_backend==0 for x in output._held)


def test_transport_preserves_bad_counts_and_backend_errors():
    from vllm.v1.worker.gpu.async_utils import AsyncOutput
    from jittor_vllm.trace_acl_output import publish_completed
    from jittor_vllm.trace_cpu_output import CPUFence
    with pytest.raises(ValueError):
        publish_completed(object.__new__(AsyncOutput),model(),sample(),t([-1,1],torch.int32),validate=api._tensors,fence=CPUFence())
    def refusal(*args):raise RuntimeError('real backend rejected')
    with pytest.raises(RuntimeError,match='real backend rejected'):
        publish_completed(object.__new__(AsyncOutput),model(),sample(),t([1,1]),validate=refusal,fence=CPUFence())


def test_acl_output_cannot_claim_cpu_as_device():
    from jittor_vllm.trace_acl_output import SynchronousACLOutput,ACLFence
    with pytest.raises(RuntimeError,match='non-ACL selection'):
        SynchronousACLOutput(model(),sample(),t([1,1]))
    with pytest.raises(RuntimeError,match='explicit provider'):ACLFence().synchronize()


def test_acl_config_and_output_transform_keep_original_source_contract():
    from jittor_vllm.trace_acl_output import method_source
    source=Path(metadata.distribution('vllm').locate_file('vllm/config/vllm.py')).read_bytes()
    engine.admission_source(source,'original.py')
    with pytest.raises(RuntimeError,match='availability predicate'):
        engine.admission_source(source.replace(b'if not HAS_TRITON:',b'if HAS_TRITON:'),'changed.py')
    original=Path(metadata.distribution('vllm').locate_file('vllm/v1/worker/gpu/model_runner.py')).read_bytes()
    method_source(original,'original.py')
    with pytest.raises(RuntimeError,match='stream arguments'):
        method_source(original.replace(b'main_stream=self.main_stream',b'main_stream=self.other'),'changed.py')
    import vllm.config.vllm as config_module
    assert config_module.HAS_TRITON is False


def test_public_platform_selects_real_custom_provider_and_preserves_cpu(monkeypatch, policy_config):
    from jittor_vllm.acl_platform import AclPlatform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from jittor_vllm.trace_acl_attention import TraceACLAttentionBackend
    backend=AttentionBackendEnum.CUSTOM
    assert not backend.is_overridden()
    monkeypatch.setenv(engine.FLAG,'1');monkeypatch.delenv('JITTOR_VLLM_TRACE_CPU_ENGINE')
    for k,v in {'JT_BACKEND':'acl', 'JITTOR_VLLM_PLATFORM':'acl',
                'VLLM_USE_V2_MODEL_RUNNER':'1','VLLM_ENABLE_V1_MULTIPROCESSING':'0',
                'JT_AUTO_GRAPH_REPLAY':'0', 'JITTOR_VLLM_ACL_PHYSICAL_DEVICES':'17',
                'ASCEND_RT_VISIBLE_DEVICES':'17', 'JT_HCCL_LOCAL_RANK':'0'}.items():monkeypatch.setenv(k,v)
    try:
        assert AclPlatform().supported_dtypes==[torch.float32]
        engine.apply_defaults(policy_config)
        assert backend.get_class() is TraceACLAttentionBackend
        assert AclPlatform.get_attn_backend_cls(backend,None)==engine.ATTENTION
        assert engine.require_policy(policy_config,torch)
        assert not engine.install_attention()
    finally:backend.clear_override()
    monkeypatch.delenv(engine.FLAG)
    assert AclPlatform().supported_dtypes==[torch.bfloat16,torch.float32]


def test_original_example_parser_and_source_guard(tmp_path):
    from jittor_vllm.trace_acl_entry import example_arguments
    original=Path(__file__).resolve().parents[1]/'upstream/vllm/examples/generate/trace_replay_offline.py'
    args=['--model','facebook/opt-125m','--enforce-eager','--max-model-len','128','--max-num-seqs','1']
    path,parsed=example_arguments(original,args)
    assert path==original and parsed.prompt=='Hello, my name is'
    with pytest.raises(ValueError):example_arguments(original,args+['--trust-remote-code'])
    changed=tmp_path/'changed.py';changed.write_bytes(original.read_bytes()+b'\n# altered\n')
    with pytest.raises(RuntimeError,match='source changed'):example_arguments(changed,args)
