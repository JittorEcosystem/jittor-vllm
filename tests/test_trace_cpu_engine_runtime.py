"""Real CPU V2 admission/refusal contracts; no accelerator substitution."""
import ast
from pathlib import Path
from importlib import metadata
import os
import pytest
import torch
import jittor as jt
from jittor_vllm import trace_cpu_engine as engine

pytestmark=pytest.mark.runtime


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv(engine.FLAG,'1')
    from vllm.engine.arg_utils import EngineArgs
    # Local fixed source metadata only; this fixture never creates an Engine
    # or downloads weights. The path is supplied by the actual CPU launcher.
    model=os.environ['JITTOR_TRACE_OPT_MODEL']
    return EngineArgs(model=model,dtype='float32',max_model_len=32,max_num_seqs=2,
        max_num_batched_tokens=32,enforce_eager=True,compilation_config={'mode':0},
        async_scheduling=False,enable_prefix_caching=False,enable_trace_replay=True,
        worker_cls=engine.WORKER,distributed_executor_backend='uni',
        kv_cache_memory_bytes=64*1024**2).create_engine_config()


def test_real_provider_admission_keeps_actual_triton_unavailable(config):
    import vllm.config.vllm as original
    assert original.HAS_TRITON is False
    assert config.use_v2_model_runner and config.model_config.enable_trace_replay
    assert engine.require_config(config)
    config._validate_v2_model_runner()


@pytest.mark.parametrize('section,field,value',[
    ('parallel_config','worker_cls','auto'),
    ('parallel_config','tensor_parallel_size',2),
    ('parallel_config','distributed_executor_backend','mp'),
    ('scheduler_config','async_scheduling',True),
    ('cache_config','enable_prefix_caching',True),
    ('model_config','enforce_eager',False),
    ('model_config','dtype',torch.bfloat16),
])
def test_unsupported_profile_is_not_admitted(config,section,field,value):
    target=getattr(config,section);old=getattr(target,field)
    try:
        setattr(target,field,value)
        with pytest.raises(NotImplementedError):engine.require_config(config)
    finally:setattr(target,field,old)
    assert engine.require_config(config)


def test_actual_replay_flag_must_be_off(config):
    with jt.flag_scope(auto_graph_replay=1):
        with pytest.raises(RuntimeError,match='JT_AUTO_GRAPH_REPLAY=0'):engine.require_config(config)


def test_unselected_or_non_cpu_path_retains_original_triton_refusal(config,monkeypatch):
    monkeypatch.delenv(engine.FLAG)
    assert engine.provider(config)is False
    with pytest.raises(ValueError,match='requires Triton'):config._validate_v2_model_runner()
    monkeypatch.setenv(engine.FLAG,'1');monkeypatch.setenv('JT_BACKEND','acl')
    assert engine.provider(config)is False
    with pytest.raises(ValueError,match='requires Triton'):config._validate_v2_model_runner()


def test_admission_ast_changes_only_availability_and_retains_feature_validation():
    source=Path(metadata.distribution('vllm').locate_file('vllm/config/vllm.py')).read_bytes()
    code=engine.admission_source(source,'source.py')
    assert code is not None
    with pytest.raises(RuntimeError,match='availability predicate'):
        engine.admission_source(source.replace(b'if not HAS_TRITON:',b'if HAS_TRITON:'),'changed.py')
    tree=ast.parse(source)
    _,methods=engine._class_methods(source,'VllmConfig')
    for name in('use_v2_model_runner','_validate_v2_model_runner'):
        assert any(isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)
                   and x.func.attr=='_get_v2_model_runner_unsupported_features'
                   for x in ast.walk(methods[name]))


def test_worker_refuses_foreign_native_group_without_destroying_it(config,tmp_path):
    from jittor import distributed as native
    from jittor_vllm.trace_cpu_worker import TraceCPUWorker
    from vllm.config import set_current_vllm_config
    assert not native.is_initialized()
    native.init_process_group(backend='mpi',world_size=1,rank=0,init_method='file://'+str(tmp_path/'native-singleton'))
    owned=native.get_default_group();store=native.get_default_store()
    try:
        with set_current_vllm_config(config):worker=TraceCPUWorker(config,0,0,'file://'+str(tmp_path/'unused'))
        with pytest.raises(RuntimeError,match='preexisting'):worker.init_device()
        worker.shutdown();worker.shutdown()
        assert native.is_initialized()and native.get_default_group()is owned and native.get_default_store()is store
    finally:native.destroy_process_group()


def test_real_worker_initialization_and_shutdown_release_owned_groups(config,tmp_path):
    from jittor import distributed as native
    from vllm.distributed import parallel_state
    from vllm.config import set_current_vllm_config
    from jittor_vllm.trace_cpu_worker import TraceCPUWorker,_GROUP_NAMES
    assert not native.is_initialized()and not torch.distributed.is_initialized()
    with set_current_vllm_config(config):worker=TraceCPUWorker(config,0,0,'file://'+str(tmp_path/'own-store'))
    try:
        # WorkerWrapperBase.init_device establishes this same real context.
        with set_current_vllm_config(config):worker.init_device()
        assert native.is_initialized()and torch.distributed.is_initialized()
        assert type(worker.model_runner).__module__=='vllm.v1.worker.gpu.model_runner'
    finally:worker.shutdown()
    worker.shutdown()
    assert not native.is_initialized()and not torch.distributed.is_initialized()
    assert all(getattr(parallel_state,name,None)is None for name in _GROUP_NAMES)
    with pytest.raises(RuntimeError,match='not initialized'):worker.get_model()
