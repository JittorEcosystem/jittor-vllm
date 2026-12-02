"""Real frontend, original config/runner construction and owned MPI lifecycle."""
import os
from pathlib import Path
import pytest
import jittor as jt
import torch
from jittor_vllm import cpu_pooling_worker as api, worker
from jittor_vllm import acl_jina

pytestmark = pytest.mark.runtime


@pytest.fixture(scope="module")
def config():
    from vllm.engine.arg_utils import EngineArgs
    return EngineArgs(model=acl_jina.MODEL_ID,revision=acl_jina.MODEL_REVISION,
        code_revision=acl_jina.CODE_REVISION,runner="pooling",trust_remote_code=True,
        max_model_len=128,max_num_seqs=8,max_num_batched_tokens=128,
        enforce_eager=True,compilation_config={"mode":0},async_scheduling=False,
        enable_chunked_prefill=False,enable_prefix_caching=False,
        distributed_executor_backend="uni",worker_cls=api.WORKER_PATH).create_engine_config()


@pytest.mark.parametrize("owner,field,value", [
    ("parallel_config","worker_cls","vllm.v1.worker.cpu_worker.CPUWorker"),
    ("parallel_config","worker_extension_cls","foreign.Extension"),
    ("parallel_config","tensor_parallel_size",2),
    ("scheduler_config","async_scheduling",True),
    ("scheduler_config","enable_chunked_prefill",True),
    ("cache_config","enable_prefix_caching",True),
    ("model_config","revision","unqualified"),
    ("model_config","quantization","int8"),
    ("model_config","runner_type","generate")])
def test_unsupported_original_config_rejected(config,monkeypatch,owner,field,value):
    monkeypatch.setattr(getattr(config,owner),field,value)
    with pytest.raises((ValueError,NotImplementedError,RuntimeError)):api.require_config(config)


def test_original_constructor_and_owned_singleton_shutdown(config,tmp_path):
    from jittor import distributed as native
    from vllm.distributed import parallel_state as state
    instance=api.CPUPoolingWorker(config,0,0,"file://"+str(tmp_path/"store"),True)
    try:
        instance.init_device()
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        assert isinstance(instance.model_runner,GPUModelRunner)
        assert native.is_initialized() and torch.distributed.is_initialized()
        assert "vllm.v1.worker.cpu.shm" not in __import__("sys").modules
    finally:instance.shutdown()
    instance.shutdown()
    assert not native.is_initialized() and not torch.distributed.is_initialized()
    assert all(getattr(state,name,None) is None for name in api._GROUP_NAMES)


def test_constructor_failure_releases_created_real_groups(config,tmp_path,monkeypatch):
    from jittor import distributed as native
    from vllm.distributed import parallel_state as state
    def fail():raise RuntimeError("injected constructor boundary")
    monkeypatch.setattr(api,"_runner_type",fail)
    instance=api.CPUPoolingWorker(config,0,0,"file://"+str(tmp_path/"failed"),True)
    with pytest.raises(RuntimeError,match="injected constructor"):instance.init_device()
    assert not native.is_initialized() and not torch.distributed.is_initialized()
    assert all(getattr(state,name,None) is None for name in api._GROUP_NAMES)


def test_preexisting_real_group_is_preserved(config,tmp_path):
    from jittor import distributed as native
    instance=api.CPUPoolingWorker(config,0,0,"file://"+str(tmp_path/"worker"),True)
    native.init_process_group(backend="mpi",world_size=1,rank=0,init_method="file://"+str(tmp_path/"foreign"))
    group=native.get_default_group()
    try:
        with pytest.raises(RuntimeError,match="preexisting"):instance.init_device()
        assert native.get_default_group() is group
    finally:native.destroy_process_group()
    instance.shutdown()


def test_guard_uses_real_cpu_and_restores_scope(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD","spawn")
    previous=jt.runtime.backend_fallback
    try:
        worker._bootstrap_upstream()
        assert worker._STATE["target"]=="cpu"
        assert jt.runtime.backend_fallback=="error"
        assert all(c["status"] in ("passed","not_applicable") for c in worker._STATE["runtime_checks"])
    finally:worker._close_scope()
    assert jt.runtime.backend_fallback==previous


@pytest.mark.parametrize("platform",["acl","cuda"])
def test_guard_refuses_mixed_profile_without_accelerator_execution(monkeypatch,platform):
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM",platform)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD","spawn")
    with pytest.raises(RuntimeError,match="explicit CPU/Jina"):worker._bootstrap_upstream()
    assert worker._STATE is None


def test_guard_does_not_admit_graph_replay(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD","spawn")
    with jt.flag_scope(auto_graph_replay=1):
        with pytest.raises(RuntimeError,match="without graph replay"):worker._bootstrap_upstream()
    assert worker._STATE is None
