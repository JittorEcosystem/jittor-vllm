"""Real CPU V1 configuration, loaded Parameters and owned worker lifecycle."""
import hashlib
import os
import sys
import numpy as np
import pytest
import torch
from jittor_vllm import cpu_causal_worker as api
from jittor_vllm import cpu_generation

pytestmark = pytest.mark.runtime

@pytest.fixture(scope="module")
def config():
    from vllm.engine.arg_utils import EngineArgs
    return EngineArgs(model=os.environ["TENSORIZED_OPT"], load_format="tensorizer",
        dtype="bfloat16", enforce_eager=True, max_model_len=128,
        max_num_seqs=2, max_num_batched_tokens=128, async_scheduling=False,
        enable_chunked_prefill=False, enable_prefix_caching=False,
        model_loader_extra_config={"tensorizer_config":{"verify_hash":True,"num_readers":1}}).create_engine_config()

@pytest.mark.parametrize("owner,field,value", [
    ("parallel_config","worker_cls","vllm.v1.worker.cpu_worker.CPUWorker"),
    ("parallel_config","worker_extension_cls","foreign.Extension"),
    ("parallel_config","tensor_parallel_size",2),
    ("scheduler_config","async_scheduling",True),
    ("scheduler_config","enable_chunked_prefill",True),
    ("cache_config","enable_prefix_caching",True),
    ("model_config","quantization","int8"),
    ("model_config","runner_type","pooling"),
    ("load_config","load_format","dummy"),
    ("load_config","load_format","bitsandbytes")])
def test_unsupported_original_config_rejected(config,monkeypatch,owner,field,value):
    monkeypatch.setattr(getattr(config,owner),field,value)
    with pytest.raises((ValueError,NotImplementedError,RuntimeError)):api.require_config(config)

@pytest.mark.parametrize("kind",["linear","embedding"])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_postload_dispatch_preserves_parameter_and_uses_replacement(dtype,kind):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    model=torch.nn.Module()
    model.weight=torch.nn.Parameter(torch.tensor([[1,2,3],[-1,0,2]],dtype=dtype),requires_grad=False)
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    model.quant_method=(UnquantizedLinearMethod if kind=="linear" else UnquantizedEmbeddingMethod)()
    old=model.weight;before=old.float().numpy().copy()
    api._prepare_linears(model)
    assert model.weight is old and model.cpu_linear is torch.nn.functional.linear
    np.testing.assert_array_equal(old.float().numpy(),before)
    x=torch.tensor([[2,3,4]],dtype=dtype)
    np.testing.assert_array_equal(model.quant_method.apply(model,x).float().numpy(),[[20,6]])
    api._prepare_linears(model)
    assert model.weight is old
    model.weight=torch.nn.Parameter(torch.tensor([[0,1,0],[1,0,0]],dtype=dtype),requires_grad=False)
    np.testing.assert_array_equal(model.quant_method.apply(model,x).float().numpy(),[[3,2]])


def test_unloaded_postload_parameter_refused():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    model=torch.nn.Linear(3,2,device="meta")
    model.quant_method=UnquantizedLinearMethod()
    with pytest.raises(ValueError,match="unloaded"):api._prepare_linears(model)
    assert model.weight.is_meta and not hasattr(model,"cpu_linear")


def test_postload_callable_replacement_refused(monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    monkeypatch.setattr(UnquantizedLinearMethod,"process_weights_after_loading",lambda *a:None)
    with pytest.raises(RuntimeError,match="callable changed"):api._prepare_linears(torch.nn.Module())


def test_real_original_constructor_and_group_cleanup(config,tmp_path):
    from jittor import distributed as native
    from vllm.distributed import parallel_state as state
    worker=api.CPUCausalWorker(config,0,0,"file://"+str(tmp_path/"store"),True)
    try:
        worker.init_device()
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        assert isinstance(worker.model_runner,GPUModelRunner)
        assert not worker.model_runner.is_pooling_model
        assert native.is_initialized() and torch.distributed.is_initialized()
        assert "vllm.v1.worker.cpu.shm" not in sys.modules
    finally:worker.shutdown()
    worker.shutdown()
    assert not native.is_initialized() and not torch.distributed.is_initialized()
    assert all(getattr(state,n,None) is None for n in api._GROUP_NAMES)


def test_failed_constructor_releases_only_owned_groups(config,tmp_path,monkeypatch):
    from jittor import distributed as native
    from vllm.distributed import parallel_state as state
    def fail():raise RuntimeError("injected construction failure")
    monkeypatch.setattr(api,"_runner_type",fail)
    worker=api.CPUCausalWorker(config,0,0,"file://"+str(tmp_path/"failed"),True)
    with pytest.raises(RuntimeError,match="injected"):worker.init_device()
    assert not native.is_initialized() and not torch.distributed.is_initialized()
    assert all(getattr(state,n,None) is None for n in api._GROUP_NAMES)


def test_foreign_real_group_preserved(config,tmp_path):
    from jittor import distributed as native
    worker=api.CPUCausalWorker(config,0,0,"file://"+str(tmp_path/"worker"),True)
    native.init_process_group(backend="mpi",world_size=1,rank=0,init_method="file://"+str(tmp_path/"foreign"))
    original=native.get_default_group()
    try:
        with pytest.raises(RuntimeError,match="preexisting"):worker.init_device()
        assert native.get_default_group() is original
    finally:native.destroy_process_group()
    worker.shutdown()


@pytest.mark.parametrize("kwargs",[
    {"enable_prefix_caching":True},{"enable_chunked_prefill":True},
    {"async_scheduling":True},{"compilation_config":{"mode":3}},
    {"compilation_config":{"cudagraph_mode":"FULL"}},
    {"cudagraph_capture_sizes":[1,2]},
])
def test_explicit_unsupported_requests_refused_before_defaults(kwargs):
    from vllm.engine.arg_utils import EngineArgs
    args=EngineArgs(model=os.environ["TENSORIZED_OPT"],max_model_len=128,**kwargs)
    with pytest.raises(ValueError,match="CPU causal profile does not support requested"):
        args.create_engine_config()


def test_only_absent_arguments_receive_cpu_defaults():
    from vllm.engine.arg_utils import EngineArgs
    args=EngineArgs(model=os.environ["TENSORIZED_OPT"],max_model_len=128,
        max_num_seqs=5,max_num_batched_tokens=256,kv_cache_memory_bytes=12345678)
    config=args.create_engine_config()
    assert config.scheduler_config.max_num_seqs==5
    assert config.scheduler_config.max_num_batched_tokens==256
    assert config.cache_config.kv_cache_memory_bytes==12345678
    assert config.model_config.max_model_len==128
    assert config.model_config.enforce_eager
    assert not config.scheduler_config.async_scheduling
    assert not config.scheduler_config.enable_chunked_prefill
    assert not config.cache_config.enable_prefix_caching


@pytest.mark.parametrize("name",["compile_or_warm_up_model","save_tensorized_model"])
def test_original_worker_callable_matches_exact_existing_import_transform(name):
    from vllm.v1.worker.gpu_worker import Worker
    assert api._worker_method(name) is getattr(Worker,name)


def test_replaced_original_worker_warmup_refused(monkeypatch):
    from vllm.v1.worker.gpu_worker import Worker
    monkeypatch.setattr(Worker,"compile_or_warm_up_model",lambda *args:None)
    with pytest.raises(RuntimeError,match="method changed"):
        api._worker_method("compile_or_warm_up_model")


@pytest.mark.parametrize("phase",["load_model","determine_available_memory",
    "initialize_from_config","compile_or_warm_up_model"])
def test_startup_failure_releases_real_owned_groups(config,tmp_path,monkeypatch,phase):
    from types import SimpleNamespace
    from jittor import distributed as native
    from vllm.distributed import parallel_state as state
    class StartupFailure(BaseException):pass
    failure=StartupFailure("injected startup failure: "+phase)
    def fail(*args,**kwargs):raise failure
    worker=api.CPUCausalWorker(config,0,0,"file://"+str(tmp_path/phase),True)
    worker.init_device()
    if phase=="compile_or_warm_up_model":
        monkeypatch.setattr(api,"_worker_method",fail)
    else:
        method={"load_model":"load_model","determine_available_memory":"profile_run",
                "initialize_from_config":"initialize_kv_cache"}[phase]
        monkeypatch.setattr(worker.model_runner,method,fail)
    args=(SimpleNamespace(num_blocks=1,kv_cache_layout=None),) if phase=="initialize_from_config" else ()
    try:
        with pytest.raises(StartupFailure) as caught:getattr(worker,phase)(*args)
        assert caught.value is failure
        assert worker._closed and worker.model_runner is None
        assert not native.is_initialized() and not torch.distributed.is_initialized()
        assert all(getattr(state,n,None) is None for n in api._GROUP_NAMES)
    finally:worker.shutdown()


def test_cleanup_error_keeps_original_startup_exception(config,tmp_path,monkeypatch):
    from jittor import distributed as native
    from vllm.distributed import parallel_state as state
    worker=api.CPUCausalWorker(config,0,0,"file://"+str(tmp_path/"cleanup_error"),True)
    worker.init_device()
    failure=ValueError("original loading failure")
    def fail_load():raise failure
    def fail_shutdown():raise RuntimeError("injected runner cleanup failure")
    monkeypatch.setattr(worker.model_runner,"load_model",fail_load)
    monkeypatch.setattr(worker.model_runner,"shutdown",fail_shutdown)
    with pytest.raises(ValueError) as caught:worker.load_model()
    assert caught.value is failure
    assert any("injected runner cleanup failure" in note for note in failure.__notes__)
    assert not native.is_initialized() and not torch.distributed.is_initialized()
    assert all(getattr(state,n,None) is None for n in api._GROUP_NAMES)


@pytest.mark.parametrize("block_size,kernel_size",[(128,128),(128,64)])
def test_original_block_table_and_registry_use_same_cpu_slots(config,block_size,kernel_size):
    from vllm.v1.worker.block_table import BlockTable
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    registry=JitWarmupRegistry(config)
    with registry.activate():
        table=BlockTable(block_size,2,3,8,False,torch.device("cpu"),kernel_size,1)
    assert len(registry)==1
    registry.warmup()
    table.add_row([2,5],0)
    table.add_row([7],1)
    table.commit_block_table(2)
    starts=torch.tensor([0,3,4],dtype=torch.int32)
    positions=torch.tensor([0,127,128,4],dtype=torch.int64)
    table.compute_slot_mapping(2,starts,positions)
    np.testing.assert_array_equal(table.slot_mapping.gpu.numpy(),[256,383,640,900,-1,-1,-1,-1])
    table.move_row(1,0)
    table.compute_slot_mapping(1,torch.tensor([0,1],dtype=torch.int32),torch.tensor([127],dtype=torch.int64))
    np.testing.assert_array_equal(table.slot_mapping.gpu.numpy(),[1023,-1,-1,-1,-1,-1,-1,-1])


def test_slot_provider_refuses_invalid_counts_and_context_parallelism(config,monkeypatch):
    from vllm.v1.worker import block_table as module
    from jittor_vllm import cpu_causal_slots as slots
    table=module.BlockTable(128,1,1,4,False,torch.device("cpu"),128,1)
    table.add_row([2],0)
    starts=torch.tensor([0,1],dtype=torch.int32);positions=torch.tensor([0],dtype=torch.int64)
    monkeypatch.setattr(table,"dcp_world_size",2)
    with pytest.raises(NotImplementedError,match="singleton"):table.compute_slot_mapping(1,starts,positions)
    monkeypatch.setattr(table,"dcp_world_size",1)
    table.num_blocks_per_row[0]=2
    with pytest.raises(ValueError,match="counts"):table.compute_slot_mapping(1,starts,positions)
    key=module.ComputeSlotMappingKernel.CompileKey(128,1,2,0,1,16,16)
    with pytest.raises(NotImplementedError,match="singleton"):slots.warmup_slots(key,-1)
    monkeypatch.setattr(module.ComputeSlotMappingKernel,"compile",lambda *args:None)
    with pytest.raises(RuntimeError,match="ownership changed"):slots.patch(module)
