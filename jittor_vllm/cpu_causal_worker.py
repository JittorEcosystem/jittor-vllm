"""Single-rank CPU causal worker using the original V1 model runner.

The public WorkerBase owns CPU synchronization and singleton MPI groups. Model
loading, profiling, input scheduling, sampling and output remain in vLLM.
"""
from contextlib import contextmanager
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys
from types import CodeType

from vllm.config import set_current_vllm_config
from vllm.v1.worker.worker_base import WorkerBase

from . import cpu_linear

FLAG = 'JITTOR_VLLM_CPU_CAUSAL_ENGINE'
WORKER_PATH = 'jittor_vllm.cpu_causal_worker.CPUCausalWorker'
RUNNER_SOURCE_SHA256 = '3970d7b764f80847842e10fc20f0e3f4f3da84cd97d042bb92db6e99147337e2'
_GROUP_NAMES = ('_WORLD', '_TP', '_PP', '_DP', '_DCP', '_PCP', '_EP', '_EPLB')


def require_config(config):
    from .cpu_generation import require_config as require
    return require(config)


def _runner_type():
    from vllm.v1.worker import gpu_model_runner as module
    path = Path(inspect.getfile(module)).resolve(strict=True)
    root = Path(metadata.distribution('vllm').locate_file('')).resolve(strict=True)
    if (path != root / 'vllm/v1/worker/gpu_model_runner.py'
            or hashlib.sha256(path.read_bytes()).hexdigest() != RUNNER_SOURCE_SHA256):
        raise RuntimeError('Original CPU causal runner source changed')
    code = compile(path.read_bytes(), str(path), 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    cls = next(x for x in code.co_consts if isinstance(x, CodeType) and x.co_name == 'GPUModelRunner')
    for name in ('__init__', 'load_model', 'profile_run', 'initialize_kv_cache', 'execute_model', 'shutdown'):
        expected = next(x for x in cls.co_consts if isinstance(x, CodeType) and x.co_name == name)
        actual = inspect.unwrap(getattr(module.GPUModelRunner, name))
        if actual.__code__ != expected or actual.__globals__ is not vars(module):
            raise RuntimeError('Original CPU causal runner callable changed: ' + name)

    class CPUCausalModelRunner(module.GPUModelRunner):
        def _init_device_properties(self):
            # This upstream override hook populates GPU-only num_sms. The
            # admitted causal path never uses a GPU compute-unit count.
            _, torch = cpu_linear.frontend()
            if self.device != torch.device('cpu') or self.is_pooling_model:
                raise RuntimeError('CPU causal runner received a non-CPU causal model')

        def _sync_device(self):
            jt, _ = cpu_linear.frontend()
            jt.sync_all(True)

    return CPUCausalModelRunner


def _worker_method(name):
    from vllm.v1.worker import gpu_worker as module
    from .cpu_generation import guard_module
    path=guard_module(module,'b0f39124f31ead3d2d20f1c6ac8696393c0ed6fed585ba8d31a4f7673e390407')
    from .optional_imports import _compile_gpu_worker_source, UPSTREAM_VERSION
    top=_compile_gpu_worker_source(path.read_bytes(),str(path),UPSTREAM_VERSION)
    cls=next(x for x in top.co_consts if isinstance(x,CodeType) and x.co_name=='Worker')
    expected=next(x for x in cls.co_consts if isinstance(x,CodeType) and x.co_name==name)
    fn=inspect.unwrap(getattr(module.Worker,name))
    if fn.__code__!=expected or fn.__globals__ is not vars(module):
        raise RuntimeError('Original CPU causal worker method changed: '+name)
    return getattr(module.Worker,name)


def _prepare_linears(model):
    """Restore CPU runtime dispatch omitted by the serialized-model loader.

    Tensorizer replaces Parameters but does not serialize callable attributes or
    run weight postprocessing. The unpacked CPU provider only registers F.linear.
    """
    from vllm.model_executor.layers import linear, vocab_parallel_embedding
    from .cpu_generation import guard_module
    methods = {}
    for module, cls_name, digest in (
        (linear, 'UnquantizedLinearMethod', '590b7b85ab487589d5d854876d5ba0eef5d39160ec5203da399dc10f6521508d'),
        (vocab_parallel_embedding, 'UnquantizedEmbeddingMethod', '9801f63a41b499b4e462ebca6ac8e48566d55b7dbe3f24f90fe144c22a6c6200'),
    ):
        path = guard_module(module, digest)
        top = compile(path.read_bytes(), str(path), 'exec', dont_inherit=True, optimize=sys.flags.optimize)
        cls = next(x for x in top.co_consts if isinstance(x, CodeType) and x.co_name == cls_name)
        expected = next(x for x in cls.co_consts if isinstance(x, CodeType) and x.co_name == 'process_weights_after_loading')
        owner = getattr(module, cls_name)
        method = owner.process_weights_after_loading
        if method.__code__ != expected or method.__globals__ is not vars(module):
            raise RuntimeError('Original CPU linear postprocessing callable changed')
        methods[owner] = method
    _, torch = cpu_linear.frontend()
    for layer in model.modules():
        quant = getattr(layer, 'quant_method', None)
        if type(quant) in methods and not hasattr(layer, 'cpu_linear'):
            weight = layer.weight
            if weight.is_meta:
                raise ValueError('CPU causal model contains an unloaded linear Parameter')
            methods[type(quant)](quant, layer)
            if layer.weight is not weight or layer.cpu_linear is not torch.nn.functional.linear:
                raise RuntimeError('CPU causal postprocessing changed weight storage or dispatch')


class CPUCausalWorker(WorkerBase):
    def __init__(self, vllm_config, local_rank, rank, distributed_init_method,
                 is_driver_worker=False):
        require_config(vllm_config)
        if rank != 0 or local_rank != 0:
            raise ValueError('CPU causal requires rank=local_rank=0')
        super().__init__(vllm_config, local_rank, rank, distributed_init_method,
                         is_driver_worker=is_driver_worker)
        self.use_v2_model_runner = False
        self._closed = False
        self._owns_native = self._owns_compat = self._owns_vllm = False
        self._native_group = self._native_store = self._vllm_groups = None

    def init_device(self):
        _, torch = require_config(self.vllm_config)
        if self._closed or self.model_runner is not None:
            raise RuntimeError('CPU causal worker cannot initialize twice')
        from jittor import distributed as native
        from vllm.distributed import parallel_state as state
        if (native.is_initialized() or torch.distributed.is_initialized()
                or any(getattr(state, name, None) is not None for name in _GROUP_NAMES)):
            raise RuntimeError('CPU causal refuses preexisting process groups')
        try:
            self._owns_native = True
            native.init_process_group(backend='mpi', world_size=1, rank=0,
                                      init_method=self.distributed_init_method)
            self._native_group, self._native_store = native.get_default_group(), native.get_default_store()
            self._owns_compat = True
            torch.distributed.init_process_group(backend='mpi', store=self._native_store, world_size=1, rank=0)
            self._owns_vllm = True
            with set_current_vllm_config(self.vllm_config):
                state.init_distributed_environment(world_size=1, rank=0,
                    distributed_init_method=self.distributed_init_method, local_rank=0, backend='mpi')
                state.ensure_model_parallel_initialized(1, 1, backend='mpi')
                self._vllm_groups = tuple(getattr(state, name, None) for name in _GROUP_NAMES)
                from vllm.utils.torch_utils import set_random_seed
                set_random_seed(self.model_config.seed)
                self.device = torch.device('cpu')
                self.model_runner = _runner_type()(self.vllm_config, self.device)
        except BaseException as error:
            try:self.shutdown()
            except BaseException as cleanup:error.add_note('CPU causal cleanup failed: ' + repr(cleanup))
            raise

    def _runner(self):
        if self._closed or self.model_runner is None:
            raise RuntimeError('CPU causal worker is not initialized')
        return self.model_runner

    def synchronize_device(self):
        jt, _ = cpu_linear.frontend()
        jt.sync_all(True)

    @contextmanager
    def _startup_phase(self):
        # EngineCore can fail before assigning its executor or shutdown fields.
        # Release only this worker's groups while preserving the original error.
        try:
            yield
        except BaseException as error:
            try:
                self.shutdown()
            except BaseException as cleanup:
                error.add_note('CPU causal cleanup failed: ' + repr(cleanup))
            raise

    def load_model(self, *, load_dummy_weights=False):
        with self._startup_phase():
            if load_dummy_weights:
                raise NotImplementedError('CPU causal requires actual pretrained weights')
            with set_current_vllm_config(self.vllm_config):
                self._runner().load_model()
                _prepare_linears(self._runner().get_model())
            self.synchronize_device()

    def get_model(self):return self._runner().get_model()
    def get_supported_tasks(self):return self._runner().get_supported_tasks()
    def get_kv_cache_spec(self):return self._runner().get_kv_cache_spec()

    def determine_available_memory(self):
        from vllm.utils.cpu_resource_utils import get_memory_node_info
        with self._startup_phase():
            with set_current_vllm_config(self.vllm_config):self._runner().profile_run()
            self.synchronize_device()
            memory=get_memory_node_info()
            requested=self.cache_config.kv_cache_memory_bytes
            if type(requested) is not int or requested<=0 or requested>memory.available_memory:
                raise ValueError('CPU causal KV allocation must fit actual available Host memory')
            return requested

    def initialize_from_config(self, kv_cache_config):
        with self._startup_phase():
            self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
            if kv_cache_config.kv_cache_layout is not None:self.set_kv_cache_layout(kv_cache_config.kv_cache_layout)
            with set_current_vllm_config(self.vllm_config):self._runner().initialize_kv_cache(kv_cache_config)
            self.synchronize_device()

    def compile_or_warm_up_model(self):
        with self._startup_phase():
            with set_current_vllm_config(self.vllm_config):
                result=_worker_method('compile_or_warm_up_model')(self)
            self.synchronize_device()
            return result

    def execute_model(self,scheduler_output):
        with set_current_vllm_config(self.vllm_config):result=self._runner().execute_model(scheduler_output)
        self.synchronize_device()
        return result

    def sample_tokens(self,grammar_output):
        with set_current_vllm_config(self.vllm_config):result=self._runner().sample_tokens(grammar_output)
        self.synchronize_device()
        return result

    def save_tensorized_model(self,tensorizer_config):
        with set_current_vllm_config(self.vllm_config):
            _worker_method('save_tensorized_model')(self,tensorizer_config)
        self.synchronize_device()

    def update_max_model_len(self,max_model_len):
        self.model_config.max_model_len=max_model_len
        self._runner().update_max_model_len(max_model_len)

    def reset_encoder_cache(self):self._runner().reset_encoder_cache()

    def shutdown(self):
        if self._closed:return
        from jittor import distributed as native
        from vllm.distributed import parallel_state as state
        _, torch = cpu_linear.frontend()
        if self._native_group is not None and native.is_initialized():
            if (native.get_default_group() is not self._native_group
                    or native.get_default_store() is not self._native_store):
                raise RuntimeError('CPU causal lost ownership of its process group')
        if self._vllm_groups is not None:
            if any(getattr(state,n,None) is not group for n,group in zip(_GROUP_NAMES,self._vllm_groups)):
                raise RuntimeError('CPU causal lost ownership of vLLM groups')
        self._closed = True
        try:
            try:self.synchronize_device()
            finally:
                if self.model_runner is not None:
                    self.model_runner.shutdown()
                    self.model_runner = None
        finally:
            try:
                if self._owns_vllm:
                    try:state.destroy_model_parallel()
                    finally:state.destroy_distributed_environment()
                    self._owns_vllm = False
            finally:
                try:
                    if self._owns_compat and torch.distributed.is_initialized():torch.distributed.destroy_process_group()
                    self._owns_compat = False
                finally:
                    if self._owns_native and native.is_initialized():native.destroy_process_group()
                    self._owns_native = False
