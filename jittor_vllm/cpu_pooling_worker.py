"""Single-rank CPU pooling worker using the original V1 model runner.

The public WorkerBase owns CPU synchronization and singleton MPI groups. Model
loading, profiling, input scheduling, pooling and output remain in vLLM.
"""
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys
from types import CodeType

from vllm.config import set_current_vllm_config
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from . import acl_jina, cpu_linear

FLAG = 'JITTOR_VLLM_CPU_POOLING_ENGINE'
WORKER_PATH = 'jittor_vllm.cpu_pooling_worker.CPUPoolingWorker'
RUNNER_SOURCE_SHA256 = '3970d7b764f80847842e10fc20f0e3f4f3da84cd97d042bb92db6e99147337e2'
_GROUP_NAMES = ('_WORLD', '_TP', '_PP', '_DP', '_DCP', '_PCP', '_EP', '_EPLB')


def require_config(config):
    jt, torch = cpu_linear.frontend()
    if os.environ.get(FLAG) != '1' or not acl_jina.selected():
        raise RuntimeError('CPU pooling requires its explicit Jina worker profile')
    if 'vllm.v1.worker.cpu.shm' in sys.modules:
        raise RuntimeError('CPU pooling refuses the upstream placeholder shim')
    p, m, c, s = (config.parallel_config, config.model_config,
                   config.compilation_config, config.scheduler_config)
    if (str(config.device_config.device) != 'cpu' or jt.flags.auto_graph_replay
            or config.use_v2_model_runner or p.worker_cls != WORKER_PATH
            or p.worker_extension_cls not in (None, '', 'jittor_vllm.worker.RuntimeEvidenceExtension')
            or p.distributed_executor_backend != 'uni'):
        raise ValueError('Select the exact CPU V1 pooling worker and uni executor without graph replay')
    if (p.world_size != 1 or p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1 or p.data_parallel_size != 1
            or p.prefill_context_parallel_size != 1 or p.decode_context_parallel_size != 1
            or p.enable_expert_parallel or p.enable_elastic_ep or p.enable_dbo
            or p.enable_fault_tolerance or p.enable_eplb):
        raise NotImplementedError('CPU pooling supports a real singleton only')
    if (m.runner_type != 'pooling' or m.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or list(m.architectures) != ['XLMRobertaModel']
            or m.quantization is not None or config.quant_config is not None
            or m.is_multimodal_model or m.enable_sleep_mode or m.enable_prompt_embeds
            or m.hf_overrides or m.logits_processors
            or config.speculative_config is not None or config.lora_config is not None
            or config.kv_transfer_config is not None
            or getattr(config, 'ec_transfer_config', None) is not None
            or getattr(config, 'weight_transfer_config', None) is not None):
        raise NotImplementedError('CPU pooling admits the original unquantized floating-point Jina encoder only')
    if (not m.enforce_eager or c.mode != 0 or c.cudagraph_mode.name != 'NONE'
            or s.async_scheduling or s.enable_chunked_prefill
            or config.cache_config.enable_prefix_caching
            or config.cache_config.cache_dtype != 'auto'):
        raise ValueError('CPU pooling requires synchronous eager non-causal full requests')
    if (not m.is_matryoshka or list(m.matryoshka_dimensions) != [32,64,128,256,512,768,1024]
            or m.revision != acl_jina.MODEL_REVISION or m.code_revision != acl_jina.CODE_REVISION
            or m.pooler_config.seq_pooling_type != 'MEAN'
            or m.pooler_config.use_activation is not True):
        raise ValueError('Keep the original Jina Matryoshka model capabilities')
    acl_jina.verify_sources()
    acl_jina.inspect_assets(acl_jina.cached_model_root(m.model), require_weights=True)
    return jt, torch


def _runner_type():
    from vllm.v1.worker import gpu_model_runner as module
    path = Path(inspect.getfile(module)).resolve(strict=True)
    root = Path(metadata.distribution('vllm').locate_file('')).resolve(strict=True)
    if (path != root / 'vllm/v1/worker/gpu_model_runner.py'
            or hashlib.sha256(path.read_bytes()).hexdigest() != RUNNER_SOURCE_SHA256):
        raise RuntimeError('Original CPU pooling runner source changed')
    code = compile(path.read_bytes(), str(path), 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    cls = next(x for x in code.co_consts if isinstance(x, CodeType) and x.co_name == 'GPUModelRunner')
    for name in ('__init__', 'load_model', 'profile_run', 'initialize_kv_cache', 'execute_model', 'shutdown'):
        expected = next(x for x in cls.co_consts if isinstance(x, CodeType) and x.co_name == name)
        actual = inspect.unwrap(getattr(module.GPUModelRunner, name))
        if actual.__code__ != expected or actual.__globals__ is not vars(module):
            raise RuntimeError('Original CPU pooling runner callable changed: ' + name)

    class CPUPoolingModelRunner(module.GPUModelRunner):
        def _init_device_properties(self):
            # This upstream override hook populates GPU-only num_sms. The
            # admitted encoder path never uses a GPU compute-unit count.
            _, torch = cpu_linear.frontend()
            if self.device != torch.device('cpu') or not self.is_pooling_model:
                raise RuntimeError('CPU pooling runner received a non-CPU encoder')

        def _sync_device(self):
            jt, _ = cpu_linear.frontend()
            jt.sync_all(True)

    return CPUPoolingModelRunner


class CPUPoolingWorker(WorkerBase):
    def __init__(self, vllm_config, local_rank, rank, distributed_init_method,
                 is_driver_worker=False):
        require_config(vllm_config)
        if rank != 0 or local_rank != 0:
            raise ValueError('CPU pooling requires rank=local_rank=0')
        super().__init__(vllm_config, local_rank, rank, distributed_init_method,
                         is_driver_worker=is_driver_worker)
        self._closed = False
        self._owns_native = self._owns_compat = self._owns_vllm = False
        self._native_group = self._native_store = self._vllm_groups = None

    def init_device(self):
        _, torch = require_config(self.vllm_config)
        if self._closed or self.model_runner is not None:
            raise RuntimeError('CPU pooling worker cannot initialize twice')
        from jittor import distributed as native
        from vllm.distributed import parallel_state as state
        if (native.is_initialized() or torch.distributed.is_initialized()
                or any(getattr(state, name, None) is not None for name in _GROUP_NAMES)):
            raise RuntimeError('CPU pooling refuses preexisting process groups')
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
            except BaseException as cleanup:error.add_note('CPU pooling cleanup failed: ' + repr(cleanup))
            raise

    def _runner(self):
        if self._closed or self.model_runner is None:
            raise RuntimeError('CPU pooling worker is not initialized')
        return self.model_runner

    def synchronize_device(self):
        jt, _ = cpu_linear.frontend()
        jt.sync_all(True)

    def load_model(self, *, load_dummy_weights=False):
        if load_dummy_weights:
            raise NotImplementedError('CPU pooling requires actual pretrained weights')
        with set_current_vllm_config(self.vllm_config):self._runner().load_model()
        self.synchronize_device()

    def get_model(self):return self._runner().get_model()
    def get_supported_tasks(self):return self._runner().get_supported_tasks()
    def get_kv_cache_spec(self):return self._runner().get_kv_cache_spec()

    def determine_available_memory(self):
        # The admitted encoder has no persistent KV cache. Never fabricate a
        # device-memory budget if a future model acquires a real cache spec.
        if self.get_kv_cache_spec():
            raise RuntimeError('CPU pooling unexpectedly requires persistent KV storage')
        with set_current_vllm_config(self.vllm_config):self._runner().profile_run()
        self.synchronize_device()
        return 0

    def initialize_from_config(self, kv_cache_config):
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        if kv_cache_config.kv_cache_layout is not None:self.set_kv_cache_layout(kv_cache_config.kv_cache_layout)
        with set_current_vllm_config(self.vllm_config):self._runner().initialize_kv_cache(kv_cache_config)
        self.synchronize_device()

    def compile_or_warm_up_model(self):
        with set_current_vllm_config(self.vllm_config):self._runner().profile_run()
        self.synchronize_device()
        from vllm.utils.torch_utils import set_random_seed
        set_random_seed(self.model_config.seed)
        return CompilationTimes(language_model=self.compilation_config.compilation_time,
                                encoder=self.compilation_config.encoder_compilation_time)

    def execute_model(self, scheduler_output):
        with set_current_vllm_config(self.vllm_config):result = self._runner().execute_model(scheduler_output)
        self.synchronize_device()
        if result is None:raise RuntimeError('Encoder pooling unexpectedly requested token sampling')
        return result

    def shutdown(self):
        if self._closed:return
        from jittor import distributed as native
        from vllm.distributed import parallel_state as state
        _, torch = cpu_linear.frontend()
        if self._native_group is not None and native.is_initialized():
            if (native.get_default_group() is not self._native_group
                    or native.get_default_store() is not self._native_store):
                raise RuntimeError('CPU pooling lost ownership of its process group')
        if self._vllm_groups is not None:
            if any(getattr(state,n,None) is not group for n,group in zip(_GROUP_NAMES,self._vllm_groups)):
                raise RuntimeError('CPU pooling lost ownership of vLLM groups')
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
