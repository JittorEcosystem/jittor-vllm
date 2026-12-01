"""Explicit CPU WorkerBase integration for the original V2 model runner.

This module does not admit a configuration or install framework substitutions.
The reviewed CPU providers and configuration admission must already be active.
"""
import math
import sys

from vllm.config import CUDAGraphMode, CompilationMode, set_current_vllm_config
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from . import trace_replay as api
from .version_contract import cpu_variant_selected

WORKER_PATH = 'jittor_vllm.trace_cpu_worker.TraceCPUWorker'
_GROUP_NAMES = ('_WORLD', '_TP', '_PP', '_DP', '_DCP', '_PCP', '_EP', '_EPLB')


def _require_profile(config):
    if not api.selected() or not cpu_variant_selected():
        raise RuntimeError('The V2 CPU worker requires the explicit CPU trace profile')
    jt, torch = api._frontend()
    if 'vllm.v1.worker.cpu.shm' in sys.modules:
        raise RuntimeError('The V2 CPU worker refuses the upstream placeholder shim')
    if jt.flags.auto_graph_replay:
        raise RuntimeError('V2 forward-context metadata requires auto_graph_replay=0')
    p, m, c = config.parallel_config, config.model_config, config.compilation_config
    if p.worker_cls != WORKER_PATH or p.worker_extension_cls:
        raise ValueError('Select the exact V2 CPU worker without a worker extension')
    if not config.use_v2_model_runner or not m.enable_trace_replay:
        raise ValueError('The original V2 and trace-replay configuration gates must pass')
    if str(config.device_config.device) != 'cpu':
        raise ValueError('The V2 CPU worker requires a real CPU device')
    if (p.world_size != 1 or p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1 or p.data_parallel_size != 1
            or p.prefill_context_parallel_size != 1 or p.decode_context_parallel_size != 1
            or p.enable_expert_parallel or p.enable_elastic_ep or p.enable_dbo
            or p.enable_fault_tolerance or p.distributed_executor_backend != 'uni'):
        raise NotImplementedError('The V2 CPU worker supports the single-rank uni executor only')
    if (config.speculative_config is not None or config.lora_config is not None
            or config.kv_transfer_config is not None
            or getattr(config, 'ec_transfer_config', None) is not None
            or getattr(config, 'weight_transfer_config', None) is not None
            or config.scheduler_config.async_scheduling):
        raise NotImplementedError('The V2 CPU worker requires synchronous text generation without auxiliary workers')
    if (m.quantization is not None or m.is_multimodal_model or m.is_diffusion
            or m.runner_type != 'generate' or m.enable_sleep_mode
            or m.enable_return_routed_experts or m.logits_processors
            or config.cache_config.cache_dtype != 'auto'):
        raise NotImplementedError('The V2 CPU worker supports unquantized causal text generation only')
    if (not m.enforce_eager or c.mode != CompilationMode.NONE
            or c.cudagraph_mode != CUDAGraphMode.NONE):
        raise NotImplementedError('The V2 CPU worker requires eager execution without CUDA graphs')
    if m.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise NotImplementedError('Unsupported V2 CPU model dtype')
    # Keep all upstream feature refusals, including explicitly enabled V2.
    unsupported = config._get_v2_model_runner_unsupported_features()
    if unsupported:
        raise NotImplementedError('Unsupported original V2 features: ' + ', '.join(unsupported))
    return jt, torch


class TraceCPUWorker(WorkerBase):
    """Real CPU lifecycle; model execution remains in upstream GPUModelRunner V2."""

    def __init__(self, vllm_config, local_rank, rank, distributed_init_method,
                 is_driver_worker=False):
        _require_profile(vllm_config)
        if rank != 0 or local_rank != 0:
            raise ValueError('The V2 CPU worker requires rank=local_rank=0')
        super().__init__(vllm_config, local_rank, rank, distributed_init_method,
                         is_driver_worker=is_driver_worker)
        self.use_v2_model_runner = True
        self._owns_native = False
        self._owns_compat = False
        self._owns_vllm = False
        self._native_group = None
        self._native_store = None
        self._vllm_groups = None
        self._closed = False

    def init_device(self):
        jt, torch = _require_profile(self.vllm_config)
        if self._closed or self.model_runner is not None:
            raise RuntimeError('The V2 CPU worker cannot be initialized twice or after shutdown')
        from jittor import distributed as native
        from vllm.distributed import parallel_state
        if (native.is_initialized() or torch.distributed.is_initialized()
                or any(getattr(parallel_state, name, None) is not None for name in _GROUP_NAMES)):
            raise RuntimeError('The V2 CPU worker refuses preexisting process groups')
        try:
            # Mark ownership before entry so partially initialized groups are
            # cleaned on failure. No other group existed at this boundary.
            self._owns_native = True
            native.init_process_group(backend='mpi', world_size=1, rank=0,
                                      init_method=self.distributed_init_method)
            self._native_group = native.get_default_group()
            self._native_store = native.get_default_store()
            self._owns_compat = True
            torch.distributed.init_process_group(backend='mpi', store=self._native_store,
                                                  world_size=1, rank=0)
            self._owns_vllm = True
            parallel_state.init_distributed_environment(
                world_size=1, rank=0, distributed_init_method=self.distributed_init_method,
                local_rank=0, backend='mpi')
            parallel_state.ensure_model_parallel_initialized(1, 1, backend='mpi')
            self._vllm_groups = tuple(getattr(parallel_state, name, None)
                                      for name in _GROUP_NAMES)
            from vllm.utils.torch_utils import set_random_seed
            set_random_seed(self.model_config.seed)
            self.device = torch.device('cpu')
            from vllm.v1.worker.gpu import model_runner
            api._guard_module(model_runner)
            with set_current_vllm_config(self.vllm_config):
                self.model_runner = model_runner.GPUModelRunner(self.vllm_config, self.device)
        except BaseException as error:
            try:
                self.shutdown()
            except BaseException as cleanup_error:
                error.add_note('V2 CPU worker cleanup failed: ' + repr(cleanup_error))
            raise

    def _runner(self):
        if self._closed or self.model_runner is None:
            raise RuntimeError('The V2 CPU worker is not initialized')
        return self.model_runner

    def synchronize_device(self):
        jt, _ = api._frontend()
        if not cpu_variant_selected():
            raise RuntimeError('The CPU worker cannot synchronize an accelerator')
        jt.sync_all(True)

    def load_model(self, *, load_dummy_weights=False):
        if load_dummy_weights:
            raise NotImplementedError('The V2 CPU worker requires real model weights')
        with set_current_vllm_config(self.vllm_config):
            self._runner().load_model(load_dummy_weights=False)
        self.synchronize_device()

    def get_model(self):
        return self._runner().get_model()

    def get_supported_tasks(self):
        return self._runner().get_supported_tasks()

    def get_kv_cache_spec(self):
        return self._runner().get_kv_cache_spec()

    def determine_available_memory(self):
        import psutil
        from vllm.utils.cpu_resource_utils import get_memory_node_info
        # The source-qualified CPU profiling fence is installed separately.
        # Run the original full profile; never substitute a nominal result.
        with set_current_vllm_config(self.vllm_config):
            self._runner().profile_run()
        self.synchronize_device()
        memory = get_memory_node_info()
        explicit = self.cache_config.kv_cache_memory_bytes
        if explicit is not None:
            requested = int(explicit)
        else:
            requested = (math.ceil(memory.total_memory * self.cache_config.gpu_memory_utilization)
                         - psutil.Process().memory_info().rss)
        if requested <= 0 or requested > memory.available_memory:
            raise ValueError('Requested CPU KV cache bytes exceed actual available host memory: '
                             f'{requested} requested, {memory.available_memory} available')
        return requested

    def update_max_model_len(self, max_model_len):
        self.model_config.max_model_len = max_model_len
        self._runner().update_max_model_len(max_model_len)

    def initialize_from_config(self, kv_cache_config):
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        if kv_cache_config.kv_cache_layout is not None:
            self.set_kv_cache_layout(kv_cache_config.kv_cache_layout)
        with set_current_vllm_config(self.vllm_config):
            self._runner().initialize_kv_cache(kv_cache_config)
        self.synchronize_device()

    def compile_or_warm_up_model(self):
        from vllm.utils.torch_utils import set_random_seed
        from vllm.v1.worker.gpu.warmup import warmup_kernels
        with set_current_vllm_config(self.vllm_config):
            warmup_kernels(self._runner(), self.execute_model, self.sample_tokens)
        self.synchronize_device()
        set_random_seed(self.model_config.seed)
        return CompilationTimes(language_model=self.compilation_config.compilation_time,
                                encoder=self.compilation_config.encoder_compilation_time)

    def execute_model(self, scheduler_output):
        with set_current_vllm_config(self.vllm_config):
            return self._runner().execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        with set_current_vllm_config(self.vllm_config):
            return self._runner().sample_tokens(grammar_output)

    def reset_encoder_cache(self):
        self._runner().reset_encoder_cache()

    def shutdown(self):
        if self._closed:
            return
        from jittor import distributed as native
        from vllm.distributed import parallel_state
        _, torch = api._frontend()
        # A foreign replacement must never be destroyed by this worker.
        if self._native_group is not None and native.is_initialized():
            if (native.get_default_group() is not self._native_group
                    or native.get_default_store() is not self._native_store):
                raise RuntimeError('The V2 CPU worker no longer owns the active process group')
        if self._vllm_groups is not None:
            current = tuple(getattr(parallel_state, name, None) for name in _GROUP_NAMES)
            if any(actual is not expected for actual, expected in zip(current, self._vllm_groups)):
                raise RuntimeError('The V2 CPU worker no longer owns the vLLM process groups')
        self._closed = True
        try:
            try:
                self.synchronize_device()
            finally:
                if self.model_runner is not None:
                    self.model_runner.shutdown()
                    self.model_runner = None
        finally:
            try:
                if self._owns_vllm:
                    try:
                        parallel_state.destroy_model_parallel()
                    finally:
                        parallel_state.destroy_distributed_environment()
                    self._owns_vllm = False
            finally:
                try:
                    if self._owns_compat and torch.distributed.is_initialized():
                        torch.distributed.destroy_process_group()
                    self._owns_compat = False
                finally:
                    if self._owns_native:
                        native.destroy_process_group()
                        self._owns_native = False
