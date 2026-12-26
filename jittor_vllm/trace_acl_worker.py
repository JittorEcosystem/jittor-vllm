"""Explicit single-rank ACL Worker for the unchanged original V2 runner.

Configuration/provider admission is separate. This lifecycle uses the real ACL
platform and native singleton; it neither installs patches nor claims device
qualification. The public Torch API spells an ACL device ``cuda``.
"""
import sys

from vllm.config import set_current_vllm_config
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from . import trace_replay as api
from .version_contract import acl_variant_selected

FLAG = 'JITTOR_VLLM_TRACE_ACL_ENGINE'
WORKER_PATH = 'jittor_vllm.trace_acl_worker.TraceACLWorker'
_GROUP_NAMES = ('_WORLD', '_TP', '_PP', '_DP', '_DCP', '_PCP', '_EP', '_EPLB')


def _require_profile(config):
    # Share the reviewed admission policy, then validate runtime-only facts.
    from .trace_acl_engine import require_config
    require_config(config)
    jt, torch = api._frontend()
    if 'vllm.v1.worker.cpu.shm' in sys.modules:
        raise RuntimeError('The V2 ACL worker refuses the upstream CPU placeholder shim')
    if not config.use_v2_model_runner or not config.model_config.enable_trace_replay:
        raise ValueError('The original V2 and trace-replay configuration gates must pass')
    if config.parallel_config.nnodes != 1:
        raise NotImplementedError('The V2 ACL worker requires one node')
    if config.model_config.logprobs_mode != 'raw_logprobs':
        raise NotImplementedError('The V2 ACL worker requires raw_logprobs')
    unsupported = config._get_v2_model_runner_unsupported_features()
    if unsupported:
        raise NotImplementedError('Unsupported original V2 features: ' + ', '.join(unsupported))
    return jt, torch


def _memory_api():
    """Require the installed, source-qualified ACL snapshot transaction."""
    from vllm.utils import mem_utils
    from . import acl_model_memory
    measure = mem_utils.MemorySnapshot.measure
    if (vars(mem_utils.MemorySnapshot).get(acl_model_memory._MARKER) is not measure
            or not hasattr(measure, '__wrapped__')):
        raise RuntimeError('The V2 ACL worker requires the owned ACL memory snapshot provider')
    acl_model_memory._verify_source(mem_utils, measure.__wrapped__)
    return mem_utils


def _cache_budget(initial, result, utilization, explicit):
    """Use measured driver consumption plus measured transient allocation peak."""
    after = result.after_profile
    if (initial.total_memory != after.total_memory
            or initial.free_memory < after.free_memory
            or result.transient_peak_headroom < 0 or result.non_kv_cache_memory < 0):
        raise RuntimeError('ACL memory changed inconsistently during original V2 profiling')
    if not 0 < utilization <= 1:
        raise ValueError('ACL memory utilization must be in (0, 1]')
    requested = int(initial.total_memory * utilization)
    if explicit is None and requested > initial.free_memory:
        raise ValueError('Requested ACL utilization exceeds initial device free memory')
    if explicit is not None and (type(explicit) is not int or explicit <= 0):
        raise ValueError('Explicit ACL KV cache bytes must be a positive integer')
    available = (requested - result.non_kv_cache_memory if explicit is None else explicit)
    # Driver-free memory is deliberately conservative: no assumed reclaimable
    # pool bytes or host memory are substituted for real available ACL memory.
    if available <= 0 or available + result.transient_peak_headroom > after.free_memory:
        raise ValueError('Requested ACL KV cache plus profiled headroom exceeds device free memory')
    return available


class TraceACLWorker(WorkerBase):
    """Public worker lifecycle with original V2 model execution on real ACL."""

    def __init__(self, vllm_config, local_rank, rank, distributed_init_method,
                 is_driver_worker=False):
        _require_profile(vllm_config)
        if type(rank) is not int or type(local_rank) is not int or rank != 0 or local_rank != 0:
            raise ValueError('The V2 ACL worker requires rank=local_rank=0')
        if not isinstance(distributed_init_method, str) or not distributed_init_method.startswith('file://'):
            raise ValueError('The V2 ACL singleton requires the original uni FileStore rendezvous')
        super().__init__(vllm_config, local_rank, rank, distributed_init_method,
                         is_driver_worker=is_driver_worker)
        self.use_v2_model_runner = True
        self._owns_native = self._owns_compat = self._owns_vllm = False
        self._native_group = self._native_store = self._vllm_groups = None
        self._device_identity = None
        self._closed = False

    def init_device(self):
        _, torch = _require_profile(self.vllm_config)
        if self._closed or self.model_runner is not None or self._device_identity is not None:
            raise RuntimeError('The V2 ACL worker cannot initialize twice or after shutdown')
        from .acl_single_rank import _providers, _identity
        from .acl_platform import AclPlatform, device_identity
        from .acl_worker import worker_device
        from vllm.distributed import parallel_state
        native, dist = _providers(torch)
        if (native.is_initialized() or dist.is_initialized()
                or any(getattr(parallel_state, name, None) is not None for name in _GROUP_NAMES)):
            raise RuntimeError('The V2 ACL worker refuses preexisting process groups')
        if parallel_state.envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
            raise NotImplementedError('The V2 ACL singleton does not support split process groups')
        self.device = torch.device('cuda', worker_device(self.local_rank))
        configured = self.device_config.device.index
        if configured is not None and configured != self.device.index:
            raise ValueError('Configured ACL device differs from the admitted worker mapping')
        try:
            AclPlatform.set_device(self.device)
            self._device_identity = device_identity(self.device.index)
            self._owns_native = True
            native.init_process_group(backend='hccl', world_size=1, rank=0,
                                      init_method=self.distributed_init_method)
            self._native_group = native.get_default_group()
            self._native_store = native.get_default_store()
            self._owns_compat = True
            dist.init_process_group(backend='hccl', store=self._native_store, world_size=1, rank=0)
            _identity(native, dist)
            self._owns_vllm = True
            try:
                parallel_state.init_distributed_environment(
                    world_size=1, rank=0, distributed_init_method=self.distributed_init_method,
                    local_rank=0, backend='hccl')
                parallel_state.ensure_model_parallel_initialized(1, 1, backend='hccl')
            finally:
                self._vllm_groups = tuple(getattr(parallel_state, name, None) for name in _GROUP_NAMES)
            self.synchronize_device()
            self.init_snapshot = _memory_api().MemorySnapshot(device=self.device)
            from vllm.utils.torch_utils import set_random_seed
            set_random_seed(self.model_config.seed)
            from vllm.v1.worker.gpu import model_runner
            api._guard_module(model_runner)
            with set_current_vllm_config(self.vllm_config):
                self.model_runner = model_runner.GPUModelRunner(self.vllm_config, self.device)
        except BaseException as error:
            try:
                self.shutdown()
            except BaseException as cleanup_error:
                error.add_note('V2 ACL worker cleanup failed: ' + repr(cleanup_error))
            raise

    def _runner(self):
        if self._closed or self.model_runner is None:
            raise RuntimeError('The V2 ACL worker is not initialized')
        return self.model_runner

    def synchronize_device(self):
        jt, _ = api._frontend()
        if not acl_variant_selected() or self._device_identity is None:
            raise RuntimeError('The V2 ACL worker has no owned ACL device context')
        from .acl_platform import device_identity
        if device_identity(self.device.index) != self._device_identity:
            raise RuntimeError('The V2 ACL worker device mapping changed')
        jt.sync_all(True)
        if jt.core.backend_fallback_count() != 0:
            raise RuntimeError('The V2 ACL worker observed backend fallback')

    def load_model(self, *, load_dummy_weights=False):
        if load_dummy_weights:
            raise NotImplementedError('The V2 ACL worker requires real model weights')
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
        memory = _memory_api()
        self.synchronize_device()
        with memory.memory_profiling(self.init_snapshot,
                                     weights_memory=int(self._runner().model_memory_usage)) as result:
            with set_current_vllm_config(self.vllm_config):
                self._runner().profile_run()
            self.synchronize_device()
        self.available_kv_cache_memory_bytes = _cache_budget(
            self.init_snapshot, result, self.cache_config.gpu_memory_utilization,
            self.cache_config.kv_cache_memory_bytes)
        return self.available_kv_cache_memory_bytes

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
        if self._native_group is not None and native.is_initialized():
            if (native.get_default_group() is not self._native_group
                    or native.get_default_store() is not self._native_store):
                raise RuntimeError('The V2 ACL worker no longer owns the active process group')
        if self._vllm_groups is not None:
            current = tuple(getattr(parallel_state, name, None) for name in _GROUP_NAMES)
            if any(actual is not expected for actual, expected in zip(current, self._vllm_groups)):
                raise RuntimeError('The V2 ACL worker no longer owns the vLLM process groups')
        self._closed = True
        try:
            try:
                if self._device_identity is not None:
                    self.synchronize_device()
            finally:
                if self.model_runner is not None:
                    try:
                        self.model_runner.shutdown()
                    finally:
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
