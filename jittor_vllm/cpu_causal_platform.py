"""Public CPU platform policy for the explicit unquantized causal profile."""
from vllm.platforms.cpu import CpuPlatform
from . import cpu_generation as api


class CPUCausalPlatform(CpuPlatform):
    @classmethod
    def pre_register_and_update(cls,parser=None):
        from .cpu_causal_defaults import install
        install()

    @classmethod
    def get_attn_backend_cls(cls,selected_backend,attn_selector_config,num_heads=None):
        api.frontend()
        if attn_selector_config.use_sparse or attn_selector_config.use_mla:
            raise NotImplementedError('CPU causal profile does not support MLA/sparse attention')
        return api.ATTENTION

    @classmethod
    def apply_config_platform_defaults(cls,config):
        api.frontend()
        from vllm.config import CompilationMode,CUDAGraphMode
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        p,m,s=config.parallel_config,config.model_config,config.scheduler_config
        if p.worker_cls not in ('auto',api.WORKER):raise ValueError('CPU causal worker selection conflicts')
        if p.distributed_executor_backend not in (None,'uni'):raise ValueError('CPU causal executor selection conflicts')
        if (not m.enforce_eager or s.async_scheduling or s.enable_chunked_prefill
                or config.cache_config.enable_prefix_caching
                or config.compilation_config.mode not in (None,CompilationMode.NONE)
                or config.compilation_config.cudagraph_mode not in (None,CUDAGraphMode.NONE)):
            raise ValueError("CPU causal config conflicts with synchronous eager execution")
        p.worker_cls=api.WORKER;p.distributed_executor_backend='uni';p.disable_custom_all_reduce=True
        config.compilation_config.mode=CompilationMode.NONE
        config.compilation_config.cudagraph_mode=CUDAGraphMode.NONE
        config.compilation_config.cudagraph_capture_sizes=[]
        if config.cache_config.kv_cache_memory_bytes is None:
            config.cache_config.kv_cache_memory_bytes=256*1024**2
        if not config.cache_config.user_specified_block_size:config.cache_config.block_size=128
        config.attention_config.backend=AttentionBackendEnum.CPU_ATTN

    @classmethod
    def check_and_update_config(cls,config):
        api.require_config(config)
