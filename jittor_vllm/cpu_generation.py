"""Explicit CPU eager causal execution using real upstream V1 interfaces."""
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys

FLAG = 'JITTOR_VLLM_CPU_CAUSAL_ENGINE'
WORKER = 'jittor_vllm.cpu_causal_worker.CPUCausalWorker'
ATTENTION = 'jittor_vllm.cpu_causal_attention.CPUCausalAttentionBackend'


def selected():
    return (os.environ.get(FLAG) == '1' and os.environ.get('JT_BACKEND') == 'cpu'
            and os.environ.get('JITTOR_VLLM_PLATFORM') == 'cpu')


def frontend():
    from .cpu_linear import frontend as require_frontend
    if not selected():raise RuntimeError('Select the explicit CPU causal profile')
    jt, torch = require_frontend()
    if jt.flags.auto_graph_replay:raise RuntimeError('CPU causal execution requires graph replay disabled')
    if 'vllm.v1.worker.cpu.shm' in sys.modules:raise RuntimeError('CPU causal execution refuses placeholder CPU streams/events')
    return jt, torch


def tensors(*values):
    jt, torch = frontend()
    if any(type(x) is not torch.Tensor or not isinstance(x,jt.Var) for x in values):
        raise TypeError('CPU attention requires genuine frontend Tensors')
    if any(str(x.device) != 'cpu' or x.is_meta for x in values):
        raise ValueError('CPU attention requires allocated CPU storage')
    return jt, torch


def guard_module(module, expected):
    root=Path(metadata.distribution('vllm').locate_file('')).resolve(strict=True)
    path=root/(module.__name__.replace('.','/')+'.py')
    if (sys.modules.get(module.__name__) is not module or Path(inspect.getfile(module)).resolve()!=path
            or hashlib.sha256(path.read_bytes()).hexdigest()!=expected):
        raise RuntimeError('CPU causal upstream source/owner changed: '+module.__name__)
    return path


def require_config(config):
    jt,torch=frontend()
    p,m,c,s=config.parallel_config,config.model_config,config.compilation_config,config.scheduler_config
    if config.load_config.load_format not in ("auto", "tensorizer"):
        raise NotImplementedError("CPU causal requires actual auto/Tensorizer pretrained weights")
    if (str(config.device_config.device)!='cpu' or config.use_v2_model_runner
            or p.worker_cls!=WORKER or p.distributed_executor_backend!='uni'
            or p.worker_extension_cls not in (None,'','jittor_vllm.worker.RuntimeEvidenceExtension')):
        raise ValueError('CPU causal profile requires its original V1/uni worker')
    if (p.world_size!=1 or p.tensor_parallel_size!=1 or p.pipeline_parallel_size!=1
            or p.data_parallel_size!=1 or p.prefill_context_parallel_size!=1
            or p.decode_context_parallel_size!=1 or p.enable_expert_parallel
            or p.enable_elastic_ep or p.enable_dbo or p.enable_fault_tolerance or p.enable_eplb):
        raise NotImplementedError('CPU causal profile requires singleton execution')
    if (m.runner_type!='generate' or list(m.architectures)!=['OPTForCausalLM']
            or m.hf_config.hidden_size!=768 or m.hf_config.num_hidden_layers!=12
            or m.dtype not in (torch.float32,torch.float16,torch.bfloat16)
            or m.quantization is not None or config.quant_config is not None
            or m.is_multimodal_model or m.enable_sleep_mode or m.enable_prompt_embeds
            or m.hf_overrides or m.logits_processors or config.speculative_config is not None
            or config.lora_config is not None or config.kv_transfer_config is not None
            or getattr(config,'ec_transfer_config',None) is not None
            or getattr(config,'weight_transfer_config',None) is not None):
        raise NotImplementedError('CPU causal profile admits unquantized OPT-125m only')
    if (not m.enforce_eager or c.mode!=0 or c.cudagraph_mode.name!='NONE'
            or s.async_scheduling or s.enable_chunked_prefill
            or config.cache_config.enable_prefix_caching
            or config.cache_config.cache_dtype!='auto'):
        raise ValueError('CPU causal profile requires synchronous eager full requests')
    return jt,torch
