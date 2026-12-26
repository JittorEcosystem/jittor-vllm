"""Explicit genuine CPU V2 Engine admission, separate from ACL qualification.

The pinned V2 implementation imports Triton kernels unconditionally.  Our
source-bound tensor implementations supply the used operations without
pretending that Triton is installed or that a CPU is an accelerator.
"""
import ast
import inspect
import os
import sys
from types import CodeType
from . import trace_replay as api
from .version_contract import cpu_variant_selected

FLAG='JITTOR_VLLM_TRACE_CPU_ENGINE'
WORKER='jittor_vllm.trace_cpu_worker.TraceCPUWorker'
TARGET='vllm.config.vllm'
SOURCE_SHA256='788430b9211a5b0ccda0be565ad2a0f27e9069370f35d2b1f6a333a6ca135186'
_MARKER='_jittor_real_trace_cpu_engine'


def selected():
    return os.environ.get(FLAG)=='1' and api.selected() and cpu_variant_selected()


def require_config(config):
    if not selected():raise RuntimeError('The real CPU V2 Engine profile is not selected')
    jt,torch=api._frontend()
    p=config.parallel_config;m=config.model_config;c=config.compilation_config
    if jt.flags.auto_graph_replay!=0:
        raise RuntimeError('V2 forward-context KV metadata requires JT_AUTO_GRAPH_REPLAY=0')
    if (config.device_config.device_type!='cpu' or p.worker_cls!=WORKER
            or p.world_size!=1 or p.tensor_parallel_size!=1 or p.pipeline_parallel_size!=1
            or p.decode_context_parallel_size!=1 or p.prefill_context_parallel_size!=1
            or p.data_parallel_size!=1 or p.enable_elastic_ep or p.enable_dbo
            or p.distributed_executor_backend not in ('uni',None)
            or config.speculative_config is not None or config.lora_config is not None
            or config.kv_transfer_config is not None or config.ec_transfer_config is not None
            or config.quant_config is not None or m.quantization is not None
            or m.runner_type!='generate' or list(m.architectures)!=['OPTForCausalLM']
            or m.dtype!=torch.float32 or not m.enforce_eager or int(c.mode)!=0
            or config.scheduler_config.async_scheduling
            or config.cache_config.enable_prefix_caching):
        raise NotImplementedError('CPU V2 qualification requires explicit singleton eager FP32 OPT, no CP/spec/LoRA/quant/async/prefix caching')
    return True


def provider(config):
    if not selected():return False
    return require_config(config)


def _class_methods(source,cls_name):
    cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef)and x.name==cls_name)
    return cls,{x.name:x for x in cls.body if isinstance(x,ast.FunctionDef)}


def _verify(module,cls_name,names,source,path):
    compiled=compile(source,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize)
    code=next(x for x in compiled.co_consts if isinstance(x,CodeType)and x.co_name==cls_name)
    codes={x.co_name:x for x in code.co_consts if isinstance(x,CodeType)}
    cls=getattr(module,cls_name)
    for name in names:
        value=vars(cls)[name];fn=value.fget if isinstance(value,property)else inspect.unwrap(value)
        if (fn.__globals__ is not vars(module)or fn.__code__!=codes[name] or fn.__closure__ is not None
                or fn.__defaults__ is not None or fn.__kwdefaults__ is not None):
            raise RuntimeError('CPU V2 loaded callable changed: '+name)


def admission_source(source,filename):
    _,methods=_class_methods(source,'VllmConfig');nodes=[]
    for name in ('use_v2_model_runner','_validate_v2_model_runner'):
        fn=methods[name]
        matches=[x for x in ast.walk(fn)if isinstance(x,ast.UnaryOp)and isinstance(x.op,ast.Not)
                 and isinstance(x.operand,ast.Name)and x.operand.id=='HAS_TRITON']
        if len(matches)!=1:raise RuntimeError('CPU V2 availability predicate changed: '+name)
        matches[0].operand=ast.BoolOp(op=ast.Or(),values=[ast.Name(id='HAS_TRITON',ctx=ast.Load()),
            ast.Call(func=ast.Name(id='_jittor_real_cpu_provider',ctx=ast.Load()),args=[ast.Name(id='self',ctx=ast.Load())],keywords=[])])
        nodes.append(fn)
    return compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),filename,'exec',dont_inherit=True)


def patch_config(module):
    if not selected()or getattr(module,_MARKER,False):return False
    source,path=api._guard_module(module)
    names=('use_v2_model_runner','_validate_v2_model_runner')
    _verify(module,'VllmConfig',names,source,path)
    namespace=dict(vars(module),_jittor_real_cpu_provider=provider)
    exec(admission_source(source,str(path)),namespace)
    from jittor.compat.transaction import set_attr
    for name in names:set_attr(module.VllmConfig,name,namespace[name])
    set_attr(module,_MARKER,True)
    return True

