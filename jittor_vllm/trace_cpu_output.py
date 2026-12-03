"""Genuine synchronous CPU output publication for the explicit V2 profile.

No CUDA stream/event is impersonated. Copies finish before publication;
the retained CPU fence synchronizes real Jittor work for upstream get_output.
"""
import ast
import inspect
import sys
from types import CodeType
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from . import trace_replay as api
from .version_contract import cpu_variant_selected

TARGET='vllm.v1.worker.gpu.model_runner'
_MARKER='_jittor_trace_cpu_output'


class CPUFence:
    backend='cpu'
    def synchronize(self):
        if not cpu_variant_selected():raise RuntimeError('CPU publication cannot become an accelerator event')
        jt,_=api._frontend();jt.sync_all(True)


class SynchronousOutput(AsyncOutput):
    def __init__(self,model_runner_output,sampler_output,num_sampled_tokens,
                 check_ep_fault=False,routed_experts=None):
        if not cpu_variant_selected():raise RuntimeError('Synchronous V2 publication requires real CPU')
        if check_ep_fault or routed_experts is not None:
            raise NotImplementedError('CPU trace publication does not support EP fault/routed-expert output')
        import numpy as np
        _,torch=api._frontend()
        api._tensors(sampler_output.sampled_token_ids,num_sampled_tokens)
        if (sampler_output.sampled_token_ids.ndim!=2
                or sampler_output.sampled_token_ids.dtype not in(torch.int32,torch.int64)
                or num_sampled_tokens.shape!=(sampler_output.sampled_token_ids.shape[0],)
                or num_sampled_tokens.dtype not in(torch.int32,torch.int64)
                or bool(((num_sampled_tokens<0)|(num_sampled_tokens>sampler_output.sampled_token_ids.shape[1])).any())):
            raise ValueError('CPU output sample counts exceed the actual token rows')
        self._held=[]
        def snapshot(value):
            api._tensors(value)
            held=value.clone();held.sync();self._held.append(held)
            return held
        def array(value):
            result=snapshot(value).numpy()
            if type(result)is not np.ndarray:raise TypeError('CPU output requires a real NumPy transfer')
            return result.copy()
        def record(value):
            if value is None:return None
            from vllm.v1.outputs import LogprobsTensors
            from vllm.v1.worker.gpu.sample.output import SamplingMaskTensors
            if type(value)not in(LogprobsTensors,SamplingMaskTensors):
                raise TypeError('CPU output requires original output tensor records')
            updates={name:snapshot(getattr(value,name)) for name in value._fields
                     if isinstance(getattr(value,name),torch.Tensor)}
            for name in value._fields:
                if isinstance(getattr(value,name),list):updates[name]=list(getattr(value,name))
            return value._replace(**updates)
        self.model_runner_output=model_runner_output
        self.sampler_output=sampler_output
        self.num_sampled_tokens=num_sampled_tokens
        self.routed_experts=None;self.routed_experts_cpu=None;self._has_fault=None
        self.copy_event=CPUFence()
        self.sampled_token_ids=array(sampler_output.sampled_token_ids)
        self.num_sampled_tokens_np=array(num_sampled_tokens)
        self.logprobs_tensors=record(sampler_output.logprobs_tensors)
        self.num_nans=None if sampler_output.num_nans is None else array(sampler_output.num_nans)
        self.sampling_mask_tensors=record(sampler_output.sampling_mask_tensors)
        self.prompt_logprobs_dict={k:record(v) for k,v in model_runner_output.prompt_logprobs_dict.items()}
        # get_output is the untouched upstream method. It performs its real
        # count trimming, logprob/rank conversion and NaN exception handling.


def method_source(source,filename):
    tree=ast.parse(source)
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name=='GPUModelRunner')
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef)and x.name=='sample_tokens')
    if [ast.unparse(x)for x in fn.decorator_list]!=['torch.inference_mode()','step_eplb_after()']:
        raise RuntimeError('V2 sample_tokens decorators changed')
    calls=[x for x in ast.walk(fn)if isinstance(x,ast.Call)and isinstance(x.func,ast.Name)and x.func.id=='AsyncOutput']
    if len(calls)!=1:raise RuntimeError('V2 output publication call changed')
    call=calls[0]
    expected={'main_stream':'self.main_stream','copy_stream':'self.output_copy_stream'}
    found={x.arg:ast.unparse(x.value)for x in call.keywords if x.arg in expected}
    if found!=expected:raise RuntimeError('V2 output stream arguments changed')
    call.func.id='_jittor_sync_cpu_output'
    call.keywords=[x for x in call.keywords if x.arg not in expected]
    return compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),filename,'exec',dont_inherit=True)


def patch(module):
    if not api.selected()or not cpu_variant_selected()or getattr(module,_MARKER,False):return False
    api._frontend();source,path=api._guard_module(module)
    import importlib
    outputs=importlib.import_module('vllm.v1.worker.gpu.async_utils');api._guard_module(outputs)
    cls=module.GPUModelRunner;original=inspect.unwrap(cls.sample_tokens)
    compiled=compile(source,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize)
    original_cls=next(x for x in compiled.co_consts if isinstance(x,CodeType)and x.co_name=='GPUModelRunner')
    code=next(x for x in original_cls.co_consts if isinstance(x,CodeType)and x.co_name=='sample_tokens')
    if original.__code__!=code or original.__globals__ is not vars(module):raise RuntimeError('V2 loaded sample_tokens changed')
    namespace=dict(vars(module),_jittor_sync_cpu_output=SynchronousOutput)
    exec(method_source(source,str(path)),namespace)
    from jittor.compat.transaction import set_attr
    set_attr(cls,'sample_tokens',namespace['sample_tokens']);set_attr(module,_MARKER,True)
    return True
