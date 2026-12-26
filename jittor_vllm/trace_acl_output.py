"""Synchronous real ACL-to-Host V2 publication, with no synthetic CUDA event.

The original get_output consumes completed CPU snapshots. A genuine Jittor
synchronization fence propagates execution errors; no overlap is advertised.
"""
import ast
import inspect
import sys
from types import CodeType
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from . import trace_replay as api

_MARKER = '_jittor_trace_acl_output'


class ACLFence:
    backend = 'acl'
    def synchronize(self):
        from .trace_acl_engine import selected
        if not selected():
            raise RuntimeError('ACL publication requires its explicit provider')
        jt, _ = api._frontend()
        jt.sync_all(True)
        if jt.core.backend_fallback_count() != 0:
            raise RuntimeError('ACL output publication observed backend fallback')


def publish_completed(output, model_output, sampler_output, counts, *, validate, fence):
    """Actual completed snapshots; also testable using real CPU Tensors.

    Validation is the backend's strict contract, never a fake device flag.
    Host copies are output transport only; no model/attention/sampling math
    is performed on those copies.
    """
    import numpy as np
    import torch
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.sample.output import SamplingMaskTensors
    validate(sampler_output.sampled_token_ids, counts)
    tokens = sampler_output.sampled_token_ids
    if (tokens.ndim != 2 or tokens.dtype not in (torch.int32, torch.int64)
            or counts.shape != (tokens.shape[0],) or counts.dtype not in (torch.int32, torch.int64)
            or bool(((counts < 0) | (counts > tokens.shape[1])).any())):
        raise ValueError('V2 published sample counts exceed actual token rows')
    output._held = []
    def snapshot(value):
        validate(value)
        # A real explicit D2H transfer after draining the original device graph.
        # Clone breaks reuse even when .to(cpu) is an identity on a CPU input.
        value.sync()
        host = value.to('cpu').clone()
        host.sync()
        if str(host.device) != 'cpu' or host.location() != 'cpu' or int(host.placement_backend) != 0:
            raise RuntimeError('V2 output did not transfer to actual CPU storage')
        output._held.append(host)
        return host
    def array(value):
        result = snapshot(value).numpy()
        if type(result) is not np.ndarray:
            raise TypeError('V2 output transfer requires a real NumPy array')
        return result.copy()
    def record(value):
        if value is None:
            return None
        if type(value) not in (LogprobsTensors, SamplingMaskTensors):
            raise TypeError('V2 output requires original tensor record types')
        updates = {name: snapshot(getattr(value, name)) for name in value._fields
                   if isinstance(getattr(value, name), torch.Tensor)}
        for name in value._fields:
            if isinstance(getattr(value, name), list):
                updates[name] = list(getattr(value, name))
        return value._replace(**updates)
    output.model_runner_output = model_output
    output.sampler_output = sampler_output
    output.num_sampled_tokens = counts
    output.routed_experts = output.routed_experts_cpu = output._has_fault = None
    output.copy_event = fence
    output.sampled_token_ids = array(tokens)
    output.num_sampled_tokens_np = array(counts)
    output.logprobs_tensors = record(sampler_output.logprobs_tensors)
    output.num_nans = None if sampler_output.num_nans is None else array(sampler_output.num_nans)
    output.sampling_mask_tensors = record(sampler_output.sampling_mask_tensors)
    output.prompt_logprobs_dict = {k: record(v) for k, v in model_output.prompt_logprobs_dict.items()}
    fence.synchronize()


class SynchronousACLOutput(AsyncOutput):
    def __init__(self, model_runner_output, sampler_output, num_sampled_tokens,
                 check_ep_fault=False, routed_experts=None):
        from .trace_acl_engine import selected
        if not selected():
            raise RuntimeError('ACL publication refuses non-ACL selection')
        if check_ep_fault or routed_experts is not None:
            raise NotImplementedError('ACL V2 output does not support EP/routed-expert data')
        publish_completed(self, model_runner_output, sampler_output, num_sampled_tokens,
                          validate=api._tensors, fence=ACLFence())


def method_source(source, filename):
    from .trace_cpu_output import method_source as cpu_source
    # Reuse the exact signature/stream-argument AST contract; change only the
    # output provider symbol. No model, sampler or post-update code is replaced.
    cpu_source(source, filename)
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'GPUModelRunner')
    fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'sample_tokens')
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'AsyncOutput':
            node.func.id = '_jittor_sync_acl_output'
            node.keywords = [x for x in node.keywords if x.arg not in ('main_stream', 'copy_stream')]
    return compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                   filename, 'exec', dont_inherit=True)


def patch(module):
    from .trace_acl_engine import selected
    if not selected() or getattr(module, _MARKER, False):
        return False
    api._frontend()
    source, path = api._guard_module(module)
    import importlib
    api._guard_module(importlib.import_module('vllm.v1.worker.gpu.async_utils'))
    original = inspect.unwrap(module.GPUModelRunner.sample_tokens)
    compiled = compile(source, str(path), 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    cls_code = next(x for x in compiled.co_consts if isinstance(x, CodeType) and x.co_name == 'GPUModelRunner')
    code = next(x for x in cls_code.co_consts if isinstance(x, CodeType) and x.co_name == 'sample_tokens')
    if original.__code__ != code or original.__globals__ is not vars(module):
        raise RuntimeError('V2 loaded output callable changed')
    namespace = dict(vars(module), _jittor_sync_acl_output=SynchronousACLOutput)
    exec(method_source(source, str(path)), namespace)
    from jittor.compat.transaction import set_attr
    set_attr(module.GPUModelRunner, 'sample_tokens', namespace['sample_tokens'])
    set_attr(module, _MARKER, True)
    return True
