"""Owned host output snapshots for the pinned vLLM runner.

On native CUDA, the default path queues an owned side-stream snapshot in the
constructor (``JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH=0`` disables it), allowing
the scheduler to submit the next model step before waiting for this result.
When disabled or off native CUDA, synchronous readback is deferred until
``get_output`` (``JITTOR_VLLM_DEFER_OUTPUT=0`` copies inline).
"""

import inspect
import os
import time
from threading import Event


class _QueuedHostCopies:
    """One fetch owns all output arrays, including after staging is released."""

    def __init__(self, *values, timeout=20.0):
        import jittor as jt
        import numpy as np

        self._ready = Event()
        self._arrays = None
        self._error = None
        self._timeout = timeout

        def complete(*arrays):
            try:
                self._arrays = tuple(np.array(array, copy=True) for array in arrays)
            except BaseException as error:
                self._error = error
            finally:
                self._ready.set()

        jt.fetch(*values, complete)

    def synchronize(self):
        import jittor as jt

        deadline = time.monotonic() + self._timeout
        while not self._ready.is_set():
            # Completed CUDA host callbacks are dispatched on framework entry.
            # Waiting only on a Python Event cannot make that queue progress.
            jt.sync_all(False)
            if self._ready.wait(0.00005):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('vLLM asynchronous output fetch did not finish')
        if self._error is not None:
            raise RuntimeError('vLLM asynchronous output fetch failed') from self._error

    def query(self):
        return self._ready.is_set()

    def wait(self, stream=None):
        self.synchronize()


class _HostArray:
    def __init__(self, copies, index):
        self._copies = copies
        self._index = index

    def tolist(self):
        self._copies.synchronize()
        return self._copies._arrays[self._index].tolist()


def _queue_simple_output(self, model_runner_output, sampler_output,
                         num_sampled_tokens, check_ep_fault, routed_experts):
    """Publish early enough to overlap with the next model step."""
    from .qwen35 import active
    raw_flag = os.environ.get('JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH')
    if raw_flag == '0':
        return False
    qwen35_active = active()
    if (check_ep_fault or routed_experts is not None
            or sampler_output.logprobs_tensors is not None
            or sampler_output.num_nans is not None
            or sampler_output.sampling_mask_tensors is not None
            or model_runner_output.prompt_logprobs_dict):
        return False
    import jittor as jt
    from .buffers import _native_cuda_active

    if not _native_cuda_active(jt):
        return False
    if os.environ.get('JITTOR_VLLM_UVA_COPY_SYNC', '1') == '0':
        if raw_flag == '1' or qwen35_active:
            raise RuntimeError('asynchronous output fetch requires owned, synchronized H2D sources')
        return False
    self.model_runner_output = model_runner_output
    self.sampler_output = sampler_output
    self.num_sampled_tokens = num_sampled_tokens
    self.routed_experts = routed_experts
    self._pending = None
    self._has_fault = None
    copies = _QueuedHostCopies(sampler_output.sampled_token_ids, num_sampled_tokens)
    self.copy_event = copies
    self.sampled_token_ids = _HostArray(copies, 0)
    self.num_sampled_tokens_np = _HostArray(copies, 1)
    self.logprobs_tensors = None
    self.num_nans = None
    self.sampling_mask_tensors = None
    self.routed_experts_cpu = None
    self.prompt_logprobs_dict = {}
    jt.sync_all(False)
    return True


class _DoneEvent:
    """Stands in for the copy event; the copy has already landed."""

    def synchronize(self):
        return None


def enabled():
    return os.environ.get("JITTOR_VLLM_SYNC_OUTPUT", "1") != "0"


def deferred():
    return os.environ.get("JITTOR_VLLM_DEFER_OUTPUT", "1") != "0"


def patch(module):
    from jittor.compat.transaction import set_attr

    cls = getattr(module, "AsyncOutput", None)
    if cls is None or getattr(cls, "_jittor_sync_output", False):
        return False
    orig_init = cls.__init__
    try:
        parameters = tuple(inspect.signature(orig_init, follow_wrapped=False).parameters.values())
    except (TypeError, ValueError):
        return False
    names = ('self', 'model_runner_output', 'sampler_output', 'num_sampled_tokens',
             'main_stream', 'copy_stream', 'check_ep_fault', 'routed_experts')
    if (tuple(parameter.name for parameter in parameters) != names
            or any(parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                   for parameter in parameters)
            or any(parameter.default is not inspect.Parameter.empty
                   for parameter in parameters[:6])
            or parameters[6].default is not False
            or parameters[7].default is not None):
        return False
    copy_to_np = module.async_copy_to_np

    def to_cpu(obj):
        fn = getattr(obj, "to_cpu", None)
        return fn() if fn is not None else obj.to_cpu_nonblocking()

    def init(self, model_runner_output, sampler_output, num_sampled_tokens,
             main_stream, copy_stream, check_ep_fault=False,
             routed_experts=None):
        if not enabled():
            return orig_init(self, model_runner_output, sampler_output,
                             num_sampled_tokens, main_stream, copy_stream,
                             check_ep_fault, routed_experts)
        if _queue_simple_output(self, model_runner_output, sampler_output,
                                num_sampled_tokens, check_ep_fault, routed_experts):
            return
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        self.routed_experts = routed_experts
        self.copy_event = _DoneEvent()
        self._has_fault = None
        self._pending = None
        if deferred():
            # Keep the device tensors; the copy runs in get_output, which the
            # engine reaches after it has handed the next step to the GPU.
            self._pending = (sampler_output, num_sampled_tokens,
                             model_runner_output, routed_experts)
            self.sampled_token_ids = None
            self.logprobs_tensors = None
            self.num_nans = None
            self.num_sampled_tokens_np = None
            self.sampling_mask_tensors = None
            self.routed_experts_cpu = None
            self.prompt_logprobs_dict = {}
            return
        self.sampled_token_ids = copy_to_np(sampler_output.sampled_token_ids)
        self.logprobs_tensors = None
        if sampler_output.logprobs_tensors is not None:
            self.logprobs_tensors = to_cpu(sampler_output.logprobs_tensors)
        self.num_nans = None
        if sampler_output.num_nans is not None:
            self.num_nans = copy_to_np(sampler_output.num_nans)
        self.num_sampled_tokens_np = copy_to_np(num_sampled_tokens)
        self.sampling_mask_tensors = None
        if sampler_output.sampling_mask_tensors is not None:
            self.sampling_mask_tensors = (
                to_cpu(sampler_output.sampling_mask_tensors))
        self.routed_experts_cpu = None
        if routed_experts is not None:
            self.routed_experts_cpu = to_cpu(routed_experts)
        self.prompt_logprobs_dict = {
            k: to_cpu(v) if v is not None else None
            for k, v in model_runner_output.prompt_logprobs_dict.items()
        }
        if check_ep_fault:
            from vllm.v1.worker.gpu.eplb_utils import get_ep_all2all_manager
            has_fault = get_ep_all2all_manager().query_fault()
            self._has_fault = has_fault.to("cpu")

    orig_get = cls.get_output

    def get_output(self):
        pending = getattr(self, "_pending", None)
        if pending is not None:
            object.__setattr__(self, "_pending", None)
            sampler_output, num_sampled_tokens, mro, routed_experts = pending
            self.sampled_token_ids = copy_to_np(
                sampler_output.sampled_token_ids)
            if sampler_output.logprobs_tensors is not None:
                self.logprobs_tensors = to_cpu(sampler_output.logprobs_tensors)
            if sampler_output.num_nans is not None:
                self.num_nans = copy_to_np(sampler_output.num_nans)
            self.num_sampled_tokens_np = copy_to_np(num_sampled_tokens)
            if sampler_output.sampling_mask_tensors is not None:
                self.sampling_mask_tensors = to_cpu(
                    sampler_output.sampling_mask_tensors)
            if routed_experts is not None:
                self.routed_experts_cpu = to_cpu(routed_experts)
            self.prompt_logprobs_dict = {
                k: to_cpu(v) if v is not None else None
                for k, v in mro.prompt_logprobs_dict.items()
            }
        return orig_get(self)

    set_attr(cls, "get_output", get_output)
    set_attr(cls, "__init__", init)
    set_attr(cls, "_jittor_sync_output", True)
    return True


PATCHES = {"vllm.v1.worker.gpu.async_utils": patch}
