"""Synchronous ``AsyncOutput`` for the Jittor shim.

vLLM hands the sampled ids to a second CUDA stream and waits on a blocking
event, so the scheduler can run while the copy lands.  Under the shim a
stream switch and an event round-trip cost milliseconds, while the payload
is eight token ids, so the copy is done inline instead and ``get_output``
finds an event that never blocks.
"""

import os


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
