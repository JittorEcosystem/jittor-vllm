"""Skip per-step sampler bookkeeping that only changes on new requests.

``GPUModelRunner.add_requests`` calls ``Sampler.apply_staged_writes`` on
every step, which re-copies the sampling states to the device -- eleven UVA
copies a step on the measured decode path.  Those states are only staged
from ``Sampler.add_request``, so the copy is repeated work on a decode step
that scheduled nothing new.

``JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES=0`` restores the unconditional copy.
"""

import os


def enabled():
    return os.environ.get("JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES", "1") != "0"


def patch(module):
    from jittor.compat.transaction import set_attr

    cls = getattr(module, "Sampler", None)
    if cls is None or getattr(cls, "_jittor_step_trim", False):
        return False
    orig_add = cls.add_request
    orig_apply = cls.apply_staged_writes

    def add_request(self, *args, **kwargs):
        object.__setattr__(self, "_jittor_staged", True)
        return orig_add(self, *args, **kwargs)

    def apply_staged_writes(self):
        # A sampler that never staged anything still applies once: the
        # default states (top_k, top_p) are written at construction.
        if enabled() and not getattr(self, "_jittor_staged", True):
            return None
        object.__setattr__(self, "_jittor_staged", False)
        return orig_apply(self)

    set_attr(cls, "add_request", add_request)
    set_attr(cls, "apply_staged_writes", apply_staged_writes)
    set_attr(cls, "_jittor_step_trim", True)
    return True


def patch_worker(module):
    """Skip the idle dummy pass when there is no other engine to sync with.

    The engine runs ``execute_dummy_batch`` whenever a step had no ready
    requests, for the DP/EP collective that follows it.  With one engine that
    is an eager forward per idle transition and nothing else.
    """
    from jittor.compat.transaction import set_attr

    cls = getattr(module, "Worker", None)
    if cls is None or getattr(cls, "_jittor_idle_skip", False):
        return False
    if os.environ.get("JITTOR_VLLM_SKIP_IDLE_DUMMY", "1") == "0":
        return False
    orig = cls.execute_dummy_batch

    def execute_dummy_batch(self, *args, **kwargs):
        cfg = getattr(self, "vllm_config", None)
        pc = getattr(cfg, "parallel_config", None)
        if int(getattr(pc, "data_parallel_size", 1) or 1) != 1:
            return orig(self, *args, **kwargs)
        return None

    set_attr(cls, "execute_dummy_batch", execute_dummy_batch)
    set_attr(cls, "_jittor_idle_skip", True)
    return True


PATCHES = {"vllm.v1.worker.gpu.sample.sampler": patch,
           "vllm.v1.worker.gpu_worker": patch_worker}
