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


def patch_block_tables(module):
    """Skip the per-step block-table gather while the tables cannot change.

    ``gather_block_tables`` copies each request's block ids into the input
    table every step, but those ids only change when a request is added or a
    new block is allocated.  With the same batch in between, the input table
    already holds this step's rows.
    """
    from jittor.compat.transaction import set_attr

    cls = getattr(module, "BlockTables", None)
    if cls is None or getattr(cls, "_jittor_gather_cache", False):
        return False
    if os.environ.get("JITTOR_VLLM_SKIP_IDLE_GATHER", "1") == "0":
        return False
    orig_append = cls.append_block_ids
    orig_gather = cls.gather_block_tables
    orig_apply = cls.apply_staged_writes

    def append_block_ids(self, *args, **kwargs):
        object.__setattr__(self, "_jittor_tables_dirty", True)
        object.__setattr__(self, "_jittor_staged", True)
        return orig_append(self, *args, **kwargs)

    def apply_staged_writes(self, *args, **kwargs):
        # Only append_block_ids stages a write; without one this is a
        # per-step kernel launch that rewrites the same rows.
        if (os.environ.get("JITTOR_VLLM_SKIP_IDLE_APPLY", "1") != "0"
                and not getattr(self, "_jittor_staged", True)):
            return None
        object.__setattr__(self, "_jittor_staged", False)
        return orig_apply(self, *args, **kwargs)

    def gather_block_tables(self, idx_mapping, num_reqs_padded,
                            out=None, out_ptrs=None):
        state = getattr(self, "_jittor_gather_state", None)
        if (out is None
                and not getattr(self, "_jittor_tables_dirty", True)
                and state is not None
                and state[0] == int(num_reqs_padded)
                and state[1] == int(idx_mapping.shape[0])):
            return state[2]
        try:
            result = orig_gather(self, idx_mapping, num_reqs_padded, out,
                                 out_ptrs)
        except TypeError:
            result = orig_gather(self, idx_mapping, num_reqs_padded)
        if out is None:
            object.__setattr__(self, "_jittor_tables_dirty", False)
            object.__setattr__(self, "_jittor_gather_state",
                               (int(num_reqs_padded),
                                int(idx_mapping.shape[0]), result))
        return result

    set_attr(cls, "append_block_ids", append_block_ids)
    set_attr(cls, "apply_staged_writes", apply_staged_writes)
    set_attr(cls, "gather_block_tables", gather_block_tables)
    set_attr(cls, "_jittor_gather_cache", True)
    return True


def patch_model_runner(module):
    """Skip an upload whose bytes did not change since the last one.

    ``async_copy_to_gpu`` carries the scheduler's small host arrays to
    persistent device buffers every step; they are rewritten only when the
    batch changes, so an unchanged array is an upload the device already has.
    """
    from jittor.compat.transaction import set_attr

    orig = getattr(module, "async_copy_to_gpu", None)
    if orig is None or getattr(module, "_jittor_upload_skip", False):
        return False
    if os.environ.get("JITTOR_VLLM_SKIP_IDLE_UPLOAD", "1") == "0":
        return False
    cache = {}

    def async_copy_to_gpu(x, out=None, device=None):
        key = id(out)
        try:
            payload = x.tobytes()
        except AttributeError:
            payload = None
        cached = cache.get(key)
        if (payload is not None and out is not None and cached is not None
                and cached[0] == payload):
            return cached[1]
        result = orig(x, out=out, device=device)
        if payload is not None and out is not None:
            cache[key] = (payload, result)
        return result

    set_attr(module, "async_copy_to_gpu", async_copy_to_gpu)
    set_attr(module, "_jittor_upload_skip", True)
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
           "vllm.v1.worker.gpu.block_table": patch_block_tables,
           "vllm.v1.worker.gpu.model_runner": patch_model_runner,
           "vllm.v1.worker.gpu_worker": patch_worker}
