"""Skip per-step sampler bookkeeping that only changes on new requests.

``GPUModelRunner.add_requests`` calls ``Sampler.apply_staged_writes`` on
every step, which re-copies the sampling states to the device -- eleven UVA
copies a step on the measured decode path.  Those states are only staged
from ``Sampler.add_request``, so the copy is repeated work on a decode step
that scheduled nothing new.

``JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES=0`` restores the unconditional copy.
"""

import inspect
import os
from functools import wraps
from threading import local


_GATHER_CONTEXT = local()


def enabled():
    return os.environ.get("JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES", "1") != "0"


def _wrap_apply_staged_writes(orig_apply, skip_enabled, *, zero_args=False):
    """Wrap ``apply_staged_writes`` to skip redundant copies when clean."""
    if zero_args:
        def apply_staged_writes(self):
            if skip_enabled() and not getattr(self, "_jittor_staged", True):
                return None
            object.__setattr__(self, "_jittor_staged", False)
            return orig_apply(self)
        return apply_staged_writes

    def apply_staged_writes(self, *args, **kwargs):
        if skip_enabled() and not getattr(self, "_jittor_staged", True):
            return None
        object.__setattr__(self, "_jittor_staged", False)
        return orig_apply(self, *args, **kwargs)
    return apply_staged_writes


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

    # A sampler that never staged anything still applies once: the
    # default states (top_k, top_p) are written at construction.
    apply_staged_writes = _wrap_apply_staged_writes(
        orig_apply, enabled, zero_args=True
    )

    set_attr(cls, "add_request", add_request)
    set_attr(cls, "apply_staged_writes", apply_staged_writes)
    set_attr(cls, "_jittor_step_trim", True)
    return True


def patch_block_tables(module):
    """Skip the per-step block-table gather while the tables cannot change.

    ``gather_block_tables`` copies each request's block ids into the input
    table every step. Reuse requires both unchanged block ids and the exact
    ordered request mapping. Only the runner supplies an authoritative host
    snapshot; standalone calls gather without a GPU-to-host synchronization.
    """
    from jittor.compat.transaction import set_attr

    cls = getattr(module, "BlockTables", None)
    if cls is None or getattr(cls, "_jittor_gather_cache", False):
        return False
    if os.environ.get("JITTOR_VLLM_SKIP_IDLE_GATHER", "1") == "0":
        return False
    orig_append = cls.append_block_ids
    orig_gather = cls.gather_block_tables
    defer_cached_rows = getattr(orig_gather, '_jittor_defer_cached_rows', None)
    orig_apply = cls.apply_staged_writes
    # Inspect the installed wrapper, which may expose fewer arguments than
    # the upstream method advertised by functools.wraps.
    parameters = inspect.signature(orig_gather, follow_wrapped=False).parameters
    accepts_outputs = 'out' in parameters and 'out_ptrs' in parameters

    def append_block_ids(self, *args, **kwargs):
        object.__setattr__(self, "_jittor_tables_dirty", True)
        object.__setattr__(self, "_jittor_staged", True)
        return orig_append(self, *args, **kwargs)

    # Only append_block_ids stages a write; without one this is a
    # per-step kernel launch that rewrites the same rows.
    apply_staged_writes = _wrap_apply_staged_writes(
        orig_apply,
        lambda: os.environ.get("JITTOR_VLLM_SKIP_IDLE_APPLY", "1") != "0",
    )

    def gather_block_tables(self, idx_mapping, num_reqs_padded,
                            out=None, out_ptrs=None):
        context = getattr(_GATHER_CONTEXT, 'current', None)
        key = None
        if (context is not None and context[0] is self
                and context[1] is idx_mapping):
            key = (int(num_reqs_padded), int(idx_mapping.shape[0]),
                   context[2], context[3])
        state = getattr(self, "_jittor_gather_state", None)
        default_output = out is None and out_ptrs is None
        if (default_output and key is not None
                and not getattr(self, "_jittor_tables_dirty", True)
                and state is not None
                and state[0] == key):
            if defer_cached_rows is not None:
                defer_cached_rows(self, idx_mapping, num_reqs_padded)
            return state[1]
        # A failed gather may already have written into the persistent rows.
        object.__setattr__(self, "_jittor_gather_state", None)
        if accepts_outputs:
            result = orig_gather(self, idx_mapping, num_reqs_padded,
                                 out=out, out_ptrs=out_ptrs)
        elif default_output:
            result = orig_gather(self, idx_mapping, num_reqs_padded)
        else:
            raise TypeError('this vLLM gather protocol does not accept output buffers')
        if default_output and key is not None:
            object.__setattr__(self, "_jittor_tables_dirty", False)
            object.__setattr__(self, "_jittor_gather_state", (key, result))
        return result

    original_dummy = getattr(cls, 'get_dummy_block_tables', None)
    if original_dummy is not None:
        @wraps(original_dummy)
        def get_dummy_block_tables(self, *args, **kwargs):
            object.__setattr__(self, '_jittor_gather_state', None)
            return original_dummy(self, *args, **kwargs)
        set_attr(cls, 'get_dummy_block_tables', get_dummy_block_tables)

    set_attr(cls, "append_block_ids", append_block_ids)
    set_attr(cls, "apply_staged_writes", apply_staged_writes)
    set_attr(cls, "gather_block_tables", gather_block_tables)
    set_attr(cls, "_jittor_gather_cache", True)
    return True


def patch_model_runner_gather_context(module):
    """Bind the runner's ordered host mapping to its paired metadata call.

    vLLM constructs idx_mapping from this same idx_mapping_np in prepare_inputs.
    Own its bytes, not an alias which the next batch can mutate. The context is
    restricted to this table/tensor and restored across exceptions/nesting.
    Missing host metadata and context parallelism keep the uncached path.
    """
    from jittor.compat.transaction import set_attr

    cls = getattr(module, 'GPUModelRunner', None)
    if (cls is None or not hasattr(cls, 'prepare_attn')
            or getattr(cls, '_jittor_gather_context', False)
            or os.environ.get('JITTOR_VLLM_SKIP_IDLE_GATHER', '1') == '0'):
        return False
    original = cls.prepare_attn

    @wraps(original)
    def prepare_attn(self, input_batch):
        import numpy as np

        mapping = getattr(input_batch, 'idx_mapping_np', None)
        context = None
        if (getattr(self, 'pcp_manager', None) is None
                and isinstance(mapping, np.ndarray)
                and mapping.dtype.kind in ('i', 'u')
                and mapping.shape == (int(input_batch.idx_mapping.shape[0]),)):
            context = (self.block_tables, input_batch.idx_mapping,
                       mapping.dtype.str, mapping.tobytes())
        previous = getattr(_GATHER_CONTEXT, 'current', None)
        _GATHER_CONTEXT.current = context
        try:
            return original(self, input_batch)
        finally:
            _GATHER_CONTEXT.current = previous

    set_attr(cls, 'prepare_attn', prepare_attn)
    set_attr(cls, '_jittor_gather_context', True)
    return True


def patch_model_runner(module):
    """Skip an upload whose bytes did not change since the last one.

    ``async_copy_to_gpu`` carries the scheduler's small host arrays to
    persistent device buffers every step; they are rewritten only when the
    batch changes, so an unchanged array is an upload the device already has.
    """
    from jittor.compat.transaction import set_attr

    gather_context = patch_model_runner_gather_context(module)
    orig = getattr(module, "async_copy_to_gpu", None)
    if orig is None or getattr(module, "_jittor_upload_skip", False):
        return gather_context
    if os.environ.get("JITTOR_VLLM_SKIP_IDLE_UPLOAD", "1") == "0":
        return gather_context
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
