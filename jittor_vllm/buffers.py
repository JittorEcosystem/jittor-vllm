"""Explicit placement and transfers for vLLM host metadata."""

from functools import wraps
import inspect
import math
import os
import sys
from threading import local
from weakref import WeakKeyDictionary

from jittor.compat.transaction import set_attr
from ._guards import (
    byte_span,
    core_kernel_op,
    core_nn_op,
    dtype_name,
    host_numpy,
    is_root_contiguous_var,
    spans_overlap,
)


_CPU_STORAGE_NP_DTYPES = {
    'bool': 'bool',
    'uint8': 'uint8',
    'int8': 'int8',
    'uint16': 'uint16',
    'int16': 'int16',
    'uint32': 'uint32',
    'int32': 'int32',
    'uint64': 'uint64',
    'int64': 'int64',
    'float16': 'float16',
    'float32': 'float32',
    'float64': 'float64',
    'complex64': 'complex64',
    'complex128': 'complex128',
}


def _is_cpu_storage_tensor(tensor):
    if getattr(tensor, 'is_cuda', False) or getattr(tensor, '_is_meta', False):
        return False
    pb = getattr(tensor, 'placement_backend', None)
    if isinstance(pb, int) and not isinstance(pb, bool) and pb > 0:
        return False
    dev = getattr(tensor, 'device', None)
    dev_type = getattr(dev, 'type', None)
    if isinstance(dev_type, str):
        return dev_type.lower() == 'cpu'
    if isinstance(dev, str):
        return dev.lower().split(':', 1)[0] == 'cpu'
    return True


def _cpu_storage_ndarray(tensor):
    """Return a writable host ndarray aliasing a CPU tensor's storage across Core pins."""
    import ctypes
    import numpy as np

    data = getattr(tensor, 'data', None)
    if isinstance(data, np.ndarray):
        return data
    src = (
        tensor.detach()
        if bool(getattr(tensor, 'requires_grad', False)) and hasattr(tensor, 'detach')
        else tensor
    )
    sync_fn = getattr(src, 'sync', None)
    data_ptr_fn = getattr(src, 'data_ptr', None)
    stride_fn = getattr(src, 'stride', None)
    if (
        callable(sync_fn)
        and callable(data_ptr_fn)
        and callable(stride_fn)
        and hasattr(src, 'shape')
        and hasattr(src, 'dtype')
        and _is_cpu_storage_tensor(src)
    ):
        has_flag = False
        for flag_name in ('is_conj', 'is_neg'):
            flag_fn = getattr(src, flag_name, None)
            if callable(flag_fn) and bool(flag_fn()):
                has_flag = True
                break
        dt_key = None if has_flag else _CPU_STORAGE_NP_DTYPES.get(dtype_name(src))
        if dt_key is not None:
            sync_fn()
            if _is_cpu_storage_tensor(src):
                np_dt = np.dtype(dt_key)
                shape = tuple(int(dim) for dim in src.shape)
                if getattr(src, '_torch_0d', False) and len(shape) == 1 and shape[0] == 1:
                    shape = ()
                if 0 in shape:
                    return np.empty(shape, dtype=np_dt)
                ptr = int(data_ptr_fn())
                if ptr > 0:
                    elem_strides = tuple(int(st) for st in stride_fn())
                    if len(shape) == 0:
                        byte_strides = ()
                        max_byte = int(np_dt.itemsize)
                    elif len(elem_strides) == len(shape) and all(st >= 0 for st in elem_strides):
                        itemsize = int(np_dt.itemsize)
                        byte_strides = tuple(st * itemsize for st in elem_strides)
                        max_elem = sum(
                            (dim - 1) * st
                            for dim, st in zip(shape, elem_strides)
                            if dim > 1
                        )
                        max_byte = (max_elem + 1) * itemsize
                    else:
                        byte_strides = None
                        max_byte = 0
                    if byte_strides is not None and max_byte > 0:
                        raw_buf = (ctypes.c_char * max_byte).from_address(ptr)
                        raw_buf._keepalive_tensor = (tensor, src)
                        return np.ndarray(
                            shape=shape,
                            dtype=np_dt,
                            buffer=raw_buf,
                            offset=0,
                            strides=byte_strides,
                        )
    if hasattr(src, 'numpy'):
        return src.numpy()
    return data


_READONLY_SAMPLE_META = '_jittor_readonly_sample_meta'
_SAMPLE_META_SNAPSHOT = '_jittor_sample_meta_snapshot'
_H2D_SYNC_BATCH = local()
_FUSED_BLOCK_METADATA_SCOPE = local()
_INDEXED_WRITE_DTYPES = frozenset((
    'bool', 'uint8', 'int8', 'int16', 'int32', 'int64',
    'float16', 'bfloat16', 'float32', 'float64',
))
_CORE_FRESH_PRODUCERS = frozenset((
    'array', 'empty', 'copy', 'contiguous', 'device_copy', 'concat',
    'matmul', 'reduce', 'random', 'index', 'reindex', 'reindex_reduce', 'where',
))


def _single_cuda_placement(tensors):
    dev_ids = set()
    for t in tensors:
        if getattr(t, 'is_cuda', True) is False:
            return False
        if getattr(t, 'placement_backend', -1) not in (-1, 1):
            return False
        dev = getattr(t, 'device', None)
        if dev is not None:
            dev_type = getattr(dev, 'type', None)
            if dev_type is not None:
                if dev_type != 'cuda':
                    return False
                dev_idx = getattr(dev, 'index', None)
                if isinstance(dev_idx, int) and not isinstance(dev_idx, bool) and dev_idx >= 0:
                    dev_ids.add(dev_idx)
            elif isinstance(dev, str):
                if dev != 'cuda' and not dev.startswith('cuda:'):
                    return False
                if dev.startswith('cuda:') and dev[5:].isdigit():
                    dev_ids.add(int(dev[5:]))
        did = getattr(t, 'device_id', -1)
        if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
            dev_ids.add(did)
    return len(dev_ids) <= 1


def _is_core_root_output(tensor):
    checked_contig = False
    for name in ('_storage_is_contiguous', 'is_contiguous'):
        fn = getattr(tensor, name, None)
        if callable(fn):
            checked_contig = True
            if not fn():
                return False
    if not checked_contig:
        return False
    if getattr(tensor, '_base', None) is not None:
        return False
    is_view = getattr(tensor, '_is_view', None)
    if callable(is_view) and is_view():
        return False
    prod_view = getattr(tensor, '_producer_is_view', None)
    if not bool(getattr(tensor, 'is_finished', False)) and callable(prod_view) and prod_view():
        return False
    for name in ('_storage_offset', 'storage_offset'):
        fn = getattr(tensor, name, None)
        if callable(fn) and int(fn()) != 0:
            return False
    return True


def _output_is_provably_fresh(tensor):
    if bool(getattr(tensor, 'is_finished', False)):
        return False
    prod_fn = getattr(tensor, '_producer_name', None)
    if not callable(prod_fn):
        return False
    try:
        return prod_fn() in _CORE_FRESH_PRODUCERS
    except Exception:
        return False


def _output_storage_token(tensor):
    fn = getattr(tensor, '_saved_storage_version', None)
    if callable(fn):
        try:
            info = fn()
            if len(info) >= 2:
                return int(info[1])
        except Exception:
            return None
    return None


def _outputs_disjoint(first, second):
    if first is second:
        return False
    tok0 = _output_storage_token(first)
    tok1 = _output_storage_token(second)
    if tok0 is not None and tok1 is not None and tok0 == tok1:
        return False
    if not (hasattr(first, '_mem_ptr_now') and hasattr(second, '_mem_ptr_now')):
        return False
    p0 = int(getattr(first, '_mem_ptr_now', 0) or 0)
    p1 = int(getattr(second, '_mem_ptr_now', 0) or 0)
    if p0 > 0 and p1 > 0:
        try:
            n0 = int(first.nbytes)
            n1 = int(second.nbytes)
        except Exception:
            return False
        return not spans_overlap((p0, p0 + n0), (p1, p1 + n1))
    if p0 == 0:
        empty_done = bool(getattr(first, 'is_finished', False)) and int(getattr(first, 'nbytes', -1)) == 0
        if not empty_done and not _output_is_provably_fresh(first):
            return False
    if p1 == 0:
        empty_done = bool(getattr(second, 'is_finished', False)) and int(getattr(second, 'nbytes', -1)) == 0
        if not empty_done and not _output_is_provably_fresh(second):
            return False
    return True


class _PendingHostCopy:
    """Receive one side-stream ``jt.fetch`` into an owned NumPy snapshot.

    FetchOp releases its pinned staging allocation after the callback, so the
    value must own its host bytes. ``sync`` publishes the fetch immediately;
    the V2 path queues several copies and publishes them once.
    """

    def __init__(self, value, *, label, timeout=120.0, sync=False):
        import jittor as jt
        import numpy as np
        from threading import Event

        self._ready = Event()
        self._array = None
        self._error = None
        self._label = label
        self._timeout = timeout
        self._handle = None
        core_fetch = core_kernel_op('fetch_async', jt)
        var_cls = getattr(jt, 'Var', None)
        positive_timeout = (
            isinstance(timeout, (int, float))
            and not isinstance(timeout, bool)
            and math.isfinite(timeout)
            and timeout > 0
        )
        if (core_fetch is not None and positive_timeout
                and isinstance(var_cls, type) and isinstance(value, var_cls)):
            self._handle = core_fetch(
                value, timeout=timeout, sync=sync, label=label,
            )
            return

        def complete(array):
            try:
                self._array = np.array(array, copy=True)
            except BaseException as error:
                self._error = error
            finally:
                self._ready.set()

        jt.fetch(value, complete)
        if sync:
            jt.sync_all(False)

    def synchronize(self):
        if self._handle is not None:
            self._array = self._handle.arrays()[0]
            return
        if not self._ready.wait(self._timeout):
            raise TimeoutError('%s did not finish' % self._label)
        if self._error is not None:
            raise RuntimeError('%s failed' % self._label) from self._error

    def query(self):
        if self._handle is not None:
            return self._handle.query()
        return self._ready.is_set()

    def wait(self, stream=None):
        self.synchronize()

    def tolist(self):
        self.synchronize()
        return self._array.tolist()


class _CompletedCopyEvent:
    """A copy that was already waited for; vLLM only needs the Event shape."""

    def synchronize(self):
        return None

    def query(self):
        return True

    def wait(self, stream=None):
        return None


def _host_snapshot_key(source, pool, device, n=None):
    """What must be equal before a GPU snapshot may be reused.

    ``tobytes`` owns its memory: a NumPy alias would miss the next in-place
    update of a sampling metadata array.
    """
    return (n, source.dtype.str, source.shape, source.strides,
            str(pool.dtype), device, source.tobytes())


def _host_snapshot_hit(cached, buffer, pool, key):
    """One cache-hit rule for UVA-backed and staged sampling snapshots."""
    return (cached is not None and cached[0] is buffer and cached[1] is pool
            and cached[2] == key and cached[3] is buffer.gpu)



_CAPABILITY_ANSWERS = {}


def _accelerator_enabled(jt, name):
    """The core capability answer, or None when the namespace is a test double.

    ``jt.capability.accelerator(name).enabled`` is the single owner of "can
    this build run this accelerator now". Adapter tests pass a minimal
    ``flags``/``compiler`` namespace with no ``capability``; those keep the
    historical flag test below rather than teaching every double the full
    capability API.

    The answer is memoized per capability object. Probing a device walks the
    sysfs/PCI node list, and this function sits on the sampling and staged
    copy paths: measured without the memo, one 32-token generation made 804
    probes and spent about a quarter of its steady-state time there. The
    entry holds the capability object so its id cannot be reused by another.
    """
    capability = getattr(jt, 'capability', None)
    if capability is None:
        return None
    key = (id(capability), name)
    cached = _CAPABILITY_ANSWERS.get(key)
    if cached is None or cached[0] is not capability:
        raw = getattr(capability.accelerator(name), 'enabled', False)
        cached = (capability, isinstance(raw, (bool, int)) and bool(raw))
        _CAPABILITY_ANSWERS[key] = cached
    return cached[1]


def _read_storage_version(var):
    """Return an immutable storage-version token for *var*, or None if untrackable."""
    if var is None:
        return None
    fn = getattr(var, "_saved_storage_version", None)
    raw = fn() if callable(fn) else getattr(var, "_version", None)
    return tuple(raw) if isinstance(raw, (tuple, list)) else raw


def _cached_prefix_view(buf, n: int):
    """Return buf[:n] reusing a cached view while buf.var_ptr is unchanged."""
    n = int(n)
    vptr = getattr(buf, "var_ptr", None)
    if vptr is None:
        return buf[:n]
    cache = getattr(buf, "_acl_prefix_view_cache", None)
    if cache is None:
        cache = {}
        try:
            buf._acl_prefix_view_cache = cache
        except Exception:
            return buf[:n]
    key = (vptr, n)
    view = cache.get(key)
    if view is not None:
        return view
    view = buf[:n]
    if len(cache) >= 8:
        cache.clear()
    cache[key] = view
    return view


def _acl_active(jt):
    """The Torch CUDA facade also names ACL, but CUDA kernels cannot run there."""
    enabled = _accelerator_enabled(jt, 'acl')
    if enabled is False:
        return False
    if enabled is None:
        compiler = getattr(jt, 'compiler', None)
        has_acl = getattr(compiler, 'has_acl', 0) if compiler is not None else 0
        if not (isinstance(has_acl, (bool, int)) and bool(has_acl)):
            return False
    flags = getattr(jt, 'flags', None)
    use_acl = getattr(flags, 'use_acl', 0) if flags is not None else 0
    return isinstance(use_acl, (bool, int)) and bool(use_acl)


def _sync_indirect_vars(jt, tensors):
    """Flush pending lazy ops on buffers accessed via raw uint64 pointer tables."""
    var_cls = getattr(jt, 'Var', None)
    sync_fn = getattr(jt, 'sync', None)
    if var_cls is None or not callable(sync_fn):
        return
    pending = [
        t for t in tensors
        if isinstance(t, var_cls) and not bool(getattr(t, 'is_finished', True))
    ]
    if pending:
        sync_fn(pending, False)


def _sync_block_table_vars(jt, table, extra=()):
    """Flush pending lazy ops on BlockTables buffers before pointer-indirected Triton launches."""
    if getattr(table, 'num_kv_cache_groups', 0) <= 0:
        return
    tensors = [b.gpu for b in table.block_tables]
    if extra:
        tensors.extend(extra)
    _sync_indirect_vars(jt, tensors)


def _apply_indexed_staged_write(staged):
    """Apply independent staged rows through one ordered device update."""
    import numpy as np
    import torch

    rows = staged._staged_write_indices
    if not rows:
        return True
    target = staged.gpu
    if target.ndim not in (1, 2) or not target.is_contiguous() or target.device.type != 'cuda':
        return False

    import jittor as jt
    row_width = int(target.shape[1]) if target.ndim == 2 else 1
    positions = []
    previous = 0
    seen_rows = set()
    rows_distinct = True
    for row, start, end in zip(rows, staged._staged_write_starts, staged._staged_write_cu_lens):
        count = end - previous
        if row < 0 or row >= target.shape[0] or start < 0 or start + count > row_width:
            return False
        if rows_distinct:
            if row in seen_rows:
                rows_distinct = False
            else:
                seen_rows.add(row)
        first = row * row_width + start
        positions.append(np.arange(first, first + count, dtype=np.int64))
        previous = end
    offsets = positions[0] if len(positions) == 1 else np.concatenate(positions)
    if not rows_distinct and np.unique(offsets).size != offsets.size:
        # Retain the upstream scheduling semantics for overlapping updates.
        return False
    if offsets.size == 0:
        staged.clear_staged_writes()
        return True
    values = torch.tensor(staged._staged_write_contents, dtype=staged.dtype, device=staged.device)
    indices = torch.tensor(offsets, dtype=torch.long, device=staged.device)
    var_cls = getattr(jt, 'Var', None)
    if (var_cls is not None and isinstance(target, var_cls)
            and isinstance(values, var_cls) and isinstance(indices, var_cls)
            and target.dtype == values.dtype
            and getattr(target, 'is_contiguous', lambda: False)()
            and getattr(target, 'storage_offset', lambda: -1)() == 0
            and os.environ.get('JITTOR_VLLM_NATIVE_STAGED_SCATTER', '1') != '0'):
        core_iw = core_kernel_op('indexed_write_', jt)
        if (core_iw is not None
                and dtype_name(target) in _INDEXED_WRITE_DTYPES
                and dtype_name(values) == dtype_name(target)
                and dtype_name(indices) in ('int32', 'int64')
                and len(indices.shape) == 1
                and len(values.shape) == 1
                and int(values.shape[0]) == int(indices.shape[0])
                and _single_cuda_placement((target, indices, values))
                and _is_core_root_output(target)
                and not any(getattr(t, 'requires_grad', False)
                            for t in (target, indices, values))):
            core_iw(target, indices, values, check_bounds=False)
        else:
            cuda_src = r'''
            __global__ static void staged_scatter_native(
                    const in0_type* __restrict__ idx,
                    const in1_type* __restrict__ val,
                    out0_type* __restrict__ dst,
                    int64_t n) {
                int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) dst[idx[i]] = val[i];
            }
            int64_t n = in0->num;
            if (n > 0) {
                int blocks = (int)((n + 255) / 256);
                staged_scatter_native<<<blocks, 256>>>(in0_p, in1_p, out0_p, n);
                CHECK(0 == cudaGetLastError());
            }
            '''
            jt.code(inputs=[indices, values], outputs=[target], cuda_src=cuda_src)
    else:
        target.view(-1).index_copy_(0, indices, values)
    sync_fn = getattr(jt, 'sync', None)
    if var_cls is not None and isinstance(target, var_cls) and callable(sync_fn):
        sync_fn([target], False)
    staged.clear_staged_writes()
    return True


def patch_buffer_pool(module):
    cls = module.UvaBufferPool
    if getattr(cls, '_jittor_explicit_transfer', False):
        return False

    original_async_copy = getattr(module, 'async_copy_to_gpu', None)
    original_pool_init = cls.__init__

    @wraps(original_pool_init)
    def pool_init(self, size, dtype, max_concurrency=None):
        import jittor as jt

        if not _acl_active(jt):
            return original_pool_init(
                self, size, dtype, max_concurrency=max_concurrency)
        # ACL has no mapped CUDA UVA. The copy_to_uva patch below supplies an
        # owned device tensor, so allocating native UvaBuffer objects here
        # would only raise "UVA is not available" before the copy can run.
        self.size = size
        self.dtype = dtype
        self.max_concurrency = (max_concurrency if max_concurrency is not None
                                else getattr(module, '_DEFAULT_MAX_CONCURRENCY', 2))
        self._curr = 0
        self._uva_bufs = []

    set_attr(cls, '__init__', pool_init)
    if original_async_copy is not None:
        @wraps(original_async_copy)
        def async_copy_to_gpu(x, out=None, device=None):
            import jittor as jt
            import numpy as np
            import torch

            if _acl_active(jt):
                source = (torch.from_numpy(np.ascontiguousarray(x))
                          if isinstance(x, np.ndarray) else x)
                if out is not None:
                    return out.copy_(source.to(out.device))
                assert device is not None
                return source.to(device)

            # Jittor's pin_memory() creates another ordinary host allocation;
            # it cannot make this transfer asynchronous. Small, contiguous
            # NumPy metadata can go directly to its CUDA destination.
            if (os.environ.get('JITTOR_VLLM_DIRECT_NUMPY_H2D', '1') == '0'
                    or not isinstance(x, np.ndarray)
                    or not x.flags.c_contiguous
                    or x.nbytes > 4096):
                return original_async_copy(x, out=out, device=device)
            source = torch.from_numpy(x)
            if out is not None:
                return out.copy_(source)
            assert device is not None
            return source.to(device)

        set_attr(module, 'async_copy_to_gpu', async_copy_to_gpu)

    def copy_to_uva(self, x):
        import torch
        # vLLM mutates the CPU/NumPy source after creating the GPU view.
        # A one-time copy cannot provide UVA aliasing. Snapshot each submitted
        # update instead; separate allocations preserve outstanding consumers
        # when the original pool rotates back to a previously used slot.
        if isinstance(x, torch.Tensor):
            result = x.to(device='cuda', dtype=self.dtype)
            # CPU -> CUDA ``to`` already owns an independent destination. The
            # extra clone used to copy that destination a second time on every
            # sampling-state update. Retain the clone only for the unusual
            # case where the source was already the requested CUDA tensor.
            if result is x:
                result = result.clone()
        else:
            import jittor as jt
            import numpy as np
            pending = getattr(_H2D_SYNC_BATCH, 'sources', None)
            if pending is not None:
                # The original NumPy array may be mutated by the next
                # scheduler step before Jittor submits the deferred H2D.
                source = np.array(x, copy=True)
                result = torch.tensor(source, device='cuda', dtype=self.dtype)
                pending.append(source)
            else:
                var_cls = getattr(jt, 'Var', None)
                async_uva = (var_cls is not None
                             and os.environ.get('JITTOR_VLLM_ASYNC_UVA_COPY', '1') != '0')
                source = np.array(x, copy=True) if async_uva else x
                result = torch.tensor(source, device='cuda', dtype=self.dtype)
                if os.environ.get('JITTOR_VLLM_UVA_COPY_SYNC', '1') != '0':
                    if async_uva and isinstance(result, var_cls):
                        # Async H2D submission on the CUDA stream: `source` is
                        # an owned private pageable copy so CUDA stages its
                        # bytes before returning without stalling on prior GPU work.
                        jt.sync([result], False)
                    else:
                        torch.cuda.synchronize()
        return result

    set_attr(cls, 'copy_to_uva', copy_to_uva)
    staged = getattr(module, 'StagedWriteTensor', None)
    if staged is not None:
        original_staged_init = staged.__init__
        original_apply_write = staged.apply_write

        @wraps(original_staged_init)
        def staged_init(self, *args, **kwargs):
            import jittor as jt
            acl = _acl_active(jt)
            if acl and kwargs.get('uva_instead_of_gpu'):
                # RequestState.all_token_ids uses UVA by default. ACL cannot
                # expose a device alias of host memory, so own device storage.
                kwargs = dict(kwargs, uva_instead_of_gpu=False)
            original_staged_init(self, *args, **kwargs)
            if acl:
                import numpy as np
                dtype = np.dtype(str(self.dtype).split('.')[-1])
                self._jittor_acl_host_mirror = np.zeros(
                    tuple(int(n) for n in self.gpu.shape), dtype=dtype)

        @wraps(original_apply_write)
        def apply_staged_write(self):
            import jittor as jt
            if _native_cuda_active(jt) and _apply_indexed_staged_write(self):
                return None
            if not _acl_active(jt):
                return original_apply_write(self)
            import numpy as np
            import torch

            mirror = self._jittor_acl_host_mirror
            previous = 0
            for row, start, end in zip(
                    self._staged_write_indices, self._staged_write_starts,
                    self._staged_write_cu_lens):
                length = end - previous
                values = np.asarray(
                    self._staged_write_contents[previous:end],
                    dtype=mirror.dtype)
                mirror[row, start:start + length] = values
                self.gpu[row, start:start + length].copy_(
                    torch.from_numpy(values).to(self.device))
                previous = end
            self.clear_staged_writes()

        set_attr(staged, '__init__', staged_init)
        set_attr(staged, 'apply_write', apply_staged_write)
    fused_writer = getattr(module, 'FusedStagedWriter', None)
    if fused_writer is not None:
        original_fused_apply = fused_writer.apply

        @wraps(original_fused_apply)
        def fused_apply(self, tensors, output_ptrs, output_strides):
            import jittor as jt
            if not _acl_active(jt):
                _sync_indirect_vars(jt, (t.gpu for t in tensors))
                return original_fused_apply(
                    self, tensors, output_ptrs, output_strides)
            for tensor in tensors:
                tensor.apply_write()

        set_attr(fused_writer, 'apply', fused_apply)
    tensor_cls = getattr(module, 'UvaBackedTensor', None)
    if tensor_cls is not None:
        original_tensor_copy = tensor_cls.copy_to_uva

        @wraps(original_tensor_copy)
        def copy_readonly_sample_meta(self, n=None):
            if not getattr(self, _READONLY_SAMPLE_META, False):
                return original_tensor_copy(self, n)

            import torch

            source = self.np[:n] if n is not None else self.np
            pool = self.pool
            key = _host_snapshot_key(
                source, pool, torch.cuda.current_device(), n)
            cached = getattr(self, _SAMPLE_META_SNAPSHOT, None)
            if _host_snapshot_hit(cached, self, pool, key):
                return self.gpu

            # A failed copy must be retried even if the host array is later
            # restored to its previous contents.
            setattr(self, _SAMPLE_META_SNAPSHOT, None)
            result = original_tensor_copy(self, n)
            setattr(self, _SAMPLE_META_SNAPSHOT, (self, pool, key, result))
            return result

        set_attr(tensor_cls, 'copy_to_uva', copy_readonly_sample_meta)
    set_attr(cls, '_jittor_explicit_transfer', True)
    return True


def patch_model_runner_h2d_batch(module):
    """Coalesce stable-decode H2D publication on the worker thread only.

    Experimental: the owned NumPy sources stay live until the ordinary input
    preparation boundary. No cross-thread call into Jittor is permitted.
    """
    if (os.environ.get('JITTOR_VLLM_EXPERIMENTAL_BATCH_H2D_SYNC') != '1'
            or os.environ.get('JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH', '1') == '0'):
        return False
    cls = module.GPUModelRunner
    if getattr(cls, '_jittor_batch_h2d_sync', False):
        return False
    original_execute = cls.execute_model
    original_prepare = cls.prepare_inputs

    def _flush_h2d_batch(jt):
        pending = getattr(_H2D_SYNC_BATCH, 'sources', None)
        if pending is not None:
            try:
                if pending:
                    jt.sync_all(True)
            finally:
                _H2D_SYNC_BATCH.sources = None

    @wraps(original_execute)
    def execute_model(self, scheduler_output, *args, **kwargs):
        import jittor as jt

        # Only a steady, fixed-shape decode is eligible. All request turnover,
        # speculative decoding, profiling and graph warmup use the old path.
        tokens = scheduler_output.num_scheduled_tokens
        dummy_run = kwargs.get('dummy_run', args[1] if len(args) > 1 else False)
        is_profile = kwargs.get('is_profile', args[3] if len(args) > 3 else False)
        eligible = (not dummy_run and not is_profile
                    and not scheduler_output.scheduled_new_reqs
                    and not getattr(scheduler_output, 'finished_req_ids', ())
                    and len(tokens) == 1 and next(iter(tokens.values())) == 1
                    and _native_cuda_active(jt)
                    and getattr(_H2D_SYNC_BATCH, 'sources', None) is None)
        if not eligible:
            return original_execute(self, scheduler_output, *args, **kwargs)
        _H2D_SYNC_BATCH.sources = []
        try:
            return original_execute(self, scheduler_output, *args, **kwargs)
        finally:
            _flush_h2d_batch(jt)

    @wraps(original_prepare)
    def prepare_inputs(self, *args, **kwargs):
        import jittor as jt

        result = original_prepare(self, *args, **kwargs)
        _flush_h2d_batch(jt)
        return result

    set_attr(cls, 'execute_model', execute_model)
    set_attr(cls, 'prepare_inputs', prepare_inputs)
    set_attr(cls, '_jittor_batch_h2d_sync', True)
    return True


def patch_sampling_states(module):
    """Reuse unchanged, read-only sampling metadata (validated with eager CUDA).

    The five arrays below are inputs to sampling kernels; unlike general UVA
    buffers, their GPU snapshots are not written by those kernels. Compare
    actual host contents because request admission mutates NumPy views directly.
    Changed submissions still use the pool's synchronized, fresh allocation.
    """
    cls = module.SamplingStates
    if getattr(cls, '_jittor_sampling_snapshots', False):
        return False
    original = cls.apply_staged_writes
    snapshots = WeakKeyDictionary()
    fields = ('temperature', 'top_p', 'top_k', 'min_p', 'seeds')

    @wraps(original)
    def apply_staged_writes(self):
        import torch

        device = torch.cuda.current_device()
        previous = snapshots.get(self)
        if previous is None:
            previous = {}
            snapshots[self] = previous
        for name in fields:
            buffer = getattr(self, name)
            pool = buffer.pool
            source = buffer.np
            # bytes owns its memory: retaining a NumPy alias would miss the
            # next in-place update. Metadata changes also force publication.
            key = _host_snapshot_key(source, pool, device)
            cached = previous.get(name)
            if _host_snapshot_hit(cached, buffer, pool, key):
                continue
            # A failed submission must be retried, even if the caller later
            # restores old host values. Never reuse or overwrite old storage.
            previous.pop(name, None)
            result = buffer.copy_to_uva()
            previous[name] = (buffer, pool, key, result)

    set_attr(cls, 'apply_staged_writes', apply_staged_writes)
    set_attr(cls, '_jittor_sampling_snapshots', True)
    return True


_GREEDY_ARGMAX = '_jittor_greedy_argmax'
_DECODE_COUNT_CACHE = '_jittor_decode_count_cache'
_STATIC_NUMPY = '_jittor_static_numpy'
_PENDING_COMBINE = {}


def _native_cuda_active(jt):
    """Only CUDA can compile the cuda_src metadata kernels below.

    On Ascend, ``use_cuda`` is the compatibility spelling for ``use_acl``;
    checking that flag alone incorrectly sends CUDA source to the ACL JIT.
    Fail closed when the compiler capabilities are unavailable.
    """
    enabled = _accelerator_enabled(jt, 'cuda')
    if enabled is None:
        compiler = getattr(jt, 'compiler', None)
        enabled = bool(compiler is not None and getattr(compiler, 'has_cuda', 0))
    flags = getattr(jt, 'flags', None)
    return bool(flags is not None and getattr(flags, 'use_cuda', 0) and enabled and not _acl_active(jt))


def _native_metadata_batch_eligible(num_reqs):
    """Which decode batch sizes may use the native metadata kernels.

    Enabled for every positive decode batch size by default
    (``JITTOR_VLLM_NATIVE_METADATA_ANY=0`` restores the narrow ``n=1`` /
    opt-in ``n=4`` policy). Each unseen batch size compiles once and is cached
    on disk.
    """
    if num_reqs <= 0:
        return False
    if os.environ.get('JITTOR_VLLM_NATIVE_METADATA_ANY', '1') != '0':
        return True
    from .qwen35 import active
    return (num_reqs == 1 or
            (num_reqs == 4 and
             (os.environ.get('JITTOR_VLLM_NATIVE_METADATA_BATCH4') == '1' or active())))


def _pop_pending_combine(idx_mapping):
    pending = _PENDING_COMBINE.pop(id(idx_mapping), None)
    if pending is not None and pending[0] is idx_mapping:
        return pending
    return None


def _flush_pending_combine(idx_mapping):
    pending = _pop_pending_combine(idx_mapping)
    if pending is not None:
        import jittor as jt
        jt.sync([pending[1], pending[2]], False)


def patch_async_copy_to_np(module):
    """Return immutable host snapshots without repeating a synchronous D2H.

    vLLM's ``x.to('cpu', non_blocking=True).numpy()`` is synchronous through the
    Torch facade. The steady non-speculative decode path uses a cached
    ``num_sampled == 1`` tensor; copying that constant every token only drains
    the stream. An opt-in branch uses Jittor's side-stream ``fetch`` for the
    sampled IDs, with a callback-owned host snapshot and a bounded wait.
    """
    if getattr(module, '_jittor_static_numpy_copy', False):
        return False
    original = module.async_copy_to_np
    original_async_init = module.AsyncOutput.__init__
    try:
        copy_signature = inspect.signature(original, follow_wrapped=False)
    except (TypeError, ValueError):
        # An opaque helper has no reviewed call contract to optimize.
        return False
    copy_parameters = tuple(copy_signature.parameters.values())
    if (len(copy_parameters) != 1
            or copy_parameters[0].kind not in (
                inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            or copy_parameters[0].default is not inspect.Parameter.empty):
        return False
    try:
        constructor_parameters = tuple(inspect.signature(
            original_async_init, follow_wrapped=False).parameters.values())
    except (TypeError, ValueError):
        constructor_parameters = ()
    legacy_names = ('self', 'model_runner_output', 'sampler_output',
                    'num_sampled_tokens', 'main_stream', 'copy_stream')
    legacy_constructor = (
        tuple(parameter.name for parameter in constructor_parameters) == legacy_names
        and all(parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                and parameter.default is inspect.Parameter.empty
                for parameter in constructor_parameters))
    direct_readback = os.environ.get('JITTOR_VLLM_DIRECT_D2H', '1') != '0'
    raw_async_fetch = os.environ.get('JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH')
    if raw_async_fetch == '1':
        async_fetch = direct_readback
        if async_fetch:
            if os.environ.get('JITTOR_VLLM_UVA_COPY_SYNC', '1') == '0':
                raise RuntimeError(
                    'experimental asynchronous token fetch requires synchronized '
                    'temporary H2D source copies')
            import jittor as jt
            if _acl_active(jt):
                raise NotImplementedError(
                    'experimental asynchronous vLLM token fetch is CUDA-only')
    elif raw_async_fetch == '0' or not direct_readback:
        async_fetch = False
    else:
        import jittor as jt
        async_fetch = (
            _native_cuda_active(jt)
            and os.environ.get('JITTOR_VLLM_UVA_COPY_SYNC', '1') != '0'
        )

    class AsyncFetchedNumpy(_PendingHostCopy):
        """Receive Jittor's side-stream fetch on a Python callback."""

        def __init__(self, value):
            super().__init__(value, label='asynchronous Jittor token fetch',
                             timeout=20.0, sync=True)

    @wraps(original)
    def async_copy_to_np(*args, **kwargs):
        # Keep the original single-argument keyword spelling (upstream uses
        # `x`, older consumers also expose `value`) and its binding errors.
        # ``Signature.bind`` builds a BoundArguments with a fresh ordered
        # mapping and runs twice per decode step; the engine's own call is a
        # single positional operand, which the signature check above already
        # proved is the only accepted shape. Take it directly and leave the
        # general binding to the spellings that need it.
        if len(args) == 1 and not kwargs:
            value = args[0]
        else:
            bound = copy_signature.bind(*args, **kwargs)
            value = bound.arguments[copy_parameters[0].name]
        snapshot = getattr(value, _STATIC_NUMPY, None)
        if snapshot is not None:
            return snapshot
        # Through the Torch facade, ``to('cpu').numpy()`` builds an extra lazy
        # transfer Var and then immediately waits for it. Native ``numpy()``
        # performs the same required synchronous readback in one operation.
        return host_numpy(value) if direct_readback else original(*args, **kwargs)

    CompletedCopyEvent = _CompletedCopyEvent

    @wraps(original_async_init)
    def async_output_init(self, model_runner_output, sampler_output,
                          num_sampled_tokens, main_stream, copy_stream):
        static_counts = getattr(num_sampled_tokens, _STATIC_NUMPY, None)
        if (not direct_readback or static_counts is None
                or sampler_output.logprobs_tensors is not None
                or sampler_output.num_nans is not None):
            return original_async_init(
                self, model_runner_output, sampler_output,
                num_sampled_tokens, main_stream, copy_stream)

        # The default ``numpy()`` path already waits; a compatibility Event
        # would perform a second ``sync_all(True)``. The async fetch path
        # (enabled by default on native CUDA; ``JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH=0``
        # disables it) instead signals its own host callback. Keep prompt-logprob
        # copies on the known synchronous path until their lifetime is tested.
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        self.sampled_token_ids = (
            AsyncFetchedNumpy(sampler_output.sampled_token_ids)
            if async_fetch and not model_runner_output.prompt_logprobs_dict else
            async_copy_to_np(sampler_output.sampled_token_ids))
        self.logprobs_tensors = None
        self.num_nans = None
        self.num_sampled_tokens_np = static_counts
        self.prompt_logprobs_dict = {
            key: (value.to_cpu_nonblocking() if value is not None else None)
            for key, value in model_runner_output.prompt_logprobs_dict.items()
        }
        self.copy_event = CompletedCopyEvent()

    set_attr(module, 'async_copy_to_np', async_copy_to_np)
    # 0.29 adds EP fault handling, routed experts and sampling-mask state.
    # Preserve modern/unknown constructors themselves, including any future
    # fields, arguments and failures; this legacy shortcut does not own them.
    if legacy_constructor:
        set_attr(module.AsyncOutput, '__init__', async_output_init)
    set_attr(module, '_jittor_static_numpy_copy', True)
    return True


def patch_decode_metadata(module):
    """Use a native Jittor CUDA op for position/sequence metadata updates.

    The upstream Triton kernel is tiny, but entering the compatibility bridge
    costs more than the kernel for batch-1 decode. A native op stays lazy until
    the following dependent launch submits the input graph, so no additional
    device synchronization is introduced.
    """
    marker = '_jittor_native_decode_metadata'
    if (getattr(module, marker, False)
            or os.environ.get('JITTOR_VLLM_NATIVE_METADATA', '1') == '0'):
        return False
    original = module.prepare_pos_seq_lens
    original_prefill = module.prepare_prefill_inputs
    original_combine = module.combine_sampled_and_draft_tokens
    original_counts = module.get_num_sampled_and_rejected
    original_post_update = module.post_update
    original_post_computed = module.post_update_num_computed_tokens
    original_expand = module.expand_idx_mapping

    @wraps(original_prefill)
    def prepare_prefill_inputs(input_ids, next_prefill_tokens, idx_mapping,
                               query_start_loc, all_token_ids, prefill_len,
                               num_computed_tokens):
        import jittor as jt
        if not _acl_active(jt):
            tensors = (input_ids, next_prefill_tokens, idx_mapping,
                       query_start_loc, all_token_ids, prefill_len,
                       num_computed_tokens)
            num_reqs = int(idx_mapping.shape[0])
            if (os.environ.get('JITTOR_VLLM_NATIVE_PREFILL_INPUTS', '1') != '0'
                    and _native_cuda_active(jt)
                    and num_reqs > 0
                    and all(isinstance(v, jt.Var) and v.is_contiguous()
                            and getattr(v, 'storage_offset', lambda: -1)() == 0 for v in tensors)
                    and input_ids.ndim == 1
                    and next_prefill_tokens.ndim == 2
                    and all_token_ids.ndim == 2):
                core_gather = core_nn_op('ragged_gather_rows', jt)
                if core_gather is not None:
                    num_states = int(all_token_ids.shape[0])
                    if (all(dtype_name(v) in ('int32', 'int64') for v in tensors)
                            and _single_cuda_placement(tensors)
                            and len(idx_mapping.shape) == 1
                            and len(query_start_loc.shape) == 1
                            and int(query_start_loc.shape[0]) == num_reqs + 1
                            and len(prefill_len.shape) == 1
                            and int(prefill_len.shape[0]) == num_states
                            and len(num_computed_tokens.shape) == 1
                            and int(num_computed_tokens.shape[0]) == num_states
                            and int(next_prefill_tokens.shape[1]) == num_states
                            and _is_core_root_output(input_ids)
                            and _is_core_root_output(next_prefill_tokens)
                            and _outputs_disjoint(input_ids, next_prefill_tokens)
                            and not any(getattr(v, 'requires_grad', False) for v in tensors)):
                        core_gather(
                            idx_mapping,
                            query_start_loc,
                            all_token_ids,
                            prefill_len,
                            num_computed_tokens,
                            out_tokens=input_ids,
                            out_lookahead=next_prefill_tokens,
                        )
                        return None
                cuda_src = r'''
                __global__ static void prepare_prefill_inputs_native(
                        const in0_type* __restrict__ idx_mapping,
                        const in1_type* __restrict__ query_start_loc,
                        const in2_type* __restrict__ all_token_ids,
                        const in3_type* __restrict__ prefill_lens,
                        const in4_type* __restrict__ num_computed_tokens,
                        out0_type* __restrict__ input_ids,
                        out1_type* __restrict__ next_prefill_tokens,
                        int64_t all_stride, int num_lookahead, int64_t next_stride) {
                    int batch_idx = blockIdx.x;
                    int req_state_idx = int(idx_mapping[batch_idx]);
                    int pl = int(prefill_lens[req_state_idx]);
                    int num_computed = int(num_computed_tokens[req_state_idx]);
                    if (num_computed >= pl) return;
                    int q_start = int(query_start_loc[batch_idx]);
                    int q_end = int(query_start_loc[batch_idx + 1]);
                    int q_len = q_end - q_start;
                    const in2_type* req_ptr = all_token_ids + (int64_t)req_state_idx * all_stride;
                    for (int i = threadIdx.x; i < q_len; i += blockDim.x) {
                        input_ids[q_start + i] = out0_type(req_ptr[num_computed + i]);
                    }
                    for (int la = threadIdx.x; la < num_lookahead; la += blockDim.x) {
                        int pos = num_computed + q_len + la;
                        out1_type tok = (pos < pl) ? out1_type(req_ptr[pos]) : out1_type(0);
                        next_prefill_tokens[(int64_t)la * next_stride + req_state_idx] = tok;
                    }
                }
                prepare_prefill_inputs_native<<<(int)in0_shape0, 256>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p,
                    (int64_t)in2_shape1, (int)out1_shape0, (int64_t)out1_shape1);
                CHECK(0 == cudaGetLastError());
                '''
                jt.code(
                    inputs=[idx_mapping, query_start_loc, all_token_ids,
                            prefill_len, num_computed_tokens],
                    outputs=[input_ids, next_prefill_tokens],
                    cuda_src=cuda_src)
                return None
            return original_prefill(
                input_ids, next_prefill_tokens, idx_mapping, query_start_loc,
                all_token_ids, prefill_len, num_computed_tokens)
        request_ids = host_numpy(idx_mapping)
        starts = host_numpy(query_start_loc)
        limits = host_numpy(prefill_len)
        computed = host_numpy(num_computed_tokens)
        for batch, state in enumerate(request_ids):
            state = int(state)
            base = int(computed[state])
            limit = int(limits[state])
            if base >= limit:
                continue
            start, end = int(starts[batch]), int(starts[batch + 1])
            count = end - start
            input_ids[start:end].copy_(
                all_token_ids[state, base:base + count])
            if base + count < limit:
                next_prefill_tokens[state:state + 1].copy_(
                    all_token_ids[state, base + count:base + count + 1])
        return None

    @wraps(original)
    def prepare_pos_seq_lens(idx_mapping, query_start_loc,
                             num_computed_tokens, pos, seq_lens):
        import jittor as jt

        if _acl_active(jt):
            import numpy as np
            import torch
            request_ids = host_numpy(idx_mapping)
            starts = host_numpy(query_start_loc)
            computed = host_numpy(num_computed_tokens)
            positions = np.empty(int(starts[-1]), dtype=np.int64)
            lengths = np.zeros(int(seq_lens.shape[0]), dtype=np.int32)
            for batch, state in enumerate(request_ids):
                start, end = int(starts[batch]), int(starts[batch + 1])
                base = int(computed[int(state)])
                positions[start:end] = np.arange(
                    base, base + end - start, dtype=np.int64)
                lengths[batch] = base + end - start
            if len(positions):
                pos[:len(positions)].copy_(
                    torch.from_numpy(positions).to(pos.device))
            seq_lens.copy_(torch.from_numpy(lengths).to(seq_lens.device))
            return None

        tensors = (idx_mapping, query_start_loc, num_computed_tokens,
                   pos, seq_lens)
        if not (_native_cuda_active(jt)
                and _native_metadata_batch_eligible(
                    int(idx_mapping.shape[0]))
                and all(isinstance(value, jt.Var) for value in tensors)):
            return original(idx_mapping, query_start_loc,
                            num_computed_tokens, pos, seq_lens)
        num_reqs = int(idx_mapping.shape[0])
        max_num_reqs = int(seq_lens.shape[0])
        core_pos = core_nn_op('ragged_positions', jt)
        if (core_pos is not None
                and all(dtype_name(v) in ('int32', 'int64') for v in tensors)
                and _single_cuda_placement(tensors)
                and len(idx_mapping.shape) == 1
                and len(query_start_loc.shape) == 1
                and int(query_start_loc.shape[0]) == num_reqs + 1
                and len(num_computed_tokens.shape) == 1
                and len(pos.shape) == 1
                and len(seq_lens.shape) == 1
                and max_num_reqs >= num_reqs
                and _is_core_root_output(pos)
                and _is_core_root_output(seq_lens)
                and _outputs_disjoint(pos, seq_lens)
                and not any(getattr(v, 'requires_grad', False) for v in tensors)):
            core_pos(
                idx_mapping,
                query_start_loc,
                num_computed_tokens,
                out_positions=pos,
                out_seq_lens=seq_lens,
            )
            return None
        cuda_src = r'''
        __global__ static void prepare_pos_seq_lens_native(
                const in0_type* idx_mapping,
                const in1_type* query_start_loc,
                const in2_type* num_computed_tokens,
                out0_type* positions,
                out1_type* seq_lens) {
            int req = blockIdx.x;
            if (req == %(num_reqs)d) {
                for (int i = %(num_reqs)d + threadIdx.x;
                     i < %(max_num_reqs)d; i += blockDim.x)
                    seq_lens[i] = out1_type(0);
                return;
            }
            int state = int(idx_mapping[req]);
            int computed = int(num_computed_tokens[state]);
            int start = int(query_start_loc[req]);
            int end = int(query_start_loc[req + 1]);
            if (threadIdx.x == 0)
                seq_lens[req] = out1_type(computed + end - start);
            for (int i = start + threadIdx.x; i < end; i += blockDim.x)
                positions[i] = out0_type(computed + i - start);
        }
        prepare_pos_seq_lens_native<<<%(blocks)d, 256>>>(
            in0_p, in1_p, in2_p, out0_p, out1_p);
        CHECK(0 == cudaGetLastError());
        ''' % {
            'num_reqs': num_reqs,
            'max_num_reqs': max_num_reqs,
            'blocks': num_reqs + 1,
        }
        jt.code(inputs=[idx_mapping, query_start_loc, num_computed_tokens],
                outputs=[pos, seq_lens], cuda_src=cuda_src)
        return None

    @wraps(original_combine)
    def combine_sampled_and_draft_tokens(
            input_ids, idx_mapping, last_sampled_tokens, query_start_loc,
            seq_lens, prefill_len, draft_tokens, cu_num_logits, num_logits,
            num_new_sampled_tokens=1):
        import jittor as jt
        import torch

        if _acl_active(jt):
            import numpy as np
            if num_new_sampled_tokens not in (0, 1):
                raise ValueError('num_new_sampled_tokens must be 0 or 1')
            request_ids = host_numpy(idx_mapping)
            starts = host_numpy(query_start_loc)
            lengths = host_numpy(seq_lens)
            prefill = host_numpy(prefill_len)
            offsets = host_numpy(cu_num_logits)
            indices = np.empty(int(num_logits), dtype=np.int64)
            for batch, state in enumerate(request_ids):
                state = int(state)
                left, right = int(offsets[batch]), int(offsets[batch + 1])
                count = right - left
                end = int(starts[batch + 1])
                beginning = end - count
                indices[left:right] = np.arange(
                    beginning, end, dtype=np.int64)
                if int(lengths[batch]) <= int(prefill[state]):
                    continue
                if num_new_sampled_tokens:
                    input_ids[beginning:beginning + 1].copy_(
                        last_sampled_tokens[state, 0:1])
                draft_count = count - num_new_sampled_tokens
                if draft_count > 0:
                    input_ids[end - draft_count:end].copy_(
                        draft_tokens[state, :draft_count])
            return torch.from_numpy(indices).to(input_ids.device)

        tensors = (input_ids, idx_mapping, last_sampled_tokens,
                   query_start_loc, seq_lens, prefill_len, draft_tokens,
                   cu_num_logits)
        can_defer = (
            os.environ.get('JITTOR_VLLM_FUSED_BLOCK_METADATA', '1') != '0'
            and _native_cuda_active(jt)
            and _native_metadata_batch_eligible(
                int(idx_mapping.shape[0]))
            and num_new_sampled_tokens in (0, 1)
            and all(isinstance(value, jt.Var) for value in tensors)
        )
        if not can_defer:
            return original_combine(
                input_ids, idx_mapping, last_sampled_tokens,
                query_start_loc, seq_lens, prefill_len, draft_tokens,
                cu_num_logits, num_logits, num_new_sampled_tokens)

        # This op is deliberately left lazy. The following fused block-table
        # op consumes logits_indices as a dependency and submits both kernels
        # together before CUDA graph replay reads input_ids by raw address.
        num_reqs = int(idx_mapping.shape[0])
        logits_indices = torch.empty(
            int(num_logits), dtype=torch.int64, device=input_ids.device)
        core_suffix = core_nn_op('ragged_scatter_suffix', jt)
        used_core_suffix = False
        if core_suffix is not None and isinstance(logits_indices, jt.Var):
            all_combine = tensors + (logits_indices,)
            num_states = int(prefill_len.shape[0]) if len(prefill_len.shape) == 1 else -1
            last_shape = tuple(int(s) for s in last_sampled_tokens.shape)
            if (all(dtype_name(v) in ('int32', 'int64') for v in all_combine)
                    and _single_cuda_placement(all_combine)
                    and len(idx_mapping.shape) == 1
                    and len(query_start_loc.shape) == 1
                    and int(query_start_loc.shape[0]) == num_reqs + 1
                    and len(cu_num_logits.shape) == 1
                    and int(cu_num_logits.shape[0]) == num_reqs + 1
                    and len(seq_lens.shape) == 1
                    and int(seq_lens.shape[0]) >= num_reqs
                    and num_states >= 0
                    and (last_shape == (num_states,) or last_shape == (num_states, 1))
                    and len(draft_tokens.shape) == 2
                    and int(draft_tokens.shape[0]) == num_states
                    and len(input_ids.shape) == 1
                    and len(logits_indices.shape) == 1
                    and _is_core_root_output(input_ids)
                    and _is_core_root_output(logits_indices)
                    and _outputs_disjoint(input_ids, logits_indices)
                    and not any(getattr(v, 'requires_grad', False) for v in all_combine)):
                core_suffix(
                    idx_mapping,
                    query_start_loc,
                    cu_num_logits,
                    seq_lens,
                    prefill_len,
                    last_sampled_tokens,
                    draft_tokens,
                    out_tokens=input_ids,
                    out_suffix_indices=logits_indices,
                    include_first=bool(num_new_sampled_tokens),
                )
                used_core_suffix = True
        if not used_core_suffix:
            draft_stride = int(draft_tokens.shape[1])
            cuda_src = r'''
            __global__ static void combine_tokens_native(
                    const in0_type* idx_mapping,
                    const in1_type* last_sampled_tokens,
                    const in2_type* query_start_loc,
                    const in3_type* seq_lens,
                    const in4_type* prefill_len,
                    const in5_type* draft_tokens,
                    const in6_type* cu_num_logits,
                    out0_type* input_ids,
                    out1_type* logits_indices) {
                int req = blockIdx.x;
                int state = int(idx_mapping[req]);
                int logits_start_offset = int(cu_num_logits[req]);
                int logits_end_offset = int(cu_num_logits[req + 1]);
                int request_logits = logits_end_offset - logits_start_offset;
                int query_end = int(query_start_loc[req + 1]);
                int logits_start = query_end - request_logits;
                for (int i = threadIdx.x; i < request_logits; i += blockDim.x)
                    logits_indices[logits_start_offset + i] =
                        out1_type(logits_start + i);

                if (int(seq_lens[req]) <= int(prefill_len[state])) return;
                if (%(num_new)d && threadIdx.x == 0)
                    input_ids[query_end - request_logits] =
                        out0_type(last_sampled_tokens[state]);
                int num_draft = request_logits - %(num_new)d;
                for (int i = threadIdx.x; i < num_draft; i += blockDim.x)
                    input_ids[query_end - num_draft + i] = out0_type(
                        draft_tokens[(int64_t)state * %(draft_stride)d + i]);
            }
            combine_tokens_native<<<%(num_reqs)d, 256>>>(
                in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p,
                out0_p, out1_p);
            CHECK(0 == cudaGetLastError());
            ''' % {
                'num_new': int(num_new_sampled_tokens),
                'draft_stride': draft_stride,
                'num_reqs': num_reqs,
            }
            jt.code(
                inputs=[idx_mapping, last_sampled_tokens, query_start_loc,
                        seq_lens, prefill_len, draft_tokens, cu_num_logits],
                outputs=[input_ids, logits_indices], cuda_src=cuda_src)
        stale = _pop_pending_combine(idx_mapping)
        if stale is not None:
            jt.sync([stale[1], stale[2]], False)
        _PENDING_COMBINE[id(idx_mapping)] = (
            idx_mapping, input_ids, logits_indices)
        return logits_indices

    @wraps(original_counts)
    def get_num_sampled_and_rejected(num_sampled, seq_lens,
                                     cu_num_logits, idx_mapping, prefill_len):
        import jittor as jt
        if not _acl_active(jt):
            return original_counts(num_sampled, seq_lens, cu_num_logits,
                                   idx_mapping, prefill_len)
        import numpy as np
        import torch
        counts = host_numpy(num_sampled).copy()
        lengths = host_numpy(seq_lens)
        offsets = host_numpy(cu_num_logits)
        states = host_numpy(idx_mapping)
        prefill = host_numpy(prefill_len)
        rejected = np.empty_like(counts)
        for batch, state in enumerate(states):
            if int(lengths[batch]) < int(prefill[int(state)]):
                counts[batch] = 0
                rejected[batch] = 0
            else:
                rejected[batch] = (int(offsets[batch + 1])
                                   - int(offsets[batch]) - int(counts[batch]))
        num_sampled.copy_(torch.from_numpy(counts).to(num_sampled.device))
        return num_sampled, torch.from_numpy(rejected).to(num_sampled.device)

    @wraps(original_post_update)
    def post_update(idx_mapping, num_computed_tokens, last_sampled_tokens,
                    output_bin_counts, sampled_tokens, num_sampled,
                    num_rejected, query_start_loc, all_token_ids, total_len):
        import jittor as jt
        if not _acl_active(jt):
            return original_post_update(
                idx_mapping, num_computed_tokens, last_sampled_tokens,
                output_bin_counts, sampled_tokens, num_sampled,
                num_rejected, query_start_loc, all_token_ids, total_len)
        import numpy as np
        import torch
        states = host_numpy(idx_mapping)
        computed = host_numpy(num_computed_tokens).copy()
        last = host_numpy(last_sampled_tokens).copy()
        sampled = host_numpy(sampled_tokens)
        accepted = host_numpy(num_sampled)
        rejected = host_numpy(num_rejected)
        starts = (host_numpy(query_start_loc) if query_start_loc is not None
                  else None)
        lengths = host_numpy(total_len).copy()
        for batch, state in enumerate(states):
            state = int(state)
            if state < 0:
                continue
            count = int(accepted[batch])
            offset = int(lengths[state])
            if count:
                tokens = sampled[batch, :count]
                all_token_ids[state, offset:offset + count].copy_(
                    torch.from_numpy(
                        np.asarray(tokens, dtype=np.int32).copy()
                    ).to(all_token_ids.device))
                last[state] = tokens[-1]
                lengths[state] += count
                if output_bin_counts is not None:
                    # This tensor can be gigabytes. Read and update only the
                    # sampled vocabulary cells, never the whole bin matrix.
                    values, frequency = np.unique(tokens, return_counts=True)
                    for token, increment in zip(values, frequency):
                        token = int(token)
                        cell = output_bin_counts[state, token:token + 1]
                        old = int(host_numpy(cell)[0])
                        cell.copy_(torch.tensor(
                            [old + int(increment)], dtype=output_bin_counts.dtype,
                            device=output_bin_counts.device))
            query_len = (int(starts[batch + 1] - starts[batch])
                         if starts is not None else 0)
            computed[state] += query_len - int(rejected[batch])
        for destination, host in (
                (num_computed_tokens, computed), (last_sampled_tokens, last),
                (total_len, lengths)):
            destination.copy_(torch.from_numpy(host).to(destination.device))
        return None

    @wraps(original_post_computed)
    def post_update_num_computed_tokens(idx_mapping, num_computed_tokens,
                                        query_start_loc):
        import jittor as jt
        if not _acl_active(jt):
            return original_post_computed(
                idx_mapping, num_computed_tokens, query_start_loc)
        import torch
        states = host_numpy(idx_mapping)
        starts = host_numpy(query_start_loc)
        computed = host_numpy(num_computed_tokens).copy()
        for batch, state in enumerate(states):
            computed[int(state)] += int(starts[batch + 1] - starts[batch])
        num_computed_tokens.copy_(
            torch.from_numpy(computed).to(num_computed_tokens.device))
        return None

    @wraps(original_expand)
    def expand_idx_mapping(idx_mapping, total_num_logits, cu_num_logits,
                           max_expand_len):
        import jittor as jt
        if not _acl_active(jt):
            return original_expand(idx_mapping, total_num_logits,
                                   cu_num_logits, max_expand_len)
        import numpy as np
        import torch
        states = host_numpy(idx_mapping)
        offsets = host_numpy(cu_num_logits)
        if (len(offsets) != len(states) + 1 or int(offsets[0]) != 0
                or int(offsets[-1]) != total_num_logits
                or np.any(offsets[1:] < offsets[:-1])):
            raise ValueError('invalid cumulative logits counts')
        expanded = np.empty(total_num_logits, dtype=states.dtype)
        local = np.empty(total_num_logits, dtype=np.int32)
        for batch, state in enumerate(states):
            start, end = int(offsets[batch]), int(offsets[batch + 1])
            count = end - start
            if count > max_expand_len:
                raise ValueError('logits count exceeds the expansion limit')
            expanded[start:end] = state
            local[start:end] = np.arange(count, dtype=np.int32)
        return (torch.from_numpy(expanded).to(idx_mapping.device),
                torch.from_numpy(local).to(idx_mapping.device))

    set_attr(module, 'prepare_prefill_inputs', prepare_prefill_inputs)
    set_attr(module, 'prepare_pos_seq_lens', prepare_pos_seq_lens)
    set_attr(module, 'combine_sampled_and_draft_tokens',
             combine_sampled_and_draft_tokens)
    set_attr(module, 'get_num_sampled_and_rejected',
             get_num_sampled_and_rejected)
    set_attr(module, 'post_update', post_update)
    set_attr(module, 'post_update_num_computed_tokens',
             post_update_num_computed_tokens)
    set_attr(module, 'expand_idx_mapping', expand_idx_mapping)
    set_attr(module, marker, True)
    return True


def _acl_gather_block_tables(mirrors, counts, request_ids, padded):
    """Host reference for the ACL block-table staging path."""
    import numpy as np

    request_ids = np.asarray(request_ids, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    if padded < len(request_ids):
        raise ValueError('padded request count is smaller than the batch')
    tables = []
    for group, source in enumerate(mirrors):
        table = np.zeros((padded, source.shape[1]), dtype=source.dtype)
        for batch, state in enumerate(request_ids):
            if state < 0 or state >= source.shape[0]:
                raise IndexError('request state index is outside block table')
            count = int(counts[group, state])
            if count < 0 or count > source.shape[1]:
                raise ValueError('invalid number of KV blocks')
            table[batch, :count] = source[state, :count]
        tables.append(table)
    return tables


def _acl_compute_slot_mappings(mirrors, counts, request_ids, starts,
                               positions, block_sizes, max_tokens, pad_id):
    """Host reference for ACL slot IDs; supports TP ranks and KV groups."""
    import numpy as np

    request_ids = np.asarray(request_ids, dtype=np.int64)
    starts = np.asarray(starts, dtype=np.int64)
    positions = np.asarray(positions, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    if (len(starts) != len(request_ids) + 1 or starts[0] != 0
            or np.any(starts[1:] < starts[:-1])
            or starts[-1] > len(positions) or starts[-1] > max_tokens):
        raise ValueError('invalid query start locations')
    slots = np.full((len(mirrors), max_tokens), pad_id, dtype=np.int64)
    for group, source in enumerate(mirrors):
        block_size = int(block_sizes[group])
        if block_size <= 0:
            raise ValueError('KV block size must be positive')
        for batch, state in enumerate(request_ids):
            s0 = int(starts[batch])
            s1 = int(starts[batch + 1])
            if s1 <= s0:
                continue
            count = int(counts[group, state])
            pos = positions[s0:s1]
            blocks = pos // block_size
            if int(pos.min()) < 0 or int(blocks.max()) >= count:
                raise IndexError('token position is outside allocated KV blocks')
            physical = np.asarray(source[state, blocks], dtype=np.int64)
            slots[group, s0:s1] = physical * block_size + (pos - blocks * block_size)
    return slots


def _acl_compute_v1_slot_mapping(table, counts, starts, positions,
                                 block_size, max_tokens, pad_id):
    """Compute vLLM V1's single-group slots from its CPU block-table mirror.

    V1 has one KV group; delegate to the multi-group reference so the
    physical-block formula and its bounds checks have one owner.
    """
    import numpy as np

    table = np.asarray(table)
    counts = np.asarray(counts, dtype=np.int64)
    num_reqs = len(counts)
    if block_size <= 0 or table.shape[0] < num_reqs:
        raise ValueError('invalid V1 block table shape or block size')
    # Fast vectorized path for pure decode (1 token per request)
    starts_arr = np.asarray(starts, dtype=np.int64)
    pos_arr = np.asarray(positions, dtype=np.int64)
    if (num_reqs > 0 and len(starts_arr) == num_reqs + 1
            and starts_arr[0] == 0 and int(starts_arr[-1]) == num_reqs
            and len(pos_arr) >= num_reqs and num_reqs <= max_tokens
            and np.all(np.diff(starts_arr) == 1)):
        p = pos_arr[:num_reqs]
        blks = p // int(block_size)
        if int(p.min()) < 0 or np.any(blks >= counts):
            raise IndexError('token position is outside allocated KV blocks')
        phys = np.asarray(table[np.arange(num_reqs), blks], dtype=np.int64)
        vals = phys * int(block_size) + (p - blks * int(block_size))
        if max_tokens == num_reqs:
            return vals
        out = np.full(max_tokens, pad_id, dtype=np.int64)
        out[:num_reqs] = vals
        return out
    return _acl_compute_slot_mappings(
        [table], counts.reshape(1, -1), np.arange(num_reqs),
        starts, positions, [block_size], max_tokens, pad_id)[0]


def patch_v1_block_table_metadata(module):
    """Replace only the unavailable Triton slot kernel on Jittor ACL."""
    import jittor as jt
    if not _acl_active(jt):
        return False
    cls = module.BlockTable
    marker = '_jittor_acl_slot_mapping'
    if getattr(cls, marker, False):
        return False
    original = cls.compute_slot_mapping

    @wraps(original)
    def compute_slot_mapping(self, num_reqs, query_start_loc, positions):
        import jittor as jt
        if not _acl_active(jt):
            return original(self, num_reqs, query_start_loc, positions)
        sm_mode = getattr(self, 'slot_mapping_mode', None)
        if sm_mode is not None and getattr(sm_mode, 'name', None) == 'NONE':
            return None
        if self.pcp_world_size != 1 or self.dcp_world_size != 1:
            raise NotImplementedError(
                'Jittor ACL V1 slot mapping does not support context parallelism')
        import numpy as np
        runner = getattr(self, '_jittor_acl_runner', None)
        use_host_fast = (
            runner is not None
            and not (getattr(runner, 'use_async_spec_decode', False)
                     and getattr(runner, 'valid_sampled_token_count_gpu', None) is not None
                     and getattr(runner.input_batch, 'prev_req_id_to_index', None))
        )
        qsl_np = None
        pos_np = None
        if use_host_fast:
            cand_qsl = runner.query_start_loc.np[:num_reqs + 1]
            cand_tok = int(cand_qsl[num_reqs]) if num_reqs > 0 else 0
            if positions.ndim == 1 and int(positions.shape[0]) == cand_tok:
                # Ultra-fast pure-decode path (1 token/req, query_pos == 0): ~5us!
                if (cand_tok > 0 and cand_tok == num_reqs
                        and int(cand_qsl[0]) == 0
                        and np.all(np.diff(cand_qsl) == 1)
                        and not np.any(runner.query_pos.np[:cand_tok])
                        and np.array_equal(runner.req_indices.np[:num_reqs], np.arange(num_reqs))):
                    nct = np.asarray(runner.input_batch.num_computed_tokens_cpu[:num_reqs], dtype=np.int64)
                    bs = int(self.block_size)
                    _bt_raw = self.block_table.np
                    if isinstance(_bt_raw, np.ndarray):
                        bt = _bt_raw[:num_reqs]
                    else:
                        bt = np.asarray(host_numpy(_bt_raw))[:num_reqs]
                    nbpr = np.asarray(self.num_blocks_per_row[:num_reqs], dtype=np.int64)
                    bt_cols = int(bt.shape[1]) if bt.ndim >= 2 else 0
                    if bs > 0 and bt_cols > 0:
                        blk_idx = nct // bs
                        valid = (nct >= 0) & (blk_idx < nbpr) & (blk_idx < bt_cols)
                        if bool(np.all(valid)):
                            phys = np.asarray(bt[np.arange(num_reqs), blk_idx], dtype=np.int64)
                            slots = (phys * bs + (nct % bs)).astype(np.int64, copy=False)
                            self.slot_mapping.np[:num_reqs] = slots
                            from .acl_platform import acl_copy_prefix_async
                            gpu_sm = self.slot_mapping.gpu
                            if gpu_sm._storage_is_contiguous():
                                if acl_copy_prefix_async(gpu_sm, np.ascontiguousarray(slots)):
                                    return None
                            self.slot_mapping.copy_to_gpu(num_reqs)
                            return None
                qsl_np = cand_qsl
                if cand_tok > 0:
                    req_idx = runner.req_indices.np[:cand_tok]
                    nct = runner.input_batch.num_computed_tokens_cpu
                    pos_np = nct[req_idx].astype(np.int64) + runner.query_pos.np[:cand_tok]
                else:
                    pos_np = np.empty(0, dtype=np.int64)
        if qsl_np is None or pos_np is None:
            qsl_np = host_numpy(query_start_loc)
            pos_np = host_numpy(positions)
        host = _acl_compute_v1_slot_mapping(
            self.block_table.np[:num_reqs],
            self.num_blocks_per_row[:num_reqs],
            qsl_np[:num_reqs + 1],
            pos_np,
            int(self.block_size), int(self.max_num_batched_tokens),
            int(module.PAD_SLOT_ID))
        n_tok = int(qsl_np[num_reqs]) if num_reqs > 0 else 0
        if n_tok > 0:
            self.slot_mapping.np[:n_tok] = host[:n_tok]
            self.slot_mapping.copy_to_gpu(n_tok)

    # Dirty-track CPU block_table mutations so steady-state decode skips redundant
    # H2D copies across all KV cache groups (e.g. 6 groups on Qwen4).
    orig_append = cls.append_row
    orig_add = cls.add_row
    orig_clear_row = cls.clear_row
    orig_move = cls.move_row
    orig_swap = cls.swap_row
    orig_clear = cls.clear
    orig_commit = cls.commit_block_table
    orig_get_dev = cls.get_device_tensor

    @wraps(orig_get_dev)
    def get_device_tensor(self, num_reqs):
        t = orig_get_dev(self, num_reqs)
        import jittor as jt
        if _acl_active(jt):
            t._acl_bt_obj = self
        return t

    @wraps(orig_append)
    def append_row(self, block_ids, row_idx):
        if block_ids:
            self._acl_bt_dirty = True
        return orig_append(self, block_ids, row_idx)

    @wraps(orig_add)
    def add_row(self, block_ids, row_idx):
        self._acl_bt_dirty = True
        return orig_add(self, block_ids, row_idx)

    @wraps(orig_clear_row)
    def clear_row(self, row_idx):
        self._acl_bt_dirty = True
        return orig_clear_row(self, row_idx)

    @wraps(orig_move)
    def move_row(self, src, tgt):
        self._acl_bt_dirty = True
        return orig_move(self, src, tgt)

    @wraps(orig_swap)
    def swap_row(self, src, tgt):
        self._acl_bt_dirty = True
        return orig_swap(self, src, tgt)

    @wraps(orig_clear)
    def clear(self):
        ret = orig_clear(self)
        self._acl_bt_dirty = False
        self._acl_bt_committed_reqs = int(getattr(self, 'max_num_reqs', 0))
        return ret

    @wraps(orig_commit)
    def commit_block_table(self, num_reqs):
        import jittor as jt
        if (_acl_active(jt)
                and os.environ.get('JITTOR_VLLM_ACL_BT_DIRTY_SKIP', '1') != '0'):
            if (not getattr(self, '_acl_bt_dirty', True)
                    and int(num_reqs) <= int(getattr(self, '_acl_bt_committed_reqs', 0))):
                return None
            ret = orig_commit(self, num_reqs)
            self._acl_bt_dirty = False
            self._acl_bt_committed_reqs = int(num_reqs)
            return ret
        return orig_commit(self, num_reqs)

    set_attr(cls, 'append_row', append_row)
    set_attr(cls, 'add_row', add_row)
    set_attr(cls, 'clear_row', clear_row)
    set_attr(cls, 'move_row', move_row)
    set_attr(cls, 'swap_row', swap_row)
    set_attr(cls, 'clear', clear)
    set_attr(cls, 'get_device_tensor', get_device_tensor)
    set_attr(cls, 'commit_block_table', commit_block_table)
    set_attr(cls, 'compute_slot_mapping', compute_slot_mapping)
    set_attr(cls, marker, True)
    return True


def patch_block_table_metadata(module):
    """Fuse the steady decode block-table and slot-mapping submission.

    ``gather_block_tables`` and ``compute_slot_mappings`` are consecutive tiny
    Triton launches in ``GPUModelRunner.prepare_attn``. Defer the gather only
    within that paired call; standalone gather must publish its output before
    returning, as required by the persistent block-table contract.

    Fuse unpadded CUDA requests without context parallelism. Persistent
    destinations belong to each KV-cache group; groups can have different
    block sizes and disabled slot mappings.
    """
    cls = module.BlockTables
    marker = '_jittor_fused_decode_metadata'
    if getattr(cls, marker, False):
        return False
    original_gather = cls.gather_block_tables
    original_slots = cls.compute_slot_mappings
    enabled = os.environ.get('JITTOR_VLLM_FUSED_BLOCK_METADATA', '1') != '0'
    pending = WeakKeyDictionary()

    def finish_gather(self, deferred):
        import jittor as jt
        idx_mapping, num_reqs_padded, reuse_rows = deferred
        _flush_pending_combine(idx_mapping)
        if not reuse_rows:
            _sync_block_table_vars(jt, self, self.input_block_tables)
            original_gather(self, idx_mapping, num_reqs_padded)

    def defer_gather(self, idx_mapping, num_reqs_padded, reuse_rows=False):
        import jittor as jt

        if (not enabled
                or getattr(_FUSED_BLOCK_METADATA_SCOPE, 'block_tables', None) is not self
                or not isinstance(idx_mapping, jt.Var)
                or not 1 <= self.num_kv_cache_groups <= 8 or self.cp_size != 1
                or not _native_cuda_active(jt)):
            return False
        if self.num_kv_cache_groups > 1:
            from jittor import kernels

            # Bound outputs were published with CUDA CodeOp storage ordering.
            # Earlier framework pins keep the original metadata launch path.
            if not hasattr(kernels, "BoundOutput"):
                return False
        num_reqs = int(idx_mapping.shape[0])
        # The wider metadata switch extends the existing batch 1 and 4 path.
        if (int(num_reqs_padded) != num_reqs
                or not (num_reqs in (1, 4) or _native_metadata_batch_eligible(num_reqs))):
            return False
        pending[self] = (idx_mapping, num_reqs, reuse_rows)
        return True

    def defer_cached_rows(self, idx_mapping, num_reqs_padded):
        deferred = pending.pop(self, None)
        if deferred is not None:
            finish_gather(self, deferred)
        defer_gather(self, idx_mapping, num_reqs_padded, reuse_rows=True)

    @wraps(original_gather)
    def gather_block_tables(self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
        import jittor as jt

        if out is not None or out_ptrs is not None:
            deferred = pending.pop(self, None)
            if deferred is not None:
                finish_gather(self, deferred)
            _flush_pending_combine(idx_mapping)
            dst_tables = out if out is not None else self.input_block_tables
            _sync_block_table_vars(jt, self, dst_tables)
            return original_gather(self, idx_mapping, num_reqs_padded, out=out, out_ptrs=out_ptrs)

        if _acl_active(jt):
            import torch
            if self.cp_size != 1:
                raise NotImplementedError(
                    'Jittor ACL block metadata does not support context parallelism')
            request_ids = host_numpy(idx_mapping).copy()
            mirrors = [table._jittor_acl_host_mirror
                       for table in self.block_tables]
            tables = _acl_gather_block_tables(
                mirrors, self.num_blocks.np, request_ids,
                int(num_reqs_padded))
            for destination, host in zip(self.input_block_tables, tables):
                destination[:num_reqs_padded].copy_(
                    torch.from_numpy(host).to(self.device))
            self._jittor_acl_request_ids = (idx_mapping, request_ids)
            return tuple(bt[:num_reqs_padded]
                         for bt in self.input_block_tables)

        deferred = pending.pop(self, None)
        if deferred is not None:
            finish_gather(self, deferred)
        if not defer_gather(self, idx_mapping, num_reqs_padded):
            _flush_pending_combine(idx_mapping)
            _sync_block_table_vars(jt, self, self.input_block_tables)
            return original_gather(self, idx_mapping, num_reqs_padded)
        return tuple(bt[:num_reqs_padded] for bt in self.input_block_tables)

    @wraps(original_slots)
    def compute_slot_mappings(self, idx_mapping, query_start_loc, positions,
                              num_tokens_padded, out=None):
        import jittor as jt

        if out is not None:
            deferred = pending.pop(self, None)
            if deferred is not None:
                finish_gather(self, deferred)
            _flush_pending_combine(idx_mapping)
            _sync_block_table_vars(jt, self)
            return original_slots(self, idx_mapping, query_start_loc, positions,
                                  num_tokens_padded, out=out)

        if _acl_active(jt):
            import torch
            if self.cp_size != 1:
                raise NotImplementedError(
                    'Jittor ACL slot mapping does not support context parallelism')
            cached = getattr(self, '_jittor_acl_request_ids', None)
            request_ids = (cached[1] if cached is not None
                           and cached[0] is idx_mapping
                           else host_numpy(idx_mapping).copy())
            mirrors = [table._jittor_acl_host_mirror
                       for table in self.block_tables]
            starts = host_numpy(query_start_loc)
            actual = int(starts[-1])
            slot_ids = _acl_compute_slot_mappings(
                mirrors, self.num_blocks.np, request_ids, starts,
                host_numpy(positions[:actual]), self.kernel_block_sizes,
                self.max_num_batched_tokens, int(module.PAD_SLOT_ID))
            self.slot_mappings.copy_(torch.from_numpy(slot_ids).to(self.device))
            self._jittor_acl_request_ids = None
            return self.slot_mappings[:, :num_tokens_padded]

        deferred = pending.pop(self, None)
        # The unfused upstream path also owns zero-KV pooling models. Do not
        # inspect single-group fusion operands before a gather was deferred.
        if deferred is None or deferred[0] is not idx_mapping or not _native_cuda_active(jt):
            if deferred is not None:
                finish_gather(self, deferred)
            else:
                _flush_pending_combine(idx_mapping)
            _sync_block_table_vars(jt, self)
            return original_slots(
                self, idx_mapping, query_start_loc, positions,
                num_tokens_padded)

        if self.num_kv_cache_groups > 1:
            from .grouped_block_metadata import submit_grouped_metadata

            _flush_pending_combine(idx_mapping)
            if submit_grouped_metadata(self, idx_mapping, query_start_loc, positions,
                                       module.PAD_SLOT_ID, deferred[2]):
                return self.slot_mappings[:, :num_tokens_padded]
            finish_gather(self, deferred)
            _sync_block_table_vars(jt, self)
            return original_slots(self, idx_mapping, query_start_loc, positions,
                                  num_tokens_padded)

        src = self.block_tables[0].gpu
        dst = self.input_block_tables[0]
        slots = self.slot_mappings
        if not all(isinstance(value, jt.Var) for value in
                   (idx_mapping, query_start_loc, positions, src, self.num_blocks.gpu, dst, slots)):
            finish_gather(self, deferred)
            _sync_block_table_vars(jt, self)
            return original_slots(self, idx_mapping, query_start_loc, positions,
                                  num_tokens_padded)
        block_size = int(self.kernel_block_sizes[0])
        pad_id = int(module.PAD_SLOT_ID)
        cuda_src = r'''
        __global__ static void fused_block_metadata_native(
                const in0_type* idx_mapping,
                const in1_type* query_start_loc,
                const in2_type* positions,
                const in3_type* src_block_table,
                const in4_type* num_blocks,
                out0_type* dst_block_table,
                out1_type* slot_mappings,
                int num_reqs, int max_num_tokens, int src_stride,
                int dst_stride, bool reuse_rows) {
            int req = blockIdx.x;
            if (req == num_reqs) {
                int actual_tokens = int(query_start_loc[num_reqs]);
                for (int i = actual_tokens + threadIdx.x;
                     i < max_num_tokens; i += blockDim.x)
                    slot_mappings[i] = out1_type(%(pad_id)d);
                return;
            }

            int state = int(idx_mapping[req]);
            const in3_type* src =
                src_block_table + (int64_t)state * src_stride;
            if (!reuse_rows) {
                int count = int(num_blocks[state]);
                out0_type* dst =
                    dst_block_table + (int64_t)req * dst_stride;
                for (int i = threadIdx.x; i < count; i += blockDim.x)
                    dst[i] = out0_type(src[i]);
            }

            int start = int(query_start_loc[req]);
            int end = int(query_start_loc[req + 1]);
            for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
                int pos = int(positions[i]);
                int block_index = pos / %(block_size)d;
                int block_offset = pos %% %(block_size)d;
                int block_number = int(src[block_index]);
                slot_mappings[i] = out1_type(
                    (int64_t)block_number * %(block_size)d + block_offset);
            }
        }
        fused_block_metadata_native<<<in0_shape0 + 1, 256>>>(
            in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p,
            in0_shape0, out1_shape1, in3_shape1, out0_shape1,
            bool(data["reuse_rows"]));
        CHECK(0 == cudaGetLastError());
        ''' % {
            'pad_id': pad_id,
            'block_size': block_size,
        }
        combine = _pop_pending_combine(idx_mapping)
        nb = self.num_blocks.gpu
        core_fn = core_nn_op('paged_block_metadata', jt) if combine is None else None
        meta_tensors = (idx_mapping, query_start_loc, positions, src, nb, dst, slots)
        cuda_dev_ids = {
            int(did) for t in meta_tensors
            for did in (getattr(t, 'device_id', -1),)
            if isinstance(did, int) and did >= 0
        }
        if (core_fn is not None
                and all(isinstance(t, jt.Var)
                        and dtype_name(t) in ('int32', 'int64')
                        and getattr(t, 'placement_backend', -1) in (-1, 1)
                        for t in meta_tensors)
                and len(cuda_dev_ids) <= 1
                and len(idx_mapping.shape) == 1
                and len(query_start_loc.shape) == 1
                and int(query_start_loc.shape[0]) == int(idx_mapping.shape[0]) + 1
                and len(positions.shape) == 1
                and len(src.shape) == 2
                and ((len(nb.shape) == 1 and int(nb.shape[0]) == int(src.shape[0]))
                     or (len(nb.shape) == 2 and int(nb.shape[0]) == 1
                         and int(nb.shape[1]) == int(src.shape[0])))
                and len(dst.shape) == 2
                and int(dst.shape[0]) >= int(idx_mapping.shape[0])
                and len(slots.shape) == 2 and int(slots.shape[0]) == 1
                and isinstance(block_size, int) and not isinstance(block_size, bool)
                and 0 < block_size <= (1 << 53)
                and isinstance(pad_id, int) and not isinstance(pad_id, bool)
                and abs(pad_id) <= (1 << 53)
                and dst is not slots
                and all(callable(getattr(t, m, None))
                        for t in (dst, slots)
                        for m in ('is_contiguous', 'data_ptr', 'element_size', 'numel'))
                and is_root_contiguous_var(dst)
                and is_root_contiguous_var(slots)
                and not spans_overlap(byte_span(dst), byte_span(slots))
                and not any(getattr(t, 'requires_grad', False)
                            for t in meta_tensors)):
            core_fn(
                idx_mapping, query_start_loc, positions,
                [src], nb, [block_size],
                dst_block_tables=[dst],
                out_slot_mappings=slots,
                slot_enabled=[True],
                reuse_rows=bool(deferred[2]),
                pad_value=pad_id,
            )
            jt.sync([dst, slots], False)
            return slots[:, :num_tokens_padded]
        dependencies = [] if combine is None else [combine[2]]
        jt.code(
            inputs=[idx_mapping, query_start_loc, positions, src,
                    self.num_blocks.gpu] + dependencies,
            outputs=[dst, slots], cuda_src=cuda_src,
            data={"reuse_rows": float(deferred[2])})
        # CUDA graph replay consumes both persistent buffers by raw address,
        # which is invisible to the lazy dependency graph. Publish the op now;
        # False submits work without a host-side device wait.
        jt.sync([dst, slots], False)
        return slots[:, :num_tokens_padded]

    gather_block_tables._jittor_defer_cached_rows = defer_cached_rows
    set_attr(cls, 'gather_block_tables', gather_block_tables)
    set_attr(cls, 'compute_slot_mappings', compute_slot_mappings)
    set_attr(cls, marker, True)
    return True


def _sampler_method_shape(method, names, optional_last=False):
    """Recognize an explicit upstream positional protocol once at installation."""
    if not callable(method):
        return False
    try:
        parameters = tuple(inspect.signature(method).parameters.values())
    except (TypeError, ValueError):
        return False
    if tuple(parameter.name for parameter in parameters) != names:
        return False
    if any(parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in parameters):
        return False
    required = parameters[:-1] if optional_last else parameters
    if any(parameter.default is not inspect.Parameter.empty for parameter in required):
        return False
    return not optional_last or parameters[-1].default is False


def patch_sampler(module):
    """Specialize vLLM's common non-speculative decode sampling path.

    With temperature zero, ``gumbel_sample`` adds no noise: its two temporary
    tensors, blockwise Triton reduction, argmax and gather are exactly a rowwise
    argmax.  Keep every logits processor and the mixed/random paths unchanged;
    only the common all-greedy, no-top-k/no-top-p case takes the equivalent
    single reduction.

    A completed non-speculative decode always produces one accepted token and
    rejects none.  Native vLLM nevertheless launches a Triton kernel every step
    to rediscover those two constants.  Reuse materialized per-batch tensors for
    that steady-state case.  Prefill, speculative decoding, NaN accounting and
    logprob requests retain upstream's general implementation. Modern vLLM
    keeps its entire __call__ protocol; only its explicitly recognized sample
    signature can use the greedy reduction.
    """
    cls = module.Sampler
    if getattr(cls, _GREEDY_ARGMAX, False):
        return False
    original = getattr(cls, 'sample', None)
    processor = getattr(cls, 'apply_sampling_params', None)
    legacy = ('self', 'logits', 'expanded_idx_mapping', 'idx_mapping_np',
              'pos', 'input_ids', 'expanded_local_pos')
    modern = ('self', 'logits', 'expanded_idx_mapping', 'idx_mapping',
              'idx_mapping_np', 'pos', 'input_ids', 'expanded_local_pos')
    protocol = next((shape for shape in (legacy, modern)
                     if _sampler_method_shape(original, shape + ('return_logprobs',), True)
                     and _sampler_method_shape(processor, shape + ('skip_top_k_top_p',), True)), None)
    if protocol is None:
        # No partial mutation: an unknown private ABI keeps upstream sampling
        # and initialization, instead of accepting shifted or dropped inputs.
        return False
    is_modern = protocol == modern
    original_init = cls.__init__
    original_call = vars(cls).get('__call__')
    count_caches = WeakKeyDictionary()

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if os.environ.get('JITTOR_VLLM_AUX_SAMPLE_SNAPSHOTS', '1') == '0':
            return
        # These fields are host-owned, read-only device inputs. Other UVA
        # buffers include GPU-writable request state and must still publish on
        # every call. The guarded UvaBackedTensor hook checks actual bytes.
        for state_name, names in (
            ('penalties_state', ('repetition_penalty', 'frequency_penalty',
                                 'presence_penalty')),
            ('logit_bias_state', ('num_allowed_token_ids', 'num_logit_bias',
                                  'min_lens', 'num_stop_token_ids')),
            ('bad_words_state', ('num_bad_words',)),
            ('logprob_token_ids_state', ('num_token_ids',)),
        ):
            state = getattr(self, state_name, None)
            if state is None:
                continue
            for name in names:
                buffer = getattr(state, name, None)
                if buffer is not None and hasattr(buffer, 'copy_to_uva'):
                    setattr(buffer, _READONLY_SAMPLE_META, True)

    def sample_impl(self, logits, metadata, request_indices, return_logprobs):
        import jittor as jt
        import numpy as np
        import torch

        states = self.sampling_states
        all_greedy = np.all(states.temperature.np[request_indices] == 0.0)
        no_top_k = np.all(
            states.top_k.np[request_indices] == states.vocab_size)
        no_top_p = np.all(states.top_p.np[request_indices] == 1.0)
        if _acl_active(jt):
            supported = (
                all_greedy and no_top_k and no_top_p and not return_logprobs
                and np.all(states.min_p.np[request_indices] == 0.0)
                and not np.any(self.penalties_state.use_penalty[request_indices])
                and not np.any(self.logit_bias_state.use_logit_bias[request_indices])
                and not np.any(
                    self.bad_words_state.num_bad_words.np[request_indices]))
            if not supported:
                raise NotImplementedError(
                    'Jittor ACL vLLM currently supports plain greedy sampling '
                    'without penalties, logprobs, bias or speculative decoding')
        if not (all_greedy and no_top_k and no_top_p):
            return original(self, logits, *metadata, return_logprobs=return_logprobs)

        processed_logits = self.apply_sampling_params(
            logits, *metadata, skip_top_k_top_p=True)
        sampled = torch.argmax(processed_logits, dim=-1).int64()
        return sampled, processed_logits

    if is_modern:
        @wraps(original)
        def sample(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np,
                   pos, input_ids, expanded_local_pos, return_logprobs=False):
            return sample_impl(self, logits,
                (expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, input_ids, expanded_local_pos),
                idx_mapping_np, return_logprobs)
    else:
        @wraps(original)
        def sample(self, logits, expanded_idx_mapping, idx_mapping_np, pos,
                   input_ids, expanded_local_pos, return_logprobs=False):
            return sample_impl(self, logits,
                (expanded_idx_mapping, idx_mapping_np, pos, input_ids, expanded_local_pos),
                idx_mapping_np, return_logprobs)

    # Modern __call__ owns trace replay, thinking-budget updates, sampling masks
    # and evolving logprob output. Do not replace that protocol with a legacy
    # cached-count implementation, even when today's batch looks like decode.
    if (not is_modern and _sampler_method_shape(original_call, ('self', 'logits', 'input_batch'))
            and hasattr(module, 'SamplerOutput') and hasattr(module, 'NO_LOGPROBS')):
        @wraps(original_call)
        def call(self, logits, input_batch):
            import jittor as jt
            import numpy as np
            import torch

            if _acl_active(jt) and (self.compute_nans
                                    or input_batch.num_draft_tokens != 0):
                raise NotImplementedError(
                    'Jittor ACL vLLM does not support logits NaN reporting '
                    'or speculative decoding')

            # The final prefill step may also produce one token, but keeping it
            # on the general path avoids deriving completion from host counters.
            # Steady decode is unambiguous before this call and is the hot path.
            if (os.environ.get('JITTOR_VLLM_DECODE_COUNT_CACHE', '1') == '0'
                    or getattr(self, 'trace_replay_state', None) is not None
                    or getattr(self, 'return_sampling_mask', False)
                    or self.compute_nans
                    or input_batch.num_draft_tokens != 0
                    or np.any(input_batch.is_prefilling_np)):
                return original_call(self, logits, input_batch)

            idx_mapping_np = input_batch.idx_mapping_np
            max_num_logprobs = self.sampling_states.max_num_logprobs(
                idx_mapping_np)
            max_per_req_token_ids = (
                self.logprob_token_ids_state.max_num_token_ids(idx_mapping_np)
            )
            if (max_num_logprobs != module.NO_LOGPROBS
                    or max_per_req_token_ids > 0):
                return original_call(self, logits, input_batch)

            expanded_idx_mapping = input_batch.expanded_idx_mapping
            expanded_local_pos = input_batch.expanded_local_pos
            pos = input_batch.positions[input_batch.logits_indices]
            input_ids = input_batch.input_ids[input_batch.logits_indices]
            sampled, _ = self.sample(
                logits,
                expanded_idx_mapping,
                idx_mapping_np,
                pos,
                input_ids,
                expanded_local_pos,
                return_logprobs=False,
            )

            cache = count_caches.get(self)
            if cache is None:
                cache = {}
                count_caches[self] = cache
            key = (input_batch.num_reqs, str(input_batch.seq_lens.dtype),
                   str(input_batch.seq_lens.device))
            counts = cache.get(key)
            if counts is None:
                num_sampled = torch.ones(
                    input_batch.num_reqs,
                    dtype=input_batch.seq_lens.dtype,
                    device=input_batch.seq_lens.device,
                )
                num_rejected = torch.zeros_like(num_sampled)
                # Materialize once.  Triton consumers can then use the stable
                # allocations without publishing a fresh Jittor graph per step.
                jt.sync([num_sampled, num_rejected])
                # AsyncOutput otherwise performs a synchronous one-element
                # device-to-host copy every decode step. This tensor is cached
                # precisely because its value is immutable on this path.
                setattr(num_sampled, _STATIC_NUMPY,
                        np.ones(input_batch.num_reqs, dtype=np.int32))
                counts = num_sampled, num_rejected
                cache[key] = counts

            return module.SamplerOutput(
                sampled_token_ids=sampled.view(-1, 1),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=counts[0],
                num_rejected=counts[1],
            )

        set_attr(cls, '__call__', call)
        set_attr(cls, _DECODE_COUNT_CACHE, True)

    set_attr(cls, '__init__', init)
    set_attr(cls, 'sample', sample)
    set_attr(cls, _GREEDY_ARGMAX, True)
    return True


def patch_model_runner_host_lengths(module):
    """Keep the legacy runner's CPU arithmetic independent of factory defaults.

    vLLM creates this host-only buffer without a device argument, assuming
    PyTorch's CPU default. Jittor's CUDA default must remain unchanged; only
    this private metadata field needs an explicit host allocation.
    """
    cls = module.GPUModelRunner
    if getattr(cls, '_jittor_host_lengths', False):
        return False
    original_init = cls.__init__

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.optimistic_seq_lens_cpu = self.optimistic_seq_lens_cpu.to(device='cpu')
        # Plain decoding and N-gram share the V1 runner. NumPy-written metadata
        # must be real ndarrays for NumPy ufunc out= arguments. Under the Torch
        # facade, Var.data is a Tensor. Do not mirror input_ids or is_token_ids: vLLM
        # writes those buffers through their CPU Tensors directly.
        speculative_config = getattr(self, 'speculative_config', None)
        if (speculative_config is None
                or getattr(speculative_config, 'method', None) == 'ngram'):
            import numpy as np
            from vllm.v1.utils import CpuGpuBuffer
            numpy_written = (
                'query_pos', 'query_start_loc', 'prev_num_draft_tokens',
                'req_indices', 'prev_positions', 'num_scheduled_tokens',
                'encoder_seq_lens', 'discard_request_mask',
                'num_decode_draft_tokens', 'num_accepted_tokens',
            )
            for name in numpy_written:
                buffer = getattr(self, name, None)
                if isinstance(buffer, CpuGpuBuffer) and getattr(
                        buffer, '_jittor_has_numpy', False):
                    buffer._jittor_numpy_mirror = np.array(
                        buffer.cpu.numpy(), copy=True)

    original_prepare = getattr(cls, '_prepare_inputs', None)
    if original_prepare is not None:
        @wraps(original_prepare)
        def _prepare_inputs_acl(self, scheduler_output, num_scheduled_tokens, *args, **kwargs):
            import jittor as jt
            if not _acl_active(jt):
                return original_prepare(self, scheduler_output, num_scheduled_tokens, *args, **kwargs)
            bt = getattr(getattr(self, 'input_batch', None), 'block_table', None)
            bts = (getattr(bt, 'block_tables', None) or (bt,)) if bt is not None else ()
            for t in bts:
                t._jittor_acl_runner = self
            try:
                fast_ok = (
                    os.environ.get('JITTOR_VLLM_ACL_FAST_PREPARE', '1') != '0'
                    and not args and not kwargs
                    and not getattr(self, 'use_async_spec_decode', False)
                    and not getattr(scheduler_output, 'scheduled_spec_decode_tokens', None)
                    and not getattr(self, 'enable_prompt_embeds', False)
                    and not getattr(self.input_batch, 'req_prompt_embeds', None)
                    and not getattr(self, 'lora_config', None)
                    and getattr(self, 'uses_xdrope_dim', 0) == 0
                    and getattr(self, 'mamba_prev_last_scheduled_idx', None) is None
                    and getattr(self, 'num_accepted_tokens_event', None) is None
                )
                if not fast_ok:
                    self._acl_fast_prepare_active = False
                    self._acl_mrope_contig_active = None
                    self._acl_num_accepted_filled = False
                    self._acl_prev_seq_lens_n = int(self.seq_lens.shape[0])
                    _h2d_c = getattr(self, '_acl_h2d_cache', None)
                    if _h2d_c is not None:
                        _h2d_c.clear()
                    return original_prepare(self, scheduler_output, num_scheduled_tokens, *args, **kwargs)
                self._acl_fast_prepare_active = True

                import numpy as np
                from .acl_platform import acl_copy_prefix_async as copy_prefix_async

                total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
                assert total_num_scheduled_tokens > 0
                num_reqs = self.input_batch.num_reqs
                assert num_reqs > 0

                self.input_batch.block_table.commit_block_table(num_reqs)

                req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)
                cu_num_tokens = self._get_cumsum_and_arange(
                    num_scheduled_tokens, self.query_pos.np
                )
                nct_cpu = self.input_batch.num_computed_tokens_cpu
                positions_np = (
                    nct_cpu[req_indices]
                    + self.query_pos.np[:cu_num_tokens[-1]]
                )

                _acl_mrope_fast_vals = None
                if self.uses_mrope:
                    # Vectorized pure-completion decode fast path (zero Python _torch_setitem loop!)
                    _reqs_dict = self.requests
                    _req_ids = self.input_batch.req_ids
                    _all_comp = True
                    _deltas = np.empty(num_reqs, dtype=np.int64)
                    for _ri in range(num_reqs):
                        _rq = _reqs_dict[_req_ids[_ri]]
                        _delta = getattr(_rq, "mrope_position_delta", None)
                        _plen = len(_rq.prompt_token_ids) if _rq.prompt_token_ids is not None else (
                            int(_rq.prompt_embeds.shape[0]) if getattr(_rq, "prompt_embeds", None) is not None else -1
                        )
                        if _delta is None or _plen < 0 or int(nct_cpu[_ri]) < _plen:
                            _all_comp = False
                            break
                        _deltas[_ri] = int(_delta)
                    if _all_comp:
                        _acl_mrope_fast_vals = np.ascontiguousarray(
                            positions_np.astype(np.int64, copy=False) + _deltas[req_indices],
                            dtype=np.int64,
                        )
                    else:
                        self._calc_mrope_positions(scheduler_output)

                # Fill input_ids.cpu directly via NumPy (no torch.index_select overhead)
                token_indices = (
                    positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
                )
                ids_np = np.take(self.input_batch.token_ids_cpu.reshape(-1), token_indices)
                _cpu_storage_ndarray(self.input_ids.cpu)[:total_num_scheduled_tokens] = ids_np

                h2d_cache = getattr(self, '_acl_h2d_cache', None)
                if h2d_cache is None:
                    h2d_cache = {}
                    self._acl_h2d_cache = h2d_cache
                dedup_h2d = os.environ.get('JITTOR_VLLM_ACL_H2D_DEDUP', '1') != '0'

                def _need_h2d(key, gpu_obj, arr_view, extra=None):
                    if not dedup_h2d or arr_view.nbytes > 4096:
                        h2d_cache.pop(key, None)
                        return True
                    sig = (id(gpu_obj), extra, arr_view.shape, arr_view.tobytes())
                    if h2d_cache.get(key) == sig:
                        return False
                    h2d_cache[key] = sig
                    return True

                # query_start_loc
                self.query_start_loc.np[0] = 0
                self.query_start_loc.np[1:num_reqs + 1] = cu_num_tokens
                qsl_slice = self.query_start_loc.np[:num_reqs + 1]
                if _need_h2d('qsl', self.query_start_loc.gpu, qsl_slice, num_reqs):
                    self.query_start_loc.np[num_reqs + 1:].fill(cu_num_tokens[-1])
                    self.query_start_loc.copy_to_gpu()

                # optimistic_seq_lens_cpu (pure NumPy)
                sl_np = (nct_cpu[:num_reqs] + num_scheduled_tokens).astype(np.int32, copy=False)
                opt_arr = _cpu_storage_ndarray(self.optimistic_seq_lens_cpu)
                opt_arr[:num_reqs] = sl_np
                opt_arr[num_reqs:] = 0

                self._compute_prev_positions(num_reqs)

                num_tokens_np = np.fromiter(
                    (self.requests[r].num_tokens for r in self.input_batch.req_ids),
                    dtype=np.int32, count=num_reqs,
                )
                self.discard_request_mask.np[:num_reqs] = (sl_np < num_tokens_np)
                if _need_h2d('discard', self.discard_request_mask.gpu, self.discard_request_mask.np[:num_reqs]):
                    self.discard_request_mask.copy_to_gpu(num_reqs)

                # num_accepted_tokens: fill(1) once instead of launching an ACL fill every step
                if not getattr(self, '_acl_num_accepted_filled', False):
                    self.num_accepted_tokens.np.fill(1)
                    self.num_accepted_tokens.gpu.fill_(1)
                    self._acl_num_accepted_filled = True

                # Direct async H2D copies replacing SetItemOp / Gather / Add / Fill kernels
                _nct_arr = np.ascontiguousarray(nct_cpu[:num_reqs])
                if not copy_prefix_async(self.num_computed_tokens, _nct_arr):
                    self.num_computed_tokens[:num_reqs].copy_(jt.array(_nct_arr, dtype=self.num_computed_tokens.dtype))
                self.req_indices.np[:total_num_scheduled_tokens] = req_indices
                if _need_h2d('req_idx', self.req_indices.gpu, self.req_indices.np[:total_num_scheduled_tokens]):
                    self.req_indices.copy_to_gpu(total_num_scheduled_tokens)
                if _need_h2d('qpos', self.query_pos.gpu, self.query_pos.np[:total_num_scheduled_tokens]):
                    self.query_pos.copy_to_gpu(total_num_scheduled_tokens)
                self.num_scheduled_tokens.np[:num_reqs] = num_scheduled_tokens
                if _need_h2d('nst', self.num_scheduled_tokens.gpu, self.num_scheduled_tokens.np[:num_reqs]):
                    self.num_scheduled_tokens.copy_to_gpu(num_reqs)

                # positions directly from CPU positions_np (eliminates Gather+Cast+Add+SetItem!)
                pos_arr = np.ascontiguousarray(positions_np, dtype=np.int64)
                if not copy_prefix_async(self.positions, pos_arr):
                    self.positions[:len(pos_arr)].copy_(jt.array(pos_arr, dtype=self.positions.dtype))

                # seq_lens directly from CPU sl_np + zeroing shrunk tail (eliminates Add+SetItem+Fill!)
                prev_sl = getattr(self, '_acl_prev_seq_lens_n', int(self.seq_lens.shape[0]))
                copy_n = max(num_reqs, min(prev_sl, int(self.seq_lens.shape[0])))
                if copy_n == num_reqs:
                    sl_upload = np.ascontiguousarray(sl_np, dtype=np.int32)
                else:
                    sl_upload = np.zeros(copy_n, dtype=np.int32)
                    sl_upload[:num_reqs] = sl_np
                if not copy_prefix_async(self.seq_lens, sl_upload):
                    self.seq_lens[:copy_n].copy_(jt.array(sl_upload, dtype=self.seq_lens.dtype))
                self._acl_prev_seq_lens_n = num_reqs

                self.input_batch.block_table.compute_slot_mapping(
                    num_reqs,
                    _cached_prefix_view(self.query_start_loc.gpu, num_reqs + 1),
                    _cached_prefix_view(self.positions, total_num_scheduled_tokens),
                )

                self._prepare_input_ids(
                    scheduler_output,
                    num_reqs,
                    total_num_scheduled_tokens,
                    cu_num_tokens,
                )

                self._acl_mrope_contig_active = None
                if self.uses_mrope:
                    mrope_gpu = self.mrope_positions.gpu
                    mrope_rows = int(mrope_gpu.shape[0])
                    mrope_cols = int(mrope_gpu.shape[1])
                    mrope_dtype = mrope_gpu.dtype
                    mrope_esz = 8 if str(mrope_dtype).removeprefix('torch.') == 'int64' else 4
                    mat = None
                    if _acl_mrope_fast_vals is not None:
                        for row in range(mrope_rows):
                            if not copy_prefix_async(mrope_gpu, _acl_mrope_fast_vals, dst_byte_off=row * mrope_cols * mrope_esz):
                                mrope_gpu[row, :len(_acl_mrope_fast_vals)].copy_(jt.array(_acl_mrope_fast_vals, dtype=mrope_dtype))
                    elif total_num_scheduled_tokens <= 512:
                        mat = np.array(self.mrope_positions.np[:, :total_num_scheduled_tokens], copy=True, order="C")
                        for row in range(mrope_rows):
                            row_arr = mat[row]
                            if not copy_prefix_async(mrope_gpu, row_arr, dst_byte_off=row * mrope_cols * mrope_esz):
                                mrope_gpu[row, :len(row_arr)].copy_(jt.array(row_arr, dtype=mrope_dtype))
                    else:
                        mrope_np = self.mrope_positions.np
                        for row in range(mrope_rows):
                            row_arr = np.ascontiguousarray(mrope_np[row, :total_num_scheduled_tokens])
                            if not copy_prefix_async(mrope_gpu, row_arr, dst_byte_off=row * mrope_cols * mrope_esz):
                                mrope_gpu[row, :len(row_arr)].copy_(jt.array(row_arr, dtype=mrope_dtype))

                    _mrope_ver = _read_storage_version(mrope_gpu)
                    # Always keep mrope_positions.gpu synchronized above so padded reads, partial
                    # writes, offset/cloned slices, and external updates see current positions.
                    # For decode and small prefills (T <= 512, <= 12 KB per bucket), also maintain
                    # an exact contiguous (3, T) mirror with a stable captured pointer and
                    # version-tagged host bounds for QK-RoPE validation without D2H syncs.
                    if (total_num_scheduled_tokens <= 512
                            and not getattr(self, "is_multimodal_pruning_enabled", False)
                            and isinstance(_mrope_ver, tuple)
                            and len(_mrope_ver) >= 3):
                        import torch
                        cbufs = getattr(self, '_acl_mrope_contig_bufs', None)
                        if cbufs is None:
                            cbufs = {}
                            self._acl_mrope_contig_bufs = cbufs
                        ckey = (mrope_rows, int(total_num_scheduled_tokens))
                        cbuf = cbufs.get(ckey)
                        if cbuf is None:
                            if len(cbufs) >= 16:
                                cbufs.clear()
                            cbuf = torch.zeros(ckey, dtype=mrope_dtype, device=self.device)
                            jt.sync([cbuf])
                            cbufs[ckey] = cbuf
                        if mat is None:
                            mat = np.array(np.broadcast_to(_acl_mrope_fast_vals, ckey), copy=True, order="C")
                        if not (cbuf._storage_is_contiguous() and copy_prefix_async(cbuf, mat)):
                            cbuf.copy_(torch.Tensor(jt.array(mat, dtype=mrope_dtype)))
                        _cbuf_ver = _read_storage_version(cbuf)
                        _cbuf_hgen = int(getattr(cbuf, "_acl_h2d_write_gen", 0))
                        cbuf._acl_qk_rope_pos_bounds = None
                        if mat.size > 0 and _cbuf_ver is not None and _cbuf_ver != ():
                            cbuf._acl_qk_rope_pos_bounds = (
                                (id(cbuf), getattr(cbuf, "var_ptr", None), tuple(int(d) for d in cbuf.shape), _cbuf_ver, _cbuf_hgen),
                                int(mat.min()),
                                int(mat.max()),
                            )
                        if isinstance(_cbuf_ver, tuple) and len(_cbuf_ver) >= 3:
                            self._acl_mrope_contig_active = {
                                "num_tokens": int(total_num_scheduled_tokens),
                                "cbuf": cbuf,
                                "cbuf_ver": _cbuf_ver,
                                "cbuf_hgen": _cbuf_hgen,
                                "mrope_gpu": mrope_gpu,
                                "mrope_gpu_ver": _mrope_ver,
                                "mrope_gpu_hgen": int(getattr(mrope_gpu, "_acl_h2d_write_gen", 0)),
                            }

                # logits_indices directly from CPU (cu_num_tokens - 1) without NPU Sub kernel!
                import torch
                li_buf = getattr(self, '_acl_logits_indices_buf', None)
                max_reqs = int(self.query_start_loc.gpu.shape[0])
                if li_buf is None or int(li_buf.shape[0]) < max_reqs:
                    li_buf = torch.zeros((max_reqs,), dtype=self.query_start_loc.gpu.dtype, device=self.device)
                    jt.sync([li_buf])
                    self._acl_logits_indices_buf = li_buf
                li_arr = np.ascontiguousarray(cu_num_tokens - 1, dtype=np.int32)
                _li_sig = (id(li_buf), None, li_arr.shape, li_arr.tobytes()) if (dedup_h2d and li_arr.nbytes <= 4096) else None
                if _li_sig is None or h2d_cache.get('logits_idx') != _li_sig:
                    if copy_prefix_async(li_buf, li_arr):
                        if _li_sig is not None:
                            h2d_cache['logits_idx'] = _li_sig
                        else:
                            h2d_cache.pop('logits_idx', None)
                    else:
                        h2d_cache.pop('logits_idx', None)
                        li_buf[:len(li_arr)].copy_(jt.array(li_arr, dtype=li_buf.dtype))
                logits_indices = li_buf[:num_reqs]

                return logits_indices, None, 1
            finally:
                for t in bts:
                    t._jittor_acl_runner = None
        set_attr(cls, '_prepare_inputs', _prepare_inputs_acl)

    set_attr(cls, '__init__', initialize)
    set_attr(cls, '_jittor_host_lengths', True)
    return True


def patch_model_runner_targeted_output_sync(module):
    """Publish side-effect sinks, then wait for the sampled-ID host copy.

    vLLM's non-timing output event records on a logical copy stream. Jittor's
    stream facade serializes those streams, but its Event.record() synchronizes
    the entire device. A CPU copy Var is still lazy, and its dependency graph
    does not include all KV-cache side-effect sinks. Submit every pending sink
    without a device-wide wait, then explicitly sync the host copy. Keep
    unusual outputs on vLLM's original route until covered by tests.
    """
    import jittor as _jt
    exp_env = os.environ.get('JITTOR_VLLM_EXPERIMENTAL_TARGETED_OUTPUT_SYNC')
    acl_default = (
        _acl_active(_jt)
        and exp_env != '0'
        and os.environ.get('JITTOR_VLLM_ACL_TARGETED_OUTPUT_SYNC', '1') != '0'
    )
    if not acl_default and exp_env != '1':
        return False
    cls = getattr(module, 'AsyncGPUModelRunnerOutput', None)
    if cls is None or getattr(cls, '_jittor_targeted_output_sync', False):
        return False
    original_init = cls.__init__

    CompletedOutputCopyEvent = _CompletedCopyEvent

    @wraps(original_init)
    def initialize(self, model_runner_output, sampled_token_ids,
                   logprobs_tensors, invalid_req_indices,
                   async_output_copy_stream, vocab_size,
                   routed_experts=None, check_ep_fault=False, num_nans=None):
        if (logprobs_tensors is not None or routed_experts is not None
                or check_ep_fault or num_nans is not None
                or int(sampled_token_ids.shape[-1]) != 1):
            return original_init(
                self, model_runner_output, sampled_token_ids,
                logprobs_tensors, invalid_req_indices,
                async_output_copy_stream, vocab_size, routed_experts,
                check_ep_fault=check_ep_fault, num_nans=num_nans)

        import torch

        self._model_runner_output = model_runner_output
        self._invalid_req_indices = invalid_req_indices
        self._sampled_token_ids = sampled_token_ids
        self.vocab_size = vocab_size
        self._logprobs_tensors = None
        self._routed_experts = None
        import jittor as jt
        deferred_evt = None
        if _acl_active(jt):
            self.sampled_token_ids_cpu = sampled_token_ids.to(
                'cpu', non_blocking=True)
            jt.sync_all(False)
            if os.environ.get('JITTOR_VLLM_ACL_ASYNC_OUTPUT_SYNC', '1') != '0':
                class _DeferredSyncEvent:
                    __slots__ = ('_var',)
                    def __init__(self, v):
                        self._var = v
                    def query(self):
                        return self._var is None
                    def synchronize(self):
                        if self._var is not None:
                            self._var.sync()
                            self._var = None
                deferred_evt = _DeferredSyncEvent(self.sampled_token_ids_cpu)
            else:
                self.sampled_token_ids_cpu.sync()
        else:
            default_stream = torch.cuda.current_stream()
            with torch.cuda.stream(async_output_copy_stream):
                async_output_copy_stream.wait_stream(default_stream)
                self.sampled_token_ids_cpu = sampled_token_ids.to(
                    'cpu', non_blocking=True)
                jt.sync_all(False)
                self.sampled_token_ids_cpu.sync()
        self._logprobs_tensors_cpu = None
        self._routed_experts_cpu = None
        self._num_nans = None
        self._num_nans_cpu = None
        self._has_fault = None
        self.async_copy_ready_event = deferred_evt if deferred_evt is not None else CompletedOutputCopyEvent()

    set_attr(cls, '__init__', initialize)
    set_attr(cls, '_jittor_targeted_output_sync', True)
    return True


def patch_model_runner_async_output_fetch(module):
    """Experimentally overlap legacy-runner token readback with host work.

    The regular compatibility Event records by draining the whole device.
    Jittor's fetch callback instead owns a host snapshot, and the scheduler
    waits for that specific output in ``get_output``. Install only after graph
    capture so memory profiling and warmup keep their original execution.
    """
    if os.environ.get('JITTOR_VLLM_EXPERIMENTAL_LEGACY_ASYNC_FETCH') != '1':
        return False
    cls = getattr(module, 'AsyncGPUModelRunnerOutput', None)
    if cls is None or getattr(cls, '_jittor_async_output_fetch', False):
        return False
    original_init = cls.__init__

    class PendingTokenIds(_PendingHostCopy):
        def __init__(self, value):
            self.shape = tuple(int(dim) for dim in value.shape)
            super().__init__(value, label='Jittor sampled-token fetch',
                             timeout=120.0, sync=True)

    @wraps(original_init)
    def initialize(self, model_runner_output, sampled_token_ids,
                   logprobs_tensors, invalid_req_indices,
                   async_output_copy_stream, vocab_size,
                   routed_experts=None):
        import jittor as jt

        if (not _native_cuda_active(jt) or logprobs_tensors is not None
                or routed_experts is not None
                or int(sampled_token_ids.shape[-1]) != 1):
            return original_init(
                self, model_runner_output, sampled_token_ids,
                logprobs_tensors, invalid_req_indices,
                async_output_copy_stream, vocab_size, routed_experts)

        self._model_runner_output = model_runner_output
        self._invalid_req_indices = invalid_req_indices
        self._sampled_token_ids = sampled_token_ids
        self.vocab_size = vocab_size
        self._logprobs_tensors = None
        self._routed_experts = None
        self.sampled_token_ids_cpu = PendingTokenIds(sampled_token_ids)
        self._logprobs_tensors_cpu = None
        self._routed_experts_cpu = None
        self.async_copy_ready_event = self.sampled_token_ids_cpu

    set_attr(cls, '__init__', initialize)
    set_attr(cls, '_jittor_async_output_fetch', True)
    return True


def patch_v2_runner_async_output_fetch(module):
    """Experimentally fetch simple V2 sampler outputs without Event.record.

    V2 uses ``gpu.async_utils.AsyncOutput`` rather than the legacy wrapper.
    Keep speculative decoding, logprobs, NaN diagnostics, and prompt-logprobs
    on the original vLLM path until separately verified.
    """
    if os.environ.get('JITTOR_VLLM_EXPERIMENTAL_V2_ASYNC_FETCH') != '1':
        return False
    cls = getattr(module, 'AsyncOutput', None)
    if cls is None or getattr(cls, '_jittor_async_output_fetch', False):
        return False
    original_init = cls.__init__

    class PendingArray(_PendingHostCopy):
        def __init__(self, value):
            super().__init__(value, label='Jittor V2 output fetch',
                             timeout=120.0, sync=False)

    class PendingCopies:
        def __init__(self, *arrays):
            self._arrays = arrays

        def synchronize(self):
            for array in self._arrays:
                array.synchronize()

    @wraps(original_init)
    def initialize(self, model_runner_output, sampler_output,
                   num_sampled_tokens, main_stream, copy_stream):
        import jittor as jt

        sampled = sampler_output.sampled_token_ids
        if (not _native_cuda_active(jt)
                or sampler_output.logprobs_tensors is not None
                or sampler_output.num_nans is not None
                or model_runner_output.prompt_logprobs_dict
                or int(sampled.shape[-1]) != 1):
            return original_init(
                self, model_runner_output, sampler_output,
                num_sampled_tokens, main_stream, copy_stream)

        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        self.sampled_token_ids = PendingArray(sampled)
        self.num_sampled_tokens_np = PendingArray(num_sampled_tokens)
        self.logprobs_tensors = None
        self.num_nans = None
        self.prompt_logprobs_dict = {}
        self.copy_event = PendingCopies(
            self.sampled_token_ids, self.num_sampled_tokens_np)
        # Both fetches are queued before one lazy-graph publication. They own
        # their source Vars and host snapshots until get_output consumes them.
        jt.sync_all(False)

    set_attr(cls, '__init__', initialize)
    set_attr(cls, '_jittor_async_output_fetch', True)
    return True


def patch_cpu_gpu_buffer(module):
    """Expose the current CPU allocation through Jittor's writable data view.

    Native ``numpy()`` is a snapshot, while this vLLM helper uses ``np`` as
    writable host storage before copying to CUDA. Reacquire the public data
    view after tensor writes, which can replace a lazy tensor's allocation.
    """
    import jittor as jt

    cls = module.CpuGpuBuffer
    if getattr(cls, '_jittor_numpy_view', False):
        return False

    def get_numpy(self):
        if not getattr(self, '_jittor_has_numpy', False):
            raise AttributeError('CpuGpuBuffer was created with with_numpy=False')
        mirror = getattr(self, '_jittor_numpy_mirror', None)
        if mirror is not None:
            return mirror
        return _cpu_storage_ndarray(self.cpu)

    def enable_numpy(self, value):
        # The upstream constructor assigns cpu.numpy() once, after rejecting
        # unsupported NumPy dtypes. Keep that opt-in, not its detached copy.
        self._jittor_has_numpy = True

    original_copy_to_gpu = cls.copy_to_gpu

    @wraps(original_copy_to_gpu)
    def copy_to_gpu(self, n=None):
        mirror = getattr(self, '_jittor_numpy_mirror', None)
        if mirror is not None:
            import numpy as np
            import torch
            count = len(mirror) if n is None else n
            arr = np.ascontiguousarray(mirror[:count])
            if _acl_active(jt):
                # Keep self.cpu synchronized with mirror (zero NPU sync; RAM memcpy) so
                # vLLM metadata builders reading query_start_loc_cpu/etc. see fresh values.
                cpu_buf = getattr(self, 'cpu', None)
                if cpu_buf is not None:
                    try:
                        _cpu_storage_ndarray(cpu_buf)[:count] = arr
                    except Exception:
                        cpu_buf[:count].copy_(torch.from_numpy(np.array(arr, copy=True)))
                # Direct async host->device prefix copy on compute stream (zero host sync).
                from .acl_platform import acl_copy_prefix_async
                contiguous = self.gpu._storage_is_contiguous()
                if contiguous and acl_copy_prefix_async(self.gpu, arr):
                    return _cached_prefix_view(self.gpu, count)
                src = jt.array(arr, dtype=self.gpu.dtype)
                dst = self.gpu[:count]
                dst.copy_(src, non_blocking=True)
                return dst
            # Own the bytes before handing them to Jittor's lazy copy graph.
            source = torch.from_numpy(np.array(arr, copy=True))
            self.cpu[:count].copy_(source)
        elif _acl_active(jt) and getattr(self, '_jittor_has_numpy', False):
            import numpy as np
            from .acl_platform import acl_copy_prefix_async
            if self.gpu._storage_is_contiguous():
                cpu_arr = _cpu_storage_ndarray(self.cpu)
                count = len(cpu_arr) if n is None else n
                arr = np.ascontiguousarray(cpu_arr[:count])
                if acl_copy_prefix_async(self.gpu, arr):
                    return _cached_prefix_view(self.gpu, count)
        return original_copy_to_gpu(self, n)

    original_init = cls.__init__
    _unset = object()

    if original_init is not object.__init__:
        try:
            _sig_params = inspect.signature(original_init).parameters
        except (TypeError, ValueError):
            _sig_params = {}
        _pin_param = _sig_params.get('pin_memory')
        _default_pin_memory = (
            _pin_param.default
            if _pin_param is not None and _pin_param.default is not inspect.Parameter.empty
            else getattr(module, 'PIN_MEMORY', False)
        )
        _with_numpy_param = _sig_params.get('with_numpy')
        _default_with_numpy = (
            _with_numpy_param.default
            if _with_numpy_param is not None and _with_numpy_param.default is not inspect.Parameter.empty
            else True
        )

        @wraps(original_init)
        def init_buffer(self, *args, **kwargs):
            dtype = kwargs.get('dtype', _unset)
            device = kwargs.get('device', _unset)
            extra_keys = set(kwargs) - {'dtype', 'device', 'pin_memory', 'with_numpy'}
            if extra_keys or dtype is _unset or device is _unset or not _acl_active(jt):
                return original_init(self, *args, **kwargs)
            dev_type = getattr(device, 'type', None)
            if isinstance(dev_type, str):
                dev_kind = dev_type.lower()
            elif isinstance(device, str):
                dev_kind = device.lower().split(':', 1)[0]
            else:
                dev_kind = ''
            if dev_kind not in ('cuda', 'npu', 'acl'):
                return original_init(self, *args, **kwargs)
            import torch
            u64_dtype = getattr(torch, 'uint64', None)
            i64_dtype = getattr(torch, 'int64', None)
            if u64_dtype is None or i64_dtype is None:
                return original_init(self, *args, **kwargs)
            if dtype is not u64_dtype and not (
                type(dtype) is type(u64_dtype) and bool(dtype == u64_dtype)
            ):
                return original_init(self, *args, **kwargs)
            from contextlib import nullcontext
            pin_memory = kwargs.get('pin_memory', _default_pin_memory)
            with_numpy = kwargs.get('with_numpy', _default_with_numpy)
            inf_mode = getattr(torch, 'inference_mode', None)
            ctx = inf_mode(False) if callable(inf_mode) else nullcontext()
            with ctx:
                # CANN ACLNN Expand does not support uint64; materialize zeroed
                # NPU storage as int64 and reinterpret as uint64 with zero CPU fallback.
                self.cpu = torch.zeros(
                    *args, dtype=dtype, device='cpu', pin_memory=pin_memory,
                )
                self.gpu = torch.zeros(
                    tuple(int(d) for d in self.cpu.shape),
                    dtype=i64_dtype,
                    device=device,
                ).view(self.cpu.dtype)
            if with_numpy:
                self.np = self.cpu.numpy()

        set_attr(cls, '__init__', init_buffer)

    set_attr(cls, 'np', property(get_numpy, enable_numpy))
    set_attr(cls, 'copy_to_gpu', copy_to_gpu)
    set_attr(cls, '_jittor_numpy_view', True)
    return True


def patch_compile_only_triton_warmup(module):
    """Let Triton compile vLLM's pointer descriptors without a CUDA launch."""
    from triton.runtime.jit import JITFunction

    current = JITFunction.run
    original = getattr(current, '_jittor_orig', None)
    if original is None or getattr(current, '_jittor_compile_only_warmup', False):
        return False
    descriptor = module.TritonWarmupTensor
    triton_compat = sys.modules.get('jittor.compat.triton')
    register_desc = getattr(triton_compat, 'register_compile_only_descriptor', None)
    unregister_desc = getattr(triton_compat, 'unregister_compile_only_descriptor', None)
    supports_token = False
    if callable(register_desc) and callable(unregister_desc):
        try:
            supports_token = (
                'return_token' in inspect.signature(register_desc).parameters
                and 'token' in inspect.signature(unregister_desc).parameters
            )
        except (TypeError, ValueError):
            supports_token = False
    if getattr(JITFunction, '_jittor_bridge', False) and supports_token:
        registered = getattr(JITFunction, '_jittor_compile_only_descriptors', None)
        _, token = register_desc(descriptor, return_token=True)
        if token is None and registered is not None and descriptor in registered:
            return False
        from jittor.compat.transaction import active_transaction
        tx = active_transaction()
        next_registered = (
            frozenset((descriptor,)) if registered is None
            else (registered | frozenset((descriptor,)))
        )
        try:
            if token is not None and tx is not None:
                tx.record_undo(
                    lambda d=descriptor, tok=token, fn=unregister_desc: fn(d, token=tok)
                )
            if registered is None or descriptor not in registered:
                set_attr(
                    JITFunction,
                    '_jittor_compile_only_descriptors',
                    next_registered,
                )
        except BaseException:
            if token is not None:
                unregister_desc(descriptor, token=token)
            raise
        return True

    @wraps(current)
    def run(self, *args, grid=None, warmup=False, **kwargs):
        values = (*args, *kwargs.values())
        if warmup and any(isinstance(value, descriptor) for value in values):
            import jittor as jt
            if any(isinstance(value, jt.Var) for value in values):
                raise TypeError('compile-only warmup cannot mix real Jittor tensors')
            return original(self, *args, grid=grid, warmup=True, **kwargs)
        return current(self, *args, grid=grid, warmup=warmup, **kwargs)

    # The marker belongs to the installed function: a later patch call reads
    # JITFunction.run, and transaction rollback restores its prior identity.
    run._jittor_compile_only_warmup = True
    set_attr(JITFunction, 'run', run)
    return True


def patch_ngram_numpy_inputs(module):
    """Give Numba fresh CPU arrays from Jittor's Torch-compatible tensors."""
    cls = module.NgramProposer
    if getattr(cls, '_jittor_numpy_inputs', False):
        return False
    original = cls.propose

    @wraps(original)
    def propose(self, num_speculative_tokens, sampled_token_ids,
                num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        import numpy as np

        def as_numpy(value):
            if isinstance(value, np.ndarray):
                return value
            if not getattr(value, 'is_cpu', False):
                raise TypeError('N-gram proposal inputs must reside on CPU')
            return np.asarray(host_numpy(value))

        return original(
            self, num_speculative_tokens, sampled_token_ids,
            as_numpy(num_tokens_no_spec), as_numpy(token_ids_cpu),
            slot_mappings)

    set_attr(cls, 'propose', propose)
    set_attr(cls, '_jittor_numpy_inputs', True)
    return True


_INPUT_BATCH_HOST_ARRAYS = {
    'token_ids_cpu': 'token_ids_cpu_tensor',
    'is_token_ids': 'is_token_ids_tensor',
    'num_tokens_no_spec': 'num_tokens_no_spec_cpu_tensor',
    'num_prompt_tokens': 'num_prompt_tokens_cpu_tensor',
    'num_computed_tokens_cpu': 'num_computed_tokens_cpu_tensor',
    'temperature_cpu': 'temperature_cpu_tensor',
    'top_p_cpu': 'top_p_cpu_tensor',
    'top_k_cpu': 'top_k_cpu_tensor',
    'frequency_penalties_cpu': 'frequency_penalties_cpu_tensor',
    'presence_penalties_cpu': 'presence_penalties_cpu_tensor',
    'repetition_penalties_cpu': 'repetition_penalties_cpu_tensor',
    'num_accepted_tokens_cpu': 'num_accepted_tokens_cpu_tensor',
}


def _host_array_property(array_name, tensor_name):
    import numpy as np

    slot_np = '_jt_np_' + array_name
    slot_t = '_jt_tensor_' + tensor_name

    def read_np(self):
        arr = self.__dict__.get(slot_np)
        if arr is None:
            t = self.__dict__.get(slot_t)
            if t is None:
                raise AttributeError(array_name)
            arr = np.array(host_numpy(t), copy=True)
            self.__dict__[slot_np] = arr
        return arr

    def write_np(self, value):
        if isinstance(value, np.ndarray):
            self.__dict__[slot_np] = value
        else:
            arr = read_np(self)
            arr[...] = value

    def read_tensor(self):
        arr = self.__dict__.get(slot_np)
        if arr is not None:
            import torch
            return torch.from_numpy(arr)
        t = self.__dict__.get(slot_t)
        if t is None:
            raise AttributeError(tensor_name)
        return t

    def write_tensor(self, value):
        self.__dict__[slot_t] = value
        self.__dict__.pop(slot_np, None)

    return property(read_np, write_np), property(read_tensor, write_tensor)


def patch_input_batch_host_arrays(module):
    """Keep legacy runner request/sampling arrays coherent with CPU tensors."""
    cls = module.InputBatch
    if getattr(cls, '_jittor_host_arrays', False):
        return False
    for array_name, tensor_name in _INPUT_BATCH_HOST_ARRAYS.items():
        np_prop, tensor_prop = _host_array_property(array_name, tensor_name)
        set_attr(cls, array_name, np_prop)
        set_attr(cls, tensor_name, tensor_prop)

    def make_prompt_token_ids_cpu_tensor(self):
        import jittor as jt
        import torch

        num_reqs = self.num_reqs
        if num_reqs == 0:
            raise ValueError("zero-size array has no maximum prompt length")
        max_prompt_len = self.num_prompt_tokens[:num_reqs].max()
        result = torch.empty((num_reqs, max_prompt_len), device='cpu',
                             dtype=torch.int64, pin_memory=module.PIN_MEMORY)
        # This helper's local array has the same alias requirement as the
        # persistent fields above. Populate the returned tensor's storage,
        # not a detached numpy() snapshot; vocab_size is the padding sentinel.
        prompt_tokens = _cpu_storage_ndarray(result)
        prompt_tokens[:] = self.token_ids_cpu[:num_reqs, :max_prompt_len]
        for i in range(num_reqs):
            prompt_tokens[i, self.num_prompt_tokens[i]:] = self.vocab_size
        return result

    set_attr(cls, '_make_prompt_token_ids_cpu_tensor', make_prompt_token_ids_cpu_tensor)
    set_attr(cls, '_jittor_host_arrays', True)
    return True


def patch_v2_model_runner_graph_teardown(module):
    """Release captured NCCL nodes before vLLM tears down process groups.

    A CUDA Graph may retain a TP communicator. If it survives the runner's
    shutdown, Jittor's native NCCL finalizer can block in ncclCommDestroy even
    though all Python worker cleanup completed. Reset graph executables while
    their CUDA context and communicator are both still alive.
    """
    cls = module.GPUModelRunner
    if getattr(cls, '_jittor_graph_teardown', False):
        return False
    original_shutdown = cls.shutdown

    @wraps(original_shutdown)
    def shutdown(self, *args, **kwargs):
        import sys
        synced = False
        manager = getattr(self, 'cudagraph_manager', None)
        graphs_by_shape = getattr(manager, 'graphs', None)
        if graphs_by_shape:
            import jittor as jt
            jt.sync_all(True)
            synced = True
            # Different shape descriptors may refer to the same executable.
            graphs = {id(graph): graph for graph in graphs_by_shape.values()}
            for graph in graphs.values():
                graph.reset()
            graphs_by_shape.clear()
            keepalive = getattr(manager, '_jittor_capture_keepalive', None)
            if keepalive is not None:
                keepalive.clear()
        ta = sys.modules.get('jittor_vllm.triton_attn')
        if ta is not None and hasattr(ta, 'release_runtime_caches'):
            model = getattr(self, 'model', None)
            caches = []
            kv_caches = getattr(self, 'kv_caches', None)
            if kv_caches is not None:
                caches.append(kv_caches)
            vllm_config = getattr(self, 'vllm_config', None)
            comp = getattr(vllm_config, 'compilation_config', None)
            sfc = getattr(comp, 'static_forward_context', None)
            if isinstance(sfc, dict):
                caches.append(sfc)
            if model is not None or caches:
                ta.release_runtime_caches(
                    model=model,
                    kv_caches=caches or None,
                    clear_all_mirrors=bool(not caches and isinstance(model, ta._ReplayModel)),
                    synced=synced,
                )
        return original_shutdown(self, *args, **kwargs)

    set_attr(cls, 'shutdown', shutdown)
    set_attr(cls, '_jittor_graph_teardown', True)
    return True


def patch_v2_model_runner_block_metadata_scope(module):
    """Limit deferred block metadata writes to the paired runner operation."""
    cls = module.GPUModelRunner
    marker = '_jittor_block_metadata_scope'
    if getattr(cls, marker, False):
        return False
    original = cls.prepare_attn

    @wraps(original)
    def prepare_attn(self, *args, **kwargs):
        if self.pcp_manager is not None:
            return original(self, *args, **kwargs)
        previous = getattr(_FUSED_BLOCK_METADATA_SCOPE, 'block_tables', None)
        _FUSED_BLOCK_METADATA_SCOPE.block_tables = self.block_tables
        try:
            return original(self, *args, **kwargs)
        finally:
            _FUSED_BLOCK_METADATA_SCOPE.block_tables = previous

    set_attr(cls, 'prepare_attn', prepare_attn)
    set_attr(cls, marker, True)
    return True


def patch_v2_model_runner_no_auto_replay(module):
    """Keep Jittor implicit auto_graph_replay off during vLLM model steps.

    vLLM keeps per-step attention metadata in its forward context rather than
    in module call arguments, so implicit auto_graph_replay would freeze stale
    block tables and slot mappings. Using ``jt.flag_scope`` restores the flag
    on exit without mutating framework state globally.
    """
    cls = getattr(module, 'GPUModelRunner', None)
    marker = '_jittor_no_auto_replay'
    if cls is None or getattr(cls, marker, False):
        return False
    original = getattr(cls, 'execute_model', None)
    if original is None:
        return False

    @wraps(original)
    def execute_model(self, *args, **kwargs):
        import jittor as jt
        flag_scope = getattr(jt, 'flag_scope', None)
        if flag_scope is not None:
            with flag_scope(auto_graph_replay=0):
                return original(self, *args, **kwargs)
        return original(self, *args, **kwargs)

    set_attr(cls, 'execute_model', execute_model)
    set_attr(cls, marker, True)
    return True


def patch_v2_model_runner(module):
    from .qwen35 import install_runner
    hybrid = install_runner(module)
    teardown = patch_v2_model_runner_graph_teardown(module)
    h2d_batch = patch_model_runner_h2d_batch(module)
    metadata_scope = patch_v2_model_runner_block_metadata_scope(module)
    no_auto_replay = patch_v2_model_runner_no_auto_replay(module)
    from .triton_attn import _patch_model_runner_kv_helpers
    kv_helpers = _patch_model_runner_kv_helpers(module)
    return hybrid or teardown or h2d_batch or metadata_scope or no_auto_replay or kv_helpers


PATCHES = {
    'vllm.model_executor.warmup.jit_warmup_triton_helper': patch_compile_only_triton_warmup,
    'vllm.v1.spec_decode.ngram_proposer': patch_ngram_numpy_inputs,
    'vllm.v1.worker.block_table': patch_v1_block_table_metadata,
    'vllm.v1.worker.gpu.buffer_utils': patch_buffer_pool,
    'vllm.v1.worker.gpu.async_utils': patch_async_copy_to_np,
    'vllm.v1.worker.gpu.input_batch': patch_decode_metadata,
    'vllm.v1.worker.gpu.block_table': patch_block_table_metadata,
    'vllm.v1.worker.gpu.sample.states': patch_sampling_states,
    'vllm.v1.worker.gpu.sample.sampler': patch_sampler,
    'vllm.v1.worker.gpu_model_runner': patch_model_runner_host_lengths,
    'vllm.v1.worker.gpu.model_runner': patch_v2_model_runner,
    'vllm.v1.utils': patch_cpu_gpu_buffer,
    'vllm.v1.worker.gpu_input_batch': patch_input_batch_host_arrays,
}
