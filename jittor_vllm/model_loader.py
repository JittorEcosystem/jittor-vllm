"""Model-loader boundaries unavailable in eager Jittor execution."""

from collections.abc import Mapping
from contextlib import nullcontext
from functools import wraps
import inspect
import math
import sys

import jittor as jt
from jittor.compat.transaction import (
    TransactionConflict,
    active_transaction,
    set_attr,
)

from ._guards import source_sha256



_STAGE_METHOD_SHA256 = {
    '__init__': '5b57e610c2cae81beb6f80d1bf9cae4cb7c1880d5638f07586107bed1dacfc41',
    '__getattr__': '6fae1ea96f0376ec37101798d03bf40bb26b931b2c4051137a1a69f2e51fba06',
    '__call__': '882d79a09b856fe39edf77800d65c10c0483386c741b50a5b663283351f3ef1a',
    'extra_repr': '0fee467c50467c8fb5842beef292b704cba040de3efce1eb76e58734f5482abf',
}
_STAGE_MARKER = '_jittor_stage_metadata_delegate'
_SHARDED_SAVE_MARKER = '_jittor_acl_sharded_save_patched'
_ACL_PACKED_PRIVATE_ATTRS = (
    '_acl_unquant_w_nz',
    '_acl_unquant_bf16_w_nd',
    '_acl_unquant_i8_w_nz',
    '_acl_unquant_i8_w_sc',
    '_acl_lm_w_nz',
)


class _StageMetadata:
    """Strongly own a skipped template without exposing a Module child."""

    __slots__ = ('module',)

    def __init__(self, module):
        self.module = module


def patch_stage_missing_layer(module):
    """Adapt only the pinned vLLM metadata placeholder, never Module traversal.

    Torch bypasses child registration by writing the delegate into __dict__.
    Jittor discovers children from __dict__ itself. Hide only that delegate in
    a plain owner while preserving its identity and strong lifetime. Replace
    the vLLM class binding, so rollback also leaves existing objects usable.
    """
    if getattr(module, _STAGE_MARKER, False):
        return False
    original = module.StageMissingLayer
    if not issubclass(original, jt.Module):
        return False
    if (original.__module__ != module.__name__
            or tuple(inspect.signature(original.__init__).parameters)
            != ('self', 'stage_name', 'module')
            or any(source_sha256(getattr(original, name)) != digest
                   for name, digest in _STAGE_METHOD_SHA256.items())):
        raise RuntimeError('vLLM StageMissingLayer source/signature changed')

    class StageMissingLayer(original):
        @wraps(original.__init__)
        def __init__(self, *args, **kwargs):
            original.__init__(self, *args, **kwargs)
            self.__dict__['_vllm_stage_metadata'] = _StageMetadata(
                self.__dict__.pop('module'))

        @property
        def module(self):
            return self.__dict__['_vllm_stage_metadata'].module

        def __getattr__(self, name):
            return getattr(self.__dict__['_vllm_stage_metadata'].module, name)

    StageMissingLayer.__module__ = original.__module__
    StageMissingLayer.__qualname__ = original.__qualname__
    set_attr(module, 'StageMissingLayer', StageMissingLayer)
    set_attr(module, _STAGE_MARKER, True)
    return True


def skip_layerwise_reload_metadata(module):
    """Skip meta-device reload bookkeeping; eager loading owns real tensors.

    vLLM's layerwise reloader captures every parameter through ``.to('meta')``.
    Jittor has no meta storage, and eager model loading never invokes the
    deferred reloader. Leaving the call as an explicit no-op avoids pretending
    that a meta tensor or zero-copy restoration exists.
    """

    if getattr(module, "_jittor_eager_reload_metadata", False):
        return False

    def record_metadata_for_reloading(model):
        del model
        return None

    set_attr(module, "record_metadata_for_reloading", record_metadata_for_reloading)
    set_attr(module, "_jittor_eager_reload_metadata", True)
    return True


def _is_pos_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _tensor_numel(tensor) -> int:
    if tensor is None:
        return 0
    numel = getattr(tensor, "numel", None)
    if callable(numel):
        return int(numel())
    size = getattr(tensor, "size", None)
    if isinstance(size, int) and not isinstance(size, bool):
        return size
    return 0


def _unpack_acl_fractal_nz(packed, out_features, in_features):
    """Lossless inverse of ``jittor.kernels.acl_pack_linear_weight``.

    ``pack_linear_weight`` pads ``[N, K]`` with zeros to
    ``[n_blocks * 16, k_blocks * 16]``, reshapes to ``[n_blocks, 16, k_blocks, 16]``,
    and transposes axes ``(2, 0, 1, 3)`` to ``[k_blocks, n_blocks, 16, 16]``.
    Permuting ``(1, 2, 0, 3)``, reshaping to ``[n_blocks * 16, k_blocks * 16]``,
    and slicing ``[:N, :K]`` recovers the exact original BF16/FP16 tensor.
    """
    if not _is_pos_int(out_features) or not _is_pos_int(in_features):
        raise ValueError(
            f"Invalid ACL FRACTAL_NZ logical shape: ({out_features!r}, {in_features!r})"
        )
    shape = getattr(packed, "shape", None)
    if shape is None or len(shape) != 4:
        raise ValueError(
            f"Expected 4D ACL FRACTAL_NZ tensor, got shape={shape!r}"
        )
    n_blocks = (out_features + 15) // 16
    k_blocks = (in_features + 15) // 16
    expected = (k_blocks, n_blocks, 16, 16)
    actual = tuple(int(dim) for dim in shape)
    if actual != expected:
        raise ValueError(
            f"ACL FRACTAL_NZ shape {actual} does not match expected {expected} "
            f"for logical weight ({out_features}, {in_features})"
        )
    no_grad_fn = getattr(jt, "no_grad", None)
    with (no_grad_fn() if callable(no_grad_fn) else nullcontext()):
        permute_fn = getattr(packed, "permute", None)
        if callable(permute_fn):
            unpacked = permute_fn(1, 2, 0, 3)
        else:
            unpacked = jt.permute(packed, (1, 2, 0, 3))
        unpacked = unpacked.reshape((n_blocks * 16, k_blocks * 16))
        if n_blocks * 16 != out_features or k_blocks * 16 != in_features:
            unpacked = unpacked[:out_features, :in_features]
        contiguous_fn = getattr(unpacked, "contiguous", None)
        if callable(contiguous_fn):
            unpacked = contiguous_fn()
        stop_grad_fn = getattr(unpacked, "stop_grad", None)
        if callable(stop_grad_fn):
            unpacked = stop_grad_fn()
        sync_fn = getattr(unpacked, "sync", None)
        if callable(sync_fn):
            sync_fn(True)
    return unpacked


_ACL_MOE_SCALE_SUFFIXES = (
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
    "w13_weight_scale",
    "w2_weight_scale",
)


def _is_acl_packed_module(mod) -> bool:
    return (
        getattr(mod, "_acl_unquant_w_nz", None) is not None
        or getattr(mod, "_acl_unquant_bf16_w_nd", None) is not None
        or getattr(mod, "_acl_unquant_i8_w_nz", None) is not None
        or getattr(mod, "_acl_lm_w_nz", None) is not None
        or getattr(mod, "_acl_fp8_mode", None) is not None
        or bool(getattr(mod, "_acl_moe_packed", False))
    )


def _child_modules_mapping(mod):
    mod_vars = getattr(mod, "__dict__", None)
    if isinstance(mod_vars, dict):
        children = mod_vars.get("_modules")
        if isinstance(children, Mapping):
            return children
    return None


def _is_structured_module(model) -> bool:
    return (
        callable(getattr(model, "_iter_named_modules", None))
        or _child_modules_mapping(model) is not None
    )


def _iter_all_named_modules(model, *, recurse: bool = True):
    """Yield ``(prefix, module)`` including sibling aliases while guarding cycles.

    Matches ``torch.nn.Module.state_dict()`` and ``jittor.Module.state_dict()``
    traversal semantics without invoking ``model.named_modules()`` on standard
    PyTorch or Jittor modules (avoiding duplicate-module deduplication and extra
    ``named_modules`` walks on CPU/CUDA).
    """
    if not recurse:
        yield "", model
        return

    iter_native = getattr(model, "_iter_named_modules", None)
    if callable(iter_native):
        yield from iter_native(memo=None)
        return

    if _child_modules_mapping(model) is not None:
        todo = [("", model, True)]
        ancestors = set()
        while todo:
            cur_prefix, cur, entering = todo.pop()
            if entering is None:
                ancestors.remove(id(cur))
                continue
            cid = id(cur)
            if cid in ancestors:
                continue
            yield cur_prefix, cur
            children = _child_modules_mapping(cur)
            if children:
                dot = f"{cur_prefix}." if cur_prefix else ""
                ancestors.add(cid)
                todo.append(("", cur, None))
                for key, child in reversed(list(children.items())):
                    if child is not None:
                        todo.append((f"{dot}{key}", child, True))
        return

    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return
    try:
        params = inspect.signature(named_modules).parameters
        accepts_remove_dup = "remove_duplicate" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_remove_dup = False
    if accepts_remove_dup:
        yield from named_modules(remove_duplicate=False)
    else:
        yield from named_modules()


def _maybe_detach(tensor, keep_vars: bool):
    if keep_vars or tensor is None:
        return tensor
    detach_fn = getattr(tensor, "detach", None)
    if callable(detach_fn):
        return detach_fn()
    stop_grad_fn = getattr(tensor, "stop_grad", None)
    if callable(stop_grad_fn):
        return stop_grad_fn()
    return tensor


def _safe_tensor_version(tensor):
    """Read ``tensor._version`` without failing on PyTorch inference-mode tensors."""
    if tensor is None:
        return None
    try:
        return getattr(tensor, "_version", None)
    except RuntimeError:
        return None


def _storage_root(tensor):
    """Walk Jittor/PyTorch physical storage-view chains to the owning root tensor."""
    cur = tensor
    seen = set()
    while cur is not None:
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        phys_fn = getattr(cur, "_storage_view_is_physical", None)
        if callable(phys_fn):
            try:
                if not bool(phys_fn()):
                    break
            except Exception:
                break
        base = None
        for attr in ("_storage_view_base_object", "_view_base_object"):
            base_fn = getattr(cur, attr, None)
            if callable(base_fn):
                try:
                    base = base_fn()
                except Exception:
                    base = None
                if base is not None:
                    break
        if base is None:
            base = getattr(cur, "_base", None)
        if base is None or base is cur:
            break
        cur = base
    return cur


_DTYPE_ITEMSIZE_MAP = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2": 1,
    "float8_e5m2fnuz": 1,
    "float16": 2,
    "half": 2,
    "bfloat16": 2,
    "int16": 2,
    "short": 2,
    "uint16": 2,
    "float32": 4,
    "float": 4,
    "int32": 4,
    "int": 4,
    "uint32": 4,
    "float64": 8,
    "double": 8,
    "int64": 8,
    "long": 8,
    "uint64": 8,
    "complex64": 8,
    "complex128": 16,
}


def _dtype_element_size(tensor=None, dtype_str: str = ""):
    """Return byte size per element for ``tensor`` or ``dtype_str``, or None."""
    if tensor is not None:
        es_fn = getattr(tensor, "element_size", None)
        if callable(es_fn):
            try:
                es = int(es_fn())
                if es > 0:
                    return es
            except Exception:
                pass
        if not dtype_str:
            dtype_str = str(getattr(tensor, "dtype", ""))
    norm = str(dtype_str).removeprefix("torch.").strip().lower()
    return _DTYPE_ITEMSIZE_MAP.get(norm)


def _is_contiguous_stride(shape, stride) -> bool:
    if shape is None or stride is None or len(shape) != len(stride):
        return False
    if len(shape) == 0:
        return True
    expected = 1
    for dim, st in zip(reversed(shape), reversed(stride)):
        if dim != 1 and st != expected:
            return False
        expected *= dim
    return True


def _layout_span_bytes(off, shape, stride, elem_size):
    """Return ``(start_byte, end_byte_excl, is_contiguous)`` or ``None`` if unsupported."""
    if (off is None or shape is None or stride is None
            or len(shape) != len(stride)
            or not isinstance(elem_size, int) or elem_size <= 0):
        return None
    start_elem = int(off)
    if start_elem < 0:
        return None
    if len(shape) == 0:
        start_byte = start_elem * elem_size
        return start_byte, start_byte + elem_size, True
    max_delta = 0
    for dim, st in zip(shape, stride):
        dim_i = int(dim)
        st_i = int(st)
        if dim_i <= 0 or st_i < 0:
            return None
        if dim_i > 1:
            max_delta += (dim_i - 1) * st_i
    start_byte = start_elem * elem_size
    end_byte = (start_elem + max_delta + 1) * elem_size
    return start_byte, end_byte, _is_contiguous_stride(shape, stride)


def _realign_contiguous_tensor(tensor, pad_elems: int):
    """Re-home contiguous ``tensor`` at ``storage_offset == pad_elems`` out-of-place.

    Preserves cross-dtype alignment (e.g. a BF16 weight unpacked from offset 1
    covering a 4-byte-aligned FP32 scalar at byte 16) without in-place ops so
    it works both inside and outside ``torch.inference_mode()``.
    """
    if pad_elems <= 0:
        return tensor
    torch_mod = sys.modules.get("torch")
    cat_fn = getattr(torch_mod, "cat", None) if torch_mod is not None else None
    zeros_fn = getattr(torch_mod, "zeros", None) if torch_mod is not None else None
    if callable(cat_fn) and callable(zeros_fn):
        try:
            flat = _maybe_detach(tensor, False).contiguous().reshape(-1)
            pad = zeros_fn((pad_elems,), dtype=flat.dtype, device=flat.device)
            buf = cat_fn([pad, flat], dim=0)
            shape_t = tuple(int(d) for d in tensor.shape)
            if len(shape_t) == 0:
                return buf[pad_elems:][0]
            return buf[pad_elems:].view(*shape_t)
        except Exception:
            pass
    return None


def _flat_uint8_view(tensor, uint8_dt, *, allow_copy: bool = False):
    """Return a 1-D ``uint8`` view of ``tensor``'s raw element bytes.

    Normalizes contiguous tensors whose size-1 dimensions carry non-unit
    strides (e.g. ``w[:1, 0]`` with shape ``(1,)`` and stride ``(32,)``) to
    1-D unit stride via ``as_strided`` before ``view(torch.uint8)`` so PyTorch's
    last-dim stride-1 invariant always holds.
    """
    t = tensor
    if allow_copy:
        contig_fn = getattr(t, "contiguous", None)
        if callable(contig_fn):
            t = contig_fn()
    n = _tensor_numel(t)
    if n == 0:
        reshape_fn = getattr(t, "reshape", None)
        if callable(reshape_fn):
            return reshape_fn(0).view(uint8_dt)
        view_fn = getattr(t, "view", None)
        return view_fn(0).view(uint8_dt) if callable(view_fn) else None

    is_contig_fn = getattr(t, "is_contiguous", None)
    is_contig = bool(is_contig_fn()) if callable(is_contig_fn) else False
    as_strided_fn = getattr(t, "as_strided", None)
    off_fn = getattr(t, "storage_offset", None)
    if is_contig and callable(as_strided_fn) and callable(off_fn):
        try:
            flat = as_strided_fn((n,), (1,), int(off_fn()))
            return flat.view(uint8_dt)
        except Exception:
            pass

    if allow_copy:
        reshape_fn = getattr(t, "reshape", None)
        if callable(reshape_fn):
            return reshape_fn(-1).view(uint8_dt)
    view_fn = getattr(t, "view", None)
    if callable(view_fn):
        return view_fn(-1).view(uint8_dt)
    return None


def _as_strided_byte_view(
    parent,
    p_start_byte: int,
    p_elem_size: int,
    c_start_byte: int,
    c_shape,
    c_stride,
    c_dtype_str: str,
    c_dtype_obj,
    c_elem_size: int,
):
    """Construct a zero-copy view of ``parent`` (same-dtype, 0-D scalar, or cross-dtype)."""
    rel_bytes = int(c_start_byte) - int(p_start_byte)
    if rel_bytes < 0 or p_elem_size <= 0 or c_elem_size <= 0:
        return None
    c_shape_t = tuple(int(d) for d in c_shape)
    c_stride_t = tuple(int(s) for s in c_stride)
    p_dtype_str = str(getattr(parent, "dtype", "")).removeprefix("torch.")
    c_dtype_norm = str(c_dtype_str).removeprefix("torch.")

    # Same-dtype path (including 0-D scalars, reshapes, subtensors, and strided views).
    if p_dtype_str == c_dtype_norm:
        if rel_bytes % c_elem_size != 0:
            return None
        rel_off = rel_bytes // c_elem_size
        p_shape_t = tuple(int(d) for d in getattr(parent, "shape", ()))
        p_str_fn = getattr(parent, "stride", None)
        p_stride_t = (
            tuple(int(s) for s in p_str_fn()) if callable(p_str_fn) else None
        )
        if rel_off == 0 and p_shape_t == c_shape_t and (
            p_stride_t is None or p_stride_t == c_stride_t
        ):
            return parent

        c_numel = 1
        for dim in c_shape_t:
            c_numel *= dim
        p_numel = _tensor_numel(parent)
        c_contig = _is_contiguous_stride(c_shape_t, c_stride_t)
        if rel_off == 0 and c_contig and p_numel == c_numel and len(c_shape_t) > 0:
            view_fn = getattr(parent, "view", None)
            if callable(view_fn):
                try:
                    return view_fn(*c_shape_t)
                except Exception:
                    pass

        as_strided_fn = getattr(parent, "as_strided", None)
        if callable(as_strided_fn):
            p_off_fn = getattr(parent, "storage_offset", None)
            try:
                actual_p_off = int(p_off_fn()) if callable(p_off_fn) else 0
                return as_strided_fn(c_shape_t, c_stride_t, actual_p_off + rel_off)
            except Exception:
                pass

        if c_contig and rel_off + c_numel <= p_numel:
            view_fn = getattr(parent, "view", None)
            if callable(view_fn):
                try:
                    flat = view_fn(-1)
                    if len(c_shape_t) == 0:
                        return flat[rel_off]
                    return flat[rel_off:rel_off + c_numel].view(*c_shape_t)
                except Exception:
                    pass
        return None

    # Cross-dtype path: reinterpret contiguous parent bytes via uint8 zero-copy view.
    torch_mod = sys.modules.get("torch")
    uint8_dt = getattr(torch_mod, "uint8", None) if torch_mod is not None else None
    target_dt = c_dtype_obj
    if target_dt is None and torch_mod is not None and c_dtype_norm:
        target_dt = getattr(torch_mod, c_dtype_norm, None)
    if uint8_dt is None or target_dt is None:
        return None
    try:
        flat_u8 = _flat_uint8_view(parent, uint8_dt, allow_copy=False)
        if flat_u8 is None or getattr(flat_u8, "dtype", None) != uint8_dt:
            return None
        avail_bytes = int(_tensor_numel(flat_u8)) - rel_bytes
        aligned_bytes = (avail_bytes // c_elem_size) * c_elem_size
        if aligned_bytes < c_elem_size:
            return None
        sub_u8 = flat_u8[rel_bytes:rel_bytes + aligned_bytes]
        reinterp = sub_u8 if target_dt == uint8_dt else sub_u8.view(target_dt)
        if getattr(reinterp, "dtype", None) != target_dt:
            return None
        as_strided_fn = getattr(reinterp, "as_strided", None)
        if callable(as_strided_fn):
            r_off_fn = getattr(reinterp, "storage_offset", None)
            r_off = int(r_off_fn()) if callable(r_off_fn) else 0
            return as_strided_fn(c_shape_t, c_stride_t, r_off)
        c_numel = 1
        for dim in c_shape_t:
            c_numel *= dim
        if _is_contiguous_stride(c_shape_t, c_stride_t) and c_numel <= _tensor_numel(reinterp):
            if len(c_shape_t) == 0:
                return reinterp[0]
            return reinterp[:c_numel].view(*c_shape_t)
    except Exception:
        return None
    return None


def _jittor_storage_id(tensor):
    """Return Jittor Core's monotonic 64-bit physical storage identity, or None."""
    fn = getattr(tensor, "_saved_storage_version", None)
    if not callable(fn):
        return None
    try:
        info = fn()
    except Exception:
        return None
    if isinstance(info, (tuple, list)) and len(info) >= 2:
        try:
            sid = int(info[1])
            if sid > 0:
                return sid
        except Exception:
            pass
    return None


def _fallback_storage_desc(tensor):
    """Return ``(device_str, storage_data_ptr, nbytes, cdata)`` for fallback storage matching."""
    dev_s = str(getattr(tensor, "device", ""))
    untyped_fn = getattr(tensor, "untyped_storage", None)
    if callable(untyped_fn):
        try:
            st = untyped_fn()
            sptr_fn = getattr(st, "data_ptr", None)
            sptr = int(sptr_fn()) if callable(sptr_fn) else 0
            nbytes_fn = getattr(st, "nbytes", None)
            nbytes = int(nbytes_fn()) if callable(nbytes_fn) else None
            cdata = getattr(st, "_cdata", None)
            cdata = cdata if (isinstance(cdata, int) and cdata > 0) else None
            if sptr > 0 or cdata is not None:
                return (dev_s, sptr if sptr > 0 else None, nbytes, cdata)
        except Exception:
            pass
    ptr_fn = getattr(tensor, "data_ptr", None)
    if callable(ptr_fn):
        try:
            p = int(ptr_fn())
            if p > 0:
                off_fn = getattr(tensor, "storage_offset", None)
                es_fn = getattr(tensor, "element_size", None)
                if callable(off_fn):
                    off = int(off_fn())
                    if off == 0:
                        return (dev_s, p, None, None)
                    if callable(es_fn):
                        return (dev_s, p - off * int(es_fn()), None, None)
                else:
                    return (dev_s, p, None, None)
        except Exception:
            pass
    return None


def _tensors_bit_equal(a, b) -> bool:
    """Return True iff ``a`` and ``b`` have identical shape, dtype, device, and element bits."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    shape_a = tuple(int(d) for d in getattr(a, "shape", ()))
    shape_b = tuple(int(d) for d in getattr(b, "shape", ()))
    if shape_a != shape_b:
        return False
    dt_a = str(getattr(a, "dtype", "")).removeprefix("torch.")
    dt_b = str(getattr(b, "dtype", "")).removeprefix("torch.")
    if dt_a != dt_b:
        return False
    if str(getattr(a, "device", "")) != str(getattr(b, "device", "")):
        return False
    if _tensor_numel(a) == 0:
        return True

    torch_mod = sys.modules.get("torch")
    uint8_dt = getattr(torch_mod, "uint8", None) if torch_mod is not None else None
    eq_fn = getattr(torch_mod, "equal", None) if torch_mod is not None else None
    if uint8_dt is not None and callable(eq_fn):
        try:
            a_det = _maybe_detach(a, False)
            b_det = _maybe_detach(b, False)
            a_u8 = _flat_uint8_view(a_det, uint8_dt, allow_copy=True)
            b_u8 = _flat_uint8_view(b_det, uint8_dt, allow_copy=True)
            if (a_u8 is not None and b_u8 is not None
                    and getattr(a_u8, "dtype", None) == uint8_dt
                    and getattr(b_u8, "dtype", None) == uint8_dt):
                return bool(eq_fn(a_u8, b_u8))
        except Exception:
            pass

    np_a_fn = getattr(a, "numpy", None)
    np_b_fn = getattr(b, "numpy", None)
    if callable(np_a_fn) and callable(np_b_fn):
        try:
            import numpy as np
            arr_a = np.ascontiguousarray(np_a_fn())
            arr_b = np.ascontiguousarray(np_b_fn())
            if arr_a.shape != arr_b.shape or arr_a.dtype != arr_b.dtype:
                return False
            return bool(np.array_equal(arr_a.view(np.uint8), arr_b.view(np.uint8)))
        except Exception:
            pass
    return False


def _tensor_storage_keys_and_layout(tensor):
    """Extract live storage-identity keys and ``(off, shape, stride, dt, dtype_obj, elem_size)``."""
    keys = []
    if tensor is None or _tensor_numel(tensor) == 0:
        return keys, None
    root = _storage_root(tensor)
    keys.append(("root", id(root)))
    jt_sid = _jittor_storage_id(tensor)
    if jt_sid is not None:
        keys.append(("jt_sid", jt_sid))
    untyped_fn = getattr(tensor, "untyped_storage", None)
    if callable(untyped_fn):
        try:
            st = untyped_fn()
            cdata = getattr(st, "_cdata", None)
            if isinstance(cdata, int) and cdata > 0:
                keys.append(("cdata", cdata))
            sptr_fn = getattr(st, "data_ptr", None)
            if callable(sptr_fn):
                sptr = int(sptr_fn())
                if sptr > 0:
                    keys.append(("live_dev_ptr", str(getattr(tensor, "device", "")), sptr))
        except Exception:
            pass
    desc = _fallback_storage_desc(tensor)
    if desc is not None:
        keys.append(("live_storage", *desc))
    shape = tuple(int(d) for d in getattr(tensor, "shape", ()))
    dtype_obj = getattr(tensor, "dtype", None)
    dt = str(dtype_obj if dtype_obj is not None else "").removeprefix("torch.")
    elem_size = _dtype_element_size(tensor, dt)
    off_fn = getattr(tensor, "storage_offset", None)
    str_fn = getattr(tensor, "stride", None)
    if callable(off_fn) and callable(str_fn):
        try:
            layout = (int(off_fn()), shape, tuple(int(s) for s in str_fn()), dt, dtype_obj, elem_size)
        except Exception:
            layout = (None, shape, None, dt, dtype_obj, elem_size)
    else:
        layout = (None, shape, None, dt, dtype_obj, elem_size)
    return keys, layout


def _live_source_if_same_storage(mod, ref_attr: str, expected_desc):
    ref = getattr(mod, ref_attr, None)
    if not callable(ref):
        return None
    src = ref()
    if src is None or _tensor_numel(src) == 0:
        return None
    if expected_desc is not None:
        cur_desc = _fallback_storage_desc(src)
        if cur_desc is not None and cur_desc != expected_desc:
            return None
    return src


def _check_acl_module_saveable(mod, mod_prefix: str, key_prefix: str, raw_state=None) -> None:
    """Fail closed for lossy or released ACL repacking."""
    w_key = f"{key_prefix}weight"
    if raw_state is not None:
        has_live_weight = w_key in raw_state and _tensor_numel(raw_state[w_key]) > 0
    else:
        has_live_weight = _tensor_numel(getattr(mod, "weight", None)) > 0

    if bool(getattr(mod, "_acl_moe_packed", False)):
        missing_moe = []
        for attr in ("w13_weight", "w2_weight"):
            m_key = f"{key_prefix}{attr}"
            if raw_state is not None:
                ok = m_key in raw_state and _tensor_numel(raw_state[m_key]) > 0
            else:
                ok = _tensor_numel(getattr(mod, attr, None)) > 0
            if not ok:
                missing_moe.append(m_key)
        for scale_suffix in _ACL_MOE_SCALE_SUFFIXES:
            s_key = f"{key_prefix}{scale_suffix}"
            if raw_state is not None:
                if s_key in raw_state and _tensor_numel(raw_state[s_key]) == 0:
                    missing_moe.append(s_key)
            else:
                s_val = getattr(mod, scale_suffix, None)
                if s_val is not None and _tensor_numel(s_val) == 0:
                    missing_moe.append(s_key)
        if missing_moe:
            raise RuntimeError(
                f"Cannot save sharded_state for ACL-packed MoE module "
                f"{mod_prefix or '<root>'!r}: raw tensors {tuple(missing_moe)} "
                f"were released after packing (set "
                f"JITTOR_ACL_MOE_KEEP_RAW_WEIGHTS=1 before loading to "
                f"retain raw expert weights)."
            )

    if not has_live_weight:
        if getattr(mod, "_acl_unquant_i8_w_nz", None) is not None:
            raise RuntimeError(
                f"Cannot save sharded_state for {w_key!r}: ACL INT8 "
                f"linear repacking is lossy and the original weight was "
                f"released."
            )
        fp8_mode = getattr(mod, "_acl_fp8_mode", None)
        if fp8_mode is not None:
            raise RuntimeError(
                f"Cannot save sharded_state for {w_key!r}: ACL FP8 "
                f"linear repacking ({fp8_mode}) released the original "
                f"weight and scale tensors."
            )
        if getattr(mod, "_acl_source_frozen_borrowed", False):
            raise RuntimeError(
                f"Cannot save sharded_state for {w_key!r}: borrowed/non-resizable "
                f"source weight was packed while gc.freeze() hid potential "
                f"owning storages from peer discovery. Pack weights before "
                f"gc.freeze(), unfreeze GC before packing, or pack the owning "
                f"weight first."
            )


def _validate_acl_sharded_save(model) -> bool:
    """Return True if ``model`` has ACL-packed modules; raise if non-saveable."""
    has_packed = False
    structured = _is_structured_module(model)
    fallback_state = None
    for mod_prefix, mod in _iter_all_named_modules(model):
        if not _is_acl_packed_module(mod):
            continue
        has_packed = True
        key_prefix = f"{mod_prefix}." if mod_prefix else ""
        if not structured and fallback_state is None:
            state_dict_fn = getattr(model, "state_dict", None)
            fallback_state = state_dict_fn() if callable(state_dict_fn) else {}
        _check_acl_module_saveable(mod, mod_prefix, key_prefix, raw_state=fallback_state)
    return has_packed


def _has_acl_packed_modules(model) -> bool:
    for _, mod in _iter_all_named_modules(model):
        if _is_acl_packed_module(mod):
            return True
    return False


def _packed_storage_keys_and_layout(mod, packed_obj, shape_nk):
    """Extract ABA-safe storage-identity keys and ``(off, shape, stride, dt, dtype_obj, elem_size)``."""
    keys = []
    sgid = getattr(mod, "_acl_weight_storage_group", None)
    if sgid is not None:
        keys.append(("sg", sgid))
    agid = getattr(mod, "_acl_weight_alias_group", None)
    if agid is not None:
        keys.append(("ag", agid))

    raw_jt_sid = getattr(mod, "_acl_source_jt_sid", None)
    jt_sid = getattr(raw_jt_sid, "sid", raw_jt_sid)
    storage_tok = getattr(mod, "_acl_source_storage_token", None)
    if isinstance(jt_sid, int) and not isinstance(jt_sid, bool) and jt_sid > 0:
        # Tier 1: Jittor Core monotonic 64-bit storage identity (ABA-free).
        keys.append(("jt_sid", jt_sid))
    elif storage_tok is not None:
        # Tier 2: PyTorch weak StorageImpl tokens (ABA-free).
        # For both the module's own StorageImpl and any live peer StorageImpl
        # discovered for a borrowed DLPack/NumPy view: ``("cdata", cdata)``
        # stays valid whenever ``is_alive()`` is True (including after
        # share_memory_()/resize_() moves), while ``("live_dev_ptr", dev_s, ptr)``
        # is emitted ONLY while ``live_data_ptr()`` confirms the allocation has
        # not moved (preventing recycled-address ABA).
        peer_toks = getattr(mod, "_acl_source_peer_tokens", ()) or ()
        for tok in (storage_tok, *peer_toks):
            if tok is None:
                continue
            t_gid = getattr(tok, "storage_group_id", None)
            if t_gid is not None:
                keys.append(("sg", t_gid))
            if callable(getattr(tok, "is_alive", None)) and tok.is_alive():
                cdata = getattr(tok, "cdata", None)
                if isinstance(cdata, int) and cdata > 0:
                    keys.append(("cdata", cdata))
                live_ptr_fn = getattr(tok, "live_data_ptr", None)
                sptr = int(live_ptr_fn()) if callable(live_ptr_fn) else getattr(tok, "sptr", 0)
                dev_s = getattr(tok, "dev_s", "")
                if isinstance(sptr, int) and sptr > 0:
                    keys.append(("live_dev_ptr", dev_s, sptr))
    else:
        # Tier 3: Weak-token-free fallback using ONLY still-alive source/root
        # weakrefs validated against the original storage descriptor (never
        # raw pointer matching after the source object has been freed).
        desc = getattr(mod, "_acl_source_storage_desc", None)
        src_w = _live_source_if_same_storage(mod, "_acl_source_weight_ref", desc)
        if src_w is not None:
            w_keys, _ = _tensor_storage_keys_and_layout(src_w)
            keys.extend(w_keys)
        src_root = _live_source_if_same_storage(mod, "_acl_source_root_ref", desc)
        if src_root is not None:
            r_keys, _ = _tensor_storage_keys_and_layout(src_root)
            keys.extend(r_keys)

    dtype_obj = getattr(packed_obj, "dtype", None)
    vsig = getattr(mod, "_acl_source_view_sig", None)
    if isinstance(vsig, tuple) and len(vsig) >= 4:
        dt = str(vsig[3]).removeprefix("torch.")
        elem_size = _dtype_element_size(packed_obj, dt)
        layout = (vsig[0], vsig[1], vsig[2], dt, dtype_obj, elem_size)
    elif isinstance(vsig, tuple) and len(vsig) in (2, 3):
        dt = str(vsig[1]).removeprefix("torch.")
        elem_size = _dtype_element_size(packed_obj, dt)
        layout = (None, vsig[0], None, dt, dtype_obj, elem_size)
    else:
        dt = str(dtype_obj if dtype_obj is not None else "").removeprefix("torch.")
        elem_size = _dtype_element_size(packed_obj, dt)
        layout = (None, tuple(shape_nk), None, dt, dtype_obj, elem_size)
    return keys, layout


def _populate_acl_sharded_state_dict(
    model,
    raw_state,
    *,
    prefix: str = "",
    keep_vars: bool = False,
    recurse: bool = True,
):
    """Populate ``raw_state`` in-place with restored ACL FRACTAL_NZ / BF16_ND weights.

    Preserves caller-supplied ``destination`` identity (overwriting stale
    pre-filled keys just like native ``state_dict``), ``prefix``, ``keep_vars``,
    ``recurse``, and general storage-aliasing relationships (identical,
    cross-format FRACTAL_NZ/BF16_ND, distinct wrappers, reshaped views,
    strided views, live parent, and live child) so upstream
    ``ShardedStateLoader._filter_subtensors`` emits reload-compatible shards.
    """
    structured = _is_structured_module(model)
    pending = []
    for mod_prefix, mod in _iter_all_named_modules(model, recurse=recurse):
        if not _is_acl_packed_module(mod):
            continue
        key_prefix = f"{prefix}{mod_prefix}." if mod_prefix else prefix
        w_key = f"{key_prefix}weight"
        _check_acl_module_saveable(
            mod,
            mod_prefix,
            key_prefix,
            raw_state=None if structured else raw_state,
        )

        if structured:
            has_live_weight = _tensor_numel(getattr(mod, "weight", None)) > 0
        else:
            has_live_weight = w_key in raw_state and _tensor_numel(raw_state[w_key]) > 0
        if has_live_weight:
            continue

        w_nz = getattr(mod, "_acl_unquant_w_nz", None)
        w_nd = getattr(mod, "_acl_unquant_bf16_w_nd", None)
        lm_nz = getattr(mod, "_acl_lm_w_nz", None)
        if w_nz is not None:
            n = getattr(mod, "_acl_unquant_n", None)
            k = getattr(mod, "_acl_unquant_k", None)
            pending.append((mod, key_prefix, w_key, "nz", w_nz, (n, k)))
        elif w_nd is not None:
            shape = getattr(w_nd, "shape", None)
            if shape is None or len(shape) != 2 or _tensor_numel(w_nd) == 0:
                raise ValueError(
                    f"Invalid ACL BF16 ND linear weight for {w_key!r}: "
                    f"shape={shape!r}"
                )
            pending.append((
                mod, key_prefix, w_key, "nd", w_nd, (int(shape[0]), int(shape[1]))
            ))
        elif lm_nz is not None:
            n = getattr(mod, "_acl_lm_n", None)
            k = getattr(mod, "_acl_lm_k", None)
            pending.append((mod, key_prefix, w_key, "nz", lm_nz, (n, k)))

    if not pending:
        return raw_state

    pending_keys = {item[2] for item in pending}
    nodes = []
    # Nodes 0 .. len(pending)-1: pending packed entries
    for mod, key_prefix, w_key, kind, packed_obj, shape_nk in pending:
        skeys, layout = _packed_storage_keys_and_layout(mod, packed_obj, shape_nk)
        nodes.append({
            "is_live": False,
            "mod": mod,
            "key_prefix": key_prefix,
            "key": w_key,
            "kind": kind,
            "packed_obj": packed_obj,
            "shape_nk": shape_nk,
            "skeys": skeys,
            "layout": layout,
            "span": _layout_span_bytes(layout[0], layout[1], layout[2], layout[5]) if layout else None,
        })
    # Remaining nodes: live entries already in raw_state (excluding keys about to be overwritten)
    for lkey, lval in list(raw_state.items()):
        if lkey in pending_keys:
            continue
        lkeys, layout = _tensor_storage_keys_and_layout(lval)
        if not lkeys or layout is None:
            continue
        nodes.append({
            "is_live": True,
            "mod": None,
            "key_prefix": "",
            "key": lkey,
            "kind": "live",
            "packed_obj": lval,
            "shape_nk": layout[1],
            "skeys": lkeys,
            "layout": layout,
            "span": _layout_span_bytes(layout[0], layout[1], layout[2], layout[5]),
        })

    # Union-Find across all shared storage identity keys
    uf_parent = list(range(len(nodes)))

    def _uf_find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    def _uf_union(a: int, b: int) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            uf_parent[rb] = ra

    key_owner = {}
    for idx, node in enumerate(nodes):
        for sk in node["skeys"]:
            prev = key_owner.get(sk)
            if prev is None:
                key_owner[sk] = idx
            else:
                _uf_union(prev, idx)

    # Group strictly by storage equivalence class (byte-space spans support
    # 0-D scalar buffers and cross-dtype views just like _filter_subtensors).
    components = {}
    for idx in range(len(nodes)):
        components.setdefault(_uf_find(idx), []).append(idx)

    materialized = {}
    unpacked_cache = {}

    def _materialize_node(idx: int):
        if idx in materialized:
            return materialized[idx]
        node = nodes[idx]
        if node["is_live"]:
            tensor = node["packed_obj"]
        elif node["kind"] == "nz":
            shape_nk = node["shape_nk"]
            cache_key = ("nz", id(node["packed_obj"]), shape_nk[0], shape_nk[1])
            if cache_key not in unpacked_cache:
                unpacked_cache[cache_key] = _unpack_acl_fractal_nz(
                    node["packed_obj"], shape_nk[0], shape_nk[1]
                )
            tensor = unpacked_cache[cache_key]
        else:
            cache_key = ("nd", id(node["packed_obj"]), keep_vars)
            if cache_key not in unpacked_cache:
                unpacked_cache[cache_key] = _maybe_detach(node["packed_obj"], keep_vars)
            tensor = unpacked_cache[cache_key]
        materialized[idx] = tensor
        return tensor

    # Within each storage component, re-anchor covered tensors (exact, 0-D
    # scalar, reshaped, subtensor, strided, or cross-dtype byte views) onto the
    # highest-ranked contiguous covering anchor whose slice is bit-identical to
    # the node's own materialized tensor.
    no_grad_fn = getattr(jt, "no_grad", None)
    resolved_tensors = {}
    for member_idxs in components.values():
        if len(member_idxs) < 2:
            continue
        # Only rewrite components that actually contain at least one packed node.
        if not any(not nodes[i]["is_live"] for i in member_idxs):
            continue

        # 1) Byte-span-aware covering anchors (handles exact, 0-D scalar,
        #    reshaped, subtensor, strided, cross-dtype, live-parent, and
        #    live-child views uniformly).
        contiguous_anchors = [
            i for i in member_idxs
            if nodes[i]["span"] is not None and nodes[i]["span"][2]
        ]

        # Pre-align any packed contiguous anchor whose unpacked storage_offset
        # (typically 0) would misalign a covered cross-dtype child view (e.g. a
        # BF16 weight unpacked from offset 1 covering an FP32 scalar at byte 16).
        for p_idx in contiguous_anchors:
            p_node = nodes[p_idx]
            if p_node["is_live"]:
                continue
            a_p, b_p, _ = p_node["span"]
            p_es = p_node["layout"][5]
            if not isinstance(p_es, int) or p_es <= 0:
                continue
            anchor_t = _materialize_node(p_idx)
            p_off_fn = getattr(anchor_t, "storage_offset", None)
            try:
                actual_p_byte = (int(p_off_fn()) if callable(p_off_fn) else 0) * p_es
            except Exception:
                actual_p_byte = 0
            needed_align = p_es
            needs_realign = False
            for c_idx in member_idxs:
                if c_idx == p_idx:
                    continue
                c_span = nodes[c_idx]["span"]
                if c_span is None:
                    continue
                a_c, b_c, _ = c_span
                if not (a_p <= a_c and b_c <= b_p):
                    continue
                c_es = nodes[c_idx]["layout"][5]
                if not isinstance(c_es, int) or c_es <= 1:
                    continue
                needed_align = math.lcm(needed_align, c_es)
                if (actual_p_byte + (a_c - a_p)) % c_es != 0:
                    needs_realign = True
            if needs_realign:
                pad_bytes = a_p % needed_align
                if pad_bytes > 0 and pad_bytes % p_es == 0:
                    ctx = no_grad_fn() if callable(no_grad_fn) else nullcontext()
                    with ctx:
                        realigned = _realign_contiguous_tensor(anchor_t, pad_bytes // p_es)
                    if realigned is not None:
                        materialized[p_idx] = realigned

        for idx in member_idxs:
            node = nodes[idx]
            span = node["span"]
            if span is None:
                continue
            a_i, b_i, contig_i = span
            candidates = []
            for p_idx in contiguous_anchors:
                p_span = nodes[p_idx]["span"]
                a_p, b_p, _ = p_span
                if a_p <= a_i and b_i <= b_p:
                    # Prefer strictly larger byte span; among equal spans
                    # prefer live > BF16_ND > FRACTAL_NZ, then smallest key.
                    p_node = nodes[p_idx]
                    sort_key = (
                        -(b_p - a_p),
                        0 if p_node["is_live"] else 1,
                        0 if p_node["kind"] == "nd" else 1,
                        p_node["key"],
                    )
                    candidates.append((sort_key, p_idx))
            if not candidates:
                continue
            candidates.sort(key=lambda item: item[0])
            own_t = _materialize_node(idx)
            _, c_shape, c_stride, c_dt, c_dt_obj, c_es = node["layout"]
            for _, p_idx in candidates:
                if p_idx == idx:
                    resolved_tensors[idx] = own_t
                    break
                if node["is_live"] and nodes[p_idx]["is_live"]:
                    resolved_tensors[idx] = own_t
                    break
                anchor_t = _materialize_node(p_idx)
                p_start_byte = nodes[p_idx]["span"][0]
                p_es = nodes[p_idx]["layout"][5]
                ctx = no_grad_fn() if callable(no_grad_fn) else nullcontext()
                with ctx:
                    view_t = _as_strided_byte_view(
                        anchor_t,
                        p_start_byte,
                        p_es,
                        a_i,
                        c_shape,
                        c_stride,
                        c_dt,
                        c_dt_obj,
                        c_es,
                    )
                if view_t is not None and _tensors_bit_equal(view_t, own_t):
                    resolved_tensors[idx] = view_t
                    break
            if idx not in resolved_tensors and not contig_i:
                resolved_tensors[idx] = own_t

        # 2) Fallback for test/mock tensors without offset/stride metadata:
        #    share one materialized tensor per exact (shape, dtype) when bit-equal.
        no_span_by_shape = {}
        for idx in member_idxs:
            if idx in resolved_tensors or nodes[idx]["span"] is not None:
                continue
            shape_t = tuple(nodes[idx]["shape_nk"])
            dt_t = nodes[idx]["layout"][3] if nodes[idx]["layout"] is not None else ""
            no_span_by_shape.setdefault((shape_t, dt_t), []).append(idx)
        for group_idxs in no_span_by_shape.values():
            if len(group_idxs) < 2:
                continue
            ordered = sorted(
                group_idxs,
                key=lambda i: (
                    0 if nodes[i]["is_live"] else (1 if nodes[i]["kind"] == "nd" else 2),
                    nodes[i]["key"],
                ),
            )
            chosen_anchors = []
            for idx in ordered:
                own_t = _materialize_node(idx)
                matched = None
                for a_t in chosen_anchors:
                    if _tensors_bit_equal(a_t, own_t):
                        matched = a_t
                        break
                if matched is not None:
                    resolved_tensors[idx] = matched
                else:
                    chosen_anchors.append(own_t)
                    resolved_tensors[idx] = own_t

    # Write all restored packed weights AND any re-anchored live child views.
    restored_key_prefixes = set()
    for idx, node in enumerate(nodes):
        if not node["is_live"]:
            raw_state[node["key"]] = (
                resolved_tensors[idx]
                if idx in resolved_tensors
                else _materialize_node(idx)
            )
            restored_key_prefixes.add(node["key_prefix"])
        elif idx in resolved_tensors and resolved_tensors[idx] is not node["packed_obj"]:
            raw_state[node["key"]] = resolved_tensors[idx]

    for key_prefix in restored_key_prefixes:
        for attr in _ACL_PACKED_PRIVATE_ATTRS:
            raw_state.pop(f"{key_prefix}{attr}", None)

    return raw_state


def _materialize_acl_sharded_state_dict(model):
    """Build a complete state_dict for ``ShardedStateLoader.save_model``."""
    return _populate_acl_sharded_state_dict(model, dict(model.state_dict()))


def _resolve_state_dict_args(model, args, kwargs):
    """Extract ``(prefix, keep_vars, recurse)`` for both Torch and Jittor signatures."""
    prefix = kwargs.get("prefix", "")
    keep_vars = kwargs.get("keep_vars", False)
    recurse = kwargs.get("recurse", True)
    state_dict_fn = getattr(model, "state_dict", None)
    if args and callable(state_dict_fn):
        try:
            sig = inspect.signature(state_dict_fn)
            bound = sig.bind_partial(*args, **kwargs)
            if "prefix" in bound.arguments and isinstance(bound.arguments["prefix"], str):
                prefix = bound.arguments["prefix"]
            if "keep_vars" in bound.arguments and bound.arguments["keep_vars"] is not None:
                keep_vars = bool(bound.arguments["keep_vars"])
            if "recurse" in bound.arguments and bound.arguments["recurse"] is not None:
                recurse = bool(bound.arguments["recurse"])
            var_pos = next(
                (
                    name for name, p in sig.parameters.items()
                    if p.kind is inspect.Parameter.VAR_POSITIONAL
                ),
                None,
            )
            if var_pos is not None and var_pos in bound.arguments:
                pos = bound.arguments[var_pos]
                if "prefix" not in kwargs and len(pos) >= 2 and isinstance(pos[1], str):
                    prefix = pos[1]
                if "keep_vars" not in kwargs and len(pos) >= 3 and isinstance(pos[2], bool):
                    keep_vars = pos[2]
        except (TypeError, ValueError):
            if "prefix" not in kwargs and len(args) >= 2 and isinstance(args[1], str):
                prefix = args[1]
            if "keep_vars" not in kwargs and len(args) >= 3 and isinstance(args[2], bool):
                keep_vars = args[2]
    return prefix, bool(keep_vars), bool(recurse)


class _StateDictProxy:
    """Expose a materialized state_dict to upstream ``ShardedStateLoader.save_model``."""

    __slots__ = ("_model",)

    def __init__(self, model):
        self._model = model

    def state_dict(self, *args, **kwargs):
        raw_state = self._model.state_dict(*args, **kwargs)
        prefix, keep_vars, recurse = _resolve_state_dict_args(
            self._model, args, kwargs
        )
        return _populate_acl_sharded_state_dict(
            self._model,
            raw_state,
            prefix=prefix,
            keep_vars=keep_vars,
            recurse=recurse,
        )

    def __getattr__(self, name):
        return getattr(self._model, name)


def patch_sharded_state_loader(module):
    """Restore ACL FRACTAL_NZ / BF16_ND packed weights during sharded-state saves.

    On Ascend 910B, ``acl_fp8`` packs linear and untied ``ParallelLMHead``
    weights to FRACTAL_NZ (or contiguous BF16 ND for MC2) after loading and
    deletes ``layer.weight`` to reclaim HBM. Without unpacking on save,
    ``ShardedStateLoader.save_model`` silently writes checkpoints missing all
    repacked linear weights. Non-packed CUDA/CPU models delegate verbatim.
    """
    cls = getattr(module, "ShardedStateLoader", None)
    if cls is None or getattr(cls, _SHARDED_SAVE_MARKER, False):
        return False
    orig_save = getattr(cls, "save_model", None)
    if not callable(orig_save):
        return False
    orig_desc = cls.__dict__.get("save_model")

    def acl_save_model(model, path, pattern=None, max_size=None):
        if not _validate_acl_sharded_save(model):
            return orig_save(model, path, pattern=pattern, max_size=max_size)
        proxy = _StateDictProxy(model)
        return orig_save(proxy, path, pattern=pattern, max_size=max_size)

    wrapped_desc = (
        staticmethod(acl_save_model)
        if isinstance(orig_desc, staticmethod)
        else acl_save_model
    )
    tx = active_transaction()
    if tx is not None:
        def _undo_save_model():
            current = cls.__dict__.get("save_model")
            if current is not wrapped_desc:
                raise TransactionConflict(
                    "transaction owner lost 'save_model' during rollback"
                )
            if orig_desc is None:
                delattr(cls, "save_model")
            else:
                setattr(cls, "save_model", orig_desc)
        tx.record_undo(_undo_save_model)
    setattr(cls, "save_model", wrapped_desc)
    set_attr(cls, _SHARDED_SAVE_MARKER, True)
    return True


PATCHES = {
    "vllm.model_executor.models.utils": patch_stage_missing_layer,
    "vllm.model_executor.model_loader.utils": skip_layerwise_reload_metadata,
    "vllm.model_executor.model_loader.sharded_state_loader": patch_sharded_state_loader,
}
