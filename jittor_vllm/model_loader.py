"""Model-loader boundaries unavailable in eager Jittor execution."""

from collections.abc import Mapping
from contextlib import nullcontext
from functools import wraps
import inspect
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
_LAYERWISE_RELOAD_MARKER = '_jittor_eager_layerwise_reload'
_LAYERWISE_RELOAD_ORIG = '_jittor_eager_layerwise_reload_orig'
_LAYERWISE_RELOAD_MOD_MARKER = '_jittor_eager_layerwise_reload_mod'
_ACL_PACKED_PRIVATE_ATTRS = (
    '_acl_unquant_w_nz',
    '_acl_unquant_bf16_w_nd',
    '_acl_unquant_i8_w_nz',
    '_acl_unquant_i8_w_sc',
    '_acl_lm_w_nz',
)
_ACL_DERIVED_WEIGHT_CACHE_ATTRS = _ACL_PACKED_PRIVATE_ATTRS + (
    '_acl_w_nz',
    '_acl_bf16_w_nd',
    '_acl_aq_scale',
    '_acl_aq_offset',
    '_acl_w13_nz',
    '_acl_w13_sc',
    '_acl_w2_nz',
    '_acl_w2_sc',
    '_acl_conv_w_4d',
    '_acl_gdn_params',
    '_acl_conv_w_kh',
    '_acl_fp8_lut',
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


def _unwrap_replay_model(model):
    if model is not None and type(model).__name__ == "_ReplayModel" and hasattr(model, "_model"):
        return model, object.__getattribute__(model, "_model")
    return None, model


def _invalidate_replay_model(wrapper):
    if wrapper is None:
        return
    drop_all = getattr(wrapper, "_drop_all", None)
    if callable(drop_all):
        drop_all()


def _has_recorded_reload_metadata(raw_model) -> bool:
    lw_mod = sys.modules.get("vllm.model_executor.model_loader.reload.layerwise")
    info_map = getattr(lw_mod, "LAYERWISE_INFO", None)
    modules_fn = getattr(raw_model, "modules", None)
    if info_map is None or not callable(modules_fn):
        return False
    for layer in modules_fn():
        info = info_map.get(layer)
        if info is None:
            continue
        rm = getattr(info, "restore_metadata", None)
        if isinstance(rm, tuple) and len(rm) == 2 and (rm[0] or rm[1]):
            return True
    return False


def _has_repacked_reload_weights(raw_model) -> bool:
    modules_fn = getattr(raw_model, "modules", None)
    if not callable(modules_fn):
        return False
    for layer in modules_fn():
        if any(getattr(layer, attr, None) is not None for attr in _ACL_DERIVED_WEIGHT_CACHE_ATTRS):
            return True
        if getattr(layer, "_acl_fp8_mode", None) or getattr(layer, "_acl_moe_packed", False):
            return True
    return False


def _wrap_initialize_layerwise_reload(orig_fn):
    @wraps(orig_fn)
    def initialize_layerwise_reload(model):
        wrapper, raw_model = _unwrap_replay_model(model)
        if _has_recorded_reload_metadata(raw_model):
            res = orig_fn(raw_model)
            _invalidate_replay_model(wrapper)
            return res
        if _has_repacked_reload_weights(raw_model):
            raise NotImplementedError(
                "Eager Jittor layerwise weight reload does not support "
                "ACL-packed or ACL-cached weight layers without recorded meta reload metadata."
            )
        raw_model._original_do_torchao_reload = getattr(
            raw_model, "_do_torchao_reload", False
        )
        raw_model._do_torchao_reload = False
        raw_model._jittor_eager_direct_reload = True
        _invalidate_replay_model(wrapper)
        return None

    setattr(initialize_layerwise_reload, _LAYERWISE_RELOAD_MARKER, True)
    setattr(initialize_layerwise_reload, _LAYERWISE_RELOAD_ORIG, orig_fn)
    return initialize_layerwise_reload


def _run_eager_post_reload_processing(raw_model, model_config):
    if model_config is not None:
        try:
            from vllm.model_executor.model_loader.weight_tying import (
                maybe_retie_word_embeddings,
            )
            maybe_retie_word_embeddings(raw_model, model_config)
        except ImportError:
            pass

    is_deferred = None
    try:
        from vllm.model_executor.layers.attention import is_deferred_attention_layer
        is_deferred = is_deferred_attention_layer
    except ImportError:
        pass

    quant_base = None
    try:
        from vllm.model_executor.layers.quantization.base_config import (
            QuantizeMethodBase,
        )
        quant_base = QuantizeMethodBase
    except ImportError:
        pass

    modules_fn = getattr(raw_model, "modules", None)
    if not callable(modules_fn):
        return

    deferred_attn = []
    for layer in modules_fn():
        if is_deferred is not None and is_deferred(layer):
            deferred_attn.append(layer)
            continue
        if hasattr(layer, "_already_called_process_weights_after_loading"):
            delattr(layer, "_already_called_process_weights_after_loading")
        quant_method = getattr(layer, "quant_method", None)
        if quant_method is None:
            continue
        is_quant = (
            isinstance(quant_method, quant_base)
            if quant_base is not None
            else callable(getattr(quant_method, "process_weights_after_loading", None))
        )
        if is_quant and callable(getattr(quant_method, "process_weights_after_loading", None)):
            quant_method.process_weights_after_loading(layer)
            update_tp = getattr(layer, "update_param_tp_status", None)
            if callable(update_tp):
                update_tp()

    dtype = getattr(model_config, "dtype", None) if model_config is not None else None
    for layer in deferred_attn:
        proc = getattr(layer, "process_weights_after_loading", None)
        if callable(proc) and dtype is not None:
            proc(dtype)


def _wrap_finalize_layerwise_reload(orig_fn):
    @wraps(orig_fn)
    def finalize_layerwise_reload(model, *args, **kwargs):
        wrapper, raw_model = _unwrap_replay_model(model)
        if not getattr(raw_model, "_jittor_eager_direct_reload", False):
            res = orig_fn(raw_model, *args, **kwargs)
            _invalidate_replay_model(wrapper)
            return res
        model_config = kwargs.get("model_config", args[0] if args else None)
        try:
            delattr(raw_model, "_jittor_eager_direct_reload")
            if hasattr(raw_model, "_original_do_torchao_reload"):
                raw_model._do_torchao_reload = raw_model._original_do_torchao_reload
            _run_eager_post_reload_processing(raw_model, model_config)
            _invalidate_replay_model(wrapper)
            sync_all = getattr(jt, "sync_all", None)
            if callable(sync_all):
                sync_all(True)
        finally:
            if hasattr(raw_model, "_jittor_eager_direct_reload"):
                delattr(raw_model, "_jittor_eager_direct_reload")
        return None

    setattr(finalize_layerwise_reload, _LAYERWISE_RELOAD_MARKER, True)
    setattr(finalize_layerwise_reload, _LAYERWISE_RELOAD_ORIG, orig_fn)
    return finalize_layerwise_reload


def patch_layerwise_reload(module):
    """Enable direct eager in-place weight reloading when meta metadata is skipped.

    Because ``skip_layerwise_reload_metadata`` avoids ``.to('meta')`` bookkeeping
    during eager model initialization, upstream ``initialize_layerwise_reload``
    would delete every parameter and try to re-register an empty meta snapshot.
    Keep live parameters intact during ``reload_weights()`` for unquantized/eager
    models, invalidate any ``_ReplayModel`` step caches, and run post-reload
    processing cleanly. Restores all re-export bindings on transaction rollback.
    """
    if getattr(module, _LAYERWISE_RELOAD_MOD_MARKER, False):
        return False

    wrappers = {
        "initialize_layerwise_reload": _wrap_initialize_layerwise_reload,
        "finalize_layerwise_processing": _wrap_finalize_layerwise_reload,
        "finalize_layerwise_reload": _wrap_finalize_layerwise_reload,
    }
    changed = False
    tx = active_transaction()
    for name, wrap_factory in wrappers.items():
        cur = getattr(module, name, None)
        if not callable(cur):
            continue
        if getattr(cur, _LAYERWISE_RELOAD_MARKER, False):
            # Module imported our wrapper after layerwise.py was patched; still
            # register an explicit rollback restore back to the original fn.
            orig = getattr(cur, _LAYERWISE_RELOAD_ORIG, None)
            if callable(orig) and tx is not None:
                def _undo_reexport(mod=module, attr=name, expected=cur, original=orig):
                    if getattr(mod, attr, None) is expected:
                        setattr(mod, attr, original)
                tx.record_undo(_undo_reexport)
                changed = True
            continue
        set_attr(module, name, wrap_factory(cur))
        changed = True
    if changed:
        set_attr(module, _LAYERWISE_RELOAD_MOD_MARKER, True)
    return changed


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


def _has_unsupported_view_flags(tensor) -> bool:
    """Return True iff ``tensor`` carries PyTorch deferred ``is_conj`` / ``is_neg`` view bits."""
    is_conj_fn = getattr(tensor, "is_conj", None)
    is_neg_fn = getattr(tensor, "is_neg", None)
    try:
        return bool(
            (callable(is_conj_fn) and is_conj_fn())
            or (callable(is_neg_fn) and is_neg_fn())
        )
    except Exception:
        return False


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


def _layout_span_elems(off, shape, stride):
    """Return ``(start_elem, end_elem_excl, is_contiguous)`` or ``None`` if unsupported."""
    if off is None or shape is None or stride is None or len(shape) != len(stride):
        return None
    start_elem = int(off)
    if start_elem < 0:
        return None
    if len(shape) == 0:
        return start_elem, start_elem + 1, True
    max_delta = 0
    for dim, st in zip(shape, stride):
        dim_i = int(dim)
        st_i = int(st)
        if dim_i <= 0 or st_i < 0:
            return None
        if dim_i > 1:
            max_delta += (dim_i - 1) * st_i
    return start_elem, start_elem + max_delta + 1, _is_contiguous_stride(shape, stride)


def _flat_uint8_view(tensor, uint8_dt):
    """Return a contiguous 1-D ``uint8`` view of ``tensor`` for bitwise comparison.

    Normalizes contiguous tensors whose size-1 dimensions carry non-unit
    strides (e.g. ``w[:1, 0]`` with shape ``(1,)`` and stride ``(32,)``) to
    1-D unit stride via ``as_strided`` before ``view(torch.uint8)``.
    """
    contig_fn = getattr(tensor, "contiguous", None)
    t = contig_fn() if callable(contig_fn) else tensor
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
            return as_strided_fn((n,), (1,), int(off_fn())).view(uint8_dt)
        except Exception:
            pass

    reshape_fn = getattr(t, "reshape", None)
    if callable(reshape_fn):
        return reshape_fn(-1).view(uint8_dt)
    view_fn = getattr(t, "view", None)
    if callable(view_fn):
        return view_fn(-1).view(uint8_dt)
    return None


def _as_strided_same_dtype_view(
    parent,
    p_start_elem: int,
    c_start_elem: int,
    c_shape,
    c_stride,
    c_dtype_str: str,
):
    """Construct a same-dtype zero-copy view of ``parent`` (exact, 0-D, reshape, or strided)."""
    rel_off = int(c_start_elem) - int(p_start_elem)
    if rel_off < 0:
        return None
    p_dtype_str = str(getattr(parent, "dtype", "")).removeprefix("torch.")
    c_dtype_norm = str(c_dtype_str).removeprefix("torch.")
    if p_dtype_str != c_dtype_norm:
        return None

    c_shape_t = tuple(int(d) for d in c_shape)
    c_stride_t = tuple(int(s) for s in c_stride)
    p_shape_t = tuple(int(d) for d in getattr(parent, "shape", ()))
    p_str_fn = getattr(parent, "stride", None)
    p_stride_t = tuple(int(s) for s in p_str_fn()) if callable(p_str_fn) else None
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
            a_u8 = _flat_uint8_view(a_det, uint8_dt)
            b_u8 = _flat_uint8_view(b_det, uint8_dt)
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
    """Extract live storage-identity keys and ``(off, shape, stride, dt)``."""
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
    off_fn = getattr(tensor, "storage_offset", None)
    str_fn = getattr(tensor, "stride", None)
    if callable(off_fn) and callable(str_fn):
        try:
            layout = (int(off_fn()), shape, tuple(int(s) for s in str_fn()), dt)
        except Exception:
            layout = (None, shape, None, dt)
    else:
        layout = (None, shape, None, dt)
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
        if getattr(mod, "_acl_source_untracked_borrowed", False):
            raise RuntimeError(
                f"Cannot save sharded_state for {w_key!r}: non-resizable/external "
                f"source storage (e.g. DLPack/NumPy/mmap) was packed without an "
                f"already-tracked owning PyTorch storage. Pack the owning resizable "
                f"weight first or copy into standard model parameters before packing."
            )
        unsupported_view = getattr(mod, "_acl_source_unsupported_view", None)
        if unsupported_view:
            raise RuntimeError(
                f"Cannot save sharded_state for {w_key!r}: ACL-packed weight "
                f"originated from an unsupported {unsupported_view}."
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
        layout = (vsig[0], vsig[1], vsig[2], dt)
    elif isinstance(vsig, tuple) and len(vsig) in (2, 3):
        dt = str(vsig[1]).removeprefix("torch.")
        layout = (None, vsig[0], None, dt)
    else:
        dt = str(dtype_obj if dtype_obj is not None else "").removeprefix("torch.")
        layout = (None, tuple(shape_nk), None, dt)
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
    ``recurse``, and same-dtype storage-aliasing relationships (identical,
    cross-format FRACTAL_NZ/BF16_ND, distinct wrappers, 0-D scalars, reshaped
    views, strided views, live parent, and live child) so upstream
    ``ShardedStateLoader._filter_subtensors`` emits reload-compatible shards.
    Fails closed on deferred ``is_conj`` / ``is_neg`` views or cross-dtype
    storage aliasing involving an ACL-packed weight.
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
            "span": _layout_span_elems(layout[0], layout[1], layout[2]) if layout else None,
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
            "span": _layout_span_elems(layout[0], layout[1], layout[2]),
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

    # Within each storage component, re-anchor covered same-dtype tensors onto
    # the highest-ranked contiguous covering anchor whose slice is bit-identical
    # to the node's own materialized tensor. Fail closed on deferred conj/neg
    # view flags or cross-dtype aliasing involving any ACL-packed weight.
    no_grad_fn = getattr(jt, "no_grad", None)
    resolved_tensors = {}
    for member_idxs in components.values():
        if len(member_idxs) < 2:
            continue
        # Only rewrite components that actually contain at least one packed node.
        if not any(not nodes[i]["is_live"] for i in member_idxs):
            continue

        flagged_keys = [
            nodes[i]["key"] for i in member_idxs
            if nodes[i]["is_live"] and _has_unsupported_view_flags(nodes[i]["packed_obj"])
        ]
        if flagged_keys:
            raise RuntimeError(
                f"Cannot save sharded_state for ACL-packed storage component "
                f"containing conjugate/negative view(s) {tuple(sorted(flagged_keys))}: "
                f"deferred conj/neg views aliasing ACL-packed weights are unsupported."
            )
        comp_dtypes = {
            nodes[i]["layout"][3]
            for i in member_idxs
            if nodes[i]["layout"] is not None and nodes[i]["layout"][3]
        }
        if len(comp_dtypes) > 1:
            comp_keys = tuple(sorted(nodes[i]["key"] for i in member_idxs))
            raise RuntimeError(
                f"Cannot save sharded_state for ACL-packed storage component "
                f"{comp_keys} with mixed dtypes {tuple(sorted(comp_dtypes))}: "
                f"cross-dtype storage aliasing with ACL-packed weights is unsupported."
            )

        # 1) Element-span-aware covering anchors (handles exact, 0-D scalar,
        #    reshaped, subtensor, strided, live-parent, and live-child views).
        contiguous_anchors = [
            i for i in member_idxs
            if nodes[i]["span"] is not None and nodes[i]["span"][2]
        ]

        # Fail closed before writing shards if any two overlapping views in a
        # packed storage component disagree on their shared elements (including
        # partially overlapping contiguous slices such as table[:64] & table[16:]).
        for pos_a, idx_a in enumerate(member_idxs):
            span_a = nodes[idx_a]["span"]
            if span_a is None:
                continue
            a0, a1, contig_a = span_a
            for idx_b in member_idxs[pos_a + 1:]:
                if nodes[idx_a]["is_live"] and nodes[idx_b]["is_live"]:
                    continue
                span_b = nodes[idx_b]["span"]
                if span_b is None:
                    continue
                b0, b1, contig_b = span_b
                ov_start = max(a0, b0)
                ov_end = min(a1, b1)
                if ov_start >= ov_end:
                    continue
                if contig_a and contig_b:
                    ov_len = ov_end - ov_start
                    ta = _materialize_node(idx_a)
                    tb = _materialize_node(idx_b)
                    dt_a = nodes[idx_a]["layout"][3]
                    dt_b = nodes[idx_b]["layout"][3]
                    ctx = no_grad_fn() if callable(no_grad_fn) else nullcontext()
                    with ctx:
                        ov_a = _as_strided_same_dtype_view(ta, a0, ov_start, (ov_len,), (1,), dt_a)
                        ov_b = _as_strided_same_dtype_view(tb, b0, ov_start, (ov_len,), (1,), dt_b)
                    if ov_a is None or ov_b is None or not _tensors_bit_equal(ov_a, ov_b):
                        raise RuntimeError(
                            f"Cannot save sharded_state for {nodes[idx_a]['key']!r} and "
                            f"{nodes[idx_b]['key']!r}: overlapping shared storage diverged "
                            f"after ACL weight packing (live and packed copies no longer "
                            f"match bit-for-bit)."
                        )
                else:
                    covered_a = any(
                        nodes[p]["span"][0] <= a0 and a1 <= nodes[p]["span"][1]
                        for p in contiguous_anchors
                    )
                    covered_b = any(
                        nodes[p]["span"][0] <= b0 and b1 <= nodes[p]["span"][1]
                        for p in contiguous_anchors
                    )
                    if not (covered_a and covered_b):
                        raise RuntimeError(
                            f"Cannot save sharded_state for {nodes[idx_a]['key']!r} and "
                            f"{nodes[idx_b]['key']!r}: uncovered non-contiguous view "
                            f"overlapping an ACL-packed weight is unsupported."
                        )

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
                    # Prefer strictly larger element span; among equal spans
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
            _, c_shape, c_stride, c_dt = node["layout"]
            saw_diverged = False
            for _, p_idx in candidates:
                if p_idx == idx:
                    if saw_diverged:
                        raise RuntimeError(
                            f"Cannot save sharded_state for {node['key']!r}: "
                            f"shared storage diverged after ACL weight packing "
                            f"(live and packed copies no longer match bit-for-bit)."
                        )
                    resolved_tensors[idx] = own_t
                    break
                if node["is_live"] and nodes[p_idx]["is_live"]:
                    resolved_tensors[idx] = own_t
                    break
                anchor_t = _materialize_node(p_idx)
                p_start_elem = nodes[p_idx]["span"][0]
                ctx = no_grad_fn() if callable(no_grad_fn) else nullcontext()
                with ctx:
                    view_t = _as_strided_same_dtype_view(
                        anchor_t,
                        p_start_elem,
                        a_i,
                        c_shape,
                        c_stride,
                        c_dt,
                    )
                if view_t is not None:
                    if _tensors_bit_equal(view_t, own_t):
                        resolved_tensors[idx] = view_t
                        break
                    saw_diverged = True
            else:
                if saw_diverged:
                    raise RuntimeError(
                        f"Cannot save sharded_state for {node['key']!r}: "
                        f"shared storage diverged after ACL weight packing "
                        f"(live and packed copies no longer match bit-for-bit)."
                    )
            if idx not in resolved_tensors and not contig_i:
                resolved_tensors[idx] = own_t

        # 2) Fallback for test/mock tensors without offset/stride metadata:
        #    share one materialized tensor per exact (shape, dtype) when bit-equal,
        #    and fail closed if shared storage values diverged after packing.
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
            anchor_idx = ordered[0]
            anchor_t = _materialize_node(anchor_idx)
            resolved_tensors[anchor_idx] = anchor_t
            for idx in ordered[1:]:
                own_t = _materialize_node(idx)
                if _tensors_bit_equal(anchor_t, own_t):
                    resolved_tensors[idx] = anchor_t
                else:
                    raise RuntimeError(
                        f"Cannot save sharded_state for {nodes[idx]['key']!r}: "
                        f"shared storage diverged after ACL weight packing "
                        f"(live and packed copies no longer match bit-for-bit)."
                    )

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
    "vllm.model_executor.model_loader.reload.layerwise": patch_layerwise_reload,
    "vllm.model_executor.model_loader.reload": patch_layerwise_reload,
    "vllm.model_executor.model_loader.reload.torchao_decorator": patch_layerwise_reload,
    "vllm.model_executor.model_loader.base_loader": patch_layerwise_reload,
    "vllm.v1.worker.gpu_model_runner": patch_layerwise_reload,
    "vllm.model_executor.model_loader.sharded_state_loader": patch_sharded_state_loader,
}
