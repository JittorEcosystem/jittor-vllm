"""Model-loader boundaries unavailable in eager Jittor execution."""

from collections.abc import Mapping
from contextlib import nullcontext
from functools import wraps
import inspect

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


def _is_contiguous_stride(shape, stride) -> bool:
    if not shape or len(shape) != len(stride):
        return False
    expected = 1
    for dim, st in zip(reversed(shape), reversed(stride)):
        if dim != 1 and st != expected:
            return False
        expected *= dim
    return True


def _slice_contiguous_subtensor(parent, parent_off: int, child_off: int, child_shape):
    """Return a zero-copy contiguous view of ``parent`` covering ``[child_off, child_off + numel)``."""
    child_numel = 1
    for dim in child_shape:
        child_numel *= int(dim)
    parent_numel = _tensor_numel(parent)
    rel_off = child_off - parent_off
    if rel_off < 0 or rel_off + child_numel > parent_numel:
        return None
    if rel_off == 0 and tuple(int(d) for d in getattr(parent, "shape", ())) == tuple(child_shape):
        return parent
    view_fn = getattr(parent, "view", None)
    if callable(view_fn):
        try:
            flat = view_fn(-1)
            sliced = flat[rel_off:rel_off + child_numel]
            return sliced.view(*child_shape)
        except Exception:
            return None
    return None


def _find_live_shared_tensor(raw_state, mod, expected_shape=None):
    """If ``mod``'s original weight shares storage with (or is a subtensor of) a live entry in ``raw_state``, return a matching view."""
    if not raw_state:
        return None
    src_w = _source_weight_if_unchanged(mod)
    if src_w is not None and _tensor_numel(src_w) > 0:
        src_shape = getattr(src_w, "shape", None)
        if expected_shape is None or (
            src_shape is not None
            and tuple(int(d) for d in src_shape) == tuple(expected_shape)
        ):
            src_ptr_fn = getattr(src_w, "data_ptr", None)
            src_ptr = None
            if callable(src_ptr_fn):
                try:
                    p = int(src_ptr_fn())
                    if p > 0:
                        src_ptr = p
                except Exception:
                    src_ptr = None
            src_shape_t = tuple(int(d) for d in getattr(src_w, "shape", ()))
            src_dt = str(getattr(src_w, "dtype", "")).removeprefix("torch.")
            src_stride_fn = getattr(src_w, "stride", None)
            src_stride = tuple(int(s) for s in src_stride_fn()) if callable(src_stride_fn) else None
            for val in raw_state.values():
                if val is src_w:
                    return val
                if src_ptr is not None and val is not None:
                    val_ptr_fn = getattr(val, "data_ptr", None)
                    if callable(val_ptr_fn):
                        try:
                            val_stride_fn = getattr(val, "stride", None)
                            val_stride = tuple(int(s) for s in val_stride_fn()) if callable(val_stride_fn) else None
                            if (
                                int(val_ptr_fn()) == src_ptr
                                and tuple(int(d) for d in getattr(val, "shape", ())) == src_shape_t
                                and str(getattr(val, "dtype", "")).removeprefix("torch.") == src_dt
                                and (src_stride is None or val_stride is None or val_stride == src_stride)
                            ):
                                return val
                        except Exception:
                            pass

    storage_tok = getattr(mod, "_acl_source_storage_token", None)
    view_sig = getattr(mod, "_acl_source_view_sig", None)
    if (storage_tok is not None and view_sig is not None
            and callable(getattr(storage_tok, "is_alive", None))
            and storage_tok.is_alive()):
        tok_cdata = getattr(storage_tok, "cdata", None)
        sub_fallback = None
        for val in raw_state.values():
            if val is None or _tensor_numel(val) == 0:
                continue
            untyped_fn = getattr(val, "untyped_storage", None)
            if not callable(untyped_fn):
                continue
            try:
                if getattr(untyped_fn(), "_cdata", None) != tok_cdata:
                    continue
                off_fn = getattr(val, "storage_offset", None)
                str_fn = getattr(val, "stride", None)
                val_shape = tuple(int(d) for d in getattr(val, "shape", ()))
                val_dt = str(getattr(val, "dtype", "")).removeprefix("torch.")
                val_ver = getattr(val, "_version", None)
                if callable(off_fn) and callable(str_fn):
                    val_off = int(off_fn())
                    val_stride = tuple(int(s) for s in str_fn())
                    val_sig = (val_off, val_shape, val_stride, val_dt, val_ver)
                else:
                    val_off = None
                    val_stride = None
                    val_sig = (val_shape, val_dt, val_ver)
                if val_sig == view_sig and (expected_shape is None or val_shape == tuple(expected_shape)):
                    return val
                if (sub_fallback is None and val_off is not None and len(view_sig) == 5
                        and val_dt == view_sig[3] and val_ver == view_sig[4]
                        and _is_contiguous_stride(val_shape, val_stride)
                        and _is_contiguous_stride(view_sig[1], view_sig[2])):
                    candidate = _slice_contiguous_subtensor(val, val_off, view_sig[0], view_sig[1])
                    if candidate is not None:
                        sub_fallback = candidate
            except Exception:
                pass
        if sub_fallback is not None:
            return sub_fallback
    return None


def _source_weight_if_unchanged(mod):
    ref = getattr(mod, "_acl_source_weight_ref", None)
    if not callable(ref):
        return None
    src_w = ref()
    if src_w is None:
        return None
    recorded_ver = getattr(mod, "_acl_source_weight_version", None)
    if recorded_ver is not None and getattr(src_w, "_version", None) != recorded_ver:
        return None
    return src_w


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


def _populate_acl_sharded_state_dict(
    model,
    raw_state,
    *,
    prefix: str = "",
    keep_vars: bool = False,
    recurse: bool = True,
):
    """Populate ``raw_state`` in-place with restored ACL FRACTAL_NZ / BF16_ND weights.

    Preserves caller-supplied ``destination`` identity, ``prefix``, ``keep_vars``,
    and shared-weight / shared-module storage aliasing (including cross-format
    FRACTAL_NZ + BF16_ND sharing and distinct wrappers over one storage) so
    upstream ``ShardedStateLoader._filter_subtensors`` emits reload-compatible shards.
    """
    pending = []
    for mod_prefix, mod in _iter_all_named_modules(model, recurse=recurse):
        if not _is_acl_packed_module(mod):
            continue
        key_prefix = f"{prefix}{mod_prefix}." if mod_prefix else prefix
        w_key = f"{key_prefix}weight"
        _check_acl_module_saveable(mod, mod_prefix, key_prefix, raw_state=raw_state)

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

    group_resolved = {}
    live_matches = {}

    # Priority 1: reuse a live unpacked tensor already present in raw_state.
    for idx, (mod, _, _, _, _, shape_nk) in enumerate(pending):
        shared = _find_live_shared_tensor(raw_state, mod, shape_nk)
        if shared is not None:
            live_matches[idx] = shared
            gid = getattr(mod, "_acl_weight_alias_group", None)
            if gid is not None:
                group_resolved.setdefault((gid, shape_nk), shared)

    # Priority 2: for cross-format alias groups containing a contiguous BF16_ND
    # copy, reuse that tensor across the whole group without unpacking NZ.
    for mod, _, _, kind, packed_obj, shape_nk in pending:
        if kind != "nd":
            continue
        gid = getattr(mod, "_acl_weight_alias_group", None)
        if gid is not None and (gid, shape_nk) not in group_resolved:
            group_resolved[(gid, shape_nk)] = _maybe_detach(packed_obj, keep_vars)

    unpacked_cache = {}
    resolved_items = {}
    for idx, (mod, key_prefix, w_key, kind, packed_obj, shape_nk) in enumerate(pending):
        gid = getattr(mod, "_acl_weight_alias_group", None)
        gkey = (gid, shape_nk) if gid is not None else None
        if gkey is not None and gkey in group_resolved:
            tensor = group_resolved[gkey]
        elif idx in live_matches:
            tensor = live_matches[idx]
        elif kind == "nz":
            cache_key = ("nz", id(packed_obj), shape_nk[0], shape_nk[1])
            if cache_key not in unpacked_cache:
                unpacked_cache[cache_key] = _unpack_acl_fractal_nz(
                    packed_obj, shape_nk[0], shape_nk[1]
                )
            tensor = unpacked_cache[cache_key]
            if gkey is not None:
                group_resolved[gkey] = tensor
        else:
            cache_key = ("nd", id(packed_obj), keep_vars)
            if cache_key not in unpacked_cache:
                unpacked_cache[cache_key] = _maybe_detach(packed_obj, keep_vars)
            tensor = unpacked_cache[cache_key]
            if gkey is not None:
                group_resolved[gkey] = tensor
        resolved_items[idx] = tensor

    # Priority 3: if two packed modules originated as contiguous subtensors of
    # the same root storage (same storage group, dtype, and version), re-anchor
    # the narrower slice onto a zero-copy view of the covering restored tensor.
    by_storage_group = {}
    for idx, (mod, _, _, _, _, _) in enumerate(pending):
        sgid = getattr(mod, "_acl_weight_storage_group", None)
        vsig = getattr(mod, "_acl_source_view_sig", None)
        if sgid is not None and isinstance(vsig, tuple) and len(vsig) == 5:
            off, shape, stride, dt, ver = vsig
            if _is_contiguous_stride(shape, stride):
                by_storage_group.setdefault((sgid, dt, ver), []).append((idx, off, shape))
    for entries in by_storage_group.values():
        if len(entries) < 2:
            continue
        for idx, off, shape in entries:
            child_numel = 1
            for dim in shape:
                child_numel *= int(dim)
            best_parent = None
            best_span = child_numel
            for p_idx, p_off, p_shape in entries:
                if p_idx == idx:
                    continue
                p_numel = 1
                for dim in p_shape:
                    p_numel *= int(dim)
                if p_off <= off and p_off + p_numel >= off + child_numel and p_numel > best_span:
                    best_parent = (p_idx, p_off)
                    best_span = p_numel
            if best_parent is not None:
                p_idx, p_off = best_parent
                view_t = _slice_contiguous_subtensor(resolved_items[p_idx], p_off, off, shape)
                if view_t is not None:
                    resolved_items[idx] = view_t

    restored_key_prefixes = set()
    for idx, (_, key_prefix, w_key, _, _, _) in enumerate(pending):
        raw_state[w_key] = resolved_items[idx]
        restored_key_prefixes.add(key_prefix)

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
