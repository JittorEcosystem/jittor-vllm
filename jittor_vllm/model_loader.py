"""Model-loader boundaries unavailable in eager Jittor execution."""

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


def _has_acl_packed_modules(model) -> bool:
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return False
    for _, mod in named_modules():
        if (getattr(mod, "_acl_unquant_w_nz", None) is not None
                or getattr(mod, "_acl_unquant_bf16_w_nd", None) is not None
                or getattr(mod, "_acl_unquant_i8_w_nz", None) is not None
                or getattr(mod, "_acl_lm_w_nz", None) is not None
                or getattr(mod, "_acl_fp8_mode", None) is not None
                or bool(getattr(mod, "_acl_moe_packed", False))):
            return True
    return False


def _materialize_acl_sharded_state_dict(model):
    """Build a complete state_dict for ``ShardedStateLoader.save_model``.

    Restores lossless ND weights from ACL FRACTAL_NZ / BF16_ND packed modules
    whose ``weight`` attribute was released after loading, and fails closed if
    lossy or non-invertible ACL repacking (INT8, FP8, released MoE experts)
    would otherwise cause a silently incomplete shard checkpoint.
    """
    raw_state = dict(model.state_dict())
    unpacked_cache = {}
    restored_prefixes = set()

    for prefix, mod in model.named_modules():
        w_key = f"{prefix}.weight" if prefix else "weight"
        has_live_weight = (
            w_key in raw_state and _tensor_numel(raw_state[w_key]) > 0
        )

        if bool(getattr(mod, "_acl_moe_packed", False)):
            w13_key = f"{prefix}.w13_weight" if prefix else "w13_weight"
            w2_key = f"{prefix}.w2_weight" if prefix else "w2_weight"
            missing_moe = []
            for m_key in (w13_key, w2_key):
                if m_key not in raw_state or _tensor_numel(raw_state[m_key]) == 0:
                    missing_moe.append(m_key)
            for scale_suffix in (
                "w13_weight_scale_inv", "w2_weight_scale_inv",
                "w13_weight_scale", "w2_weight_scale",
            ):
                s_key = f"{prefix}.{scale_suffix}" if prefix else scale_suffix
                if s_key in raw_state and _tensor_numel(raw_state[s_key]) == 0:
                    missing_moe.append(s_key)
            if missing_moe:
                raise RuntimeError(
                    f"Cannot save sharded_state for ACL-packed MoE module "
                    f"{prefix or '<root>'!r}: raw tensors {tuple(missing_moe)} "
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
            w_nz = getattr(mod, "_acl_unquant_w_nz", None)
            w_nd = getattr(mod, "_acl_unquant_bf16_w_nd", None)
            lm_nz = getattr(mod, "_acl_lm_w_nz", None)
            if w_nz is not None:
                n = getattr(mod, "_acl_unquant_n", None)
                k = getattr(mod, "_acl_unquant_k", None)
                cache_key = (id(w_nz), n, k)
                if cache_key not in unpacked_cache:
                    unpacked_cache[cache_key] = _unpack_acl_fractal_nz(w_nz, n, k)
                raw_state[w_key] = unpacked_cache[cache_key]
                restored_prefixes.add(prefix)
            elif w_nd is not None:
                shape = getattr(w_nd, "shape", None)
                if shape is None or len(shape) != 2 or _tensor_numel(w_nd) == 0:
                    raise ValueError(
                        f"Invalid ACL BF16 ND linear weight for {w_key!r}: "
                        f"shape={shape!r}"
                    )
                raw_state[w_key] = w_nd
                restored_prefixes.add(prefix)
            elif lm_nz is not None:
                n = getattr(mod, "_acl_lm_n", None)
                k = getattr(mod, "_acl_lm_k", None)
                cache_key = (id(lm_nz), n, k)
                if cache_key not in unpacked_cache:
                    unpacked_cache[cache_key] = _unpack_acl_fractal_nz(lm_nz, n, k)
                raw_state[w_key] = unpacked_cache[cache_key]
                restored_prefixes.add(prefix)

    if restored_prefixes:
        for prefix in restored_prefixes:
            for attr in _ACL_PACKED_PRIVATE_ATTRS:
                priv_key = f"{prefix}.{attr}" if prefix else attr
                raw_state.pop(priv_key, None)

    return raw_state


class _StateDictProxy:
    """Expose a materialized state_dict to upstream ``ShardedStateLoader.save_model``."""

    __slots__ = ("_model", "_state_dict")

    def __init__(self, model, state_dict):
        self._model = model
        self._state_dict = state_dict

    def state_dict(self, *args, **kwargs):
        return self._state_dict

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
        if not _has_acl_packed_modules(model):
            return orig_save(model, path, pattern=pattern, max_size=max_size)
        state_dict = _materialize_acl_sharded_state_dict(model)
        proxy = _StateDictProxy(model, state_dict)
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
