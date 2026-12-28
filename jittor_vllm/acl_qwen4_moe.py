"""Ascend 910B vLLM adapter for FusedMoE (BF16_NZ, W8A8_NZ, TopK router, SharedExperts).

Delegates all CANN GroupedMatmul/Routing/TopK/Unpermute kernels, NZ packing,
and fused gated-shared AscendC execution to Jittor core (:mod:`jittor.kernels`).
"""
from __future__ import annotations

import os
import jittor as jt
try:
    import jittor.kernels as jtk
except Exception:
    jtk = None
from jittor.compat.transaction import set_attr

from .buffers import _acl_active
from .acl_fp8 import (
    _acl_fp8_e4m3_to_bf16_nan_safe,
    _core_fp8_e4m3_preserves_nan,
    _fp8_tensor_has_nan,
)


def _pack_fp8_moe_weights_nz_nan_safe(w_u8, sc_v, mode, block_size, scale_dtype):
    """Pack block-FP8 MoE weights to FRACTAL_NZ, preserving OCP 0x7f/0xff -> NaN on older Core."""
    if _core_fp8_e4m3_preserves_nan(jtk) or not _fp8_tensor_has_nan(w_u8):
        return jtk.acl_pack_fp8_moe_weights_nz(
            w_u8, sc_v, mode=mode, block_size=block_size, scale_dtype=scale_dtype
        )
    if not callable(getattr(jtk, "acl_pack_moe_weights_nz", None)):
        raise NotImplementedError(
            "ACL FusedMoE FP8 weights contain 0x7f/0xff NaN encodings on a Jittor core "
            "whose FP8 LUT maps NaN to 0.0, and acl_pack_moe_weights_nz is unavailable"
        )
    e_dim, n_dim, k_dim = int(w_u8.shape[0]), int(w_u8.shape[1]), int(w_u8.shape[2])
    bn = int(block_size[0])
    sc_n, sc_k = int(sc_v.shape[1]), int(sc_v.shape[2])
    step = 1 if (e_dim > 1 and n_dim % bn != 0) else 32
    nz_parts, sc_parts = [], []
    with jt.no_grad():
        for s in range(0, e_dim, step):
            e = min(e_dim, s + step)
            c = e - s
            w2d = w_u8[s:e].reshape((c * n_dim, k_dim))
            sc2d = sc_v[s:e].reshape((c * sc_n, sc_k))
            bf_chunk = _acl_fp8_e4m3_to_bf16_nan_safe(
                w2d, sc2d, block_size=block_size, kernels=jtk
            ).reshape((c, n_dim, k_dim))
            nz_c, sc_c = jtk.acl_pack_moe_weights_nz(bf_chunk, mode=mode, scale_dtype=scale_dtype)
            nz_parts.append(nz_c)
            if sc_c is not None:
                sc_parts.append(sc_c)
        out_nz = nz_parts[0] if len(nz_parts) == 1 else jt.concat(nz_parts, dim=0)
        out_sc = None if not sc_parts else (sc_parts[0] if len(sc_parts) == 1 else jt.concat(sc_parts, dim=0))
        return out_nz, out_sc


def acl_moe_mode(is_fp8: bool = True) -> str:
    raw = (os.environ.get("JITTOR_ACL_MOE_MODE") or os.environ.get("JT_ACL_MOE_MODE", "")).strip()
    m = raw.lower()
    if m in ("bf16_nz", "w8a8_nz"):
        return m
    if m:
        raise ValueError(
            f"Unsupported JITTOR_ACL_MOE_MODE={raw!r}; expected 'bf16_nz' or 'w8a8_nz'"
        )
    if not is_fp8:
        return "bf16_nz"
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size
        tp = get_tensor_model_parallel_world_size()
    except Exception:
        tp = 1
    return "w8a8_nz" if tp <= 2 else "bf16_nz"


def _ensure_acl_moe_mode_capable(mode: str) -> None:
    if mode != "w8a8_nz":
        return
    if jtk is None or not callable(getattr(jtk, "acl_fused_moe_w8a8_nz", None)):
        raise NotImplementedError("ACL FusedMoE w8a8_nz requires Jittor core acl_fused_moe_w8a8_nz")
    has_w8a8_fn = getattr(jtk, "has_acl_moe_w8a8", None)
    if callable(has_w8a8_fn) and not has_w8a8_fn():
        raise NotImplementedError("ACL FusedMoE w8a8_nz CANN symbols are unavailable on this device")


def _moe_config_acl_eligible(moe) -> bool:
    if moe is None:
        return False
    if not bool(getattr(moe, "is_act_and_mul", True)):
        return False
    if bool(getattr(moe, "has_bias", False)):
        return False
    if int(getattr(moe, "ep_size", 1) or 1) != 1:
        return False
    mpc = getattr(moe, "moe_parallel_config", None)
    if bool(getattr(mpc, "enable_eplb", False)):
        return False
    if int(getattr(moe, "w13_num_shards", 2) or 2) != 2:
        return False
    return True


def _activation_is_silu(act) -> bool:
    if act is None:
        return True
    val = getattr(act, "value", act)
    return str(val).strip().lower() in ("silu", "moeactivation.silu")


def _validate_acl_moe_layer(layer, moe, label: str) -> None:
    if not _moe_config_acl_eligible(moe):
        raise NotImplementedError(
            f"{label}: unsupported moe_config (is_act_and_mul={getattr(moe, 'is_act_and_mul', None)}, "
            f"has_bias={getattr(moe, 'has_bias', None)}, ep_size={getattr(moe, 'ep_size', None)}, "
            f"w13_num_shards={getattr(moe, 'w13_num_shards', None)})"
        )
    if not _activation_is_silu(getattr(layer, "activation", "silu")):
        raise NotImplementedError(f"{label}: only standard SiLU SwiGLU is supported, got {getattr(layer, 'activation', None)!r}")
    if bool(getattr(layer, "apply_router_weight_on_input", False)):
        raise NotImplementedError(f"{label}: apply_router_weight_on_input=True is not supported")
    if getattr(layer, "expert_map", None) is not None:
        raise NotImplementedError(f"{label}: expert_map / EP is not supported")
    for attr in ("swiglu_alpha", "swiglu_beta", "swiglu_limit"):
        if getattr(layer, attr, None) is not None:
            raise NotImplementedError(f"{label}: custom {attr} is not supported")


def _restage_moe_param(layer, param, which: str, full_overwrite: bool = False) -> None:
    """Restore a freed (0,) MoE weight Parameter to its 3D staging shape before RL reload."""
    import torch
    src = getattr(param, "data", param)
    v = src._var if hasattr(src, "_var") else src
    if int(v.numel()) != 0:
        return
    orig_shape = getattr(param, "_acl_orig_shape", None)
    if orig_shape is None:
        e_dim = int(getattr(layer, "_acl_num_experts", 0))
        h_dim = int(getattr(layer, "_acl_hidden_size", 0))
        i_dim = int(getattr(layer, "_acl_inter_size", 0))
        orig_shape = (e_dim, 2 * i_dim, h_dim) if which == "w13" else (e_dim, h_dim, i_dim)
    orig_dtype = getattr(param, "_acl_orig_dtype", torch.bfloat16)
    orig_device = getattr(param, "_acl_orig_device", getattr(param, "device", None))
    e_dim, n_dim, k_dim = (int(orig_shape[0]), int(orig_shape[1]), int(orig_shape[2]))
    packed = getattr(layer, "_acl_w13_nz" if which == "w13" else "_acl_w2_nz", None)
    mode = getattr(layer, "_acl_moe_mode", None)
    if full_overwrite:
        param.data = torch.empty(orig_shape, dtype=orig_dtype, device=orig_device)
        return
    if mode == "bf16_nz" and packed is not None and str(orig_dtype).removeprefix("torch.") == "bfloat16":
        param.data = torch.Tensor(jtk.acl_unpack_bf16_moe_weights_nz(packed, e_dim, n_dim, k_dim))
        return
    raise NotImplementedError(
        f"ACL MoE sharded reload on freed weights requires bf16_nz bfloat16 (got mode={mode!r}, dtype={orig_dtype}); "
        "set JITTOR_ACL_MOE_KEEP_RAW_WEIGHTS=1 to retain raw staging tensors for partial w8a8_nz reloads"
    )


def _install_reload_weight_loaders(
    layer, w13_param, w2_param, e_dim: int, h_dim: int, i_dim: int, dt13, dev13, dt2, dev2
) -> None:
    """Wrap param/layer weight_loader so sharded RL reloads auto-restage freed (0,) Parameters."""
    orig_layer_wl = getattr(layer, "weight_loader", None)
    if callable(orig_layer_wl) and not getattr(orig_layer_wl, "_acl_reload_wrapped", False):
        layer._acl_orig_layer_weight_loader = orig_layer_wl

        def _acl_reload_layer_loader(*args, **kwargs):
            p = args[0] if args else kwargs.get("param")
            if p is getattr(layer, "w13_weight", None):
                _restage_moe_param(layer, p, "w13")
            elif p is getattr(layer, "w2_weight", None):
                _restage_moe_param(layer, p, "w2")
            return orig_layer_wl(*args, **kwargs)

        _acl_reload_layer_loader._acl_reload_wrapped = True
        layer.weight_loader = _acl_reload_layer_loader

    fallback_layer_wl = getattr(layer, "_acl_orig_layer_weight_loader", None)
    for param, which, shape, dt, dev in (
        (w13_param, "w13", (e_dim, 2 * i_dim, h_dim), dt13, dev13),
        (w2_param, "w2", (e_dim, h_dim, i_dim), dt2, dev2),
    ):
        param._acl_orig_shape = shape
        param._acl_orig_dtype = dt
        param._acl_orig_device = dev
        orig_wl = getattr(param, "weight_loader", None)
        if orig_wl is None or not getattr(orig_wl, "_acl_reload_wrapped", False):
            delegate_wl = orig_wl if callable(orig_wl) else (fallback_layer_wl if callable(fallback_layer_wl) else None)

            def _make_param_loader(_layer, _param, _which, _shape, _delegate_wl):
                def _acl_reload_param_loader(*args, **kwargs):
                    p = args[0] if args else kwargs.get("param", _param)
                    if _delegate_wl is not None:
                        _restage_moe_param(_layer, p, _which)
                        return _delegate_wl(*args, **kwargs)
                    if len(args) == 2 and not kwargs:
                        loaded = args[1]
                    elif len(args) == 1 and set(kwargs) == {"loaded_weight"}:
                        loaded = kwargs["loaded_weight"]
                    elif len(args) == 0 and set(kwargs) == {"param", "loaded_weight"}:
                        loaded = kwargs["loaded_weight"]
                    else:
                        raise ValueError(
                            "ACL MoE reload without an underlying weight_loader only supports "
                            "full-tensor (param, loaded_weight) copies without sharding arguments"
                        )
                    loaded_shape = tuple(int(d) for d in getattr(loaded, "shape", ()))
                    if loaded_shape != tuple(int(d) for d in _shape):
                        raise ValueError(
                            f"ACL MoE reload full-tensor shape mismatch: expected {_shape}, got {loaded_shape}"
                        )
                    _restage_moe_param(_layer, p, _which, full_overwrite=True)
                    p.data.copy_(loaded)
                    return None

                _acl_reload_param_loader._acl_reload_wrapped = True
                return _acl_reload_param_loader

            param.weight_loader = _make_param_loader(layer, param, which, shape, delegate_wl)


def _install_acl_moe_weights(
    layer, mode: str, w13_nz, w13_sc, w2_nz, w2_sc,
    num_experts: int, hidden_size: int, inter_size: int, is_update: bool = False,
) -> None:
    if is_update:
        if getattr(layer, "_acl_moe_mode", None) != mode:
            raise ValueError("ACL MoE weight update mode mismatch against packed buffers")
        if w13_nz is not None and tuple(int(d) for d in layer._acl_w13_nz.shape) != tuple(int(d) for d in w13_nz.shape):
            raise ValueError("ACL MoE w13 weight update shape mismatch against packed buffer")
        if w2_nz is not None and tuple(int(d) for d in layer._acl_w2_nz.shape) != tuple(int(d) for d in w2_nz.shape):
            raise ValueError("ACL MoE w2 weight update shape mismatch against packed buffer")
        with jt.no_grad():
            to_sync = []
            if w13_nz is not None:
                layer._acl_w13_nz.copy_(w13_nz)
                to_sync.append(layer._acl_w13_nz)
                if mode == "w8a8_nz":
                    layer._acl_w13_sc.copy_(w13_sc)
                    to_sync.append(layer._acl_w13_sc)
            if w2_nz is not None:
                layer._acl_w2_nz.copy_(w2_nz)
                to_sync.append(layer._acl_w2_nz)
                if mode == "w8a8_nz":
                    layer._acl_w2_sc.copy_(w2_sc)
                    to_sync.append(layer._acl_w2_sc)
            if to_sync:
                jt.sync(to_sync)
        return
    layer._acl_moe_mode = mode
    layer._acl_w13_nz = w13_nz
    layer._acl_w13_sc = w13_sc
    layer._acl_w2_nz = w2_nz
    layer._acl_w2_sc = w2_sc
    layer._acl_num_experts = int(num_experts)
    layer._acl_hidden_size = int(hidden_size)
    layer._acl_inter_size = int(inter_size)
    layer._acl_moe_packed = True


def _acl_moe_apply(layer, x, topk_weights, topk_ids):
    import torch
    if bool(getattr(layer, "apply_router_weight_on_input", False)):
        raise NotImplementedError("ACL FusedMoE does not support apply_router_weight_on_input=True")
    if getattr(layer, "expert_map", None) is not None:
        raise NotImplementedError("ACL FusedMoE does not support non-None expert_map")
    xv = x._var if hasattr(x, "_var") else x
    twv = topk_weights._var if hasattr(topk_weights, "_var") else topk_weights
    tiv = topk_ids._var if hasattr(topk_ids, "_var") else topk_ids
    mode = getattr(layer, "_acl_moe_mode", "bf16_nz")
    e_dim = int(getattr(layer, "_acl_num_experts", getattr(layer, "num_experts", 0)))
    i_dim = int(layer._acl_inter_size)
    if mode == "w8a8_nz":
        out = jtk.acl_fused_moe_w8a8_nz(
            xv, layer._acl_w13_nz, layer._acl_w13_sc,
            layer._acl_w2_nz, layer._acl_w2_sc,
            twv, tiv, e_dim, i_dim,
        )
    else:
        out = jtk.acl_fused_moe_bf16_nz(
            xv, layer._acl_w13_nz, layer._acl_w2_nz,
            twv, tiv, e_dim, i_dim,
        )
    return torch.Tensor(out)


def patch_fp8_moe_acl(module):
    """Patch Fp8MoEMethod on ACL to load uint8 FP8 weights and run Core CANN NZ MoE."""
    if getattr(module, "_jittor_acl_fp8_moe_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if jtk is None or not all(
        callable(getattr(jtk, name, None))
        for name in ("acl_pack_fp8_moe_weights_nz", "acl_fused_moe_w8a8_nz", "acl_fused_moe_bf16_nz")
    ):
        return False
    cls = getattr(module, "Fp8MoEMethod", None)
    if cls is None:
        return False

    def _init(self, quant_config, layer):
        super(cls, self).__init__(layer.moe_config)
        self.quant_config = quant_config
        self.weight_block_size = self.quant_config.weight_block_size
        self.block_quant = self.weight_block_size is not None
        self.weight_scale_name = "weight_scale_inv" if self.block_quant else "weight_scale"
        self.weight_scale_refine = None
        self.moe_block_shape = self.weight_block_size
        self.fp8_backend = None
        self.experts_cls = None
        self.moe_kernel = None

    def _create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs):
        import torch
        from vllm.model_executor.utils import set_weight_attrs
        FusedMoeWeightScaleSupported = module.FusedMoeWeightScaleSupported
        layer.num_experts = num_experts
        layer.orig_dtype = params_dtype
        layer.weight_block_size = self.weight_block_size if self.block_quant else None
        layer._acl_hidden_size = int(hidden_size)
        layer._acl_inter_size = int(intermediate_size_per_partition)

        w13_weight = torch.nn.Parameter(
            torch.empty(num_experts, self.moe.w13_num_shards * intermediate_size_per_partition, hidden_size, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size_per_partition, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        if self.block_quant:
            bn, bk = self.weight_block_size[0], self.weight_block_size[1]
            w13_scale_data = torch.ones(
                num_experts,
                self.moe.w13_num_shards * ((intermediate_size_per_partition + bn - 1) // bn),
                (hidden_size + bk - 1) // bk,
                dtype=torch.float32,
            )
            w2_scale_data = torch.ones(
                num_experts,
                (hidden_size + bn - 1) // bn,
                (intermediate_size_per_partition + bk - 1) // bk,
                dtype=torch.float32,
            )
        else:
            w13_scale_data = torch.ones(num_experts, self.moe.w13_num_shards, dtype=torch.float32)
            w2_scale_data = torch.ones(num_experts, dtype=torch.float32)

        w13_sc = torch.nn.Parameter(w13_scale_data, requires_grad=False)
        w2_sc = torch.nn.Parameter(w2_scale_data, requires_grad=False)
        layer.register_parameter(f"w13_{self.weight_scale_name}", w13_sc)
        layer.register_parameter(f"w2_{self.weight_scale_name}", w2_sc)
        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = (
            FusedMoeWeightScaleSupported.BLOCK.value
            if self.block_quant
            else FusedMoeWeightScaleSupported.TENSOR.value
        )
        set_weight_attrs(w13_sc, scale_attrs)
        set_weight_attrs(w2_sc, scale_attrs)
        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def _process_weights_after_loading(self, layer):
        import torch
        if not self.block_quant:
            raise NotImplementedError("ACL FusedMoE FP8 path requires block_quant=True")
        _validate_acl_moe_layer(layer, self.moe, "ACL FusedMoE FP8")
        is_update = bool(getattr(layer, "_acl_moe_packed", False))
        mode = getattr(layer, "_acl_moe_mode", None) if is_update else acl_moe_mode(is_fp8=True)
        _ensure_acl_moe_mode_capable(mode)
        w13_u8 = layer.w13_weight._var if hasattr(layer.w13_weight, "_var") else layer.w13_weight
        w2_u8 = layer.w2_weight._var if hasattr(layer.w2_weight, "_var") else layer.w2_weight
        sc13 = getattr(layer, f"w13_{self.weight_scale_name}")
        sc2 = getattr(layer, f"w2_{self.weight_scale_name}")
        sc13_v = sc13._var if hasattr(sc13, "_var") else sc13
        sc2_v = sc2._var if hasattr(sc2, "_var") else sc2
        if is_update:
            if (int(w13_u8.ndim) != 3 or int(w2_u8.ndim) != 3
                    or int(w13_u8.numel()) == 0 or int(w2_u8.numel()) == 0
                    or int(sc13_v.numel()) == 0 or int(sc2_v.numel()) == 0):
                raise RuntimeError(
                    "ACL FP8 FusedMoE reload requires full non-empty weight and scale tensors "
                    "(partial reload after initial weight release is unsupported)."
                )
        bs = tuple(self.weight_block_size)

        w13_nz, w13_sc = _pack_fp8_moe_weights_nz_nan_safe(w13_u8, sc13_v, mode=mode, block_size=bs, scale_dtype="float32")
        w2_nz, w2_sc = _pack_fp8_moe_weights_nz_nan_safe(w2_u8, sc2_v, mode=mode, block_size=bs, scale_dtype="bfloat16")

        e_dim, h_dim, i_dim = int(w2_u8.shape[0]), int(w2_u8.shape[1]), int(w2_u8.shape[2])
        _install_acl_moe_weights(layer, mode, w13_nz, w13_sc, w2_nz, w2_sc, e_dim, h_dim, i_dim, is_update=is_update)

        dev = layer.w13_weight.device
        layer.w13_weight.data = torch.empty((0,), dtype=torch.uint8, device=dev)
        layer.w2_weight.data = torch.empty((0,), dtype=torch.uint8, device=dev)
        sc13.data = torch.empty((0,), dtype=torch.float32, device=dev)
        sc2.data = torch.empty((0,), dtype=torch.float32, device=dev)
        del w13_u8, w2_u8, sc13_v, sc2_v, sc13, sc2
        jt.gc()

    def _apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        return _acl_moe_apply(layer, x, topk_weights, topk_ids)

    set_attr(cls, "__init__", _init)
    set_attr(cls, "is_monolithic", property(lambda self: False))
    set_attr(cls, "topk_indices_dtype", property(lambda self: None))
    set_attr(cls, "create_weights", _create_weights)
    set_attr(cls, "process_weights_after_loading", _process_weights_after_loading)
    set_attr(cls, "apply", _apply)
    set_attr(module, "_jittor_acl_fp8_moe_patched", True)
    return True


def patch_unquantized_moe_acl(module):
    """Patch UnquantizedFusedMoEMethod on ACL to pack native BF16 experts to FRACTAL_NZ."""
    if getattr(module, "_jittor_acl_unquant_moe_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if jtk is None or not all(
        callable(getattr(jtk, name, None))
        for name in ("acl_pack_moe_weights_nz", "acl_fused_moe_bf16_nz")
    ):
        return False
    cls = getattr(module, "UnquantizedFusedMoEMethod", None)
    if cls is None:
        return False

    orig_init = cls.__init__
    orig_process = cls.process_weights_after_loading
    orig_apply = cls.apply
    orig_supports_eplb = getattr(cls, "supports_eplb", None)
    orig_is_monolithic = getattr(cls, "is_monolithic", None)
    orig_topk_dtype = getattr(cls, "topk_indices_dtype", None)

    def _init(self, moe):
        if _moe_config_acl_eligible(moe):
            super(cls, self).__init__(moe)
            self._acl_moe_eligible = True
            self.unquantized_backend = None
            self.experts_cls = None
            self.moe_kernel = None
            return
        orig_init(self, moe)
        self._acl_moe_eligible = False

    def _supports_eplb(self) -> bool:
        if getattr(self, "_acl_moe_eligible", False):
            return False
        if isinstance(orig_supports_eplb, property) and orig_supports_eplb.fget is not None:
            return bool(orig_supports_eplb.fget(self))
        return False

    def _is_monolithic(self) -> bool:
        if getattr(self, "_acl_moe_eligible", False):
            return False
        if isinstance(orig_is_monolithic, property) and orig_is_monolithic.fget is not None:
            return bool(orig_is_monolithic.fget(self))
        return False

    def _topk_indices_dtype(self):
        if getattr(self, "_acl_moe_eligible", False):
            return None
        if isinstance(orig_topk_dtype, property) and orig_topk_dtype.fget is not None:
            return orig_topk_dtype.fget(self)
        return None

    def _process_weights_after_loading(self, layer):
        if not getattr(self, "_acl_moe_eligible", False):
            return orig_process(self, layer)
        import torch
        super(cls, self).process_weights_after_loading(layer)
        is_update = bool(getattr(layer, "_acl_moe_packed", False))
        w13_param = getattr(layer, "w13_weight", None)
        w2_param = getattr(layer, "w2_weight", None)
        if w13_param is None or w2_param is None:
            raise ValueError("ACL native BF16 MoE requires w13_weight and w2_weight")
        w13_src = getattr(w13_param, "data", w13_param)
        w2_src = getattr(w2_param, "data", w2_param)
        w13_v = w13_src._var if hasattr(w13_src, "_var") else w13_src
        w2_v = w2_src._var if hasattr(w2_src, "_var") else w2_src
        w13_empty = int(w13_v.numel()) == 0
        w2_empty = int(w2_v.numel()) == 0
        if is_update and w13_empty and w2_empty:
            return
        _validate_acl_moe_layer(layer, self.moe, "ACL native BF16 MoE")
        if is_update:
            e_dim = int(layer._acl_num_experts)
            h_dim = int(layer._acl_hidden_size)
            i_dim = int(layer._acl_inter_size)
            mode = getattr(layer, "_acl_moe_mode", "bf16_nz")
            _ensure_acl_moe_mode_capable(mode)
            w13_nz = w13_sc = w2_nz = w2_sc = None
            if not w13_empty:
                if len(w13_v.shape) != 3 or tuple(int(d) for d in w13_v.shape) != (e_dim, 2 * i_dim, h_dim):
                    raise ValueError(
                        f"ACL native BF16 MoE w13 update shape mismatch: expected {(e_dim, 2 * i_dim, h_dim)}, got {tuple(w13_v.shape)}"
                    )
                w13_nz, w13_sc = jtk.acl_pack_moe_weights_nz(w13_v, mode=mode, scale_dtype="float32")
            if not w2_empty:
                if len(w2_v.shape) != 3 or tuple(int(d) for d in w2_v.shape) != (e_dim, h_dim, i_dim):
                    raise ValueError(
                        f"ACL native BF16 MoE w2 update shape mismatch: expected {(e_dim, h_dim, i_dim)}, got {tuple(w2_v.shape)}"
                    )
                w2_nz, w2_sc = jtk.acl_pack_moe_weights_nz(w2_v, mode=mode, scale_dtype="bfloat16")
            _install_acl_moe_weights(layer, mode, w13_nz, w13_sc, w2_nz, w2_sc, e_dim, h_dim, i_dim, is_update=True)
        else:
            if len(w13_v.shape) != 3 or len(w2_v.shape) != 3:
                raise NotImplementedError(
                    f"ACL native BF16 MoE requires 3D weights, got w13={tuple(w13_v.shape)} w2={tuple(w2_v.shape)}"
                )
            e_dim, two_i, h_dim = int(w13_v.shape[0]), int(w13_v.shape[1]), int(w13_v.shape[2])
            e2, h2, i_dim = int(w2_v.shape[0]), int(w2_v.shape[1]), int(w2_v.shape[2])
            if e_dim != e2 or h_dim != h2 or two_i != 2 * i_dim:
                raise NotImplementedError(
                    f"ACL native BF16 MoE weight shape mismatch: w13={tuple(w13_v.shape)} w2={tuple(w2_v.shape)}"
                )
            mode = acl_moe_mode(is_fp8=False)
            _ensure_acl_moe_mode_capable(mode)
            w13_nz, w13_sc = jtk.acl_pack_moe_weights_nz(w13_v, mode=mode, scale_dtype="float32")
            w2_nz, w2_sc = jtk.acl_pack_moe_weights_nz(w2_v, mode=mode, scale_dtype="bfloat16")
            _install_acl_moe_weights(layer, mode, w13_nz, w13_sc, w2_nz, w2_sc, e_dim, h_dim, i_dim, is_update=False)

        dev13 = getattr(w13_param, "_acl_orig_device", getattr(w13_param, "device", None))
        dt13 = getattr(w13_param, "_acl_orig_dtype", getattr(w13_param, "dtype", torch.bfloat16))
        dev2 = getattr(w2_param, "_acl_orig_device", getattr(w2_param, "device", dev13))
        dt2 = getattr(w2_param, "_acl_orig_dtype", getattr(w2_param, "dtype", dt13))
        _install_reload_weight_loaders(layer, w13_param, w2_param, e_dim, h_dim, i_dim, dt13, dev13, dt2, dev2)
        keep_raw = os.environ.get("JITTOR_ACL_MOE_KEEP_RAW_WEIGHTS", "0") == "1"
        if not keep_raw:
            if not w13_empty and hasattr(w13_param, "data"):
                w13_param.data = torch.empty((0,), dtype=dt13, device=dev13)
            if not w2_empty and hasattr(w2_param, "data"):
                w2_param.data = torch.empty((0,), dtype=dt2, device=dev2)
            del w13_v, w2_v, w13_src, w2_src, w13_param, w2_param
            jt.gc()

    def _apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if getattr(layer, "_acl_moe_packed", False):
            return _acl_moe_apply(layer, x, topk_weights, topk_ids)
        return orig_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

    set_attr(cls, "__init__", _init)
    set_attr(cls, "supports_eplb", property(_supports_eplb))
    set_attr(cls, "is_monolithic", property(_is_monolithic))
    set_attr(cls, "topk_indices_dtype", property(_topk_indices_dtype))
    set_attr(cls, "process_weights_after_loading", _process_weights_after_loading)
    set_attr(cls, "apply", _apply)
    set_attr(module, "_jittor_acl_unquant_moe_patched", True)
    return True


def patch_fused_topk_acl(module):
    """Accelerate standard softmax+topk+renorm router with Core CANN MoeGatingTopKSoftmaxV2."""
    if getattr(module, "_jittor_acl_topk_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if jtk is None or not callable(getattr(jtk, "acl_moe_gating_topk_softmax", None)):
        return False
    orig = getattr(module, "fused_topk", None)
    if orig is None:
        return False

    def acl_fused_topk(
        hidden_states,
        gating_output,
        topk: int,
        renormalize: bool,
        indices_type=None,
        scoring_func: str = "softmax",
        **kwargs,
    ):
        import torch
        gv = gating_output._var if hasattr(gating_output, "_var") else gating_output
        if scoring_func != "softmax" or kwargs or int(gv.shape[0]) == 0:
            return orig(
                hidden_states, gating_output, topk, renormalize,
                indices_type=indices_type, scoring_func=scoring_func, **kwargs,
            )
        wt, idx = jtk.acl_moe_gating_topk_softmax(gv, int(topk), bool(renormalize))
        t_wt = torch.Tensor(wt)
        t_idx = torch.Tensor(idx)
        if indices_type is not None and t_idx.dtype != indices_type:
            t_idx = t_idx.to(dtype=indices_type)
        return t_wt, t_idx, t_idx

    set_attr(module, "fused_topk", acl_fused_topk)
    set_attr(module, "_jittor_acl_topk_patched", True)
    return True


_DEFER_GATE_STACK: list[list] = []


def patch_shared_experts_acl(module):
    """Disable multi-stream SharedExperts overlap on ACL and support fused gate+add."""
    cls = getattr(module, "SharedExperts", None)
    if cls is None or getattr(cls, "_jittor_acl_se_patched", False):
        return False
    if not _acl_active(jt):
        return False

    orig_init = cls.__init__
    orig_order = cls._determine_shared_experts_order
    orig_forward = cls.forward
    SharedExpertsOrder = getattr(module, "SharedExpertsOrder", None)

    def acl_se_init(self, *args, **kwargs):
        import vllm.envs as envs
        prev = getattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
        envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM = True
        try:
            orig_init(self, *args, **kwargs)
        finally:
            envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM = prev
        self._stream = None
        layer = getattr(self, "_layer", None)
        verified_mlps = (
            "Qwen2MoeMLP", "Qwen3MoeMLP", "Qwen3NextMLP",
            "Qwen3_5MoeMLP", "Qwen4MoeMLP", "Qwen4ExpMLP",
        )
        down_proj = getattr(layer, "down_proj", None) if layer is not None else None
        self._acl_has_deferrable_gate = (
            layer is not None
            and type(layer).__name__ in verified_mlps
            and getattr(layer, "expert_gate", None) is not None
            and hasattr(layer, "gate_up_proj")
            and hasattr(layer, "act_fn")
            and down_proj is not None
            and not getattr(down_proj, "reduce_results", False)
            and type(layer).forward.__name__ == "forward"
        )

    def acl_se_order(self, hidden_states):
        res = orig_order(self, hidden_states)
        if SharedExpertsOrder is not None and res == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED:
            return SharedExpertsOrder.NO_OVERLAP
        return res

    def acl_se_forward(self, shared_experts_input, order):
        if (_DEFER_GATE_STACK
                and _DEFER_GATE_STACK[-1][0] is self
                and getattr(self, "_acl_has_deferrable_gate", False)
                and os.environ.get("JITTOR_VLLM_ACL_FUSED_SHARED_GATE", "1") != "0"):
            experts_order = self._determine_shared_experts_order(shared_experts_input)
            if order != experts_order:
                return None
            m = self._layer
            gate_up = m.gate_up_proj(shared_experts_input)
            if isinstance(gate_up, tuple):
                gate_up = gate_up[0]
            h = m.act_fn(gate_up)
            raw_out = m.down_proj(h)
            if isinstance(raw_out, tuple):
                raw_out = raw_out[0]
            gate_logit = m.expert_gate(shared_experts_input)
            if isinstance(gate_logit, tuple):
                gate_logit = gate_logit[0]
            self._output[self._output_idx] = raw_out
            _DEFER_GATE_STACK[-1][1] = gate_logit
            return None
        return orig_forward(self, shared_experts_input, order)

    set_attr(cls, "__init__", acl_se_init)
    set_attr(cls, "_determine_shared_experts_order", acl_se_order)
    set_attr(cls, "forward", acl_se_forward)
    set_attr(cls, "_jittor_acl_se_patched", True)
    return True


def patch_moe_runner_acl(module):
    """Fuse shared_expert sigmoid(gate) * shared + routed into Core AscendC kernel on ACL."""
    cls = getattr(module, "MoERunner", None)
    if cls is None or getattr(cls, "_jittor_acl_moe_runner_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if jtk is None or not callable(getattr(jtk, "acl_moe_add_gated_shared", None)):
        return False
    orig_fwd = cls.forward
    _unpack = getattr(module, "_unpack", None)
    if _unpack is None:
        return False

    def acl_moe_runner_forward(
        self, hidden_states, router_logits, input_ids=None, shared_experts_input=None
    ):
        se = getattr(self, "shared_experts", None)
        can_fuse = (
            os.environ.get("JITTOR_VLLM_ACL_FUSED_SHARED_GATE", "1") != "0"
            and se is not None
            and getattr(se, "_acl_has_deferrable_gate", False)
            and not getattr(self, "_fused_output_is_reduced", True)
            and float(getattr(self, "routed_scaling_factor", 1.0)) == 1.0
            and not self.moe_config.is_sequence_parallel
            and not self.do_naive_dispatch_combine
            and int(self.moe_config.pcp_size) == 1
            and not getattr(self, "has_routed_output_transform", False)
            and not any(frame[0] is se for frame in _DEFER_GATE_STACK)
        )
        if not can_fuse:
            need_sentinel = (se is not None and any(frame[0] is se for frame in _DEFER_GATE_STACK))
            if need_sentinel:
                _DEFER_GATE_STACK.append([None, None])
            try:
                return orig_fwd(
                    self, hidden_states, router_logits,
                    input_ids=input_ids, shared_experts_input=shared_experts_input,
                )
            finally:
                if need_sentinel:
                    _DEFER_GATE_STACK.pop()
        import torch
        if shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)
        hidden_states, og_pre, og_post = self._maybe_pad_hidden_states(shared_experts_input, hidden_states)
        frame = [se, None]
        _DEFER_GATE_STACK.append(frame)
        try:
            result = self._forward_entry(
                hidden_states, router_logits, shared_experts_input, input_ids,
                self._encode_layer_name(),
                self.moe_config.hidden_dim_unpadded if self._quant_method.has_unpadded_output else 0,
            )
            gate_logit = frame[1]
        finally:
            _DEFER_GATE_STACK.pop()

        shared_output, fused_output = _unpack(result)
        if og_pre is not None:
            fused_output = fused_output[..., :og_pre]
        fused_output_is_reduced = self._fused_output_is_reduced
        fused_output, fused_output_is_reduced = self._maybe_reduce_routed_output_before_transform(
            fused_output, fused_output_is_reduced
        )
        shared_output = self._maybe_reduce_shared_expert_output(shared_output, fused_output_is_reduced)
        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(shared_output, fused_output)
        fused_output = self.apply_routed_output_transform(fused_output)

        if shared_output is not None:
            if (gate_logit is not None
                    and shared_output.dtype == torch.bfloat16
                    and fused_output.dtype == torch.bfloat16
                    and gate_logit.dtype == torch.bfloat16
                    and shared_output.ndim == 2
                    and fused_output.shape == shared_output.shape
                    and gate_logit.ndim == 2
                    and gate_logit.shape[0] == shared_output.shape[0]
                    and gate_logit.shape[1] == 1):
                rv = fused_output._var if hasattr(fused_output, "_var") else fused_output
                sv = shared_output._var if hasattr(shared_output, "_var") else shared_output
                gv = gate_logit._var if hasattr(gate_logit, "_var") else gate_logit
                out_v = jtk.acl_moe_add_gated_shared(rv, sv, gv)
                result = torch.Tensor(out_v) if hasattr(fused_output, "_var") else out_v
            elif gate_logit is not None:
                import torch.nn.functional as F
                result = F.sigmoid(gate_logit) * shared_output + fused_output
            else:
                result = shared_output + fused_output
        else:
            result = fused_output
        result = self._maybe_reduce_final_output(result, og_post, fused_output_is_reduced)
        return self._maybe_add_zero_expert_output(result)

    set_attr(cls, "forward", acl_moe_runner_forward)
    set_attr(cls, "_jittor_acl_moe_runner_patched", True)
    return True


PATCHES = {
    "vllm.model_executor.layers.fused_moe.runner.shared_experts": patch_shared_experts_acl,
    "vllm.model_executor.layers.fused_moe.runner.moe_runner": patch_moe_runner_acl,
    "vllm.model_executor.layers.quantization.fp8": patch_fp8_moe_acl,
    "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method": patch_unquantized_moe_acl,
    "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce": patch_fused_topk_acl,
    "vllm.model_executor.layers.fused_moe.router.fused_topk_router": patch_fused_topk_acl,
}
