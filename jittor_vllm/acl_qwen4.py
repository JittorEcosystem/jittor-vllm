"""Qwen4-35B-A3B-FP8 (Qwen4MoeForConditionalGeneration) registration & ACL integration.

Wires together:
  - qwen4_moe -> Qwen4ExpConfig config alias + Qwen4MoeForConditionalGeneration registry
  - vllm.models.qwen4_exp.__getattr__ -> .amd.model / .amd.mtp on ACL
  - Qwen4ExpQSAFlashAttentionBackend / Impl on ACL:
      * 5D contiguous [2, num_blocks, block_size, num_kv_heads, head_size] KV cache
      * Dense CANN FIA fast path when all requests have seq_len <= indexer_budget (2048)
      * Sparse CANN LightningIndexer + 40-AIV gather + FIA when seq_len > indexer_budget
"""
from __future__ import annotations

import os
import weakref
from ._guards import host_numpy
import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active

_ACL_UNPOPULATED_TOPK_REFS: dict[int, weakref.ref] = {}


def patch_qwen4_config_registry(module):
    if getattr(module, "_jittor_acl_qwen4_cfg_patched", False):
        return False
    if not _acl_active(jt):
        return False
    reg = getattr(module, "_CONFIG_REGISTRY", None)
    if not isinstance(reg, dict):
        return False
    if "qwen4_moe" not in reg:
        from vllm.models.qwen4_exp.config import Qwen4ExpConfig

        class Qwen4MoeConfig(Qwen4ExpConfig):
            model_type = "qwen4_moe"

            @classmethod
            def from_dict(cls, config_dict, **kwargs):
                cfg = dict(config_dict, model_type="qwen4_exp")
                for section in ("text", "vision"):
                    key = f"{section}_config"
                    if isinstance(cfg.get(key), dict):
                        cfg[key] = dict(cfg[key], model_type=f"qwen4_exp_{section}")
                return Qwen4ExpConfig.from_dict(cfg, **kwargs)

        reg["qwen4_moe"] = Qwen4MoeConfig
    set_attr(module, "_jittor_acl_qwen4_cfg_patched", True)
    return True


def patch_qwen4_model_config_map(module):
    if getattr(module, "_jittor_acl_qwen4_cfgmap_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cmap = getattr(module, "MODELS_CONFIG_MAP", None)
    if isinstance(cmap, dict) and "Qwen4ExpForConditionalGeneration" in cmap:
        cmap.setdefault(
            "Qwen4MoeForConditionalGeneration",
            cmap["Qwen4ExpForConditionalGeneration"],
        )
    set_attr(module, "_jittor_acl_qwen4_cfgmap_patched", True)
    return True


def patch_qwen4_model_registry(module):
    if getattr(module, "_jittor_acl_qwen4_reg_patched", False):
        return False
    if not _acl_active(jt):
        return False
    mm = getattr(module, "_MULTIMODAL_MODELS", None)
    if isinstance(mm, dict) and "Qwen4MoeForConditionalGeneration" not in mm:
        mm["Qwen4MoeForConditionalGeneration"] = (
            "vllm.models.qwen4_exp",
            "Qwen4ExpForConditionalGeneration",
        )
    reg = getattr(module, "ModelRegistry", None)
    models_dict = getattr(reg, "models", None)
    if isinstance(models_dict, dict) and "Qwen4ExpForConditionalGeneration" in models_dict:
        models_dict.setdefault(
            "Qwen4MoeForConditionalGeneration",
            models_dict["Qwen4ExpForConditionalGeneration"],
        )
    set_attr(module, "_jittor_acl_qwen4_reg_patched", True)
    return True


def patch_qwen4_pkg_getattr(module):
    if getattr(module, "_jittor_acl_qwen4_pkg_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "__getattr__", None)
    if orig is None:
        return False

    def acl_getattr(name: str):
        if name in (
            "Qwen4ExpForCausalLM",
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpMTP",
        ):
            from vllm.models.qwen4_exp.amd.model import (
                Qwen4ExpForCausalLM,
                Qwen4ExpForConditionalGeneration,
            )
            from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP

            return {
                "Qwen4ExpForCausalLM": Qwen4ExpForCausalLM,
                "Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGeneration,
                "Qwen4ExpMTP": Qwen4ExpMTP,
            }[name]
        return orig(name)

    set_attr(module, "__getattr__", acl_getattr)
    set_attr(module, "_jittor_acl_qwen4_pkg_patched", True)
    return True


def _acl_qsa_mfia_max_len(hq: int) -> int:
    """Resolve masked FA_V2 max KV length shared by fresh prefill and Path 2b."""
    default_mfia_max = 65536 if int(hq) <= 4 else 36864
    try:
        val = int(os.environ.get("JITTOR_VLLM_ACL_QSA_MASKED_FIA_MAX_LEN", str(default_mfia_max)))
    except ValueError:
        val = default_mfia_max
    # Clamp to the single-buffer blk513->mask UB capacity (131072 bytes < 192 KiB).
    return max(0, min(val, 131072))


def patch_qwen4_qsa_backend(module):
    """Enable Qwen4ExpQSAFlashAttentionBackend/Impl on ACL with 5D contiguous KV & dense-FIA fast path."""
    if getattr(module, "_jittor_acl_qsa_backend_patched", False):
        return False
    if not _acl_active(jt):
        return False
    try:
        import jittor.kernels as _jtk
    except Exception:
        return False
    if not all(
        callable(getattr(_jtk, name, None))
        for name in ("acl_flash_attention", "acl_fused_infer_attention")
    ):
        return False

    backend_cls = getattr(module, "Qwen4ExpQSAFlashAttentionBackend", None)
    impl_cls = getattr(module, "Qwen4ExpQSAFlashAttentionImpl", None)
    attn_cls = getattr(module, "Qwen4ExpQSAAttention", None)
    if backend_cls is None or impl_cls is None or attn_cls is None:
        return False

    # 1. Use 5D contiguous [2, num_blocks, block_size, num_kv_heads, head_size] KV cache on ACL
    @staticmethod
    def acl_get_kv_cache_shape(num_blocks: int, block_size: int, num_kv_heads: int, head_size: int, cache_dtype_str: str = "auto"):
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    set_attr(backend_cls, "get_kv_cache_shape", acl_get_kv_cache_shape)
    # CANN 8.5 IncreFlashAttention enforces blockSize <= 512 (multiples of 16).
    set_attr(backend_cls, "get_supported_kernel_block_sizes", staticmethod(lambda: [16, 32, 64, 128, 256, 512]))

    # 2. Avoid FlashAttention availability check inside __init__ on ACL
    orig_impl_init = impl_cls.__init__

    def acl_impl_init(self, *args, **kwargs):
        orig_avail = module.is_flash_attn_varlen_func_available
        try:
            module.is_flash_attn_varlen_func_available = lambda: True
            orig_impl_init(self, *args, **kwargs)
        finally:
            module.is_flash_attn_varlen_func_available = orig_avail

    set_attr(impl_cls, "__init__", acl_impl_init)

    # 3. 5D KV cache update using native ACL acl_kv_cache_scatter_5d
    orig_do_kv_cache_update = getattr(impl_cls, "do_kv_cache_update", None)

    def _is_mtp_qsa_layer(layer) -> bool:
        if layer is None:
            return False
        if bool(getattr(layer, "_acl_is_mtp", False)):
            return True
        idx = getattr(layer, "indexer", None)
        if idx is not None and bool(getattr(idx, "skip_topk", False)):
            return True
        lname = str(getattr(layer, "layer_name", "") or "").lower()
        return ("mtp" in lname.split(".") or ".mtp" in lname or lname.startswith("mtp"))

    def _is_valid_kv512_storage(kv_cache) -> bool:
        if kv_cache is None or getattr(kv_cache, "ndim", 0) != 5:
            return False
        nb = int(kv_cache.shape[1])
        bsz = int(kv_cache.shape[2])
        if not (int(kv_cache.shape[0]) == 2 and nb > 0 and bsz > 0
                and int(kv_cache.shape[3]) == 1 and int(kv_cache.shape[4]) == 256):
            return False
        dt = str(getattr(kv_cache, "dtype", "")).removeprefix("torch.")
        if dt != "bfloat16":
            return False
        kv_v = kv_cache._var if hasattr(kv_cache, "_var") else kv_cache
        if hasattr(kv_v, "_storage_is_contiguous") and not kv_v._storage_is_contiguous():
            return False
        if hasattr(kv_v, "_storage_offset") and int(kv_v._storage_offset()) != 0:
            return False
        if hasattr(kv_v, "numel") and int(kv_v.numel()) != 2 * nb * bsz * 256:
            return False
        return True

    def _use_native_kv512(kv_cache, layer=None):
        prev = getattr(kv_cache, "_acl_kv512_layout", None)
        if prev is not None:
            if bool(prev):
                if not _is_valid_kv512_storage(kv_cache):
                    raise ValueError(
                        "Native KV512 cache requires contiguous offset-0 bfloat16 "
                        f"[2, NB, BS, 1, 256] storage, got shape={getattr(kv_cache, 'shape', None)} "
                        f"dtype={getattr(kv_cache, 'dtype', None)}"
                    )
                return True
            return False
        if os.environ.get("JITTOR_VLLM_ACL_QSA_KV512_CACHE", "1") == "0":
            return False
        if not callable(getattr(_jtk, "acl_sparse_flash_attention", None)):
            return False
        if not _is_valid_kv512_storage(kv_cache):
            return False
        if layer is not None:
            if _is_mtp_qsa_layer(layer):
                return False
            if int(getattr(getattr(layer, "indexer", None), "compress_ratio", 4)) != 4:
                return False
        return True

    def acl_do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
            from .triton_attn import _CAPTURED_SIDE_EFFECTS, _record_captured_side_effect
            n = min(int(key.shape[0]), int(slot_mapping.shape[0]))
            if n > 0:
                k_in = key if int(key.shape[0]) == n else key[:n]
                v_in = value if int(value.shape[0]) == n else value[:n]
                sm_in = slot_mapping if int(slot_mapping.shape[0]) == n else slot_mapping[:n]
                if _use_native_kv512(kv_cache, layer):
                    try:
                        kv_cache._acl_kv512_layout = True
                    except Exception:
                        pass
                    from .acl_qwen4_qsa import acl_qsa_scatter_kv512, _CACHE_DEP_TOKENS
                    nb, bsz = int(kv_cache.shape[1]), int(kv_cache.shape[2])
                    kv_512 = kv_cache.reshape(nb, bsz, 1, 512)
                    if _CAPTURED_SIDE_EFFECTS is not None:
                        _, tok = acl_qsa_scatter_kv512(kv_512, sm_in, k_in, v_in, emit_token=True)
                        _CACHE_DEP_TOKENS[id(kv_cache)] = tok
                    else:
                        _CACHE_DEP_TOKENS.pop(id(kv_cache), None)
                        acl_qsa_scatter_kv512(kv_512, sm_in, k_in, v_in)
                    return
                try:
                    kv_cache._acl_kv512_layout = False
                except Exception:
                    pass
                from .acl_serving_kernels import acl_kv_cache_scatter_5d
                if _CAPTURED_SIDE_EFFECTS is not None:
                    from .acl_qwen4_qsa import _CACHE_DEP_TOKENS
                    _, tok = acl_kv_cache_scatter_5d(kv_cache, sm_in, k_in, v_in, emit_token=True)
                    _record_captured_side_effect(tok)
                    _CACHE_DEP_TOKENS[id(kv_cache)] = tok
                else:
                    acl_kv_cache_scatter_5d(kv_cache, sm_in, k_in, v_in)
            return
        if orig_do_kv_cache_update is not None:
            return orig_do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping)
        from vllm import _custom_ops as vllm_ops
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        vllm_ops.reshape_and_cache_flash(
            key, value, key_cache, value_cache, slot_mapping,
            self.kv_cache_dtype, layer._k_scale, layer._v_scale,
        )

    set_attr(impl_cls, "do_kv_cache_update", acl_do_kv_cache_update)

    # 3b. Attach CPU seq_lens / query_start_loc to FlashAttentionMetadata for zero-sync ACL FIA
    builder_cls = backend_cls.get_builder_cls()
    if builder_cls is not None and not getattr(builder_cls, "_jittor_acl_qsa_meta_patched", False):
        orig_b_build = builder_cls.build
        def acl_fa_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            meta = orig_b_build(self, common_prefix_len, common_attn_metadata, fast_build=fast_build)
            if _acl_active(jt) and meta is not None:
                _spec = getattr(self, "kv_cache_spec", None)
                if _spec is not None and not getattr(meta, "block_size", 0):
                    meta.block_size = int(getattr(_spec, "block_size", 0))
                n_req = int(common_attn_metadata.num_reqs)
                n_tok = int(common_attn_metadata.num_actual_tokens)
                _vc = getattr(self, "vllm_config", None)
                _sched = getattr(_vc, "scheduler_config", None) if _vc is not None else None
                _is_async_spec = (
                    _vc is None
                    or (bool(getattr(_sched, "async_scheduling", False))
                        and getattr(_vc, "speculative_config", None) is not None)
                )
                sl_exact = getattr(common_attn_metadata, "_seq_lens_cpu", None)
                if sl_exact is not None and not getattr(sl_exact, "is_cuda", False):
                    sl_t = tuple(int(v) for v in host_numpy(sl_exact[:n_req]).reshape(-1).tolist())
                    if len(sl_t) == n_req and all(v > 0 for v in sl_t):
                        meta._jittor_acl_seq_lens_exact = sl_t
                        meta._jittor_acl_seq_lens_upper = sl_t
                if not hasattr(meta, "_jittor_acl_seq_lens_upper"):
                    sl_ub = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
                    if sl_ub is not None and not getattr(sl_ub, "is_cuda", False):
                        sl_t = tuple(int(v) for v in host_numpy(sl_ub[:n_req]).reshape(-1).tolist())
                        if len(sl_t) == n_req and all(v > 0 for v in sl_t):
                            meta._jittor_acl_seq_lens_upper = sl_t
                            if not _is_async_spec:
                                meta._jittor_acl_seq_lens_exact = sl_t
                qs_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
                if qs_cpu is not None and not getattr(qs_cpu, "is_cuda", False):
                    qs_t = tuple(int(v) for v in host_numpy(qs_cpu[:n_req + 1]).reshape(-1).tolist())
                    if (len(qs_t) == n_req + 1 and qs_t[0] == 0 and qs_t[-1] == n_tok
                            and all(qs_t[i + 1] > qs_t[i] for i in range(n_req))):
                        meta._jittor_acl_query_start_loc_cpu = qs_t
            return meta
        set_attr(builder_cls, "build", acl_fa_build)
        set_attr(builder_cls, "_jittor_acl_qsa_meta_patched", True)

    _qsa_step_invariants = {}
    _qsa_prefill_cache = {}

    class _SingleDenseMeta:
        __slots__ = (
            "num_actual_tokens",
            "max_query_len",
            "max_seq_len",
            "_jittor_acl_uniform_prefill",
            "_jittor_acl_seq_lens_exact",
            "_jittor_acl_query_start_loc_cpu",
        )

        def __init__(self, length: int):
            self.num_actual_tokens = length
            self.max_query_len = length
            self.max_seq_len = length
            self._jittor_acl_uniform_prefill = (1, length)
            self._jittor_acl_seq_lens_exact = (length,)
            self._jittor_acl_query_start_loc_cpu = (0, length)

    def _run_fresh_dense_batch(spans, query, key, value, kv_cache, output, scale):
        """Run causal dense FIA on a list of (s0, e0, length) fresh slices using 1 batched TND call when len > 1."""
        import torch as _torch
        from .triton_attn import _acl_prefill_attention, _get_acl_causal_mask
        if not spans:
            return True
        if len(spans) == 1:
            s0, e0, Lr = spans[0]
            q_r = query[s0:e0].contiguous() if s0 > 0 else query[s0:e0]
            k_r = key[s0:e0].contiguous() if s0 > 0 else key[s0:e0]
            v_r = value[s0:e0].contiguous() if s0 > 0 else value[s0:e0]
            res_r = _acl_prefill_attention(
                q_r, k_r, v_r, kv_cache, _SingleDenseMeta(Lr),
                scale, _qsa_prefill_cache,
            )
            if res_r is None:
                return False
            output[s0:e0].copy_(res_r)
            return True
        dt = str(query.dtype)
        hd = int(query.shape[2])
        if (("bfloat16" not in dt and "float16" not in dt)
                or hd not in (64, 128, 192, 256)
                or os.environ.get("JITTOR_VLLM_ACL_TND_PREFILL", "1") == "0"):
            for s0, e0, Lr in spans:
                q_r = query[s0:e0].contiguous() if s0 > 0 else query[s0:e0]
                k_r = key[s0:e0].contiguous() if s0 > 0 else key[s0:e0]
                v_r = value[s0:e0].contiguous() if s0 > 0 else value[s0:e0]
                res_r = _acl_prefill_attention(
                    q_r, k_r, v_r, kv_cache, _SingleDenseMeta(Lr),
                    scale, _qsa_prefill_cache,
                )
                if res_r is None:
                    return False
                output[s0:e0].copy_(res_r)
            return True
        from jittor.kernels import acl_fused_infer_attention
        from .acl_qwen4_qsa import _as_jt
        contig = all(spans[i][0] == spans[i - 1][1] for i in range(1, len(spans)))
        if contig:
            fs0, fe0 = spans[0][0], spans[-1][1]
            q_f = _as_jt(query[fs0:fe0]).contiguous()
            k_f = _as_jt(key[fs0:fe0]).contiguous()
            v_f = _as_jt(value[fs0:fe0]).contiguous()
        else:
            q_f = jt.concat([_as_jt(query[s0:e0]) for s0, e0, _ in spans], dim=0)
            k_f = jt.concat([_as_jt(key[s0:e0]) for s0, e0, _ in spans], dim=0)
            v_f = jt.concat([_as_jt(value[s0:e0]) for s0, e0, _ in spans], dim=0)
        cu_f = []
        acc_f = 0
        for _, _, Lr in spans:
            acc_f += Lr
            cu_f.append(acc_f)
        o_f = acl_fused_infer_attention(
            int(query.shape[1]), int(key.shape[1]), float(scale),
            layout="TND", sparse_mode=3,
            actual_seq_lengths=cu_f, actual_seq_lengths_kv=cu_f,
        )(q_f, k_f, v_f, atten_mask=_get_acl_causal_mask(2048))
        o_f_t = _torch.Tensor(o_f)
        if contig:
            output[fs0:fe0].copy_(o_f_t)
        else:
            off_f = 0
            for s0, e0, Lr in spans:
                output[s0:e0].copy_(o_f_t[off_f : off_f + Lr])
                off_f += Lr
        return True

    # 4. Forward QSA: dense CANN FIA fast path when max_seq_len <= budget, else sparse!
    def acl_forward_qsa(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        output_scale=None,
        output_block_scale=None,
    ):
        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return output
        if kv_cache.ndim == 5:
            key_cache, value_cache = kv_cache[0], kv_cache[1]
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
            key_cache = key_cache.contiguous()
            value_cache = value_cache.contiguous()

        budget = int(getattr(getattr(layer, "indexer", None), "token_topk", 2048))
        max_seq_len = int(getattr(attn_metadata, "max_seq_len", budget + 1))
        native_kv512 = _use_native_kv512(kv_cache, layer)
        from .acl_qwen4_qsa import (
            acl_qsa_sparse_paged_attention,
            acl_qsa_sfa_kv512,
            acl_qsa_pack_kv512_paged,
            acl_qsa_unpack_kv512_paged,
            acl_qsa_dense_blk513,
            acl_qsa_sparse_masked_fia_prefill,
            _acl_qsa_sfa_block_bucket,
            _get_qsa_arange1_i32,
            _get_sfa_bt_id,
            _as_jt,
            _CACHE_DEP_TOKENS,
        )
        dep_tok = _CACHE_DEP_TOKENS.get(id(kv_cache))
        max_q = int(getattr(attn_metadata, "max_query_len", 0))
        B_req = int(attn_metadata.seq_lens.numel())
        BS_kv = int(key_cache.shape[1])

        # Fast path for max_seq_len <= budget (dense regime)
        if max_seq_len <= budget and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
            import torch as _torch
            if native_kv512:
                kv_512_native = _as_jt(kv_cache).reshape(int(kv_cache.shape[1]), int(kv_cache.shape[2]), 1, 512)
                if max_q == 1 and B_req == num_tokens:
                    # Zero-copy direct native [K,V]-512 SFA! (ZERO drop_mask, ZERO _bkt bucket!)
                    sl_j = _as_jt(attn_metadata.seq_lens).int32()
                    bt_j = _as_jt(attn_metadata.block_table).int32()
                    _dblk_ent = getattr(attn_metadata, "_acl_qsa_dense_blk513", None)
                    if (isinstance(_dblk_ent, tuple) and len(_dblk_ent) == 3
                            and _dblk_ent[0] == id(sl_j) and _dblk_ent[1] is sl_j):
                        dblk = _dblk_ent[2]
                    else:
                        dblk = acl_qsa_dense_blk513(sl_j, out_w=513, compress_ratio=4)
                        try:
                            attn_metadata._acl_qsa_dense_blk513 = (id(sl_j), sl_j, dblk)
                        except Exception:
                            pass
                    aq_dec = _get_qsa_arange1_i32(B_req)
                    o_dec = acl_qsa_sfa_kv512(
                        _as_jt(query[:num_tokens]), kv_512_native, dblk,
                        bt_j, aq_dec, sl_j, self.scale, compress_ratio=4,
                        kv_layout="PA_BSND", dep_tok=dep_tok,
                    )
                    output[:num_tokens].copy_(_torch.Tensor(o_dec))
                    return output
                # Prefill or mixed with native_kv512: fresh prefills use dense FIA; mixed splits fresh + direct SFA!
                sl_ex = getattr(attn_metadata, "_jittor_acl_seq_lens_exact", None)
                qsl_ex = getattr(attn_metadata, "_jittor_acl_query_start_loc_cpu", None)
                _all_fresh = (
                    sl_ex is not None and qsl_ex is not None
                    and len(sl_ex) == B_req and len(qsl_ex) == B_req + 1
                    and qsl_ex[0] == 0 and qsl_ex[-1] == num_tokens
                    and all((qsl_ex[r + 1] - qsl_ex[r] == sl_ex[r] and sl_ex[r] > 0) for r in range(B_req))
                )
                if _all_fresh:
                    from .triton_attn import _acl_prefill_attention
                    if len(_qsa_prefill_cache) > 8:
                        _qsa_prefill_cache.clear()
                    res = _acl_prefill_attention(
                        query[:num_tokens], key[:num_tokens], value[:num_tokens],
                        kv_cache, attn_metadata, self.scale, _qsa_prefill_cache,
                    )
                    if res is not None:
                        output[:num_tokens].copy_(res)
                        return output
                # Mixed / chunked prefill in dense regime: batch all fresh reqs in 1 TND FIA, non-fresh -> direct native SFA!
                if (sl_ex is not None and qsl_ex is not None
                        and len(sl_ex) == B_req and len(qsl_ex) == B_req + 1
                        and qsl_ex[0] == 0 and qsl_ex[-1] == num_tokens):
                    fresh_spans = []
                    nonfresh_reqs = []
                    for r in range(B_req):
                        s0, e0 = int(qsl_ex[r]), int(qsl_ex[r + 1])
                        ql_r = e0 - s0
                        Lr = int(sl_ex[r])
                        if ql_r == Lr and Lr > 0:
                            fresh_spans.append((s0, e0, Lr))
                        else:
                            nonfresh_reqs.append((r, s0, e0, ql_r, Lr))
                    _ok = _run_fresh_dense_batch(fresh_spans, query, key, value, kv_cache, output, self.scale)
                    if _ok:
                        if nonfresh_reqs:
                            q_nf = jt.concat([_as_jt(query[s0:e0]) for _, s0, e0, _, _ in nonfresh_reqs], dim=0)
                            r_idx = jt.array([r for r, _, _, _, _ in nonfresh_reqs], dtype="int32")
                            bt_nf = _as_jt(attn_metadata.block_table).int32()[r_idx]
                            sl_nf = _as_jt(attn_metadata.seq_lens).int32()[r_idx]
                            aq_list = []
                            cum = 0
                            for _, _, _, ql_r, _ in nonfresh_reqs:
                                cum += ql_r
                                aq_list.append(cum)
                            aq_nf = jt.array(aq_list, dtype="int32")
                            sl_tok_list = []
                            for _, _, _, ql_r, Lr in nonfresh_reqs:
                                for _k in range(ql_r):
                                    sl_tok_list.append(Lr)
                            dblk_nf = acl_qsa_dense_blk513(jt.array(sl_tok_list, dtype="int32"), out_w=513, compress_ratio=4)
                            o_nf = acl_qsa_sfa_kv512(
                                q_nf, kv_512_native, dblk_nf, bt_nf, aq_nf, sl_nf,
                                self.scale, compress_ratio=4, kv_layout="PA_BSND", dep_tok=dep_tok,
                            )
                            o_nf_t = _torch.Tensor(o_nf)
                            off = 0
                            for _, s0, e0, ql_r, _ in nonfresh_reqs:
                                output[s0:e0].copy_(o_nf_t[off : off + ql_r])
                                off += ql_r
                        return output
                # Ultimate fallback for native_kv512 dense mixed: direct native SFA for whole batch
                qsl_t = getattr(attn_metadata, "query_start_loc", None)
                if qsl_t is not None and int(qsl_t.numel()) == B_req + 1:
                    bt_j = _as_jt(attn_metadata.block_table).int32()
                    sl_j = _as_jt(attn_metadata.seq_lens).int32()
                    aq_mix = _as_jt(qsl_t[1:]).int32()
                    t2r_j = _as_jt(token_to_req[:num_tokens]).int32()
                    dblk_all = acl_qsa_dense_blk513(sl_j[t2r_j], out_w=513, compress_ratio=4)
                    o_mix = acl_qsa_sfa_kv512(
                        _as_jt(query[:num_tokens]), kv_512_native, dblk_all,
                        bt_j, aq_mix, sl_j, self.scale, compress_ratio=4,
                        kv_layout="PA_BSND", dep_tok=dep_tok,
                    )
                    output[:num_tokens].copy_(_torch.Tensor(o_mix))
                    return output
            else:
                # Legacy 5D separate K/V layout: CANN IFA/FIA
                from .triton_attn import (
                    _acl_decode_attention,
                    _acl_prefill_attention,
                    _decode_invariants,
                )
                if max_q == 1 and B_req == num_tokens:
                    bsz = int(kv_cache.shape[2])
                    ik = (id(attn_metadata), bsz)
                    ent = _qsa_step_invariants.get(ik)
                    if ent is not None and ent[0] is attn_metadata:
                        inv = ent[1]
                    else:
                        inv = _decode_invariants(
                            attn_metadata.seq_lens,
                            attn_metadata.block_table,
                            bsz,
                            max_seq_len=max_seq_len,
                        )
                        if len(_qsa_step_invariants) > 8:
                            _qsa_step_invariants.clear()
                        _qsa_step_invariants[ik] = (attn_metadata, inv)
                    res = _acl_decode_attention(
                        query[:num_tokens], kv_cache, attn_metadata.seq_lens,
                        attn_metadata.block_table, self.scale, inv,
                        attn_metadata=attn_metadata,
                    )
                else:
                    if len(_qsa_prefill_cache) > 8:
                        _qsa_prefill_cache.clear()
                    res = _acl_prefill_attention(
                        query[:num_tokens], key[:num_tokens], value[:num_tokens],
                        kv_cache, attn_metadata, self.scale, _qsa_prefill_cache,
                    )
                if res is not None:
                    output[:num_tokens].copy_(res)
                    return output

        # Sparse path (max_seq_len > budget): prefer CANN 8.5 hardware aclnnSparseFlashAttention
        blk513 = getattr(layer, "_acl_last_blk513", None)
        compress_ratio = int(getattr(getattr(layer, "indexer", None), "compress_ratio", 4))
        use_sfa = (
            blk513 is not None
            and kv_cache.ndim == 5
            and int(kv_cache.shape[0]) == 2
            and int(key_cache.shape[2]) == 1
            and int(key_cache.shape[3]) == 256
            and compress_ratio == 4
            and int(blk513.shape[0]) == num_tokens
        )
        if use_sfa:
            import torch as _torch
            blk513_j = _as_jt(blk513)
            kv_512_native = _as_jt(kv_cache).reshape(int(kv_cache.shape[1]), int(kv_cache.shape[2]), 1, 512) if native_kv512 else None
            _use_mfia = (os.environ.get("JITTOR_VLLM_ACL_QSA_MASKED_FIA", "1") != "0")
            _mfia_max_len = _acl_qsa_mfia_max_len(int(query.shape[1]))

            def _run_fresh_sparse_tail(q_tail, k_full, v_full, blk_tail, Lr):
                if Lr <= _mfia_max_len and _use_mfia:
                    return acl_qsa_sparse_masked_fia_prefill(
                        q_tail, k_full, v_full, blk_tail, budget, self.scale, compress_ratio=4,
                    )
                kv_512 = jt.concat([k_full, v_full], dim=-1)
                aq_sp = jt.array([Lr - budget], dtype="int32")
                akv_sp = jt.array([Lr], dtype="int32")
                return acl_qsa_sfa_kv512(
                    q_tail, kv_512, blk_tail, None, aq_sp, akv_sp,
                    self.scale, compress_ratio=4, kv_layout="TND",
                )

            # 1. Single-request fresh prefill: dense FIA [0:budget) + masked FIA / SFA TND [budget:num_tokens)
            if num_tokens > budget and B_req == 1 and num_tokens == max_seq_len:
                from .triton_attn import _acl_prefill_attention
                res_pre = _acl_prefill_attention(
                    query[:budget], key[:budget], value[:budget],
                    kv_cache, _SingleDenseMeta(budget), self.scale, _qsa_prefill_cache,
                )
                if res_pre is not None:
                    output[:budget].copy_(res_pre)
                    o_sp = _run_fresh_sparse_tail(
                        _as_jt(query[budget:num_tokens]),
                        _as_jt(key[:num_tokens]),
                        _as_jt(value[:num_tokens]),
                        blk513_j[budget:num_tokens],
                        num_tokens,
                    )
                    output[budget:num_tokens].copy_(_torch.Tensor(o_sp))
                    return output
            # 1b. Multi-request fresh OR mixed batch (e.g. P4096_BS16 chunks & hetero16 chunks!):
            # Batch all fresh dense prefixes [:min(Lr, budget)] in 1 TND FIA, sparse tails -> masked FIA,
            # decode/chunked reqs -> direct zero-copy SFA!
            if B_req > 1 and max_q > 1:
                sl_ex = getattr(attn_metadata, "_jittor_acl_seq_lens_exact", None)
                qsl_ex = getattr(attn_metadata, "_jittor_acl_query_start_loc_cpu", None)
                if (sl_ex is not None and qsl_ex is not None
                        and len(sl_ex) == B_req and len(qsl_ex) == B_req + 1
                        and qsl_ex[0] == 0 and qsl_ex[-1] == num_tokens
                        and any((qsl_ex[r + 1] - qsl_ex[r] == sl_ex[r] and sl_ex[r] > 0) for r in range(B_req))):
                    fresh_dense = []
                    fresh_sparse = []
                    nonfresh_reqs = []
                    for r in range(B_req):
                        s0 = int(qsl_ex[r])
                        e0 = int(qsl_ex[r + 1])
                        ql_r = e0 - s0
                        Lr = int(sl_ex[r])
                        if ql_r != Lr or Lr <= 0:
                            nonfresh_reqs.append((r, s0, e0, ql_r, Lr))
                            continue
                        d_len = min(Lr, budget)
                        fresh_dense.append((s0, s0 + d_len, d_len))
                        if Lr > budget:
                            fresh_sparse.append((s0, e0, Lr))
                    _all_ok = _run_fresh_dense_batch(fresh_dense, query, key, value, kv_cache, output, self.scale)
                    if _all_ok:
                        for s0, e0, Lr in fresh_sparse:
                            o_sp = _run_fresh_sparse_tail(
                                _as_jt(query[s0 + budget : e0]),
                                _as_jt(key[s0:e0]),
                                _as_jt(value[s0:e0]),
                                blk513_j[s0 + budget : e0],
                                Lr,
                            )
                            output[s0 + budget : e0].copy_(_torch.Tensor(o_sp))
                    if _all_ok:
                        if nonfresh_reqs:
                            _n_nf = len(nonfresh_reqs)
                            _nf_contig_prefix = (
                                nonfresh_reqs[0][0] == 0
                                and nonfresh_reqs[0][1] == 0
                                and all(
                                    nonfresh_reqs[k][0] == k
                                    and (k == 0 or nonfresh_reqs[k][1] == nonfresh_reqs[k - 1][2])
                                    for k in range(_n_nf)
                                )
                            )
                            if _nf_contig_prefix:
                                _nf_end = nonfresh_reqs[-1][2]
                                q_nf = _as_jt(query[:_nf_end])
                                blk_nf = blk513_j[:_nf_end]
                                bt_nf = _as_jt(attn_metadata.block_table[:_n_nf])
                                if str(bt_nf.dtype).removeprefix("torch.") != "int32":
                                    bt_nf = bt_nf.int32()
                                sl_nf = _as_jt(attn_metadata.seq_lens[:_n_nf])
                                if str(sl_nf.dtype).removeprefix("torch.") != "int32":
                                    sl_nf = sl_nf.int32()
                                _qsl_dev = getattr(attn_metadata, "query_start_loc", None)
                                if _qsl_dev is not None and int(_qsl_dev.numel()) >= _n_nf + 1:
                                    aq_nf = _as_jt(_qsl_dev[1 : _n_nf + 1])
                                    if str(aq_nf.dtype).removeprefix("torch.") != "int32":
                                        aq_nf = aq_nf.int32()
                                else:
                                    aq_nf = None
                            else:
                                q_nf = jt.concat([_as_jt(query[s0:e0]) for _, s0, e0, _, _ in nonfresh_reqs], dim=0)
                                blk_nf = jt.concat([blk513_j[s0:e0] for _, s0, e0, _, _ in nonfresh_reqs], dim=0)
                                _nf_cache = getattr(attn_metadata, "_acl_nf_idx_cache", None)
                                _r_key = tuple(r for r, _, _, _, _ in nonfresh_reqs)
                                if _nf_cache is not None and _nf_cache[0] == _r_key:
                                    r_idx = _nf_cache[1]
                                else:
                                    r_idx = jt.array(list(_r_key), dtype="int32")
                                    jt.sync([r_idx], False)
                                    try:
                                        attn_metadata._acl_nf_idx_cache = (_r_key, r_idx)
                                    except Exception:
                                        pass
                                bt_nf = _as_jt(attn_metadata.block_table)
                                if str(bt_nf.dtype).removeprefix("torch.") != "int32":
                                    bt_nf = bt_nf.int32()
                                bt_nf = bt_nf[r_idx]
                                sl_nf = _as_jt(attn_metadata.seq_lens)
                                if str(sl_nf.dtype).removeprefix("torch.") != "int32":
                                    sl_nf = sl_nf.int32()
                                sl_nf = sl_nf[r_idx]
                                aq_nf = None
                            if aq_nf is None:
                                aq_list = []
                                cum = 0
                                for _, _, _, ql_r, _ in nonfresh_reqs:
                                    cum += ql_r
                                    aq_list.append(cum)
                                _aq_key = tuple(aq_list)
                                _aq_cache = getattr(attn_metadata, "_acl_nf_aq_cache", None)
                                if _aq_cache is not None and _aq_cache[0] == _aq_key:
                                    aq_nf = _aq_cache[1]
                                else:
                                    aq_nf = jt.array(aq_list, dtype="int32")
                                    jt.sync([aq_nf], False)
                                    try:
                                        attn_metadata._acl_nf_aq_cache = (_aq_key, aq_nf)
                                    except Exception:
                                        pass
                            if kv_512_native is not None:
                                o_nf = acl_qsa_sfa_kv512(
                                    q_nf, kv_512_native, blk_nf, bt_nf, aq_nf, sl_nf,
                                    self.scale, compress_ratio=4, kv_layout="PA_BSND", dep_tok=dep_tok,
                                )
                            else:
                                max_sl_nf = max(Lr for _, _, _, _, Lr in nonfresh_reqs)
                                MB_nf = int(bt_nf.shape[1])
                                mb_nf = min(MB_nf, max(1, (max_sl_nf + BS_kv - 1) // BS_kv))
                                kv_pa_nf = acl_qsa_pack_kv512_paged(
                                    _as_jt(key_cache), _as_jt(value_cache), bt_nf, sl_nf,
                                    dep_tok=dep_tok, mb_eff=mb_nf,
                                )
                                bt_id_nf = _get_sfa_bt_id(_n_nf, mb_nf)
                                o_nf = acl_qsa_sfa_kv512(
                                    q_nf, kv_pa_nf, blk_nf, bt_id_nf, aq_nf, sl_nf,
                                    self.scale, compress_ratio=4, kv_layout="PA_BSND",
                                )
                            o_nf_t = _torch.Tensor(o_nf)
                            if _nf_contig_prefix:
                                output[:_nf_end].copy_(o_nf_t)
                            else:
                                off = 0
                                for _, s0, e0, ql_r, _ in nonfresh_reqs:
                                    output[s0:e0].copy_(o_nf_t[off : off + ql_r])
                                    off += ql_r
                        return output
            # 2. Pure decode (max_q == 1, T == B): 100% ACLGraph-capturable PA_BSND SFA!
            if max_q == 1 and B_req == num_tokens:
                bt_j = _as_jt(attn_metadata.block_table).int32()
                sl_j = _as_jt(attn_metadata.seq_lens).int32()
                aq_dec = _get_qsa_arange1_i32(B_req)
                if kv_512_native is not None:
                    o_dec = acl_qsa_sfa_kv512(
                        _as_jt(query[:num_tokens]), kv_512_native, blk513_j,
                        bt_j, aq_dec, sl_j, self.scale, compress_ratio=4,
                        kv_layout="PA_BSND", dep_tok=dep_tok,
                    )
                else:
                    MB = int(bt_j.shape[1])
                    mb_eff = _acl_qsa_sfa_block_bucket(max_seq_len, BS_kv, MB)
                    kv_512_pa = acl_qsa_pack_kv512_paged(
                        _as_jt(key_cache), _as_jt(value_cache), bt_j, sl_j,
                        dep_tok=dep_tok, mb_eff=mb_eff,
                    )
                    bt_id = _get_sfa_bt_id(B_req, mb_eff)
                    o_dec = acl_qsa_sfa_kv512(
                        _as_jt(query[:num_tokens]), kv_512_pa, blk513_j,
                        bt_id, aq_dec, sl_j, self.scale, compress_ratio=4, kv_layout="PA_BSND",
                    )
                output[:num_tokens].copy_(_torch.Tensor(o_dec))
                return output
            # 2b. Multi-request & mixed prefill+decode fast path (FA_V2 for prefill runs, PA_BSND SFA for decode/tail):
            # On Ascend 910B3 with HQ=4, unpacked KV512 + blk513->mask + FA_V2 is 4.5-5.2x faster
            # than PA_BSND SFA for prefill runs (e.g. 2x4096: 4.95 ms vs 22.58 ms/layer, and wins
            # through L=65536 for HQ<=4), while PA_BSND SFA stays ~0.10 ms for small/decode requests.
            if (max_q > 1 and _use_mfia
                    and num_tokens >= 256 and kv_512_native is not None
                    and getattr(getattr(jt, "flags", None), "keep_graph", 0) == 0):
                sl_ex = getattr(attn_metadata, "_jittor_acl_seq_lens_exact", None)
                qsl_ex = getattr(attn_metadata, "_jittor_acl_query_start_loc_cpu", None)
                if B_req == 1:
                    if sl_ex is not None and len(sl_ex) == 1:
                        sl_list = (int(sl_ex[0]),)
                    else:
                        sl_list = (int(host_numpy(_as_jt(attn_metadata.seq_lens).int32()).reshape(-1)[0]),)
                    qsl_list = (0, num_tokens)
                elif (sl_ex is not None and len(sl_ex) == B_req
                        and qsl_ex is not None and len(qsl_ex) == B_req + 1
                        and int(qsl_ex[0]) == 0 and int(qsl_ex[-1]) == num_tokens
                        and all(0 <= int(qsl_ex[i]) <= int(qsl_ex[i + 1]) <= num_tokens for i in range(B_req))):
                    sl_list = sl_ex
                    qsl_list = qsl_ex
                else:
                    sl_list = None
                    qsl_list = None

                if sl_list is not None and qsl_list is not None:
                    bt_j = _as_jt(attn_metadata.block_table).int32()
                    max_kv_cap = int(bt_j.shape[1]) * BS_kv
                    segments = []
                    has_fa = False
                    for r in range(B_req):
                        s0 = int(qsl_list[r])
                        e0 = int(qsl_list[r + 1])
                        ql_r = e0 - s0
                        L_r = int(sl_list[r])
                        if ql_r <= 0:
                            continue
                        if ql_r >= 256 and ql_r <= L_r <= _mfia_max_len and L_r <= max_kv_cap:
                            segments.append(("fa", r, s0, e0, L_r))
                            has_fa = True
                        else:
                            if segments and segments[-1][0] == "sfa" and segments[-1][2] == r and segments[-1][4] == s0:
                                prev = segments[-1]
                                segments[-1] = ("sfa", prev[1], r + 1, prev[3], e0)
                            else:
                                segments.append(("sfa", r, r + 1, s0, e0))

                    if has_fa:
                        q_jt = _as_jt(query[:num_tokens])
                        sl_j = None
                        out_parts = []
                        for seg in segments:
                            if seg[0] == "fa":
                                _, r, s0, e0, L_r = seg
                                ql_r = e0 - s0
                                q_r = q_jt if (s0 == 0 and e0 == num_tokens) else q_jt[s0:e0]
                                blk_r = blk513_j if (s0 == 0 and e0 == num_tokens) else blk513_j[s0:e0]
                                k_u, v_u = acl_qsa_unpack_kv512_paged(kv_512_native, bt_j[r], L_r, dep_tok=dep_tok)
                                o_r = acl_qsa_sparse_masked_fia_prefill(
                                    q_r, k_u, v_u, blk_r, L_r - ql_r, self.scale, compress_ratio=4,
                                )
                                out_parts.append(o_r)
                            else:
                                _, r0, r1, ts, te = seg
                                if sl_j is None:
                                    sl_j = _as_jt(attn_metadata.seq_lens)
                                    if str(sl_j.dtype).removeprefix("torch.") != "int32":
                                        sl_j = sl_j.int32()
                                _qsl_dev = getattr(attn_metadata, "query_start_loc", None)
                                if r0 == 0 and ts == 0 and _qsl_dev is not None and int(_qsl_dev.numel()) >= r1 + 1:
                                    aq_seg = _as_jt(_qsl_dev[1 : r1 + 1])
                                    if str(aq_seg.dtype).removeprefix("torch.") != "int32":
                                        aq_seg = aq_seg.int32()
                                else:
                                    aq_seg_list = [int(qsl_list[i + 1]) - ts for i in range(r0, r1)]
                                    _seg_cache = getattr(attn_metadata, "_acl_seg_aq_cache", None)
                                    _sk = (r0, r1, ts, tuple(aq_seg_list))
                                    if _seg_cache is not None and _sk in _seg_cache:
                                        aq_seg = _seg_cache[_sk]
                                    else:
                                        aq_seg = jt.array(aq_seg_list, dtype="int32")
                                        jt.sync([aq_seg], False)
                                        try:
                                            if _seg_cache is None:
                                                _seg_cache = {}
                                                attn_metadata._acl_seg_aq_cache = _seg_cache
                                            _seg_cache[_sk] = aq_seg
                                        except Exception:
                                            pass
                                o_seg = acl_qsa_sfa_kv512(
                                    q_jt[ts:te], kv_512_native, blk513_j[ts:te],
                                    bt_j[r0:r1], aq_seg, sl_j[r0:r1], self.scale,
                                    compress_ratio=4, kv_layout="PA_BSND", dep_tok=dep_tok,
                                )
                                out_parts.append(o_seg)
                        o_all = out_parts[0] if len(out_parts) == 1 else jt.concat(out_parts, dim=0)
                        output[:num_tokens].copy_(_torch.Tensor(o_all))
                        return output
            # 3. General multi-request / chunked prefill / mixed batch (PA_BSND SFA)
            qsl_t = getattr(attn_metadata, "query_start_loc", None)
            if qsl_t is not None and int(qsl_t.numel()) == B_req + 1:
                bt_j = _as_jt(attn_metadata.block_table).int32()
                sl_j = _as_jt(attn_metadata.seq_lens).int32()
                aq_mix = _as_jt(qsl_t[1:]).int32()
                if kv_512_native is not None:
                    o_mix = acl_qsa_sfa_kv512(
                        _as_jt(query[:num_tokens]), kv_512_native, blk513_j,
                        bt_j, aq_mix, sl_j, self.scale, compress_ratio=4,
                        kv_layout="PA_BSND", dep_tok=dep_tok,
                    )
                    output[:num_tokens].copy_(_torch.Tensor(o_mix))
                    return output
                MB = int(bt_j.shape[1])
                mb_eff = min(MB, max(1, (max_seq_len + BS_kv - 1) // BS_kv))
                kv_512_pa = acl_qsa_pack_kv512_paged(
                    _as_jt(key_cache), _as_jt(value_cache), bt_j, sl_j,
                    dep_tok=dep_tok, mb_eff=mb_eff,
                )
                bt_id = _get_sfa_bt_id(B_req, mb_eff)
                o_mix = acl_qsa_sfa_kv512(
                    _as_jt(query[:num_tokens]), kv_512_pa, blk513_j,
                    bt_id, aq_mix, sl_j, self.scale, compress_ratio=4, kv_layout="PA_BSND",
                )
                output[:num_tokens].copy_(_torch.Tensor(o_mix))
                if B_req * mb_eff >= 128 and getattr(jt.flags, "keep_graph", 0) == 0:
                    jt.sync([output], False)
                return output

        sel = getattr(layer, "_acl_last_selected", None)
        if sel is None and (
                blk513 is not None
                or max_seq_len <= budget
                or getattr(layer, "_acl_topk_skipped_dense", False)):
            raise RuntimeError(
                "QSA attention cannot fall back to unpopulated topk_indices_buffer "
                f"(max_seq_len={max_seq_len}, budget={budget}, blk513={blk513 is not None})"
            )
        logical_indices = sel if sel is not None else layer.topk_indices_buffer[:num_tokens]
        # Never feed an interleaved [K256,V256] KV512 cache into separate-K/V gather!
        if native_kv512 or getattr(kv_cache, "_acl_kv512_layout", False):
            import torch as _torch
            kv_512_fb = _as_jt(kv_cache).reshape(int(kv_cache.shape[1]), int(kv_cache.shape[2]), 1, 512)
            key_cache = _torch.Tensor(kv_512_fb[..., :256].contiguous())
            value_cache = _torch.Tensor(kv_512_fb[..., 256:].contiguous())
        # Fast dense causal FIA shortcut for tokens [0..budget) on single-request fresh prefill!
        if (num_tokens > budget and int(attn_metadata.seq_lens.numel()) == 1
                and num_tokens == max_seq_len and kv_cache.ndim == 5):
            from .triton_attn import _acl_prefill_attention
            res_pre = _acl_prefill_attention(
                query[:budget], key[:budget], value[:budget],
                kv_cache, _SingleDenseMeta(budget), self.scale, _qsa_prefill_cache,
            )
            if res_pre is not None:
                output[:budget].copy_(res_pre)
                acl_qsa_sparse_paged_attention(
                    query[budget:num_tokens],
                    key_cache,
                    value_cache,
                    logical_indices[budget:num_tokens],
                    attn_metadata.block_table,
                    token_to_req[budget:num_tokens],
                    output[budget:num_tokens],
                    dep_tok=dep_tok,
                )
                return output
        acl_qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            output[:num_tokens],
            dep_tok=dep_tok,
        )
        return output

    set_attr(impl_cls, "forward_qsa", acl_forward_qsa)

    # 5. Skip indexer._select when max_seq_len <= budget (still update raw & compressed caches!)
    def acl_run_qsa(self, hidden_states, positions, query, key, value, output):
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = metadata[self.layer_name]
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")
        num_tokens = main_metadata.num_actual_tokens
        side_metadata = metadata[self.indexer.raw_key_cache.prefix]
        budget = int(getattr(self.indexer, "token_topk", 2048))
        max_seq_len = int(getattr(main_metadata, "max_seq_len", budget + 1))

        # Always keep indexer raw/compressed key caches up to date for requests that grow past 2048,
        # but skip top-k selection when max_seq_len <= budget!
        # Track whether our ACL dense/blk513 shortcuts left topk_indices_buffer unpopulated so a
        # subsequent skip_topk=True step (e.g. MTP crossing max_seq_len=budget -> budget+1 or
        # sharing a target buffer) computes fresh top-k indices instead of reading stale garbage.
        buf = self.topk_indices_buffer
        buf_out = buf[:num_tokens] if buf is not None else None

        def _mark_buf_unpopulated(flag: bool) -> bool:
            if buf is None:
                return False
            try:
                setattr(buf, "_acl_topk_buf_unpopulated", flag)
                return True
            except (AttributeError, TypeError):
                pass
            key = id(buf)
            if flag:
                def _cleanup(dead_ref, _k=key):
                    if _ACL_UNPOPULATED_TOPK_REFS.get(_k) is dead_ref:
                        _ACL_UNPOPULATED_TOPK_REFS.pop(_k, None)
                try:
                    _ACL_UNPOPULATED_TOPK_REFS[key] = weakref.ref(buf, _cleanup)
                    return True
                except TypeError:
                    return False
            else:
                ref = _ACL_UNPOPULATED_TOPK_REFS.get(key)
                if ref is not None:
                    obj = ref()
                    if obj is buf or obj is None:
                        _ACL_UNPOPULATED_TOPK_REFS.pop(key, None)
                return True

        def _is_buf_unpopulated() -> bool:
            if buf is None:
                return False
            if getattr(buf, "_acl_topk_buf_unpopulated", False):
                return True
            key = id(buf)
            ref = _ACL_UNPOPULATED_TOPK_REFS.get(key)
            if ref is not None:
                obj = ref()
                if obj is buf:
                    return True
                if obj is None and _ACL_UNPOPULATED_TOPK_REFS.get(key) is ref:
                    _ACL_UNPOPULATED_TOPK_REFS.pop(key, None)
            return False

        selected = None
        blk513 = None
        skipped_dense = False
        if max_seq_len <= budget:
            prev_skip = bool(self.indexer.skip_topk)
            if prev_skip or _mark_buf_unpopulated(True):
                skipped_dense = True
                self.indexer.skip_topk = True
                try:
                    self.indexer(hidden_states, positions, buf_out)
                finally:
                    self.indexer.skip_topk = prev_skip
            else:
                # Untrackable shared buffer (or buf=None): run normal indexer path.
                selected = self.indexer(hidden_states, positions, buf_out)
        else:
            # Use zero-expand blk513 path only for non-MTP layers using native KV512 layout
            # (MTP layers reuse topk_indices_buffer across steps via skip_topk/compact_topk_indices).
            _qsl_m = getattr(main_metadata, "query_start_loc", None)
            _b_req_m = int(main_metadata.seq_lens.numel()) if getattr(main_metadata, "seq_lens", None) is not None else 0
            _sfa_qsl_ok = (_qsl_m is not None and _b_req_m > 0 and int(_qsl_m.numel()) == _b_req_m + 1)
            _sfa_ok = (
                not _is_mtp_qsa_layer(self)
                and not bool(self.indexer.skip_topk)
                and _use_native_kv512(self.kv_cache, self)
                and (_sfa_qsl_ok or (_b_req_m == 1 and num_tokens == max_seq_len))
            )
            if _sfa_ok and _mark_buf_unpopulated(True):
                from .acl_qwen4_qsa import _QSA_SFA_BLK513_ONLY_FLAG
                prev_flag = _QSA_SFA_BLK513_ONLY_FLAG[0]
                _QSA_SFA_BLK513_ONLY_FLAG[0] = True
                try:
                    blk513 = self.indexer(hidden_states, positions, buf_out)
                finally:
                    _QSA_SFA_BLK513_ONLY_FLAG[0] = prev_flag
            else:
                if bool(self.indexer.skip_topk) and _is_buf_unpopulated():
                    prev_skip = self.indexer.skip_topk
                    self.indexer.skip_topk = False
                    try:
                        selected = self.indexer(hidden_states, positions, buf_out)
                    finally:
                        self.indexer.skip_topk = prev_skip
                    if num_tokens > 0:
                        _mark_buf_unpopulated(False)
                else:
                    selected = self.indexer(hidden_states, positions, buf_out)
                    if not bool(self.indexer.skip_topk) and num_tokens > 0:
                        _mark_buf_unpopulated(False)

        self._acl_last_selected = selected
        self._acl_last_blk513 = blk513
        self._acl_topk_skipped_dense = skipped_dense
        self.impl.do_kv_cache_update(self, key, value, self.kv_cache, main_metadata.slot_mapping)
        self.impl.forward_qsa(
            self, query, key, value, self.kv_cache, main_metadata, output,
            token_to_req=side_metadata.token_to_req,
        )

    set_attr(attn_cls, "_run_qsa", acl_run_qsa)
    set_attr(module, "_jittor_acl_qsa_backend_patched", True)
    return True




def patch_qwen4_gpu_model_runner(module):
    """Prepare rollback-safe & async-scheduling-safe PLE inputs on GPUModelRunner (V1)."""
    cls = getattr(module, "GPUModelRunner", None)
    if cls is None or getattr(cls, "_jittor_acl_qwen4_ple_runner_patched", False):
        return False
    if not _acl_active(jt):
        return False

    orig_init_kwargs = cls._init_model_kwargs
    orig_dummy_run = cls._dummy_run
    orig_model_forward = cls._model_forward
    orig_init_kv_cache = cls.initialize_kv_cache

    def _acl_init_kv_cache(self, kv_cache_config, *args, **kwargs):
        res = orig_init_kv_cache(self, kv_cache_config, *args, **kwargs)
        from vllm.v1.kv_cache_interface import (
            CircularBufferSpec,
            KVCacheSpecKind,
            UniformTypeKVCacheSpecs,
            get_kv_cache_spec_kind,
        )
        from vllm.v1.worker.block_table import SlotMappingMode
        bt_idx = 0
        for group in kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            if get_kv_cache_spec_kind(spec) == KVCacheSpecKind.ENCODER_ONLY_ATTENTION:
                continue
            inner = list(spec.kv_cache_specs.values()) if isinstance(spec, UniformTypeKVCacheSpecs) else [spec]
            needs_skip = bool(inner) and all(
                isinstance(s, CircularBufferSpec)
                for s in inner
            )
            if needs_skip and bt_idx < len(self.input_batch.block_table.block_tables):
                self.input_batch.block_table.block_tables[bt_idx].slot_mapping_mode = SlotMappingMode.NONE
            bt_idx += 1
        return res

    def _has_ple(runner):
        cfg = getattr(runner, "model_config", None)
        tc = getattr(cfg, "hf_text_config", None) if cfg is not None else None
        return bool(getattr(tc, "ple_layer_ids", None))

    def _ensure_ple_state(runner):
        if getattr(runner, "_acl_ple_ready", False):
            return
        import torch
        tc = runner.model_config.hf_text_config
        ctx_len = int(getattr(tc, "ngram_size", 3)) - 1
        eos_id = int(getattr(tc, "eos_token_id", 0))
        max_reqs = int(runner.max_num_reqs)
        runner._acl_ple_ctx_len = ctx_len
        runner._acl_ple_eos_id = eos_id
        runner._acl_ple_ngram_ctx = torch.full(
            (max_reqs, ctx_len), eos_id, dtype=torch.int32, device=runner.device
        )
        runner._acl_ple_dummy_qsl = torch.zeros(
            max_reqs + 1, dtype=torch.int32, device=runner.device
        )
        runner._acl_ple_req_tail = {}  # req_id -> [ctx_len] int32 device tensor
        runner._acl_ple_req_pos = {}   # req_id -> int computed tokens after last forward
        runner._acl_ple_ready = True

    def _acl_dummy_run(self, num_tokens, *args, **kwargs):
        if not _has_ple(self):
            return orig_dummy_run(self, num_tokens, *args, **kwargs)
        _ensure_ple_state(self)
        prev = getattr(self, "_acl_ple_dummy_ntok", None)
        self._acl_ple_dummy_ntok = int(num_tokens)
        try:
            return orig_dummy_run(self, num_tokens, *args, **kwargs)
        finally:
            self._acl_ple_dummy_ntok = prev

    def _acl_init_model_kwargs(self):
        kw = orig_init_kwargs(self)
        ntok = getattr(self, "_acl_ple_dummy_ntok", None)
        if ntok is not None and _has_ple(self):
            _ensure_ple_state(self)
            import torch
            qsl = self._acl_ple_dummy_qsl[:2]
            qsl[0] = 0
            qsl[1] = int(ntok)
            nctx = self._acl_ple_ngram_ctx[:1]
            nctx.fill_(self._acl_ple_eos_id)
            kw["query_start_loc"] = qsl
            kw["ngram_context"] = nctx
        return kw

    def _acl_model_forward(
        self,
        input_ids=None,
        positions=None,
        intermediate_tensors=None,
        inputs_embeds=None,
        **model_kwargs,
    ):
        if (
            _has_ple(self)
            and "query_start_loc" not in model_kwargs
            and input_ids is not None
        ):
            _ensure_ple_state(self)
            import numpy as np
            import torch

            ib = self.input_batch
            num_reqs = int(ib.num_reqs)
            ctx_len = self._acl_ple_ctx_len
            eos_id = self._acl_ple_eos_id
            req_ids = ib.req_ids[:num_reqs]
            qsl_np = self.query_start_loc.np[: num_reqs + 1]
            comp_np = ib.num_computed_tokens_cpu[:num_reqs]
            tok_cpu = ib.token_ids_cpu
            req_tail = self._acl_ple_req_tail
            req_pos = self._acl_ple_req_pos

            from .buffers import _cached_prefix_view
            from .acl_qwen4_ple import acl_ple_ngram_shift_inplace
            from .acl_platform import acl_copy_prefix_async as copy_prefix_async
            nctx_buf = _cached_prefix_view(self._acl_ple_ngram_ctx, num_reqs)
            all_decode1 = bool(
                0 < num_reqs <= 256
                and 0 < ctx_len <= 16
                and int(qsl_np[num_reqs]) == num_reqs
                and np.all(np.diff(qsl_np) == 1)
            )
            live_state = getattr(self, "_acl_ple_live_state", None)
            _live_hit = (
                all_decode1
                and live_state is not None
                and len(live_state[0]) == num_reqs
                and live_state[0] == req_ids
                and bool(np.array_equal(live_state[1], comp_np))
            )
            def _forward_and_shift_decode():
                out = orig_model_forward(
                    self,
                    input_ids=input_ids,
                    positions=positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                    **model_kwargs,
                )
                dep_var = out[0] if isinstance(out, (tuple, list)) else out
                acl_ple_ngram_shift_inplace(
                    self._acl_ple_ngram_ctx,
                    input_ids,
                    num_reqs,
                    ctx_len,
                    dep=(dep_var if isinstance(dep_var, jt.Var) and not dep_var.is_finished else None),
                )
                self._acl_ple_live_state = (list(req_ids), (comp_np + 1).astype(np.int32, copy=True))
                return out

            if _live_hit:
                # nctx_buf ALREADY holds exact shifted tails on NPU from previous step!
                # Zero torch.stack, zero copy_, zero 16x _torch_getitem, zero CPU sync!
                model_kwargs["query_start_loc"] = _cached_prefix_view(self.query_start_loc.gpu, num_reqs + 1)
                model_kwargs["ngram_context"] = nctx_buf
                return _forward_and_shift_decode()

            # Materialize any prior live_state rows into req_tail before batch change/prefill
            if live_state is not None:
                prev_rids, prev_comp = live_state
                snap = self._acl_ple_ngram_ctx[: len(prev_rids)].clone()
                for r_prev, rid_prev in enumerate(prev_rids):
                    req_tail[rid_prev] = snap[r_prev]
                    req_pos[rid_prev] = int(prev_comp[r_prev])
                self._acl_ple_live_state = None

            # Fast zero-GPU-op path when synchronous scheduling has complete CPU token_ids
            _sync_cpu_ok = False
            if num_reqs > 0 and not getattr(self, "use_async_scheduling", False):
                _offs = comp_np.astype(np.int64)[:, None] + np.arange(-ctx_len, 0, dtype=np.int64)[None, :]
                _valid = (_offs >= 0) & (_offs < tok_cpu.shape[1])
                _safe = np.where(_valid, _offs, 0)
                _gathered = np.take_along_axis(tok_cpu[:num_reqs], _safe, axis=1)
                if not np.any(_valid & (_gathered < 0)):
                    _cpu_rows = np.ascontiguousarray(
                        np.where(_valid, _gathered, eos_id), dtype=np.int32
                    )
                    if not copy_prefix_async(self._acl_ple_ngram_ctx, _cpu_rows):
                        nctx_buf.copy_(torch.Tensor(jt.array(_cpu_rows, dtype=self._acl_ple_ngram_ctx.dtype)))
                    _sync_cpu_ok = True

            if not _sync_cpu_ok:
                all_cached = num_reqs > 0 and all(
                    int(comp_np[r]) > 0 and req_pos.get(req_ids[r]) == int(comp_np[r]) and req_ids[r] in req_tail
                    for r in range(num_reqs)
                )
                if all_cached:
                    stacked = torch.stack([req_tail[req_ids[r]] for r in range(num_reqs)], dim=0)
                    nctx_buf.copy_(stacked)
                else:
                    cpu_rows = np.full((num_reqs, ctx_len), eos_id, dtype=np.int32)
                    gpu_patches = []
                    for r in range(num_reqs):
                        rid = req_ids[r]
                        cend = int(comp_np[r])
                        if cend <= 0:
                            continue
                        if req_pos.get(rid) == cend and rid in req_tail:
                            gpu_patches.append((r, req_tail[rid]))
                            continue
                        for j in range(ctx_len):
                            idx = cend - ctx_len + j
                            if idx >= 0:
                                tid = int(tok_cpu[r, idx])
                                cpu_rows[r, j] = tid if tid >= 0 else eos_id
                    nctx_buf.copy_(torch.from_numpy(cpu_rows).to(device=nctx_buf.device))
                    for r, t_gpu in gpu_patches:
                        nctx_buf[r].copy_(t_gpu)

            model_kwargs["query_start_loc"] = _cached_prefix_view(self.query_start_loc.gpu, num_reqs + 1)
            model_kwargs["ngram_context"] = nctx_buf

            if all_decode1:
                out = _forward_and_shift_decode()
                if len(req_tail) > max(num_reqs * 2, 64):
                    active = set(getattr(self, "requests", {}).keys())
                    for stale in [k for k in req_tail if k not in active]:
                        req_tail.pop(stale, None)
                        req_pos.pop(stale, None)
                return out

            if not _sync_cpu_ok:
                ii_i32 = input_ids.to(torch.int32)
                for r in range(num_reqs):
                    rid = req_ids[r]
                    s0 = int(qsl_np[r])
                    e0 = int(qsl_np[r + 1])
                    ln = e0 - s0
                    if ln >= ctx_len:
                        req_tail[rid] = ii_i32[e0 - ctx_len : e0].clone()
                    elif ln > 0:
                        nt = torch.empty((ctx_len,), dtype=torch.int32, device=input_ids.device)
                        keep = ctx_len - ln
                        nt[:keep].copy_(nctx_buf[r, ctx_len - keep :])
                        nt[keep:].copy_(ii_i32[s0:e0])
                        req_tail[rid] = nt
                    req_pos[rid] = int(comp_np[r]) + ln

            if len(req_tail) > max(num_reqs * 2, 64):
                active = set(getattr(self, "requests", {}).keys())
                for stale in [k for k in req_tail if k not in active]:
                    req_tail.pop(stale, None)
                    req_pos.pop(stale, None)

        return orig_model_forward(
            self,
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **model_kwargs,
        )

    set_attr(cls, "initialize_kv_cache", _acl_init_kv_cache)
    set_attr(cls, "_dummy_run", _acl_dummy_run)
    set_attr(cls, "_init_model_kwargs", _acl_init_model_kwargs)
    set_attr(cls, "_model_forward", _acl_model_forward)
    set_attr(cls, "_jittor_acl_qwen4_ple_runner_patched", True)
    return True




def patch_qwen4_model_mc2_guard(module):
    """Disable CANN KFC MC2 on Qwen4Exp decoder layers.

    Qwen4 MoE layers interleave subgroup HCCL AllReduce (gid=1) with attention/GDN
    RowParallelLinear on every layer; on CANN 8.5 TP=2, interleaving WORLD-comm KFC
    aclnnMatmulAllReduce with subgroup HCCL AllReduce intermittently deadlocks the
    AICPU KFC server across M transitions, and packed BF16 FRACTAL_NZ + HcclAllReduce
    is both faster and deadlock-free.
    """
    if getattr(module, "_jittor_acl_qwen4_mc2_guard_patched", False):
        return False
    if not _acl_active(jt):
        return False
    dec_cls = getattr(module, "Qwen4ExpDecoderLayer", None)
    if dec_cls is None:
        return False
    orig_init = dec_cls.__init__

    def _acl_dec_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        mods = getattr(self, "modules", None)
        if callable(mods):
            for m in mods():
                if getattr(m, "input_is_parallel", False):
                    m._acl_disable_mc2 = True

    set_attr(dec_cls, "__init__", _acl_dec_init)
    set_attr(module, "_jittor_acl_qwen4_mc2_guard_patched", True)
    return True


PATCHES = {
    "vllm.transformers_utils.config": patch_qwen4_config_registry,
    "vllm.model_executor.models.config": patch_qwen4_model_config_map,
    "vllm.model_executor.models.registry": patch_qwen4_model_registry,
    "vllm.models.qwen4_exp": patch_qwen4_pkg_getattr,
    "vllm.models.qwen4_exp.amd.model": patch_qwen4_model_mc2_guard,
    "vllm.models.qwen4_exp.nvidia.model": patch_qwen4_model_mc2_guard,
    "vllm.models.qwen4_exp.amd.qsa": patch_qwen4_qsa_backend,
    "vllm.v1.worker.gpu_model_runner": patch_qwen4_gpu_model_runner,
}
