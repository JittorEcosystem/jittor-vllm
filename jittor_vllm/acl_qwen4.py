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
import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active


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


def patch_qwen4_qsa_backend(module):
    """Enable Qwen4ExpQSAFlashAttentionBackend/Impl on ACL with 5D contiguous KV & dense-FIA fast path."""
    if getattr(module, "_jittor_acl_qsa_backend_patched", False):
        return False
    if not _acl_active(jt):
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

    def acl_do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
            from .acl_serving_kernels import acl_kv_cache_scatter_5d
            from .triton_attn import _CAPTURED_SIDE_EFFECTS, _record_captured_side_effect
            n = min(int(key.shape[0]), int(slot_mapping.shape[0]))
            if n > 0:
                k_in = key if int(key.shape[0]) == n else key[:n]
                v_in = value if int(value.shape[0]) == n else value[:n]
                sm_in = slot_mapping if int(slot_mapping.shape[0]) == n else slot_mapping[:n]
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
                    sl_t = tuple(int(v) for v in sl_exact[:n_req].numpy().reshape(-1).tolist())
                    if len(sl_t) == n_req and all(v > 0 for v in sl_t):
                        meta._jittor_acl_seq_lens_exact = sl_t
                        meta._jittor_acl_seq_lens_upper = sl_t
                if not hasattr(meta, "_jittor_acl_seq_lens_upper"):
                    sl_ub = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
                    if sl_ub is not None and not getattr(sl_ub, "is_cuda", False):
                        sl_t = tuple(int(v) for v in sl_ub[:n_req].numpy().reshape(-1).tolist())
                        if len(sl_t) == n_req and all(v > 0 for v in sl_t):
                            meta._jittor_acl_seq_lens_upper = sl_t
                            if not _is_async_spec:
                                meta._jittor_acl_seq_lens_exact = sl_t
                qs_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
                if qs_cpu is not None and not getattr(qs_cpu, "is_cuda", False):
                    qs_t = tuple(int(v) for v in qs_cpu[:n_req + 1].numpy().reshape(-1).tolist())
                    if (len(qs_t) == n_req + 1 and qs_t[0] == 0 and qs_t[-1] == n_tok
                            and all(qs_t[i + 1] > qs_t[i] for i in range(n_req))):
                        meta._jittor_acl_query_start_loc_cpu = qs_t
            return meta
        set_attr(builder_cls, "build", acl_fa_build)
        set_attr(builder_cls, "_jittor_acl_qsa_meta_patched", True)

    _qsa_step_invariants = {}
    _qsa_prefill_cache = {}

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
        if max_seq_len <= budget and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
            # 100% mathematically identical to dense causal GQA! Use ultra-fast CANN IFA/FIA!
            from .triton_attn import (
                _acl_decode_attention,
                _acl_prefill_attention,
                _decode_invariants,
            )
            max_q = int(getattr(attn_metadata, "max_query_len", 0))
            if max_q == 1 and int(attn_metadata.seq_lens.numel()) == num_tokens:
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

        # Sparse path (max_seq_len > budget): 40-AIV Ascend C paged gather + CANN FIA!
        from .acl_qwen4_qsa import acl_qsa_sparse_paged_attention, _CACHE_DEP_TOKENS
        sel = getattr(layer, "_acl_last_selected", None)
        logical_indices = sel if sel is not None else layer.topk_indices_buffer[:num_tokens]
        dep_tok = _CACHE_DEP_TOKENS.get(id(kv_cache))
        # Fast dense causal FIA shortcut for tokens [0..budget) on single-request fresh prefill!
        if (num_tokens > budget and int(attn_metadata.seq_lens.numel()) == 1
                and num_tokens == max_seq_len and kv_cache.ndim == 5):
            from .triton_attn import _acl_prefill_attention
            class _DensePrefixMeta:
                num_actual_tokens = budget
                max_query_len = budget
                max_seq_len = budget
                _jittor_acl_uniform_prefill = (1, budget)
                _jittor_acl_seq_lens_exact = (budget,)
                _jittor_acl_query_start_loc_cpu = (0, budget)
            res_pre = _acl_prefill_attention(
                query[:budget], key[:budget], value[:budget],
                kv_cache, _DensePrefixMeta(), self.scale, _qsa_prefill_cache,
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
    orig_run_qsa = attn_cls._run_qsa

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
        selected = None
        if max_seq_len <= budget:
            prev_skip = self.indexer.skip_topk
            self.indexer.skip_topk = True
            try:
                self.indexer(hidden_states, positions, self.topk_indices_buffer[:num_tokens])
            finally:
                self.indexer.skip_topk = prev_skip
        else:
            selected = self.indexer(hidden_states, positions, self.topk_indices_buffer[:num_tokens])

        self._acl_last_selected = selected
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

            nctx_buf = self._acl_ple_ngram_ctx[:num_reqs]
            # Fast check: steady-state decode/continuation where every req has cached GPU tail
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

            model_kwargs["query_start_loc"] = self.query_start_loc.gpu[: num_reqs + 1]
            model_kwargs["ngram_context"] = nctx_buf

            # Snapshot updated tails on GPU (before/after forward; input_ids is immutable during forward)
            # Works cleanly with async_scheduling because input_ids already holds real GPU prev_sampled_token_ids!
            all_decode1 = num_reqs > 0 and all(int(qsl_np[r + 1] - qsl_np[r]) == 1 for r in range(num_reqs))
            if all_decode1:
                new_tails = torch.empty((num_reqs, ctx_len), dtype=torch.int32, device=input_ids.device)
                if ctx_len > 1:
                    new_tails[:, :-1].copy_(nctx_buf[:, 1:])
                new_tails[:, -1].copy_(input_ids[:num_reqs].to(torch.int32))
                for r in range(num_reqs):
                    rid = req_ids[r]
                    req_tail[rid] = new_tails[r]
                    req_pos[rid] = int(comp_np[r]) + 1
            else:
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

            # Prune finished requests occasionally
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




PATCHES = {
    "vllm.transformers_utils.config": patch_qwen4_config_registry,
    "vllm.model_executor.models.config": patch_qwen4_model_config_map,
    "vllm.model_executor.models.registry": patch_qwen4_model_registry,
    "vllm.models.qwen4_exp": patch_qwen4_pkg_getattr,
    "vllm.models.qwen4_exp.amd.qsa": patch_qwen4_qsa_backend,
    "vllm.v1.worker.gpu_model_runner": patch_qwen4_gpu_model_runner,
}
