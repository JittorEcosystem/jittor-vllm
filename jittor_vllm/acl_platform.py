import os
"""Select vLLM / vLLM-Omni CUDA platforms on Ascend ACL without NVML.

On Ascend 910B3, Jittor ACL exposes the Torch CUDA device API while no NVIDIA
NVML driver library exists. Upstream vLLM and vLLM-Omni probe pynvml.nvmlInit()
during platform plugin discovery and otherwise fall back to UnspecifiedPlatform
or NPUOmniPlatform (which requires vllm-ascend). When Jittor ACL is active,
route platform discovery to vLLM's built-in NonNvmlCudaPlatform and
CudaOmniPlatform backed by Jittor's torch.cuda compat surface.
"""

import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active

_VLLM_MARKER = "_jittor_acl_vllm_platform_patched"
_OMNI_MARKER = "_jittor_acl_omni_platform_patched"


def patch_vllm_platforms(module):
    if getattr(module, _VLLM_MARKER, False):
        return False
    orig = getattr(module, "cuda_platform_plugin", None)
    if orig is None:
        return False

    def cuda_platform_plugin():
        res = orig()
        if res is not None:
            return res
        if _acl_active(jt):
            import torch
            if torch.cuda.is_available():
                return "vllm.platforms.cuda.NonNvmlCudaPlatform"
        return None

    set_attr(module, "cuda_platform_plugin", cuda_platform_plugin)
    builtin = getattr(module, "builtin_platform_plugins", None)
    if isinstance(builtin, dict) and "cuda" in builtin:
        builtin["cuda"] = cuda_platform_plugin
    set_attr(module, _VLLM_MARKER, True)
    return True


def patch_vllm_omni_platforms(module):
    if getattr(module, _OMNI_MARKER, False):
        return False
    orig = getattr(module, "cuda_omni_platform_plugin", None)
    if orig is None:
        return False

    def cuda_omni_platform_plugin():
        res = orig()
        if res is not None:
            return res
        if _acl_active(jt):
            import torch
            if torch.cuda.is_available():
                return "vllm_omni.platforms.cuda.platform.CudaOmniPlatform"
        return None

    set_attr(module, "cuda_omni_platform_plugin", cuda_omni_platform_plugin)
    builtin = getattr(module, "builtin_omni_platform_plugins", None)
    if isinstance(builtin, dict) and "cuda" in builtin:
        builtin["cuda"] = cuda_omni_platform_plugin
    orig_npu = getattr(module, "npu_omni_platform_plugin", None)
    if orig_npu is not None:
        def npu_omni_platform_plugin():
            if _acl_active(jt):
                return None
            return orig_npu()
        set_attr(module, "npu_omni_platform_plugin", npu_omni_platform_plugin)
        if isinstance(builtin, dict) and "npu" in builtin:
            builtin["npu"] = npu_omni_platform_plugin
    set_attr(module, _OMNI_MARKER, True)
    return True


def patch_vllm_omni_cuda_platform(module):
    cls = getattr(module, "CudaOmniPlatform", None)
    if cls is None or getattr(cls, "_jittor_acl_non_nvml_patched", False):
        return False
    if not _acl_active(jt):
        return False
    from vllm.platforms.cuda import NonNvmlCudaPlatform
    for attr in (
        "get_device_capability",
        "get_device_name",
        "get_device_total_memory",
        "is_async_output_supported",
    ):
        fn = getattr(NonNvmlCudaPlatform, attr, None)
        if fn is not None and attr not in cls.__dict__:
            set_attr(cls, attr, fn)
    set_attr(cls, "_jittor_acl_non_nvml_patched", True)
    return True


def patch_minimax_h3_modulation(module):
    if getattr(module, "_jittor_acl_h3_mod_patched", False):
        return False
    if not _acl_active(jt):
        return False
    import torch
    import torch.nn.functional as F

    def _sel(tbl, indices):
        return tbl if int(tbl.shape[0]) == 1 else tbl.index_select(0, indices)

    _ONE_CACHE = {}
    def _one(t):
        k = str(t.dtype)
        v = _ONE_CACHE.get(k)
        if v is None:
            v = torch.ones((), dtype=t.dtype, device=t.device)
            _ONE_CACHE[k] = v
        return v

    def _to_dtype(t, dt):
        return t if t.dtype == dt else t.to(dt)

    def indexed_scale_shift_(x, shift, scale, indices):
        if int(x.shape[0]) == 0:
            return x
        s = _to_dtype(_sel(scale, indices), x.dtype)
        sh = _to_dtype(_sel(shift, indices), x.dtype)
        out = x * (s + _one(s)) + sh
        x.copy_(_to_dtype(out, x.dtype))
        return x

    try:
        from .acl_serving_kernels import acl_adaln_ops
        (
            _indexed_gate_acl,
            _rms_norm_indexed_scale_shift_acl,
            _indexed_gate_rms_norm_scale_shift_acl,
        ) = acl_adaln_ops()
    except Exception:
        _indexed_gate_acl = None
        _rms_norm_indexed_scale_shift_acl = None
        _indexed_gate_rms_norm_scale_shift_acl = None

    def indexed_gate(x, gate, other, indices):
        if int(x.shape[0]) == 0:
            return torch.empty_like(x)
        if _indexed_gate_acl is not None:
            fused = _indexed_gate_acl(x, gate, other, indices)
            if fused is not None:
                return fused
        g = _to_dtype(_sel(gate, indices), x.dtype)
        return _to_dtype(x + g * _to_dtype(other, x.dtype), x.dtype)

    def rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps):
        if int(x.shape[0]) == 0:
            return torch.empty_like(x)
        if _rms_norm_indexed_scale_shift_acl is not None:
            fused = _rms_norm_indexed_scale_shift_acl(x, weight, shift, scale, indices, eps)
            if fused is not None:
                return fused
        w = _to_dtype(weight, x.dtype)
        normed = F.rms_norm(x, (int(x.shape[-1]),), w, float(eps))
        s = _to_dtype(_sel(scale, indices), x.dtype)
        sh = _to_dtype(_sel(shift, indices), x.dtype)
        return _to_dtype(normed * (s + _one(s)) + sh, x.dtype)

    def indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, eps):
        if int(residual.shape[0]) == 0:
            return torch.empty_like(residual), torch.empty_like(residual)
        if _indexed_gate_rms_norm_scale_shift_acl is not None:
            fused = _indexed_gate_rms_norm_scale_shift_acl(
                residual, gate, branch, weight, shift, scale, indices, eps)
            if fused is not None:
                return fused
        dt = residual.dtype
        g = _to_dtype(_sel(gate, indices), dt)
        residual_out = _to_dtype(residual + g * _to_dtype(branch, dt), dt)
        w = _to_dtype(weight, dt)
        normed = F.rms_norm(residual_out, (int(residual_out.shape[-1]),), w, float(eps))
        s = _to_dtype(_sel(scale, indices), dt)
        sh = _to_dtype(_sel(shift, indices), dt)
        modulated_out = _to_dtype(normed * (s + _one(s)) + sh, dt)
        return residual_out, modulated_out

    set_attr(module, "indexed_scale_shift_", indexed_scale_shift_)
    set_attr(module, "indexed_gate", indexed_gate)
    set_attr(module, "rms_norm_indexed_scale_shift", rms_norm_indexed_scale_shift)
    set_attr(module, "indexed_gate_rms_norm_scale_shift", indexed_gate_rms_norm_scale_shift)
    set_attr(module, "_jittor_acl_h3_mod_patched", True)
    return True


def patch_topk_topp_sampler(module):
    if getattr(module, "_jittor_acl_flashinfer_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "flashinfer_sampler_supported", None)
    if orig is None:
        return False
    def _no_flashinfer():
        try:
            return orig()
        except ImportError:
            return False
    set_attr(module, "flashinfer_sampler_supported", _no_flashinfer)
    set_attr(module, "_jittor_acl_flashinfer_patched", True)
    return True


def patch_kernel_warmup(module):
    if getattr(module, "_jittor_acl_warmup_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "kernel_warmup", None)
    if orig is None:
        return False

    def acl_safe_kernel_warmup(worker):
        kc = getattr(getattr(worker, "vllm_config", None), "kernel_config", None)
        if kc is not None:
            kc.enable_jit_warmup = False
        return orig(worker)

    set_attr(module, "kernel_warmup", acl_safe_kernel_warmup)
    set_attr(module, "_jittor_acl_warmup_patched", True)
    return True




def patch_fused_qk_norm_rope(module):
    if getattr(module, "_jittor_acl_qk_rope_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "fused_qk_norm_rope", None)
    if orig is None:
        return False
    import torch
    import torch.nn.functional as F
    from jittor.kernels import acl_rotary_position_embedding

    _ROPE_CS_CACHE = {}

    def _get_cos_sin(rope_table, rotary_dim, dtype):
        ver = rope_table._autograd_version() if hasattr(rope_table, "_autograd_version") else -1
        key = (id(rope_table), ver, int(rotary_dim), str(dtype))
        entry = _ROPE_CS_CACHE.get(key)
        if entry is not None and entry[0] is rope_table:
            return entry[1], entry[2]
        half = rotary_dim // 2
        cos_h = rope_table[..., :half]
        sin_h = rope_table[..., half:rotary_dim]
        if cos_h.dtype != dtype:
            cos_h = cos_h.to(dtype)
            sin_h = sin_h.to(dtype)
        s_len = int(rope_table.shape[0])
        cos_4d = torch.cat((cos_h, cos_h), dim=-1).reshape(1, s_len, 1, rotary_dim).contiguous()
        sin_4d = torch.cat((sin_h, sin_h), dim=-1).reshape(1, s_len, 1, rotary_dim).contiguous()
        if len(_ROPE_CS_CACHE) >= 8:
            _ROPE_CS_CACHE.clear()
        _ROPE_CS_CACHE[key] = (rope_table, cos_4d, sin_4d)
        return cos_4d, sin_4d

    def acl_fused_qk_norm_rope(
        q, k, q_weight, k_weight, rope_table, eps=1e-6, interleaved=False, rotary_dim=None
    ):
        if interleaved:
            return orig(q, k, q_weight, k_weight, rope_table, eps=eps, interleaved=interleaved, rotary_dim=rotary_dim)
        head_dim = int(q.shape[-1])
        rdim = int(rope_table.shape[-1]) if rotary_dim is None else int(rotary_dim)
        dt = str(q.dtype).replace("torch.", "")
        if dt not in ("bfloat16", "float16", "float32") or rdim <= 0 or rdim > head_dim or (rdim & 1):
            return orig(q, k, q_weight, k_weight, rope_table, eps=eps, interleaved=interleaved, rotary_dim=rotary_dim)
        qw = q_weight if q_weight.dtype == q.dtype else q_weight.to(q.dtype)
        kw = k_weight if k_weight.dtype == k.dtype else k_weight.to(k.dtype)
        cos_4d, sin_4d = _get_cos_sin(rope_table, rdim, q.dtype)
        if rdim < head_dim:
            try:
                from .acl_serving_kernels import acl_fused_qk_norm_rope as run_fused_qk_norm_rope
                fused_qk = run_fused_qk_norm_rope(
                    q, k, qw, kw, cos_4d, sin_4d, eps=float(eps), rotary_dim=rdim
                )
                if fused_qk is not None:
                    return fused_qk
            except Exception:
                pass
        qn = F.rms_norm(q, (head_dim,), qw, eps)
        kn = F.rms_norm(k, (head_dim,), kw, eps)
        s_len = int(q.shape[0])
        q_heads = int(q.shape[1])
        k_heads = int(k.shape[1])
        if rdim == head_dim:
            q_out = acl_rotary_position_embedding(mode=0)(qn.reshape(1, s_len, q_heads, head_dim), cos_4d, sin_4d).reshape(s_len, q_heads, head_dim)
            k_out = acl_rotary_position_embedding(mode=0)(kn.reshape(1, s_len, k_heads, head_dim), cos_4d, sin_4d).reshape(s_len, k_heads, head_dim)
            return q_out, k_out
        q_rot = acl_rotary_position_embedding(mode=0)(qn[..., :rdim].contiguous().reshape(1, s_len, q_heads, rdim), cos_4d, sin_4d).reshape(s_len, q_heads, rdim)
        k_rot = acl_rotary_position_embedding(mode=0)(kn[..., :rdim].contiguous().reshape(1, s_len, k_heads, rdim), cos_4d, sin_4d).reshape(s_len, k_heads, rdim)
        q_out = torch.cat((q_rot, qn[..., rdim:]), dim=-1)
        k_out = torch.cat((k_rot, kn[..., rdim:]), dim=-1)
        return q_out, k_out

    set_attr(module, "fused_qk_norm_rope", acl_fused_qk_norm_rope)
    set_attr(module, "_jittor_acl_qk_rope_patched", True)
    return True




def patch_worker_kv_cache_alloc(module):
    """Allocate standalone per-layer contiguous KV cache tensors on ACL.

    vLLM 0.29 allocates a single monolithic int8 backing buffer across all
    layers and slices per-layer bfloat16 reinterpret_views out of it. On
    Jittor, passing a reinterpret_view slice as an in-place CodeOp output
    triggers a full-pool contiguous copy of the parent int8 tensor (41+ GiB).
    For uniform non-overlapping attention specs, allocating one standalone
    contiguous tensor per layer uses identical total HBM with zero view
    aliasing and enables zero-copy in-place KV updates.
    """
    if getattr(module, "_jittor_acl_kv_alloc_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "allocate_kv_cache", None)
    if orig is None:
        return False
    import torch

    def acl_allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes=None):
        plan, gdn_state = _acl_lookup_kv_cfg_gdn_plan(kv_cache_config)
        tensors = getattr(kv_cache_config, "kv_cache_tensors", None) or []
        if tensors:
            from vllm.v1.kv_cache_interface import (
                CircularBufferSpec,
                FullAttentionSpec,
                MLAAttentionSpec,
                MambaSpec,
                compute_layer_kv_cache_shape_bytes,
            )
            layer_to_group = {}
            for gid, grp in enumerate(kv_cache_config.kv_cache_groups):
                gspec = grp.kv_cache_spec
                spec_map = getattr(gspec, "kv_cache_specs", None)
                for lname in grp.layer_names:
                    layer_to_group[lname] = (gid, spec_map[lname] if spec_map is not None else gspec)
            kv_caches = {}
            ok = True
            num_blocks = int(kv_cache_config.num_blocks)
            if plan is not None:
                use_compact, mamba_slots = bool(plan[0]), min(num_blocks, int(plan[1]))
            else:
                use_compact, mamba_slots = False, num_blocks
            for tensor in tensors:
                for lname in tensor.layers:
                    if lname not in layer_to_group:
                        ok = False
                        break
                    gid, spec = layer_to_group[lname]
                    bsize = int(kernel_block_sizes[gid]) if (kernel_block_sizes and gid < len(kernel_block_sizes)) else int(spec.block_size)
                    if isinstance(spec, FullAttentionSpec) and not isinstance(spec, (MLAAttentionSpec, CircularBufferSpec)):
                        ratio = max(1, int(spec.block_size) // bsize)
                        num_kernel_blocks = num_blocks * ratio
                        shape = (2, num_kernel_blocks, bsize, int(spec.num_kv_heads), int(spec.head_size))
                        buf = torch.zeros(shape, dtype=spec.dtype, device=device)
                        jt.sync([buf])
                        kv_caches[lname] = buf
                    elif isinstance(spec, MambaSpec) or (hasattr(spec, "shapes") and hasattr(spec, "dtypes")):
                        # GDN 2-state uses compacted mamba_slots (matching patch_gdn_attn_acl);
                        # 1-state PLE short-conv keeps full num_blocks (only 1 layer).
                        slots = mamba_slots if len(spec.shapes) == 2 else num_blocks
                        states = []
                        for sh, dt in zip(spec.shapes, spec.dtypes):
                            st = torch.zeros((slots, *sh), dtype=dt, device=device)
                            jt.sync([st])
                            states.append(st)
                        kv_caches[lname] = tuple(states)
                    elif hasattr(spec, "dtype"):
                        # Key-only / circular / MLA side-cache specs (e.g. Qwen4 QSA raw & compressed caches)
                        shape_bytes = compute_layer_kv_cache_shape_bytes(spec, num_blocks, bsize)
                        elem_size = int(torch.empty((), dtype=spec.dtype).element_size())
                        shape = (*shape_bytes[:-1], int(shape_bytes[-1]) // elem_size)
                        buf = torch.zeros(shape, dtype=spec.dtype, device=device)
                        jt.sync([buf])
                        kv_caches[lname] = buf
                    else:
                        ok = False
                        break
                if not ok:
                    break
            if ok and len(kv_caches) > 0:
                if gdn_state is not None:
                    gdn_state["allocated"] = (use_compact, int(mamba_slots))
                return kv_caches
            # Do not enter the original allocator with partially allocated
            # standalone tensors still live. This would briefly hold two KV
            # pools and turn an unsupported-spec fallback into OOM.
            kv_caches.clear()
            # Drop loop-local aliases as well.  Python keeps the last ``buf``
            # or ``st`` alive after the loop, even after the dictionary clears.
            try:
                del buf
            except UnboundLocalError:
                pass
            try:
                del states
            except UnboundLocalError:
                pass
            try:
                del st
            except UnboundLocalError:
                pass
            try:
                del tensor
            except UnboundLocalError:
                pass
            try:
                del spec
            except UnboundLocalError:
                pass
            jt.gc()
        if gdn_state is not None:
            gdn_state["allocated"] = (False, int(getattr(kv_cache_config, "num_blocks", 0)))
        return orig(kv_cache_config, device, layout, kernel_block_sizes=kernel_block_sizes)

    zeroer_cls = getattr(module, "KVBlockZeroer", None)
    if zeroer_cls is not None and not getattr(zeroer_cls, "_jittor_acl_zeroer_patched", False):
        def acl_zeroer_init(self, *args, **kwargs):
            self.device = kwargs.get("device") if "device" in kwargs else (args[-1] if args else None)
            self._meta = None
        set_attr(zeroer_cls, "__init__", acl_zeroer_init)
        set_attr(zeroer_cls, "_jittor_acl_zeroer_patched", True)
    set_attr(module, "allocate_kv_cache", acl_allocate_kv_cache)
    set_attr(module, "_jittor_acl_kv_alloc_patched", True)
    try:
        import vllm.v1.worker.gpu_model_runner as _gmr
        if hasattr(_gmr, "allocate_kv_cache"):
            set_attr(_gmr, "allocate_kv_cache", acl_allocate_kv_cache)
    except Exception:
        pass
    return True




def patch_gpu_model_runner_replay(module):
    """Keep auto_graph_replay off during variable-length prefill on ACL.

    Prefill shapes vary across prompts and hold multi-GiB intermediate
    activation buffers when captured in auto_graph_replay, causing both TTFT
    capture overhead and OOM on long contexts. Decode steps (max_query_len==1)
    have tiny fixed-shape activations and benefit from ACLGraph replay.
    """
    cls = getattr(module, "GPUModelRunner", None)
    if cls is None or getattr(cls, "_jittor_acl_prefill_noreplay_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(cls, "_model_forward", None)
    if orig is None:
        return False
    from .triton_attn import _ReplayModel

    def acl_model_forward(self, *args, **kwargs):
        if os.environ.get("JITTOR_VLLM_DECODE_REPLAY", "1") == "1":
            model = getattr(self, "model", None)
            if model is not None and not isinstance(model, _ReplayModel):
                object.__setattr__(self, "model", _ReplayModel(model))
        with jt.flag_scope(auto_graph_replay=0):
            return orig(self, *args, **kwargs)

    orig_exec = getattr(cls, "execute_model", None)
    if orig_exec is not None:
        def acl_execute_model(self, *args, **kwargs):
            with jt.flag_scope(auto_graph_replay=0):
                return orig_exec(self, *args, **kwargs)
        set_attr(cls, "execute_model", acl_execute_model)

    orig_samp = getattr(cls, "sample_tokens", None)
    if orig_samp is not None:
        def acl_sample_tokens(self, *args, **kwargs):
            with jt.flag_scope(auto_graph_replay=0):
                return orig_samp(self, *args, **kwargs)
        set_attr(cls, "sample_tokens", acl_sample_tokens)

    orig_init_kv = getattr(cls, "initialize_kv_cache", None)
    if orig_init_kv is not None and not getattr(cls, "_jittor_acl_init_kv_cfg_patched", False):
        def acl_initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
            vcfg = getattr(self, "vllm_config", None)
            _ACL_WORKER_VLLM_CONFIG[0] = vcfg
            if not _acl_kv_cfg_has_gdn(kv_cache_config):
                return orig_init_kv(self, kv_cache_config, *args, **kwargs)
            plan = _acl_resolve_gdn_pool_plan(vcfg, kv_cache_config)
            state = {"plan": plan, "allocated": None}
            if vcfg is not None:
                _acl_set_vcfg_gdn_state(vcfg, state)
            kv_key = id(kv_cache_config)
            prev_entry = _ACL_KV_CFG_PLANS.get(kv_key)
            _ACL_KV_CFG_PLANS[kv_key] = (kv_cache_config, plan, state)
            try:
                return orig_init_kv(self, kv_cache_config, *args, **kwargs)
            finally:
                if prev_entry is None:
                    _ACL_KV_CFG_PLANS.pop(kv_key, None)
                else:
                    _ACL_KV_CFG_PLANS[kv_key] = prev_entry
                state["plan"] = None
        set_attr(cls, "initialize_kv_cache", acl_initialize_kv_cache)
        set_attr(cls, "_jittor_acl_init_kv_cfg_patched", True)
    set_attr(cls, "_model_forward", acl_model_forward)
    set_attr(cls, "_jittor_acl_prefill_noreplay_patched", True)
    return True


def patch_minimax_h3_transformer(module):
    """Make MiniMaxH3AdalnProj emit contiguous chunks in one tiny transpose."""
    cls = getattr(module, "MiniMaxH3AdalnProj", None)
    if cls is None or getattr(cls, "_jittor_acl_adaln_patched", False):
        return False
    if not _acl_active(jt):
        return False
    import torch
    import torch.nn.functional as F

    def acl_adaln_forward(self, t_emb):
        x = F.silu(t_emb)
        x, _ = self.linear(x.to(torch.bfloat16))
        m = int(x.shape[0])
        x = x.view(m * self.modality_num, self.expand_ratio, self.hidden_size)
        x = x.transpose(0, 1).contiguous()
        return tuple(x[i] for i in range(self.expand_ratio))

    set_attr(cls, "forward", acl_adaln_forward)
    set_attr(cls, "_jittor_acl_adaln_patched", True)

    dit_cls = getattr(module, "MiniMaxH3DiTModel", None)
    if (dit_cls is not None
            and not getattr(dit_cls, "_jittor_acl_replay_patched", False)
            and os.environ.get("JITTOR_OMNI_DIT_REPLAY", "1") != "0"):
        orig_dit_fwd = dit_cls.forward
        _VAR_SLOT = object()
        _HOST_META_KEYS = frozenset((
            "cu_seqlens_q", "cu_seqlens_k", "cu_seqlens",
            "seqlens_q", "seqlens_k", "seq_lens",
        ))
        _HOST_META_CACHE = {}

        class _UnsupportedReplayArg(Exception):
            pass

        def _host_meta_tuple(var):
            ver = var._autograd_version() if hasattr(var, "_autograd_version") else -1
            shape = tuple(int(d) for d in var.shape)
            ckey = (id(var), ver, shape)
            hit = _HOST_META_CACHE.get(ckey)
            if hit is not None and hit[0] is var:
                return hit[1]
            vals = tuple(int(x) for x in var.numpy().reshape(-1).tolist())
            if len(_HOST_META_CACHE) >= 32:
                _HOST_META_CACHE.clear()
            _HOST_META_CACHE[ckey] = (var, vals)
            return vals

        def _extract_tree(obj, key_name, dyn_vars, in_packed=False):
            if isinstance(obj, jt.Var):
                shape = tuple(int(d) for d in obj.shape)
                dt = str(obj.dtype)
                is_host_meta = (
                    key_name in _HOST_META_KEYS
                    or (in_packed and dt in ("int32", "int64", "torch.int32", "torch.int64") and int(obj.numel()) <= 64)
                )
                if is_host_meta:
                    # Exact int values are part of rkey; keep out of dyn_vars so host _to_int_list() does not force rebuild.
                    return obj, ("meta_var", shape, dt, _host_meta_tuple(obj))
                idx = len(dyn_vars)
                dyn_vars.append(obj)
                return (_VAR_SLOT, idx), ("var", idx, shape, dt)
            if obj is None or isinstance(obj, (bool, int, float, str)):
                return obj, ("prim", type(obj).__name__, obj)
            if isinstance(obj, dict):
                tmpl_d = {}
                sig_items = []
                child_packed = in_packed or (isinstance(key_name, str) and "packed_seq" in key_name)
                for k in sorted(obj.keys()):
                    if not isinstance(k, (str, int, bool)):
                        raise _UnsupportedReplayArg()
                    t_c, s_c = _extract_tree(obj[k], k, dyn_vars, child_packed)
                    tmpl_d[k] = t_c
                    sig_items.append((k, s_c))
                return tmpl_d, ("dict", tuple(sig_items))
            if isinstance(obj, (list, tuple)):
                t_items = []
                s_items = []
                for elem in obj:
                    t_c, s_c = _extract_tree(elem, None, dyn_vars, in_packed)
                    t_items.append(t_c)
                    s_items.append(s_c)
                if isinstance(obj, list):
                    return t_items, ("list", tuple(s_items))
                return tuple(t_items), ("tuple", tuple(s_items))
            import dataclasses as _dc
            if _dc.is_dataclass(obj) and not isinstance(obj, type):
                dc_dyn = []
                f_sigs = []
                for f in _dc.fields(obj):
                    _, s_c = _extract_tree(getattr(obj, f.name), f.name, dc_dyn, in_packed)
                    if dc_dyn:
                        raise _UnsupportedReplayArg()
                    f_sigs.append((f.name, s_c))
                return obj, ("dataclass", type(obj), tuple(f_sigs))
            raise _UnsupportedReplayArg()

        def _rebuild_tree(tmpl, dyn_vals):
            if isinstance(tmpl, tuple) and len(tmpl) == 2 and tmpl[0] is _VAR_SLOT:
                return dyn_vals[tmpl[1]]
            if isinstance(tmpl, dict):
                return {k: _rebuild_tree(v, dyn_vals) for k, v in tmpl.items()}
            if isinstance(tmpl, list):
                return [_rebuild_tree(v, dyn_vals) for v in tmpl]
            if isinstance(tmpl, tuple):
                return tuple(_rebuild_tree(v, dyn_vals) for v in tmpl)
            return tmpl

        def acl_dit_forward(self, *args, **kwargs):
            if args or self.training or not getattr(jt.flags, "no_grad", 0):
                return orig_dit_fwd(self, *args, **kwargs)
            dyn_vars = []
            try:
                tmpl_kw, rkey = _extract_tree(kwargs, None, dyn_vars, False)
            except _UnsupportedReplayArg:
                return orig_dit_fwd(self, *args, **kwargs)
            if not dyn_vars:
                return orig_dit_fwd(self, *args, **kwargs)
            cache = self.__dict__.get("_jittor_acl_dit_replays")
            if cache is None:
                from collections import OrderedDict
                cache = OrderedDict()
                self.__dict__["_jittor_acl_dit_replays"] = cache
            entry = cache.get(rkey)
            if entry is not None:
                cache.move_to_end(rkey)
                gr, box = entry
                box[0] = tmpl_kw
                return gr(*dyn_vars)
            box = [tmpl_kw]

            def _step(*dyn_vals):
                call_kw = _rebuild_tree(box[0], dyn_vals)
                with jt.flag_scope(auto_graph_replay=0):
                    return orig_dit_fwd(self, **call_kw)

            gr = jt.graph_replay(_step)
            cache[rkey] = (gr, box)
            while len(cache) > 2:
                _, (old_gr, _) = cache.popitem(last=False)
                old_gr.invalidate()
            return gr(*dyn_vars)

        set_attr(dit_cls, "forward", acl_dit_forward)
        set_attr(dit_cls, "_jittor_acl_replay_patched", True)
    return True


def patch_vllm_omni_rms_norm(module):
    """Route vllm-omni diffusion RMSNorm to native Ascend aclnnRmsNorm / aclnnAddRmsNorm."""
    cls = getattr(module, "RMSNorm", None)
    if cls is None or getattr(cls, "_jittor_acl_rmsnorm_patched", False):
        return False
    if not _acl_active(jt):
        return False

    def acl_rms_forward(self, x, residual=None):
        eps = float(self.variance_epsilon)
        w = self.weight
        if residual is not None:
            out, updated_res = jt.nn.fused_add_rms_norm(x, residual, w, eps)
            return out, updated_res
        return jt.nn.rms_norm(x, w, eps)

    set_attr(cls, "forward_cuda", acl_rms_forward)
    set_attr(cls, "forward_native", acl_rms_forward)
    set_attr(cls, "_jittor_acl_rmsnorm_patched", True)

    vae_cls = getattr(module, "RMSNormVAE", None)
    if vae_cls is not None and not getattr(vae_cls, "_jittor_acl_rmsnorm_vae_patched", False):
        def acl_rms_vae_forward(self, x):
            g = self.gamma_rmsnorm
            if g is None:
                g = self.gamma.reshape(-1)
                self.gamma_rmsnorm = g
            if self.channel_first:
                out = jt.nn.rms_norm(x.transpose(1, -1), g, float(self.epsilon)).transpose(1, -1)
            else:
                out = jt.nn.rms_norm(x, g, float(self.epsilon))
            if self.bias is not None:
                out = out + self.bias
            return out

        set_attr(vae_cls, "forward_cuda", acl_rms_vae_forward)
        set_attr(vae_cls, "forward_native", acl_rms_vae_forward)
        set_attr(vae_cls, "_jittor_acl_rmsnorm_vae_patched", True)
    return True



def patch_gemma_rms_norm_acl(module):
    """Route GemmaRMSNorm (Qwen3.5/3.8 Qwen3NextRMSNorm) to native CANN aclnnGemmaRmsNorm."""
    if getattr(module, "_jittor_acl_gemma_rms_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "GemmaRMSNorm", None)
    if cls is None:
        return False
    import jittor.kernels as jtk

    def acl_gemma_forward(self, x, residual=None):
        if isinstance(x, jt.Var) and str(x.dtype).removeprefix("torch.") in ("bfloat16", "float16", "float32"):
            w = self.weight
            if str(w.dtype).removeprefix("torch.") != str(x.dtype).removeprefix("torch."):
                w = w.cast(x.dtype)
            return jtk.acl_gemma_rms_norm(x, w, eps=float(self.variance_epsilon), residual=residual)
        # Fallback
        w = self.weight.float() + 1.0
        if residual is not None:
            x = x + residual
            return (x.float() * jt.rsqrt((x.float() ** 2).mean(-1, keepdims=True) + float(self.variance_epsilon)) * w).cast(x.dtype), x
        return (x.float() * jt.rsqrt((x.float() ** 2).mean(-1, keepdims=True) + float(self.variance_epsilon)) * w).cast(x.dtype)

    set_attr(cls, "forward_cuda", acl_gemma_forward)
    set_attr(cls, "forward_native", acl_gemma_forward)
    set_attr(module, "_jittor_acl_gemma_rms_patched", True)
    return True


def patch_qwen3_next_attn_acl(module):
    """Route Qwen3NextAttention._project_qkv_gate to 40-AIV fused Ascend C QK-Norm + M-RoPE + Gate."""
    if getattr(module, "_jittor_acl_qwen3_next_attn_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "Qwen3NextAttention", None)
    if cls is None:
        return False
    from .acl_qk_rope import acl_fused_qk_rmsnorm_rope_gate
    orig_init = cls.__init__
    orig_proj = cls._project_qkv_gate

    def acl_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.use_fused_qk_norm_rope_gate = False

    def acl_project_qkv_gate(self, qkv, positions):
        if (os.environ.get("JITTOR_VLLM_ACL_FUSED_QK_ROPE", "1") != "0"
                and getattr(self, "attn_output_gate", False)
                and int(getattr(self, "head_dim", 0)) == 256
                and int(getattr(self.rotary_emb, "rotary_dim", 0)) == 64
                and getattr(self.rotary_emb, "is_neox_style", True)
                and isinstance(qkv, jt.Var)
                and str(qkv.dtype).removeprefix("torch.") == "bfloat16"):
            cache_tup = getattr(self, "_acl_qk_rope_cache", None)
            if cache_tup is None:
                cs_f32 = self.rotary_emb.cos_sin_cache.float32().contiguous().stop_grad()
                qw_bf = self.q_norm.weight.bfloat16().contiguous().stop_grad()
                kw_bf = self.k_norm.weight.bfloat16().contiguous().stop_grad()
                jt.sync([cs_f32, qw_bf, kw_bf])
                mrope_sec = getattr(self.rotary_emb, "mrope_section", None) or (11, 11, 10)
                mrope_inter = bool(getattr(self.rotary_emb, "mrope_interleaved", True))
                eps = float(self.q_norm.variance_epsilon)
                cache_tup = (cs_f32, qw_bf, kw_bf, mrope_sec, mrope_inter, eps)
                self._acl_qk_rope_cache = cache_tup
            cs_f32, qw_bf, kw_bf, mrope_sec, mrope_inter, eps = cache_tup
            return acl_fused_qk_rmsnorm_rope_gate(
                qkv, qw_bf, kw_bf, cs_f32, positions,
                int(self.num_heads), int(self.num_kv_heads),
                head_dim=256, rotary_dim=64, eps=eps,
                mrope_section=mrope_sec, mrope_interleaved=mrope_inter,
            )
        return orig_proj(self, qkv, positions)

    set_attr(cls, "__init__", acl_init)
    set_attr(cls, "_project_qkv_gate", acl_project_qkv_gate)
    set_attr(module, "_jittor_acl_qwen3_next_attn_patched", True)
    return True


def patch_platform_block_size_acl(module):
    """Round hybrid GDN attention block_size to a multiple of 128 on ACL so IncreFlashAttention uses blockSize=128."""
    if getattr(module, "_jittor_acl_block_size_128_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "Platform", None)
    if cls is None:
        return False
    orig_update = getattr(cls, "update_block_size_for_backend", None)
    if orig_update is None:
        return False
    orig_func = orig_update.__func__ if hasattr(orig_update, "__func__") else orig_update

    @classmethod
    def acl_update_block_size(klass, vllm_config):
        orig_func(klass, vllm_config)
        if os.environ.get("JITTOR_VLLM_ACL_HYBRID_BS128", "1") == "0":
            return
        cache_config = vllm_config.cache_config
        bs = getattr(cache_config, "block_size", None)
        if not bs or bs % 128 == 0:
            return
        try:
            from vllm.config import get_layers_from_vllm_config
            from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
            attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
            has_gdn = any(layer.get_attn_backend().get_name() == "GDN_ATTN" for layer in attn_layers.values())
        except Exception:
            has_gdn = False
        if not has_gdn:
            return
        kbs = 128
        new_bs = ((bs + kbs - 1) // kbs) * kbs
        if cache_config.mamba_cache_mode == "align":
            cache_config.mamba_block_size = new_bs
        if cache_config.mamba_page_size_padded is not None:
            per_tok = cache_config.mamba_page_size_padded // bs
            cache_config.mamba_page_size_padded = new_bs * per_tok
        cache_config.block_size = new_bs

    set_attr(cls, "update_block_size_for_backend", acl_update_block_size)
    set_attr(module, "_jittor_acl_block_size_128_patched", True)
    return True



def patch_qwen_triton_warmup_acl(module):
    """Skip NVIDIA Triton GDN/conv1d kernel warmup on Ascend ACL (we use Ascend C kernels)."""
    if getattr(module, "_jittor_acl_qwen_triton_warmup_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if hasattr(module, "qwen_triton_warmup"):
        set_attr(module, "qwen_triton_warmup", lambda *a, **kw: None)
    set_attr(module, "_jittor_acl_qwen_triton_warmup_patched", True)
    return True


def patch_mrope_acl(module):
    """Route MRotaryEmbedding.forward_cuda to pure-tensor forward_native on ACL (zero Triton)."""
    if getattr(module, "_jittor_acl_mrope_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "MRotaryEmbedding", None)
    if cls is None:
        return False
    set_attr(cls, "forward_cuda", cls.forward_native)
    if hasattr(cls, "get_next_input_positions_tensor"):
        def acl_get_next_input_positions_tensor(
            out, out_offset, mrope_position_delta, context_len, num_new_tokens
        ):
            import numpy as np
            dt = np.dtype(str(out.dtype).removeprefix("torch."))
            values = np.arange(
                mrope_position_delta + context_len,
                mrope_position_delta + context_len + num_new_tokens,
                dtype=dt,
            )
            out[:, out_offset : out_offset + num_new_tokens] = values
        set_attr(cls, "get_next_input_positions_tensor", staticmethod(acl_get_next_input_positions_tensor))
    set_attr(module, "_jittor_acl_mrope_patched", True)
    return True


import weakref

_ACL_MAX_NUM_SEQS = [16]
_ACL_GDN_COMPACT_ENABLED = [False]
_ACL_WORKER_VLLM_CONFIG = [None]
_ACL_VCFG_GDN_STATE = weakref.WeakKeyDictionary()
_ACL_VCFG_GDN_STATE_BY_ID = {}
_ACL_KV_CFG_PLANS = {}


def _acl_get_vcfg_gdn_state(vllm_config):
    if vllm_config is None:
        return None
    try:
        return _ACL_VCFG_GDN_STATE.get(vllm_config)
    except TypeError:
        entry = _ACL_VCFG_GDN_STATE_BY_ID.get(id(vllm_config))
        return entry[1] if (entry is not None and entry[0] is vllm_config) else None


def _acl_set_vcfg_gdn_state(vllm_config, state):
    if vllm_config is None:
        return
    try:
        _ACL_VCFG_GDN_STATE[vllm_config] = state
    except TypeError:
        _ACL_VCFG_GDN_STATE_BY_ID[id(vllm_config)] = (vllm_config, state)


def _acl_lookup_kv_cfg_gdn_plan(kv_cache_config):
    entry = _ACL_KV_CFG_PLANS.get(id(kv_cache_config))
    if entry is not None and entry[0] is kv_cache_config:
        return entry[1], entry[2]
    return None, None


def _acl_kv_cfg_has_gdn(kv_cache_config) -> bool:
    for grp in getattr(kv_cache_config, "kv_cache_groups", None) or ():
        gspec = getattr(grp, "kv_cache_spec", None)
        spec_map = getattr(gspec, "kv_cache_specs", None)
        specs = spec_map.values() if spec_map is not None else (gspec,)
        for spec in specs:
            if spec is not None and hasattr(spec, "shapes") and hasattr(spec, "dtypes"):
                try:
                    if len(spec.shapes) == 2:
                        return True
                except Exception:
                    pass
    return False


def _acl_resolve_gdn_pool_plan(vllm_config, kv_cache_config):
    num_blocks = int(kv_cache_config.num_blocks)
    is_hybrid = len(kv_cache_config.kv_cache_groups) > 1
    use_compact = bool(
        is_hybrid and vllm_config is not None and _acl_gdn_compact_allowed(vllm_config)
    )
    mamba_slots = min(num_blocks, _acl_mamba_slot_budget(vllm_config)) if use_compact else num_blocks
    return use_compact, int(mamba_slots)


def _acl_gdn_compact_allowed(vllm_config=None) -> bool:
    if os.environ.get("JITTOR_VLLM_ACL_MAMBA_COMPACT", "1") == "0":
        return False
    if vllm_config is not None:
        cc = getattr(vllm_config, "cache_config", None)
        if cc is not None:
            if getattr(cc, "mamba_cache_mode", "none") != "none":
                return False
            if bool(getattr(cc, "enable_prefix_caching", False)):
                return False
    return True


def _acl_mamba_slot_budget(vllm_config=None):
    if vllm_config is not None:
        try:
            _ACL_MAX_NUM_SEQS[0] = max(1, int(vllm_config.scheduler_config.max_num_seqs))
        except Exception:
            pass
    env = os.environ.get("JITTOR_VLLM_ACL_MAMBA_SLOTS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(_ACL_MAX_NUM_SEQS[0] * 2 + 8, 40)


def patch_kv_cache_utils_acl(module):
    """Reserve compact standalone Mamba state HBM once per worker before get_kv_cache_configs unifies num_blocks."""
    if getattr(module, "_jittor_acl_kv_budget_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "get_kv_cache_configs", None)
    if orig is None:
        return False

    def acl_get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory):
        _ACL_WORKER_VLLM_CONFIG[0] = vllm_config
        _ACL_GDN_COMPACT_ENABLED[0] = _acl_gdn_compact_allowed(vllm_config)
        if not _ACL_GDN_COMPACT_ENABLED[0]:
            return orig(vllm_config, kv_cache_specs, available_memory)
        mamba_slots = _acl_mamba_slot_budget(vllm_config)
        adjusted = []
        for specs_one, avail in zip(kv_cache_specs, available_memory):
            mamba_bytes = 0
            has_attn = False
            for spec in specs_one.values():
                if hasattr(spec, "shapes") and hasattr(spec, "dtypes") and hasattr(spec, "state_content_size_bytes"):
                    mamba_bytes += int(mamba_slots) * int(spec.state_content_size_bytes)
                elif hasattr(spec, "num_kv_heads"):
                    has_attn = True
            if has_attn and mamba_bytes > 0:
                reserve = mamba_bytes + 512 * 1024 * 1024
                if avail > reserve:
                    avail = avail - reserve
            adjusted.append(avail)
        return orig(vllm_config, kv_cache_specs, adjusted)

    set_attr(module, "get_kv_cache_configs", acl_get_kv_cache_configs)
    set_attr(module, "_jittor_acl_kv_budget_patched", True)
    return True


def patch_mamba_base_acl(module):
    """Allow MambaBase.bind_kv_cache to directly accept standalone contiguous state tuples on ACL."""
    if getattr(module, "_jittor_acl_mamba_bind_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "MambaBase", None)
    if cls is None:
        return False
    orig_bind = cls.bind_kv_cache

    def acl_bind_kv_cache(self, kv_cache):
        if isinstance(kv_cache, tuple):
            self.kv_cache = kv_cache
            return
        return orig_bind(self, kv_cache)

    set_attr(cls, "bind_kv_cache", acl_bind_kv_cache)
    set_attr(module, "_jittor_acl_mamba_bind_patched", True)
    return True


def patch_gdn_attn_acl(module):
    """Compact GDN physical block IDs into [0, mamba_slots) for standalone hybrid state tensors on ACL."""
    if getattr(module, "_jittor_acl_gdn_compact_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "GDNAttentionMetadataBuilder", None)
    if cls is None:
        return False
    from collections import OrderedDict
    import torch

    orig_init = cls.__init__
    orig_build = cls.build

    def _sync_gdn_pool(self):
        vcfg = getattr(self, "vllm_config", None)
        allowed = bool(vcfg is not None and _acl_gdn_compact_allowed(vcfg))
        state = _acl_get_vcfg_gdn_state(vcfg)
        info = None if state is None else (state.get("allocated") or state.get("plan"))
        if info is not None:
            pool_compact, pool_slots = bool(info[0]), int(info[1])
            if pool_compact and not allowed:
                raise RuntimeError(
                    "ACL GDN state pool is compacted, but metadata builder configuration "
                    "disallows compaction (e.g. prefix caching or mamba_cache_mode != 'none')."
                )
            target = (bool(pool_compact and allowed), pool_slots)
        else:
            target = (False, _acl_mamba_slot_budget(vcfg))
        if getattr(self, "_acl_bound_pool", None) != target:
            self._acl_bound_pool = target
            self._acl_compact_on = target[0]
            self._acl_mamba_slots = target[1]
            self._acl_slot_map = OrderedDict()
            self._acl_free_slots = list(range(1, max(1, target[1])))

    def acl_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._acl_bound_pool = None
        _sync_gdn_pool(self)

    def _remap_ids(self, phys_ids):
        slot_map = self._acl_slot_map
        free_slots = self._acl_free_slots
        live_set = {p for p in phys_ids if p > 0}
        out = []
        for p in phys_ids:
            if p <= 0:
                out.append(0)
            elif p in slot_map:
                slot_map.move_to_end(p)
                out.append(slot_map[p])
            else:
                if free_slots:
                    s = free_slots.pop(0)
                else:
                    # Evict oldest phys_id not in the active batch.
                    evict_p = None
                    for cand_p in slot_map:
                        if cand_p not in live_set:
                            evict_p = cand_p
                            break
                    if evict_p is None:
                        raise RuntimeError(
                            f"ACL compact Mamba slot pool exhausted (slots={self._acl_mamba_slots}, live={len(live_set)}). "
                            "Increase JITTOR_VLLM_ACL_MAMBA_SLOTS."
                        )
                    s = slot_map.pop(evict_p)
                slot_map[p] = s
                out.append(s)
        return out

    def acl_build(self, *args, **kwargs):
        _sync_gdn_pool(self)
        meta = orig_build(self, *args, **kwargs)
        if not getattr(self, "_acl_compact_on", False):
            return meta
        si = getattr(meta, "non_spec_state_indices_tensor", None)
        if si is not None and int(si.numel()) > 0:
            import numpy as np
            n = int(si.numel())
            # Fast zero-D2H-sync path: read CPU block_table col 0 attached by BlockTable.get_device_tensor!
            cm = args[1] if len(args) > 1 else kwargs.get("common_attn_metadata")
            bt = getattr(cm, "block_table_tensor", None) if cm is not None else None
            col0 = getattr(bt, "_jittor_acl_bt_col0", None) if bt is not None else None
            if (col0 is not None and len(col0) == n
                    and getattr(getattr(self, "vllm_config", None), "cache_config", None) is not None
                    and self.vllm_config.cache_config.mamba_cache_mode == "none"
                    and getattr(meta, "spec_sequence_masks", None) is None):
                phys_ids = [int(x) for x in col0.tolist()]
            else:
                phys_ids = [int(x) for x in si.cpu().tolist()]
            compact = _remap_ids(self, phys_ids)
            # Reuse a static NPU buffer + async prefix copy (zero allocation, zero host sync!)
            buf = getattr(self, "_acl_remap_buf", None)
            if buf is None or int(buf.shape[0]) < n:
                cap = max(n, int(getattr(self, "_acl_mamba_slots", 64)))
                buf = torch.zeros((cap,), dtype=si.dtype, device=si.device)
                jt.sync([buf])
                self._acl_remap_buf = buf
            arr = np.asarray(compact, dtype=np.int32)
            from jittor.kernels import copy_prefix_async
            src = jt.array(arr, dtype=buf.dtype)
            if buf._storage_is_contiguous() and copy_prefix_async(buf, src):
                remapped = buf[:n]
            else:
                remapped = torch.tensor(compact, dtype=si.dtype, device=si.device)
            meta.non_spec_state_indices_tensor = remapped
            if getattr(meta, "prefill_state_indices", None) is not None:
                nd = int(getattr(meta, "num_decodes", 0) or 0)
                if nd > 0 and getattr(meta, "spec_sequence_masks", None) is None:
                    meta.prefill_state_indices = remapped[nd:]
                else:
                    meta.prefill_state_indices = remapped
        return meta

    set_attr(cls, "__init__", acl_init)
    set_attr(cls, "build", acl_build)
    set_attr(module, "_jittor_acl_gdn_compact_patched", True)
    return True




def patch_block_table_acl_col0(module):
    """Attach zero-copy CPU col-0 view to BlockTable.get_device_tensor on ACL to avoid D2H syncs."""
    if getattr(module, "_jittor_acl_bt_col0_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "BlockTable", None)
    if cls is None:
        return False
    orig_get = cls.get_device_tensor

    def acl_get_device_tensor(self, num_reqs):
        t = orig_get(self, num_reqs)
        try:
            bt_np = self.block_table.np
            if bt_np is not None and bt_np.ndim >= 2:
                t._jittor_acl_bt_col0 = bt_np[:num_reqs, 0]
        except Exception:
            pass
        return t

    set_attr(cls, "get_device_tensor", acl_get_device_tensor)
    set_attr(module, "_jittor_acl_bt_col0_patched", True)
    return True


PATCHES = {
    "vllm.v1.core.kv_cache_utils": patch_kv_cache_utils_acl,
    "vllm.model_executor.layers.mamba.abstract": patch_mamba_base_acl,
    "vllm.v1.attention.backends.gdn_attn": patch_gdn_attn_acl,
    "vllm.v1.worker.block_table": patch_block_table_acl_col0,
    "vllm.model_executor.warmup.qwen_triton_warmup": patch_qwen_triton_warmup_acl,
    "vllm.model_executor.layers.rotary_embedding.mrope": patch_mrope_acl,
    "vllm.model_executor.layers.layernorm": patch_gemma_rms_norm_acl,
    "vllm.model_executor.models.qwen3_next": patch_qwen3_next_attn_acl,
    "vllm.v1.worker.gpu_model_runner": patch_gpu_model_runner_replay,
    "vllm.v1.worker.utils": patch_worker_kv_cache_alloc,
    "vllm_omni.diffusion.layers.fused_qk_norm_rope": patch_fused_qk_norm_rope,
    "vllm.model_executor.warmup.kernel_warmup": patch_kernel_warmup,
    "vllm.v1.sample.ops.topk_topp_sampler": patch_topk_topp_sampler,
    "vllm.platforms": patch_vllm_platforms,
    "vllm.platforms.interface": patch_platform_block_size_acl,
    "vllm_omni.platforms": patch_vllm_omni_platforms,
    "vllm_omni.platforms.cuda.platform": patch_vllm_omni_cuda_platform,
    "vllm_omni.diffusion.attention.ops.minimax_h3_modulation": patch_minimax_h3_modulation,
    "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer": patch_minimax_h3_transformer,
    "vllm_omni.diffusion.layers.norm": patch_vllm_omni_rms_norm,
}
