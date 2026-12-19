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
        tensors = getattr(kv_cache_config, "kv_cache_tensors", None) or []
        if len(tensors) == 1 and getattr(layout, "name", None) in ("LBNHC", "BNHC"):
            tensor = tensors[0]
            # Check no shared_by overlays and single AttentionSpec group
            if not getattr(tensor, "shared_by", None) and len(kv_cache_config.kv_cache_groups) == 1:
                group = kv_cache_config.kv_cache_groups[0]
                spec = group.kv_cache_spec
                if hasattr(spec, "num_kv_heads") and hasattr(spec, "head_size") and hasattr(spec, "dtype"):
                    num_blocks = int(kv_cache_config.num_blocks)
                    bsize = int(kernel_block_sizes[0]) if (kernel_block_sizes and len(kernel_block_sizes) > 0) else int(spec.block_size)
                    shape = (2, num_blocks, bsize, int(spec.num_kv_heads), int(spec.head_size))
                    kv_caches = {}
                    for lname in tensor.layers:
                        buf = torch.empty(shape, dtype=spec.dtype, device=device)
                        jt.sync([buf])
                        kv_caches[lname] = buf
                    return kv_caches
        return orig(kv_cache_config, device, layout, kernel_block_sizes=kernel_block_sizes)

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


PATCHES = {
    "vllm.v1.worker.gpu_model_runner": patch_gpu_model_runner_replay,
    "vllm.v1.worker.utils": patch_worker_kv_cache_alloc,
    "vllm_omni.diffusion.layers.fused_qk_norm_rope": patch_fused_qk_norm_rope,
    "vllm.model_executor.warmup.kernel_warmup": patch_kernel_warmup,
    "vllm.v1.sample.ops.topk_topp_sampler": patch_topk_topp_sampler,
    "vllm.platforms": patch_vllm_platforms,
    "vllm_omni.platforms": patch_vllm_omni_platforms,
    "vllm_omni.platforms.cuda.platform": patch_vllm_omni_cuda_platform,
    "vllm_omni.diffusion.attention.ops.minimax_h3_modulation": patch_minimax_h3_modulation,
    "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer": patch_minimax_h3_transformer,
    "vllm_omni.diffusion.layers.norm": patch_vllm_omni_rms_norm,
}
