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
from ._guards import host_numpy

_VLLM_MARKER = "_jittor_acl_vllm_platform_patched"
_OMNI_MARKER = "_jittor_acl_omni_platform_patched"


def _wrap_acl_platform_plugin(orig, fallback_cls, name):
    def plugin():
        res = orig()
        if res is not None:
            return res
        if _acl_active(jt):
            import torch
            if torch.cuda.is_available():
                return fallback_cls
        return None
    plugin.__name__ = name
    return plugin


def patch_vllm_platforms(module):
    if getattr(module, _VLLM_MARKER, False):
        return False
    orig = getattr(module, "cuda_platform_plugin", None)
    if orig is None:
        return False
    cuda_platform_plugin = _wrap_acl_platform_plugin(
        orig, "vllm.platforms.cuda.NonNvmlCudaPlatform", "cuda_platform_plugin")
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
    cuda_omni_platform_plugin = _wrap_acl_platform_plugin(
        orig, "vllm_omni.platforms.cuda.platform.CudaOmniPlatform",
        "cuda_omni_platform_plugin")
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




def _is_acl_5d_kv_spec(spec, _kv_iface):
    """Return True only for symmetric 2-tensor (K, V) specs eligible for 5D ACL KV cache."""
    FullAttentionSpec = _kv_iface.FullAttentionSpec
    SlidingWindowSpec = getattr(_kv_iface, "SlidingWindowSpec", None)
    MLAAttentionSpec = _kv_iface.MLAAttentionSpec
    SlidingWindowMLASpec = getattr(_kv_iface, "SlidingWindowMLASpec", None)
    CircularBufferSpec = _kv_iface.CircularBufferSpec
    allowed = (
        (FullAttentionSpec, SlidingWindowSpec)
        if SlidingWindowSpec is not None
        else (FullAttentionSpec,)
    )
    excluded = tuple(
        c for c in (MLAAttentionSpec, SlidingWindowMLASpec, CircularBufferSpec)
        if c is not None
    )
    if not isinstance(spec, allowed) or isinstance(spec, excluded) or getattr(spec, "use_mla", False):
        return False
    head_size = int(getattr(spec, "head_size", 0) or 0)
    head_size_v = getattr(spec, "head_size_v", head_size)
    if head_size <= 0 or (head_size_v is not None and int(head_size_v) != head_size):
        return False
    return True


def _acl_model_sliding_window(mc):
    """Resolve sliding_window from ModelConfig across bound/unbound getter and hf_text_config."""
    if mc is None:
        return None
    sw = None
    get_sw = getattr(mc, "get_sliding_window", None)
    if callable(get_sw):
        try:
            sw = get_sw()
        except TypeError:
            try:
                sw = get_sw(mc)
            except Exception:
                sw = None
        except Exception:
            sw = None
    if sw is None:
        sw = getattr(mc, "sliding_window", None)
    if sw is None:
        sw = getattr(getattr(mc, "hf_text_config", None), "sliding_window", None)
    return sw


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
        # Reclaim transient dummy_run profiling buffers before allocating standalone KV pools.
        jt.gc()
        plan, gdn_state = _acl_lookup_kv_cfg_gdn_plan(kv_cache_config)
        tensors = getattr(kv_cache_config, "kv_cache_tensors", None) or []
        if tensors:
            import vllm.v1.kv_cache_interface as _kv_iface
            MambaSpec = _kv_iface.MambaSpec
            compute_layer_kv_cache_shape_bytes = _kv_iface.compute_layer_kv_cache_shape_bytes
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
                    if _is_acl_5d_kv_spec(spec, _kv_iface):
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





import threading as _acl_threading

_JT_DTYPE_TO_NP = {
    "int32": "int32",
    "int64": "int64",
    "int16": "int16",
    "int8": "int8",
    "uint8": "uint8",
    "bool": "bool",
    "float32": "float32",
    "float16": "float16",
}


def acl_copy_prefix_async(dst, src, dst_byte_off: int = 0) -> bool:
    """Non-blocking pinned-host prefix H2D copy via Jittor core, with safe fallback.

    On ACL with Jittor core's ``acl_copy_h2d_async`` available, a ``False``
    decline from core (e.g., pending lazy consumers, capture owners, or saved
    backward versions) returns ``False`` immediately so callers fall back to
    graph-synchronized ``.copy_()`` without bypassing core safety guards.
    """
    import numpy as np
    try:
        import jittor.kernels as jtk
    except Exception:
        return False
    dst_v = dst._var if hasattr(dst, "_var") else dst
    for _target in (dst, dst_v) if dst_v is not dst else (dst,):
        try:
            _target._acl_h2d_write_gen = int(getattr(_target, "_acl_h2d_write_gen", 0)) + 1
            if getattr(_target, "_acl_qk_rope_pos_bounds", None) is not None:
                _target._acl_qk_rope_pos_bounds = None
        except Exception:
            pass
    h2d_fn = getattr(jtk, "acl_copy_h2d_async", None)
    acl_on = _acl_active(jt)
    if (acl_on
            and callable(h2d_fn)
            and os.environ.get("JITTOR_VLLM_ACL_PINNED_H2D", "1") != "0"
            and int(getattr(getattr(jt, "flags", None), "keep_graph", 0) or 0) == 0
            and isinstance(dst_v, jt.Var)
            and not getattr(dst, "requires_grad", False)
            and getattr(dst, "is_cuda", True)
            and dst_v._storage_is_contiguous()
            and int(dst_v._storage_offset()) == 0):
        from .triton_attn import _CAPTURED_SIDE_EFFECTS
        if _CAPTURED_SIDE_EFFECTS is None:
            dt_str = str(dst_v.dtype).removeprefix("torch.")
            np_dt = _JT_DTYPE_TO_NP.get(dt_str)
            if np_dt is not None:
                arr = None
                if isinstance(src, np.ndarray):
                    arr = np.ascontiguousarray(src, dtype=np_dt)
                elif hasattr(src, "is_cuda") and not src.is_cuda and hasattr(src, "numpy"):
                    arr = np.ascontiguousarray(host_numpy(src), dtype=np_dt)
                if arr is not None:
                    elem_sz = int(arr.dtype.itemsize)
                    dst_total_bytes = int(dst_v.numel()) * elem_sz
                    if 0 <= dst_byte_off and dst_byte_off + int(arr.nbytes) <= dst_total_bytes:
                        return bool(h2d_fn(dst_v, arr, dst_byte_off))
                    return False
    # Never bypass ACL core H2D safety guards via raw copy_prefix_async when
    # core H2D exists; only fall back to copy_prefix_async on non-ACL backends
    # or older Jittor core builds that lack acl_copy_h2d_async.
    if dst_byte_off != 0 or (acl_on and callable(h2d_fn)):
        return False
    cpa_fn = getattr(jtk, "copy_prefix_async", None)
    if not callable(cpa_fn):
        return False
    src_v = jt.array(np.ascontiguousarray(src), dtype=dst_v.dtype) if isinstance(src, np.ndarray) else src
    return bool(cpa_fn(dst, src_v))


_ACL_D2H_WARNED = False


def _enqueue_acl_async_d2h(tensor):
    """Submit a small int32/int64 ACL Var to Jittor core's 2-stream async D2H ring."""
    global _ACL_D2H_WARNED
    try:
        import jittor.kernels as jtk
    except Exception:
        return None
    d2h_fn = getattr(jtk, "acl_copy_d2h_async", None)
    if not callable(d2h_fn):
        return None
    v = tensor._var if hasattr(tensor, "_var") else tensor
    if not isinstance(v, jt.Var):
        return None
    dt = str(v.dtype).removeprefix("torch.")
    if dt not in ("int32", "int64"):
        return None
    t = v if (v._storage_is_contiguous() and int(v._storage_offset()) == 0) else v.contiguous()
    try:
        return d2h_fn(t)
    except RuntimeError as exc:
        if not _ACL_D2H_WARNED:
            _ACL_D2H_WARNED = True
            import logging
            logging.getLogger(__name__).warning(
                "ACL async D2H submission failed (%s); falling back to synchronous output copy.",
                exc,
            )
        return None


class _AclDeferredCpuTensor:
    """Lazy proxy for AsyncGPUModelRunnerOutput.sampled_token_ids_cpu backed by Core ACL async D2H."""

    def __init__(self, handle):
        self._handle = handle
        self.shape = tuple(int(d) for d in handle.shape)
        self._dtype = str(handle.dtype)
        self._tensor = None
        self._error = None
        self._done = False
        self._lock = _acl_threading.Lock()

    def _ensure(self):
        if self._done:
            if self._error is not None:
                raise self._error
            return self._tensor
        with self._lock:
            if self._done:
                if self._error is not None:
                    raise self._error
                return self._tensor
            h = self._handle
            if h is None:
                err = RuntimeError("ACL async D2H handle already consumed or failed")
                self._error = err
                self._done = True
                raise err
            self._handle = None
            try:
                import numpy as np
                raw = h.wait_bytes()
                np_dt = np.int32 if self._dtype == "int32" else np.int64
                self._tensor = np.frombuffer(raw, dtype=np_dt).reshape(self.shape).copy()
            except Exception as exc:
                self._error = exc
                self._done = True
                raise
            finally:
                try:
                    h.release()
                except Exception:
                    pass
            self._done = True
            return self._tensor

    def tolist(self):
        return self._ensure().tolist()

    def numpy(self):
        arr = self._ensure()
        return host_numpy(arr)

    def __getitem__(self, item):
        return self._ensure()[item]

    def __len__(self):
        return self.shape[0] if self.shape else 0

    def __del__(self):
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                h = getattr(self, "_handle", None)
                self._handle = None
        else:
            h = getattr(self, "_handle", None)
            self._handle = None
        if h is not None:
            try:
                h.release()
            except Exception:
                pass


class _AclDeferredEvent:
    """Pairs with _AclDeferredCpuTensor so synchronize()/query() use Core ACL async D2H."""

    def __init__(self, deferred_tensor):
        self._dt = deferred_tensor

    def synchronize(self):
        self._dt._ensure()

    def record(self, *args, **kwargs):
        return None

    def query(self):
        if self._dt._done:
            return True
        h = self._dt._handle
        return bool(h.query()) if h is not None else False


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
                stashed = getattr(self, "_jittor_acl_replay_model", None)
                if stashed is not None and object.__getattribute__(stashed, "_model") is model:
                    object.__setattr__(self, "model", stashed)
                else:
                    object.__setattr__(self, "model", _ReplayModel(model))
        with jt.flag_scope(auto_graph_replay=0):
            return orig(self, *args, **kwargs)

    def _wrap_no_auto_replay(fn, name):
        def wrapped(self, *args, **kwargs):
            with jt.flag_scope(auto_graph_replay=0):
                return fn(self, *args, **kwargs)
        wrapped.__name__ = name
        return wrapped

    for attr_name, wrapper_name in (
        ("execute_model", "acl_execute_model"),
        ("sample_tokens", "acl_sample_tokens"),
    ):
        orig_fn = getattr(cls, attr_name, None)
        if orig_fn is not None:
            set_attr(cls, attr_name, _wrap_no_auto_replay(orig_fn, wrapper_name))

    orig_init_kv = getattr(cls, "initialize_kv_cache", None)
    if orig_init_kv is not None and not getattr(cls, "_jittor_acl_init_kv_cfg_patched", False):
        def acl_initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
            vcfg = getattr(self, "vllm_config", None)
            if not _acl_kv_cfg_has_gdn(kv_cache_config):
                return orig_init_kv(self, kv_cache_config, *args, **kwargs)
            plan = _acl_resolve_gdn_pool_plan(vcfg, kv_cache_config)
            state = {"plan": plan, "allocated": None}
            if vcfg is not None:
                _acl_set_vcfg_gdn_state(vcfg, state)
            kv_key = id(kv_cache_config)
            prev_entry = _ACL_KV_CFG_PLANS.get(kv_key)
            _ACL_KV_CFG_PLANS[kv_key] = (kv_cache_config, plan, state)
            stack = getattr(_ACL_ACTIVE_GDN_TLS, "stack", None)
            if stack is None:
                stack = []
                _ACL_ACTIVE_GDN_TLS.stack = stack
            # GPUModelRunner.initialize_kv_cache deep-copies kv_cache_config
            # before calling allocate_kv_cache, changing id(kv_cache_config).
            stack.append((plan, state, int(getattr(kv_cache_config, "num_blocks", -1))))
            try:
                return orig_init_kv(self, kv_cache_config, *args, **kwargs)
            finally:
                stack.pop()
                if prev_entry is None:
                    _ACL_KV_CFG_PLANS.pop(kv_key, None)
                else:
                    _ACL_KV_CFG_PLANS[kv_key] = prev_entry
                state["plan"] = None
        set_attr(cls, "initialize_kv_cache", acl_initialize_kv_cache)
        set_attr(cls, "_jittor_acl_init_kv_cfg_patched", True)
    # Fast contiguous M-RoPE positions lookup for C++ _try_fast_cuda_step_replay
    from .buffers import (
        _cached_prefix_view as _cpv,
        _flush_mrope_contig_to_gpu,
        _read_storage_version,
    )

    orig_get_pos = getattr(cls, "_get_positions", None)
    if orig_get_pos is not None:
        def acl_get_positions(self, num_tokens):
            if self.uses_mrope:
                act = getattr(self, "_acl_mrope_contig_active", None)
                if isinstance(act, dict):
                    mrope_gpu = getattr(getattr(self, "mrope_positions", None), "gpu", None)
                    cur_ver = _read_storage_version(mrope_gpu)
                    cur_hgen = int(getattr(mrope_gpu, "_acl_h2d_write_gen", 0)) if mrope_gpu is not None else 0
                    if (mrope_gpu is not act["mrope_gpu"]
                            or act["mrope_gpu_ver"] is None
                            or cur_ver != act["mrope_gpu_ver"]
                            or cur_hgen != act["mrope_gpu_hgen"]
                            or getattr(self, "is_multimodal_pruning_enabled", False)):
                        if (mrope_gpu is act["mrope_gpu"]
                                and act["mrope_gpu_ver"] is not None
                                and cur_ver == act["mrope_gpu_ver"]
                                and cur_hgen == act["mrope_gpu_hgen"]):
                            _flush_mrope_contig_to_gpu(self, act)
                        self._acl_mrope_contig_active = None
                    elif isinstance(num_tokens, int) and act["num_tokens"] == num_tokens:
                        return act["cbuf"]
                    else:
                        _flush_mrope_contig_to_gpu(self, act)
            elif isinstance(num_tokens, int) and getattr(self, "uses_xdrope_dim", 0) == 0:
                return _cpv(self.positions, num_tokens)
            return orig_get_pos(self, num_tokens)
        set_attr(cls, "_get_positions", acl_get_positions)

    orig_preprocess = getattr(cls, "_preprocess", None)
    if orig_preprocess is not None:
        def acl_preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors=None):
            act = getattr(self, "_acl_mrope_contig_active", None) if self.uses_mrope else None
            if isinstance(act, dict):
                mrope_gpu = getattr(getattr(self, "mrope_positions", None), "gpu", None)
                cur_ver = _read_storage_version(mrope_gpu)
                cur_hgen = int(getattr(mrope_gpu, "_acl_h2d_write_gen", 0)) if mrope_gpu is not None else 0
                if (mrope_gpu is not act["mrope_gpu"]
                        or act["mrope_gpu_ver"] is None
                        or cur_ver != act["mrope_gpu_ver"]
                        or cur_hgen != act["mrope_gpu_hgen"]):
                    self._acl_mrope_contig_active = None
                    act = None
                elif (int(num_input_tokens) != act["num_tokens"]
                        or getattr(self, "is_multimodal_pruning_enabled", False)
                        or bool(getattr(scheduler_output, "scheduled_encoder_inputs", None))):
                    _flush_mrope_contig_to_gpu(self, act)
            ver_before = act["mrope_gpu_ver"] if isinstance(act, dict) else None
            hgen_before = act["mrope_gpu_hgen"] if isinstance(act, dict) else 0
            res = orig_preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors)
            if self.uses_mrope and isinstance(act, dict):
                mrope_gpu = getattr(getattr(self, "mrope_positions", None), "gpu", None)
                ver_after = _read_storage_version(mrope_gpu)
                hgen_after = int(getattr(mrope_gpu, "_acl_h2d_write_gen", 0)) if mrope_gpu is not None else 0
                mrope_mutated = (
                    getattr(self, "is_multimodal_pruning_enabled", False)
                    or mrope_gpu is not act["mrope_gpu"]
                    or ver_before is None
                    or ver_after != ver_before
                    or hgen_after != hgen_before
                )
                if mrope_mutated:
                    self._acl_mrope_contig_active = None
                    return res
                if act["num_tokens"] == int(num_input_tokens):
                    res_pos = res[2] if (isinstance(res, tuple) and len(res) >= 3) else None
                    res_ver = _read_storage_version(res_pos)
                    same_storage = (
                        res_pos is mrope_gpu
                        or (isinstance(res_ver, tuple) and isinstance(ver_after, tuple)
                            and len(res_ver) >= 2 and len(ver_after) >= 2
                            and res_ver[1] == ver_after[1])
                    )
                    res_off = res_pos._storage_offset() if callable(getattr(res_pos, "_storage_offset", None)) else 0
                    base_off = mrope_gpu._storage_offset() if callable(getattr(mrope_gpu, "_storage_offset", None)) else 0
                    same_shape = (
                        tuple(int(d) for d in getattr(res_pos, "shape", ()))
                        == tuple(int(d) for d in act["cbuf"].shape)
                    )
                    if same_storage and res_off == base_off and same_shape:
                        return (res[0], res[1], act["cbuf"], res[3], res[4], res[5])
                    self._acl_mrope_contig_active = None
            return res
        set_attr(cls, "_preprocess", acl_preprocess)

    # Fast synchronize_input_prep: on ACL fast_prepare, copy_prefix_async retains its own
    # source storage in C++ PendingStorageCopy, so prepare_inputs_event's blocking sync_all(True)
    # on default stream 0 is both unnecessary and destroys async scheduling overlap!
    orig_sync_prep = getattr(cls, "synchronize_input_prep", None)
    if orig_sync_prep is not None:
        from contextlib import contextmanager as _cm
        @_cm
        def acl_synchronize_input_prep(self):
            if (os.environ.get("JITTOR_VLLM_ACL_ASYNC_OVERLAP", "1") != "0"
                    and getattr(self, "_acl_fast_prepare_active", False)):
                yield
                return
            with orig_sync_prep(self):
                yield
        set_attr(cls, "synchronize_input_prep", acl_synchronize_input_prep)

    # Fast _get_slot_mappings: skip 6x empty slice [T:T].fill_(-1) + use _cached_prefix_view
    orig_get_sm = getattr(cls, "_get_slot_mappings", None)
    if orig_get_sm is not None:
        _EncSpec = getattr(module, "EncoderOnlyAttentionSpec", None)
        def acl_get_slot_mappings(self, num_tokens_padded, num_reqs_padded, num_tokens_unpadded, ubatch_slices=None):
            kv_cfg = getattr(self, "kv_cache_config", None)
            if kv_cfg is None or len(kv_cfg.kv_cache_groups) == 0:
                return None, None
            if ubatch_slices is None and num_tokens_unpadded == num_tokens_padded:
                groups = kv_cfg.kv_cache_groups
                bt_list = self.input_batch.block_table
                by_gid = {}
                by_layer = {}
                for gid, grp in enumerate(groups):
                    spec = grp.kv_cache_spec
                    if _EncSpec is not None and isinstance(spec, _EncSpec):
                        import torch
                        sm = torch.zeros((num_tokens_padded,), dtype=torch.int64, device=self.device)
                    else:
                        sm = _cpv(bt_list[gid].slot_mapping.gpu, num_tokens_padded)
                    by_gid[gid] = sm
                    for lname in grp.layer_names:
                        by_layer[lname] = sm
                return by_gid, by_layer
            return orig_get_sm(self, num_tokens_padded, num_reqs_padded, num_tokens_unpadded, ubatch_slices)
        set_attr(cls, "_get_slot_mappings", acl_get_slot_mappings)

    # Fast _build_attention_metadata: eliminate 6x empty block_table[R:R].fill_(0) + use _cached_prefix_view
    orig_build_am = getattr(cls, "_build_attention_metadata", None)
    if orig_build_am is not None:
        _CAM = getattr(module, "CommonAttentionMetadata", None)
        _UTSpec = getattr(module, "UniformTypeKVCacheSpecs", None)
        _EncSpec2 = getattr(module, "EncoderOnlyAttentionSpec", None)
        def acl_build_attention_metadata(
            self,
            num_tokens,
            num_reqs,
            max_query_len,
            num_tokens_padded=None,
            num_reqs_padded=None,
            ubatch_slices=None,
            logits_indices=None,
            max_num_sampled_tokens=None,
            use_spec_decode=False,
            for_cudagraph_capture=False,
            num_scheduled_tokens=None,
            cascade_attn_prefix_lens=None,
            slot_mappings=None,
        ):
            _nt_pad = num_tokens_padded or num_tokens
            _nr_pad = num_reqs_padded or num_reqs
            if (_CAM is not None
                    and getattr(self, "kv_cache_config", None) is not None
                    and ubatch_slices is None
                    and not for_cudagraph_capture
                    and not use_spec_decode
                    and not getattr(self, "use_async_spec_decode", False)
                    and not getattr(self, "routed_experts_initialized", False)
                    and not getattr(self, "is_mm_prefix_lm", False)
                    and int(getattr(self, "dcp_world_size", 1) or 1) == 1
                    and not getattr(getattr(self, "cache_config", None), "kv_sharing_fast_prefill", False)
                    and _nt_pad == num_tokens
                    and _nr_pad == num_reqs
                    and slot_mappings is not None
                    and not getattr(self, "speculative_config", None)
                    and not cascade_attn_prefix_lens):
                kv_cache_groups = self.kv_cache_config.kv_cache_groups
                if len(kv_cache_groups) == 0:
                    return {}, None
                import numpy as np, torch
                opt_np = host_numpy(self.optimistic_seq_lens_cpu)
                max_seq_len = int(opt_np[:num_reqs].max()) if num_reqs > 0 else 0
                bt_all = self.input_batch.block_table

                def _fast_bt(gid):
                    spec = kv_cache_groups[gid].kv_cache_spec
                    if _EncSpec2 is not None and isinstance(spec, _EncSpec2):
                        return torch.zeros((num_reqs, 1), dtype=torch.int32, device=self.device)
                    return bt_all[gid].get_device_tensor(num_reqs)

                nct_cpu = self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs]
                npt_cpu = self.input_batch.num_prompt_tokens_cpu_tensor[:num_reqs]
                seq_lens_cpu = self.optimistic_seq_lens_cpu[:num_reqs]
                nct_np = np.asarray(self.input_batch.num_computed_tokens_cpu[:num_reqs])
                npt_np = np.asarray(host_numpy(npt_cpu))
                sl_np = np.asarray(opt_np[:num_reqs], dtype=np.int32).reshape(-1)
                is_pref_np = (nct_np < npt_np)
                any_first_pf = bool(np.any(is_pref_np & (sl_np <= 1)))
                is_pref_cpu = torch.from_numpy(np.ascontiguousarray(is_pref_np))
                _fast_cpu_meta = (num_reqs, num_tokens, sl_np, nct_np, is_pref_np, any_first_pf)

                bt0 = _fast_bt(0)
                sm0 = slot_mappings[0]
                cm_base = _CAM(
                    query_start_loc=_cpv(self.query_start_loc.gpu, num_reqs + 1),
                    query_start_loc_cpu=self.query_start_loc.cpu[:num_reqs + 1],
                    seq_lens=_cpv(self.seq_lens, num_reqs),
                    _seq_lens_cpu=seq_lens_cpu,
                    _num_computed_tokens_cpu=nct_cpu,
                    num_reqs=num_reqs,
                    num_actual_tokens=num_tokens,
                    max_query_len=max_query_len,
                    max_seq_len=max_seq_len,
                    block_table_tensor=bt0,
                    slot_mapping=sm0,
                    causal=True,
                    logits_indices_padded=None,
                    num_logits_indices=None,
                    encoder_seq_lens=None,
                    encoder_seq_lens_cpu=None,
                    seq_lens_cpu_upper_bound=seq_lens_cpu,
                    is_prefilling=is_pref_cpu,
                    positions=_cpv(self.positions, num_tokens),
                    mm_req_doc_ranges=None,
                    rswa_prefix_lens=None,
                )
                try:
                    cm_base._acl_fast_cpu_meta = _fast_cpu_meta
                except Exception:
                    pass
                attn_metadata = {}
                cached_am = {}
                for kv_gid in range(len(kv_cache_groups)):
                    if kv_gid == 0:
                        cm = cm_base
                    else:
                        cm = cm_base.replace(
                            block_table_tensor=_fast_bt(kv_gid),
                            slot_mapping=slot_mappings[kv_gid],
                        )
                        try:
                            cm._acl_fast_cpu_meta = _fast_cpu_meta
                        except Exception:
                            pass
                        # Share QSA NumPy view cache across QSA groups on the same step
                        _qsh = getattr(cm_base, "_acl_qsa_shared_np", None)
                        if _qsh is not None:
                            try:
                                cm._acl_qsa_shared_np = _qsh
                            except Exception:
                                pass
                    for attn_gid in range(len(self.attn_groups[kv_gid])):
                        ag = self.attn_groups[kv_gid][attn_gid]
                        builder = ag.get_metadata_builder(0)
                        spec = kv_cache_groups[kv_gid].kv_cache_spec
                        if _UTSpec is not None and isinstance(spec, _UTSpec):
                            spec = spec.kv_cache_specs[ag.layer_names[0]]
                        ckey = (spec, type(builder))
                        if ckey in cached_am and builder.supports_update_block_table:
                            am_i = builder.update_block_table(
                                cached_am[ckey], cm.block_table_tensor, cm.slot_mapping
                            )
                        else:
                            am_i = builder.build(
                                common_prefix_len=0,
                                common_attn_metadata=cm,
                            )
                            cached_am[ckey] = am_i
                            # Propagate shared QSA NumPy cache back onto cm_base for later groups
                            if kv_gid > 0:
                                _qsh2 = getattr(cm, "_acl_qsa_shared_np", None)
                                if _qsh2 is not None and getattr(cm_base, "_acl_qsa_shared_np", None) is None:
                                    try:
                                        cm_base._acl_qsa_shared_np = _qsh2
                                    except Exception:
                                        pass
                        for lname in ag.layer_names:
                            attn_metadata[lname] = am_i
                return attn_metadata, None
            return orig_build_am(
                self,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                max_query_len=max_query_len,
                num_tokens_padded=num_tokens_padded,
                num_reqs_padded=num_reqs_padded,
                ubatch_slices=ubatch_slices,
                logits_indices=logits_indices,
                max_num_sampled_tokens=max_num_sampled_tokens,
                use_spec_decode=use_spec_decode,
                for_cudagraph_capture=for_cudagraph_capture,
                num_scheduled_tokens=num_scheduled_tokens,
                cascade_attn_prefix_lens=cascade_attn_prefix_lens,
                slot_mappings=slot_mappings,
            )
        set_attr(cls, "_build_attention_metadata", acl_build_attention_metadata)

    # Patch AsyncGPUModelRunnerOutput for true 2-stream ACL async D2H overlap
    async_out_cls = getattr(module, "AsyncGPUModelRunnerOutput", None)
    if async_out_cls is not None and not getattr(async_out_cls, "_jittor_acl_async_d2h_patched", False):
        orig_ao_init = async_out_cls.__init__
        orig_ao_get = async_out_cls.get_output

        def acl_ao_init(
            self,
            model_runner_output,
            sampled_token_ids,
            logprobs_tensors,
            invalid_req_indices,
            async_output_copy_stream,
            vocab_size,
            routed_experts=None,
            check_ep_fault=False,
            num_nans=None,
        ):
            if (os.environ.get("JITTOR_VLLM_ACL_ASYNC_OVERLAP", "1") != "0"
                    and logprobs_tensors is None
                    and routed_experts is None
                    and num_nans is None
                    and not check_ep_fault
                    and getattr(sampled_token_ids, "ndim", 0) >= 1
                    and int(sampled_token_ids.shape[-1]) == 1):
                handle = _enqueue_acl_async_d2h(sampled_token_ids)
                if handle is not None:
                    self._model_runner_output = model_runner_output
                    self._invalid_req_indices = invalid_req_indices
                    # Device storage is pinned by Core's AclAsyncD2HRing and retired on
                    # the main thread; keeping None avoids background-thread jt.Var dtor.
                    self._sampled_token_ids = None
                    self.vocab_size = vocab_size
                    self._logprobs_tensors = None
                    self._logprobs_tensors_cpu = None
                    self._routed_experts = None
                    self._routed_experts_cpu = None
                    self._num_nans = None
                    self._num_nans_cpu = None
                    self._has_fault = None
                    dt = _AclDeferredCpuTensor(handle)
                    self.sampled_token_ids_cpu = dt
                    self.async_copy_ready_event = _AclDeferredEvent(dt)
                    self._acl_deferred_fast = True
                    return None
            self._acl_deferred_fast = False
            return orig_ao_init(
                self,
                model_runner_output,
                sampled_token_ids,
                logprobs_tensors,
                invalid_req_indices,
                async_output_copy_stream,
                vocab_size,
                routed_experts=routed_experts,
                check_ep_fault=check_ep_fault,
                num_nans=num_nans,
            )

        def acl_ao_get_output(self):
            if getattr(self, "_acl_deferred_fast", False):
                dt = self.sampled_token_ids_cpu
                arr = dt._ensure() if hasattr(dt, "_ensure") else dt
                valid_sampled_token_ids = arr.tolist()
                for i in self._invalid_req_indices:
                    valid_sampled_token_ids[i].clear()
                output = self._model_runner_output
                output.sampled_token_ids = valid_sampled_token_ids
                output.logprobs = None
                return output
            return orig_ao_get(self)

        set_attr(async_out_cls, "__init__", acl_ao_init)
        set_attr(async_out_cls, "get_output", acl_ao_get_output)
        set_attr(async_out_cls, "_jittor_acl_async_d2h_patched", True)

    set_attr(cls, "_model_forward", acl_model_forward)
    orig_cap = getattr(cls, "capture_model", None)
    if orig_cap is not None:
        def acl_capture_model(self, *args, **kwargs):
            ret = orig_cap(self, *args, **kwargs)
            if (os.environ.get("JITTOR_VLLM_DECODE_REPLAY", "1") == "1"
                    and os.environ.get("JITTOR_VLLM_ACL_WARMUP_DECODE", "1") != "0"
                    and not getattr(getattr(self, "model_config", None), "enforce_eager", True)
                    and hasattr(self, "_dummy_run")):
                max_b = int(os.environ.get("JITTOR_VLLM_ACL_WARMUP_MAX_BATCH", "32") or 32)
                max_reqs = min(max_b, int(getattr(self, "max_num_reqs", max_b) or max_b))
                buckets = tuple(b for b in (1, 2, 4, 8, 12, 16, 24, 32) if b <= max_reqs)
                raw_model = getattr(self, "model", None)
                wrapped = (
                    _ReplayModel(raw_model)
                    if (raw_model is not None and not isinstance(raw_model, _ReplayModel))
                    else raw_model
                )
                if wrapped is not None and buckets:
                    skip = max(2, int(os.environ.get("JITTOR_VLLM_REPLAY_SKIP", "2") or 2))
                    delay = max(0, int(os.environ.get("JITTOR_VLLM_ACL_RECORD_DELAY", "0") or 0))
                    n_iters = 3 + delay
                    object.__setattr__(self, "model", wrapped)
                    object.__setattr__(wrapped, "_real", True)
                    object.__setattr__(wrapped, "_calls", skip)
                    try:
                        with jt.flag_scope(auto_graph_replay=0):
                            for _b in buckets:
                                try:
                                    for _ in range(n_iters):
                                        self._dummy_run(_b, force_attention=True, uniform_decode=True)
                                except Exception:
                                    break
                    finally:
                        object.__setattr__(self, "_jittor_acl_replay_model", wrapped)
                        if raw_model is not None and raw_model is not wrapped:
                            object.__setattr__(self, "model", raw_model)
            return ret
        set_attr(cls, "capture_model", acl_capture_model)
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
            vals = tuple(int(x) for x in host_numpy(var).reshape(-1).tolist())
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
    try:
        import jittor.kernels as jtk
    except Exception:
        return False
    if not callable(getattr(jtk, "acl_gemma_rms_norm", None)):
        return False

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
    # Share the FP32 cos_sin_cache table across all full-attention layers on the same device
    # (saves 15x32 MiB = 480 MiB @ 128K and 960 MiB @ 256K), invalidated on ptr/shape/version change.
    _shared_cs_f32: dict[tuple, tuple] = {}

    def _tensor_sig(t):
        dev = getattr(t, "device_id", None)
        if dev is None:
            dev = str(getattr(t, "device", ""))
        vptr = getattr(t, "var_ptr", None)
        if vptr is None and hasattr(t, "data_ptr"):
            try:
                vptr = int(t.data_ptr())
            except Exception:
                vptr = None
        ver_fn = getattr(t, "_saved_storage_version", None)
        if callable(ver_fn):
            try:
                ver = tuple(ver_fn())
            except Exception:
                ver = None
        else:
            ver = getattr(t, "_version", None)
        return (dev, id(t), vptr, tuple(int(d) for d in t.shape), str(t.dtype), ver)

    def _get_shared_cs_f32(raw_cs):
        cs_key = _tensor_sig(raw_cs)
        entry = _shared_cs_f32.get(cs_key)
        if entry is not None and entry[0] is raw_cs:
            return entry[1], cs_key
        if len(_shared_cs_f32) >= 16:
            _shared_cs_f32.clear()
        cs_f32 = raw_cs.float32().contiguous().stop_grad()
        jt.sync([cs_f32])
        _shared_cs_f32[cs_key] = (raw_cs, cs_f32)
        return cs_f32, cs_key

    def _resolve_layer_attn_meta(layer):
        try:
            from vllm.forward_context import get_forward_context
            fc = get_forward_context()
            am = getattr(fc, "attn_metadata", None) if fc is not None else None
            if am is None:
                return None
            if isinstance(am, dict):
                attn = getattr(layer, "attn", None)
                for pref in (
                    getattr(layer, "prefix", None),
                    getattr(layer, "layer_name", None),
                    getattr(attn, "layer_name", None),
                    getattr(attn, "prefix", None),
                ):
                    if pref is not None and pref in am:
                        return am[pref]
                return None
            return am
        except Exception:
            return None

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
            raw_cs = self.rotary_emb.cos_sin_cache
            raw_qw = self.q_norm.weight
            raw_kw = self.k_norm.weight
            cs_f32, cs_key = _get_shared_cs_f32(raw_cs)
            qw_key = _tensor_sig(raw_qw)
            kw_key = _tensor_sig(raw_kw)
            cache_tup = getattr(self, "_acl_qk_rope_cache", None)
            if cache_tup is None or cache_tup[0] != (cs_key, qw_key, kw_key):
                qw_bf = raw_qw.bfloat16().contiguous().stop_grad()
                kw_bf = raw_kw.bfloat16().contiguous().stop_grad()
                jt.sync([qw_bf, kw_bf])
                mrope_sec = getattr(self.rotary_emb, "mrope_section", None) or (11, 11, 10)
                mrope_inter = bool(getattr(self.rotary_emb, "mrope_interleaved", True))
                eps = float(self.q_norm.variance_epsilon)
                cache_tup = ((cs_key, qw_key, kw_key), cs_f32, qw_bf, kw_bf, mrope_sec, mrope_inter, eps)
                self._acl_qk_rope_cache = cache_tup
            _, cs_f32, qw_bf, kw_bf, mrope_sec, mrope_inter, eps = cache_tup
            meta = _resolve_layer_attn_meta(self)
            max_pos_hint = None
            if meta is not None and len(positions.shape) == 1:
                sl_ex = getattr(meta, "_jittor_acl_seq_lens_exact", None)
                if sl_ex is not None and len(sl_ex) > 0:
                    ms = max(int(v) for v in sl_ex)
                    if ms > 0:
                        max_pos_hint = ms - 1
                else:
                    ms = getattr(meta, "max_seq_len", None)
                    if ms is not None and int(ms) > 0:
                        max_pos_hint = int(ms) - 1
            return acl_fused_qk_rmsnorm_rope_gate(
                qkv, qw_bf, kw_bf, cs_f32, positions,
                int(self.num_heads), int(self.num_kv_heads),
                head_dim=256, rotary_dim=64, eps=eps,
                mrope_section=mrope_sec, mrope_interleaved=mrope_inter,
                max_position_hint=max_pos_hint,
                pos_bounds_cache_owner=meta,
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
        cache_config = vllm_config.cache_config
        mc = getattr(vllm_config, "model_config", None)
        max_len = int(getattr(mc, "max_model_len", 0) or 0)
        sw = _acl_model_sliding_window(mc)
        sw_ok = (sw is None) or (isinstance(sw, int) and sw > 0 and sw % 128 == 0)
        user_bs = bool(getattr(cache_config, "user_specified_block_size", False))
        allow_bs128 = (
            os.environ.get("JITTOR_VLLM_ACL_DEFAULT_BS128", "1") != "0"
            and not user_bs
            and (max_len == 0 or max_len >= 128)
            and sw_ok
        )
        if not user_bs and not allow_bs128 and getattr(cache_config, "block_size", None) == 128:
            cache_config.block_size = 16
        orig_func(klass, vllm_config)
        bs = getattr(cache_config, "block_size", None)
        if not user_bs and not allow_bs128 and bs == 128:
            cache_config.block_size = 16
            return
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
            if allow_bs128 and bs < 128:
                cache_config.block_size = 128
            return
        if os.environ.get("JITTOR_VLLM_ACL_HYBRID_BS128", "1") == "0":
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
_ACL_VCFG_GDN_STATE = weakref.WeakKeyDictionary()
_ACL_VCFG_GDN_STATE_BY_ID = {}
_ACL_KV_CFG_PLANS = {}
import threading as _threading
_ACL_ACTIVE_GDN_TLS = _threading.local()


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
    stack = getattr(_ACL_ACTIVE_GDN_TLS, "stack", None)
    if stack and _acl_kv_cfg_has_gdn(kv_cache_config):
        plan, state, expected_blocks = stack[-1]
        if int(getattr(kv_cache_config, "num_blocks", -1)) == expected_blocks:
            return plan, state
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

    def _estimate_standalone_kv_bytes(cfg, use_compact, mamba_slots):
        import math as _math
        import torch as _torch
        import vllm.v1.kv_cache_interface as _kv_iface
        MambaSpec = _kv_iface.MambaSpec
        compute_layer_kv_cache_shape_bytes = _kv_iface.compute_layer_kv_cache_shape_bytes
        tensors = getattr(cfg, "kv_cache_tensors", None) or []
        if not tensors:
            return 0
        layer_to_spec = {}
        for grp in cfg.kv_cache_groups:
            gspec = grp.kv_cache_spec
            spec_map = getattr(gspec, "kv_cache_specs", None)
            for lname in grp.layer_names:
                layer_to_spec[lname] = spec_map[lname] if spec_map is not None else gspec
        num_blocks = int(cfg.num_blocks)
        eff_mamba = min(num_blocks, int(mamba_slots)) if use_compact else num_blocks
        total = 0
        for tensor in tensors:
            for lname in tensor.layers:
                spec = layer_to_spec.get(lname)
                if spec is None:
                    continue
                if _is_acl_5d_kv_spec(spec, _kv_iface):
                    elem = int(_torch.empty((), dtype=spec.dtype).element_size())
                    total += 2 * num_blocks * int(spec.block_size) * int(spec.num_kv_heads) * int(spec.head_size) * elem
                elif isinstance(spec, MambaSpec) or (hasattr(spec, "shapes") and hasattr(spec, "dtypes")):
                    slots = eff_mamba if len(spec.shapes) == 2 else num_blocks
                    for sh, dt in zip(spec.shapes, spec.dtypes):
                        elem = int(_torch.empty((), dtype=dt).element_size())
                        total += slots * int(_math.prod(sh)) * elem
                elif hasattr(spec, "dtype"):
                    shape_bytes = compute_layer_kv_cache_shape_bytes(spec, num_blocks, int(spec.block_size))
                    total += int(_math.prod(shape_bytes))
        return total

    def acl_get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory):
        use_compact = _acl_gdn_compact_allowed(vllm_config)
        mamba_slots = _acl_mamba_slot_budget(vllm_config)
        adjusted = list(available_memory)
        if use_compact:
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
        cfgs = orig(vllm_config, kv_cache_specs, adjusted)
        # Standalone per-layer ACL KV allocation does not overlay hybrid cache groups
        # onto a single shared backing buffer. If standalone bytes exceed available
        # memory, scale down the budget so allocate_kv_cache never OOMs.
        cur_avail = list(adjusted)
        for _ in range(2):
            need_rescale = False
            next_avail = list(cur_avail)
            for idx, (cfg, orig_av, cur_av) in enumerate(zip(cfgs, available_memory, cur_avail)):
                is_hybrid = len(getattr(cfg, "kv_cache_groups", ()) or ()) > 1
                if not is_hybrid:
                    continue
                eff_compact = bool(use_compact and is_hybrid)
                needed = _estimate_standalone_kv_bytes(cfg, eff_compact, mamba_slots)
                budget = int(orig_av * 0.96)
                if needed > budget and needed > 0 and cur_av > 0:
                    scaled = max(int(cur_av * (budget / float(needed)) * 0.98), 64 * 1024 * 1024)
                    if scaled < cur_av:
                        next_avail[idx] = scaled
                        need_rescale = True
            if not need_rescale:
                break
            cur_avail = next_avail
            cfgs = orig(vllm_config, kv_cache_specs, cur_avail)
        return cfgs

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
            if p < 0:
                # Preserve negative padding sentinels (-1) so Core GDN kernels
                # skip padded lanes instead of colliding on valid slot 0.
                out.append(-1)
            elif p == 0:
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

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from .buffers import _cached_prefix_view as _cpv_gdn
    _cpa_gdn = acl_copy_prefix_async

    def _upload_gdn_remap_buf(self, vals, dtype, device, min_cap=0, cpv=_cpv_gdn, cpa=_cpa_gdn):
        import numpy as np
        n = len(vals)
        buf = getattr(self, "_acl_remap_buf", None)
        dev_mismatch = (device is not None and str(getattr(buf, "device", None)) != str(device))
        if buf is None or int(buf.shape[0]) < n or buf.dtype != dtype or dev_mismatch:
            cap = max(n, int(getattr(self, "_acl_mamba_slots", 64)), int(min_cap))
            buf = torch.zeros((cap,), dtype=dtype, device=device)
            jt.sync([buf])
            self._acl_remap_buf = buf
            self._acl_remap_sig = None
        arr = np.asarray(vals, dtype=np.int32)
        _sig = (id(buf), getattr(buf, "var_ptr", None), n, arr.tobytes()) if arr.nbytes <= 4096 else None
        if _sig is not None and getattr(self, "_acl_remap_sig", None) == _sig and buf._storage_is_contiguous():
            return cpv(buf, n)
        if buf._storage_is_contiguous() and cpa(buf, arr):
            self._acl_remap_sig = _sig
            return cpv(buf, n)
        self._acl_remap_sig = None
        return torch.tensor(vals, dtype=dtype, device=device)

    def acl_build(self, *args, **kwargs):
        _sync_gdn_pool(self)
        cm = args[1] if len(args) > 1 else kwargs.get("common_attn_metadata")
        # Direct pure-decode fast path: skips mamba_attn._compute_common_metadata (~1.3ms/step)
        if (cm is not None
                and cm.max_query_len == 1
                and kwargs.get("num_accepted_tokens", None) is None
                and kwargs.get("num_decode_draft_tokens_cpu", None) is None
                and int(getattr(self, "num_spec", 0) or 0) == 0
                and not getattr(self, "use_full_cuda_graph", False)
                and not getattr(self, "use_replayssm", False)
                and getattr(getattr(self, "vllm_config", None), "cache_config", None) is not None
                and self.vllm_config.cache_config.mamba_cache_mode == "none"):
            n_req = int(cm.num_reqs)
            n_tok = int(cm.num_actual_tokens)
            bt = getattr(cm, "block_table_tensor", None)
            col0 = getattr(bt, "_jittor_acl_bt_col0", None) if bt is not None else None
            sl_ub = getattr(cm, "seq_lens_cpu_upper_bound", None)
            is_pref = getattr(cm, "is_prefilling", None)
            fmeta = getattr(cm, "_acl_fast_cpu_meta", None)
            _fmeta_ok = (fmeta is not None and len(fmeta) >= 6 and fmeta[0] == n_req and fmeta[1] == n_tok)
            if (n_req > 0 and n_tok == n_req
                    and col0 is not None and len(col0) == n_req
                    and (_fmeta_ok or (sl_ub is not None and not getattr(sl_ub, "is_cuda", False)
                                       and is_pref is not None and not getattr(is_pref, "is_cuda", False)))):
                import numpy as np
                if _fmeta_ok:
                    _has_first_pf = bool(fmeta[5])
                else:
                    sl_np = np.asarray(host_numpy(sl_ub[:n_req]), dtype=np.int32).reshape(-1)
                    ip_np = np.asarray(host_numpy(is_pref[:n_req]), dtype=np.bool_).reshape(-1)
                    _has_first_pf = bool(np.any(ip_np & (sl_np <= 1)))
                if not _has_first_pf:
                    phys_ids = [int(x) for x in col0.tolist()]
                    vals = _remap_ids(self, phys_ids) if getattr(self, "_acl_compact_on", False) else phys_ids
                    si_v = _upload_gdn_remap_buf(
                        self, vals, torch.int32, cm.query_start_loc.device, min_cap=64,
                        cpv=_cpv_gdn, cpa=_cpa_gdn,
                    )
                    return GDNAttentionMetadata(
                        num_prefills=0,
                        num_prefill_tokens=0,
                        num_decodes=n_req,
                        num_decode_tokens=n_req,
                        num_spec_decodes=0,
                        num_spec_decode_tokens=0,
                        num_actual_tokens=n_tok,
                        has_initial_state=None,
                        spec_query_start_loc=None,
                        non_spec_query_start_loc=cm.query_start_loc,
                        spec_state_indices_tensor=None,
                        non_spec_state_indices_tensor=si_v,
                        spec_sequence_masks=None,
                        spec_token_indx=None,
                        non_spec_token_indx=None,
                        num_accepted_tokens=None,
                        chunk_indices=None,
                        chunk_offsets=None,
                        prefill_query_start_loc=None,
                        prefill_state_indices=None,
                        prefill_has_initial_state=None,
                    )
        meta = orig_build(self, *args, **kwargs)
        def _t_ver(t):
            vf = getattr(t, "_saved_storage_version", None)
            if callable(vf):
                try:
                    return tuple(vf())
                except Exception:
                    pass
            return getattr(t, "_version", None)

        si = getattr(meta, "non_spec_state_indices_tensor", None)
        si_cpu_vals = None
        m_mode = getattr(getattr(getattr(self, "vllm_config", None), "cache_config", None), "mamba_cache_mode", None)
        no_spec = getattr(meta, "spec_sequence_masks", None) is None
        bt = getattr(cm, "block_table_tensor", None) if cm is not None else None
        col0 = getattr(bt, "_jittor_acl_bt_col0", None) if bt is not None else None

        if getattr(self, "_acl_compact_on", False) and si is not None and int(si.numel()) > 0:
            n = int(si.numel())
            # Fast zero-D2H-sync path: read CPU block_table col 0 attached by BlockTable.get_device_tensor!
            if col0 is not None and len(col0) == n and m_mode == "none" and no_spec:
                phys_ids = [int(x) for x in col0.tolist()]
            else:
                phys_ids = [int(x) for x in si.cpu().tolist()]
            compact = _remap_ids(self, phys_ids)
            remapped = _upload_gdn_remap_buf(
                self, compact, si.dtype, si.device, min_cap=0,
                cpv=_cpv_gdn, cpa=_cpa_gdn,
            )
            meta.non_spec_state_indices_tensor = remapped
            si = remapped
            si_cpu_vals = compact
            if getattr(meta, "prefill_state_indices", None) is not None:
                nd = int(getattr(meta, "num_decodes", 0) or 0)
                if nd > 0 and no_spec:
                    meta.prefill_state_indices = remapped[nd:]
                else:
                    meta.prefill_state_indices = remapped
        elif si is not None and int(si.numel()) > 0 and col0 is not None and len(col0) == int(si.numel()) and m_mode == "none" and no_spec:
            si_cpu_vals = [int(x) for x in col0.tolist()]

        # Attach version-tagged CPU copies for mixed/prefill GDN so acl_qwen_gdn avoids
        # synchronous .numpy() D2H stream stalls on the first GDN layer.
        # Only attach when QSL confirms zero padding requests (every request has len > 0
        # and len(qsl) == nd + npf + 1), because upstream zeros padded device block-table
        # rows separately from CPU arrays.
        npf = int(getattr(meta, "num_prefills", 0) or 0)
        nd = int(getattr(meta, "num_decodes", 0) or 0)
        ndt = int(getattr(meta, "num_decode_tokens", 0) or 0)
        if npf > 0 and cm is not None and no_spec:
            qsl_cpu_t = getattr(cm, "query_start_loc_cpu", None)
            qsl_vals = None
            has_zero_len_pad = True
            if qsl_cpu_t is not None and not getattr(qsl_cpu_t, "is_cuda", False):
                qsl_vals = [int(v) for v in host_numpy(qsl_cpu_t).reshape(-1).tolist()]
                if (len(qsl_vals) == nd + npf + 1
                        and all(qsl_vals[i + 1] > qsl_vals[i] for i in range(nd + npf))):
                    has_zero_len_pad = False
            if not has_zero_len_pad and qsl_vals is not None:
                ns_qsl = getattr(meta, "non_spec_query_start_loc", None)
                if ns_qsl is getattr(cm, "query_start_loc", None) and ns_qsl is not None:
                    meta._jittor_acl_non_spec_qsl_cpu = (id(ns_qsl), qsl_vals, _t_ver(ns_qsl))
                pf_qsl = getattr(meta, "prefill_query_start_loc", None)
                if pf_qsl is not None:
                    pf_qsl_vals = (
                        [v - ndt for v in qsl_vals[nd:nd + npf + 1]]
                        if nd > 0 else qsl_vals[:npf + 1]
                    )
                    meta._jittor_acl_pf_qsl_cpu = (id(pf_qsl), pf_qsl_vals, _t_ver(pf_qsl))
                if si_cpu_vals is not None and si is not None and len(si_cpu_vals) == nd + npf:
                    meta._jittor_acl_non_spec_si_cpu = (id(si), list(si_cpu_vals), _t_ver(si))
                    pf_si_t = getattr(meta, "prefill_state_indices", None)
                    if pf_si_t is not None:
                        pf_si_vals = si_cpu_vals[nd:nd + npf] if nd > 0 else si_cpu_vals[:npf]
                        meta._jittor_acl_pf_si_cpu = (id(pf_si_t), list(pf_si_vals), _t_ver(pf_si_t))
                nct_cpu_t = getattr(cm, "_num_computed_tokens_cpu", None)
                if (nct_cpu_t is not None
                        and not getattr(nct_cpu_t, "is_cuda", False)
                        and int(getattr(self, "num_spec", 0) or 0) == 0):
                    init_vals = [1 if int(v) > 0 else 0 for v in host_numpy(nct_cpu_t).reshape(-1).tolist()]
                    if len(init_vals) == nd + npf:
                        h_init = getattr(meta, "has_initial_state", None)
                        if h_init is not None:
                            meta._jittor_acl_has_init_cpu = (id(h_init), init_vals, _t_ver(h_init))
                        pf_init = getattr(meta, "prefill_has_initial_state", None)
                        if pf_init is not None:
                            pf_init_vals = init_vals[nd:nd + npf] if nd > 0 else init_vals[:npf]
                            meta._jittor_acl_pf_init_cpu = (id(pf_init), pf_init_vals, _t_ver(pf_init))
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
    from .buffers import _cached_prefix_view as _cpv_bt

    def acl_get_device_tensor(self, num_reqs):
        gpu_bt = getattr(getattr(self, "block_table", None), "gpu", None)
        _cached_prefix_view = _cpv_bt
        if gpu_bt is not None and getattr(gpu_bt, "var_ptr", None) is not None:
            t = _cached_prefix_view(gpu_bt, int(num_reqs))
        else:
            t = orig_get(self, num_reqs)
        try:
            t._acl_bt_obj = self
        except Exception:
            pass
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


def patch_vllm_torch_utils_npu_dispatch(module):
    """Mirror vLLM CUDA custom_op registrations onto PrivateUse1 on Ascend ACL.

    Jittor's torch.library dispatcher isolates NPU (PrivateUse1) from CUDA keys,
    while vLLM's NonNvmlCudaPlatform registers its Python-level custom ops (e.g.
    vllm::all_reduce) under ``current_platform.dispatch_key == "CUDA"``.
    """
    if getattr(module, "_jittor_acl_npu_dispatch_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "direct_register_custom_op", None)
    if orig is None:
        return False

    def acl_direct_register_custom_op(
        op_name,
        op_func,
        mutates_args=None,
        fake_impl=None,
        target_lib=None,
        dispatch_key=None,
        tags=(),
    ):
        orig(
            op_name=op_name,
            op_func=op_func,
            mutates_args=mutates_args,
            fake_impl=fake_impl,
            target_lib=target_lib,
            dispatch_key=dispatch_key,
            tags=tags,
        )
        eff_key = dispatch_key
        if eff_key is None:
            from vllm.platforms import current_platform
            eff_key = current_platform.dispatch_key
        if str(eff_key) in ("CUDA", "cuda"):
            lib = target_lib or getattr(module, "vllm_lib", None)
            if lib is not None:
                try:
                    lib.impl(op_name, op_func, dispatch_key="PrivateUse1")
                except RuntimeError:
                    pass

    # Also mirror any vllm_lib ops already registered before this patch ran.
    import torch as _torch
    vllm_ns = getattr(getattr(_torch, "ops", None), "vllm", None)
    ops_map = getattr(vllm_ns, "_ops", None)
    if isinstance(ops_map, dict):
        for reg_op in list(ops_map.values()):
            impls = getattr(reg_op, "_implementations", None)
            if isinstance(impls, dict) and "CUDA" in impls and "PrivateUse1" not in impls:
                reg_op.register_impl("PrivateUse1", impls["CUDA"], allow_override=True)

    set_attr(module, "direct_register_custom_op", acl_direct_register_custom_op)
    set_attr(module, "_jittor_acl_npu_dispatch_patched", True)
    return True


def patch_mamba_utils_acl(module):
    """Replace Triton `batch_memcpy` in vLLM Mamba/GDN/PLE prefix-cache copy on ACL."""
    if getattr(module, "_jittor_acl_mamba_copy_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig_collect = getattr(module, "collect_mamba_copy_meta", None)
    orig_do = getattr(module, "do_mamba_copy_block", None)
    if orig_collect is None or orig_do is None:
        return False

    def acl_collect_mamba_copy_meta(
        copy_bufs,
        kv_cache_config,
        mamba_state_copy_funcs,
        mamba_group_ids,
        src_block_idx,
        dest_block_idx,
        accept_token_bias,
        req_state,
        forward_context,
    ):
        if src_block_idx == dest_block_idx and accept_token_bias == 0:
            return
        from vllm.model_executor.layers.mamba.mamba_utils import (
            get_conv_copy_spec,
            get_temporal_copy_spec,
        )
        is_dim_first_fn = getattr(module, "is_conv_state_dim_first", None)
        dim_first = bool(is_dim_first_fn()) if callable(is_dim_first_fn) else False
        get_spec = getattr(module, "_get_mamba_spec_for_layer")

        if copy_bufs.offset == 0 or not hasattr(copy_bufs, "_acl_ops"):
            copy_bufs._acl_ops = []
        ops = copy_bufs._acl_ops
        offset = int(copy_bufs.offset)

        for mamba_group_id in mamba_group_ids:
            block_ids = req_state.block_ids[mamba_group_id]
            dest_block_id = int(block_ids[dest_block_idx])
            kv_cache_group = kv_cache_config.kv_cache_groups[mamba_group_id]
            for layer_name in kv_cache_group.layer_names:
                mamba_spec = get_spec(kv_cache_group, layer_name)
                state_copy_funcs = mamba_state_copy_funcs[mamba_spec.mamba_type]
                kv_caches = forward_context[layer_name].kv_cache
                for state, state_copy_func in zip(kv_caches, state_copy_funcs):
                    if state_copy_func is get_temporal_copy_spec:
                        src_block_id = int(block_ids[src_block_idx + accept_token_bias])
                        src_offset = 0
                    elif state_copy_func is get_conv_copy_spec:
                        src_block_id = int(block_ids[src_block_idx])
                        src_offset = int(accept_token_bias)
                        if dim_first and src_offset != 0:
                            raise NotImplementedError(
                                "ACL conv state copy with dim_first=True and accept_token_bias > 0 is unsupported"
                            )
                    else:
                        raise NotImplementedError(
                            f"ACL Mamba state copy does not support custom copy func: {state_copy_func!r}"
                        )
                    ops.append((state, src_block_id, dest_block_id, src_offset))
                    offset += 1
        copy_bufs.offset = offset

    def acl_do_mamba_copy_block(copy_bufs):
        n = int(copy_bufs.offset)
        if n == 0:
            if hasattr(copy_bufs, "_acl_ops"):
                copy_bufs._acl_ops.clear()
            return
        ops = getattr(copy_bufs, "_acl_ops", None)
        if ops is None or len(ops) != n:
            raise RuntimeError(
                f"ACL Mamba copy buffer mismatch: offset={n}, recorded_ops={None if ops is None else len(ops)}"
            )
        with jt.no_grad():
            # Preserve parallel batch_memcpy semantics even if multiple ops in one
            # batch form a write-before-read chain (e.g. 0->1 then 1->2 on the same
            # state tensor) by snapshotting any source block written by an earlier op.
            written_before = set()
            snapshots = {}
            for idx, (state, src_bid, dst_bid, src_off) in enumerate(ops):
                if src_bid == dst_bid and src_off == 0:
                    continue
                if (id(state), src_bid) in written_before or (src_bid == dst_bid and src_off > 0):
                    if src_off == 0:
                        snapshots[idx] = state[src_bid].clone()
                    else:
                        n_keep = int(state.shape[1]) - src_off
                        if n_keep > 0:
                            snapshots[idx] = state[src_bid, src_off:].clone()
                written_before.add((id(state), dst_bid))

            for idx, (state, src_bid, dst_bid, src_off) in enumerate(ops):
                if src_bid == dst_bid and src_off == 0:
                    continue
                if src_off == 0:
                    src_val = snapshots.get(idx)
                    if src_val is None:
                        src_val = state[src_bid]
                    state[dst_bid].copy_(src_val)
                else:
                    n_keep = int(state.shape[1]) - src_off
                    if n_keep <= 0:
                        continue
                    src_val = snapshots.get(idx)
                    if src_val is None:
                        src_val = state[src_bid, src_off:]
                    state[dst_bid, :n_keep].copy_(src_val)
        ops.clear()
        copy_bufs.offset = 0

    def _acl_unsupported_triton_mamba(*_args, **_kwargs):
        raise NotImplementedError(
            "ACL hybrid Mamba align-mode speculative decode / Triton batch_memcpy is not "
            "supported; disable speculative decoding when enabling prefix caching on ACL."
        )

    set_attr(module, "collect_mamba_copy_meta", acl_collect_mamba_copy_meta)
    set_attr(module, "do_mamba_copy_block", acl_do_mamba_copy_block)
    if getattr(module, "batch_memcpy", None) is not None:
        set_attr(module, "batch_memcpy", _acl_unsupported_triton_mamba)
    spec_ctx_cls = getattr(module, "MambaSpecDecodeGPUContext", None)
    if spec_ctx_cls is not None:
        for _mname in ("run_fused_precopy", "run_fused_postprocess"):
            if hasattr(spec_ctx_cls, _mname):
                set_attr(spec_ctx_cls, _mname, _acl_unsupported_triton_mamba)
    set_attr(module, "_jittor_acl_mamba_copy_patched", True)
    return True


def patch_cuda_platform_acl_compile(module):
    """Disable vLLM TorchInductor/FX compile on ACL when torch.fx is absent, preserving ACLGraph replay."""
    if getattr(module, "_jittor_acl_compile_cfg_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "CudaPlatformBase", None)
    if cls is None:
        return False
    orig_check = getattr(cls, "check_and_update_config", None)
    if orig_check is None:
        return False
    orig_func = orig_check.__func__ if hasattr(orig_check, "__func__") else orig_check

    @classmethod
    def acl_check_and_update_config(klass, vllm_config):
        orig_func(klass, vllm_config)
        mc = getattr(vllm_config, "model_config", None)
        cc = getattr(vllm_config, "compilation_config", None)
        if cc is None or (mc is not None and getattr(mc, "enforce_eager", False)):
            return
        import importlib.util as _ilu
        if _ilu.find_spec("torch.fx._lazy_graph_module") is not None:
            return
        from vllm.config.compilation import CompilationMode, CUDAGraphMode
        cc.mode = CompilationMode.NONE
        cc.cudagraph_mode = CUDAGraphMode.NONE
        cc.cudagraph_capture_sizes = []
        cc.max_cudagraph_capture_size = 0

    set_attr(cls, "check_and_update_config", acl_check_and_update_config)
    set_attr(module, "_jittor_acl_compile_cfg_patched", True)
    return True


PATCHES = {
    "vllm.platforms.cuda": patch_cuda_platform_acl_compile,
    "vllm.utils.torch_utils": patch_vllm_torch_utils_npu_dispatch,
    "vllm.v1.core.kv_cache_utils": patch_kv_cache_utils_acl,
    "vllm.model_executor.layers.mamba.abstract": patch_mamba_base_acl,
    "vllm.v1.attention.backends.gdn_attn": patch_gdn_attn_acl,
    "vllm.v1.worker.block_table": patch_block_table_acl_col0,
    "vllm.v1.worker.mamba_utils": patch_mamba_utils_acl,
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
