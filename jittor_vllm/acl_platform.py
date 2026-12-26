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
        # Reclaim transient dummy_run profiling buffers before allocating standalone KV pools.
        jt.gc()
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





_ACL_ASYNC_D2H_HDR = r"""
#include <cstdint>
#include <cstdlib>
#include "acl/acl.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
"""

_ACL_ASYNC_D2H_SLOTS = 16

_ACL_ASYNC_D2H_SRC = r"""
int dev = 0;
aclrtGetDevice(&dev);
char env_k[64];
std::snprintf(env_k, sizeof(env_k), "JT_ACL_D2H_META_%d", dev);
const char* env_v = std::getenv(env_k);
CHECK(env_v != nullptr) << "missing " << env_k;
uint64_t* meta = reinterpret_cast<uint64_t*>(std::strtoull(env_v, nullptr, 10));
int sl = static_cast<int>(in1->shape[0]) - 2;
CHECK(sl >= 0 && sl < 16) << "invalid async d2h slot " << sl;
aclrtStream cs = acl_current_stream();
aclrtStream copy_s = reinterpret_cast<aclrtStream>(meta[0]);
aclrtEvent ready_ev = reinterpret_cast<aclrtEvent>(meta[1 + sl]);
aclrtEvent done_ev = reinterpret_cast<aclrtEvent>(meta[17 + sl]);
void* host_buf = reinterpret_cast<void*>(meta[33 + sl]);
size_t nb = static_cast<size_t>(in0->size);
CHECK(nb <= 4096);
CHECK(aclrtRecordEvent(ready_ev, cs) == ACL_SUCCESS);
CHECK(aclrtStreamWaitEvent(copy_s, ready_ev) == ACL_SUCCESS);
CHECK(aclrtMemcpyAsync(host_buf, 4096, in0_p, nb, ACL_MEMCPY_DEVICE_TO_HOST, copy_s) == ACL_SUCCESS);
CHECK(aclrtRecordEvent(done_ev, copy_s) == ACL_SUCCESS);
__atomic_store_n(&meta[49 + sl], 1ULL, __ATOMIC_RELEASE);
"""


class _AclAsyncD2HManager:
    """2-stream ACL async D2H ring backed by process-wide ctypes ACL handles (DSO-independent).

    Unused handles (e.g. non-output TP ranks where AsyncGPUModelRunnerOutput is dropped without
    calling get_output()) are reclaimed lazily via non-blocking aclrtQueryEventStatus so non-output
    ranks never stall synchronously at step end.
    """

    def __init__(self, dev_id: int):
        import ctypes
        from collections import deque
        self._dev_id = int(dev_id)
        lib = ctypes.CDLL("libascendcl.so")
        lib.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.aclrtCreateStream.restype = ctypes.c_int
        lib.aclrtCreateEvent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.aclrtCreateEvent.restype = ctypes.c_int
        lib.aclrtSynchronizeEvent.argtypes = [ctypes.c_void_p]
        lib.aclrtSynchronizeEvent.restype = ctypes.c_int
        lib.aclrtQueryEventStatus.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
        lib.aclrtQueryEventStatus.restype = ctypes.c_int
        lib.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.aclrtMallocHost.restype = ctypes.c_int
        self._libacl = lib

        copy_s = ctypes.c_void_p()
        if lib.aclrtCreateStream(ctypes.byref(copy_s)) != 0:
            raise RuntimeError("aclrtCreateStream failed")
        self._copy_stream = copy_s
        self._ready_evs = []
        self._done_evs = []
        self._host_bufs = []
        n_slots = _ACL_ASYNC_D2H_SLOTS
        meta = (ctypes.c_uint64 * (1 + 4 * n_slots))()
        meta[0] = int(copy_s.value or 0)
        for i in range(n_slots):
            r_ev = ctypes.c_void_p()
            d_ev = ctypes.c_void_p()
            h_buf = ctypes.c_void_p()
            if lib.aclrtCreateEvent(ctypes.byref(r_ev)) != 0:
                raise RuntimeError("aclrtCreateEvent(ready) failed")
            if lib.aclrtCreateEvent(ctypes.byref(d_ev)) != 0:
                raise RuntimeError("aclrtCreateEvent(done) failed")
            if lib.aclrtMallocHost(ctypes.byref(h_buf), 4096) != 0:
                raise RuntimeError("aclrtMallocHost failed")
            self._ready_evs.append(r_ev)
            self._done_evs.append(d_ev)
            self._host_bufs.append(int(h_buf.value or 0))
            meta[1 + i] = int(r_ev.value or 0)
            meta[1 + n_slots + i] = int(d_ev.value or 0)
            meta[1 + 2 * n_slots + i] = int(h_buf.value or 0)
        self._meta_arr = meta
        self._sub_off = 1 + 3 * n_slots
        os.environ[f"JT_ACL_D2H_META_{self._dev_id}"] = str(ctypes.addressof(meta))
        # Shape 2..17 (never 1!) avoids Jittor size-1 specialization splits.
        self._slot_tags = [jt.zeros((2 + i,), dtype="int8") for i in range(n_slots)]
        jt.sync(self._slot_tags, True)
        import threading
        self._lock = threading.Lock()
        self._free_slots = deque(range(n_slots))
        self._deferred_release = deque()
        self._slot_refs = [None] * n_slots
        self._retire_refs = deque()
        self._leaked_refs = []
        self._poisoned = False

    def _drain_retired_main_thread(self) -> None:
        # Release retired jt.Var references strictly on the main Jittor thread.
        with self._lock:
            if not self._retire_refs:
                return
            to_drop = list(self._retire_refs)
            self._retire_refs.clear()
        to_drop.clear()

    def _wait_submitted(self, slot: int) -> None:
        if self._meta_arr[self._sub_off + slot]:
            return
        import time
        deadline = time.monotonic() + 30.0
        while not self._meta_arr[self._sub_off + slot]:
            if time.monotonic() > deadline:
                raise RuntimeError(f"ACL async D2H slot {slot} submission timed out")
            time.sleep(0.00005)

    def _reclaim_deferred(self, block_one: bool = False) -> None:
        import ctypes
        status = ctypes.c_int32(0)
        dropped = []
        while True:
            with self._lock:
                if not self._deferred_release:
                    break
                handle = self._deferred_release[0]
            slot = handle[0]
            if not self._meta_arr[self._sub_off + slot]:
                if not block_one:
                    break
                try:
                    self._wait_submitted(slot)
                except Exception:
                    with self._lock:
                        self._poisoned = True
                        if self._deferred_release and self._deferred_release[0] is handle:
                            self._deferred_release.popleft()
                        if self._slot_refs[slot] is not None:
                            self._leaked_refs.append(self._slot_refs[slot])
                            self._slot_refs[slot] = None
                    break
            rc = self._libacl.aclrtQueryEventStatus(self._done_evs[slot], ctypes.byref(status))
            if rc == 0 and int(status.value) == 1:  # ACL_EVENT_RECORDED_STATUS_COMPLETE
                with self._lock:
                    if self._deferred_release and self._deferred_release[0] is handle:
                        self._deferred_release.popleft()
                        if self._slot_refs[slot] is not None:
                            dropped.append(self._slot_refs[slot])
                            self._slot_refs[slot] = None
                        self._free_slots.append(slot)
                continue
            if not block_one:
                break
            sync_ok = False
            try:
                sync_ok = (int(self._libacl.aclrtSynchronizeEvent(self._done_evs[slot])) == 0)
            except Exception:
                sync_ok = False
            with self._lock:
                if self._deferred_release and self._deferred_release[0] is handle:
                    self._deferred_release.popleft()
                    if sync_ok:
                        if self._slot_refs[slot] is not None:
                            dropped.append(self._slot_refs[slot])
                            self._slot_refs[slot] = None
                        self._free_slots.append(slot)
                    else:
                        # Sync failed: quarantine slot & pin DMA source refs, poison manager.
                        self._poisoned = True
                        if self._slot_refs[slot] is not None:
                            self._leaked_refs.append(self._slot_refs[slot])
                            self._slot_refs[slot] = None
            break
        dropped.clear()

    def enqueue(self, tensor):
        self._drain_retired_main_thread()
        if self._poisoned:
            return None
        self._reclaim_deferred(block_one=False)
        with self._lock:
            if self._poisoned:
                return None
            has_free = bool(self._free_slots)
            has_def = bool(self._deferred_release)
        if not has_free and has_def:
            self._reclaim_deferred(block_one=True)
        if self._poisoned:
            return None
        if not isinstance(tensor, jt.Var):
            return None
        dt = str(tensor.dtype).removeprefix("torch.")
        if dt not in ("int32", "int64"):
            return None
        t = tensor if (tensor._storage_is_contiguous() and int(tensor._storage_offset()) == 0) else tensor.contiguous()
        shape = tuple(int(d) for d in t.shape)
        elem = 4 if dt == "int32" else 8
        nbytes = 1
        for d in shape:
            nbytes *= d
        nbytes *= elem
        if nbytes <= 0 or nbytes > 4096:
            return None
        t_flat = t if t.ndim == 1 else t.reshape((-1,))
        with self._lock:
            if not self._free_slots:
                return None
            slot = self._free_slots.popleft()
        self._meta_arr[self._sub_off + slot] = 0
        tok = None
        try:
            tok = jt.code(
                [(1,)], ["int8"], [t_flat, self._slot_tags[slot]],
                cuda_header=_ACL_ASYNC_D2H_HDR, cuda_src=_ACL_ASYNC_D2H_SRC, backend="acl",
            )[0]
            jt.sync([tok], False)
        except Exception:
            # Submission state is indeterminate: quarantine slot, pin source tensors, and poison manager.
            with self._lock:
                self._poisoned = True
                self._leaked_refs.append((tensor, t, t_flat, tok))
            raise
        with self._lock:
            self._slot_refs[slot] = (tensor, t, t_flat, tok)
        # Handle carries only pure-Python values (no jt.Var refs) so background
        # async_output_busy_loop never calls Jittor APIs or destroys jt.Vars.
        return (slot, shape, dt)

    def materialize(self, handle):
        # Thread-safe: runs on vLLM async_output_busy_loop background thread.
        # Must NOT touch Jittor APIs (e.g. torch.from_numpy) or destroy jt.Vars!
        import ctypes, numpy as np
        slot, shape, dt = handle
        completed = False
        try:
            self._wait_submitted(slot)
            rc = self._libacl.aclrtSynchronizeEvent(self._done_evs[slot])
            if rc != 0:
                raise RuntimeError(f"aclrtSynchronizeEvent failed rc={rc}")
            ctype = ctypes.c_int32 if dt == "int32" else ctypes.c_int64
            arr = np.ctypeslib.as_array(
                ctypes.cast(self._host_bufs[slot], ctypes.POINTER(ctype)),
                shape=shape,
            ).copy()
            completed = True
        finally:
            if completed:
                with self._lock:
                    # Transfer ref directly without a local variable so unlocking cannot race
                    # with main-thread drain and drop the last ref on the background thread.
                    if self._slot_refs[slot] is not None:
                        self._retire_refs.append(self._slot_refs[slot])
                        self._slot_refs[slot] = None
                    self._free_slots.append(slot)
            else:
                with self._lock:
                    self._poisoned = True
        return arr

    def release_unused(self, handle):
        if handle is None:
            return
        # Non-blocking deferred reclaim: keeps _slot_refs[slot] alive until done_ev completes
        # without stalling non-output TP ranks or destroying jt.Vars off-thread.
        with self._lock:
            self._deferred_release.append(handle)


_ACL_PINNED_H2D_RING = 256
_ACL_PINNED_H2D_EPOCHS = 4
_ACL_PINNED_H2D_EPOCH_BYTES = 2 * 1024 * 1024  # 4 x 2 MiB = 8 MiB pinned host ring

_ACL_PINNED_H2D_SRC = r"""
int dev = 0;
aclrtGetDevice(&dev);
char env_k[64];
std::snprintf(env_k, sizeof(env_k), "JT_ACL_H2D_META_%d", dev);
const char* env_v = std::getenv(env_k);
CHECK(env_v != nullptr) << "missing " << env_k;
uint64_t* meta = reinterpret_cast<uint64_t*>(std::strtoull(env_v, nullptr, 10));
CHECK(in1->shape.size() >= 1 && in1->shape[0] >= 2 && in1->shape[0] < 2 + 256)
    << "ACL pinned H2D invalid slot tag shape";
uint64_t slot = static_cast<uint64_t>(in1->shape[0] - 2);
uint64_t* desc = meta + 2 + slot * 4;
void* host_ptr = reinterpret_cast<void*>(desc[0]);
size_t nbytes = static_cast<size_t>(desc[1]);
size_t dst_off = static_cast<size_t>(desc[2]);
aclrtEvent rec_ev = reinterpret_cast<aclrtEvent>(desc[3]);
size_t dst_sz = static_cast<size_t>(in0->size);
CHECK(dst_off <= dst_sz && nbytes <= dst_sz - dst_off)
    << "ACL pinned H2D out of bounds: off=" << dst_off << " nb=" << nbytes << " dst=" << dst_sz;
aclrtStream cs = acl_current_stream();
aclrtStream prev_s = reinterpret_cast<aclrtStream>(meta[0]);
aclrtEvent bridge_ev = reinterpret_cast<aclrtEvent>(meta[1]);
if (prev_s != nullptr && prev_s != cs && bridge_ev != nullptr) {
    CHECK(aclrtRecordEvent(bridge_ev, prev_s) == ACL_SUCCESS);
    CHECK(aclrtStreamWaitEvent(cs, bridge_ev) == ACL_SUCCESS);
}
meta[0] = reinterpret_cast<uint64_t>(cs);
if (nbytes > 0) {
    CHECK(aclrtMemcpyAsync(
        reinterpret_cast<uint8_t*>(in0_p) + dst_off,
        dst_sz - dst_off,
        host_ptr,
        nbytes,
        ACL_MEMCPY_HOST_TO_DEVICE,
        cs) == ACL_SUCCESS);
}
if (rec_ev != nullptr) {
    CHECK(aclrtRecordEvent(rec_ev, cs) == ACL_SUCCESS);
}
__atomic_store_n(&meta[2 + 256 * 4 + slot], 1ULL, __ATOMIC_RELEASE);
"""


class _AclPinnedH2DManager:
    """Zero-stall pinned-host ring H2D uploader on acl_current_stream().

    Uses 4 x 2 MiB aclrtMallocHost epochs + 256-entry FIFO descriptor ring with
    epoch completion events and atomic submit fences so metadata H2D copies never
    block behind a running ACLGraph on pageable memory or async_exec_wait().
    """

    def __init__(self, dev_id: int):
        import ctypes
        self._dev_id = int(dev_id)
        self._poisoned = False
        lib = ctypes.CDLL("libascendcl.so")
        lib.aclrtCreateEvent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.aclrtCreateEvent.restype = ctypes.c_int
        lib.aclrtSynchronizeEvent.argtypes = [ctypes.c_void_p]
        lib.aclrtSynchronizeEvent.restype = ctypes.c_int
        lib.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.aclrtMallocHost.restype = ctypes.c_int
        self._libacl = lib

        self._epochs = []
        self._epoch_evs = []
        self._epoch_used = [False] * _ACL_PINNED_H2D_EPOCHS
        self._epoch_ev_slot = [-1] * _ACL_PINNED_H2D_EPOCHS
        for _ in range(_ACL_PINNED_H2D_EPOCHS):
            p = ctypes.c_void_p()
            ev = ctypes.c_void_p()
            if lib.aclrtMallocHost(ctypes.byref(p), _ACL_PINNED_H2D_EPOCH_BYTES) != 0:
                raise RuntimeError("aclrtMallocHost(H2D epoch) failed")
            if lib.aclrtCreateEvent(ctypes.byref(ev)) != 0:
                raise RuntimeError("aclrtCreateEvent(H2D epoch) failed")
            self._epochs.append(int(p.value or 0))
            self._epoch_evs.append(ev)

        bridge_ev = ctypes.c_void_p()
        if lib.aclrtCreateEvent(ctypes.byref(bridge_ev)) != 0:
            raise RuntimeError("aclrtCreateEvent(H2D bridge) failed")
        self._bridge_ev = bridge_ev

        # meta layout: [0]=last_stream, [1]=bridge_ev, [2..2+256*4)=desc[256][4], [2+256*4..2+256*5)=done_flag[256]
        meta = (ctypes.c_uint64 * (2 + _ACL_PINNED_H2D_RING * 5))()
        meta[0] = 0
        meta[1] = int(bridge_ev.value or 0)
        self._done_off = 2 + _ACL_PINNED_H2D_RING * 4
        for i in range(_ACL_PINNED_H2D_RING):
            meta[self._done_off + i] = 1
        self._meta_arr = meta
        os.environ[f"JT_ACL_H2D_META_{self._dev_id}"] = str(ctypes.addressof(meta))
        import threading
        self._lock = threading.Lock()
        self._owner_tid = threading.get_ident()
        self._slot_tags = [jt.zeros((2 + i,), dtype="int8") for i in range(_ACL_PINNED_H2D_RING)]
        jt.sync(self._slot_tags, True)
        self._head = 0
        self._cur_ep = 0
        self._cur_off = 0
        self._prev_tok = None

    def _wait_slot_done(self, slot: int) -> None:
        if self._meta_arr[self._done_off + slot]:
            return
        import time
        deadline = time.monotonic() + 30.0
        while not self._meta_arr[self._done_off + slot]:
            if time.monotonic() > deadline:
                raise RuntimeError(f"ACL pinned H2D slot {slot} timed out")
            time.sleep(0.00005)

    def copy_bytes(self, dst_var, src_np, dst_byte_off: int = 0) -> bool:
        import ctypes
        import threading
        owner_tid = getattr(self, "_owner_tid", None)
        if owner_tid is not None and threading.get_ident() != owner_tid:
            return False
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._lock = lock
        with lock:
            if self._poisoned:
                return False
            nbytes = int(src_np.nbytes)
            if nbytes == 0:
                return True
            if nbytes > _ACL_PINNED_H2D_EPOCH_BYTES:
                return False
            aligned = (nbytes + 63) & ~63
            target_ep = self._cur_ep
            target_off = self._cur_off
            rec_ev_val = 0
            prev_ep_recorded = -1
            cleared_next_ep = -1
            if target_off + aligned > _ACL_PINNED_H2D_EPOCH_BYTES:
                # Stage epoch transition without mutating _cur_ep/_cur_off until all waits succeed.
                prev_ep = self._cur_ep
                next_ep = (prev_ep + 1) % _ACL_PINNED_H2D_EPOCHS
                if self._epoch_used[next_ep]:
                    ev_sl = self._epoch_ev_slot[next_ep]
                    if ev_sl >= 0:
                        try:
                            self._wait_slot_done(ev_sl)
                        except Exception:
                            self._poisoned = True
                            return False
                    try:
                        rc = int(self._libacl.aclrtSynchronizeEvent(self._epoch_evs[next_ep]))
                    except Exception:
                        rc = -1
                    if rc != 0:
                        self._poisoned = True
                        return False
                    cleared_next_ep = next_ep
                rec_ev_val = int(self._epoch_evs[prev_ep].value or 0)
                prev_ep_recorded = prev_ep
                target_ep = next_ep
                target_off = 0

            slot = self._head & (_ACL_PINNED_H2D_RING - 1)
            try:
                self._wait_slot_done(slot)
            except Exception:
                self._poisoned = True
                return False

            # All waits succeeded: commit epoch transition & descriptor atomically under lock.
            if cleared_next_ep >= 0:
                self._epoch_used[cleared_next_ep] = False
                self._epoch_ev_slot[cleared_next_ep] = -1
            self._cur_ep = target_ep
            self._cur_off = target_off
            host_dst = self._epochs[self._cur_ep] + self._cur_off
            ctypes.memmove(host_dst, src_np.ctypes.data, nbytes)
            self._cur_off += aligned

            base = 2 + slot * 4
            self._meta_arr[base + 0] = host_dst
            self._meta_arr[base + 1] = nbytes
            self._meta_arr[base + 2] = int(dst_byte_off)
            self._meta_arr[base + 3] = rec_ev_val
            self._meta_arr[self._done_off + slot] = 0
            if prev_ep_recorded >= 0:
                self._epoch_used[prev_ep_recorded] = True
                self._epoch_ev_slot[prev_ep_recorded] = slot

            dst_flat = dst_var if dst_var.ndim == 1 else dst_var.reshape((-1,))
            slot_tags = getattr(self, "_slot_tags", None)
            if slot_tags is None or slot >= len(slot_tags):
                self._poisoned = True
                return False
            try:
                tok = jt.code(
                    [(1,)], ["int8"], [dst_flat, slot_tags[slot]],
                    cuda_header=_ACL_ASYNC_D2H_HDR, cuda_src=_ACL_PINNED_H2D_SRC, backend="acl",
                )[0]
                jt.sync([tok], False)
                self._head += 1
                self._prev_tok = tok
                return True
            except Exception:
                self._poisoned = True
                return False


import threading as _acl_threading
_ACL_PINNED_H2D_LOCK = _acl_threading.Lock()
_ACL_PINNED_H2D_MGRS = {}
_ACL_PINNED_H2D_FAILED = set()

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


def _get_acl_pinned_h2d_mgr():
    if os.environ.get("JITTOR_VLLM_ACL_PINNED_H2D", "1") == "0":
        return None
    if not _acl_active(jt):
        return None
    if int(getattr(jt.flags, "keep_graph", 0) or 0) != 0:
        return None
    from .triton_attn import _CAPTURED_SIDE_EFFECTS
    if _CAPTURED_SIDE_EFFECTS is not None:
        return None
    dev_id = _acl_get_current_device_fast()
    key = (os.getpid(), dev_id)
    with _ACL_PINNED_H2D_LOCK:
        if key in _ACL_PINNED_H2D_FAILED:
            return None
        mgr = _ACL_PINNED_H2D_MGRS.get(key)
        if mgr is None:
            try:
                mgr = _AclPinnedH2DManager(dev_id)
                _ACL_PINNED_H2D_MGRS[key] = mgr
            except Exception:
                _ACL_PINNED_H2D_FAILED.add(key)
                return None
        if mgr._poisoned:
            _ACL_PINNED_H2D_FAILED.add(key)
            return None
        return mgr


def acl_copy_prefix_async(dst, src, dst_byte_off: int = 0) -> bool:
    """Non-blocking pinned-host prefix H2D copy on ACL, with clean fallback to copy_prefix_async."""
    import numpy as np
    dst_v = dst._var if hasattr(dst, "_var") else dst
    if (isinstance(dst_v, jt.Var)
            and not getattr(dst, "requires_grad", False)
            and getattr(dst, "is_cuda", True)
            and dst_v._storage_is_contiguous()
            and int(dst_v._storage_offset()) == 0):
        dt_str = str(dst_v.dtype).removeprefix("torch.")
        np_dt = _JT_DTYPE_TO_NP.get(dt_str)
        if np_dt is not None:
            arr = None
            if isinstance(src, np.ndarray):
                arr = np.ascontiguousarray(src, dtype=np_dt)
            elif hasattr(src, "is_cuda") and not src.is_cuda and hasattr(src, "numpy"):
                arr = np.ascontiguousarray(src.numpy(), dtype=np_dt)
            if arr is not None:
                elem_sz = int(arr.dtype.itemsize)
                dst_total_bytes = int(dst_v.numel()) * elem_sz
                if 0 <= dst_byte_off and dst_byte_off + int(arr.nbytes) <= dst_total_bytes:
                    mgr = _get_acl_pinned_h2d_mgr()
                    if mgr is not None and mgr.copy_bytes(dst_v, arr, dst_byte_off=dst_byte_off):
                        return True
    # Fallback to Jittor's copy_prefix_async (only valid at dst_byte_off == 0)
    if dst_byte_off != 0:
        return False
    from jittor.kernels import copy_prefix_async
    if isinstance(src, np.ndarray):
        src_v = jt.array(np.ascontiguousarray(src), dtype=dst_v.dtype)
    else:
        src_v = src
    return bool(copy_prefix_async(dst, src_v))


_ACL_LIBACL_CACHE = [None]


def _acl_get_current_device_fast() -> int:
    import ctypes
    lib = _ACL_LIBACL_CACHE[0]
    if lib is None:
        try:
            lib = ctypes.CDLL("libascendcl.so")
            lib.aclrtGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int32)]
            lib.aclrtGetDevice.restype = ctypes.c_int
            _ACL_LIBACL_CACHE[0] = lib
        except Exception:
            _ACL_LIBACL_CACHE[0] = False
            lib = False
    if lib:
        d = ctypes.c_int32(0)
        if lib.aclrtGetDevice(ctypes.byref(d)) == 0:
            return int(d.value)
    return int(getattr(jt.flags, "cuda_device", 0) or 0)


_ACL_ASYNC_D2H_LOCK = _acl_threading.Lock()
_ACL_ASYNC_D2H_MGRS = {}
_ACL_ASYNC_D2H_FAILED = set()


def _get_acl_async_d2h_mgr(tensor):
    if not isinstance(tensor, jt.Var):
        return None
    dt = str(tensor.dtype).removeprefix("torch.")
    if dt not in ("int32", "int64"):
        return None
    dev_id = _acl_get_current_device_fast()
    key = (os.getpid(), dev_id)
    with _ACL_ASYNC_D2H_LOCK:
        if key in _ACL_ASYNC_D2H_FAILED:
            return None
        mgr = _ACL_ASYNC_D2H_MGRS.get(key)
        if mgr is None:
            try:
                mgr = _AclAsyncD2HManager(dev_id)
                _ACL_ASYNC_D2H_MGRS[key] = mgr
            except Exception:
                _ACL_ASYNC_D2H_FAILED.add(key)
                return None
        if getattr(mgr, "_poisoned", False):
            _ACL_ASYNC_D2H_FAILED.add(key)
            return None
        return mgr


class _AclDeferredCpuTensor:
    """Lazy proxy for AsyncGPUModelRunnerOutput.sampled_token_ids_cpu backed by 2-stream D2H."""

    def __init__(self, mgr, handle, shape):
        self._mgr = mgr
        self._handle = handle
        self.shape = shape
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
                self._tensor = self._mgr.materialize(h)
            except Exception as exc:
                self._error = exc
                self._done = True
                raise
            self._done = True
            return self._tensor

    def tolist(self):
        return self._ensure().tolist()

    def numpy(self):
        arr = self._ensure()
        return arr if not hasattr(arr, "numpy") else arr.numpy()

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
                self._mgr.release_unused(h)
            except Exception:
                pass


class _AclDeferredEvent:
    """Pairs with _AclDeferredCpuTensor so synchronize() completes the 2-stream D2H."""

    def __init__(self, deferred_tensor):
        self._dt = deferred_tensor

    def synchronize(self):
        self._dt._ensure()

    def record(self, *args, **kwargs):
        return None

    def query(self):
        return self._dt._tensor is not None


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
    from .buffers import _cached_prefix_view as _cpv

    orig_get_pos = getattr(cls, "_get_positions", None)
    if orig_get_pos is not None:
        def acl_get_positions(self, num_tokens):
            if isinstance(num_tokens, int):
                if self.uses_mrope:
                    act = getattr(self, "_acl_mrope_contig_active", None)
                    if act is not None and act[0] == num_tokens:
                        return act[1]
                elif getattr(self, "uses_xdrope_dim", 0) == 0:
                    return _cpv(self.positions, num_tokens)
            return orig_get_pos(self, num_tokens)
        set_attr(cls, "_get_positions", acl_get_positions)

    orig_preprocess = getattr(cls, "_preprocess", None)
    if orig_preprocess is not None:
        def acl_preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors=None):
            res = orig_preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors)
            if self.uses_mrope:
                act = getattr(self, "_acl_mrope_contig_active", None)
                if act is not None and act[0] == int(num_input_tokens):
                    return (res[0], res[1], act[1], res[3], res[4], res[5])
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
                opt_np = self.optimistic_seq_lens_cpu.numpy()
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
                npt_np = np.asarray(npt_cpu.numpy())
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
                mgr = _get_acl_async_d2h_mgr(sampled_token_ids)
                if mgr is not None:
                    handle = mgr.enqueue(sampled_token_ids)
                    if handle is not None:
                        self._model_runner_output = model_runner_output
                        self._invalid_req_indices = invalid_req_indices
                        # Device tensor ref is held by mgr._slot_refs[slot] and retired on
                        # the main thread; keeping None here prevents background-thread jt.Var dtor.
                        self._sampled_token_ids = None
                        self.vocab_size = vocab_size
                        self._logprobs_tensors = None
                        self._logprobs_tensors_cpu = None
                        self._routed_experts = None
                        self._routed_experts_cpu = None
                        self._num_nans = None
                        self._num_nans_cpu = None
                        self._has_fault = None
                        dt = _AclDeferredCpuTensor(mgr, handle, handle[1])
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
        from vllm.v1.kv_cache_interface import (
            CircularBufferSpec,
            FullAttentionSpec,
            MLAAttentionSpec,
            MambaSpec,
            compute_layer_kv_cache_shape_bytes,
        )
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
                if isinstance(spec, FullAttentionSpec) and not isinstance(spec, (MLAAttentionSpec, CircularBufferSpec)):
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
        _ACL_WORKER_VLLM_CONFIG[0] = vllm_config
        use_compact = _acl_gdn_compact_allowed(vllm_config)
        _ACL_GDN_COMPACT_ENABLED[0] = use_compact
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

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from .buffers import _cached_prefix_view as _cpv_gdn
    _cpa_gdn = acl_copy_prefix_async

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
                    sl_np = np.asarray(sl_ub[:n_req].numpy(), dtype=np.int32).reshape(-1)
                    ip_np = np.asarray(is_pref[:n_req].numpy(), dtype=np.bool_).reshape(-1)
                    _has_first_pf = bool(np.any(ip_np & (sl_np <= 1)))
                if not _has_first_pf:
                    phys_ids = [int(x) for x in col0.tolist()]
                    if getattr(self, "_acl_compact_on", False):
                        vals = _remap_ids(self, phys_ids)
                    else:
                        vals = phys_ids
                    buf = getattr(self, "_acl_remap_buf", None)
                    if buf is None or int(buf.shape[0]) < n_req:
                        cap = max(n_req, int(getattr(self, "_acl_mamba_slots", 64)), 64)
                        buf = torch.zeros((cap,), dtype=torch.int32, device=cm.query_start_loc.device)
                        jt.sync([buf])
                        self._acl_remap_buf = buf
                        self._acl_remap_sig = None
                    arr = np.asarray(vals, dtype=np.int32)
                    _sig = (id(buf), getattr(buf, "var_ptr", None), n_req, arr.tobytes()) if arr.nbytes <= 4096 else None
                    if _sig is not None and getattr(self, "_acl_remap_sig", None) == _sig and buf._storage_is_contiguous():
                        si_v = _cpv_gdn(buf, n_req)
                    else:
                        if buf._storage_is_contiguous() and _cpa_gdn(buf, arr):
                            self._acl_remap_sig = _sig
                            si_v = _cpv_gdn(buf, n_req)
                        else:
                            self._acl_remap_sig = None
                            si_v = torch.tensor(vals, dtype=torch.int32, device=cm.query_start_loc.device)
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
            from .buffers import _cached_prefix_view
            arr = np.asarray(compact, dtype=np.int32)
            _sig = (id(buf), getattr(buf, "var_ptr", None), n, arr.tobytes()) if arr.nbytes <= 4096 else None
            if _sig is not None and getattr(self, "_acl_remap_sig", None) == _sig and buf._storage_is_contiguous():
                remapped = _cached_prefix_view(buf, n)
            else:
                if buf._storage_is_contiguous() and acl_copy_prefix_async(buf, arr):
                    self._acl_remap_sig = _sig
                    remapped = _cached_prefix_view(buf, n)
                else:
                    self._acl_remap_sig = None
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
    from .buffers import _cached_prefix_view as _cpv_bt

    def acl_get_device_tensor(self, num_reqs):
        gpu_bt = getattr(getattr(self, "block_table", None), "gpu", None)
        _cached_prefix_view = _cpv_bt
        if gpu_bt is not None and getattr(gpu_bt, "var_ptr", None) is not None:
            t = _cached_prefix_view(gpu_bt, int(num_reqs))
        else:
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
