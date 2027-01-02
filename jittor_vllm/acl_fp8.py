"""Streaming FP8 E4M3FN checkpoint loader and ACL FRACTAL_NZ / MC2 linear backend.

Delegates on-NPU FP8 conversion, FRACTAL_NZ packing, W8A16 GEMM, and MC2 fused
Matmul+AllReduce kernels to Jittor core (:mod:`jittor.kernels`).
"""
from __future__ import annotations

import copy
import gc
import itertools
import json
import os
import sys
import types
import weakref
from ._guards import host_numpy
import struct
import numpy as np
import jittor as jt
try:
    import jittor.kernels as jtk
except Exception:
    jtk = None
from jittor.compat.transaction import set_attr
from .buffers import _acl_active


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for u in range(256):
        sign = -1.0 if (u & 0x80) else 1.0
        exp = (u >> 3) & 0xF
        man = u & 0x7
        if exp == 0:
            lut[u] = sign * (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            lut[u] = np.nan
        else:
            lut[u] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()


def fp8_mode() -> str:
    return os.environ.get("JITTOR_VLLM_ACL_FP8_MODE", os.environ.get("JT_ACL_FP8_MODE", "bf16_nz")).strip().lower()


def _acl_mc2_tp_ok(tp_size: int) -> bool:
    max_tp = int(os.environ.get("JITTOR_VLLM_ACL_MC2_MAX_TP", "2"))
    return 1 < int(tp_size or 1) <= max_tp


def _acl_mc2_enabled_for_layer(layer) -> bool:
    env = os.environ.get("JITTOR_VLLM_ACL_MC2", "1").strip().lower()
    if env == "0":
        return False
    if env == "force":
        return True
    return not bool(getattr(layer, "_acl_disable_mc2", False))


def _can_use_bf16_mc2(layer, k: int, n: int) -> bool:
    return (
        jtk is not None
        and callable(getattr(jtk, "acl_bf16_matmul_all_reduce", None))
        and _acl_mc2_enabled_for_layer(layer)
        and bool(getattr(layer, "input_is_parallel", False))
        and bool(getattr(layer, "reduce_results", False))
        and _acl_mc2_tp_ok(int(getattr(layer, "tp_size", 1) or 1))
        and (getattr(layer, "bias", None) is None or bool(getattr(layer, "skip_bias_add", False)))
        and k % 16 == 0
        and n % 32 == 0
    )


def _acl_bf16_nd_linear(x: jt.Var, w_nd: jt.Var, bias=None) -> jt.Var:
    x_dt = str(x.dtype).removeprefix("torch.")
    w_dt = str(w_nd.dtype).removeprefix("torch.")
    w_use = w_nd if x_dt == w_dt else w_nd.cast(x_dt)
    out = jt.nn.matmul_transpose(x, w_use)
    if bias is not None:
        out = out + bias
    return out


_ACL_LOAD_GC_PENDING_BYTES = [0]
_ACL_LOAD_GC_THRESHOLD = 512 * 1024 * 1024
_ACL_STORAGE_GROUP_SEQ = itertools.count(1)
# Track B (fallback Python tensors without Jittor storage IDs or Torch weak storage refs):
# root id -> (weakref(root), storage_desc, storage_gid)
_ACL_PACKED_WEIGHT_CACHE: dict[int, tuple[object, object, int]] = {}
# Live tensor/Parameter id -> (weakref(w), storage_gid, _AclAliasGroup) so distinct
# modules packed from the exact same live Parameter stay aliased within deepcopy(model)
# while staying isolated across separate deepcopy(layer) calls.
_ACL_PARAM_ALIAS_CACHE: dict[int, tuple[object, object, "_AclAliasGroup"]] = {}
# Track A (PyTorch UntypedStorage C++ weak ref):
# storage _cdata -> _TorchStorageAliasEntry, plus live (device, data_ptr) index
# so DLPack wrappers referencing a still-alive StorageImpl share the same group.
_ACL_TORCH_STORAGE_CACHE: dict[int, "_TorchStorageAliasEntry"] = {}
_ACL_TORCH_STORAGE_PTR_CACHE: dict[tuple[str, int], list["_TorchStorageAliasEntry"]] = {}


def _return_none():
    return None


def _new_acl_storage_group():
    return _AclStorageGroup(next(_ACL_STORAGE_GROUP_SEQ))


def _new_acl_alias_group():
    return _AclAliasGroup(next(_ACL_STORAGE_GROUP_SEQ))


class _AclStorageGroup:
    """Copy-safe storage-group handle that mints a fresh group on deepcopy/unpickle."""

    __slots__ = ("gid",)

    def __init__(self, gid):
        self.gid = gid

    def __eq__(self, other):
        if isinstance(other, _AclStorageGroup):
            return self.gid == other.gid
        return self.gid == other

    def __hash__(self):
        return hash(self.gid)

    def __repr__(self):
        return repr(self.gid)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        fresh = _AclStorageGroup(next(_ACL_STORAGE_GROUP_SEQ))
        memo[id(self)] = fresh
        return fresh

    def __reduce__(self):
        return (_new_acl_storage_group, ())


class _AclAliasGroup:
    """Shared-Parameter alias handle preserved within a deepcopy and isolated across copies."""

    __slots__ = ("aid",)

    def __init__(self, aid):
        self.aid = aid

    def __eq__(self, other):
        if isinstance(other, _AclAliasGroup):
            return self.aid == other.aid
        return False

    def __hash__(self):
        return hash(self.aid)

    def __repr__(self):
        return f"_AclAliasGroup({self.aid!r})"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        fresh = _AclAliasGroup(next(_ACL_STORAGE_GROUP_SEQ))
        memo[id(self)] = fresh
        return fresh

    def __reduce__(self):
        return (_new_acl_alias_group, ())


class _AclSourceJtSid:
    """Tier 1 Jittor monotonic storage ID detached on deepcopy/unpickle."""

    __slots__ = ("sid",)

    def __init__(self, sid: int):
        self.sid = int(sid)

    def __int__(self):
        return self.sid

    def __eq__(self, other):
        if isinstance(other, _AclSourceJtSid):
            return self.sid == other.sid
        if isinstance(other, int) and not isinstance(other, bool):
            return self.sid == other
        return False

    def __hash__(self):
        return hash(self.sid)

    def __repr__(self):
        return repr(self.sid)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (_return_none, ())


class _AclDetachedRef:
    """Callable weakref wrapper detached on deepcopy/unpickle so copies never alias sources."""

    __slots__ = ("_ref",)

    def __init__(self, ref):
        self._ref = ref

    def __call__(self):
        return self._ref()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (_return_none, ())


def _param_alias_group(w, storage_gid):
    """Return a shared ``_AclAliasGroup`` for modules packed from the exact same live tensor."""
    wid = id(w)
    cached = _ACL_PARAM_ALIAS_CACHE.get(wid)
    if cached is not None:
        w_ref, cached_sgid, cached_ag = cached
        if w_ref() is w and cached_sgid == storage_gid:
            return cached_ag
        _ACL_PARAM_ALIAS_CACHE.pop(wid, None)
    ag = _AclAliasGroup(next(_ACL_STORAGE_GROUP_SEQ))
    try:
        def _evict(_dead_ref, key=wid):
            cur = _ACL_PARAM_ALIAS_CACHE.get(key)
            if cur is not None and cur[0] is _dead_ref:
                _ACL_PARAM_ALIAS_CACHE.pop(key, None)

        _ACL_PARAM_ALIAS_CACHE[wid] = (weakref.ref(w, _evict), storage_gid, ag)
    except TypeError:
        pass
    return ag


class _TorchStorageAliasEntry:
    """Weak lifetime tracker for a PyTorch ``StorageImpl`` across tensor wrappers."""

    __slots__ = (
        "cdata", "dev_s", "sptr", "storage_group_id",
        "wptr", "free_fn", "use_count_fn", "upgrade_fn",
    )

    def __init__(
        self,
        cdata: int,
        dev_s: str,
        sptr: int,
        wptr,
        free_fn,
        use_count_fn,
        upgrade_fn=None,
        storage_group_id=None,
    ):
        self.cdata = cdata
        self.dev_s = dev_s
        self.sptr = sptr
        self.storage_group_id = next(_ACL_STORAGE_GROUP_SEQ) if storage_group_id is None else storage_group_id
        self.wptr = wptr
        self.free_fn = free_fn
        self.use_count_fn = use_count_fn
        self.upgrade_fn = upgrade_fn

    def is_alive(self) -> bool:
        """Return True iff the tracked C++ ``StorageImpl`` still has strong owners."""
        wptr = self.wptr
        if wptr is None or not callable(self.use_count_fn):
            return False
        try:
            alive = int(self.use_count_fn(wptr)) > 0
        except Exception:
            alive = False
        if not alive:
            self.release()
            return False
        return True

    def live_data_ptr(self) -> int:
        """Return ``self.sptr`` iff the ``StorageImpl`` is alive and still owns ``self.sptr``."""
        if not self.is_alive() or self.sptr <= 0:
            return 0
        if callable(self.upgrade_fn):
            cur_st = None
            try:
                cur_st = self.upgrade_fn(self.wptr)
                if cur_st is None or int(cur_st.data_ptr()) != self.sptr:
                    del cur_st
                    return 0
            except Exception:
                del cur_st
                return 0
            del cur_st
        return self.sptr

    def release(self) -> None:
        wptr = self.wptr
        if wptr is not None:
            self.wptr = None
            if callable(self.free_fn):
                try:
                    self.free_fn(wptr)
                except Exception:
                    pass

    def __copy__(self):
        # Never duplicate ownership of a native weak StorageImpl handle.
        return _TorchStorageAliasEntry(
            0, "", 0, None, None, None, upgrade_fn=None,
            storage_group_id=self.storage_group_id,
        )

    def __deepcopy__(self, memo):
        # Deepcopied packed tensors are independent allocations: never copy the
        # native weak handle (prevents double-free) or link to source storage.
        detached = _TorchStorageAliasEntry(
            0, "", 0, None, None, None, upgrade_fn=None,
            storage_group_id=copy.deepcopy(self.storage_group_id, memo),
        )
        memo[id(self)] = detached
        return detached

    def __getstate__(self):
        return (0, "", 0, self.storage_group_id)

    def __setstate__(self, state):
        cdata, dev_s, sptr, sgid = state
        self.cdata = cdata
        self.dev_s = dev_s
        self.sptr = sptr
        self.storage_group_id = sgid
        self.wptr = None
        self.free_fn = None
        self.use_count_fn = None
        self.upgrade_fn = None

    def __del__(self):
        self.release()


def _prune_dead_torch_storage_entries() -> None:
    if _ACL_TORCH_STORAGE_CACHE:
        dead = [k for k, entry in list(_ACL_TORCH_STORAGE_CACHE.items()) if not entry.is_alive()]
        for k in dead:
            entry = _ACL_TORCH_STORAGE_CACHE.pop(k, None)
            if entry is not None:
                entry.release()
    if _ACL_TORCH_STORAGE_PTR_CACHE:
        for pk, entries in list(_ACL_TORCH_STORAGE_PTR_CACHE.items()):
            alive = [e for e in entries if e.live_data_ptr() == pk[1]]
            if alive:
                _ACL_TORCH_STORAGE_PTR_CACHE[pk] = alive
            else:
                _ACL_TORCH_STORAGE_PTR_CACHE.pop(pk, None)


def _jittor_storage_id(w):
    """Return Jittor Core's monotonic 64-bit physical storage identity, or None."""
    fn = getattr(w, "_saved_storage_version", None)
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


def _torch_storage_weak_info(w):
    """Return ``(cdata, storage, free_fn, use_count_fn)`` for a PyTorch tensor, or None."""
    untyped_fn = getattr(w, "untyped_storage", None)
    if not callable(untyped_fn):
        return None
    try:
        storage = untyped_fn()
    except Exception:
        return None
    cdata = getattr(storage, "_cdata", None)
    weak_fn = getattr(storage, "_weak_ref", None)
    free_fn = getattr(type(storage), "_free_weak_ref", None) or getattr(storage, "_free_weak_ref", None)
    if not (isinstance(cdata, int) and cdata > 0 and callable(weak_fn) and callable(free_fn)):
        return None
    torch_mod = sys.modules.get("torch")
    c_mod = getattr(torch_mod, "_C", None) if torch_mod is not None else None
    use_count_fn = getattr(c_mod, "_storage_Use_Count", None) if c_mod is not None else None
    if not callable(use_count_fn):
        return None
    return cdata, storage, free_fn, use_count_fn


_GC_LEAF_TYPE_IDS = frozenset(
    id(t) for t in (
        str, bytes, bytearray, int, float, bool, complex, type(None),
    )
)


def _find_live_torch_peer_storages(dev_s: str, sptr: int, exclude_cdata: int):
    """Find live PyTorch storages sharing ``(dev_s, sptr)`` under a distinct ``_cdata``.

    Invoked only when packing a non-resizable (external/borrowed, e.g. DLPack or
    NumPy) storage so packing a borrowing child wrapper before its owning parent
    can attach weak tokens to the owning ``StorageImpl`` without retaining any
    strong tensor or storage reference. Keys class caches by ``id(type(obj))``
    (immune to unhashable metaclasses and throwing ``__class__`` descriptors)
    and walks reachable referents without calling ``gc.unfreeze()`` when
    ``gc.freeze()`` is active.
    """
    if sptr <= 0:
        return []
    torch_mod = sys.modules.get("torch")
    tensor_cls = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
    c_mod = getattr(torch_mod, "_C", None) if torch_mod is not None else None
    has_storage_fn = getattr(c_mod, "_has_storage", None) if c_mod is not None else None
    if tensor_cls is None or not callable(has_storage_fn):
        return []
    param_cls = getattr(getattr(torch_mod, "nn", None), "Parameter", None)
    seen_ok = {id(tensor_cls)}
    if param_cls is not None:
        seen_ok.add(id(param_cls))
    seen_no = set()
    peers = {}

    def _inspect(obj) -> None:
        cls = type(obj)
        cid = id(cls)
        if cid in seen_no:
            return
        if cid not in seen_ok:
            try:
                if issubclass(cls, tensor_cls):
                    seen_ok.add(cid)
                else:
                    seen_no.add(cid)
                    return
            except Exception:
                seen_no.add(cid)
                return
        try:
            if not has_storage_fn(obj):
                return
            if str(getattr(obj, "device", "")) != dev_s:
                return
            st = obj.untyped_storage()
            cdata = getattr(st, "_cdata", None)
            if not (isinstance(cdata, int) and cdata > 0 and cdata != exclude_cdata):
                return
            if int(st.data_ptr()) != sptr:
                return
            if cdata not in peers:
                peers[cdata] = st
        except Exception:
            pass

    for obj in gc.get_objects():
        _inspect(obj)

    get_freeze = getattr(gc, "get_freeze_count", None)
    if callable(get_freeze) and int(get_freeze()) > 0:
        frame_type = types.FrameType
        gen_type = types.GeneratorType
        coro_type = types.CoroutineType
        agen_type = types.AsyncGeneratorType
        visited = set()
        seen_frames = set()
        queue = []
        visited.add(id(visited))
        visited.add(id(seen_frames))
        visited.add(id(queue))
        visited.add(id(peers))
        visited.add(id(seen_ok))
        visited.add(id(seen_no))

        def _push(x) -> None:
            if id(type(x)) in _GC_LEAF_TYPE_IDS:
                return
            xid = id(x)
            if xid not in visited:
                visited.add(xid)
                queue.append(x)

        def _visit_frame(f) -> None:
            fid = id(f)
            if fid in seen_frames:
                return
            seen_frames.add(fid)
            try:
                fg = f.f_globals
                _push(fg)
                locs = f.f_locals
                for val in locs.values():
                    _push(val)
                # On Python < 3.13, reading f.f_locals on a CO_OPTIMIZED frame
                # materializes and caches a shadow dict on the frame that pins
                # subsequently deleted local variables until the frame returns.
                # Clear it when no external reference holds that dict; CPython
                # repopulates live fast locals on any future locals() call.
                if (
                    (f.f_code.co_flags & 0x1)
                    and type(locs) is dict
                    and locs is not fg
                    and sys.getrefcount(locs) == 3
                ):
                    locs.clear()
                del locs, fg
            except Exception:
                pass

        my_frame = sys._getframe()
        seen_frames.add(id(my_frame))
        visited.add(id(my_frame))
        top_frame = None
        f = None
        for top_frame in sys._current_frames().values():
            f = top_frame.f_back if top_frame is my_frame else top_frame
            while f is not None:
                _visit_frame(f)
                f = f.f_back
        my_frame = None
        top_frame = None
        f = None
        cv_mod = sys.modules.get("contextvars")
        copy_ctx = getattr(cv_mod, "copy_context", None) if cv_mod is not None else None
        if callable(copy_ctx):
            try:
                for val in copy_ctx().values():
                    _push(val)
            except Exception:
                pass
        for mod in list(sys.modules.values()):
            _push(mod)
        obj = None
        for obj in gc.get_objects():
            _push(obj)
        obj = None
        idx = 0
        cur = None
        ref = None
        while idx < len(queue):
            cur = queue[idx]
            idx += 1
            _inspect(cur)
            tcur = type(cur)
            if tcur is frame_type:
                _visit_frame(cur)
            elif tcur is gen_type:
                gf = getattr(cur, "gi_frame", None)
                if gf is not None:
                    _visit_frame(gf)
                gf = None
            elif tcur is coro_type:
                cf = getattr(cur, "cr_frame", None)
                if cf is not None:
                    _visit_frame(cf)
                cf = None
            elif tcur is agen_type:
                af = getattr(cur, "ag_frame", None)
                if af is not None:
                    _visit_frame(af)
                af = None
            try:
                refs = gc.get_referents(cur)
            except Exception:
                continue
            for ref in refs:
                if id(type(ref)) in _GC_LEAF_TYPE_IDS:
                    continue
                rid = id(ref)
                if rid not in visited:
                    visited.add(rid)
                    queue.append(ref)
            refs = None
        cur = None
        ref = None
        del queue, visited, seen_frames
    return list(peers.items())


def _fallback_storage_desc(w):
    """Return ``(device_str, storage_data_ptr, nbytes, cdata)`` for weak-token-free runtimes."""
    dev_s = str(getattr(w, "device", ""))
    untyped_fn = getattr(w, "untyped_storage", None)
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
    ptr_fn = getattr(w, "data_ptr", None)
    if callable(ptr_fn):
        try:
            p = int(ptr_fn())
            if p > 0:
                off_fn = getattr(w, "storage_offset", None)
                es_fn = getattr(w, "element_size", None)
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


def _acl_storage_root(w):
    """Walk Jittor/PyTorch physical storage-view chains to the owning root tensor."""
    cur = w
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


def _safe_tensor_version(tensor):
    """Read ``tensor._version`` without failing on PyTorch inference-mode tensors."""
    if tensor is None:
        return None
    try:
        return getattr(tensor, "_version", None)
    except RuntimeError:
        return None


def _acl_weight_view_sig(w, root):
    """Return a layout/dtype/version signature describing ``w`` within its storage."""
    off_fn = getattr(w, "storage_offset", None)
    str_fn = getattr(w, "stride", None)
    dtype_s = str(getattr(w, "dtype", "")).removeprefix("torch.")
    shape = tuple(int(d) for d in w.shape)
    ver = _safe_tensor_version(root if root is not None else w)
    if callable(off_fn) and callable(str_fn):
        try:
            return (
                int(off_fn()),
                shape,
                tuple(int(s) for s in str_fn()),
                dtype_s,
                ver,
            )
        except Exception:
            pass
    return (shape, dtype_s, ver)


def _pack_acl_weight_with_storage_meta(w, packer):
    """Pack ``w`` freshly and record weak storage-identity metadata without retaining ``w``.

    Always invokes ``packer(w)`` so in-place weight mutations (including
    ``torch.inference_mode()``, ``.data`` writes, ``set_()`` aliases, and
    Jittor tensors without version counters) can never serve or save stale
    cached packed weights.

    Returns ``(packed, storage_group_id, storage_token, jt_sid, storage_desc)``.
    """
    _prune_dead_torch_storage_entries()
    packed = packer(w)

    jt_sid = _jittor_storage_id(w)
    if jt_sid is not None:
        # Tier 1: Jittor Core monotonic 64-bit storage identity (ABA-free).
        return packed, ("jt_sid", jt_sid), None, (), jt_sid, None

    torch_info = _torch_storage_weak_info(w)
    if torch_info is not None:
        # Tier 2: PyTorch weak C++ StorageImpl tracker (ABA-free, including
        # live data_ptr verification via _new_with_weak_ptr against resize_()).
        cdata, storage, free_fn, use_count_fn = torch_info
        upgrade_fn = getattr(type(storage), "_new_with_weak_ptr", None)
        dev_s = str(getattr(w, "device", ""))
        sptr_fn = getattr(storage, "data_ptr", None)
        try:
            sptr = int(sptr_fn()) if callable(sptr_fn) else 0
        except Exception:
            sptr = 0
        resizable_fn = getattr(storage, "resizable", None)
        try:
            is_resizable = bool(resizable_fn()) if callable(resizable_fn) else True
        except Exception:
            is_resizable = True

        # For external/borrowed storages (e.g. DLPack / NumPy), discover any
        # currently-live owning/sibling storages sharing the exact (dev_s, sptr)
        # under distinct _cdata values so weak lifetime tracking survives freeing
        # this borrowing wrapper regardless of packing order.
        peer_storages = (
            _find_live_torch_peer_storages(dev_s, sptr, cdata)
            if (not is_resizable and sptr > 0)
            else []
        )

        entry = _ACL_TORCH_STORAGE_CACHE.get(cdata)
        if entry is not None and not entry.is_alive():
            _ACL_TORCH_STORAGE_CACHE.pop(cdata, None)
            entry = None

        inherited_gid = entry.storage_group_id if entry is not None else None
        if inherited_gid is None and sptr > 0:
            ptr_entries = _ACL_TORCH_STORAGE_PTR_CACHE.get((dev_s, sptr))
            if ptr_entries:
                for existing in ptr_entries:
                    if existing.live_data_ptr() == sptr:
                        inherited_gid = existing.storage_group_id
                        break
        if inherited_gid is None:
            for peer_cdata, _ in peer_storages:
                pe = _ACL_TORCH_STORAGE_CACHE.get(peer_cdata)
                if pe is not None and pe.is_alive():
                    inherited_gid = pe.storage_group_id
                    break
        if inherited_gid is None:
            inherited_gid = next(_ACL_STORAGE_GROUP_SEQ)

        # If this StorageImpl is already tracked under an older sptr (moved via
        # resize_/share_memory_), create a new entry tracking the current sptr
        # under the same storage_group_id while keeping any earlier entry's old
        # sptr invalidated against ABA.
        if entry is None or entry.sptr != sptr:
            wptr = storage._weak_ref()
            entry = _TorchStorageAliasEntry(
                cdata, dev_s, sptr, wptr, free_fn, use_count_fn,
                upgrade_fn=upgrade_fn,
                storage_group_id=inherited_gid,
            )
            _ACL_TORCH_STORAGE_CACHE[cdata] = entry
            if sptr > 0:
                _ACL_TORCH_STORAGE_PTR_CACHE.setdefault((dev_s, sptr), []).append(entry)

        peer_tokens = []
        for peer_cdata, peer_st in peer_storages:
            pe = _ACL_TORCH_STORAGE_CACHE.get(peer_cdata)
            if pe is not None and (not pe.is_alive() or pe.live_data_ptr() != sptr):
                pe = None
            if pe is None:
                p_weak_fn = getattr(peer_st, "_weak_ref", None)
                p_free_fn = getattr(type(peer_st), "_free_weak_ref", None) or getattr(peer_st, "_free_weak_ref", None)
                p_upgrade_fn = getattr(type(peer_st), "_new_with_weak_ptr", None)
                if callable(p_weak_fn) and callable(p_free_fn):
                    try:
                        p_wptr = p_weak_fn()
                        pe = _TorchStorageAliasEntry(
                            peer_cdata, dev_s, sptr, p_wptr, p_free_fn, use_count_fn,
                            upgrade_fn=p_upgrade_fn,
                            storage_group_id=inherited_gid,
                        )
                        if peer_cdata not in _ACL_TORCH_STORAGE_CACHE:
                            _ACL_TORCH_STORAGE_CACHE[peer_cdata] = pe
                        _ACL_TORCH_STORAGE_PTR_CACHE.setdefault((dev_s, sptr), []).append(pe)
                    except Exception:
                        pe = None
            if pe is not None:
                peer_tokens.append(pe)
        del peer_storages
        return packed, entry.storage_group_id, entry, tuple(peer_tokens), None, None

    # Tier 3: Weak-token-free fallback (keyed by live root identity + current
    # storage descriptor so set_() rebinding a live wrapper never aliases two
    # independent storages; never matched by freed raw pointers after death).
    root = _acl_storage_root(w)
    desc = _fallback_storage_desc(w)
    rid = id(root)
    cached = _ACL_PACKED_WEIGHT_CACHE.get(rid)
    storage_gid = None
    if cached is not None:
        root_ref, cached_desc, cached_gid = cached
        if root_ref() is root and cached_desc == desc:
            storage_gid = cached_gid
        else:
            _ACL_PACKED_WEIGHT_CACHE.pop(rid, None)
            cached = None
    if storage_gid is None:
        storage_gid = next(_ACL_STORAGE_GROUP_SEQ)
        try:
            def _evict(_dead_ref, key=rid):
                cur = _ACL_PACKED_WEIGHT_CACHE.get(key)
                if cur is not None and cur[0] is _dead_ref:
                    _ACL_PACKED_WEIGHT_CACHE.pop(key, None)

            _ACL_PACKED_WEIGHT_CACHE[rid] = (weakref.ref(root, _evict), desc, storage_gid)
        except TypeError:
            pass
    return packed, storage_gid, None, (), None, desc


def _record_acl_source_weight(
    layer,
    w,
    storage_group_id,
    storage_token=None,
    peer_tokens=(),
    jt_sid=None,
    storage_desc=None,
) -> None:
    """Keep only weak/group metadata for a packed weight's source storage."""
    root = _acl_storage_root(w)
    if storage_group_id is not None:
        layer._acl_weight_storage_group = _AclStorageGroup(storage_group_id)
        layer._acl_weight_alias_group = _param_alias_group(w, storage_group_id)
    else:
        if hasattr(layer, "_acl_weight_storage_group"):
            delattr(layer, "_acl_weight_storage_group")
        if hasattr(layer, "_acl_weight_alias_group"):
            delattr(layer, "_acl_weight_alias_group")
    layer._acl_source_view_sig = _acl_weight_view_sig(
        w, w if (storage_token is not None or jt_sid is not None) else root
    )
    if storage_token is not None:
        layer._acl_source_storage_token = storage_token
    elif hasattr(layer, "_acl_source_storage_token"):
        delattr(layer, "_acl_source_storage_token")
    if peer_tokens:
        layer._acl_source_peer_tokens = tuple(peer_tokens)
    elif hasattr(layer, "_acl_source_peer_tokens"):
        delattr(layer, "_acl_source_peer_tokens")
    if jt_sid is not None:
        layer._acl_source_jt_sid = _AclSourceJtSid(jt_sid)
    elif hasattr(layer, "_acl_source_jt_sid"):
        delattr(layer, "_acl_source_jt_sid")
    if storage_desc is not None:
        layer._acl_source_storage_desc = storage_desc
    elif hasattr(layer, "_acl_source_storage_desc"):
        delattr(layer, "_acl_source_storage_desc")
    try:
        layer._acl_source_weight_ref = _AclDetachedRef(weakref.ref(w))
    except TypeError:
        if hasattr(layer, "_acl_source_weight_ref"):
            delattr(layer, "_acl_source_weight_ref")
    try:
        layer._acl_source_root_ref = _AclDetachedRef(weakref.ref(root))
    except TypeError:
        if hasattr(layer, "_acl_source_root_ref"):
            delattr(layer, "_acl_source_root_ref")
    for stale_attr in ("_acl_source_weight_version", "_acl_source_root_version"):
        if hasattr(layer, stale_attr):
            delattr(layer, stale_attr)


def _maybe_batched_load_gc(freed_bytes: int, force: bool = False) -> None:
    _ACL_LOAD_GC_PENDING_BYTES[0] += max(0, int(freed_bytes))
    if force or _ACL_LOAD_GC_PENDING_BYTES[0] >= _ACL_LOAD_GC_THRESHOLD:
        _ACL_LOAD_GC_PENDING_BYTES[0] = 0
        jt.gc()


def dequant_block_fp8_to_f32(
    w_u8: np.ndarray,
    scale_inv: np.ndarray,
    block_size=(128, 128),
    logical_widths=None,
) -> np.ndarray:
    N, K = w_u8.shape
    bn, bk = int(block_size[0]), int(block_size[1])
    w_f32 = FP8_E4M3_LUT[w_u8]
    s = np.asarray(scale_inv, dtype=np.float32)
    if s.ndim == 0 or s.size == 1:
        w_f32 *= float(s.reshape(-1)[0])
        return w_f32
    if s.ndim == 1:
        if logical_widths is not None:
            widths = [int(w) for w in logical_widths]
            if len(widths) == s.shape[0] and sum(widths) == N and all(w >= 0 for w in widths):
                w_f32 *= np.repeat(s, widths)[:, None]
                return w_f32
        if s.shape[0] == N:
            w_f32 *= s[:, None]
            return w_f32
        if logical_widths is None and s.shape[0] > 0 and N % s.shape[0] == 0:
            w_f32 *= np.repeat(s, N // s.shape[0])[:, None]
            return w_f32
        raise ValueError(
            f"FP8 1D scale shape {s.shape} does not match weight {(N, K)} "
            f"(logical_widths={logical_widths})"
        )
    if s.ndim != 2:
        raise ValueError(f"Unsupported FP8 scale ndim={s.ndim} shape={s.shape} for weight {(N, K)}")
    if s.shape == (N, 1):
        w_f32 *= s
        return w_f32
    if N % bn == 0 and K % bk == 0 and s.shape == (N // bn, K // bk):
        w_f32.reshape(N // bn, bn, K // bk, bk).__imul__(s[:, None, :, None])
        return w_f32
    exp_shape = ((N + bn - 1) // bn, (K + bk - 1) // bk)
    if s.shape != exp_shape:
        raise ValueError(
            f"FP8 2D scale shape {s.shape} does not match expected {exp_shape} "
            f"for weight {(N, K)} and block_size {(bn, bk)}"
        )
    s_exp = np.repeat(np.repeat(s, bn, axis=0), bk, axis=1)[:N, :K]
    w_f32 *= s_exp
    return w_f32


def quant_per_channel_asym_int8(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Include 0.0 in [w_min, w_max] (matching Jittor core fp8_e4m3_to_w8a16_asym)
    # so one-sided or constant finite rows never saturate zp and corrupt values.
    w_min = np.minimum(w_f32.min(axis=1), 0.0)
    w_max = np.maximum(w_f32.max(axis=1), 0.0)
    scale = np.maximum((w_max - w_min) * (1.0 / 255.0), 1e-8).astype(np.float32)
    zp = np.clip(np.floor(-w_min / scale + 0.5) - 128.0, -128.0, 127.0).astype(np.float32)
    with np.errstate(invalid="ignore"):
        q = np.clip(np.floor(w_f32 / scale[:, None] + zp[:, None] + 0.5), -128.0, 127.0).astype(np.int8)
    offset = (-zp).astype(np.float32)
    return q, scale, offset


def _iter_safetensors_with_fp8_as_uint8(st_file: str, local_expert_ids, should_skip_weight):
    import torch
    from safetensors import safe_open

    with open(st_file, "rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(hdr_len).decode("utf-8"))
    data_start = 8 + hdr_len

    fp8_keys = []
    other_keys = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if should_skip_weight(name, local_expert_ids):
            continue
        if meta.get("dtype") == "F8_E4M3":
            fp8_keys.append((name, meta))
        else:
            other_keys.append(name)

    if fp8_keys:
        mm = np.memmap(st_file, dtype=np.uint8, mode="r")
        try:
            for name, meta in fp8_keys:
                s0, s1 = meta["data_offsets"]
                shape = tuple(meta["shape"])
                arr = np.array(mm[data_start + s0 : data_start + s1], copy=True).reshape(shape)
                yield name, torch.from_numpy(arr)
        finally:
            del mm

    if other_keys:
        with safe_open(st_file, framework="pt") as f:
            for name in other_keys:
                yield name, f.get_tensor(name)


_ACL_FP8_LINEAR_KERNELS = (
    "acl_fp8_e4m3_to_bf16",
    "acl_fp8_e4m3_to_w8a16_asym",
    "acl_pack_linear_weight",
    "acl_pack_int8_weight_nz",
    "acl_weight_quant_matmul_nz",
    "acl_packed_linear",
)
_ACL_FP8_MOE_KERNELS = (
    "acl_pack_fp8_moe_weights_nz",
    "acl_fused_moe_w8a8_nz",
    "acl_fused_moe_bf16_nz",
)


_CORE_FP8_NAN_CACHE = (None, None)


def _core_fp8_e4m3_preserves_nan(kernels=None) -> bool:
    """Probe public jittor.kernels.acl_fp8_e4m3_to_bf16 once for OCP 0x7f/0xff -> NaN parity."""
    global _CORE_FP8_NAN_CACHE
    k = jtk if kernels is None else kernels
    fn = getattr(k, "acl_fp8_e4m3_to_bf16", None) if k is not None else None
    if not callable(fn):
        return False
    cached_fn, cached_ok = _CORE_FP8_NAN_CACHE
    if cached_fn is fn and cached_ok is not None:
        return cached_ok
    ok = False
    try:
        probe_w = jt.array(np.array([[0x7F, 0xFF]], dtype=np.uint8))
        probe_s = jt.array(np.array([[1.0]], dtype=np.float32))
        out = fn(probe_w, probe_s, block_size=(1, 2))
        out_f32 = out.float32() if hasattr(out, "float32") else out
        vals = np.asarray(
            host_numpy(out_f32),
            dtype=np.float32,
        ).reshape(-1)
        ok = bool(vals.size == 2 and np.all(np.isnan(vals)))
    except Exception:
        ok = False
    _CORE_FP8_NAN_CACHE = (fn, ok)
    return ok


def _fp8_tensor_has_nan(w_u8) -> bool:
    """Return True if a uint8 FP8 E4M3FN tensor contains any 0x7f or 0xff NaN byte."""
    if isinstance(w_u8, jt.Var):
        try:
            nan_mask = (
                jt.logical_or(w_u8 == 127, w_u8 == 255)
                if callable(getattr(jt, "logical_or", None))
                else ((w_u8 == 127) | (w_u8 == 255))
            )
            any_res = jt.any(nan_mask) if callable(getattr(jt, "any", None)) else nan_mask.any()
            return bool(any_res.item() if hasattr(any_res, "item") else np.any(host_numpy(any_res)))
        except Exception:
            pass
    if hasattr(w_u8, "numpy"):
        arr = host_numpy(w_u8)
    else:
        arr = np.asarray(w_u8)
        if arr.dtype == object:
            return False
    return bool(np.any((np.asarray(arr, dtype=np.uint8) & 0x7F) == 0x7F))


def _acl_fp8_e4m3_to_bf16_nan_safe(w_dev, s_arr, block_size, kernels=None):
    """Run Core acl_fp8_e4m3_to_bf16 while preserving OCP 0x7f/0xff -> NaN on older Core builds."""
    k = jtk if kernels is None else kernels
    w_bf = k.acl_fp8_e4m3_to_bf16(w_dev, s_arr, block_size=block_size)
    if not _core_fp8_e4m3_preserves_nan(k) and _fp8_tensor_has_nan(w_dev):
        nan_mask = (
            jt.logical_or(w_dev == 127, w_dev == 255)
            if callable(getattr(jt, "logical_or", None))
            else ((w_dev == 127) | (w_dev == 255))
        )
        nan_val = jt.array(np.array(np.nan, dtype=np.float32)).cast(w_bf.dtype)
        w_bf = jt.where(nan_mask, nan_val, w_bf)
    return w_bf


def _has_acl_fp8_linear_kernels() -> bool:
    return jtk is not None and all(
        callable(getattr(jtk, name, None)) for name in _ACL_FP8_LINEAR_KERNELS
    )


def _has_acl_fp8_loader_kernels() -> bool:
    return _has_acl_fp8_linear_kernels() and all(
        callable(getattr(jtk, name, None)) for name in _ACL_FP8_MOE_KERNELS
    )


def patch_weight_utils_fp8(module):
    if getattr(module, "_jittor_acl_fp8_iter_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if not _has_acl_fp8_loader_kernels():
        return False
    orig = getattr(module, "safetensors_weights_iterator", None)
    if orig is None:
        return False
    should_skip_weight = getattr(module, "should_skip_weight", lambda n, e: False)
    natural_sort = getattr(module, "_natural_sort_key", lambda x: x)

    def _file_has_fp8(st_file):
        try:
            with open(st_file, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            return any(
                isinstance(v, dict) and v.get("dtype") == "F8_E4M3"
                for k, v in hdr.items() if k != "__metadata__"
            )
        except Exception:
            return False

    def acl_safetensors_weights_iterator(
        hf_weights_files,
        use_tqdm_on_load=False,
        safetensors_load_strategy=None,
        local_expert_ids=None,
        **kwargs,
    ):
        sorted_files = sorted(hf_weights_files, key=natural_sort)
        if not any(_file_has_fp8(p) for p in sorted_files):
            yield from orig(
                hf_weights_files,
                use_tqdm_on_load=use_tqdm_on_load,
                safetensors_load_strategy=safetensors_load_strategy,
                local_expert_ids=local_expert_ids,
                **kwargs,
            )
            return
        for st_file in sorted_files:
            yield from _iter_safetensors_with_fp8_as_uint8(
                st_file, local_expert_ids, should_skip_weight
            )

    set_attr(module, "safetensors_weights_iterator", acl_safetensors_weights_iterator)
    set_attr(module, "_jittor_acl_fp8_iter_patched", True)
    return True


def patch_fp8_linear_acl(module):
    if getattr(module, "_jittor_acl_fp8_linear_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if not _has_acl_fp8_linear_kernels():
        return False
    cls = getattr(module, "Fp8LinearMethod", None)
    if cls is None:
        return False
    import torch
    from vllm.model_executor.parameter import ModelWeightParameter, BlockQuantScaleParameter, PerTensorScaleParameter
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        create_fp8_scale_parameter,
        validate_fp8_block_shape,
    )

    def acl_fp8_init(self, quant_config):
        self.quant_config = quant_config
        self.is_scale_e8m0 = getattr(quant_config, "is_scale_e8m0", False)
        self.out_dtype = torch.get_default_dtype()
        self.input_dtype = torch.bfloat16
        self.marlin_input_dtype = None
        self.use_marlin = False
        self.use_deep_gemm = False
        self.weight_block_size = self.quant_config.weight_block_size
        self.block_quant = self.weight_block_size is not None
        self.act_q_static = self.quant_config.activation_scheme == "static"
        self.fp8_linear = None

    def acl_fp8_create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = self.weight_block_size if self.block_quant else None

        if self.block_quant:
            validate_fp8_block_shape(
                layer, input_size, output_size,
                input_size_per_partition, output_partition_sizes,
                self.weight_block_size,
            )

        weight = ModelWeightParameter(
            data=torch.empty(
                (output_size_per_partition, input_size_per_partition),
                dtype=torch.uint8,
                device="cpu",
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        if self.block_quant:
            scale = create_fp8_scale_parameter(
                BlockQuantScaleParameter,
                output_partition_sizes,
                input_size_per_partition,
                self.weight_block_size,
                weight_loader,
                scale_dtype=torch.float32,
            )
            layer.register_parameter("weight_scale_inv", scale)
        else:
            scale = create_fp8_scale_parameter(
                PerTensorScaleParameter,
                output_partition_sizes,
                input_size_per_partition,
                None,
                weight_loader,
            )
            layer.register_parameter("weight_scale", scale)

    def acl_fp8_process_weights(self, layer):
        mode = fp8_mode()
        w_raw = layer.weight
        scale_param = getattr(layer, "weight_scale_inv", None)
        if scale_param is None:
            scale_param = getattr(layer, "weight_scale", None)
        N, K = int(w_raw.shape[0]), int(w_raw.shape[1])
        bs = self.weight_block_size if self.block_quant else (N, K)

        with jt.no_grad():
            _s_ndim = getattr(scale_param, "ndim", 0)
            _s_valid_block = (
                bool(self.block_quant)
                and _s_ndim == 2
                and len(bs) == 2
                and int(scale_param.shape[0]) == (N + int(bs[0]) - 1) // int(bs[0])
                and int(scale_param.shape[1]) == (K + int(bs[1]) - 1) // int(bs[1])
            )
            _s_numel = (
                int(scale_param.numel())
                if callable(getattr(scale_param, "numel", None))
                else int(getattr(scale_param, "size", 1))
            )
            _s_valid_tensor = (
                not bool(self.block_quant)
                and _s_ndim in (0, 1)
                and _s_numel == 1
            )
            # Fast on-NPU 40-AIV path for validated block-FP8 or scalar per-tensor FP8 with K % 32 == 0
            _use_fast_on_device = K % 32 == 0 and N % 16 == 0 and (_s_valid_block or _s_valid_tensor)
            w_dev = None
            if _use_fast_on_device:
                w_dev = jt.array(host_numpy(w_raw) if not isinstance(w_raw, jt.Var) else w_raw).uint8().contiguous()
                if mode == "w8a16_nz" and not _core_fp8_e4m3_preserves_nan() and _fp8_tensor_has_nan(w_dev):
                    _use_fast_on_device = False
                    del w_dev
                    w_dev = None
            if _use_fast_on_device:
                s_arr = scale_param.float32().contiguous() if isinstance(scale_param, jt.Var) else jt.array(np.asarray(scale_param, dtype=np.float32))
                if s_arr.ndim == 0:
                    s_arr = s_arr.reshape((1, 1))
                elif s_arr.ndim == 1:
                    s_arr = s_arr.reshape((int(s_arr.shape[0]), 1))
                if mode == "w8a16_nz":
                    q_i8, aq_s, aq_o = jtk.acl_fp8_e4m3_to_w8a16_asym(w_dev, s_arr, block_size=bs)
                    w_nz = jtk.acl_pack_int8_weight_nz(q_i8)
                    aq_s = aq_s.stop_grad()
                    aq_o = aq_o.stop_grad()
                    jt.sync([w_nz, aq_s, aq_o])
                    del q_i8, w_dev, s_arr
                    layer._acl_fp8_mode = "w8a16_nz"
                    layer._acl_w_nz = w_nz
                    layer._acl_aq_scale = aq_s
                    layer._acl_aq_offset = aq_o
                else:
                    w_bf = _acl_fp8_e4m3_to_bf16_nan_safe(w_dev, s_arr, block_size=bs)
                    if _can_use_bf16_mc2(layer, K, N):
                        w_bf = w_bf.contiguous().stop_grad()
                        jt.sync([w_bf])
                        del w_dev, s_arr
                        layer._acl_fp8_mode = "bf16_mc2"
                        layer._acl_bf16_w_nd = w_bf
                    else:
                        w_nz = jtk.acl_pack_linear_weight(w_bf)
                        del w_bf, w_dev, s_arr
                        layer._acl_fp8_mode = "bf16_nz"
                        layer._acl_w_nz = w_nz
            else:
                w_u8 = np.asarray(host_numpy(w_raw), dtype=np.uint8)
                scale_np = np.asarray(
                    host_numpy(scale_param.float32())
                    if hasattr(scale_param, "float32")
                    else host_numpy(scale_param),
                    dtype=np.float32,
                )
                logical_widths = None if self.block_quant else getattr(layer, "logical_widths", None)
                w_f32 = dequant_block_fp8_to_f32(
                    w_u8, scale_np, block_size=bs, logical_widths=logical_widths
                )
                if mode == "w8a16_nz":
                    q_i8, aq_s, aq_o = quant_per_channel_asym_int8(w_f32)
                    w_nz = jtk.acl_pack_int8_weight_nz(jt.array(q_i8))
                    s_jt = jt.array(aq_s).bfloat16().stop_grad()
                    o_jt = jt.array(aq_o).bfloat16().stop_grad()
                    jt.sync([w_nz, s_jt, o_jt])
                    layer._acl_fp8_mode = "w8a16_nz"
                    layer._acl_w_nz = w_nz
                    layer._acl_aq_scale = s_jt
                    layer._acl_aq_offset = o_jt
                else:
                    w_bf = jt.array(w_f32).bfloat16()
                    if _can_use_bf16_mc2(layer, K, N):
                        w_bf = w_bf.contiguous().stop_grad()
                        jt.sync([w_bf])
                        layer._acl_fp8_mode = "bf16_mc2"
                        layer._acl_bf16_w_nd = w_bf
                    else:
                        w_nz = jtk.acl_pack_linear_weight(w_bf)
                        del w_bf
                        layer._acl_fp8_mode = "bf16_nz"
                        layer._acl_w_nz = w_nz
                del w_f32
            layer._acl_in_features = K
            layer._acl_out_features = N

        if hasattr(layer, "weight"):
            delattr(layer, "weight")
        if hasattr(layer, "weight_scale_inv"):
            delattr(layer, "weight_scale_inv")
        if hasattr(layer, "weight_scale"):
            delattr(layer, "weight_scale")
        # Conversion creates temporary FP8, dequantized and packed buffers. The
        # MoE path already performs this collection explicitly. Do the same for
        # ordinary linear layers before vLLM allocates the KV cache, otherwise
        # Drop the local aliases too.  Calling jt.gc() while w_raw and
        # scale_param are still live cannot reclaim their storage.
        del w_raw, scale_param
        # stale Jittor allocations can consume the cache budget on 64 GiB cards.
        jt.gc()

    def acl_fp8_apply(self, layer, x, bias=None):
        mode = getattr(layer, "_acl_fp8_mode", None)
        if mode == "w8a16_nz":
            out = jtk.acl_weight_quant_matmul_nz(
                x,
                layer._acl_w_nz,
                layer._acl_aq_scale,
                layer._acl_aq_offset,
                out_features=layer._acl_out_features,
            )
            if bias is not None:
                out = out + bias
            return out
        if mode == "bf16_nz":
            return jtk.acl_packed_linear(
                x,
                layer._acl_w_nz,
                layer._acl_in_features,
                layer._acl_out_features,
                bias=bias,
            )
        if mode == "bf16_mc2":
            return _acl_bf16_nd_linear(x, layer._acl_bf16_w_nd, bias=bias)
        raise RuntimeError(f"ACL Fp8LinearMethod called before process_weights_after_loading (mode={mode})")

    set_attr(cls, "__init__", acl_fp8_init)
    set_attr(cls, "create_weights", acl_fp8_create_weights)
    set_attr(cls, "process_weights_after_loading", acl_fp8_process_weights)
    set_attr(cls, "apply", acl_fp8_apply)
    set_attr(module, "_jittor_acl_fp8_linear_patched", True)
    return True


def _acl_linear_int8_config():
    """Parse opt-in dense INT8 FRACTAL_NZ linear configuration (default OFF)."""
    raw_mode = os.environ.get("JITTOR_ACL_LINEAR_MODE", "").strip().lower()
    if raw_mode in ("", "0", "off", "none", "bf16", "bf16_nz"):
        return None
    if raw_mode in ("auto", "int8_nz", "hybrid"):
        mode = "auto"
    elif raw_mode in ("w8a16_nz", "w8a8_nz"):
        mode = raw_mode
    else:
        raise ValueError(
            f"Unsupported JITTOR_ACL_LINEAR_MODE={raw_mode!r}; "
            "expected 'bf16', 'auto'/'int8_nz', 'w8a16_nz', or 'w8a8_nz'"
        )
    scope = os.environ.get("JITTOR_ACL_LINEAR_SCOPE", "mlp").strip().lower()
    if scope not in ("mlp", "mlp_gdn", "all"):
        raise ValueError(
            f"Unsupported JITTOR_ACL_LINEAR_SCOPE={scope!r}; expected 'mlp', 'mlp_gdn', or 'all'"
        )
    raw_max_m = os.environ.get("JITTOR_ACL_LINEAR_W8A16_MAX_M", "64").strip()
    try:
        max_m = int(raw_max_m)
    except ValueError as exc:
        raise ValueError(f"Invalid JITTOR_ACL_LINEAR_W8A16_MAX_M={raw_max_m!r}") from exc
    if max_m < 0:
        raise ValueError(f"JITTOR_ACL_LINEAR_W8A16_MAX_M must be >= 0, got {max_m}")
    raw_min_dim = os.environ.get("JITTOR_ACL_LINEAR_MIN_DIM", "1024").strip()
    try:
        min_dim = int(raw_min_dim)
    except ValueError as exc:
        raise ValueError(f"Invalid JITTOR_ACL_LINEAR_MIN_DIM={raw_min_dim!r}") from exc
    if min_dim < 32:
        raise ValueError(f"JITTOR_ACL_LINEAR_MIN_DIM must be >= 32, got {min_dim}")
    return mode, scope, max_m, min_dim


_ACL_LINEAR_INT8_EXCLUDED = frozenset({
    "visual", "vision", "mtp", "lm_head", "embed", "embed_tokens",
    "shared_expert", "shared_experts", "router", "gate", "ple",
    "conv1d", "in_proj_a", "in_proj_b", "in_proj_ba", "dt_bias",
})
_ACL_LINEAR_MLP_NAMES = frozenset({
    "gate_up_proj", "down_proj", "gate_proj", "up_proj", "w13_proj", "w2_proj",
})
_ACL_LINEAR_GDN_NAMES = frozenset({
    "in_proj_qkv", "in_proj_z", "in_proj_qkvz", "out_proj",
})


def _acl_linear_scope_matches(layer, scope: str) -> bool:
    prefix = str(getattr(layer, "prefix", "") or "").strip().lower()
    if not prefix:
        return False
    segs = [s for s in prefix.replace("/", ".").split(".") if s]
    if not segs or any(s in _ACL_LINEAR_INT8_EXCLUDED for s in segs):
        return False
    last = segs[-1]
    if scope == "mlp":
        return "mlp" in segs and last in _ACL_LINEAR_MLP_NAMES
    if scope == "mlp_gdn":
        if "mlp" in segs and last in _ACL_LINEAR_MLP_NAMES:
            return True
        return ("linear_attn" in segs or "gdn" in segs) and last in _ACL_LINEAR_GDN_NAMES
    return "layers" in segs


def _ensure_acl_linear_int8_capable(mode: str) -> None:
    if jtk is None or not all(
        callable(getattr(jtk, name, None))
        for name in ("acl_pack_linear_int8_nz", "acl_int8_linear_nz")
    ):
        raise NotImplementedError(
            f"JITTOR_ACL_LINEAR_MODE={mode!r} requires Jittor core acl_pack_linear_int8_nz "
            "and acl_int8_linear_nz exports"
        )
    has_w8a8_fn = getattr(jtk, "has_acl_w8a8_linear", None)
    has_w8a16_fn = getattr(jtk, "has_acl_w8a16_linear", None)
    has_w8a8 = bool(has_w8a8_fn()) if callable(has_w8a8_fn) else True
    has_w8a16 = bool(has_w8a16_fn()) if callable(has_w8a16_fn) else True
    if mode == "w8a8_nz" and not has_w8a8:
        raise NotImplementedError("JITTOR_ACL_LINEAR_MODE='w8a8_nz' requires CANN dynamic W8A8 linear ops")
    if mode == "w8a16_nz" and not has_w8a16:
        raise NotImplementedError("JITTOR_ACL_LINEAR_MODE='w8a16_nz' requires CANN W8A16 linear ops")
    if mode == "auto" and not (has_w8a8 and has_w8a16):
        raise NotImplementedError("JITTOR_ACL_LINEAR_MODE='auto' requires both CANN W8A16 and W8A8 linear ops")


def patch_unquantized_linear_nz(module):
    if getattr(module, "_jittor_acl_unquant_nz_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if os.environ.get("JT_ACL_PACK_BF16_LINEAR", "1") != "1":
        return False
    if jtk is None or not all(
        callable(getattr(jtk, name, None))
        for name in ("acl_pack_linear_weight", "acl_packed_linear")
    ):
        return False
    cls = getattr(module, "UnquantizedLinearMethod", None)
    if cls is None:
        return False
    orig_proc = getattr(cls, "process_weights_after_loading", None)
    orig_apply = getattr(cls, "apply", None)
    if orig_apply is None:
        return False

    def _clear_other_unquant_formats(layer, keep: str) -> None:
        if keep != "i8":
            for attr in ("_acl_unquant_i8_w_nz", "_acl_unquant_i8_w_sc", "_acl_unquant_i8_mode", "_acl_unquant_i8_max_m"):
                if hasattr(layer, attr):
                    delattr(layer, attr)
        else:
            for attr in (
                "_acl_source_weight_ref",
                "_acl_source_weight_version",
                "_acl_source_root_ref",
                "_acl_source_root_version",
                "_acl_source_storage_token",
                "_acl_source_peer_tokens",
                "_acl_source_jt_sid",
                "_acl_source_storage_desc",
                "_acl_source_view_sig",
                "_acl_weight_alias_group",
                "_acl_weight_storage_group",
            ):
                if hasattr(layer, attr):
                    delattr(layer, attr)
        if keep != "bf16_nd" and hasattr(layer, "_acl_unquant_bf16_w_nd"):
            delattr(layer, "_acl_unquant_bf16_w_nd")
        if keep != "bf16_nz" and hasattr(layer, "_acl_unquant_w_nz"):
            delattr(layer, "_acl_unquant_w_nz")

    def acl_unquant_process(self, layer):
        if orig_proc is not None:
            orig_proc(self, layer)
        i8_cfg = _acl_linear_int8_config()
        w = getattr(layer, "weight", None)
        w_dt = str(w.dtype).removeprefix("torch.") if isinstance(w, jt.Var) else ""
        if isinstance(w, jt.Var) and w.ndim == 2 and w_dt in ("bfloat16", "float16"):
            N, K = int(w.shape[0]), int(w.shape[1])
            if N >= 16 and K >= 16:
                with jt.no_grad():
                    if (i8_cfg is not None
                            and w_dt == "bfloat16"
                            and _acl_linear_scope_matches(layer, i8_cfg[1])
                            and N >= i8_cfg[3] and K >= i8_cfg[3]
                            and (N % 32) == 0 and (K % 16) == 0):
                        i8_mode, _, i8_max_m, _ = i8_cfg
                        _ensure_acl_linear_int8_capable(i8_mode)
                        w_nz, w_sc = jtk.acl_pack_linear_int8_nz(w, scale_dtype="bfloat16")
                        layer._acl_unquant_i8_w_nz = w_nz
                        layer._acl_unquant_i8_w_sc = w_sc
                        layer._acl_unquant_k = K
                        layer._acl_unquant_n = N
                        layer._acl_unquant_i8_mode = i8_mode
                        layer._acl_unquant_i8_max_m = i8_max_m
                        _clear_other_unquant_formats(layer, "i8")
                        delattr(layer, "weight")
                        del w
                        _maybe_batched_load_gc(N * K * 2)
                        return
                    if w_dt == "bfloat16" and _can_use_bf16_mc2(layer, K, N):
                        def _pack_bf16_nd(src):
                            nd = (src if (hasattr(src, "_storage_is_contiguous") and src._storage_is_contiguous()) else src.contiguous()).stop_grad()
                            if type(nd) is not jt.Var:
                                _core_ops = getattr(getattr(jt, "core", None), "ops", None)
                                _core_reshape = getattr(_core_ops, "reshape", None)
                                if callable(_core_reshape):
                                    try:
                                        nd = _core_reshape(nd, (N, K)).stop_grad()
                                    except Exception:
                                        pass
                            jt.sync([nd])
                            return nd

                        w_nd, storage_gid, storage_tok, peer_toks, jt_sid, storage_desc = (
                            _pack_acl_weight_with_storage_meta(w, _pack_bf16_nd)
                        )
                        layer._acl_unquant_bf16_w_nd = w_nd
                        _record_acl_source_weight(
                            layer, w, storage_gid, storage_tok, peer_toks, jt_sid, storage_desc
                        )
                        _clear_other_unquant_formats(layer, "bf16_nd")
                        delattr(layer, "weight")
                        del w
                        _maybe_batched_load_gc(N * K * 2)
                    else:
                        w_nz, storage_gid, storage_tok, peer_toks, jt_sid, storage_desc = (
                            _pack_acl_weight_with_storage_meta(w, jtk.acl_pack_linear_weight)
                        )
                        layer._acl_unquant_w_nz = w_nz
                        layer._acl_unquant_k = K
                        layer._acl_unquant_n = N
                        _record_acl_source_weight(
                            layer, w, storage_gid, storage_tok, peer_toks, jt_sid, storage_desc
                        )
                        _clear_other_unquant_formats(layer, "bf16_nz")
                        delattr(layer, "weight")
                        # Drop the local alias before collecting the original BF16
                        # tensor. Otherwise this layer's source weight remains live.
                        del w
                        _maybe_batched_load_gc(N * K * 2)

    def acl_unquant_apply(self, layer, x, bias=None):
        i8_nz = getattr(layer, "_acl_unquant_i8_w_nz", None)
        if i8_nz is not None:
            x_dt = str(x.dtype).removeprefix("torch.")
            x_bf = x if x_dt == "bfloat16" else x.cast("bfloat16")
            b_bf = (
                bias.cast("bfloat16")
                if (bias is not None and str(bias.dtype).removeprefix("torch.") != "bfloat16")
                else bias
            )
            out = jtk.acl_int8_linear_nz(
                x_bf,
                i8_nz,
                layer._acl_unquant_i8_w_sc,
                layer._acl_unquant_k,
                layer._acl_unquant_n,
                bias=b_bf,
                mode=getattr(layer, "_acl_unquant_i8_mode", "auto"),
                w8a16_max_m=getattr(layer, "_acl_unquant_i8_max_m", 64),
            )
            return out if x_dt == "bfloat16" else out.cast(x_dt)
        w_nd = getattr(layer, "_acl_unquant_bf16_w_nd", None)
        if w_nd is not None:
            return _acl_bf16_nd_linear(x, w_nd, bias=bias)
        w_nz = getattr(layer, "_acl_unquant_w_nz", None)
        if w_nz is not None:
            x_dt = str(x.dtype).removeprefix("torch.")
            w_dt = str(w_nz.dtype).removeprefix("torch.")
            if x_dt == w_dt:
                return jtk.acl_packed_linear(x, w_nz, layer._acl_unquant_k, layer._acl_unquant_n, bias=bias)
            x_cast = x.cast(w_dt)
            b_cast = bias.cast(w_dt) if (bias is not None and str(bias.dtype).removeprefix("torch.") != w_dt) else bias
            out = jtk.acl_packed_linear(x_cast, w_nz, layer._acl_unquant_k, layer._acl_unquant_n, bias=b_cast)
            return out.cast(x_dt)
        return orig_apply(self, layer, x, bias=bias)

    set_attr(cls, "process_weights_after_loading", acl_unquant_process)
    set_attr(cls, "apply", acl_unquant_apply)

    # Fuse RowParallelLinear (BF16 ND or W8A16_NZ) + HCCL AllReduce via Core CANN MC2
    row_cls = getattr(module, "RowParallelLinear", None)
    _has_mc2_bf16 = callable(getattr(jtk, "acl_bf16_matmul_all_reduce", None))
    _has_mc2_w8a16 = callable(getattr(jtk, "acl_w8a16_nz_matmul_all_reduce", None))
    if (row_cls is not None
            and (_has_mc2_bf16 or _has_mc2_w8a16)
            and not getattr(row_cls, "_jittor_acl_mc2_patched", False)):
        from vllm.distributed.parallel_state import get_tp_group
        orig_row_fwd = row_cls.forward
        min_m = max(1, int(os.environ.get("JITTOR_VLLM_ACL_MC2_MIN_M", "1")))

        def _resolve_hccl_gid():
            import torch.distributed as _dist
            tp_grp = get_tp_group()
            dev_grp = getattr(tp_grp, "device_group", None)
            if dev_grp is None:
                return None
            _bk = getattr(dev_grp, "_collective_backend", None)
            _bk_name = _bk() if callable(_bk) else getattr(dev_grp, "_backend_kind", None)
            if _bk_name != "hccl":
                return None
            _ws = int(getattr(tp_grp, "world_size", 1) or 1)
            # CANN 8.5 aclnnMatmulAllReduce returns ACL 561000 on a duplicate >2-rank
            # subgroup HcclComm created via dist.new_group(range(world)), whereas the
            # WORLD communicator (gid=0) succeeds across TP=2/4/8 even when interleaved
            # with subgroup dist.all_reduce. Use gid=0 whenever tp_grp spans WORLD.
            _global_ws = None
            try:
                if _dist.is_initialized():
                    _global_ws = int(_dist.get_world_size())
            except Exception:
                _global_ws = None
            _ranks = getattr(tp_grp, "ranks", None)
            _is_world = (
                _global_ws is not None
                and _ws == _global_ws
                and _ranks is not None
                and list(_ranks) == list(range(_global_ws))
            )
            if _is_world:
                return 0
            if _ws > 2:
                return None
            _ch = getattr(dev_grp, "_collective_handle", None)
            _h = _ch() if callable(_ch) else getattr(dev_grp, "_backend_handle", None)
            # gid=0 is reserved for the verified WORLD communicator; refuse unverified 0 for subgroups.
            return _h if (isinstance(_h, int) and _h > 0) else None

        def acl_row_forward(self, input_):
            if (_acl_mc2_enabled_for_layer(self)
                    and self.input_is_parallel
                    and self.reduce_results
                    and _acl_mc2_tp_ok(self.tp_size)
                    and (self.bias is None or self.skip_bias_add)
                    and isinstance(input_, jt.Var)
                    and str(input_.dtype).removeprefix("torch.") == "bfloat16"):
                fp8_mode = getattr(self, "_acl_fp8_mode", None)
                bf16_nd = getattr(self, "_acl_bf16_w_nd", None)
                if bf16_nd is None:
                    bf16_nd = getattr(self, "_acl_unquant_bf16_w_nd", None)
                if bf16_nd is not None or fp8_mode == "w8a16_nz":
                    k = int(input_.shape[-1])
                    m = int(input_.numel()) // max(1, k)
                    if m >= min_m and k % 16 == 0:
                        gid = _resolve_hccl_gid()
                        if gid is not None:
                            if bf16_nd is not None and _has_mc2_bf16:
                                # CANN 8.5 aclnnMatmulAllReduce hits a severe M=1 tiling cliff
                                # on large-K RowParallel layers (e.g. K=8704 down_proj: 0.98ms vs
                                # 0.45ms ND+AR); keep MC2 for M>=2 and small-K layers where it wins.
                                out_n = int(bf16_nd.shape[0])
                                if (not (m == 1 and k > 4096)
                                        and int(bf16_nd.shape[1]) == k and out_n % 32 == 0):
                                    out = jtk.acl_bf16_matmul_all_reduce(
                                        input_, bf16_nd, out_n, group_id=gid
                                    )
                                    if not self.return_bias:
                                        return out
                                    output_bias = self.bias if self.skip_bias_add else None
                                    return out, output_bias
                            elif fp8_mode == "w8a16_nz" and _has_mc2_w8a16:
                                out_n = int(self._acl_out_features)
                                if out_n % 32 == 0:
                                    out = jtk.acl_w8a16_nz_matmul_all_reduce(
                                        input_,
                                        self._acl_w_nz,
                                        self._acl_aq_scale,
                                        self._acl_aq_offset,
                                        out_n,
                                        group_id=gid,
                                    )
                                    if not self.return_bias:
                                        return out
                                    output_bias = self.bias if self.skip_bias_add else None
                                    return out, output_bias
            return orig_row_fwd(self, input_)

        set_attr(row_cls, "forward", acl_row_forward)
        set_attr(row_cls, "_jittor_acl_mc2_patched", True)

    set_attr(module, "_jittor_acl_unquant_nz_patched", True)
    return True




def patch_lm_head_embedding_nz(module):
    """Pack untied ParallelLMHead weights to FRACTAL_NZ after loading (lossless, ~2.6x faster lm_head)."""
    if getattr(module, "_jittor_acl_lmhead_nz_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if os.environ.get("JT_ACL_PACK_LM_HEAD_NZ", "1") != "1":
        return False
    if jtk is None or not all(
        callable(getattr(jtk, name, None))
        for name in ("acl_pack_linear_weight", "acl_packed_linear")
    ):
        return False
    cls = getattr(module, "UnquantizedEmbeddingMethod", None)
    if cls is None:
        return False
    orig_proc = getattr(cls, "process_weights_after_loading", None)
    orig_apply = cls.apply
    orig_tie = getattr(cls, "tie_weights", None)

    def acl_tie(self, layer, embed_tokens):
        layer._jittor_is_tied = True
        return orig_tie(self, layer, embed_tokens)

    def acl_proc(self, layer):
        if orig_proc is not None:
            orig_proc(self, layer)
        if type(layer).__name__ != "ParallelLMHead" or getattr(layer, "_jittor_is_tied", False):
            return
        w = getattr(layer, "weight", None)
        if (isinstance(w, jt.Var) and w.ndim == 2
                and str(w.dtype).removeprefix("torch.") in ("bfloat16", "float16")
                and int(w.shape[0]) % 16 == 0 and int(w.shape[1]) % 16 == 0):
            with jt.no_grad():
                w_nz, storage_gid, storage_tok, peer_toks, jt_sid, storage_desc = (
                    _pack_acl_weight_with_storage_meta(w, jtk.acl_pack_linear_weight)
                )
            layer._acl_lm_w_nz = w_nz
            layer._acl_lm_k = int(w.shape[1])
            layer._acl_lm_n = int(w.shape[0])
            _record_acl_source_weight(
                layer, w, storage_gid, storage_tok, peer_toks, jt_sid, storage_desc
            )
            try:
                delattr(layer, "weight")
            except Exception:
                pass
            del w
            _maybe_batched_load_gc(0, force=True)

    def acl_apply(self, layer, x, bias=None):
        w_nz = getattr(layer, "_acl_lm_w_nz", None)
        if w_nz is not None and str(x.dtype).removeprefix("torch.") == str(w_nz.dtype).removeprefix("torch."):
            return jtk.acl_packed_linear(x, w_nz, layer._acl_lm_k, layer._acl_lm_n, bias=bias)
        return orig_apply(self, layer, x, bias=bias)

    if orig_tie is not None:
        set_attr(cls, "tie_weights", acl_tie)
    set_attr(cls, "process_weights_after_loading", acl_proc)
    set_attr(cls, "apply", acl_apply)
    set_attr(module, "_jittor_acl_lmhead_nz_patched", True)
    return True


PATCHES = {
    "vllm.model_executor.model_loader.weight_utils": patch_weight_utils_fp8,
    "vllm.model_executor.layers.quantization.fp8": patch_fp8_linear_acl,
    "vllm.model_executor.layers.linear": patch_unquantized_linear_nz,
    "vllm.model_executor.layers.vocab_parallel_embedding": patch_lm_head_embedding_nz,
}
