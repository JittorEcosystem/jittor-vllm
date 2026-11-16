"""vLLM-only ACL MemorySnapshot adapter; importing this file is host-only.

Register through the public module-patch transaction. The generic Torch memory
APIs remain unchanged. Model admission stays blocked on RNG/storage capabilities.
"""
from functools import wraps
import hashlib
import inspect
from pathlib import Path
import sys
from types import CodeType, FunctionType

from .version_contract import acl_variant_selected

MEM_UTILS_SOURCE_SHA256 = "c56776468121f217e205df157289bc90a2ea3719d3ce3d63c597efe3cfd66919"
TARGET_MODULE = "vllm.utils.mem_utils"
_MARKER = "_jittor_acl_memory_measure"


def _verify_source(module, original):
    """Check both the source payload and the method actually loaded from it."""
    if module.__name__ != TARGET_MODULE:
        raise RuntimeError("ACL MemorySnapshot module identity changed")
    path = Path(module.__file__).resolve(strict=True)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != MEM_UTILS_SOURCE_SHA256:
        raise RuntimeError("ACL MemorySnapshot source SHA changed")
    if (not isinstance(original, FunctionType)
            or original.__globals__ is not vars(module)
            or Path(original.__code__.co_filename).resolve() != path
            or original.__closure__ is not None
            or original.__defaults__ is not None
            or original.__kwdefaults__ is not None
            or tuple(inspect.signature(original).parameters) != ("self",)):
        raise RuntimeError("ACL MemorySnapshot loaded method identity changed")
    # Compiling the pinned source executes no imports or module body. Compare
    # its nested method code, so a replacement callable cannot borrow a filename.
    code = compile(source, original.__code__.co_filename, "exec",
                   dont_inherit=True, optimize=sys.flags.optimize)
    try:
        cls_code = next(c for c in code.co_consts
                        if isinstance(c, CodeType) and c.co_name == "MemorySnapshot")
        method_code = next(c for c in cls_code.co_consts
                           if isinstance(c, CodeType) and c.co_name == "measure")
    except StopIteration as error:
        raise RuntimeError("ACL MemorySnapshot source ABI changed") from error
    if original.__code__ != method_code:
        raise RuntimeError("ACL MemorySnapshot loaded method code changed")


def _counter(value, label):
    if type(value) is not int or value < 0:
        raise RuntimeError("Invalid native ACL memory counter: " + label)
    return value


def _measure_acl(snapshot, clock):
    if not acl_variant_selected():
        raise RuntimeError("ACL MemorySnapshot requires explicit ACL selection")
    import jittor as jt
    from .acl_platform import _current_memory

    # _current_memory verifies the real Core/source/frontend owner, existing
    # context and bidirectional SDK/admission mapping; it never switches device.
    index = int(jt.core.current_device())
    free, total = _current_memory(snapshot.device_)
    free, total = _counter(free, "free"), _counter(total, "total")
    if total == 0 or free > total:
        raise RuntimeError("Invalid ACL driver free/total memory")
    if int(jt.flags.use_sfrl_allocator) != 1:
        raise RuntimeError("ACL MemorySnapshot requires native SFRL pool accounting")
    if jt.core.backend_fallback_count() != 0:
        raise RuntimeError("ACL MemorySnapshot observed backend fallback")
    allocated = _counter(jt.core.device_memory_used(index), "allocated")
    reserved = _counter(jt.core.device_memory_reserved(index), "reserved")
    peak = _counter(jt.core.device_memory_peak(index), "peak")
    if peak < allocated or reserved < allocated:
        raise RuntimeError("Inconsistent native ACL memory counters")
    if int(jt.core.current_device()) != index or jt.core.backend_fallback_count() != 0:
        raise RuntimeError("ACL MemorySnapshot device/fallback changed during query")
    # Preserve vLLM field names, arithmetic and timestamp. In particular, the
    # legacy cuda_memory field denotes actual ACL driver use on this platform.
    # Do not clamp non_torch_memory or substitute host/aggregate pool estimates.
    values = dict(torch_peak=peak, torch_allocated=allocated,
                  free_memory=free, total_memory=total,
                  cuda_memory=total - free, torch_memory=reserved,
                  non_torch_memory=total - free - reserved,
                  timestamp=clock())
    snapshot.__dict__.update(values)


def patch_memory_snapshot(module):
    if not acl_variant_selected():
        return False
    cls = module.MemorySnapshot
    if cls.__module__ != TARGET_MODULE:
        raise RuntimeError("ACL MemorySnapshot class identity changed")
    owned = vars(cls).get(_MARKER)
    if owned is not None:
        if vars(cls).get("measure") is not owned:
            raise RuntimeError("ACL MemorySnapshot method replaced externally")
        _verify_source(module, owned.__wrapped__)
        return False
    original = cls.measure
    _verify_source(module, original)
    from jittor.compat.transaction import set_attr

    @wraps(original)
    def measure(self):
        return _measure_acl(self, module.time.time)

    set_attr(cls, "measure", measure)
    set_attr(cls, _MARKER, measure)
    return True


PATCHES = {TARGET_MODULE: patch_memory_snapshot}
