"""Register a real native singleton before vLLM's multi-rank backend probe.

This is not an HCCL provider: backend availability stays unchanged. The pinned
public native ProcessGroup owns singleton state and its original Store; vLLM
still creates its WORLD/model-parallel groups and runs its original warmup.
"""
from functools import wraps
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from types import CodeType, FunctionType

from .acl_greedy import FLAG, require_config
from .version_contract import acl_variant_selected

TARGET_MODULE = "vllm.distributed.parallel_state"
SOURCE_SHA256 = "45f146af8e26299147b0b674d7593e03184814375df6db7f2ab5b45133fad52f"
FRAMEWORK_SOURCES = {
    "distributed/process_group.py": "9ec69ed1063c9a244aa653f5ee22a0d2bc38f01cd6c2f7b3e881593ce748e5f6",
    "distributed/store.py": "9cde722ec739fb6aa90d93d7cc0e937ec8d194dc9c81fc94143b7c248d8413e3",
    "compat/torch/installers/distributed.py": "86db1c12517652ba7bab6374d7a35a875ed9e2c6eeb4c981ca454e152a8ee09d",
}
# The reviewed Meta/inference cohort has its own public distributed owners.
# Legacy and private-Generator profiles below retain their original contracts.
META_FRAMEWORK_SOURCES = {
    "distributed/process_group.py": "3d2a0c1852142c9767fdc37dd8cdb3738b790182bdf72142c72c1b29e6482fe3",
    "distributed/store.py": "9cde722ec739fb6aa90d93d7cc0e937ec8d194dc9c81fc94143b7c248d8413e3",
    "compat/torch/installers/distributed.py": "02655f05a1f675885947033f9be2f3934739d31266ea2369c870af9f0e7d6f03",
}
PRIVATE_DISTRIBUTED_SHA256 = "42ffbf5faffd0ce4f99889e32486378279751aa330cbd77d38ea189e3c427ee3"
_owned = None
_MARKER = "_jittor_acl_single_rank_init"


def _selected():
    return acl_variant_selected() and os.environ.get(FLAG) == "1"


def _framework_sources():
    from .acl_scope import meta_profile_selected
    if meta_profile_selected():
        return dict(META_FRAMEWORK_SOURCES)
    from .acl_private_generator import selected
    sources = dict(FRAMEWORK_SOURCES)
    if selected():
        sources["compat/torch/installers/distributed.py"] = PRIVATE_DISTRIBUTED_SHA256
    return sources


def _verify_function(module, name, source, path, fn=None):
    fn = vars(module).get(name) if fn is None else fn
    if (not isinstance(fn, FunctionType) or fn.__globals__ is not vars(module)
            or fn.__closure__ is not None
            or Path(fn.__code__.co_filename).resolve() != path):
        raise RuntimeError("ACL singleton callable owner changed: " + name)
    compiled = compile(source, fn.__code__.co_filename, "exec",
                       dont_inherit=True, optimize=sys.flags.optimize)
    code = next((c for c in compiled.co_consts
                 if isinstance(c, CodeType) and c.co_name == name), None)
    if fn.__code__ != code:
        raise RuntimeError("ACL singleton callable code changed: " + name)
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    defaults = tuple(ast.literal_eval(n) for n in node.args.defaults) or None
    kwdefaults = {n.arg: ast.literal_eval(value) for n, value in
                  zip(node.args.kwonlyargs, node.args.kw_defaults) if value is not None} or None
    if fn.__defaults__ != defaults or fn.__kwdefaults__ != kwdefaults:
        raise RuntimeError("ACL singleton callable defaults changed: " + name)
    return fn


def _providers(torch):
    import jittor as jt
    from jittor import distributed as native
    from jittor.compat.torch import namespace_owner
    from .acl_platform import _require_acl
    _require_acl()
    if namespace_owner(torch) is not jt:
        raise RuntimeError("ACL singleton requires the Jittor-owned Torch namespace")
    root = Path(inspect.getfile(jt)).resolve().parent
    sources = {}
    for rel, digest in _framework_sources().items():
        from .acl_private_generator import selected
        from .acl_scope import meta_profile_selected
        if (selected() or meta_profile_selected()) and rel.startswith("compat/"):
            from .acl_doctor import _private_provider_source
            path = _private_provider_source(jt, rel, digest)
        else:
            path = (root / rel).resolve(strict=True)
            if not path.is_relative_to(root):
                raise RuntimeError("ACL singleton source escaped the framework")
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise RuntimeError("ACL singleton framework source changed: " + rel)
        sources[rel] = (source, path)
    for provider, names, rel in (
        (native, ("init_process_group", "destroy_process_group", "is_initialized",
                  "get_rank", "get_world_size", "get_backend", "get_default_store"),
         "distributed/process_group.py"),
        (torch.distributed, ("init_process_group", "destroy_process_group", "is_initialized",
                             "get_rank", "get_world_size", "get_backend",
                             "is_backend_available", "is_gloo_available"),
         "compat/torch/installers/distributed.py"),
    ):
        for public_name in names:
            fn = getattr(provider, public_name, None)
            origin = (public_name, getattr(fn, '__module__', None),
                      getattr(getattr(fn, '__code__', None), 'co_filename', None))
            owner = sys.modules.get(origin[1])
            if owner is None or getattr(owner, getattr(fn, '__name__', ''), None) is not fn:
                raise RuntimeError("ACL singleton public API owner changed: %r" % (origin,))
            try:
                _verify_function(owner, fn.__name__, *sources[rel])
            except RuntimeError as error:
                raise RuntimeError("ACL singleton public API rejected: %r: %s" % (origin, error)) from error
    return native, torch.distributed


def _identity(native, dist):
    if not native.is_initialized() or not dist.is_initialized():
        raise RuntimeError("ACL singleton registration did not initialize both owners")
    for provider in (native, dist):
        if (provider.get_rank() != 0 or provider.get_world_size() != 1
                or provider.get_backend() != "hccl"):
            raise RuntimeError("ACL singleton rank/world/backend changed")


def _release():
    global _owned
    if _owned is None:
        return
    native, dist, store = _owned
    if (not native.is_initialized() or native.get_default_store() is not store
            or native.get_rank() != 0 or native.get_world_size() != 1
            or native.get_backend() != "hccl"):
        raise RuntimeError("Refusing to destroy a changed or foreign ACL singleton")
    try:
        dist.destroy_process_group()
    finally:
        native.destroy_process_group()
        _owned = None


def _prepare(module, arguments):
    global _owned
    from vllm.config import get_current_vllm_config_or_none
    from .acl_scope import require_single_rank_environment
    config = get_current_vllm_config_or_none()
    if config is None:
        raise RuntimeError("ACL singleton requires the current real Engine configuration")
    from . import acl_basic
    from . import acl_pooling_engine
    if acl_pooling_engine.selected():
        acl_pooling_engine.require_config(config)
    elif acl_basic.selected():
        acl_basic.require_config(config)
    else:
        require_config(config)
    require_single_rank_environment(os.environ)
    parallel = config.parallel_config
    if (any(type(arguments[n]) is not int for n in ("world_size", "rank", "local_rank"))
            or arguments["world_size"] != 1 or arguments["rank"] != 0
            or arguments["local_rank"] != 0 or arguments["backend"] != "hccl"
            or getattr(parallel, "world_size", None) != 1
            or getattr(parallel, "nnodes", None) != 1
            or getattr(parallel, "enable_elastic_ep", None) is not False
            or module.envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP):
        raise RuntimeError("ACL native registration admits only the original single-rank Engine")
    method = arguments["distributed_init_method"]
    if not isinstance(method, str) or not method.startswith("file://"):
        raise RuntimeError("ACL singleton requires the original single-process FileStore rendezvous")
    native, dist = _providers(module.torch)
    if _owned is not None:
        if _owned[:2] != (native, dist) or native.get_default_store() is not _owned[2]:
            raise RuntimeError("ACL singleton registration owner changed")
        _identity(native, dist)
        return False
    if native.is_initialized() or dist.is_initialized():
        raise RuntimeError("Refusing to adopt an existing foreign process group")
    native.init_process_group(backend="hccl", init_method=method,
                              world_size=1, rank=0, timeout=arguments["timeout"])
    _owned = (native, dist, native.get_default_store())
    try:
        dist.init_process_group(backend="hccl", store=_owned[2], world_size=1, rank=0,
                                timeout=arguments["timeout"])
        _identity(native, dist)
    except BaseException:
        _release()
        raise
    print(json.dumps({"stage": "ACL_SINGLE_RANK_REGISTERED", "pid": os.getpid(),
                      "world_size": 1, "rank": 0, "backend": "hccl",
                      "communicator": "NOT_REQUIRED_FOR_SINGLETON",
                      "native_provider": inspect.getsourcefile(native.init_process_group),
                      "compat_provider": inspect.getsourcefile(dist.init_process_group),
                      "provider_source_sha256": _framework_sources()}), flush=True)
    return True


def patch_parallel_state(module):
    if not _selected():
        return False
    if module.__name__ != TARGET_MODULE:
        raise RuntimeError("ACL singleton vLLM module identity changed")
    path = Path(module.__file__).resolve(strict=True)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("ACL singleton vLLM source SHA changed")
    owned = vars(module).get(_MARKER)
    if owned:
        if (module.init_distributed_environment is not owned[0]
                or module.destroy_distributed_environment is not owned[1]):
            raise RuntimeError("ACL singleton wrapper replaced externally")
        _verify_function(module, "init_distributed_environment", source, path, owned[0].__wrapped__)
        _verify_function(module, "destroy_distributed_environment", source, path, owned[1].__wrapped__)
        return False
    original = _verify_function(module, "init_distributed_environment", source, path)
    destroy = _verify_function(module, "destroy_distributed_environment", source, path)
    signature = inspect.signature(original)
    from jittor.compat.transaction import set_attr

    @wraps(original)
    def initialize(*args, **kwargs):
        if not _selected():
            return original(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        created = _prepare(module, bound.arguments)
        try:
            return original(*args, **kwargs)
        except BaseException:
            if created:
                _release()
            raise

    @wraps(destroy)
    def shutdown(*args, **kwargs):
        try:
            return destroy(*args, **kwargs)
        finally:
            _release()

    set_attr(module, "init_distributed_environment", initialize)
    set_attr(module, "destroy_distributed_environment", shutdown)
    set_attr(module, _MARKER, (initialize, shutdown))
    return True


PATCHES = {TARGET_MODULE: patch_parallel_state}
