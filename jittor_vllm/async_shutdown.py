"""Source-bound AsyncLLM shutdown ordering for explicit ACL/CPU HTTP profiles.

The original shutdown still owns every cleanup and its timeout. Only drained
output consumption is cancelled after manager exit and before transport close.
No engine exception is filtered and no task completion is waited for here.
"""
import ast
import asyncio
import base64
from contextvars import ContextVar
from functools import wraps
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys
from types import CodeType, FunctionType

from .version_contract import (acl_variant_selected, cpu_variant_selected,
                               supported_version_pair)

TARGET_MODULE = "vllm.v1.engine.async_llm"
SOURCE_SHA256 = "46b1df9cb7466552e9ebd52f896eecc7e9e81bbf966077171f320366b7fcbbad"
CORE_CLIENT_SHA256 = "969832582303057621f5c3ced4561a6bcc2ecc73d4d79b4dd97da0e84cb43e6c"
ASYNC_UTILS_SHA256 = "7288d88a8d065453f1251008bfe03bf3c0997cca7f670c099bca0962db3a7588"
PROMETHEUS_SHA256 = "a835583311820f2e374a9e42ae229de1195081b288abc40ccc08eb368d6dc228"
OUTPUT_PROCESSOR_SHA256 = "80a01067f4b3b351239506a3a1754dafdfc83cd162352d95545ba8ebed44c447"
_MARKER = "_jittor_async_shutdown_owner"
_SHUTDOWN_SCOPE = ContextVar("jittor_vllm_async_shutdown", default=None)


def selected():
    """Opt-in HTTP development profiles only; ordinary CUDA stays upstream."""
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        return False
    if acl_variant_selected():
        return os.environ.get("JITTOR_VLLM_ACL_HTTP") == "1"
    return cpu_variant_selected() and (
        (os.environ.get("JITTOR_VLLM_CPU_POOLING_ENGINE") == "1"
         and os.environ.get("JITTOR_VLLM_ACL_JINA_V3") == "1")
        or (os.environ.get("JITTOR_VLLM_CPU_CAUSAL_ENGINE") == "1"
            and os.environ.get("JITTOR_VLLM_CPU_UNQUANTIZED_GEMM") == "1"))


def _source(module, distribution, root, digest):
    name = module.__name__
    relative = name.replace(".", "/") + ".py"
    path = Path(distribution.locate_file(relative)).resolve(strict=True)
    if (not path.is_relative_to(root)
            or path != (root / relative).resolve(strict=True)
            or sys.modules.get(name) is not module
            or Path(inspect.getfile(module)).resolve(strict=True) != path):
        raise RuntimeError("Async shutdown source owner changed: " + name)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("Async shutdown original source changed: " + name)
    entry = next((p for p in distribution.files or () if str(p) == relative), None)
    encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
    if (entry is None or entry.hash is None or entry.hash.mode != "sha256"
            or entry.hash.value != encoded or entry.size != len(raw)):
        raise RuntimeError("Async shutdown wheel RECORD changed: " + name)
    return raw, path


def _function(module, qualified, source, *, function=None):
    raw, path = source
    code = compile(raw, str(path), "exec", dont_inherit=True,
                   optimize=sys.flags.optimize)
    node = ast.parse(raw)
    value = module
    for name in qualified.split("."):
        code = next((c for c in code.co_consts
                     if isinstance(c, CodeType) and c.co_name == name), None)
        node = next((n for n in node.body
                     if isinstance(n, (ast.ClassDef, ast.FunctionDef,
                                       ast.AsyncFunctionDef)) and n.name == name), None)
        if code is None or node is None:
            raise RuntimeError("Async shutdown original AST changed: " + qualified)
        value = getattr(value, name)
    fn = value if function is None else function
    defaults = tuple(ast.literal_eval(n) for n in node.args.defaults) or None
    kwdefaults = {n.arg: ast.literal_eval(v) for n, v in
                  zip(node.args.kwonlyargs, node.args.kw_defaults) if v is not None} or None
    if (not isinstance(fn, FunctionType) or fn.__globals__ is not vars(module)
            or fn.__module__ != module.__name__ or fn.__qualname__ != qualified
            or Path(fn.__code__.co_filename).resolve(strict=True) != path
            or fn.__closure__ is not None or fn.__code__ != code
            or fn.__defaults__ != defaults or fn.__kwdefaults__ != kwdefaults):
        raise RuntimeError("Async shutdown loaded callable changed: " + qualified)
    return fn, node


def _originals(module, original, resources_original=None):
    distribution = metadata.distribution("vllm")
    upstream = sys.modules.get("vllm")
    if (distribution.metadata.get("Name") != "vllm"
            or upstream is None
            or not supported_version_pair(distribution.version,
                getattr(upstream, "__version__", None),
                acl_mode=acl_variant_selected(), cpu_mode=cpu_variant_selected())):
        raise RuntimeError("Async shutdown requires the exact vLLM version pair")
    if (module.__name__ != TARGET_MODULE
            or sys.modules.get(TARGET_MODULE) is not module):
        raise RuntimeError("Async shutdown target module changed")
    root = Path(distribution.locate_file("")).resolve(strict=True)
    sources = {}
    modules = {}
    for name, digest in ((TARGET_MODULE, SOURCE_SHA256),
            ("vllm.v1.engine.core_client", CORE_CLIENT_SHA256),
            ("vllm.utils.async_utils", ASYNC_UTILS_SHA256),
            ("vllm.v1.metrics.prometheus", PROMETHEUS_SHA256),
            ("vllm.v1.engine.output_processor", OUTPUT_PROCESSOR_SHA256)):
        owner = sys.modules.get(name)
        if owner is None:
            raise RuntimeError("Async shutdown original module missing: " + name)
        modules[name] = owner
        sources[name] = _source(owner, distribution, root, digest)
    _, node = _function(module, "AsyncLLM.shutdown", sources[TARGET_MODULE],
                        function=original)
    _function(module, "AsyncLLM._run_output_handler", sources[TARGET_MODULE])
    calls = [ast.unparse(n.func) for n in sorted(
        (n for n in ast.walk(node) if isinstance(n, ast.Call)),
        key=lambda n: (n.lineno, n.col_offset))]
    ordered = [name for name in calls if name in (
        "shutdown_prometheus", "renderer.shutdown", "engine_core.shutdown",
        "cancel_task_threadsafe")]
    if ordered != ["shutdown_prometheus", "renderer.shutdown", "engine_core.shutdown",
                   "cancel_task_threadsafe"]:
        raise RuntimeError("Async shutdown original cleanup AST changed")
    utils = modules["vllm.utils.async_utils"]
    for name in ("cancel_task_threadsafe", "run_in_loop", "in_loop"):
        _function(utils, name, sources[utils.__name__])
    if utils.asyncio is not asyncio or module.cancel_task_threadsafe is not utils.cancel_task_threadsafe:
        raise RuntimeError("Async shutdown cancellation helper owner changed")
    prometheus = modules["vllm.v1.metrics.prometheus"]
    _function(prometheus, "shutdown_prometheus", sources[prometheus.__name__])
    if module.shutdown_prometheus is not prometheus.shutdown_prometheus:
        raise RuntimeError("Async shutdown metrics helper owner changed")
    client = modules["vllm.v1.engine.core_client"]
    for name in ("MPClient.shutdown", "BackgroundResources.__call__",
                 "AsyncMPClient.get_output_async", "AsyncMPClient._ensure_output_queue_task"):
        _function(client, name, sources[client.__name__],
                  function=resources_original if name == "BackgroundResources.__call__" else None)
    processor = modules["vllm.v1.engine.output_processor"]
    getter, _ = _function(processor, "OutputProcessor.get_num_unfinished_requests",
                          sources[processor.__name__])
    return (utils.cancel_task_threadsafe, utils.run_in_loop,
            processor.OutputProcessor, getter)


def patch_async_shutdown(module):
    if not selected():
        return False
    from jittor.compat.transaction import set_attr
    cls = module.AsyncLLM
    client = sys.modules.get("vllm.v1.engine.core_client")
    existing = getattr(module, _MARKER, None)
    if existing is not None:
        if (not isinstance(existing, tuple) or len(existing) != 6
                or existing[0] is not cls or existing[2] is not cls.shutdown
                or client is None or existing[3] is not client.BackgroundResources
                or existing[5] is not client.BackgroundResources.__call__):
            raise RuntimeError("Async shutdown transaction owner changed")
        _originals(module, existing[1], existing[4])
        return False
    original = cls.shutdown
    _originals(module, original)
    resources_cls = client.BackgroundResources
    original_resources = resources_cls.__call__

    def require_owner():
        if (getattr(module, _MARKER, None) is not identity
                or module.AsyncLLM is not cls or cls.shutdown is not shutdown
                or client.BackgroundResources is not resources_cls
                or resources_cls.__call__ is not cleanup):
            raise RuntimeError("Async shutdown transaction owner changed")

    @wraps(original)
    def shutdown(self, timeout=None):
        require_owner()
        if not selected():
            return original(self, timeout=timeout)
        providers = _originals(module, original, original_resources)
        resources = getattr(getattr(self, "engine_core", None), "resources", None)
        processor = getattr(self, "output_processor", None)
        # Unrelated clients retain upstream behavior. Only the original async
        # transport and original request-state owner participate in this scope.
        scope = None
        if type(resources) is resources_cls and type(processor) is providers[2]:
            scope = (resources, getattr(self, "output_handler", None), processor, providers)
        token = _SHUTDOWN_SCOPE.set(scope)
        try:
            # Keep consumption alive throughout the original manager timeout/drain.
            return original(self, timeout=timeout)
        finally:
            _SHUTDOWN_SCOPE.reset(token)

    @wraps(original_resources)
    def cleanup(self):
        require_owner()
        scope = _SHUTDOWN_SCOPE.get()
        if scope is None or scope[0] is not self or not selected():
            return original_resources(self)
        _, handler, processor, providers = scope
        cancel, run_in_loop, _, count_pending = providers
        try:
            if handler is not None:
                if type(handler) is not asyncio.Task:
                    raise RuntimeError("Async shutdown output handler is not an original Task")
                if not handler.done() and handler.get_loop().is_closed():
                    raise RuntimeError("Async shutdown pending output handler loop is closed")
                if not handler.done():
                    def cancel_if_drained():
                        # Recheck on the consuming loop, with no await between the
                        # real pending-state check and cancellation. A queued final
                        # response leaves a request pending: retain upstream behavior.
                        if (getattr(module, _MARKER, None) is not identity
                                or not selected()):
                            return
                        require_owner()
                        if count_pending(processor) == 0:
                            cancel(handler)
                    run_in_loop(handler.get_loop(), cancel_if_drained)
        finally:
            # Original manager/coordinator/socket/task cleanup always runs even
            # when cancellation submission fails. No synchronous task wait.
            result = original_resources(self)
        return result

    identity = (cls, original, shutdown, resources_cls, original_resources, cleanup)
    set_attr(cls, "shutdown", shutdown)
    set_attr(resources_cls, "__call__", cleanup)
    set_attr(module, _MARKER, identity)
    return True


PATCHES = {TARGET_MODULE: patch_async_shutdown}
