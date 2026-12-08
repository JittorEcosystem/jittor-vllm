"""Qualify the untouched demonstration API server for the existing ACL AsyncMP.

The original AsyncLLM, /generate handlers, launcher and signal/drain logic run.
Only the pre-bind worker handshake and exception-safe client cleanup are owned
here. Importing this module does not import a tensor runtime or vLLM.
"""
import argparse
import ast
import asyncio
from functools import partial, wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from types import CodeType, FunctionType, ModuleType

from . import acl_async, acl_tensorizer, runtime

FLAG = "JITTOR_VLLM_ACL_ORIGINAL_API_SERVER"
SOURCE = "JITTOR_VLLM_ACL_ORIGINAL_API_SERVER_SOURCE"
SERVER_SHA256 = "14d832488615331b04fc9404987e539fbe8fd966d704a491157058c4eef95483"
CLIENT_SHA256 = "8128d47fc248351177f92eaa052e589190c251506ec0599bcf0e1838d77a308d"
SOURCES = {
    "vllm/entrypoints/launchers/launcher.py": "393c213ea68e12936e2ed018d4b6bc9368049bf0c26ab135790ac4fee15772ed",
    "vllm/engine/async_llm_engine.py": "3f751c61135ff53e463bb8fe363d342d5b3639829bce5d22bdabc620b412db5b",
    "vllm/v1/engine/async_llm.py": "46b1df9cb7466552e9ebd52f896eecc7e9e81bbf966077171f320366b7fcbbad",
}
TARGET_MODULE = "vllm.entrypoints.launchers.launcher"
_MARKER = "_jittor_original_api_server_owner"


def is_example(argv):
    return (len(argv) >= 3 and argv[0] == "example"
            and acl_tensorizer.digest(Path(argv[1]).resolve(strict=True)) == SERVER_SHA256)


def example_arguments(argv):
    if not is_example(argv):
        raise runtime.PrerequisiteError("Original demonstration API server source changed")
    source = Path(argv[1]).resolve(strict=True)
    args = list(argv[2:])
    if args and args[0] == "--":
        args.pop(0)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--load-format", default="auto")
    parser.add_argument("--dtype", default="auto")
    known, _ = parser.parse_known_args(args)
    if known.load_format != "tensorizer" or known.dtype != "bfloat16":
        raise ValueError("Original ACL API server requires the qualified BF16 Tensorizer checkpoint")
    if not acl_tensorizer.selected():
        raise runtime.PrerequisiteError("Original ACL API server requires the exact OPT Tensorizer profile")
    model = acl_tensorizer.inspect_checkpoint(known.model)
    return source, args, model


def selected():
    return os.environ.get(FLAG) == "1" and acl_async.selected()


def verify_sources(root):
    root = Path(root).resolve(strict=True)
    for relative, expected in SOURCES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or acl_tensorizer.digest(path) != expected:
            raise runtime.PrerequisiteError("Original API server provider changed: " + relative)


def _code(raw, path, qualified):
    code = compile(raw, str(path), "exec", dont_inherit=True, optimize=sys.flags.optimize)
    for name in qualified.split("."):
        code = next((x for x in code.co_consts if type(x) is CodeType and x.co_name == name), None)
        if code is None:
            raise runtime.PrerequisiteError("Original API server callable missing: " + qualified)
    return code


def _function(module, qualified, source, function=None):
    raw, path = source
    value = module
    for name in qualified.split("."):
        value = getattr(value, name)
    value = value if function is None else function
    if inspect.ismethod(value):
        value = value.__func__
    if (type(value) is not FunctionType or value.__globals__ is not vars(module)
            or value.__module__ != module.__name__ or value.__qualname__ != qualified
            or value.__closure__ is not None or value.__code__ != _code(raw, path, qualified)):
        raise runtime.PrerequisiteError("Original API server callable owner changed: " + qualified)
    node = ast.parse(raw)
    for name in qualified.split("."):
        node = next(n for n in node.body if isinstance(n, (ast.ClassDef, ast.FunctionDef,
                    ast.AsyncFunctionDef)) and n.name == name)

    def default(expression):
        if isinstance(expression, ast.Name):
            return vars(module)[expression.id], True
        if isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name):
            return getattr(vars(module)[expression.value.id], expression.attr), True
        return ast.literal_eval(expression), False

    def matches(actual, expression):
        expected, identity = default(expression)
        return actual is expected if identity else type(actual) is type(expected) and actual == expected

    defaults = value.__defaults__ or ()
    kwdefaults = value.__kwdefaults__ or {}
    expected_keys = {n.arg for n, v in zip(node.args.kwonlyargs, node.args.kw_defaults) if v is not None}
    if (len(defaults) != len(node.args.defaults)
            or not all(matches(v, n) for v, n in zip(defaults, node.args.defaults))
            or set(kwdefaults) != expected_keys
            or not all(matches(kwdefaults[n.arg], v) for n, v in
                       zip(node.args.kwonlyargs, node.args.kw_defaults) if v is not None)):
        raise runtime.PrerequisiteError("Original API server callable defaults changed: " + qualified)
    return value


def _launcher_source(module, original):
    from importlib.metadata import distribution
    from . import async_shutdown
    dist = distribution("vllm")
    root = Path(dist.locate_file("")).resolve(strict=True)
    acl_async.verify_sources(root)
    verify_sources(root)
    if module is not sys.modules.get(TARGET_MODULE):
        raise runtime.PrerequisiteError("Original API server launcher changed")
    source = async_shutdown._source(module, dist, root, SOURCES[TARGET_MODULE.replace('.', '/') + '.py'])
    _function(module, "serve_http", source, original)
    return dist, root


def _providers(module, original):
    from . import async_shutdown
    dist, root = _launcher_source(module, original)
    modules, sources = {}, {}
    for relative, digest in SOURCES.items():
        name = relative[:-3].replace("/", ".")
        owner = sys.modules.get(name)
        if type(owner) is not ModuleType:
            raise runtime.PrerequisiteError("Original API server provider is not loaded: " + name)
        modules[name] = owner
        sources[name] = async_shutdown._source(owner, dist, root, digest)
    if modules[TARGET_MODULE] is not module:
        raise runtime.PrerequisiteError("Original API server launcher changed")
    _function(module, "serve_http", sources[TARGET_MODULE], original)
    engine = modules["vllm.v1.engine.async_llm"]
    cls = engine.AsyncLLM
    if (cls.__module__ != engine.__name__ or cls.__qualname__ != "AsyncLLM"
            or modules["vllm.engine.async_llm_engine"].AsyncLLMEngine is not cls):
        raise runtime.PrerequisiteError("Original API server engine alias changed")
    for name in ("__init__", "from_engine_args", "generate", "collective_rpc"):
        _function(engine, "AsyncLLM." + name, sources[engine.__name__])
    # This existing owned transaction checks version/RECORD/source and the
    # original post-drain shutdown. It must already be installed for ACL HTTP.
    if getattr(engine, async_shutdown._MARKER, None) is None:
        raise runtime.PrerequisiteError("Original API server shutdown guard was not installed before startup")
    async_shutdown.patch_async_shutdown(engine)
    return cls


def _caller_client(frame, app, cls, wrapper):
    source = Path(os.environ.get(SOURCE, "")).resolve(strict=True)
    raw = source.read_bytes()
    owner = sys.modules.get("__main__")
    if (hashlib.sha256(raw).hexdigest() != SERVER_SHA256
            or type(owner) is not ModuleType or frame.f_globals is not vars(owner)
            or frame.f_code != _code(raw, source, "run_server")
            or Path(frame.f_globals.get("__file__", "")).resolve(strict=True) != source):
        raise runtime.PrerequisiteError("Original API server is outside its qualified run_server")
    for name in ("run_server", "init_app"):
        _function(owner, name, (raw, source))
    client = frame.f_globals.get("engine")
    if (frame.f_globals.get("serve_http") is not wrapper
            or frame.f_globals.get("AsyncLLMEngine") is not cls
            or app is not frame.f_globals.get("app") or app is not frame.f_locals.get("app")
            or frame.f_locals.get("llm_engine") is not None
            or app.state.args is not frame.f_locals.get("args")
            or type(client) is not cls or app.state.engine_client is not client
            or any(name in vars(client) for name in ("generate", "collective_rpc", "shutdown"))):
        raise runtime.PrerequisiteError("Original API server app/client ownership changed")
    return client


async def _cleanup_after(operation, cleanup):
    """Keep the original failure primary if cleanup also fails."""
    try:
        result = await operation
    except BaseException as original:
        try:
            await cleanup()
        except BaseException as error:
            raise original from error
        raise
    await cleanup()
    return result


def guard_launcher(module):
    if not selected():
        return False
    # Children inherit launch flags; this hook belongs only to the real API
    # parent, not registry inspectors or EngineCore processes.
    _, parent = acl_async._identity_parent()
    if os.getpid() != parent["pid"]:
        return False
    acl_async.validate_identity()
    from jittor.compat.transaction import set_attr
    existing = getattr(module, _MARKER, None)
    if existing is not None:
        if existing[1] is not module.serve_http:
            raise runtime.PrerequisiteError("Original API server transaction owner changed")
        _launcher_source(module, existing[0])
        return False
    original = module.serve_http
    # Import hooks may see the launcher early. Authenticate that function now;
    # require the actual loaded engine/alias/shutdown owners at its real call.
    _launcher_source(module, original)

    @wraps(original)
    async def guarded(app, *args, **kwargs):
        if getattr(module, _MARKER, None) is not identity or module.serve_http is not guarded:
            raise runtime.PrerequisiteError("Original API server transaction owner changed")
        if not selected():
            return await original(app, *args, **kwargs)
        acl_async.require_environment()
        cls = _providers(module, original)
        frame = inspect.currentframe()
        try:
            client = _caller_client(frame.f_back, app, cls, guarded)
        finally:
            del frame
        timeout = client.vllm_config.shutdown_timeout
        loop = asyncio.get_running_loop()

        async def cleanup():
            await loop.run_in_executor(None, partial(client.shutdown, timeout=timeout))

        async def start():
            session, parent = acl_async.validate_identity()
            reports = await client.collective_rpc("jittor_runtime_evidence",
                timeout=float(os.environ.get("JITTOR_VLLM_SERVE_HANDSHAKE_TIMEOUT", "120")))
            acl_async.validate_reports(reports, session, parent["pid"])
            evidence = dict(phase="original_service_worker_verified", workflow="original_api_server",
                            session=session, api_parent_pid=parent["pid"], workers=reports,
                            server_source=str(Path(os.environ[SOURCE]).resolve(strict=True)),
                            server_sha256=SERVER_SHA256)
            output = os.environ.get("JITTOR_VLLM_SERVE_EVIDENCE")
            if output:
                destination = Path(output)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
            print(json.dumps(evidence), flush=True)
            return await original(app, *args, **kwargs)

        # Original serve_http owns signal handling, configured timeout/drain and
        # the HTTP server. Its return is the original final HTTP shutdown awaitable.
        try:
            shutdown = await start()
        except BaseException as error:
            async def reraise():
                raise error
            return await _cleanup_after(reraise(), cleanup)
        return _cleanup_after(shutdown, cleanup)

    identity = (original, guarded)
    set_attr(module, "serve_http", guarded)
    set_attr(module, _MARKER, identity)
    return True


PATCHES = {TARGET_MODULE: guard_launcher}
