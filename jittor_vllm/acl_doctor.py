"""Source-bound ACL Tensor checks for the public runtime doctor only.

Read the public Tensor property through its pinned implementation; never
replace a getter, infer physical IDs, or install a Torch namespace attribute.
"""
import ast
import base64
import csv
import hashlib
from importlib import metadata
import inspect
from email.parser import Parser
import textwrap
from pathlib import Path
import sys
import sysconfig
import types

DEVICE_GETTER_MODULE = "jittor.compat.torch.installers.tensor.method_api"
DEVICE_GETTER_SHA256 = "75a70d6d7fe00e0087893ddb2b188f5dbd2d176aa84a293945c056231e0dfc80"
PRIVATE_FRAMEWORK_COMMIT = "955e57ffac13514a4523bb3ee8df35029fc0f1ac"
VLLM_PARAMETER_SOURCE_SHA256 = "ff6054fbd19ec932c548d562c6f4cc4506383b71cbe411fcfd554c8b1d87b510"
PRIVATE_DEVICE_GETTER_SHA256 = "3e94634a3304acd95a1e21f8e887db6d3e110601ff3f46fef5a31c7237d495cc"


# Cache only a pure Name parse keyed by its complete freshly read input text.
# Filesystem timestamps can have one-second granularity (including ctime).
_PRIVATE_WHEEL_NAMES = {}


def _private_installed_distributions(roots, name):
    """Keep complete discovery and live content reads; avoid repeat Name parsing.

    A name-filtered discovery misses a differently named metadata directory
    declaring Jittor. Stat-only invalidation also misses same-second rewrites.
    Every distribution is still discovered and its complete original metadata
    text read on every call. Only parsing of identical text can be reused.
    Target version/WHEEL/RECORD/provider bytes are checked by the caller anew.
    """
    global _PRIVATE_WHEEL_NAMES
    previous = _PRIVATE_WHEEL_NAMES
    current = {}
    matches = []
    # Discovery itself caches directory inventories by mtime. A same-timestamp
    # addition/removal can otherwise hide a duplicate wheel before we even read
    # its METADATA. Refresh through the stdlib finder API; retain our pure
    # content-keyed Name/RECORD parses and all original provider checks.
    metadata.MetadataPathFinder().invalidate_caches()
    for dist in metadata.distributions(path=sorted(map(str, roots))):
        if type(dist) is not metadata.PathDistribution:
            # Custom finder/provider metadata can override the public parser.
            # Keep its original semantics and do not reuse a cached Name.
            actual_name = dist.metadata.get("Name", "").lower().replace("_", "-")
            if actual_name == name:
                matches.append(dist)
            continue
        text = dist.read_text("METADATA") or dist.read_text("PKG-INFO") or dist.read_text("")
        if text in previous:
            actual_name = previous[text]
            current[text] = actual_name
        else:
            # The original public parser remains authoritative. Validate the
            # pure cached value against it before caching any input. Unusual
            # parser semantics or concurrent changes simply remain uncached.
            actual_name = dist.metadata.get("Name", "").lower().replace("_", "-")
            value = Parser().parsestr(text, headersonly=True).get("Name", "")
            if value and "\n" in value:
                value = textwrap.dedent(" " * 8 + value)
            parsed_name = value.lower().replace("_", "-")
            if parsed_name == actual_name:
                current[text] = parsed_name
        if actual_name == name:
            matches.append(dist)
    _PRIVATE_WHEEL_NAMES = current
    return matches


# One latest complete RECORD input and immutable parse only, never an owner or
# source-validation result. Full contents are read before every cache lookup.
_PRIVATE_WHEEL_RECORD = None


def _record_fields(entry):
    return (str(entry), entry.hash.mode if entry.hash else None,
            entry.hash.value if entry.hash else None, entry.size)


def _record_csv_fields(name, hash=None, size_str=None):
    mode, _, value = hash.partition("=") if hash else (None, None, None)
    return (str(metadata.PackagePath(name)), mode, value,
            int(size_str) if size_str else None)


def _record_parser_identity(dist):
    # Public parser replacement or live code changes must invalidate a warm
    # parse just as changes to CSV parsing configuration do.
    files = inspect.getattr_static(type(dist), "files", None)
    getter = files.fget if type(files) is property else None
    functions = (getter, inspect.getattr_static(type(dist), "_read_files_distinfo", None),
                 inspect.getattr_static(type(dist), "_read_files_egginfo", None))
    return (csv.reader, csv.field_size_limit(), metadata.PackagePath, metadata.FileHash,
            files, *((fn, getattr(fn, "__code__", None)) for fn in functions))


def _private_wheel_entries(dist, relative):
    """Select from a freshly read RECORD with original parser/error semantics."""
    global _PRIVATE_WHEEL_RECORD
    if type(dist) is not metadata.PathDistribution or set(vars(dist)) != {"_path"}:
        return [entry for entry in dist.files or () if str(entry) == relative]
    text = dist.read_text("RECORD")
    if not text:
        # Preserve original missing/empty RECORD and egg-info fallback behavior.
        return [entry for entry in dist.files or () if str(entry) == relative]
    parser = _record_parser_identity(dist)
    saved = _PRIVATE_WHEEL_RECORD
    if saved is not None and saved[0] == text and saved[2] == parser:
        records = saved[1]
    else:
        original = dist.files or ()
        records = tuple(_record_fields(entry) for entry in original)
        # Authenticate the pure parse against the original public files parser
        # before reusing it. Concurrent changes/unknown parsing stay uncached.
        try:
            parsed = tuple(_record_csv_fields(*row) for row in csv.reader(text.splitlines()))
        except (TypeError, ValueError, csv.Error):
            return [entry for entry in original if str(entry) == relative]
        if parsed == records and parser == _record_parser_identity(dist):
            _PRIVATE_WHEEL_RECORD = (text, parsed, parser)
        else:
            return [entry for entry in original if str(entry) == relative]
    entries = []
    for name, mode, value, size in records:
        if name != relative:
            continue
        # Fresh public objects always refer to this call's actual distribution.
        entry = metadata.PackagePath(name)
        entry.hash = metadata.FileHash(mode + "=" + value) if mode is not None else None
        entry.size = size
        entry.dist = dist
        entries.append(entry)
    return entries


def _private_wheel_getter():
    return _private_wheel_source("jittor-compat", DEVICE_GETTER_MODULE.replace(".", "/") + ".py",
                                 PRIVATE_DEVICE_GETTER_SHA256)


def _private_wheel_source(name, relative, digest):
    """Authenticate the private getter against this interpreter's installed wheel.

    A canonical source checkout can shadow wheel metadata on PYTHONPATH. Only
    the interpreter's installation directories may supply the wheel witness.
    """
    from .runtime import FRAMEWORK_VERSION
    roots = {Path(sysconfig.get_path(name)).resolve(strict=True)
             for name in ("purelib", "platlib")}
    matches = _private_installed_distributions(roots, name)
    if len(matches) != 1:
        raise RuntimeError("NPU private doctor requires one installed compat wheel")
    dist = matches[0]
    if dist.version != FRAMEWORK_VERSION or not dist.read_text("WHEEL"):
        raise RuntimeError("NPU private doctor requires the pinned compat wheel")
    entries = _private_wheel_entries(dist, relative)
    expected = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
    if (len(entries) != 1 or entries[0].hash is None
            or entries[0].hash.mode != "sha256" or entries[0].hash.value != expected):
        raise RuntimeError("NPU private doctor compat wheel RECORD differs from f09 getter")
    source = Path(dist.locate_file(entries[0])).resolve(strict=True)
    if source not in {root / relative for root in roots}:
        raise RuntimeError("NPU private doctor compat wheel source escaped its installation")
    raw = source.read_bytes()
    if (entries[0].size != len(raw)
            or hashlib.sha256(raw).hexdigest() != digest):
        raise RuntimeError("NPU private doctor compat wheel getter SHA256/size changed")
    return source


def _private_provider_source(jt, relative, digest):
    """Authenticate a pinned provider file in wheel or canonical source layout."""
    from .runtime import FRAMEWORK_VERSION
    compat = relative.startswith("compat/")
    name = "jittor-compat" if compat else "jittor"
    installed = _private_wheel_source(name, "jittor/" + relative, digest)
    package = Path(inspect.getfile(jt)).resolve(strict=True).parent
    if (package / relative).resolve() == installed:
        return installed
    if compat:
        base = (package / "compat").resolve(strict=True)
        manifest_name = relative.removeprefix("compat/")
        source = (base / manifest_name).resolve(strict=True)
        metadata_root = base
    else:
        # Framework's declared package-dir maps python/jittor and jittor.src
        # to different directories. Its egg-info manifest is project-relative.
        if package.name != "jittor" or package.parent.name != "python" or not relative.startswith("src/"):
            raise RuntimeError("NPU private provider requires canonical Framework source layout")
        base = package.parent.parent
        manifest_name = relative
        source = (base / relative).resolve(strict=True)
        metadata_root = package.parent
    if not source.is_relative_to(base):
        raise RuntimeError("NPU private provider source escaped its canonical package")
    matches = [dist for dist in metadata.distributions(path=[str(metadata_root)])
               if dist.metadata.get("Name", "").lower().replace("_", "-") == name]
    if len(matches) != 1 or matches[0].version != FRAMEWORK_VERSION:
        raise RuntimeError("NPU private provider requires one pinned source distribution")
    manifest = {str(entry) for entry in matches[0].files or ()}
    if manifest_name not in manifest or (not compat and "python/jittor/__init__.py" not in manifest):
        raise RuntimeError("NPU private provider source manifest changed")
    if compat and Path(matches[0].locate_file(manifest_name)).resolve(strict=True) != source:
        raise RuntimeError("NPU private provider source metadata path changed")
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError("NPU private provider source SHA256 changed")
    return source


def _private_getter_source(jt, distribution):
    if distribution.metadata.get("Name", "").lower().replace("_", "-") != "jittor-compat":
        raise RuntimeError("NPU private doctor source metadata is not jittor-compat")
    installed = _private_wheel_getter()
    relative = "torch/installers/tensor/method_api.py"
    package = Path(inspect.getfile(jt)).resolve(strict=True).parent
    compat = (package / "compat").resolve(strict=True)
    source = (compat / relative).resolve(strict=True)
    if source == installed:
        return installed
    # Explicit canonical source layout from compat/pyproject.toml: the
    # jittor.compat package maps to compat/, with an egg-info source manifest.
    # The official Torch shim can leave metadata pointing to the wheel. Locate
    # source metadata only within the loaded package, never via PYTHONPATH.
    from .runtime import FRAMEWORK_VERSION
    matches = [dist for dist in metadata.distributions(path=[str(compat)])
               if dist.metadata.get("Name", "").lower().replace("_", "-") == "jittor-compat"]
    if len(matches) != 1 or matches[0].version != FRAMEWORK_VERSION:
        raise RuntimeError("NPU private doctor requires one pinned canonical compat distribution")
    canonical = matches[0]
    if relative not in {str(entry) for entry in canonical.files or ()}:
        raise RuntimeError("NPU private doctor source manifest lacks the compat getter")
    if Path(canonical.locate_file(relative)).resolve(strict=True) != source:
        raise RuntimeError("NPU private doctor source is not the loaded Jittor compat package")
    return source


def _require_vllm_parameter_type(torch, tensor):
    """Authenticate the original unquantized vLLM weight subclass, without IO on tensors.

    The owner Parameter and actual runtime/placement are checked separately by
    the caller. This source-only part also works with genuine Native CPU objects.
    """
    module_name = "vllm.model_executor.parameter"
    module = sys.modules.get(module_name)
    namespace = vars(module) if type(module) is types.ModuleType else {}
    parameter = torch.nn.Parameter
    names = {"BasevLLMParameter": (parameter,),
             "_ColumnvLLMParameter": (namespace.get("BasevLLMParameter"),),
             "RowvLLMParameter": (namespace.get("BasevLLMParameter"),),
             "ModelWeightParameter": (namespace.get("_ColumnvLLMParameter"),
                                      namespace.get("RowvLLMParameter"))}
    if (type(tensor) is not namespace.get("ModelWeightParameter")
            or not isinstance(tensor, parameter) or namespace.get("Parameter") is not parameter
            or namespace.get("torch") is not torch):
        raise RuntimeError("NPU model evidence requires the installed owner Parameter or original vLLM weight type")
    roots = {Path(sysconfig.get_path(name)).resolve(strict=True)
             for name in ("purelib", "platlib")}
    distributions = [dist for dist in metadata.distributions(path=sorted(map(str, roots)))
                     if dist.metadata.get("Name", "").lower().replace("_", "-") == "vllm"]
    if len(distributions) != 1 or distributions[0].version not in ("0.29.0", "0.29.0+cpu"):
        raise RuntimeError("NPU model vLLM Parameter distribution changed")
    distribution = distributions[0]
    relative = "vllm/model_executor/parameter.py"
    entries = [entry for entry in distribution.files or () if str(entry) == relative]
    digest = VLLM_PARAMETER_SOURCE_SHA256
    encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
    if (not distribution.read_text("WHEEL") or len(entries) != 1
            or entries[0].hash is None or entries[0].hash.mode != "sha256"
            or entries[0].hash.value != encoded):
        raise RuntimeError("NPU model vLLM Parameter wheel RECORD changed")
    source = Path(distribution.locate_file(entries[0])).resolve(strict=True)
    if (source not in {root / relative for root in roots} or not namespace.get("__file__")
            or Path(namespace["__file__"]).resolve(strict=True) != source):
        raise RuntimeError("NPU model vLLM Parameter source ownership changed")
    raw = source.read_bytes()
    if len(raw) != entries[0].size or hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("NPU model vLLM Parameter source SHA256 changed")
    compiled = compile(raw, str(source), "exec", dont_inherit=True)
    codes = {}
    def collect(code):
        for child in code.co_consts:
            if isinstance(child, types.CodeType):
                codes[(child.co_name, child.co_firstlineno)] = child
                collect(child)
    collect(compiled)
    definitions = {node.name: node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef)}
    for name, bases in names.items():
        cls = namespace.get(name)
        node = definitions[name]
        methods = [item for item in node.body if isinstance(item, ast.FunctionDef)]
        expected_slots = {item.name for item in methods} | {"__module__", "__doc__"}
        if (not isinstance(cls, type) or cls.__module__ != module_name
                or cls.__name__ != name or cls.__qualname__ != name or cls.__bases__ != bases
                or set(vars(cls)) != expected_slots):
            raise RuntimeError("NPU model vLLM Parameter class identity/bases/slots changed")
        for method_name in expected_slots - {"__module__", "__doc__"}:
            descriptor = vars(cls)[method_name]
            if isinstance(descriptor, property):
                original_parts = {"fget" if not item.decorator_list or isinstance(item.decorator_list[0], ast.Name)
                                  else {"setter": "fset", "deleter": "fdel"}[item.decorator_list[0].attr]
                                  for item in methods if item.name == method_name}
                if {part for part in ("fget", "fset", "fdel")
                        if getattr(descriptor, part) is not None} != original_parts:
                    raise RuntimeError("NPU model vLLM Parameter property slots changed")
        for method in methods:
            descriptor = vars(cls)[method.name]
            decorators = method.decorator_list
            if decorators and isinstance(decorators[0], ast.Attribute):
                slot = {"setter": "fset", "deleter": "fdel"}.get(decorators[0].attr)
                function = getattr(descriptor, slot, None) if isinstance(descriptor, property) and slot else None
            elif decorators and isinstance(decorators[0], ast.Name) and decorators[0].id == "property":
                function = descriptor.fget if isinstance(descriptor, property) else None
            elif decorators and isinstance(decorators[0], ast.Name) and decorators[0].id == "classmethod":
                function = descriptor.__func__ if isinstance(descriptor, classmethod) else None
            elif not decorators:
                function = descriptor.__func__ if method.name == "__new__" and isinstance(descriptor, staticmethod) else descriptor
            else:
                function = None
            defaults = tuple(ast.literal_eval(value) for value in method.args.defaults) or None
            closure = getattr(function, "__closure__", None)
            if (not isinstance(function, types.FunctionType)
                    or function.__module__ != module_name or function.__globals__ is not namespace
                    or function.__qualname__ != name + "." + method.name
                    or function.__code__ != codes.get((method.name,
                        decorators[0].lineno if decorators else method.lineno))
                    or function.__defaults__ != defaults or function.__kwdefaults__ is not None
                    or (function.__code__.co_freevars == ("__class__",)
                        and (closure is None or len(closure) != 1 or closure[0].cell_contents is not cls))
                    or (function.__code__.co_freevars != ("__class__",) and closure is not None)):
                raise RuntimeError("NPU model vLLM Parameter live method differs from pinned source")


def _require_parameter_type(jt, torch, tensor):
    """Accept the owned Parameter or source-qualified original vLLM weight subclass."""
    from jittor.compat.torch import InstallContext
    from .acl_installation import META_SOURCE_SHA256
    module_type = torch.nn.Module
    owner = inspect.getattr_static(module_type, "_nn_frontend_owner", None)
    parameter_type = torch.nn.Parameter
    # Inspect only the already installed context. for_module() could create
    # missing state or change the strictness of an existing installation.
    context = vars(torch).get(InstallContext.CONTEXT_ATTR)
    provider = inspect.getmodule(type(owner))
    if (type(context) is not InstallContext or context.native_backend is not jt or context.target_namespace is not torch
            or context.state.get("Parameter") is not parameter_type
            or context.state.get("Module") is not module_type
            or context.state.get("Var") is not torch.Tensor
            or owner is None or context.state.get("nn_frontend_owner") is not owner
            or provider is None or provider.__name__ != "jittor.compat.torch.nn_frontend"
            or vars(provider).get("NNFrontendOwner") is not type(owner)
            or type(context.state.get("nn_class_adapter")) is not types.MethodType
            or context.state["nn_class_adapter"].__self__ is not owner
            or context.state["nn_class_adapter"].__func__ is not inspect.getattr_static(
                type(owner), "adapt_class", None)
            or context.state.get("nn_layer_adapters") is not owner.adapters
            or owner.backend is not jt
            or owner.tensor_type is not torch.Tensor or owner.Module is not module_type
            or owner.Parameter is not parameter_type or torch.nn.Parameter is not parameter_type
            or torch.nn.parameter.Parameter is not parameter_type
            or parameter_type.__bases__ != (torch.Tensor,)
            or vars(parameter_type).get("_parameter_backend") is not jt
            or vars(parameter_type).get("_frontend_result_type") is not torch.Tensor):
        raise RuntimeError("NPU model evidence requires the installed owner Parameter type")
    if type(tensor) is not parameter_type:
        _require_vllm_parameter_type(torch, tensor)
    # Exact types alone do not rule out instance shadows or mutated class slots.
    guarded = ("device", "location", "placement_backend", "device_id", "sync",
               "__getattribute__")
    if any(name in vars(tensor) or inspect.getattr_static(type(tensor), name, None)
           is not inspect.getattr_static(torch.Tensor, name, None) for name in guarded):
        raise RuntimeError("NPU model Parameter placement accessors were replaced")
    relative = "jittor/compat/torch/frontend.py"
    source = _private_provider_source(jt, relative.removeprefix("jittor/"),
                                      META_SOURCE_SHA256[relative])
    module_name = "jittor.compat.torch.frontend"
    module = sys.modules.get(module_name)
    namespace = vars(module) if module is not None else {}
    if not namespace.get("__file__") or Path(namespace["__file__"]).resolve(strict=True) != source:
        raise RuntimeError("NPU model Parameter source differs from installed compat")
    compiled = compile(source.read_bytes(), str(source), "exec", dont_inherit=True)
    originals = {code.co_name: code for code in compiled.co_consts
                 if isinstance(code, types.CodeType)}
    for slot, name in (("__new__", "parameter_new"), ("__init__", "parameter_init")):
        function = inspect.getattr_static(parameter_type, slot)
        if isinstance(function, staticmethod):
            function = function.__func__
        if (not isinstance(function, types.FunctionType)
                or function is not namespace.get(name) or function.__module__ != module_name
                or function.__qualname__ != name or function.__globals__ is not namespace
                or function.__closure__ is not None
                or Path(function.__code__.co_filename).resolve(strict=True) != source
                or function.__code__ != originals.get(name)
                or function.__defaults__ != ((None, True) if slot == "__new__" else None)
                or function.__kwdefaults__ is not None):
            raise RuntimeError("NPU model Parameter constructor differs from installed compat")


def parameter_diagnostic(parameter):
    """Best-effort rejected-object metadata, never a placement/authenticity claim."""
    cls = type(parameter)
    result = {"type": cls.__module__ + "." + cls.__qualname__}
    constructor = inspect.getattr_static(cls, "__new__", None)
    if isinstance(constructor, staticmethod):
        constructor = constructor.__func__
    code = getattr(constructor, "__code__", None)
    result["constructor_source"] = code.co_filename if code is not None else None
    for name in ("shape", "dtype"):
        try:
            value = getattr(parameter, name)
            result[name] = [int(dimension) for dimension in value] if name == "shape" else str(value)
        except Exception as error:
            result[name + "_error"] = type(error).__name__
    return result


def _require_device_getter(jt, torch, tensor, *, allow_parameter=False):
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError("NPU doctor requires the Jittor-owned Torch namespace")
    # Doctor factories/results must be the actual frontend Tensor, not an
    # arbitrary Var subclass overriding placement or device properties.
    if not isinstance(tensor, jt.Var):
        raise RuntimeError("NPU doctor requires the exact frontend Tensor type")
    if type(tensor) is not torch.Tensor:
        if not allow_parameter:
            raise RuntimeError("NPU doctor requires the exact frontend Tensor type")
        _require_parameter_type(jt, torch, tensor)
    descriptor = inspect.getattr_static(type(tensor), "device", None)
    module = sys.modules.get(DEVICE_GETTER_MODULE)
    namespace = vars(module) if module is not None else {}
    getter = descriptor.fget if isinstance(descriptor, property) else None
    if (not isinstance(getter, types.FunctionType)
            or getter is not namespace.get("_device")
            or getter.__module__ != DEVICE_GETTER_MODULE
            or getter.__qualname__ != "_device"
            or getter.__globals__ is not namespace
            or getter.__defaults__ is not None or getter.__kwdefaults__ is not None
            or getter.__closure__ is not None):
        raise RuntimeError("NPU doctor device property is not the loaded compat getter")
    from .runtime import FRAMEWORK_VERSION
    distribution = metadata.distribution("jittor-compat")
    if distribution.version != FRAMEWORK_VERSION:
        raise RuntimeError("NPU doctor requires the pinned compat distribution")
    from .acl_private_generator import selected
    from .acl_scope import meta_profile_selected
    private = selected() or meta_profile_selected()
    source = (_private_getter_source(jt, distribution) if private else
              Path(distribution.locate_file(DEVICE_GETTER_MODULE.replace(".", "/") + ".py")).resolve(strict=True))
    if (not namespace.get("__file__")
            or Path(namespace["__file__"]).resolve(strict=True) != source
            or Path(getter.__code__.co_filename).resolve(strict=True) != source):
        raise RuntimeError("NPU doctor device getter source differs from installed compat")
    raw = source.read_bytes()
    digest = PRIVATE_DEVICE_GETTER_SHA256 if private else DEVICE_GETTER_SHA256
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("NPU doctor compat device getter source SHA256 changed")
    # Compilation only: never execute/import the framework source. Comparing
    # code also rejects an in-memory replacement that borrows the right path.
    compiled = compile(raw, getter.__code__.co_filename, "exec", dont_inherit=True)
    originals = [code for code in compiled.co_consts
                 if isinstance(code, types.CodeType) and code.co_name == "_device"]
    if len(originals) != 1 or getter.__code__ != originals[0]:
        raise RuntimeError("NPU doctor loaded device getter code differs from source")
    return digest


def checked_tensor(jt, torch, tensor, *, user_device, allow_parameter=False):
    """Authenticate label provenance and actual ACL/user/physical placement."""
    if type(user_device) is not int or user_device < 0:
        raise ValueError("NPU doctor requires a nonnegative user ordinal")
    digest = _require_device_getter(jt, torch, tensor, allow_parameter=allow_parameter)
    from .acl_platform import tensor_identity
    # This synchronizes and validates the actual current SDK mapping, admitted
    # physical allocation, device residency, ACL backend2 and user ordinal.
    identity = tensor_identity(tensor)
    if identity["user_device"] != user_device:
        raise RuntimeError("NPU doctor SDK current user differs from requested ordinal")
    label = tensor.device
    if (type(label) is not torch.device or label.type != "npu"
            or label.index != user_device or str(label) != "npu:%d" % user_device):
        raise RuntimeError("NPU doctor Tensor label disagrees with its ACL placement")
    return dict(identity, device=str(label), api_device="cuda:%d" % user_device,
                device_getter_sha256=digest)
