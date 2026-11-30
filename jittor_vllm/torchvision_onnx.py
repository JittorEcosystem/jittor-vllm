"""Keep optional torchvision ONNX registration out of the fixed ACL text path.

The reviewed compat exporter explicitly rejects export and has no symbolic
registration API. Normal vision operators still import as written. Explicit
registration imports the real provider and preserves its original failure.
The separately reviewed real exporter preserves original vision registration.
This does not implement an ONNX module, exporter, graph or symbolic function.
"""
import ast
import copy
import hashlib
import importlib.abc
import importlib.machinery
from importlib import metadata
from pathlib import Path
import os
import sys

from jittor_vllm.version_contract import import_variant_selected, import_backend_selected

TARGET_MODULE = "torchvision.ops"
TORCHVISION_VERSION = "0.28.0+cpu"
SOURCE_SHA256 = "795bf5e90481c2029aa233941cc3c2cb8a2ef5978587e1e8095e03a6aad91b85"
REGISTRATION_SHA256 = "1726f5902da6d8ea9975f5bf33cea9b7df92eba7b5a8d5215cdbb511045ad37e"
PACKAGE_SHA256 = "775cb7a87f9b26eb9fcb498f79313560a4878968d458acaf95b9b5ae6b4656d3"
ROOT_MODULE = "torchvision"
META_REGISTRATION_SHA256 = "7c55fdb854bb38899949edfa4e68c7bd69190ea1fed4ae51bf593277661fcbc3"
AUTOGRAD_SHA256 = "3ff4c259c313aeeeffede07ef1232ac19f82b7ed77fee3fc95256a413a21fd3d"
COMPAT_COMPILER_SHA256 = "807adaede074f8257c84ccec9ee51bc81b8833de6b84ed189f344cbf3bad6938"
IMPLEMENTED_COMPILER_SHA256 = "0cd40492fb0d040719025b1ca2793fab7bb0e45a5973fa843b9618f4e9be5968"
REVIEWED_VISION_FACADE_SHA256 = "ac288043480e2512801dfdf99994d6eaedef3068b8d028fb91a742ff6f966bae"
IMPLEMENTED_ONNX_SHA256 = "e0807529f3e525e2f9d1685848a503567ba4e91ebab3f8373cb6283eca1101e8"


class UnsupportedOnnxImport(ImportError):
    """The source, owner or unsupported-export contract was not reviewed."""


def selected():
    return import_variant_selected()


def _require_integration():
    from . import bootstrap
    if not bootstrap._installed or not selected():
        raise UnsupportedOnnxImport("Requires active vLLM and explicit ACL selection")
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    from jittor.compat.torch.installers import compiler
    if namespace_owner(torch) is not jt or not import_backend_selected(jt):
        raise UnsupportedOnnxImport("Requires Jittor-owned Torch")
    if (metadata.version("vllm") not in ("0.29.0", "0.29.0+cpu")
            or getattr(sys.modules.get("vllm"), "__version__", None) != "0.29.0"
            or metadata.version("torchvision") != TORCHVISION_VERSION):
        raise UnsupportedOnnxImport("Unsupported vLLM/TorchVision version pair")
    implementation = None
    if hashlib.sha256(Path(compiler.__file__).read_bytes()).hexdigest() == IMPLEMENTED_COMPILER_SHA256:
        if getattr(jt, "__version__", None) != "2.0.2":
            raise UnsupportedOnnxImport("Unsupported Jittor ONNX provider version")
        from jittor.compat.torch import onnx as implementation
    return _provider_mode(torch.onnx, compiler, implementation)


def _provider_mode(public, compiler, implementation):
    """Recognize exact providers, never a presence or availability claim."""
    digest = hashlib.sha256(Path(compiler.__file__).read_bytes()).hexdigest()
    if digest == IMPLEMENTED_COMPILER_SHA256 and implementation is not None:
        if (hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest()
                == IMPLEMENTED_ONNX_SHA256
                and public.export is implementation.export
                and getattr(public, "register_custom_op_symbolic", None)
                is compiler._api_onnx_register_custom_op_symbolic):
            return "implemented"
        raise UnsupportedOnnxImport("Implemented ONNX provider identity/source changed")
    # The old provider deliberately lacks symbolic registration. Keep its
    # exact source/identity guard; unknown versions do not gain a bypass.
    if (digest == COMPAT_COMPILER_SHA256
            and public.export is compiler.onnx_export
            and not hasattr(public, "register_custom_op_symbolic")):
        return "unsupported"
    raise UnsupportedOnnxImport("Requires an exact reviewed ONNX provider")


def _check_original_sources(fullname, filename):
    """Validate original vision source before returning its untouched loader."""
    path = Path(filename)
    root = path.parent if fullname == ROOT_MODULE else path.parent.parent
    expected = (("__init__.py", PACKAGE_SHA256),
                ("_autograd_registrations.py", AUTOGRAD_SHA256),
                ("_meta_registrations.py", META_REGISTRATION_SHA256),
                ("ops/__init__.py", SOURCE_SHA256),
                ("ops/_register_onnx_ops.py", REGISTRATION_SHA256))
    for relative, digest in expected:
        source = root / relative
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise UnsupportedOnnxImport("TorchVision original registration source changed")
    if fullname == TARGET_MODULE:
        _check_sources(filename)


def _compile_source(source, filename, version):
    if version != TORCHVISION_VERSION or hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise UnsupportedOnnxImport("TorchVision ops version/source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    expected_import = ast.parse("from ._register_onnx_ops import _register_custom_op").body[0]
    expected_call = ast.parse("_register_custom_op()").body[0]
    imports = [n for n in tree.body if ast.dump(n) == ast.dump(expected_import)]
    calls = [n for n in tree.body if ast.dump(n) == ast.dump(expected_call)]
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "_register_custom_op"]
    if (len(imports) != 1 or len(calls) != 1 or len(uses) != 1
            or uses[0] is not calls[0].value.func):
        raise UnsupportedOnnxImport("TorchVision ONNX import/call consumer changed")
    if any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == "_register_custom_op"
           for n in tree.body):
        raise UnsupportedOnnxImport("TorchVision registration name already defined")
    # Preserve the actual provider; no-op registration is never installed.
    deferred = ast.parse("def _register_custom_op():\n from ._register_onnx_ops import _register_custom_op as register\n return register()").body[0]
    deferred = ast.copy_location(deferred, imports[0])
    import_torch = ast.copy_location(
        ast.Import(names=[ast.alias(name="torch", asname="_jittor_onnx_torch")]), imports[0])
    index = tree.body.index(imports[0])
    tree.body[index:index + 1] = [import_torch, deferred]
    # Native/supported providers keep registration at import. The fixed compat
    # provider is genuinely absent and export already raises NotImplementedError.
    guarded = ast.If(test=ast.parse(
        'callable(getattr(_jittor_onnx_torch.onnx, "register_custom_op_symbolic", None))', mode="eval").body,
        body=[copy.deepcopy(calls[0])], orelse=[])
    tree.body[tree.body.index(calls[0])] = ast.copy_location(guarded, calls[0])
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)



def _compile_root_source(source, filename, version):
    """Native vision registrations need the actual native extension provider."""
    if version != TORCHVISION_VERSION or hashlib.sha256(source).hexdigest() != PACKAGE_SHA256:
        raise UnsupportedOnnxImport("TorchVision root version/source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.level == 0 and n.module == "torchvision"
               and any(a.name == "_autograd_registrations" for a in n.names)]
    expected = ["_autograd_registrations", "_meta_registrations", "datasets",
                "io", "models", "ops", "transforms", "utils"]
    if (len(imports) != 1 or [a.name for a in imports[0].names] != expected
            or any(a.asname is not None for a in imports[0].names)
            or any(isinstance(n, ast.Name) and n.id in ("_autograd_registrations", "_meta_registrations")
                   for n in ast.walk(tree))):
        raise UnsupportedOnnxImport("TorchVision autograd import/consumer changed")
    provider = [n for n in tree.body if isinstance(n, ast.ImportFrom)
                and n.level == 1 and n.module is None
                and [(a.name, a.asname) for a in n.names] == [("extension", None)]]
    if len(provider) != 1 or tree.body.index(provider[0]) >= tree.body.index(imports[0]):
        raise UnsupportedOnnxImport("TorchVision extension initialization order changed")
    registration = ast.ImportFrom(module="torchvision",
                                  names=[ast.alias(name="_autograd_registrations"),
                                         ast.alias(name="_meta_registrations")], level=0)
    guarded = ast.If(test=ast.parse("extension._has_ops()", mode="eval").body,
                     body=[registration], orelse=[])
    original = imports[0]
    original.names = original.names[2:]
    tree.body.insert(tree.body.index(original), ast.copy_location(guarded, original))
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


class _NativeAutogradRegistration(importlib.abc.Loader):
    def __init__(self, delegate, filename):
        self.delegate, self.filename = delegate, filename

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        _require_integration()
        for name, digest in (("_autograd_registrations.py", AUTOGRAD_SHA256),
                             ("_meta_registrations.py", META_REGISTRATION_SHA256)):
            dependency = Path(self.filename).parent / name
            if hashlib.sha256(dependency.read_bytes()).hexdigest() != digest:
                raise UnsupportedOnnxImport("TorchVision native registration source changed")
        exec(_compile_root_source(self.delegate.get_data(self.filename), self.filename,
                                  TORCHVISION_VERSION), vars(module))

    def get_source(self, fullname):
        return self.delegate.get_source(fullname)

    def get_filename(self, fullname):
        return self.delegate.get_filename(fullname)


def _check_sources(filename):
    path = Path(filename)
    for source, expected in ((path.parent / "_register_onnx_ops.py", REGISTRATION_SHA256),
                             (path.parent.parent / "__init__.py", PACKAGE_SHA256)):
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise UnsupportedOnnxImport("TorchVision package/registration source SHA256 changed")
    parent = sys.modules.get("torchvision")
    if (parent is None or Path(parent.__file__).resolve()
            != (path.parent.parent / "__init__.py").resolve()):
        raise UnsupportedOnnxImport("TorchVision package source owner changed")


class _DeferredRegistration(importlib.abc.Loader):
    def __init__(self, delegate, filename):
        self.delegate, self.filename = delegate, filename

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        _require_integration()
        _check_sources(self.filename)
        exec(_compile_source(self.delegate.get_data(self.filename), self.filename,
                             TORCHVISION_VERSION), vars(module))

    def get_source(self, fullname):
        return self.delegate.get_source(fullname)

    def get_filename(self, fullname):
        return self.delegate.get_filename(fullname)


def find_spec(fullname, path=None, target=None):
    if fullname not in (TARGET_MODULE, ROOT_MODULE):
        return None
    mode = _require_integration()
    spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
    if (spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
            or not spec.origin or spec.submodule_search_locations is None):
        raise UnsupportedOnnxImport("Requires original TorchVision ops package source loader")
    if mode == "implemented":
        # Activation deploys this reviewed facade ahead of installed packages.
        # Resolve only this exact shadow to the actual distribution; arbitrary
        # user shadows remain subject to the original-source rejection below.
        if (fullname == ROOT_MODULE and
                hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
                == REVIEWED_VISION_FACADE_SHA256):
            distribution = metadata.distribution("torchvision")
            if distribution.version != TORCHVISION_VERSION:
                raise UnsupportedOnnxImport("Unsupported original TorchVision distribution version")
            original = Path(distribution.locate_file("torchvision/__init__.py")).resolve()
            original_spec = importlib.machinery.PathFinder.find_spec(
                fullname, [str(original.parent.parent)], target)
            if (original_spec is None
                    or not isinstance(original_spec.loader, importlib.machinery.SourceFileLoader)
                    or not original_spec.origin
                    or original_spec.submodule_search_locations is None
                    or Path(original_spec.origin).resolve() != original):
                raise UnsupportedOnnxImport("Requires original TorchVision distribution source loader")
            spec = original_spec
        _check_original_sources(fullname, spec.origin)
        return spec
    loader = _NativeAutogradRegistration if fullname == ROOT_MODULE else _DeferredRegistration
    spec.loader = loader(spec.loader, spec.origin)
    return spec
