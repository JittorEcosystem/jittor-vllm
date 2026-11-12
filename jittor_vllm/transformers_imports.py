"""Defer one unused distributed dependency in vLLM's Transformers import chain.

This is not a functional-collectives implementation. The exact Transformers
5.22.1 source uses wait_tensor only in _WaitTensor.forward. Import it there so
vLLM's non-distributed test collection need not implement asynchronous waits.
Calling that consumer still imports and calls the real API, or raises its
original ImportError. No torch module, callable, or availability flag is changed.

Only the existing owned vLLM finder selects this loader, after vLLM activation
and explicit ACL selection. Other Transformers versions/sources fail closed;
ordinary Transformers and CUDA imports retain their original loader.
"""

import ast
import copy
import hashlib
import importlib.abc
import importlib.machinery
from importlib import metadata
import sys

from .version_contract import acl_variant_selected, supported_version_pair

TARGET_MODULE = "transformers.distributed.parallel_utils"
TRANSFORMERS_VERSION = "5.22.1"
SOURCE_SHA256 = "855b13179c2fdb6f4262571615d8bb3029fee1bcf0db90637cba82f9f3738e2e"
_FUNCTIONAL_MODULE = "torch.distributed._functional_collectives"


class UnsupportedDistributedImport(ImportError):
    """The active integration or dependency differs from the reviewed source."""


def _compile_source(source, filename, version):
    if version != TRANSFORMERS_VERSION:
        raise UnsupportedDistributedImport("Distributed import requires Transformers 5.22.1")
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise UnsupportedDistributedImport("Transformers parallel_utils source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    guard = ast.dump(ast.parse("is_torch_distributed_available()", mode="eval").body)
    guarded = [node for node in tree.body if isinstance(node, ast.If)
               and ast.dump(node.test) == guard]
    imports = [(block, node) for block in guarded for node in block.body
               if isinstance(node, ast.ImportFrom) and node.level == 0
               and node.module == _FUNCTIONAL_MODULE]
    classes = [node for block in guarded for node in block.body
               if isinstance(node, ast.ClassDef) and node.name == "_WaitTensor"]
    if (len(imports) != 1 or len(classes) != 1
            or len(imports[0][1].names) != 1
            or imports[0][1].names[0].name != "wait_tensor"
            or imports[0][1].names[0].asname is not None):
        raise UnsupportedDistributedImport("Transformers wait import/class shape changed")
    consumers = [node for node in classes[0].body
                 if isinstance(node, ast.FunctionDef) and node.name == "forward"]
    expected = ast.parse("@staticmethod\ndef forward(ctx, x):\n    return wait_tensor(x)").body[0]
    if len(consumers) != 1 or ast.dump(consumers[0]) != ast.dump(expected):
        raise UnsupportedDistributedImport("Transformers wait consumer shape changed")
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
            and node.id == "wait_tensor"]
    if len(uses) != 1 or not isinstance(uses[0].ctx, ast.Load):
        raise UnsupportedDistributedImport("Transformers wait import has unexpected consumers")
    block, original = imports[0]
    block.body.remove(original)
    consumers[0].body.insert(0, ast.copy_location(copy.deepcopy(original), consumers[0].body[0]))
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


def _require_integration():
    from . import bootstrap
    if not bootstrap._installed or not acl_variant_selected():
        raise UnsupportedDistributedImport("Requires active vLLM integration and explicit ACL selection")
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt:
        raise UnsupportedDistributedImport("Requires Jittor-owned torch namespace")
    try:
        vllm_distribution = metadata.version("vllm")
        transformers_distribution = metadata.version("transformers")
    except metadata.PackageNotFoundError as error:
        raise UnsupportedDistributedImport("Installed dependency metadata is required") from error
    if not supported_version_pair(vllm_distribution,
                                  getattr(sys.modules.get("vllm"), "__version__", None),
                                  acl_mode=True):
        raise UnsupportedDistributedImport("Unsupported exact vLLM module/distribution pair")
    if (transformers_distribution != TRANSFORMERS_VERSION
            or getattr(sys.modules.get("transformers"), "__version__", None) != TRANSFORMERS_VERSION):
        raise UnsupportedDistributedImport("Unsupported exact Transformers module/distribution pair")


class _LazyWaitImport(importlib.abc.Loader):
    def __init__(self, delegate, filename):
        self.delegate = delegate
        self.filename = filename

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        _require_integration()
        source = self.delegate.get_data(self.filename)
        exec(_compile_source(source, self.filename, TRANSFORMERS_VERSION), vars(module))

    def get_source(self, fullname):
        return self.delegate.get_source(fullname)

    def get_filename(self, fullname):
        return self.delegate.get_filename(fullname)


def find_spec(fullname, path=None, target=None):
    if fullname != TARGET_MODULE:
        return None
    _require_integration()
    spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
    if (spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
            or not spec.origin or spec.submodule_search_locations is not None):
        raise UnsupportedDistributedImport("Transformers import requires its original Python source loader")
    spec.loader = _LazyWaitImport(spec.loader, spec.origin)
    return spec
