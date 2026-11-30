"""Defer the real audio extension until the fixed vLLM path decodes audio.

No torchaudio module, availability flag or function is supplied here. The real
backend import and its original ABI error remain at the actual consumer.
"""
import ast
import copy
import hashlib
import importlib.abc
import importlib.machinery
from importlib import metadata
import os
import sys

from jittor_vllm.version_contract import import_variant_selected, import_backend_selected

TARGET_MODULE = "transformers.audio_utils"
TRANSFORMERS_VERSION = "5.22.1"
SOURCE_SHA256 = "eaf95e79c399cadaaa951b5984803bf1931c08e78ee112cbe5f7750306d474d4"


class UnsupportedAudioImport(ImportError):
    """The integration or source differs from the reviewed import boundary."""


def selected():
    return import_variant_selected()


def _require_integration():
    from . import bootstrap
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    if not bootstrap._installed or not selected() or namespace_owner(torch) is not jt or not import_backend_selected(jt):
        raise UnsupportedAudioImport("Requires active owned vLLM integration and explicit ACL")
    if (metadata.version("vllm") not in ("0.29.0", "0.29.0+cpu")
            or getattr(sys.modules.get("vllm"), "__version__", None) != "0.29.0"
            or metadata.version("transformers") != TRANSFORMERS_VERSION
            or getattr(sys.modules.get("transformers"), "__version__", None) != TRANSFORMERS_VERSION):
        raise UnsupportedAudioImport("Unsupported exact vLLM/Transformers module/distribution pair")


def _compile_source(source, filename, version):
    if version != TRANSFORMERS_VERSION or hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise UnsupportedAudioImport("Transformers audio source version/SHA256 changed")
    tree = ast.parse(source, filename=filename)
    expected = ast.parse("if is_torchaudio_available():\n import torchaudio").body[0]
    blocks = [n for n in tree.body if ast.dump(n) == ast.dump(expected)]
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_audio"]
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "torchaudio"]
    if len(blocks) != 1 or len(functions) != 1 or len(uses) != 2:
        raise UnsupportedAudioImport("Transformers audio import/consumer shape changed")
    function = functions[0]
    test = ast.parse('resolved_backend == "torchaudio"', mode="eval").body
    branches = [n for n in function.body if isinstance(n, ast.If) and ast.dump(n.test) == ast.dump(test)]
    if len(branches) != 1 or branches[0].orelse or not branches[0].body:
        raise UnsupportedAudioImport("Transformers audio backend branch changed")
    branch = branches[0]
    required = ast.parse('requires_backends(load_audio, ["torchaudio"])').body[0]
    branch_uses = [n for n in ast.walk(branch) if isinstance(n, ast.Name) and n.id == "torchaudio"]
    expressions = [ast.dump(n) for n in ast.walk(branch) if isinstance(n, ast.Attribute)
                   and isinstance(n.value, ast.Name) and n.value.id == "torchaudio"]
    if (ast.dump(branch.body[0]) != ast.dump(required) or branch_uses != uses
            or sorted(expressions) != sorted(ast.dump(ast.parse(x, mode="eval").body)
                                             for x in ("torchaudio.load", "torchaudio.functional"))):
        raise UnsupportedAudioImport("Transformers audio availability/call shape changed")
    # Preserve availability rejection, all source resolution, decode and resample
    # code. Import the genuine installed provider only in its original branch.
    branch.body.insert(1, ast.copy_location(copy.deepcopy(blocks[0].body[0]), branch.body[1]))
    tree.body.remove(blocks[0])
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


class _DeferredAudio(importlib.abc.Loader):
    def __init__(self, delegate, filename):
        self.delegate, self.filename = delegate, filename

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        _require_integration()
        exec(_compile_source(self.delegate.get_data(self.filename), self.filename,
                             TRANSFORMERS_VERSION), vars(module))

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
        raise UnsupportedAudioImport("Requires the original audio Python source loader")
    spec.loader = _DeferredAudio(spec.loader, spec.origin)
    return spec
