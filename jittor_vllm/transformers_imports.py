"""Defer unused distributed dependencies in vLLM's Transformers import chain.

This is not a functional-collectives implementation. The exact Transformers
5.22.1 source uses wait_tensor only in _WaitTensor.forward. Import it there so
vLLM's non-distributed test collection need not implement asynchronous waits.
Calling that consumer still imports and calls the real API, or raises its
original ImportError. No torch module, callable, or availability flag is changed.

Likewise, tensor_parallel's three _StridedShard consumers import the real type
only on the branches that use it. Plain/bias and early-return branches retain
their original behavior. This does not implement or substitute a placement.

Expert dispatch and DCP storage imports are also deferred to their actual
consumers. Communication, storage, availability checks and errors remain owned
by the real dependency; this loader supplies none of those capabilities.

Continuous-batching stream/graph return annotations are quoted in the exact
reviewed source. Their function bodies and real device-provider calls remain
unchanged; no stream, graph, or context-manager API is installed by this loader.

Only the existing owned vLLM finder selects this loader, after vLLM activation
and explicit ACL/CPU selection. Other Transformers versions/sources fail closed;
ordinary Transformers and CUDA imports retain their original loader.
"""

import ast
import copy
import hashlib
import importlib.abc
import importlib.machinery
from importlib import metadata
import sys

from .version_contract import (acl_variant_selected, cpu_variant_selected,
                               import_variant_selected, import_backend_selected,
                               supported_version_pair)

TARGET_MODULE = "transformers.distributed.parallel_utils"
TRANSFORMERS_VERSION = "5.22.1"
SOURCE_SHA256 = "855b13179c2fdb6f4262571615d8bb3029fee1bcf0db90637cba82f9f3738e2e"
TP_MODULE = "transformers.distributed.tensor_parallel"
TP_SOURCE_SHA256 = "5c4aa39079d3a61ad3e5d60c8d3515585d8328cb5489c065ca826f218bf57c4c"
EP_MODULE = "transformers.distributed.expert_parallel"
EP_SOURCE_SHA256 = "c2d24a2c5a269e2d6ef4e1ec3576003b4b2a7b84524d051b9bfca19e9ae27750"
CHECKPOINT_MODULE = "transformers.distributed.checkpoint"
CHECKPOINT_SOURCE_SHA256 = "3600d157f61e1ffd31043a60af68ec0d3bc70401b0e7852ab179764bb248da31"
CB_UTILS_MODULE = "transformers.generation.continuous_batching.utils"
CB_UTILS_SOURCE_SHA256 = "de179ac7299b73e14601d53fc41e96408878f3dced571c7f5d6dd87e62bb8f01"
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


def _compile_tensor_parallel_source(source, filename, version):
    if version != TRANSFORMERS_VERSION:
        raise UnsupportedDistributedImport("Distributed import requires Transformers 5.22.1")
    if hashlib.sha256(source).hexdigest() != TP_SOURCE_SHA256:
        raise UnsupportedDistributedImport("Transformers tensor_parallel source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    guard = ast.dump(ast.parse("is_torch_distributed_available()", mode="eval").body)
    imports = [(block, node) for block in tree.body if isinstance(block, ast.If)
               and ast.dump(block.test) == guard for node in block.body
               if isinstance(node, ast.ImportFrom) and node.level == 0
               and node.module == "torch.distributed.tensor.placement_types"]
    if (len(imports) != 1 or len(imports[0][1].names) != 1
            or imports[0][1].names[0].name != "_StridedShard"
            or imports[0][1].names[0].asname is not None):
        raise UnsupportedDistributedImport("Transformers strided import shape changed")
    expected_uses = {
        ("PackedColwiseParallel", "shard_param"),
        ("PackedColwiseParallel", "transform_output_post_forward"),
        ("PackedRowwiseParallel", "shard_param"),
    }
    consumers = {}
    all_uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
                and node.id == "_StridedShard"]
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for method in cls.body:
            if isinstance(method, ast.FunctionDef) and (cls.name, method.name) in expected_uses:
                uses = [n for n in ast.walk(method) if isinstance(n, ast.Name) and n.id == "_StridedShard"]
                if (cls.name, method.name) in consumers or len(uses) != 1 or not isinstance(uses[0].ctx, ast.Load):
                    raise UnsupportedDistributedImport("Transformers strided consumer shape changed")
                consumers[cls.name, method.name] = method
    if set(consumers) != expected_uses or len(all_uses) != 3:
        raise UnsupportedDistributedImport("Transformers strided import has unexpected consumers")

    block, original = imports[0]

    def moved(location):
        return ast.copy_location(copy.deepcopy(original), location)

    def statement(code):
        return ast.parse(code).body[0]

    # Preserve both the meta=None early return and the plain 1-D Shard branch.
    method = consumers["PackedColwiseParallel", "shard_param"]
    expected = statement("if meta.ndim == 1:\n placement = Shard(shard_dim)\nelse:\n placement = _StridedShard(dim=shard_dim, split_factor=self.split_factor)")
    branches = [n for n in method.body if ast.dump(n) == ast.dump(expected)]
    if len(branches) != 1:
        raise UnsupportedDistributedImport("Transformers packed column branch changed")
    branches[0].orelse.insert(0, moved(branches[0].orelse[0]))

    # The original output=None/use_local_output early return stays ahead of import.
    method = consumers["PackedColwiseParallel", "transform_output_post_forward"]
    expected = statement("return DTensor.from_local(output, mesh, (_StridedShard(dim=-1, split_factor=self.split_factor),), run_check=False)")
    if not method.body or ast.dump(method.body[-1]) != ast.dump(expected):
        raise UnsupportedDistributedImport("Transformers packed output branch changed")
    method.body.insert(len(method.body) - 1, moved(method.body[-1]))

    # Desugar this exact conditional assignment; evaluate its condition once,
    # preserving the ordinary Replicate branch without resolving _StridedShard.
    method = consumers["PackedRowwiseParallel", "shard_param"]
    expected = statement("placement = Replicate() if meta.ndim == 1 else _StridedShard(dim=-1, split_factor=self.split_factor)")
    assignments = [n for n in method.body if ast.dump(n) == ast.dump(expected)]
    if len(assignments) != 1:
        raise UnsupportedDistributedImport("Transformers packed row branch changed")
    assignment = assignments[0]
    plain = ast.copy_location(ast.Assign(targets=copy.deepcopy(assignment.targets),
                                         value=assignment.value.body), assignment)
    strided = ast.copy_location(ast.Assign(targets=copy.deepcopy(assignment.targets),
                                           value=assignment.value.orelse), assignment)
    branch = ast.copy_location(ast.If(test=assignment.value.test, body=[plain],
                                     orelse=[moved(assignment), strided]), assignment)
    method.body[method.body.index(assignment)] = branch
    block.body.remove(original)
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


def _require_integration():
    from . import bootstrap
    if not bootstrap._installed or not import_variant_selected():
        raise UnsupportedDistributedImport("Requires active vLLM integration and explicit ACL selection")
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt or not import_backend_selected(jt):
        raise UnsupportedDistributedImport("Requires Jittor-owned torch namespace")
    try:
        vllm_distribution = metadata.version("vllm")
        transformers_distribution = metadata.version("transformers")
    except metadata.PackageNotFoundError as error:
        raise UnsupportedDistributedImport("Installed dependency metadata is required") from error
    if not supported_version_pair(vllm_distribution,
                                  getattr(sys.modules.get("vllm"), "__version__", None),
                                  acl_mode=acl_variant_selected(),
                                  cpu_mode=cpu_variant_selected()):
        raise UnsupportedDistributedImport("Unsupported exact vLLM module/distribution pair")
    if (transformers_distribution != TRANSFORMERS_VERSION
            or getattr(sys.modules.get("transformers"), "__version__", None) != TRANSFORMERS_VERSION):
        raise UnsupportedDistributedImport("Unsupported exact Transformers module/distribution pair")


def _guarded_tree(source, filename, version, digest):
    if version != TRANSFORMERS_VERSION:
        raise UnsupportedDistributedImport("Distributed import requires Transformers 5.22.1")
    if hashlib.sha256(source).hexdigest() != digest:
        raise UnsupportedDistributedImport("Transformers distributed dependency source SHA256 changed")
    return ast.parse(source, filename=filename)


def _consumer(tree, path):
    scope = tree
    for name in path:
        matches = [node for node in scope.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                   and node.name == name]
        if len(matches) != 1:
            raise UnsupportedDistributedImport("Transformers distributed consumer shape changed")
        scope = matches[0]
    if not isinstance(scope, ast.FunctionDef):
        raise UnsupportedDistributedImport("Transformers distributed consumer must be a function")
    return scope


def _check_consumers(tree, name, paths):
    all_uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == name]
    functions = [_consumer(tree, path) for path in paths]
    expected = []
    for function in functions:
        uses = [node for node in ast.walk(function) if isinstance(node, ast.Name) and node.id == name]
        if len(uses) != 1 or not isinstance(uses[0].ctx, ast.Load):
            raise UnsupportedDistributedImport("Transformers distributed consumer use changed")
        expected.extend(uses)
    if set(all_uses) != set(expected):
        raise UnsupportedDistributedImport("Transformers distributed import has unexpected consumers")
    return functions


def _compile_expert_parallel_source(source, filename, version):
    tree = _guarded_tree(source, filename, version, EP_SOURCE_SHA256)
    expected = ast.parse("from torch.distributed._functional_collectives import all_to_all_single_autograd").body[0]
    guard = ast.dump(ast.parse("is_torch_distributed_available()", mode="eval").body)
    imports = [(block, node) for block in tree.body if isinstance(block, ast.If)
               and ast.dump(block.test) == guard for node in block.body
               if isinstance(node, ast.ImportFrom) and ast.dump(node) == ast.dump(expected)]
    if len(imports) != 1:
        raise UnsupportedDistributedImport("Transformers all-to-all import shape changed")
    consumers = _check_consumers(tree, "all_to_all_single_autograd", [
        ("EpDispatchExpertsParallel", "_dispatch_tokens"),
        ("EpDispatchExpertsParallel", "_combine_tokens"),
    ])
    block, original = imports[0]
    for function in consumers:
        index = 1 if ast.get_docstring(function, clean=False) is not None else 0
        function.body.insert(index, ast.copy_location(copy.deepcopy(original), function.body[index]))
    block.body.remove(original)
    if not block.body:
        raise UnsupportedDistributedImport("Transformers expert guard unexpectedly empty")
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


def _compile_checkpoint_source(source, filename, version):
    tree = _guarded_tree(source, filename, version, CHECKPOINT_SOURCE_SHA256)
    expected = ast.parse(
        "if _check_distributed_checkpointing_available():\n"
        " from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader, HuggingFaceStorageWriter\n"
        " from torch.distributed.tensor import Shard\n"
        " from torch.distributed.tensor.placement_types import _StridedShard").body[0]
    blocks = [node for node in tree.body if ast.dump(node) == ast.dump(expected)]
    if len(blocks) != 1:
        raise UnsupportedDistributedImport("Transformers checkpoint import guard changed")
    block = blocks[0]
    storage_import, shard_import, strided_import = block.body
    readers = _check_consumers(tree, "HuggingFaceStorageReader", [
        ("consolidate_distributed_checkpoint",), ("_load_model_checkpoint_distributed",)])
    writers = _check_consumers(tree, "HuggingFaceStorageWriter", [("_save_model_checkpoint_distributed",)])
    for function in readers + writers:
        index = 1 if ast.get_docstring(function, clean=False) is not None else 0
        availability = function.body[index]
        test = "not _check_distributed_checkpointing_available()"
        if function.name == "consolidate_distributed_checkpoint":
            test += ' or not is_torch_greater_or_equal("2.9")'
        if (not isinstance(availability, ast.If)
                or ast.dump(availability.test) != ast.dump(ast.parse(test, mode="eval").body)
                or availability.orelse or len(availability.body) != 1
                or not isinstance(availability.body[0], ast.Raise)):
            raise UnsupportedDistributedImport("Transformers checkpoint availability guard changed")
        function.body.insert(index + 1, ast.copy_location(copy.deepcopy(storage_import), availability))

    path = ("_redistribute_state_dict", "redistribute")
    redistribute = _check_consumers(tree, "_StridedShard", [path])[0]
    _check_consumers(tree, "Shard", [path])
    branch = ast.parse("if reference is not None:\n placements = reference.placements\nelse:\n placements = tuple(Shard(p.dim) if isinstance(p, _StridedShard) else p for p in value.placements)").body[0]
    matches = [node for node in redistribute.body if ast.dump(node) == ast.dump(branch)]
    if len(matches) != 1:
        raise UnsupportedDistributedImport("Transformers checkpoint placement branch changed")
    target = matches[0].orelse
    target[:0] = [ast.copy_location(copy.deepcopy(node), target[0]) for node in (shard_import, strided_import)]
    # This exact block contained only the moved imports. The real availability
    # predicates remain unchanged at each feature entry, ahead of the imports.
    tree.body.remove(block)
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


def _compile_continuous_batching_utils_source(source, filename, version):
    tree = _guarded_tree(source, filename, version, CB_UTILS_SOURCE_SHA256)
    # Only these two return annotations need deferred evaluation. Do not enable
    # future annotations module-wide or change any argument, default, or body.
    expected = {
        "stream_context": ast.parse(
            "def stream_context(stream: torch.cuda.Stream | None) -> torch.cuda.StreamContext:"
            "\n pass").body[0],
        "accelerator_graph_capture_context": ast.parse(
            "def accelerator_graph_capture_context("
            "graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream | None, pool: int"
            ") -> torch.cuda.graph:\n pass").body[0],
    }
    for name, shape in expected.items():
        function = _consumer(tree, (name,))
        if (ast.dump(function.args) != ast.dump(shape.args)
                or function.decorator_list
                or function.returns is None
                or ast.dump(function.returns) != ast.dump(shape.returns)):
            raise UnsupportedDistributedImport("Transformers stream/graph annotation shape changed")
        uses = [node for node in ast.walk(tree)
                if isinstance(node, ast.Attribute)
                and ast.dump(node) == ast.dump(shape.returns)]
        if len(uses) != 1 or uses[0] is not function.returns:
            raise UnsupportedDistributedImport("Transformers stream/graph annotation has unexpected consumers")
        function.returns = ast.copy_location(
            ast.Constant(value=ast.unparse(shape.returns)), function.returns)
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


class _LazyWaitImport(importlib.abc.Loader):
    def __init__(self, delegate, filename, fullname=TARGET_MODULE):
        self.delegate = delegate
        self.filename = filename
        self.fullname = fullname

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        _require_integration()
        source = self.delegate.get_data(self.filename)
        compiler = {TP_MODULE: _compile_tensor_parallel_source,
                    EP_MODULE: _compile_expert_parallel_source,
                    CHECKPOINT_MODULE: _compile_checkpoint_source,
                    CB_UTILS_MODULE: _compile_continuous_batching_utils_source}.get(self.fullname, _compile_source)
        exec(compiler(source, self.filename, TRANSFORMERS_VERSION), vars(module))

    def get_source(self, fullname):
        return self.delegate.get_source(fullname)

    def get_filename(self, fullname):
        return self.delegate.get_filename(fullname)


def find_spec(fullname, path=None, target=None):
    if fullname not in (TARGET_MODULE, TP_MODULE, EP_MODULE, CHECKPOINT_MODULE, CB_UTILS_MODULE):
        return None
    _require_integration()
    spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
    if (spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
            or not spec.origin or spec.submodule_search_locations is not None):
        raise UnsupportedDistributedImport("Transformers import requires its original Python source loader")
    spec.loader = _LazyWaitImport(spec.loader, spec.origin, fullname)
    return spec
