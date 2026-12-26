"""Source-pinned private import adaptations for vLLM 0.29 eager execution.

The eager engine imports the helper module even when FlashInfer is not selected.
Only its hash function needs compilation.caching (and therefore GraphPickler).
Move that one import to the original consumer, without implementing a substitute
compiler or changing the hash computation. Calling the consumer still requires
the real dependency and propagates its failure.

The logits NaN counter imports libdevice through a private Inductor re-export.
Torch 2.13's triton_compat imports that object from triton.language.extra; use
the same public import directly, leaving both the Triton kernel and its caller
unchanged. This does not provide an Inductor module or a replacement libdevice.
The restricted ACL old-Runner entry keeps the original libdevice import and
defers the sparse-MLA helper's V2 dependency into its original V2-only branches.
Its unselected V2 metrics module is then not imported merely to define warmup.
The explicitly opted-in CPU V1 profile reuses those same source-pinned V2
deferrals; CPUWorker retains its own original CPU model warmup implementation.

The unavailable CuMem allocator is imported by ordinary Worker shutdown. Defer
only its pool-context return annotation so that an unsupported MemPool type is
not looked up during that import. This one __annotations__ value becomes a
string; evaluating it still requires the real optional allocator types. No
allocation function body or other annotation is changed.

The Qwen GDN input layout helper is decorated with a PyTorch-only fullgraph
assertion at import time. The experimental Jittor engine runs the original
tensor operations directly with Jittor's JIT, including the non-interleaved
Qwen3.5 split and reshape. Only that pinned method loses its decorator.

These loaders are selected by the existing owned bootstrap finder. Successful
imports have normal Python module lifetime; removing that finder affects future
imports and does not reload an already running vLLM engine. Import machinery
removes a newly loaded module if execution fails. No extra runtime hook, module
registry, or teardown worker is installed here.
"""

import ast
import copy
import hashlib
import importlib.abc
import importlib.util
import importlib.machinery
import os
import sys

try:
    from importlib import metadata
except ImportError:  # Python 3.7 package import support; vLLM itself needs newer Python.
    import importlib_metadata as metadata


from .version_contract import (acl_variant_selected, cpu_variant_selected,
                               supported_version_pair)

TARGET_MODULE = "vllm.model_executor.warmup.flashinfer_autotune_cache"
LOGITS_MODULE = "vllm.v1.worker.gpu.metrics.logits"
GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
CUMEM_MODULE = "vllm.device_allocator.cumem"
SPARSE_WARMUP_MODULE = "vllm.model_executor.warmup.flashinfer_sparse_mla_warmup"
SPARSE_WARMUP_SOURCE_SHA256 = "b95e6865be25c2cad3c8d7e5a7c1c88f1cdcb72ff9e7e81dfe7a618ab56faa7b"
GPU_WORKER_MODULE = "vllm.v1.worker.gpu_worker"
GPU_WORKER_SOURCE_SHA256 = "b0f39124f31ead3d2d20f1c6ac8696393c0ed6fed585ba8d31a4f7673e390407"
UPSTREAM_VERSION = "0.29.0"
UPSTREAM_COMMIT = "98dff2a81d747d1dba01a47f939f48c3526d4206"
SOURCE_SHA256 = "fcdaf1135e3d9e2be619f423c80c3288397470e85823fc6315b36598ad3297b7"
LOGITS_SOURCE_SHA256 = "ea058d7510a077a55f8ac7e4c3d596508346244e908cb372865d7159f62edc89"
GDN_SOURCE_SHA256 = "cb819264c1e791177d866f484ca0579a7d57141926705a1f75dd4a79de4d0125"
CUMEM_SOURCE_SHA256 = "97bfcc8d344d2b99b421ab61ddb2bc34c4a05a6a196e86e9765106eaa13094d4"
OPT_IN = "JITTOR_VLLM_EXPERIMENTAL_ENGINE"
_IMPORT_MODULE = "vllm.compilation.caching"
_IMPORTED_NAME = "aot_compile_hash_factors"
_CONSUMER = "flashinfer_autotune_cache_hash"


class UnsupportedOptionalImport(ImportError):
    """The private source or version differs from the reviewed adaptation."""


def _compile_source(source, filename, version):
    if version != UPSTREAM_VERSION:
        raise UnsupportedOptionalImport("FlashInfer lazy import requires vLLM 0.29.0")
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise UnsupportedOptionalImport("FlashInfer cache helper source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.level == 0 and node.module == _IMPORT_MODULE]
    consumers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == _CONSUMER]
    if (len(imports) != 1 or len(consumers) != 1
            or len(imports[0].names) != 1
            or imports[0].names[0].name != _IMPORTED_NAME
            or imports[0].names[0].asname is not None):
        raise UnsupportedOptionalImport("FlashInfer cache helper import/consumer shape changed")
    original_import, consumer = imports[0], consumers[0]
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
            and node.id == _IMPORTED_NAME]
    consumer_uses = [node for node in ast.walk(consumer) if isinstance(node, ast.Name)
                     and node.id == _IMPORTED_NAME]
    if len(uses) != 1 or uses != consumer_uses or not isinstance(uses[0].ctx, ast.Load):
        raise UnsupportedOptionalImport("FlashInfer compilation import has unexpected consumers")
    first = 1 if (consumer.body and isinstance(consumer.body[0], ast.Expr)
                  and isinstance(consumer.body[0].value, (ast.Str, ast.Constant))
                  and isinstance(getattr(consumer.body[0].value, "value",
                                         getattr(consumer.body[0].value, "s", None)), str)) else 0
    moved = ast.copy_location(copy.deepcopy(original_import), consumer.body[first])
    tree.body.remove(original_import)
    consumer.body.insert(first, moved)
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec")


def _compile_logits_source(source, filename, version, *, preserve_import=False):
    if version != UPSTREAM_VERSION:
        raise UnsupportedOptionalImport("Logits libdevice import requires vLLM 0.29.0")
    if hashlib.sha256(source).hexdigest() != LOGITS_SOURCE_SHA256:
        raise UnsupportedOptionalImport("Logits helper source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.level == 0 and node.module == "torch._inductor.runtime.triton_helpers"]
    if (len(imports) != 1 or len(imports[0].names) != 1
            or imports[0].names[0].name != "libdevice"
            or imports[0].names[0].asname is not None):
        raise UnsupportedOptionalImport("Logits libdevice import shape changed")
    # The original functions and their source locations remain unchanged.
    # On backends without a working triton package (e.g. Ascend ACL), keep the
    # torch._inductor.runtime.triton_helpers import only when jittor.compat has
    # already installed it into sys.modules.
    try:
        has_triton_extra = importlib.util.find_spec("triton.language.extra") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        has_triton_extra = False
    if not preserve_import and (has_triton_extra or "torch._inductor.runtime.triton_helpers" not in sys.modules):
        imports[0].module = "triton.language.extra"
    return compile(tree, filename, "exec")


def _compile_sparse_warmup_source(source, filename, version):
    """Resolve the real V2 warmup only inside the three original V2 branches."""
    if version != UPSTREAM_VERSION:
        raise UnsupportedOptionalImport("Sparse warmup requires vLLM 0.29.0")
    if hashlib.sha256(source).hexdigest() != SPARSE_WARMUP_SOURCE_SHA256:
        raise UnsupportedOptionalImport("Sparse warmup source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    imported = "run_mixed_prefill_decode_warmup"
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == "vllm.v1.worker.gpu.warmup" and node.level == 0]
    if (len(imports) != 1 or len(imports[0].names) != 1
            or imports[0].names[0].name != imported or imports[0].names[0].asname is not None):
        raise UnsupportedOptionalImport("Sparse warmup import shape changed")
    condition = ast.dump(ast.parse(
        "_uses_v2_model_runner(runner) and runner.max_num_reqs >= 2", mode="eval").body)
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                and ast.dump(node.test) == condition]
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == imported]
    calls = [node for branch in branches for stmt in branch.body for node in ast.walk(stmt)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == imported]
    if (len(branches) != 3 or len(uses) != 3 or len(calls) != 3
            or {id(node) for node in uses} != {id(call.func) for call in calls}):
        raise UnsupportedOptionalImport("Sparse warmup V2 consumers changed")
    tree.body.remove(imports[0])
    for branch in branches:
        branch.body.insert(0, ast.copy_location(copy.deepcopy(imports[0]), branch.body[0]))
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


def _compile_cumem_source(source, filename, version):
    if version != UPSTREAM_VERSION:
        raise UnsupportedOptionalImport("CuMem annotation adaptation requires vLLM 0.29.0")
    if hashlib.sha256(source).hexdigest() != CUMEM_SOURCE_SHA256:
        raise UnsupportedOptionalImport("CuMem helper source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "use_memory_pool_with_allocator"]
    expected = ast.parse(
        "Iterator[tuple[torch.cuda.memory.MemPool, "
        "torch.cuda.memory.CUDAPluggableAllocator]]", mode="eval").body
    if (len(functions) != 1 or functions[0].returns is None
            or ast.dump(functions[0].returns) != ast.dump(expected)):
        raise UnsupportedOptionalImport("CuMem pool return annotation shape changed")
    annotation = functions[0].returns
    functions[0].returns = ast.copy_location(
        ast.Constant(value=ast.unparse(annotation)), annotation)
    return compile(tree, filename, "exec", dont_inherit=True)


def _compile_gdn_source(source, filename, version):
    if version != UPSTREAM_VERSION:
        raise UnsupportedOptionalImport("Qwen GDN adaptation requires vLLM 0.29.0")
    if hashlib.sha256(source).hexdigest() != GDN_SOURCE_SHA256:
        raise UnsupportedOptionalImport("Qwen GDN source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    methods = [method for owner in tree.body if isinstance(owner, ast.ClassDef)
               and owner.name == "QwenGatedDeltaNetAttention"
               for method in owner.body if isinstance(method, ast.FunctionDef)
               and method.name == "prepare_gdn_attention_core_inputs"]
    expected = ast.parse("torch.compile(fullgraph=True)", mode="eval").body
    if (len(methods) != 1 or len(methods[0].decorator_list) != 1
            or ast.dump(methods[0].decorator_list[0]) != ast.dump(expected)):
        raise UnsupportedOptionalImport("Qwen GDN input helper decorator changed")
    methods[0].decorator_list.clear()
    return compile(tree, filename, "exec", dont_inherit=True)


def _compile_gpu_worker_source(source, filename, version):
    """Keep V2 kernel warmup's dependency inside its original V2 branch."""
    if version != UPSTREAM_VERSION:
        raise UnsupportedOptionalImport("GPU Worker deferral requires vLLM 0.29.0")
    if hashlib.sha256(source).hexdigest() != GPU_WORKER_SOURCE_SHA256:
        raise UnsupportedOptionalImport("GPU Worker source SHA256 changed")
    tree = ast.parse(source, filename=filename)
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == "gpu.warmup" and node.level == 1]
    workers = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker"]
    methods = [node for worker in workers for node in worker.body
               if isinstance(node, ast.FunctionDef) and node.name == "compile_or_warm_up_model"]
    if (len(imports) != 1 or len(imports[0].names) != 1
            or imports[0].names[0].name != "warmup_kernels"
            or imports[0].names[0].asname is not None or len(methods) != 1):
        raise UnsupportedOptionalImport("GPU Worker import/consumer shape changed")
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "warmup_kernels"]
    branches = [node for node in ast.walk(methods[0]) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "self.use_v2_model_runner"
                and any(id(use) == id(child) for use in uses for stmt in node.body
                        for child in ast.walk(stmt))]
    if len(uses) != 1 or len(branches) != 1 or not isinstance(uses[0].ctx, ast.Load):
        raise UnsupportedOptionalImport("GPU Worker V2 consumers changed")
    tree.body.remove(imports[0])
    branches[0].body.insert(0, ast.copy_location(copy.deepcopy(imports[0]), branches[0].body[0]))
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


class _LazyCompilationImport(importlib.abc.Loader):
    def __init__(self, delegate, filename, fullname=TARGET_MODULE):
        self.delegate = delegate
        self.filename = filename
        self.fullname = fullname

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        upstream = sys.modules.get("vllm")
        version = getattr(upstream, "__version__", None)
        try:
            distribution_version = metadata.version("vllm")
        except metadata.PackageNotFoundError as error:
            raise UnsupportedOptionalImport("vLLM distribution metadata is required") from error
        from .cpu_wheel import requested, verified_cpu_wheel
        if requested():
            valid = version == UPSTREAM_VERSION and verified_cpu_wheel(distribution_version)
        else:
            valid = supported_version_pair(distribution_version, version,
                                           acl_mode=acl_variant_selected(),
                                           cpu_mode=_cpu_v1_selected())
        if not valid:
            raise UnsupportedOptionalImport("Unsupported exact vLLM module/distribution pair")
        source = self.delegate.get_data(self.filename)
        if self.fullname == LOGITS_MODULE and _acl_greedy_selected():
            code = _compile_logits_source(source, self.filename, version, preserve_import=True)
        else:
            compiler = {GDN_MODULE: _compile_gdn_source,
                        LOGITS_MODULE: _compile_logits_source,
                        SPARSE_WARMUP_MODULE: _compile_sparse_warmup_source,
                        GPU_WORKER_MODULE: _compile_gpu_worker_source,
                        CUMEM_MODULE: _compile_cumem_source}.get(self.fullname, _compile_source)
            code = compiler(source, self.filename, version)
        exec(code, vars(module))

    def get_source(self, fullname):
        # Preserve the original on-disk provenance for inspect/debuggers.
        return self.delegate.get_source(fullname)

    def get_filename(self, fullname):
        return self.delegate.get_filename(fullname)


def _acl_greedy_selected():
    return (acl_variant_selected()
            and os.environ.get("JITTOR_VLLM_ACL_GREEDY_ENGINE") == "1")


def _cpu_v1_selected():
    return (os.environ.get(OPT_IN) == "1"
            and cpu_variant_selected()
            and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "0")


def find_spec(fullname, path=None, target=None):
    """Guard exact sources; only the engine-specific adaptations need opt-in."""
    if fullname == GDN_MODULE and os.environ.get(OPT_IN) != "1":
        return None
    acl_greedy = _acl_greedy_selected()
    if fullname in (SPARSE_WARMUP_MODULE, GPU_WORKER_MODULE):
        if not (acl_greedy or _cpu_v1_selected()):
            return None
    elif fullname != CUMEM_MODULE and (
            fullname not in (TARGET_MODULE, LOGITS_MODULE, GDN_MODULE)
            or not (os.environ.get(OPT_IN) == "1" or acl_greedy)):
        return None
    spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
    if (spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
            or not spec.origin or spec.submodule_search_locations is not None):
        raise UnsupportedOptionalImport("vLLM import adaptation requires its original Python source loader")
    spec.loader = _LazyCompilationImport(spec.loader, spec.origin, fullname)
    return spec
