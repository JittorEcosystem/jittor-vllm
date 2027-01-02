"""Source-pinned private import adaptations for vLLM 0.29 eager execution.

The eager engine imports the helper module even when FlashInfer is not selected.
Only its hash function needs compilation.caching (and therefore GraphPickler).
Move that one import to the original consumer, without implementing a substitute
compiler or changing the hash computation. Calling the consumer still requires
the real dependency and propagates its failure.

The logits NaN counter imports libdevice through a private Inductor re-export.
Torch 2.13's triton_compat imports that object from triton.language.extra; use
the same public import directly, leaving both the Triton kernel and its caller
unchanged. On Ascend ACL without triton.language.extra, reuse vLLM's own public
vllm.triton_utils.tldevice (the placeholder path used by sibling GPU worker
modules when HAS_TRITON is False). This does not provide an Inductor module or
a replacement libdevice.

The unavailable CuMem allocator is imported by ordinary Worker shutdown. Defer
only its pool-context return annotation so that an unsupported MemPool type is
not looked up during that import. This one __annotations__ value becomes a
string; evaluating it still requires the real optional allocator types. No
allocation function body or other annotation is changed.

The Qwen GDN input layout helper is decorated with a PyTorch-only fullgraph
assertion at import time. The experimental Jittor engine runs the original
tensor operations directly with Jittor's JIT, including the non-interleaved
Qwen3.5 split and reshape. Only that pinned method loses its decorator.

The hidden-state extraction speculator imports ``set_model_tag`` from
``vllm.compilation.backends`` solely to tag its draft model during
``load_draft_model``. When running eagerly (``CompilationMode.NONE``) without
adaptive verification, neither compilation nor adaptive attention selection
reads ``model_tag``; move that import into ``load_draft_model`` and bypass it
only in that eager non-adaptive case. Compiled or adaptive-verification modes
still import the real ``vllm.compilation.backends`` and propagate any missing
compiler dependency.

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

from importlib import metadata


TARGET_MODULE = "vllm.model_executor.warmup.flashinfer_autotune_cache"
LOGITS_MODULE = "vllm.v1.worker.gpu.metrics.logits"
GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
CUMEM_MODULE = "vllm.device_allocator.cumem"
EXTRACT_HIDDEN_STATES_MODULE = "vllm.v1.worker.gpu.spec_decode.extract_hidden_states"
UPSTREAM_VERSION = "0.29.0"
UPSTREAM_COMMIT = "98dff2a81d747d1dba01a47f939f48c3526d4206"
SOURCE_SHA256 = "fcdaf1135e3d9e2be619f423c80c3288397470e85823fc6315b36598ad3297b7"
LOGITS_SOURCE_SHA256 = "ea058d7510a077a55f8ac7e4c3d596508346244e908cb372865d7159f62edc89"
GDN_SOURCE_SHA256 = "cb819264c1e791177d866f484ca0579a7d57141926705a1f75dd4a79de4d0125"
CUMEM_SOURCE_SHA256 = "97bfcc8d344d2b99b421ab61ddb2bc34c4a05a6a196e86e9765106eaa13094d4"
EXTRACT_HIDDEN_STATES_SOURCE_SHA256 = (
    "93c4233be7b2d2290b33902ea9b3bb5274c11701830851d03967a22144536e2d"
)
OPT_IN = "JITTOR_VLLM_EXPERIMENTAL_ENGINE"
_IMPORT_MODULE = "vllm.compilation.caching"
_IMPORTED_NAME = "aot_compile_hash_factors"
_CONSUMER = "flashinfer_autotune_cache_hash"


class UnsupportedOptionalImport(ImportError):
    """The private source or version differs from the reviewed adaptation."""


def _parse_verified_source(source, filename, version, expected_sha256,
                           version_msg, sha_msg):
    if version != UPSTREAM_VERSION:
        raise UnsupportedOptionalImport(version_msg)
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise UnsupportedOptionalImport(sha_msg)
    return ast.parse(source, filename=filename)


def _compile_source(source, filename, version):
    tree = _parse_verified_source(
        source, filename, version, SOURCE_SHA256,
        "FlashInfer lazy import requires vLLM 0.29.0",
        "FlashInfer cache helper source SHA256 changed",
    )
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


def _acl_backend_active():
    jt = sys.modules.get("jittor")
    if jt is None:
        return False
    from .buffers import _acl_active
    return _acl_active(jt)


def _compile_logits_source(source, filename, version):
    tree = _parse_verified_source(
        source, filename, version, LOGITS_SOURCE_SHA256,
        "Logits libdevice import requires vLLM 0.29.0",
        "Logits helper source SHA256 changed",
    )
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.level == 0 and node.module == "torch._inductor.runtime.triton_helpers"]
    if (len(imports) != 1 or len(imports[0].names) != 1
            or imports[0].names[0].name != "libdevice"
            or imports[0].names[0].asname is not None):
        raise UnsupportedOptionalImport("Logits libdevice import shape changed")
    # The original functions and their source locations remain unchanged.
    # On Ascend ACL without triton.language.extra, reuse vLLM's own public
    # vllm.triton_utils.tldevice (the placeholder path used by sibling
    # vllm.v1.worker.gpu modules when HAS_TRITON is False). On all other
    # backends or whenever triton.language.extra is available, import the
    # public triton.language.extra.libdevice directly.
    try:
        has_triton_extra = importlib.util.find_spec("triton.language.extra") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        has_triton_extra = False
    if not has_triton_extra and _acl_backend_active():
        imports[0].module = "vllm.triton_utils"
        imports[0].names[0].name = "tldevice"
        imports[0].names[0].asname = "libdevice"
    else:
        imports[0].module = "triton.language.extra"
    return compile(tree, filename, "exec")


def _compile_cumem_source(source, filename, version):
    tree = _parse_verified_source(
        source, filename, version, CUMEM_SOURCE_SHA256,
        "CuMem annotation adaptation requires vLLM 0.29.0",
        "CuMem helper source SHA256 changed",
    )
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
    tree = _parse_verified_source(
        source, filename, version, GDN_SOURCE_SHA256,
        "Qwen GDN adaptation requires vLLM 0.29.0",
        "Qwen GDN source SHA256 changed",
    )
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


def _compile_extract_hidden_states_source(source, filename, version):
    tree = _parse_verified_source(
        source, filename, version, EXTRACT_HIDDEN_STATES_SOURCE_SHA256,
        "ExtractHiddenStates lazy model_tag import requires vLLM 0.29.0",
        "ExtractHiddenStates source SHA256 changed",
    )
    imports = [
        node for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 0
        and node.module == "vllm.compilation.backends"
    ]
    methods = [
        method for owner in tree.body
        if isinstance(owner, ast.ClassDef)
        and owner.name == "ExtractHiddenStatesSpeculator"
        for method in owner.body
        if isinstance(method, ast.FunctionDef)
        and method.name == "load_draft_model"
    ]
    if (len(imports) != 1 or len(methods) != 1
            or len(imports[0].names) != 1
            or imports[0].names[0].name != "set_model_tag"
            or imports[0].names[0].asname is not None):
        raise UnsupportedOptionalImport(
            "ExtractHiddenStates model_tag import/consumer shape changed"
        )
    original_import, consumer = imports[0], methods[0]
    uses = [node for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id == "set_model_tag"]
    consumer_uses = [node for node in ast.walk(consumer)
                     if isinstance(node, ast.Name) and node.id == "set_model_tag"]
    if len(uses) != 1 or uses != consumer_uses or not isinstance(uses[0].ctx, ast.Load):
        raise UnsupportedOptionalImport(
            "ExtractHiddenStates model_tag import has unexpected consumers"
        )
    expected_ctx = ast.parse('set_model_tag("extract_hidden_states")', mode="eval").body
    with_indices = [
        idx for idx, stmt in enumerate(consumer.body)
        if isinstance(stmt, ast.With) and len(stmt.items) == 1
        and stmt.items[0].optional_vars is None
        and ast.dump(stmt.items[0].context_expr) == ast.dump(expected_ctx)
    ]
    if len(with_indices) != 1:
        raise UnsupportedOptionalImport(
            "ExtractHiddenStates load_draft_model with-block shape changed"
        )
    with_idx = with_indices[0]
    with_stmt = consumer.body[with_idx]
    tree.body.remove(original_import)
    guard_import = ast.parse(
        "from vllm.config.compilation import CompilationMode", mode="exec"
    ).body[0]
    guard_test = ast.parse(
        "self.vllm_config.compilation_config.mode == CompilationMode.NONE "
        "and not self.vllm_config.speculative_config.enable_adaptive_verification",
        mode="eval",
    ).body
    branch = ast.If(
        test=guard_test,
        body=copy.deepcopy(with_stmt.body),
        orelse=[copy.deepcopy(original_import), with_stmt],
    )
    consumer.body[with_idx:with_idx + 1] = [guard_import, branch]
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
        from .cpu_wheel import verified_cpu_wheel
        if version != UPSTREAM_VERSION or (
                distribution_version != UPSTREAM_VERSION and not verified_cpu_wheel(distribution_version)):
            raise UnsupportedOptionalImport("vLLM module/distribution must both report 0.29.0")
        source = self.delegate.get_data(self.filename)
        compiler = {GDN_MODULE: _compile_gdn_source,
                    LOGITS_MODULE: _compile_logits_source,
                    CUMEM_MODULE: _compile_cumem_source,
                    EXTRACT_HIDDEN_STATES_MODULE: _compile_extract_hidden_states_source}.get(
                        self.fullname, _compile_source)
        code = compiler(source, self.filename, version)
        exec(code, vars(module))

    def get_source(self, fullname):
        # Preserve the original on-disk provenance for inspect/debuggers.
        return self.delegate.get_source(fullname)

    def get_filename(self, fullname):
        return self.delegate.get_filename(fullname)


def find_spec(fullname, path=None, target=None):
    """Guard exact sources; only the engine-specific adaptations need opt-in."""
    if fullname != CUMEM_MODULE and (
            fullname not in (TARGET_MODULE, LOGITS_MODULE, GDN_MODULE,
                             EXTRACT_HIDDEN_STATES_MODULE)
            or (os.environ.get(OPT_IN) != "1"
                and not (fullname == LOGITS_MODULE and _acl_backend_active()))):
        return None
    spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
    if (spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
            or not spec.origin or spec.submodule_search_locations is not None):
        raise UnsupportedOptionalImport("vLLM import adaptation requires its original Python source loader")
    spec.loader = _LazyCompilationImport(spec.loader, spec.origin, fullname)
    return spec
