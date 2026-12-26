"""Make a vLLM source checkout run on this backend through the torch shim.

vLLM expects two things from its environment that a source checkout on this
backend cannot provide: a compiled C extension (``vllm._C`` and friends) and
the ``torch.ops._C`` namespace that extension registers. Both are answered
here -- the modules as empty stand-ins, the operators from Jittor's own public
primitives in :mod:`.custom_ops`. :mod:`.flash_attn` does the same for the
flash-attention wheel the attention backend expects to import.

:mod:`.layers` and the attention patch in :mod:`.flash_attn` are a
different kind of work: vLLM's own layers, pointed at Jittor's fused
primitives instead of kernels this backend does not have. :mod:`.backend`
completes that substitution by declaring the paged cache layout those
primitives read.

Nothing runs unless vLLM is actually imported, and then it runs *before* vLLM
does. That timing is the whole difficulty: vLLM reaches for the compiled
extension from inside its own package body, so anything that waits for a module
to finish executing is already too late. A finder is consulted before the body
runs, so this arms itself from the first import of anything under ``vllm``.

This independently installed adapter uses the public Jittor primitives and
compatibility hook contracts. Its entry point arms the pre-import finder and
registers post-import layer callbacks without importing vLLM.
"""

import importlib.abc
import importlib.machinery
import os
from importlib import metadata
import sys
import types

from jittor.compat.module_patcher import register_module_patch
from jittor.compat.transaction import TransactionConflict, owned_runtime_hook, active_transaction, set_attr
from .optional_imports import UPSTREAM_VERSION
from . import acl_platform_patches as acl_platform
from . import async_output
from . import step_trim
from .version_contract import (acl_variant_selected, cpu_variant_selected,
                               import_variant_selected, supported_distribution)


# The compiled bundles vLLM tries to import. Being importable-but-empty is what
# tells vLLM its kernels are present, which is the question that leads it to
# ask which ones this build supports -- see the capability probes.
_EXTENSION_MODULES = (
    "vllm._C",
    "vllm._moe_C",
    "vllm._vllm_fa2_C",
    "vllm._vllm_fa3_C",
    "vllm._C_stable_libtorch",
)

_installed = False
_cpu_wheel = None


def _require_supported_version():
    """Reject unknown upstreams before publishing any replacement extensions."""
    try:
        version = metadata.version("vllm")
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "The Jittor adapter requires installed vllm==%s metadata" % UPSTREAM_VERSION
        ) from error
    from .cpu_wheel import cpu_wheel_identity, requested

    wheel = cpu_wheel_identity(version)
    if cpu_variant_selected() and not requested():
        import jittor as jt
        import torch
        from jittor.compat.torch import namespace_owner
        if (jt.compiler.build_config.backend != "cpu"
                or namespace_owner(torch) is not jt):
            raise RuntimeError("CPU import profile requires the real owned CPU frontend")
    # A requested CPU wheel always needs its archive and complete source proof.
    if wheel is None and (requested() or not supported_distribution(
            version, acl_mode=acl_variant_selected())):
        raise RuntimeError(
            "The Jittor adapter requires vllm==%s; found %s" % (UPSTREAM_VERSION, version)
        )
    if _installed and wheel != _cpu_wheel:
        raise RuntimeError("The active vLLM distribution changed after installation")
    return wheel


@owned_runtime_hook("vllm.activation")
def install():
    """Answer vLLM's compiled-extension surface. Idempotent; safe to re-call."""

    global _installed
    cpu = _require_supported_version()
    if _installed:
        return False
    import torch
    if cpu is not None:
        probes = ("_is_avx512_supported", "_is_avx512_bf16_supported")
        frontend = getattr(torch, "cpu", None)
        if not all(callable(getattr(frontend, name, None)) for name in probes):
            raise RuntimeError(
                "The CPU wheel requires the Jittor CPU ISA probes. "
                "Install the private profile from tools/materialize_cpu_recipe.py."
            )

    from . import aten_ops, cache_ops, cuda_utils_ops, custom_ops, flash_attn, moe_ops

    # vLLM decides what it may use from `torch.__version__`, and needs the
    # torch API level there rather than Jittor's own version.
    #
    # This used to be `torch.__version__ = api_version`. `torch` IS jittor, so
    # that statement rewrote the framework's version number for every user in
    # the process -- an adapter restricted to public APIs silently changing
    # what `jittor.__version__` says. Ask the compatibility layer to report the
    # API level instead: the decision, and its reversal, belong to the layer
    # that owns both numbers. Adapters must not assign to torch/jittor
    # attributes at all; tests/structure/test_vllm_compat_structure.py enforces
    # that.
    report = getattr(torch, "compat_report_torch_api_version", None)
    if report is not None:
        report(True)

    if "torch.fx._graph_pickler" not in sys.modules:
        gp_mod = types.ModuleType("torch.fx._graph_pickler")
        class GraphPickler:
            @classmethod
            def dumps(cls, *a, **k): return b""
            @classmethod
            def loads(cls, *a, **k): return None
        class Options:
            def __init__(self, *a, **k): pass
        gp_mod.GraphPickler = GraphPickler
        gp_mod.Options = Options
        active_transaction().replace_module(sys.modules, "torch.fx._graph_pickler", gp_mod)
    for name in _EXTENSION_MODULES:
        if name not in sys.modules:
            active_transaction().replace_module(sys.modules, name, types.ModuleType(name))
    custom_ops.register(torch)
    cache_ops.register(torch)
    moe_ops.register(torch)
    cuda_utils_ops.register(torch)
    aten_ops.register(torch)
    flash_attn.install()
    if cpu is not None:
        set_attr(sys.modules[__name__], "_cpu_wheel", cpu)
    set_attr(sys.modules[__name__], "_installed", True)
    return True


class _AlreadyPublished(importlib.abc.Loader):
    """Hand back a module :func:`install` has just put in the module table."""

    def create_module(self, spec):
        return sys.modules[spec.name]

    def exec_module(self, module):
        pass


class _ArmOnFirstImport(importlib.abc.MetaPathFinder):
    """Install vLLM compatibility the first time anything under ``vllm`` loads.

    Returning ``None`` hands the import back to the normal finders, which is
    what should happen for vLLM's own modules. The one exception is a name
    :func:`install` has just published -- the machinery has already looked past
    the module table for this import and would not look again.
    """

    def find_spec(self, fullname, path=None, target=None):
        if (fullname in ("transformers.distributed.parallel_utils",
                         "transformers.distributed.tensor_parallel",
                         "transformers.distributed.expert_parallel",
                         "transformers.distributed.checkpoint",
                         "transformers.generation.continuous_batching.utils")
                and _installed and import_variant_selected()):
            # vLLM's optional distributed dependency, after owned activation.
            # No global torch API or ordinary Transformers/CUDA import changes.
            from .transformers_imports import find_spec as distributed_import_spec
            return distributed_import_spec(fullname, path, target)
        if fullname != "vllm" and not fullname.startswith("vllm."):
            return None
        if fullname == "vllm" or not _installed or _cpu_wheel is None:
            install()
        else:
            _cpu_wheel.check_import(fullname, path)
        if _cpu_wheel is not None and fullname in ("vllm._C_AVX2", "vllm._C_AVX512"):
            raise ModuleNotFoundError("Native PyTorch extension is not available", name=fullname)
        if fullname == "vllm.cumem_allocator":
            # The native pluggable allocator owns PyTorch CUDA callbacks and
            # cannot manage Jittor allocations. Upstream cumem.py handles a
            # missing extension by reporting cumem_available=False; an empty
            # module instead raises ImportError and breaks ordinary shutdown.
            # Refuse native-wheel fallback as well as advertising no support.
            raise ModuleNotFoundError(
                "vllm.cumem_allocator is unavailable with the Jittor backend",
                name=fullname,
            )
        if fullname in sys.modules:
            return importlib.machinery.ModuleSpec(fullname, _AlreadyPublished())
        from .optional_imports import find_spec as optional_import_spec
        spec = optional_import_spec(fullname, path, target)
        if spec is not None:
            return spec
        return None


def arm(transaction=None, *, register_callback=None):
    """Arm vLLM compatibility. Nothing runs until vLLM is actually imported.

    Two mechanisms, because the work happens at two different moments. The
    compiled-extension surface has to exist *before* vLLM's package body runs,
    which a finder can do. The layer patches need vLLM's classes to exist, so
    they run *after* the module defining them executes -- what the module
    patcher is for.

    Idempotent, and reports the state it establishes rather than whether this
    particular call did the work -- callers record it in a status report that
    has to read the same every time it is taken.
    """

    if _installed:
        _require_supported_version()

    from . import (backend, layers, flash_attn, triton_attn, model_loader,
                   buffers, runner_policy, structured_output, prompt_embeds,
                   multimodal, time_embedding, head_dtype, bert_tokens, dspark_markov, pooling_wire, pooling_fp8_wire,
                   pooling_serialization, pooling_output, whisper_inputs, encoder_lengths, lora_replace, lora_pdl, moe_relu2, prefix_platform,
                   int8_kv_readers, dsv4_topk_launch, qkv_rmsnorm_launch, kda_metadata_launch, qwen35,
                   acl_model_memory, acl_single_rank,
                   acl_pooling, acl_pooling_meta, acl_vocab_load, acl_async, acl_service_entry, acl_api_server, acl_v1_grammar, acl_pooling_serialization, acl_pooling_fp8_wire, acl_jina, msgpack_tensor, cpu_linear, cpu_pooling_metadata, async_shutdown)
    registrar = register_module_patch if register_callback is None else register_callback
    acl_memory = acl_model_memory.PATCHES if acl_variant_selected() else {}
    acl_singleton = acl_single_rank.PATCHES if acl_single_rank._selected() else {}
    acl_pooler = acl_pooling.PATCHES if acl_pooling._selected() else {}
    acl_meta = acl_pooling_meta.PATCHES if acl_pooling_meta.acl_pooling_engine.selected() else {}
    acl_service = acl_service_entry.PATCHES if acl_async.selected() else {}
    v1_grammar = acl_v1_grammar.PATCHES if acl_v1_grammar.selected() else {}
    original_api_server = acl_api_server.PATCHES if acl_api_server.selected() else {}
    pooling_formats = acl_pooling_serialization.PATCHES if acl_pooling_serialization.selected() else {}
    pooling_fp8 = (acl_pooling_fp8_wire.PATCHES if acl_pooling_fp8_wire.selected()
                   else pooling_fp8_wire.PATCHES)
    jina_encoder = acl_jina.PATCHES if acl_jina.selected() else {}
    tensor_wire = msgpack_tensor.PATCHES if msgpack_tensor.selected() else {}
    cpu_gemm = cpu_linear.PATCHES if cpu_linear.selected() else {}
    cpu_pooling = cpu_pooling_metadata.PATCHES if cpu_pooling_metadata.selected() else {}
    http_shutdown = async_shutdown.PATCHES if async_shutdown.selected() else {}

    # vLLM's Triton kernels are bounds-correct by construction, but Jittor's
    # Triton bridge bounces every small operand through a guarded allocation
    # (a copy, a 256 KiB slack memset and a pool lookup per operand) on every
    # launch. In a serving loop that costs more than the launches themselves:
    # measured on Qwen3-0.6B decode, disabling it takes batch-1 from 6.25 to
    # 5.86 ms/step and batch-8 from 15.07 to 12.89 ms/step, ids unchanged.
    # On by default here, opt back in with JITTOR_VLLM_TRITON_GUARD=1.
    if os.environ.get("JITTOR_VLLM_TRITON_GUARD", "0") != "1":
        os.environ["JITTOR_TRITON_GUARD_ENABLE"] = "0"

    if not any(isinstance(finder, _ArmOnFirstImport) for finder in sys.meta_path):
        finder = _ArmOnFirstImport()
        index = 0
        sys.meta_path.insert(index, finder)
        if transaction is not None:
            def restore_finder(f=finder, i=index):
                # Owner-aware, like the permissive and module-patch finders.
                # This used to be ``remove(f) if f in sys.meta_path else None``:
                # when another actor had already dropped or replaced the entry,
                # rollback reported success and left whatever they installed in
                # place, so the one failure mode the ledger exists to surface --
                # a concurrent external replacement -- was the one it hid.
                if i >= len(sys.meta_path) or sys.meta_path[i] is not f:
                    raise TransactionConflict(
                        "vLLM arming finder moved or replaced externally"
                    )
                sys.meta_path.pop(i)
            transaction.record_undo(restore_finder)
    for patches in (runner_policy.PATCHES, backend.PATCHES, layers.PATCHES,
                    flash_attn.PATCHES, triton_attn.PATCHES,
                    model_loader.PATCHES, pooling_output.PATCHES, buffers.PATCHES,
                    structured_output.PATCHES, prompt_embeds.PATCHES,
                    multimodal.PATCHES, time_embedding.PATCHES, head_dtype.PATCHES, bert_tokens.PATCHES,
                    dspark_markov.PATCHES,
                    pooling_wire.PATCHES, pooling_serialization.PATCHES, pooling_fp8,
                    whisper_inputs.PATCHES, encoder_lengths.PATCHES,
                    lora_replace.PATCHES, lora_pdl.PATCHES, moe_relu2.PATCHES,
                    step_trim.PATCHES, prefix_platform.PATCHES, int8_kv_readers.PATCHES,
                    dsv4_topk_launch.PATCHES, qkv_rmsnorm_launch.PATCHES, kda_metadata_launch.PATCHES,
                    qwen35.PATCHES, async_output.PATCHES, acl_platform.PATCHES,
                    acl_memory, acl_singleton,
                    acl_pooler, acl_meta, acl_vocab_load.PATCHES, acl_service,
                    original_api_server, pooling_formats, jina_encoder, tensor_wire,
                    cpu_gemm, cpu_pooling, http_shutdown, v1_grammar):
        for path, patch in patches.items():
            registrar(path, patch)
    return True

