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
from importlib import metadata
import sys
import types

from jittor.compat.module_patcher import register_module_patch
from jittor.compat.transaction import TransactionConflict, owned_runtime_hook, active_transaction, set_attr
from .optional_imports import UPSTREAM_VERSION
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


def _require_supported_version():
    """Reject unknown upstreams before publishing any replacement extensions."""
    try:
        version = metadata.version("vllm")
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "The Jittor adapter requires installed vllm==%s metadata" % UPSTREAM_VERSION
        ) from error
    if cpu_variant_selected():
        import jittor as jt
        import torch
        from jittor.compat.torch import namespace_owner
        if (jt.compiler.build_config.backend != "cpu"
                or namespace_owner(torch) is not jt):
            raise RuntimeError("CPU import profile requires the real owned CPU frontend")
    if not supported_distribution(version, acl_mode=acl_variant_selected(),
                                  cpu_mode=cpu_variant_selected()):
        raise RuntimeError(
            "The Jittor adapter requires vllm==%s; found %s" % (UPSTREAM_VERSION, version)
        )


@owned_runtime_hook("vllm.activation")
def install():
    """Answer vLLM's compiled-extension surface. Idempotent; safe to re-call."""

    global _installed
    _require_supported_version()
    if _installed:
        return False
    import torch
    from . import aten_ops, custom_ops, flash_attn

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

    for name in _EXTENSION_MODULES:
        if name not in sys.modules:
            active_transaction().replace_module(sys.modules, name, types.ModuleType(name))
    custom_ops.register(torch)
    aten_ops.register(torch)
    flash_attn.install()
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
        install()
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

    from . import (backend, layers, flash_attn, triton_attn, model_loader,
                   buffers, runner_policy, acl_model_memory, acl_single_rank,
                   acl_pooling, acl_pooling_meta, acl_vocab_load, acl_async, acl_service_entry, acl_api_server, acl_v1_grammar, pooling_serialization, pooling_fp8_wire, acl_jina, msgpack_tensor, cpu_linear, cpu_pooling_metadata, async_shutdown)
    registrar = register_module_patch if register_callback is None else register_callback
    cuda_attention = {} if acl_variant_selected() else triton_attn.PATCHES
    acl_memory = acl_model_memory.PATCHES if acl_variant_selected() else {}
    acl_singleton = acl_single_rank.PATCHES if acl_single_rank._selected() else {}
    acl_pooler = acl_pooling.PATCHES if acl_pooling._selected() else {}
    acl_meta = acl_pooling_meta.PATCHES if acl_pooling_meta.acl_pooling_engine.selected() else {}
    acl_service = acl_service_entry.PATCHES if acl_async.selected() else {}
    v1_grammar = acl_v1_grammar.PATCHES if acl_v1_grammar.selected() else {}
    original_api_server = acl_api_server.PATCHES if acl_api_server.selected() else {}
    pooling_formats = pooling_serialization.PATCHES if pooling_serialization.selected() else {}
    pooling_fp8 = pooling_fp8_wire.PATCHES if pooling_fp8_wire.selected() else {}
    jina_encoder = acl_jina.PATCHES if acl_jina.selected() else {}
    tensor_wire = msgpack_tensor.PATCHES if msgpack_tensor.selected() else {}
    cpu_gemm = cpu_linear.PATCHES if cpu_linear.selected() else {}
    cpu_pooling = cpu_pooling_metadata.PATCHES if cpu_pooling_metadata.selected() else {}
    http_shutdown = async_shutdown.PATCHES if async_shutdown.selected() else {}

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
                    flash_attn.PATCHES, cuda_attention,
                    model_loader.PATCHES, buffers.PATCHES, acl_memory, acl_singleton,
                    acl_pooler, acl_meta, acl_vocab_load.PATCHES, acl_service, original_api_server, pooling_formats, pooling_fp8, jina_encoder, tensor_wire, cpu_gemm, cpu_pooling, http_shutdown, v1_grammar):
        for path, patch in patches.items():
            registrar(path, patch)
    return True
