"""Model-loader boundaries unavailable in eager Jittor execution."""

from functools import wraps
import hashlib
import inspect
from pathlib import Path
from types import CodeType

from jittor.compat.transaction import set_attr

from .buffers import _acl_active
from .version_contract import acl_variant_selected

_VOCAB_MODULE = "vllm.model_executor.layers.vocab_parallel_embedding"
_VOCAB_SOURCE_SHA256 = "9801f63a41b499b4e462ebca6ac8e48566d55b7dbe3f24f90fe144c22a6c6200"
_REPLICATED_LOADER_PATCH = "_jittor_acl_replicated_weight_loader"


def _verified_vocab_loader(module, layer):
    """Bind this adaptation to the reviewed vLLM source and live method."""
    original = layer.__dict__["weight_loader"]
    path = Path(inspect.getsourcefile(original)).resolve()
    if (module.__name__ != _VOCAB_MODULE
            or original.__module__ != module.__name__
            or original.__globals__ is not vars(module)
            or Path(module.__file__).resolve() != path):
        raise RuntimeError("ACL replicated weight loader source owner mismatch")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != _VOCAB_SOURCE_SHA256:
        raise RuntimeError("ACL replicated weight loader source SHA mismatch")
    code = compile(source, str(path), "exec", dont_inherit=True)
    cls = next(c for c in code.co_consts
               if isinstance(c, CodeType) and c.co_name == "VocabParallelEmbedding")
    expected = next(c for c in cls.co_consts
                    if isinstance(c, CodeType) and c.co_name == "weight_loader")
    if original.__code__ != expected:
        raise RuntimeError("ACL replicated weight loader live code mismatch")
    return original


def skip_layerwise_reload_metadata(module):
    """Skip meta-device reload bookkeeping; eager loading owns real tensors.

    vLLM's layerwise reloader captures every parameter through ``.to('meta')``.
    Jittor has no meta storage, and eager model loading never invokes the
    deferred reloader. Leaving the call as an explicit no-op avoids pretending
    that a meta tensor or zero-copy restoration exists.
    """

    if getattr(module, "_jittor_eager_reload_metadata", False):
        return False

    def record_metadata_for_reloading(model):
        del model
        return None

    set_attr(module, "record_metadata_for_reloading", record_metadata_for_reloading)
    set_attr(module, "_jittor_eager_reload_metadata", True)
    return True


def patch_acl_replicated_weight_loader(module):
    """Load ordinary replicated LM-head weights through physical ACL views.

    In grad mode ACL can materialize a logical slice. The stock ``.data``
    alias loses that slice's writeback record. Checkpoint copies already
    bypass autograd; creating these slices under no_grad instead uses the
    existing native shared-storage path, without changing the loader maths.
    General Tensor.data semantics remain a framework/compat responsibility.
    """
    import jittor as jt

    if not acl_variant_selected() or not _acl_active(jt):
        return False
    layer = module.VocabParallelEmbedding
    previous = vars(layer).get(_REPLICATED_LOADER_PATCH)
    if previous is not None:
        if layer.weight_loader is not previous:
            raise RuntimeError("ACL replicated weight loader replaced externally")
        return False
    original = _verified_vocab_loader(module, layer)

    @wraps(original)
    def weight_loader(self, param, loaded_weight):
        if (acl_variant_selected() and _acl_active(jt)
                and isinstance(self, module.ParallelLMHead)
                and self.disable_tp is True and self.tp_size == 1
                and type(self.quant_method) is module.UnquantizedEmbeddingMethod
                and param is self.weight
                and getattr(param, "output_dim", None) == 0
                and getattr(param, "packed_dim", None) is None):
            with module.torch.no_grad():
                return original(self, param, loaded_weight)
        return original(self, param, loaded_weight)

    set_attr(layer, "weight_loader", weight_loader)
    set_attr(layer, _REPLICATED_LOADER_PATCH, weight_loader)
    return True


PATCHES = {
    "vllm.model_executor.model_loader.utils": skip_layerwise_reload_metadata,
    _VOCAB_MODULE: patch_acl_replicated_weight_loader,
}
