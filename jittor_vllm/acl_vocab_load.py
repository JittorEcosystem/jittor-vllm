"""Load an unquantized vLLM vocabulary through its complete owning weight.

ACL basic slices materialize storage. A detached ``slice.data`` alias does
not retain the logical parent writeback, so upstream's partial data copies
can leave the embedding untouched. Assemble vLLM's shard and zero padding,
then copy once into the existing Parameter; tied LM heads retain its identity.
This does not change general Tensor/view semantics.
"""
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
import sys
from types import CodeType, FunctionType

from jittor.compat.transaction import set_attr
from .acl_greedy import FLAG
from .version_contract import acl_variant_selected

TARGET_MODULE = 'vllm.model_executor.layers.vocab_parallel_embedding'
SOURCE_SHA256 = '9801f63a41b499b4e462ebca6ac8e48566d55b7dbe3f24f90fe144c22a6c6200'
_MARKER = '_jittor_acl_complete_vocab_weight_loader'


def selected():
    if not acl_variant_selected():
        return False
    from . import trace_acl_engine
    if os.environ.get(trace_acl_engine.FLAG) == '1':
        # Trace requires GREEDY_ENGINE=0. Reuse its complete host admission,
        # including mutual exclusions, rather than enabling the V1 profile.
        trace_acl_engine.require_environment()
        return True
    return os.environ.get(FLAG) == '1'


def verify_original(module, original):
    path = Path(inspect.getfile(module)).resolve(strict=True)
    source = path.read_bytes()
    if (module.__name__ != TARGET_MODULE or sys.modules.get(TARGET_MODULE) is not module
            or hashlib.sha256(source).hexdigest() != SOURCE_SHA256):
        raise RuntimeError('ACL vocabulary loader source changed')
    compiled = compile(source, str(path), 'exec', dont_inherit=True,
                       optimize=sys.flags.optimize)
    cls = next(c for c in compiled.co_consts
               if isinstance(c, CodeType) and c.co_name == 'VocabParallelEmbedding')
    code = next(c for c in cls.co_consts
                if isinstance(c, CodeType) and c.co_name == 'weight_loader')
    if (not isinstance(original, FunctionType) or original.__code__ != code
            or original.__globals__ is not vars(module) or original.__closure__ is not None
            or original.__defaults__ is not None or original.__kwdefaults__ is not None):
        raise RuntimeError('ACL vocabulary loader callable changed')


def eligible(module, layer, param):
    """Only the pinned plain, single-rank, row-sharded vocabulary layout."""
    return (type(layer) in (module.VocabParallelEmbedding, module.ParallelLMHead)
            and type(layer.quant_method) is module.UnquantizedEmbeddingMethod
            and layer.tp_size == 1 and layer.tp_rank == 0
            and param is layer.weight and getattr(param, 'output_dim', None) == 0
            and getattr(param, 'packed_dim', None) is None
            and tuple(param.shape) == (layer.num_embeddings_per_partition, layer.embedding_dim))


def copy_complete_weight(layer, param, loaded_weight):
    """Preserve the upstream valid-row and padding semantics using public ops."""
    import torch
    assert loaded_weight.ndim == 2
    assert loaded_weight.shape[0] == layer.org_vocab_size
    assert loaded_weight.shape[1] == layer.embedding_dim
    start = layer.shard_indices.org_vocab_start_index
    count = layer.shard_indices.org_vocab_end_index - start
    shard = loaded_weight.narrow(0, start, count).to(device=param.device, dtype=param.dtype)
    padding = param.shape[0] - count
    assert padding >= 0
    if padding:
        zeros = torch.zeros((padding, param.shape[1]), dtype=param.dtype, device=param.device)
        shard = torch.cat((shard, zeros), dim=0)
    assert tuple(shard.shape) == tuple(param.shape)
    param.copy_(shard)


def patch_vocab_weight_loader(module):
    if not selected() or getattr(module.VocabParallelEmbedding, _MARKER, False):
        return False
    cls = module.VocabParallelEmbedding
    original = cls.weight_loader
    verify_original(module, original)

    @wraps(original)
    def weight_loader(self, param, loaded_weight):
        if not selected() or not eligible(module, self, param):
            return original(self, param, loaded_weight)
        import jittor as jt
        import torch
        from jittor.compat.torch import namespace_owner
        if namespace_owner(torch) is not jt or vars(cls).get('weight_loader') is not weight_loader:
            raise RuntimeError('ACL vocabulary loader frontend/transaction owner changed')
        return copy_complete_weight(self, param, loaded_weight)

    set_attr(cls, 'weight_loader', weight_loader)
    set_attr(cls, _MARKER, True)
    return True


PATCHES = {TARGET_MODULE: patch_vocab_weight_loader}
