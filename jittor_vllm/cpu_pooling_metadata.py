"""Sequence metadata for the genuine uncached Jina CPU attention provider."""
from functools import wraps
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys
from types import CodeType

from . import acl_jina

FLAG = "JITTOR_VLLM_CPU_POOLING_ENGINE"
TARGET = "vllm.v1.attention.backends.cpu_attn"
SOURCE_SHA256 = "76fb02a6bd725125565d84bf04f627cf16da5f7ff8f31f87c01ed6a1439398c7"
_MARKER = "_jittor_cpu_pooling_metadata"


def selected():
    return (os.environ.get(FLAG) == "1" and os.environ.get("JT_BACKEND") == "cpu"
            and acl_jina.selected())


def patch(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    acl_jina.frontend()
    path = Path(inspect.getfile(module)).resolve(strict=True)
    root = Path(metadata.distribution("vllm").locate_file("")).resolve(strict=True)
    if (module.__name__ != TARGET or sys.modules.get(TARGET) is not module
            or path != root / "vllm/v1/attention/backends/cpu_attn.py"
            or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256):
        raise RuntimeError("CPU pooling metadata source/module changed")
    original = module.CPUAttentionBackend.get_builder_cls
    top = compile(path.read_bytes(), str(path), "exec", dont_inherit=True, optimize=sys.flags.optimize)
    cls = next(x for x in top.co_consts if isinstance(x, CodeType) and x.co_name == "CPUAttentionBackend")
    expected = next(x for x in cls.co_consts if isinstance(x, CodeType) and x.co_name == "get_builder_cls")
    if original.__code__ != expected or original.__globals__ is not vars(module):
        raise RuntimeError("CPU pooling metadata callable changed")

    class CPUPoolingMetadataBuilder(module.AttentionMetadataBuilder):
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            _, torch = acl_jina.frontend()
            if (not selected() or type(kv_cache_spec) is not module.EncoderOnlyAttentionSpec
                    or device != torch.device("cpu") or not layer_names
                    or vllm_config.model_config.runner_type != "pooling"
                    or vllm_config.cache_config.enable_prefix_caching
                    or vllm_config.scheduler_config.enable_chunked_prefill):
                raise RuntimeError("CPU pooling metadata requires uncached full encoder requests")
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            common = common_attn_metadata
            if (not selected() or type(common) is not module.CommonAttentionMetadata
                    or common_prefix_len != 0 or fast_build or common.causal is not False
                    or common.encoder_seq_lens is not None or common.dcp_local_seq_lens is not None
                    or common.mm_req_doc_ranges is not None):
                raise ValueError("CPU pooling refuses prefix, causal, cross or draft metadata")
            _, torch = acl_jina.frontend(common.query_start_loc, common.seq_lens)
            starts, lengths = common.query_start_loc, common.seq_lens
            if (starts.ndim != 1 or lengths.ndim != 1
                    or starts.dtype not in (torch.int32, torch.int64)
                    or lengths.dtype not in (torch.int32, torch.int64)
                    or type(common.num_reqs) is not int or common.num_reqs < 1
                    or type(common.num_actual_tokens) is not int
                    or starts.shape[0] != common.num_reqs + 1
                    or lengths.shape[0] != common.num_reqs):
                raise ValueError("CPU pooling sequence metadata shape or dtype changed")
            boundaries, sizes = starts.tolist(), lengths.tolist()
            query_sizes = [b-a for a,b in zip(boundaries, boundaries[1:])]
            if (boundaries[0] != 0 or boundaries[-1] != common.num_actual_tokens
                    or any(n <= 0 for n in sizes) or query_sizes != sizes
                    or common.max_query_len != max(sizes) or common.max_seq_len < max(sizes)):
                raise ValueError("CPU pooling requires complete positive sequence boundaries")
            return module.CPUAttentionMetadata(
                num_actual_tokens=common.num_actual_tokens,
                max_query_len=common.max_query_len, query_start_loc=starts,
                max_seq_len=common.max_seq_len, seq_lens=lengths,
                block_table=common.block_table_tensor, slot_mapping=common.slot_mapping,
                scheduler_metadata=None, causal=False)

    @wraps(original)
    def get_builder_cls():
        return CPUPoolingMetadataBuilder if selected() else original()

    from jittor.compat.transaction import set_attr
    set_attr(module.CPUAttentionBackend, "get_builder_cls", staticmethod(get_builder_cls))
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET: patch}
