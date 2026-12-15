"""Real sequence tensors and original vLLM metadata, without CPU ISA emulation."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from vllm.v1.attention.backends import cpu_attn as original
from jittor_vllm import cpu_pooling_metadata as api

pytestmark = pytest.mark.runtime


def builder():
    config = SimpleNamespace(model_config=SimpleNamespace(runner_type="pooling"),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False))
    spec = original.EncoderOnlyAttentionSpec(block_size=32, num_kv_heads=16,
                                            head_size=64, dtype=torch.float16)
    return original.CPUAttentionBackend.get_builder_cls()(spec,["encoder"],config,torch.device("cpu"))


def common():
    starts=torch.tensor([0,2,5],dtype=torch.int32)
    return original.CommonAttentionMetadata(query_start_loc=starts, query_start_loc_cpu=starts,
        seq_lens=torch.tensor([2,3],dtype=torch.int32),num_reqs=2,num_actual_tokens=5,
        max_query_len=3,max_seq_len=3,block_table_tensor=torch.empty((2,0),dtype=torch.int32),
        slot_mapping=torch.empty((0,),dtype=torch.int64),causal=False)


def test_original_metadata_preserves_live_boundaries_without_native_scheduler():
    c=common();result=builder().build(0,c)
    assert type(result) is original.CPUAttentionMetadata
    assert result.query_start_loc is c.query_start_loc and result.seq_lens is c.seq_lens
    assert result.causal is False and result.scheduler_metadata is None and result.encoder_cache is None
    assert not hasattr(torch.cpu,"_is_amx_tile_supported")


@pytest.mark.parametrize("field,value", [("causal",True),("num_actual_tokens",4),
    ("num_reqs",3),("max_query_len",2),("max_seq_len",2)])
def test_invalid_full_request_metadata_rejected(field,value):
    with pytest.raises(ValueError):builder().build(0,replace(common(),**{field:value}))


def test_partial_sequence_and_bad_dtype_rejected():
    for lengths in (torch.tensor([2,4],dtype=torch.int32),torch.tensor([2.,3.])):
        with pytest.raises(ValueError):builder().build(0,replace(common(),seq_lens=lengths))


def test_prefix_and_drafting_rejected():
    with pytest.raises(ValueError):builder().build(1,common())
    with pytest.raises(ValueError):builder().build(0,common(),fast_build=True)


def test_disabled_profile_preserves_original_builder(monkeypatch):
    monkeypatch.delenv(api.FLAG)
    assert original.CPUAttentionBackend.get_builder_cls() is original.CPUAttentionMetadataBuilder


def test_changed_source_rejected(monkeypatch):
    monkeypatch.delattr(original,api._MARKER)
    monkeypatch.setattr(api,"SOURCE_SHA256","0"*64)
    with pytest.raises(RuntimeError,match="source/module"):api.patch(original)


def test_replaced_callable_rejected(monkeypatch):
    monkeypatch.delattr(original,api._MARKER)
    monkeypatch.setattr(original.CPUAttentionBackend,"get_builder_cls",staticmethod(lambda:None))
    with pytest.raises(RuntimeError,match="callable"):api.patch(original)
