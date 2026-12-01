"""Only original Msgpack shape metadata changes; actual wire tests are separate."""
import pytest
from jittor_vllm import msgpack_tensor as api

@pytest.mark.parametrize("shape",[(2,3),(),(0,4)])
def test_metadata_shape_is_standard_tuple_and_original_data_is_retained(shape):
    payload={"original":"OOB"}
    result=api.normalize_shape(("float32",list(shape),payload),shape)
    assert result[:2]==("float32",shape)and result[2]is payload

@pytest.mark.parametrize("record,shape",[(("float32",[6],1),(2,3)),(("float32",[-1],1),(-1,)),((1,[2],1),(2,)),(("float32",[2]),(2,))])
def test_changed_metadata_is_rejected(record,shape):
    with pytest.raises(RuntimeError):api.normalize_shape(record,shape)

def test_non_target_does_not_import_a_provider_or_patch(monkeypatch):
    monkeypatch.setenv("JT_BACKEND","cuda");monkeypatch.setenv("JITTOR_VLLM_PLATFORM","acl")
    assert not api.selected()and api.patch_msgpack(None)is False
