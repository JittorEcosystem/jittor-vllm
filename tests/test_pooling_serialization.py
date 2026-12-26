"""Metadata contracts for the real original pooling byte encoder."""
import copy
import json
from types import SimpleNamespace as N

import pytest

from jittor_vllm import acl_pooling_serialization as formats


class Shape:
    def __init__(self, *dims):
        self.dims = dims
    def __iter__(self):
        return iter(self.dims)


def sample(shape=(2,)):
    container = Shape(*shape)
    size = 4
    for dim in shape:
        size *= dim
    body = [bytes(size)]
    outputs = [N(outputs=N(data=N(shape=container)))]
    items = [dict(index=0, embed_dtype="float32", endianness="native",
                  start=0, end=size, shape=container)]
    return body, items, outputs


def normalize(body, items, outputs):
    return formats.serializable_metadata(body, items, outputs, "float32", "native", N(nbytes=4))


@pytest.mark.parametrize("shape", [(2,), (2, 3), (), (0, 4)])
def test_only_shape_container_changes_and_original_bytes_are_preserved(shape):
    body, items, outputs = sample(shape)
    with pytest.raises(TypeError):
        json.dumps(items)
    result_body, result_items = normalize(body, items, outputs)
    assert result_body is body
    assert result_body[0] is body[0]
    assert result_items is not items and isinstance(items[0]["shape"], Shape)
    assert result_items[0]["shape"] == shape
    assert json.loads(json.dumps(result_items))[0]["shape"] == list(shape)
    for key in ("index", "embed_dtype", "endianness", "start", "end"):
        assert result_items[0][key] == items[0][key]


@pytest.mark.parametrize("field,value", [
    ("index", 1), ("start", 1), ("end", 9), ("embed_dtype", "float16"),
    ("endianness", "big"), ("shape", Shape(3)),
])
def test_wrong_metadata_refused(field, value):
    body, items, outputs = sample()
    items[0][field] = value
    with pytest.raises(RuntimeError, match="actual Tensor"):
        normalize(body, items, outputs)


def test_truncated_body_extra_fields_and_missing_outputs_refused():
    body, items, outputs = sample()
    with pytest.raises(RuntimeError):
        normalize([b"truncated"], items, outputs)
    items[0]["unreviewed"] = 1
    with pytest.raises(RuntimeError):
        normalize(body, items, outputs)
    with pytest.raises(RuntimeError, match="count"):
        normalize(body, items, [])


def test_non_target_does_not_patch_or_import_a_provider(monkeypatch):
    monkeypatch.setenv("JT_BACKEND", "cuda")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "acl")
    monkeypatch.delenv("JITTOR_VLLM_ACL_POOLING_ENGINE", raising=False)
    assert not formats.selected()
    assert formats.patch_pooling_bytes(N()) is False
