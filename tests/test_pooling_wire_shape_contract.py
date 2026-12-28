"""Owned pooling wire metadata conversion; no tensor execution."""
import hashlib
import inspect
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import pooling_wire as patch


def module_fixture(monkeypatch, shape):
    calls = []
    body = [b'\x00\x01', b'\x02\x03']
    items = [dict(index=0, embed_dtype='float16', endianness='big',
                  start=0, end=2, shape=shape)]
    def original(pooling_outputs, embed_dtype, endianness):
        calls.append((pooling_outputs, embed_dtype, endianness))
        return body, items
    module = SimpleNamespace(encode_pooling_bytes=original)
    monkeypatch.setattr(inspect, 'getsource', lambda fn: 'pinned source')
    monkeypatch.setattr(patch, '_ENCODE_SHA256', hashlib.sha256(b'pinned source').hexdigest())
    return module, original, calls, body, items


@pytest.mark.parametrize('shape', [(2, 384), (), (0, 384)])
def test_owned_conversion_preserves_payload_and_metadata(monkeypatch, shape):
    class Extent:
        def __init__(self, value): self.value = value
        def __int__(self): return self.value
    class Shape:
        def __iter__(self): return iter(Extent(n) for n in shape)
    opaque_shape = Shape()
    with pytest.raises(TypeError): json.dumps(opaque_shape)
    module, original, calls, body, items = module_fixture(monkeypatch, opaque_shape)
    token = object()
    with runtime_hook(('pooling-wire', uuid4().hex)) as owner:
        assert patch.patch_pooling_wire_shape(module)
        installed = module.encode_pooling_bytes
        assert not patch.patch_pooling_wire_shape(module)
        assert module.encode_pooling_bytes is installed
        result, metadata = installed(token, 'float16', 'big')
        assert result is body and metadata is items
        assert calls == [(token, 'float16', 'big')]
        assert metadata == [dict(index=0, embed_dtype='float16', endianness='big',
                                 start=0, end=2, shape=shape)]
        assert all(type(n) is int for n in metadata[0]['shape'])
        assert json.loads(json.dumps(metadata))[0]['shape'] == list(shape)
        with pytest.raises(TypeError): json.dumps(opaque_shape)
        owner.rollback()
    assert module.encode_pooling_bytes is original
    assert not hasattr(module, patch._MARKER)


@pytest.mark.parametrize('case', ['source', 'signature'])
def test_changed_upstream_rejected_without_mutation(monkeypatch, case):
    module, original, calls, body, items = module_fixture(monkeypatch, (384,))
    if case == 'source': monkeypatch.setattr(patch, '_ENCODE_SHA256', 'different')
    else:
        def changed(pooling_outputs, embed_dtype, endianness, extra): pass
        module.encode_pooling_bytes = changed
    before = module.encode_pooling_bytes
    with pytest.raises(RuntimeError, match='source/signature changed'):
        patch.patch_pooling_wire_shape(module)
    assert module.encode_pooling_bytes is before
    assert not hasattr(module, patch._MARKER) and calls == []


def test_encoder_error_is_not_hidden_or_translated(monkeypatch):
    module, original, calls, body, items = module_fixture(monkeypatch, (384,))
    error = NotImplementedError('unsupported wire dtype')
    def original(pooling_outputs, embed_dtype, endianness): raise error
    module.encode_pooling_bytes = original
    with runtime_hook(('pooling-error', uuid4().hex)) as owner:
        assert patch.patch_pooling_wire_shape(module)
        with pytest.raises(NotImplementedError) as caught:
            module.encode_pooling_bytes(object(), 'fp8_e4m3', 'native')
        assert caught.value is error
        owner.rollback()
