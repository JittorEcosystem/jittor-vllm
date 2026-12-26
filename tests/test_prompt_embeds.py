"""Fail-closed dense prompt archives and owned Msgpack shape conversion."""
import base64
from io import BytesIO
import sys
from types import SimpleNamespace
from zipfile import ZipFile
import pytest
from jittor_vllm.prompt_embeds import _require_dense_tensor_archive, patch_msgpack_encoder

class ValidationError(ValueError):
    def __init__(self, message, **kwargs):
        super().__init__(message)
        self.parameter = kwargs.get('parameter')

@pytest.fixture(autouse=True)
def validation_error(monkeypatch):
    monkeypatch.setitem(sys.modules, 'vllm.exceptions', SimpleNamespace(VLLMValidationError=ValidationError))

def archive(program):
    buffer=BytesIO()
    with ZipFile(buffer,'w') as z:z.writestr('archive/data.pkl',program)
    return base64.b64encode(buffer.getvalue())

def test_dense_archive_preflight_accepts_only_declared_globals():
    _require_dense_tensor_archive(archive(b'\x80\x02ctorch._utils\n_rebuild_tensor_v2\nc torch\nFloatStorage\n.'.replace(b'c torch',b'ctorch')))

@pytest.mark.parametrize('global_name',[
    b'torch._utils\n_rebuild_sparse_tensor\n',
    b'torch._utils\n_rebuild_qtensor\n',
    b'os\nsystem\n',
])
def test_non_dense_or_arbitrary_rebuild_is_rejected(global_name):
    with pytest.raises(ValidationError,match='dense') as error:
        _require_dense_tensor_archive(archive(b'\x80\x02ctorch._utils\n_rebuild_tensor_v2\nc'+global_name+b'.'))
    assert error.value.parameter=='prompt_embeds'

@pytest.mark.parametrize('program',[b'\x80\x04\x93.',b'\x80\x02\x82\x01.',b'\x80\x02N.'])
def test_dynamic_globals_and_non_tensor_pickles_are_rejected(program):
    with pytest.raises(ValidationError):_require_dense_tensor_archive(archive(program))

@pytest.mark.parametrize('payload',[b'not-base64!',base64.b64encode(b'not-a-zip')])
def test_corrupt_payload_is_validation_error(payload):
    with pytest.raises(ValidationError):_require_dense_tensor_archive(payload)

def test_duplicate_tensor_pickle_is_rejected():
    buffer=BytesIO()
    with ZipFile(buffer,'w') as z:
        z.writestr('a/data.pkl',b'N.');z.writestr('b/data.pkl',b'N.')
    with pytest.raises(ValidationError):_require_dense_tensor_archive(base64.b64encode(buffer.getvalue()))

def test_msgpack_shape_wrapper_preserves_dtype_data_and_installs_once():
    calls=[];payload=object();dtype=object()
    class Extent:
        def __init__(self,n):self.n=n
        def __int__(self):return self.n
    class Encoder:
        def _encode_tensor(self,tensor):
            calls.append(tensor)
            return dtype,[Extent(2),Extent(4)],payload
    module=SimpleNamespace(MsgpackEncoder=Encoder)
    assert patch_msgpack_encoder(module)
    installed=Encoder._encode_tensor
    assert not patch_msgpack_encoder(module)
    assert Encoder._encode_tensor is installed
    token=object();a,shape,b=Encoder()._encode_tensor(token)
    assert a is dtype and b is payload and calls==[token]
    assert shape==(2,4) and all(type(x) is int for x in shape)


def test_msgpack_owned_hook_rolls_back_and_reinstalls():
    from jittor.compat import transaction as tx
    import uuid
    class Encoder:
        def _encode_tensor(self,tensor):return 'dtype',[2,4],tensor
    original=Encoder._encode_tensor
    module=SimpleNamespace(MsgpackEncoder=Encoder)
    with tx.runtime_hook('prompt-shape-'+uuid.uuid4().hex) as hook:
        assert patch_msgpack_encoder(module)
        assert not patch_msgpack_encoder(module)
    hook.rollback()
    assert Encoder._encode_tensor is original
    assert not hasattr(Encoder,'_jittor_plain_tensor_shape')
    with tx.runtime_hook('prompt-shape-'+uuid.uuid4().hex) as hook2:
        assert patch_msgpack_encoder(module)
    hook2.rollback()
    assert Encoder._encode_tensor is original
