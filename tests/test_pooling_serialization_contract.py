"""Owned vLLM scalar byte bridge; opaque objects only, no Tensor computation."""
from types import SimpleNamespace
from uuid import uuid4
import jittor as jt
import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import pooling_serialization as patch

SOURCE = 'def tensor_data(tensor: torch.Tensor) -> memoryview:\n    """Get the raw data of a tensor as a uint8 memoryview, useful for\n    serializing and hashing.\n\n    Args:\n        tensor: The input tensor.\n\n    Returns:\n        A memoryview of the tensor data as uint8.\n    """\n    return tensor.flatten().cpu().contiguous().view(torch.uint8).numpy().data\n'

class Tensor(jt.Var):
    def __init__(self,shape=(),dtype='torch.float32',is_cpu=True):
        self.shape,self.dtype,self.is_cpu=shape,dtype,is_cpu
        self.reshaped=[]
    def reshape(self,*shape):
        value=object();self.reshaped.append((shape,value));return value


def module_fixture(monkeypatch):
    calls=[];payload=object()
    def original(tensor):calls.append(tensor);return payload
    module=SimpleNamespace(tensor_data=original)
    monkeypatch.setattr(patch.inspect,'getsource',lambda f:SOURCE)
    monkeypatch.setattr(patch,'_native_cuda',lambda:True)
    return module,calls,payload,original


@pytest.mark.parametrize("dtype", ["torch.float32", "torch.int64"])
def test_only_observed_scalar_uses_one_element_view_and_preserves_payload(monkeypatch,dtype):
    module,calls,payload,original=module_fixture(monkeypatch);tensor=Tensor(dtype=dtype)
    before=dict(vars(Tensor))
    with runtime_hook(('scalar-export',uuid4().hex))as owner:
        assert patch.patch_msgpack_scalar_data(module)
        installed=module.tensor_data
        assert not patch.patch_msgpack_scalar_data(module)
        assert module.tensor_data is installed
        assert module.tensor_data(tensor)is payload
        assert len(tensor.reshaped)==1 and tensor.reshaped[0][0]==(1,)
        assert calls==[tensor.reshaped[0][1]]
        assert tensor.shape==() and dict(vars(Tensor))==before
        owner.rollback()
    assert module.tensor_data is original and not hasattr(module,patch._MARKER)
    with runtime_hook(('scalar-reinstall',uuid4().hex))as owner2:
        assert patch.patch_msgpack_scalar_data(module)
        owner2.rollback()
    assert module.tensor_data is original


@pytest.mark.parametrize('case',['vector','matrix','other_dtype','int32_scalar','gpu_output','other_backend','foreign'])
def test_non_target_paths_delegate_original_object(monkeypatch,case):
    module,calls,payload,original=module_fixture(monkeypatch);tensor=Tensor()
    if case=='vector':tensor.shape=(1,)
    if case=='matrix':tensor.shape=(2,3)
    if case=='other_dtype':tensor.dtype='torch.float64'
    if case=='int32_scalar':tensor.dtype='torch.int32'
    if case=='gpu_output':tensor.is_cpu=False
    if case=='other_backend':monkeypatch.setattr(patch,'_native_cuda',lambda:False)
    if case=='foreign':tensor=object()
    with runtime_hook(('scalar-outside',uuid4().hex))as owner:
        assert patch.patch_msgpack_scalar_data(module)
        assert module.tensor_data(tensor)is payload and calls==[tensor]
        if isinstance(tensor,Tensor):assert not tensor.reshaped
        owner.rollback()


@pytest.mark.parametrize('case',['source','signature'])
def test_drift_refused_before_any_mutation(monkeypatch,case):
    module,calls,payload,original=module_fixture(monkeypatch)
    if case=='source':monkeypatch.setattr(patch.inspect,'getsource',lambda f:SOURCE+'# drift')
    else:
        def changed(tensor,required):pass
        module.tensor_data=original=changed
    with pytest.raises(RuntimeError,match='source/signature changed'):
        patch.patch_msgpack_scalar_data(module)
    assert module.tensor_data is original and not hasattr(module,patch._MARKER)


def test_original_exception_propagates(monkeypatch):
    module,calls,payload,original=module_fixture(monkeypatch)
    def fail(tensor):raise ValueError('byte export failed')
    module.tensor_data=fail
    with runtime_hook(('scalar-exception',uuid4().hex))as owner:
        assert patch.patch_msgpack_scalar_data(module)
        with pytest.raises(ValueError,match='byte export failed'):module.tensor_data(Tensor())
        owner.rollback()


def test_reshape_exception_propagates(monkeypatch):
    module,calls,payload,original=module_fixture(monkeypatch)
    class Broken(Tensor):
        def reshape(self,*args):raise RuntimeError('invalid storage')
    with runtime_hook(('scalar-invalid-storage',uuid4().hex))as owner:
        assert patch.patch_msgpack_scalar_data(module)
        with pytest.raises(RuntimeError,match='invalid storage'):module.tensor_data(Broken())
        assert not calls
        owner.rollback()
