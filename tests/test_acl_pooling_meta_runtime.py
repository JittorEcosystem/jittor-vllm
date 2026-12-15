"""Real Meta storage, registration and lifetime over the matched CPU Core."""
from pathlib import Path
from importlib import metadata
import numpy as np
import pytest
import torch
from jittor_vllm import acl_pooling_meta as api
pytestmark=pytest.mark.runtime


def context():
    import vllm.model_executor.models.utils as original
    source=Path(metadata.distribution('vllm').locate_file('vllm/model_executor/models/utils.py')).read_bytes()
    namespace=dict(vars(original));exec(api.transfer_code(source,'original.py'),namespace)
    return namespace['no_init_weights']


def test_real_original_hook_red_then_storage_free_transfer_green():
    import vllm.model_executor.models.utils as original
    parent=torch.nn.Module()
    with pytest.raises(NotImplementedError,match='meta'):
        with original.no_init_weights(parent,lambda x:x,targets=torch.nn.Linear):
            parent.head=torch.nn.Linear(3,2)
    with context()(parent,lambda x:x,targets=torch.nn.Linear):
        parent.head=torch.nn.Linear(3,2,dtype=torch.float64)
    assert parent.head.weight.is_meta and parent.head.bias.is_meta
    assert parent.head.weight.device.type=='meta' and parent.head.weight._storage_address==0
    assert parent.head.weight.shape==(2,3) and parent.head.weight.dtype==torch.float64
    with pytest.raises((RuntimeError,NotImplementedError),match='meta'):parent.head.weight.numpy()


def test_native_apply_preserves_shape_dtype_requires_grad_and_grad_metadata():
    parent=torch.nn.Module();child=torch.nn.Linear(3,2,dtype=torch.float32)
    child.weight.grad=torch.full_like(child.weight,4.)
    held=child.weight;before=held.detach().numpy().copy()
    child.register_buffer('ids',torch.tensor([1,2],dtype=torch.int64),persistent=False)
    with context()(parent,lambda x:x,targets=torch.nn.Linear):parent.head=child
    assert parent.head is child and child.weight is not held
    assert child.weight.is_meta and child.weight.requires_grad and child.weight.grad.is_meta
    assert child.ids.is_meta and child.ids.dtype==torch.int64 and 'ids' not in child.state_dict()
    np.testing.assert_array_equal(held.detach().numpy(),before)
    with pytest.raises((NotImplementedError,RuntimeError),match='meta'):child.weight.to('cpu')
    child.to_empty(device='cpu')
    with torch.no_grad():child.weight.fill_(7.)
    assert not child.weight.is_meta and child.weight.device.type=='cpu'
    np.testing.assert_array_equal(child.weight.detach().numpy(),np.full((2,3),7.))


def test_tied_input_weight_is_not_destroyed_when_retired_head_rebinds():
    parent=torch.nn.Module();parent.embed=torch.nn.Embedding(4,3)
    held=parent.embed.weight;before=held.detach().numpy().copy()
    child=torch.nn.Linear(3,4,bias=False);child.weight=held
    with context()(parent,lambda x:x,targets=torch.nn.Linear):parent.head=child
    assert parent.embed.weight is held and not held.is_meta and child.weight.is_meta
    np.testing.assert_array_equal(held.detach().numpy(),before)
    assert parent.embed(torch.tensor([1])).shape==(1,3)


def test_hook_exception_and_nested_contexts_restore_registration():
    parent=torch.nn.Module();inner=torch.nn.Module()
    with pytest.raises(ValueError,match='deliberate'):
        with context()(parent,lambda x:x,targets=torch.nn.Linear):
            with context()(inner,lambda x:x,targets=torch.nn.Linear):inner.head=torch.nn.Linear(2,2)
            raise ValueError('deliberate')
    parent.ordinary=torch.nn.Linear(2,2)
    assert not parent.ordinary.weight.is_meta
