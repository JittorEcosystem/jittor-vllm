"""Pinned Bert decode with shared CUDA input allocation and pending readers."""
import numpy as np
import pytest
import torch
from vllm.model_executor.models import bert


@pytest.mark.parametrize('dtype',[torch.int32,torch.int64])
@pytest.mark.parametrize('kind',['direct','offset_view','empty'])
def test_decode_retains_original_storage_and_token_type_readers(dtype,kind):
    raw=np.array([0,1,(1<<30),(1<<30)+5,(1<<31)-1,-1,-(1<<30)],np.int64)
    backing=torch.tensor(np.r_[123,raw,456],dtype=dtype,device='cuda')
    ids=backing[1:-1]if kind=='offset_view'else torch.tensor(raw if kind!='empty'else[],dtype=dtype,device='cuda')
    alias=ids;ptr=ids.data_ptr();baseptr=backing.data_ptr();previous=None
    for step in range(2):
        before=ids.cpu().numpy().copy()
        expected_types=(before & (1<<30))>>30
        types=bert._decode_token_type_ids(ids)
        # Observe the extracted types only after the original input was cleared.
        np.testing.assert_array_equal(types.cpu().numpy(),expected_types)
        np.testing.assert_array_equal(alias.cpu().numpy(),before & ~(1<<30))
        assert ids.data_ptr()==ptr
        if kind=='offset_view':
            np.testing.assert_array_equal(backing.cpu().numpy(),np.r_[123,before & ~(1<<30),456])
            assert backing.data_ptr()==baseptr
        if previous is not None:np.testing.assert_array_equal(previous.cpu().numpy(),original_types)
        previous=types;original_types=expected_types.copy()
        if step==0:
            # Modify the persistent allocation again while keeping types alive.
            ids.copy_(torch.tensor(raw if kind!='empty'else[],dtype=dtype,device='cuda'))


def test_invalid_float_rejected_without_input_write():
    ids=torch.tensor([1.,2.],device='cuda');ptr=ids.data_ptr()
    with pytest.raises(Exception,match='bitwise'):
        bert._decode_token_type_ids(ids)
    np.testing.assert_array_equal(ids.cpu().numpy(),[1.,2.]);assert ids.data_ptr()==ptr
