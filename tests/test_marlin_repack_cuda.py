"""True CUDA repack: same deterministic packed words on Native and Jittor.

The paired runner must compare all captured int32 output bytes. Invariants alone
are not numerical acceptance; no Python repack oracle replaces Native CUDA.
"""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize('bits',[4,8])
@pytest.mark.parametrize('k,n',[(16,64),(32,128),(128,256),(192,512),(256,256),(512,384)])
def test_native_packed_bit_parity_and_input_storage(bits,k,n):
    rng=np.random.default_rng(3762+k*3+n+bits)
    packed=rng.integers(0,2**32,size=(k//(32//bits),n),dtype=np.uint32).view(np.int32)
    q=torch.tensor(packed,device='cuda',dtype=torch.int32)
    perm=torch.empty((0,),device='cuda',dtype=torch.int32)
    ptr=q.data_ptr(); before=q.cpu().numpy().copy(); old=q.clone()
    result=ops.gptq_marlin_repack(q,perm,k,n,bits)
    second=ops.gptq_marlin_repack(q,perm,k,n,bits)
    a=result.cpu().numpy().copy(); b=second.cpu().numpy().copy()
    assert tuple(result.shape)==(k//16,n*16//(32//bits))
    assert result.dtype==q.dtype and result.device==q.device
    assert result.data_ptr()!=q.data_ptr() and result.data_ptr()!=second.data_ptr()
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(q.cpu().numpy(),before)
    np.testing.assert_array_equal(old.cpu().numpy(),before)
    assert q.data_ptr()==ptr
    folder=os.environ.get('MARLIN_CAPTURE')
    if folder:
        dest=Path(folder);dest.mkdir(parents=True,exist_ok=True)
        np.save(dest/f'repack_{bits}_{k}_{n}.npy',a,allow_pickle=False)


@pytest.mark.parametrize('k,n',[(0,64),(16,0),(0,0)])
def test_empty_output(k,n):
    q=torch.empty((k//8,n),dtype=torch.int32,device='cuda')
    perm=torch.empty((0,),dtype=torch.int32,device='cuda')
    out=ops.gptq_marlin_repack(q,perm,k,n,4)
    assert tuple(out.shape)==(k//16,n*2) and out.numel()==0
    assert out.device==q.device and out.dtype==q.dtype


@pytest.mark.parametrize('case',['dtype','perm_dtype','shape','k','n','cpu'])
def test_rejected_input_preserves_original(case):
    q=torch.arange(128,device='cuda',dtype=torch.int32).reshape(2,64)
    perm=torch.empty((0,),device='cuda',dtype=torch.int32);k,n=16,64
    if case=='dtype':q=q.to(torch.float32)
    if case=='perm_dtype':perm=perm.to(torch.int64)
    if case=='shape':q=q.reshape(4,32)
    if case=='k':k=17
    if case=='n':n=65
    if case=='cpu':q=q.cpu()
    before=q.cpu().numpy().copy();ptr=q.data_ptr()
    with pytest.raises((RuntimeError,ValueError,NotImplementedError)):
        ops.gptq_marlin_repack(q,perm,k,n,4)
    assert q.data_ptr()==ptr
    np.testing.assert_array_equal(q.cpu().numpy(),before)
