"""MLA gather: exact bits, backing views, clipped prefixes and OOB no-write."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


def bits(tensor):
    dtype=torch.int32 if tensor.dtype==torch.float32 else torch.int16
    return tensor.view(dtype).cpu().numpy().copy()


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('width',[320,576])
def test_gather_backing_bits_offsets_and_repeated_reads(dtype,width):
    data=((np.arange(5*64*(width+16),dtype=np.int32)%251)/16).astype(np.float32).reshape(5,64,width+16)
    data[:,:,8:12]=np.array([np.nan,np.inf,-np.inf,-0.],np.float32)
    # Construct identical raw bits on both backends; float-to-BF16 casts
    # otherwise canonicalize NaN payloads differently before the gather.
    if dtype==torch.float32:
        raw=data.view(np.int32);integer_dtype=torch.int32
    elif dtype==torch.float16:
        raw=data.astype(np.float16).view(np.int16);integer_dtype=torch.int16
    else:
        # All finite fixture values are exact BF16 multiples of1/16.
        raw=(data.view(np.uint32)>>16).astype(np.uint16).view(np.int16);integer_dtype=torch.int16
    source_parent=torch.tensor(raw,dtype=integer_dtype,device='cuda').view(dtype)
    source=source_parent[:,:,8:-8]
    parent=torch.full((80,width+16),-99.,dtype=dtype,device='cuda')
    output=parent[:,8:-8];sibling=parent[:,8:-8]
    table=torch.tensor([[2,0],[1,3],[4,3]],dtype=torch.int32,device='cuda')
    cumulative=torch.tensor([0,70,70,75],dtype=torch.int32,device='cuda')
    # Pinned Native explicitly ignores both in auto mode. Poisoned CPU values
    # ensure this is not accidentally implemented from the old token mapping.
    unused_map=torch.tensor([-500],dtype=torch.int64,device='cpu')
    unused_scale=torch.tensor([float('nan')],dtype=torch.float32,device='cpu')
    pointers=[t.data_ptr()for t in (source_parent,source,parent,output,sibling)]
    for mode,start_values in [('none',None),('partial',[62,0,1]),('oob',[128,0,1])]:
        parent.fill_(-99.)
        starts=None if start_values is None else torch.tensor(start_values,dtype=torch.int32,device='cuda')
        for step in range(2):
            source_before=bits(source);parent_before=bits(parent);expected=bits(output)
            for row in range(73):
                request=0 if row<70 else 2
                local=row-(0 if request==0 else 70)+(0 if start_values is None else start_values[request])
                logical,offset=divmod(local,64)
                if logical<2:
                    physical=[[2,0],[1,3],[4,3]][request][logical]
                    expected[row]=source_before[physical,offset]
            assert ops.gather_and_maybe_dequant_cache(source,output,table,cumulative,
                unused_map,73,'auto',unused_scale,starts)is None
            consumer=output.clone()
            actual=bits(output)
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_array_equal(bits(consumer),expected)
            np.testing.assert_array_equal(bits(sibling),expected)
            np.testing.assert_array_equal(bits(parent)[:,8:-8],expected)
            np.testing.assert_array_equal(bits(parent)[:,:8],parent_before[:,:8])
            np.testing.assert_array_equal(bits(parent)[:,-8:],parent_before[:,-8:])
            np.testing.assert_array_equal(bits(source),source_before)
            assert [t.data_ptr()for t in (source_parent,source,parent,output,sibling)]==pointers
            if os.environ.get('B1_OUT'):
                stem=f'{dtype}_{width}_{mode}_{step}'
                for name,array in [('source_bits',source_before),('output_bits',actual)]:
                    np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array,allow_pickle=False)
            if step==0:
                # Change the actual backing at a referenced cache row without
                # replacing the cache pointer; the next gather must see it.
                offset=0 if start_values is None else start_values[0]%64
                source[2,offset:offset+1].copy_(torch.full((1,width),3.,dtype=dtype,device='cuda'))
        before=bits(output)
        assert ops.gather_and_maybe_dequant_cache(source,output,table,cumulative,
            unused_map,0,'auto',unused_scale,starts)is None
        np.testing.assert_array_equal(bits(output),before)
