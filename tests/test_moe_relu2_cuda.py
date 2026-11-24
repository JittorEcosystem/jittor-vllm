"""Frozen full ReLU2 input/output semantics, aliasing and non-finite checks."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation, MoEActivation


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('rows,width,same', [(3,17,False), (33,65,True), (0,16,False), (1,257,False)])
def test_relu2_writes_input_and_output(dtype, rows, width, same):
    rng = np.random.default_rng(63); values = rng.normal(size=(rows,width)).astype(np.float32)
    if values.size:
        values.flat[:min(values.size,8)] = np.array([-3.,-0.,0.,np.nan,np.inf,-np.inf,0.5,2.],np.float32)[:min(values.size,8)]
    t = torch.tensor(values, device='cuda', dtype=dtype)
    guard = torch.full((values.size+2,), -99., device='cuda', dtype=dtype)
    x = guard[1:-1].view(rows,width); x.copy_(t)
    other = torch.full_like(guard,-91.); out = x if same else other[1:-1].view(rows,width)
    pointers = [v.data_ptr()for v in [guard,other,x,out]]
    for step in range(2):
        if step:
            t = torch.tensor(np.nan_to_num(values,nan=0,posinf=4,neginf=-4)+0.25,device='cuda',dtype=dtype);x.copy_(t)
        before = t.float().cpu().numpy().copy()
        previous_out = out.float().cpu().numpy().copy()
        old_input = x.clone(); old_output = out.clone()
        assert apply_moe_activation(MoEActivation.RELU2_NO_MUL,out,x) is out
        y = np.where(before <= 0, np.float32(0), before)
        with np.errstate(over='ignore',invalid='ignore'): z = y*y
        ref = torch.tensor(z,device='cuda',dtype=dtype).float().cpu().numpy()
        raw = out.float().cpu().numpy(); np.testing.assert_allclose(raw,ref,rtol=0,atol=0,equal_nan=True)
        expected_input = ref if same else y
        actual_input = x.float().cpu().numpy()
        np.testing.assert_allclose(actual_input,expected_input,rtol=0,atol=0,equal_nan=True)
        zero = expected_input == 0
        np.testing.assert_array_equal(np.signbit(actual_input[zero]),np.signbit(expected_input[zero]))
        np.testing.assert_allclose(old_input.float().cpu().numpy(),before,rtol=0,atol=0,equal_nan=True)
        np.testing.assert_allclose(old_output.float().cpu().numpy(),previous_out,rtol=0,atol=0,equal_nan=True)
        assert pointers == [v.data_ptr()for v in [guard,other,x,out]]
        for g, sentinel in [(guard,-99.),(other,-91.)]:
            assert g[0].item()==sentinel and g[-1].item()==sentinel
        root=os.environ.get('B1_OUT')
        if root:
            label=f'{str(dtype).replace("torch.","")}_{rows}_{width}_{int(same)}_{step}'
            np.save(Path(root)/f'relu2_{label}.npy',raw,allow_pickle=False)
            np.save(Path(root)/f'relu2_input_{label}.npy',x.float().cpu().numpy(),allow_pickle=False)
