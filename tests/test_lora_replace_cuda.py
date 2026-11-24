"""Frozen module replacement, CUDA computation and parameter ownership checks."""
from collections import OrderedDict
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm.lora.utils import replace_submodule


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('layout', ['named', 'nested', 'numeric', 'plain'])
def test_existing_module_replacement_and_restore(dtype, layout):
    def linear(values):
        mod = torch.nn.Linear(2, 2, bias=False).to(device='cuda', dtype=dtype)
        with torch.no_grad(): mod.weight.copy_(torch.tensor(values, device='cuda', dtype=dtype))
        return mod
    w0 = np.array([[1, 0], [0, 1]], np.float32)
    w1 = np.array([[0, 2], [-1, 0]], np.float32)
    first, second = linear(w0), linear(w1)
    if layout == 'numeric':
        model = torch.nn.Sequential(first, torch.nn.ReLU()); path = '0'
    elif layout == 'plain':
        class Plain(torch.nn.Module):
            def __init__(self): super().__init__(); self.project = first; self.act = torch.nn.ReLU()
            def forward(self, x): return self.act(self.project(x))
        model = Plain(); path = 'project'
    else:
        model = torch.nn.Sequential(OrderedDict([('project', first), ('act', torch.nn.ReLU())])); path = 'project'
        if layout == 'nested':
            model = torch.nn.Sequential(OrderedDict([('body', model), ('end', torch.nn.Identity())])); path = 'body.project'
    xvals = np.array([[-2, 3], [0.5, -1], [2, -0.5]], np.float32)
    x = torch.tensor(xvals, dtype=dtype, device='cuda')
    pointers = [x.data_ptr(), first.weight.data_ptr(), second.weight.data_ptr()]
    outputs = []
    with torch.no_grad():
        pending_before = model(x)
        for step, (layer, weights) in enumerate([(second, w1), (first, w0), (second, w1)]):
            assert replace_submodule(model, path, layer) is layer
            assert model.get_submodule(path) is layer
            assert dict(model.named_modules())[path] is layer
            assert dict(model.named_parameters())[path + '.weight'] is layer.weight
            np.testing.assert_array_equal(model.state_dict()[path + '.weight'].float().cpu().numpy(), weights)
            actual = model(x).float().cpu().numpy()
            np.testing.assert_allclose(actual, np.maximum(xvals @ weights.T, 0), rtol=0, atol=0)
            outputs.append(actual)
            assert pointers == [x.data_ptr(), first.weight.data_ptr(), second.weight.data_ptr()]
        np.testing.assert_array_equal(pending_before.float().cpu().numpy(), np.maximum(xvals, 0))
        np.testing.assert_array_equal(first.weight.float().cpu().numpy(), w0)
        np.testing.assert_array_equal(second.weight.float().cpu().numpy(), w1)
        np.testing.assert_array_equal(x.float().cpu().numpy(), xvals)
    # Invalid parent/name must fail without replacing or deregistering anything.
    names = list(dict(model.named_modules())); params = list(dict(model.named_parameters()))
    for name in ['absent.inner.child', 7]:
        with pytest.raises((AttributeError, TypeError)): replace_submodule(model, name, first)
        assert list(dict(model.named_modules())) == names
        assert list(dict(model.named_parameters())) == params
        assert model.get_submodule(path) is second
    root = os.environ.get('B1_OUT')
    if root:
        label = str(dtype).replace('torch.', '') + '_' + layout
        np.save(Path(root) / ('replace_' + label + '.npy'), np.stack(outputs), allow_pickle=False)
