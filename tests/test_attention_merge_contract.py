"""Metadata-only ABI and safety guards; numerical evidence is the CUDA suite."""
from types import SimpleNamespace
import sys

import jittor as jt
import pytest
from jittor_vllm import attention_merge as merge


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', device='cuda:0', stride=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith('cuda')
        strides = []
        n = 1
        for size in self.shape[::-1]:
            strides.insert(0, n)
            n *= size
        self._strides = tuple(stride or strides)

    def stride(self, dim):
        return self._strides[dim]


def inputs():
    return [Tensor((6, 2, 4)), Tensor((2, 6)), Tensor((6, 2, 4)),
            Tensor((2, 6)), Tensor((6, 2, 4)), Tensor((2, 6))]


@pytest.mark.parametrize('cutoff', [None, 0, 4])
def test_compiled_abi_forwards_exact_buffers_and_zero_cutoff(monkeypatch, cutoff):
    seen = []
    events = []
    monkeypatch.setattr(jt, 'sync_all', lambda blocking: events.append(('sync', blocking)), raising=False)
    def upstream(output, prefix_output, prefix_lse, suffix_output, suffix_lse,
                 output_lse=None, prefill_tokens_with_context=None, output_scale=None):
        events.append(('launch', None))
        seen.append((output, output_lse, prefix_output, prefix_lse, suffix_output,
                     suffix_lse, prefill_tokens_with_context, output_scale))
    monkeypatch.setattr(merge, '_cuda_kernel_available', lambda: True)
    monkeypatch.setitem(sys.modules, 'jittor_vllm.cuda_merge_attn_states',
                        SimpleNamespace(merge_attn_states=upstream))
    args = inputs()
    assert merge.merge_attn_states(*args, prefill_tokens_with_context=cutoff) is None
    assert seen == [tuple(args) + (cutoff, None)]
    assert events == [('sync', True), ('launch', None)]


@pytest.mark.parametrize('case,error', [('cpu', NotImplementedError),
    ('device', ValueError), ('dtype', NotImplementedError), ('shape', ValueError),
    ('lse', ValueError), ('stride', NotImplementedError), ('scale', NotImplementedError)])
def test_invalid_inputs_do_not_launch_kernel(monkeypatch, case, error):
    monkeypatch.setattr(merge, '_cuda_kernel_available', lambda: True)
    monkeypatch.setattr(jt, 'sync_all', lambda *a: pytest.fail('invalid input must not synchronize'), raising=False)
    def refuse(*args, **kwargs):
        raise AssertionError('invalid inputs must not import/launch Triton')
    monkeypatch.setattr(merge, 'import_module', refuse)
    args = inputs()
    if case == 'cpu':args[2] = Tensor((6, 2, 4), device='cpu')
    if case == 'device':args[2] = Tensor((6, 2, 4), device='cuda:1')
    if case == 'dtype':args[2] = Tensor((6, 2, 4), dtype='float16')
    if case == 'shape':args[2] = Tensor((5, 2, 4))
    if case == 'lse':args[3] = Tensor((6, 2))
    if case == 'stride':args[2] = Tensor((6, 2, 4), stride=(8, 1, 2))
    with pytest.raises(error):
        merge.merge_attn_states(*args, output_scale=object() if case == 'scale' else None)


def test_upstream_signature_change_refuses_dispatch(monkeypatch):
    monkeypatch.setattr(merge, '_cuda_kernel_available', lambda: True)
    monkeypatch.setitem(sys.modules, 'jittor_vllm.cuda_merge_attn_states',
                        SimpleNamespace(merge_attn_states=lambda changed: None))
    with pytest.raises(RuntimeError, match='signature changed'):
        merge.merge_attn_states(*inputs())


def test_cuda_residency_is_independent_of_cpu_default(monkeypatch):
    monkeypatch.setattr(jt, 'flags', SimpleNamespace(use_cuda=0), raising=False)
    monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
        SimpleNamespace(enabled=True, evidence={'build_backend': 'cuda'})))
    assert merge._cuda_kernel_available()


def test_non_cuda_backend_does_not_dispatch(monkeypatch):
    monkeypatch.setattr(merge, '_cuda_kernel_available', lambda: False)
    with pytest.raises(NotImplementedError, match='native CUDA'):
        merge.merge_attn_states(*inputs())


def test_pinned_kernel_only_changes_native_empty_selection():
    import ast
    import hashlib
    from pathlib import Path
    source = Path(merge.__file__).with_name('cuda_merge_attn_states.py').read_text()
    tree = ast.parse(source)
    replacements = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'out'
                and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == 'tl.where'
                and ast.unparse(node.value.args[0]) == "max_lse == float('-inf')"):
            assert ast.unparse(node.value.args[1]) == 'p_out'
            node.value.args[1] = ast.Constant(value=0.0)
            replacements.append(node)
    assert len(replacements) == 1
    assert hashlib.sha256(ast.dump(tree).encode()).hexdigest() == '6349b77f4b5ed795115ec84c702719409340cbbd449296c17ee4e370533dabe6'
