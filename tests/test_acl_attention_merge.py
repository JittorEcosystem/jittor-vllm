"""Metadata/registration contracts; real arithmetic is exercised separately."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from jittor_vllm import acl_attention_merge as merge
from jittor_vllm import custom_ops


def tensors(dtype='float32', shape=(4, 2, 8)):
    out = SimpleNamespace(shape=shape, dtype=dtype)
    lse = SimpleNamespace(shape=(shape[1], shape[0]), dtype='float32')
    return [out, lse, out, lse, out, lse, None, None]


@pytest.mark.parametrize('prefill,expected', [(None, 4), (0, 0), (2, 2), (4, 4)])
def test_prefix_boundary(prefill, expected):
    args = tensors(); args[6] = prefill
    assert merge._validate(*args) == expected


@pytest.mark.parametrize('prefill', [-1, 5, True, 1.0])
def test_bad_prefix_rejected(prefill):
    args = tensors(); args[6] = prefill
    with pytest.raises(ValueError, match='prefill'):
        merge._validate(*args)


def test_fp8_refused_before_any_tensor_inspection():
    with pytest.raises(NotImplementedError, match='FP8'):
        merge.merge_attn_states(None, None, None, None, None, None, None, object())


@pytest.mark.parametrize('index,value,error', [
    (0, SimpleNamespace(shape=(4, 2, 16), dtype='float32'), ValueError),
    (4, SimpleNamespace(shape=(4, 2, 8), dtype='bfloat16'), TypeError),
    (3, SimpleNamespace(shape=(4, 2), dtype='float32'), TypeError),
    (1, SimpleNamespace(shape=(2, 4), dtype='float16'), TypeError),
    (3, None, TypeError),
])
def test_bad_metadata_refused(index, value, error):
    args = tensors(); args[index] = value
    with pytest.raises(error): merge._validate(*args)


def test_native_abi_and_transaction_registration_use_same_selection():
    schema = dict(custom_ops._ACL_OPERATORS)['merge_attn_states']
    assert schema == ('merge_attn_states(Tensor! output, Tensor!? output_lse, '
                      'Tensor prefix_output, Tensor prefix_lse, Tensor suffix_output, '
                      'Tensor suffix_lse, int!? prefill_tokens_with_context, '
                      'Tensor? output_scale=None) -> ()')
    assert 'merge_attn_states' not in dict(custom_ops._OPERATORS)
    tree = ast.parse(Path(custom_ops.__file__).read_text())
    register = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'register')
    uses = [n for n in ast.walk(register) if isinstance(n, ast.Name) and n.id == '_OPERATORS']
    assert len(uses) == 1  # selection once; every name/conflict/define loop shares it


@pytest.mark.parametrize('acl', [False, True])
def test_registration_is_acl_only_and_idempotent(monkeypatch, acl):
    from jittor_vllm import version_contract
    monkeypatch.setattr(version_contract, 'acl_variant_selected', lambda: acl)
    namespace = SimpleNamespace(_ops={})
    dispatcher = SimpleNamespace(_namespaces={'_C': namespace})
    class Library:
        def __init__(self, name, kind):
            assert (name, kind) == ('_C', 'FRAGMENT')
        def define(self, schema):
            namespace._ops[schema.split('(')[0]] = SimpleNamespace(schema=schema)
        def impl(self, name, fn):
            namespace._ops[name].implementation = fn
    target = SimpleNamespace(ops=dispatcher, library=SimpleNamespace(Library=Library))
    first = custom_ops.register(target)
    assert ('merge_attn_states' in first) is acl
    assert ('merge_attn_states' in namespace._ops) is acl
    assert custom_ops.register(target) == first


@pytest.mark.runtime
@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_real_device_math_and_output_storage(dtype):
    import numpy as np
    import jittor as jt
    import torch
    # This is the backend-independent math/writeback helper, not an ACL guard bypass.
    dtype = getattr(torch, dtype)
    with jt.no_grad():
        p = torch.full((4, 2, 8), 2.0, dtype=dtype)
        s = torch.full((4, 2, 8), 6.0, dtype=dtype)
        pl = torch.tensor([[0., float('-inf'), float('inf'), 0.]] * 2)
        sl = torch.tensor([[0., float('-inf'), 0., float('inf')]] * 2)
        out = torch.empty((4, 2, 8), dtype=dtype)
        lse = torch.empty((4, 2), dtype=torch.float32).transpose(1, 0)
        out.sync(); lse.sync()
        op, lp = out.data_ptr(), lse.data_ptr()
        assert merge._merge_into(out, lse, p, pl, s, sl, 3) is None
        np.testing.assert_array_equal(out.float32().numpy(), np.broadcast_to(
            np.array([4., 2., 6., 6.], dtype='float32')[:, None, None], (4, 2, 8)))
        np.testing.assert_allclose(lse.numpy()[:, 0], np.log(2), rtol=1e-6)
        assert np.isneginf(lse.numpy()[:, 1]).all()
        assert np.isposinf(lse.numpy()[:, 3]).all()
        assert (out.data_ptr(), lse.data_ptr()) == (op, lp)
