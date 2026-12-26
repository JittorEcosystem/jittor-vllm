"""Small grouped ABI metadata rejects before importing tensor arithmetic."""
from types import SimpleNamespace
import pytest
from jittor.compat.transaction import TransactionConflict
from jittor_vllm import fp32_grouped_topk as ops
from jittor_vllm.moe_ops import register
from test_shuffle_rows_contract import Tensor


@pytest.mark.parametrize('case', ['backend', 'cpu', 'device', 'training', 'dtype', 'stride', 'rank',
    'bias_shape', 'experts', 'groups', 'topg', 'k', 'capacity', 'e16_capacity', 'overflow', 'bool_group',
    'bool_topg', 'bool_k', 'bool_sf', 'sf', 'renorm', 'scale_type', 'scale_inf', 'scale_large'])
def test_metadata_rejected_before_allocation(monkeypatch, case):
    x = Tensor((2, 64)); b = Tensor((64,), ptr=20000)
    args = [x, 8, 2, 2, True, 1., b, 0]
    monkeypatch.setattr(ops, '_native_cuda', lambda: case != 'backend')
    def refuse(*a): raise AssertionError('invalid metadata imported numerical runtime')
    monkeypatch.setattr(ops, 'import_module', refuse)
    if case == 'cpu': x.is_cuda = False
    if case == 'device': b.device = 'cuda:1'
    if case == 'training': x.requires_grad = True
    if case == 'dtype': b.dtype = 'bfloat16'
    if case == 'stride': b.contiguous = False
    if case == 'rank': x.shape = (32,)
    if case == 'bias_shape': b.shape = (15,)
    if case == 'experts': x.shape = (2, 512); b.shape = (512,)
    if case == 'groups': args[1] = 1
    if case == 'topg': args[2] = 5
    if case == 'k': args[3] = 9
    if case == 'capacity': args[2] = 1; args[3] = 9
    if case == 'e16_capacity':
        x.shape = (2, 16); b.shape = (16,); args[2] = 1; args[3] = 3
    if case == 'overflow': x.shape = (2147483647, 64)
    if case == 'bool_group': args[1] = True
    if case == 'bool_topg': args[2] = True
    if case == 'bool_k': args[3] = True
    if case == 'bool_sf': args[7] = True
    if case == 'sf': args[7] = 2
    if case == 'renorm': args[4] = 1
    if case == 'scale_type': args[5] = '1'
    if case == 'scale_inf': args[5] = float('inf')
    if case == 'scale_large': args[5] = 1e38
    with pytest.raises((ValueError, TypeError, NotImplementedError)): ops.grouped_topk(*args)


def test_grouped_foreign_operator_preserved():
    foreign = object(); ns = SimpleNamespace(_ops={'grouped_topk': foreign})
    with pytest.raises(TransactionConflict): register(SimpleNamespace(ops=SimpleNamespace(_namespaces={'_moe_C': ns})))
    assert ns._ops == {'grouped_topk': foreign}


@pytest.mark.parametrize('groups,experts', [(8,16), (4,32), (8,64)])
def test_valid_shapes_reach_numerical_runtime(monkeypatch, groups, experts):
    x = Tensor((2, experts)); bias = Tensor((experts,), ptr=20000)
    monkeypatch.setattr(ops, '_native_cuda', lambda: True)
    def reached(name):
        assert name == 'torch'
        raise RuntimeError('valid shape reached numerical validation')
    monkeypatch.setattr(ops, 'import_module', reached)
    with pytest.raises(RuntimeError, match='valid shape reached numerical validation'):
        ops.grouped_topk(x, groups, 2, 2, True, 1., bias, 0)


@pytest.mark.parametrize('experts,k,dtype,bias_dtype,sf,renorm,scale', [
    (512, 9, 'bfloat16', 'float32', 1, False, 2.5),
    (513, 16, 'bfloat16', 'float32', 1, False, 2.5),
    (512, 9, 'bfloat16', 'float32', 1, True, 1.),
    (1024, 16, 'bfloat16', 'float16', 0, True, 2.5),
    (512, 9, 'bfloat16', 'float32', 0, True, 2.5),
    (896, 16, 'float32', 'float16', 0, True, 2.5),
    (1, 1, 'float16', 'bfloat16', 0, True, 1.),
])
def test_single_group_reaches_validation(monkeypatch, experts, k, dtype, bias_dtype,
                                         sf, renorm, scale):
    x = Tensor((17, experts), dtype)
    bias = Tensor((experts,), bias_dtype, ptr=200000)
    monkeypatch.setattr(ops, '_native_cuda', lambda: True)

    def reached(name):
        assert name == 'torch'
        raise RuntimeError('reached numerical validation')

    monkeypatch.setattr(ops, 'import_module', reached)
    with pytest.raises(RuntimeError, match='reached numerical validation'):
        ops.grouped_topk(x, 1, 1, k, renorm, scale, bias, sf)


@pytest.mark.parametrize('experts,tg,k,dtype,bias_dtype', [
    (1025, 1, 16, 'float32', 'float32'),
    (512, 1, 17, 'bfloat16', 'float32'),
    (8, 1, 9, 'float32', 'float16'),
    (513, 0, 8, 'float16', 'float32'),
    (513, 2, 8, 'float16', 'float32'),
    (513, 1, 0, 'float32', 'float32'),
    (513, 1, 8, 'float64', 'float32'),
    (513, 1, 8, 'float32', 'int32'),
])
def test_single_group_rejects_before_allocation(monkeypatch, experts, tg, k,
                                                dtype, bias_dtype):
    x = Tensor((3, experts), dtype)
    bias = Tensor((experts,), bias_dtype, ptr=200000)
    monkeypatch.setattr(ops, '_native_cuda', lambda: True)
    monkeypatch.setattr(ops, 'import_module', lambda name: pytest.fail(name))
    with pytest.raises(NotImplementedError):
        ops.grouped_topk(x, 1, tg, k, False, 1., bias, 1)
