"""LoRA-only layout ABI guards, ownership and pre-write lifetime ordering."""
from types import SimpleNamespace
import pytest
from jittor.compat.transaction import TransactionConflict
from jittor_vllm import lora_moe_ops as ops
from jittor_vllm.moe_ops import register
from test_moe_topk_sigmoid_contract import Tensor


def args():
    return [Tensor((3, 2), 'int32', 1000), Tensor((3,), 'int32', 2000),
            8, 4, 2, 24, 6, Tensor((48,), 'int32', 3000),
            Tensor((12,), 'int32', 4000), Tensor((2,), 'int32', 5000),
            Tensor((3,), 'int32', 6000), Tensor((3,), 'int32', 7000), None]


def test_original_buffers_forwarded_after_pending_readers(monkeypatch):
    xs = args(); calls = []
    monkeypatch.setattr(ops, '_native_cuda', lambda: True)
    monkeypatch.setattr(ops.jt, 'sync_all', lambda *a: calls.append(('sync', a)), raising=False)
    monkeypatch.setattr(ops, 'import_module', lambda n: SimpleNamespace(launch=lambda *a: calls.append((n, a))))
    assert ops.moe_lora_align_block_size(*xs) is None
    assert calls == [('sync', (True,)), ('jittor_vllm.cuda_lora_moe_alignment', tuple(xs))]


@pytest.mark.parametrize('case,error', [
    ('backend', NotImplementedError), ('cpu', NotImplementedError), ('device', ValueError),
    ('routes_dtype', NotImplementedError), ('metadata_dtype', ValueError), ('stride', ValueError),
    ('rank', ValueError), ('zero_topk', ValueError), ('experts', NotImplementedError),
    ('slots', NotImplementedError), ('bool_slots', NotImplementedError),
    ('block_zero', ValueError), ('block_bool', ValueError), ('capacity_type', ValueError),
    ('capacity', ValueError), ('blocks', ValueError), ('rows', ValueError),
    ('output_size', ValueError), ('expert_size', ValueError), ('total_size', ValueError),
    ('enabled_size', ValueError), ('ids_size', ValueError), ('map_shape', ValueError),
    ('map_dtype', ValueError), ('overlap_routes', ValueError), ('overlap_outputs', ValueError),
    ('overlap_map', ValueError), ('overflow', ValueError),
])
def test_invalid_abi_never_writes_or_launches(monkeypatch, case, error):
    xs = args()
    monkeypatch.setattr(ops, '_native_cuda', lambda: case != 'backend')
    def refuse(*a): raise AssertionError('invalid ABI reached a write boundary')
    monkeypatch.setattr(ops.jt, 'sync_all', refuse, raising=False)
    monkeypatch.setattr(ops, 'import_module', refuse)
    if case == 'cpu': xs[0].is_cuda = False
    if case == 'device': xs[1].device = 'cuda:1'
    if case == 'routes_dtype': xs[0].dtype = 'float32'
    if case == 'metadata_dtype': xs[8].dtype = 'int64'
    if case == 'stride': xs[7].contiguous = False
    if case == 'rank': xs[0].shape = (6,)
    if case == 'zero_topk': xs[0].shape = (3, 0)
    if case == 'experts': xs[2] = 993
    if case == 'slots': xs[4] = 65
    if case == 'bool_slots': xs[4] = True
    if case == 'block_zero': xs[3] = 0
    if case == 'block_bool': xs[3] = True
    if case == 'capacity_type': xs[5] = 24.0
    if case == 'capacity': xs[5] = 23
    if case == 'blocks': xs[6] = 5
    if case == 'rows': xs[1].shape = (2,)
    if case == 'output_size': xs[7].shape = (47,)
    if case == 'expert_size': xs[8].shape = (11,)
    if case == 'total_size': xs[9].shape = (1,)
    if case == 'enabled_size': xs[10].shape = (1,)
    if case == 'ids_size': xs[11].shape = (2,)
    if case == 'map_shape': xs[12] = Tensor((7,), 'int32', 8000)
    if case == 'map_dtype': xs[12] = Tensor((8,), 'int64', 8000)
    if case == 'overlap_routes': xs[7].ptr = 1004
    if case == 'overlap_outputs': xs[8].ptr = 3012
    if case == 'overlap_map': xs[12] = Tensor((8,), 'int32', 3004)
    if case == 'overflow': xs[5] = 2147483647
    with pytest.raises(error): ops.moe_lora_align_block_size(*xs)


def test_foreign_binding_is_not_overwritten():
    op = object(); ns = SimpleNamespace(_ops={'moe_lora_align_block_size': op})
    with pytest.raises(TransactionConflict):
        register(SimpleNamespace(ops=SimpleNamespace(_namespaces={'_moe_C': ns})))
    assert ns._ops == {'moe_lora_align_block_size': op}
