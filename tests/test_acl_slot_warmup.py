"""ACL provider control/metadata checks; tensors are explicit CPU doubles."""
import hashlib
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

from jittor.compat.transaction import runtime_hook
from jittor_vllm import acl_slot_warmup as slots, buffers


@pytest.fixture
def control(tmp_path, monkeypatch):
    import jittor as jt
    import torch
    from jittor_vllm.acl_greedy import FLAG
    for name, value in {FLAG: '1', 'JT_BACKEND': 'acl', 'JITTOR_VLLM_PLATFORM': 'acl',
                        'VLLM_USE_V2_MODEL_RUNNER': '0',
                        'VLLM_ENABLE_V1_MULTIPROCESSING': '0'}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('JITTOR_VLLM_SERVE', raising=False)
    monkeypatch.setattr(buffers, '_acl_active', lambda _: True)
    module = ModuleType('vllm.v1.worker.block_table')
    path = tmp_path / 'block_table.py'
    # An explicit control-flow fixture, not a claim of actual vLLM source.
    source = '''from dataclasses import dataclass
class ComputeSlotMappingKernel:
    @dataclass(frozen=True)
    class CompileKey:
        kv_cache_block_size: int = 32
        blocks_per_kv_block: int = 1
        total_cp_world_size: int = 1
        total_cp_rank: int = 0
        cp_kv_cache_interleave_size: int = 1
        block_table_stride: int = 16
        block_size: int = 16
    kernel = staticmethod(lambda: None)
    def compile(self, compile_key):
        warmup = getattr(self.kernel, "warmup", None)
        assert warmup is not None
_COMPUTE_SLOT_MAPPING_KERNEL = ComputeSlotMappingKernel()
PAD_SLOT_ID = -1
'''
    path.write_text(source)
    module.__file__ = str(path)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(source, str(path), 'exec'), vars(module))
    monkeypatch.setattr(slots, 'SOURCE_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    events = []

    class Tensor:
        def __init__(self, array):
            self.array = np.array(array, copy=True)
        def to(self, device):
            events.append(('to', device))
            return self
        def copy_(self, value):
            events.append('copy')
            self.array[...] = value.array
            return self
        def cpu(self):
            events.append('readback')
            return self
        def numpy(self):
            return self.array
    monkeypatch.setattr(torch, 'int64', 'int64', raising=False)
    monkeypatch.setattr(torch, 'from_numpy', lambda a: Tensor(a), raising=False)
    monkeypatch.setattr(torch, 'empty', lambda shape, **kw: Tensor(np.zeros(shape, dtype=np.int64)), raising=False)
    platform = ModuleType('jittor_vllm.acl_platform')
    platform.device_identity = lambda: {'user_device': 1}
    def identity(value):
        events.append('sync+identity')
        return {'user_device': 1, 'physical_device': 6, 'backend': 'acl'}
    platform.tensor_identity = identity
    monkeypatch.setitem(sys.modules, platform.__name__, platform)
    with runtime_hook('slot-warmup-test') as tx:
        slots.patch_slot_warmup(module)
        yield NS(module=module, path=path, kernel=module._COMPUTE_SLOT_MAPPING_KERNEL,
                 key=module.ComputeSlotMappingKernel.CompileKey(), events=events,
                 platform=platform, Tensor=Tensor)
        tx.rollback()


def test_selected_provider_warms_and_validates_actual_path(control, capsys):
    assert control.kernel.compile(control.key) is None
    assert control.events == [('to', 'cuda:1'), 'copy', 'sync+identity', 'readback']
    assert 'ACL_SLOT_MAPPING_WARMUP' in capsys.readouterr().out


@pytest.mark.parametrize('blocks', [1, 2, 4])
def test_runtime_and_warmup_share_host_formula(control, blocks):
    key = replace(control.key, blocks_per_kv_block=blocks)
    control.kernel.compile(key)
    size = 32 // blocks  # Key.block_size=16 is only a specialization representative.
    target = control.Tensor(np.zeros(4, dtype=np.int64))
    slots.stage_slots(np.array([[2, 5]], np.int32), [2], [0, 3],
                      [0, size - 1, size], size, 4, -1, target, 'cuda:1')
    np.testing.assert_array_equal(target.numpy(), [2 * size, 3 * size - 1, 5 * size, -1])


@pytest.mark.parametrize('field,value', [('total_cp_world_size', 2),
    ('total_cp_rank', 1), ('blocks_per_kv_block', 3), ('block_size', 0),
    ('block_table_stride', -1), ('kv_cache_block_size', True)])
def test_unsupported_key_fails_before_transfer(control, field, value):
    with pytest.raises((ValueError, NotImplementedError)):
        control.kernel.compile(replace(control.key, **{field: value}))
    assert control.events == []


def test_missing_mode_does_not_skip_warmup(control, monkeypatch):
    monkeypatch.delenv('JITTOR_VLLM_ACL_GREEDY_ENGINE')
    with pytest.raises(RuntimeError, match='explicit'):
        control.kernel.compile(control.key)
    assert control.events == []


def test_source_change_rejected(control):
    control.path.write_text(control.path.read_text() + '# changed\n')
    with pytest.raises(RuntimeError, match='source/provider'):
        control.kernel.compile(control.key)
    assert control.events == []


def test_wrong_key_or_receiver_rejected(control):
    with pytest.raises(RuntimeError, match='receiver/key'):
        control.kernel.compile(NS(**vars(control.key)))
    control.module._COMPUTE_SLOT_MAPPING_KERNEL = object()
    with pytest.raises(RuntimeError, match='source/provider'):
        control.kernel.compile(control.key)
    assert control.events == []


def test_device_failure_is_not_warmup_pass(control):
    def fail(_):
        raise RuntimeError('not on ACL')
    control.platform.tensor_identity = fail
    with pytest.raises(RuntimeError, match='not on ACL'):
        control.kernel.compile(control.key)
    assert 'readback' not in control.events


def test_replaced_callable_code_rejected(control):
    original = control.kernel.compile.__wrapped__
    original.__code__ = (lambda self, key: None).__code__
    with pytest.raises(RuntimeError, match='source/provider|callable'):
        control.kernel.compile(control.key)
    assert control.events == []


def test_wrong_result_is_not_warmup_pass(control, monkeypatch):
    monkeypatch.setattr(slots, 'stage_slots', lambda *a: None)
    with pytest.raises(RuntimeError, match='incorrect mapping'):
        control.kernel.compile(control.key)


def test_cuda_delegates_to_original_unchanged(control, monkeypatch):
    monkeypatch.setattr(buffers, '_acl_active', lambda _: False)
    # Fixture's original error proves the wrapper did not manufacture a provider.
    with pytest.raises(AssertionError):
        control.kernel.compile(control.key)
    assert control.events == []
