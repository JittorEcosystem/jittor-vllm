"""vLLM-only metadata placement and LoRA kernel argument binding."""
from types import SimpleNamespace
from uuid import uuid4

import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm.lora import patch_lora_kernel_meta, patch_lora_shrink, patch_lora_expand


def test_metadata_uses_cpu_only_for_cuda_and_preserves_return_and_owner():
    calls = []
    class Meta:
        def prepare_tensors(self, token_lora_mapping):
            calls.append(token_lora_mapping)
            return 'prepared'
    original = Meta.prepare_tensors
    cpu = SimpleNamespace(device=SimpleNamespace(type='cpu'))
    cuda = SimpleNamespace(device=SimpleNamespace(type='cuda'), cpu=lambda: cpu)
    module = SimpleNamespace(LoRAKernelMeta=Meta)
    with runtime_hook(('lora-meta-test', uuid4().hex)) as hook:
        assert patch_lora_kernel_meta(module)
        installed = Meta.prepare_tensors
        assert not patch_lora_kernel_meta(module)
        assert Meta.prepare_tensors is installed
        assert Meta().prepare_tensors(cuda) == 'prepared'
        assert Meta().prepare_tensors(cpu) == 'prepared'
        assert calls == [cpu, cpu]
        hook.rollback()
    assert Meta.prepare_tensors is original
    assert not hasattr(Meta, '_jittor_cpu_lora_mapping')


def test_metadata_unknown_signature_is_rejected_before_mutation():
    class Meta:
        def prepare_tensors(self, token_lora_mapping, new_required):
            pass
    original = Meta.prepare_tensors
    with pytest.raises(RuntimeError, match='signature'):
        patch_lora_kernel_meta(SimpleNamespace(LoRAKernelMeta=Meta))
    assert Meta.prepare_tensors is original
    assert not hasattr(Meta, '_jittor_cpu_lora_mapping')


@pytest.mark.parametrize('patch,name', [
    (patch_lora_shrink, '_lora_shrink_kernel'),
    (patch_lora_expand, '_lora_expand_kernel'),
])
def test_pdl_false_is_bound_as_kernel_argument_and_true_is_rejected(patch, name):
    calls = []
    def kernel_fn(x, launch_pdl):
        pass
    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return 'launched'
    kernel = SimpleNamespace(fn=kernel_fn, run=original)
    module = SimpleNamespace(**{name: kernel})
    with runtime_hook(('lora-launch-test', uuid4().hex)) as hook:
        assert patch(module)
        installed = kernel.run
        assert not patch(module)
        assert kernel.run is installed
        assert kernel.run('x', launch_pdl=False, grid=(1,), warmup=False) == 'launched'
        assert calls == [(('x', False), {'grid': (1,), 'warmup': False})]
        assert kernel.run('x', False, grid=(1,)) == 'launched'
        for args, kw in [(('x',), {'launch_pdl': True}), (('x', True), {})]:
            with pytest.raises(RuntimeError, match='does not support PDL'):
                kernel.run(*args, **kw)
        with pytest.raises(RuntimeError, match='arguments'):
            kernel.run(launch_pdl=False)
        assert len(calls) == 2
        hook.rollback()
    assert kernel.run is original
    assert not hasattr(kernel, '_jittor_lora_launch_pdl')


def test_changed_kernel_signature_is_rejected_without_installation():
    def kernel_fn(x, new_parameter):
        pass
    original = lambda *a, **kw: None
    kernel = SimpleNamespace(fn=kernel_fn, run=original)
    with pytest.raises(RuntimeError, match='signature'):
        patch_lora_shrink(SimpleNamespace(_lora_shrink_kernel=kernel))
    assert kernel.run is original
