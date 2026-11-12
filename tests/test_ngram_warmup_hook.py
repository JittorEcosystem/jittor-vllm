"""The compile-only warmup hook must not accumulate across V1 initializations."""

import sys
from types import ModuleType, SimpleNamespace
from uuid import uuid4

from jittor.compat.transaction import runtime_hook

from jittor_vllm.buffers import patch_compile_only_triton_warmup


def test_compile_only_warmup_is_idempotent_and_reversible(monkeypatch):
    calls = []

    def original(self, *args, **kwargs):
        calls.append(('compile', kwargs['warmup']))
        return 'compiled'

    def bridge(self, *args, **kwargs):
        calls.append(('bridge', kwargs['warmup']))
        return 'launched'

    bridge._jittor_orig = original

    class JITFunction:
        run = bridge

    class TritonWarmupTensor:
        pass

    for name in ('triton', 'triton.runtime', 'triton.runtime.jit'):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['triton.runtime.jit'].JITFunction = JITFunction
    module = SimpleNamespace(TritonWarmupTensor=TritonWarmupTensor)

    for _ in range(2):
        with runtime_hook(('ngram-warmup-test', uuid4().hex)) as hook:
            assert patch_compile_only_triton_warmup(module) is True
            installed = JITFunction.run
            assert installed._jittor_compile_only_warmup is True
            assert patch_compile_only_triton_warmup(module) is False
            assert JITFunction.run is installed
            assert JITFunction().run(TritonWarmupTensor(), grid=(1,),
                                     warmup=True) == 'compiled'
            assert JITFunction().run(1, grid=(1,), warmup=False) == 'launched'
            hook.rollback()
        assert JITFunction.run is bridge
        assert not hasattr(JITFunction, '_jittor_compile_only_warmup')

    assert calls == [('compile', True), ('bridge', False)] * 2
