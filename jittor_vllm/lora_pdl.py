"""Reject unsupported PDL only at the two pinned private LoRA launchers."""
from functools import wraps
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_SOURCES = {
    '_lora_expand_kernel': ('2a45f9cf878bb2de86bee8d34f2714a6bc3a86e2074b0182d464a4fae8f59e9d',
                            '13fe70c2fccbad21c7a67f502eb771ab9277ea80c9bbd231b163955a3f319749'),
    '_lora_shrink_kernel': ('7f9eaabb4bdac93252cd7a6c8ac6350eb26eff63e363c20bef463655bc974fd3',
                            '2006805ab0de77f722482e4ee1e70e21f2e453570b917161c3fe45a24c7d8ce2'),
}
_MARKER = '_jittor_lora_pdl_refusal'


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def _patch(module, name):
    kernel = getattr(module, name)
    if getattr(kernel, _MARKER, False):
        return False
    fn = kernel.fn
    signature = inspect.signature(fn)
    parameters = tuple(signature.parameters)
    expected_module, expected_kernel = _SOURCES[name]
    if (not parameters or parameters[-1] != 'launch_pdl'
            or signature.parameters['launch_pdl'].default is not inspect.Parameter.empty
            or hashlib.sha256(inspect.getsource(module).encode()).hexdigest() != expected_module
            or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != expected_kernel):
        raise RuntimeError('vLLM LoRA PDL kernel source/signature changed')
    original = kernel.run

    @wraps(original)
    def run(*args, **kwargs):
        if _native_cuda() and (
                bool(kwargs.get('launch_pdl', False))
                or (len(args) >= len(parameters) and bool(args[len(parameters)-1]))):
            raise RuntimeError('Jittor LoRA Triton bridge does not support PDL')
        # Current Core owns argument binding. Preserve false/default calls,
        # all launcher options and tensors without CPU copies or synchronization.
        return original(*args, **kwargs)

    set_attr(kernel, 'run', run)
    set_attr(kernel, _MARKER, True)
    return True


def patch_expand(module):
    return _patch(module, '_lora_expand_kernel')


def patch_shrink(module):
    return _patch(module, '_lora_shrink_kernel')


PATCHES = {
    'vllm.lora.ops.triton_ops.lora_expand_op': patch_expand,
    'vllm.lora.ops.triton_ops.lora_shrink_op': patch_shrink,
}
