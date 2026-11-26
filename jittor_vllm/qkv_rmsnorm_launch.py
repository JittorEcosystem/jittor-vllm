"""Preserve the pinned Q/KV RMSNorm kernel's non-PDL constexpr at its launch boundary."""
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_MODULE_SHA256 = 'abc078b15d5ef04494916be97b3cf7a828aa103c420e7cbc3c9d2ff777e6595b'
_KERNEL_SHA256 = 'f041a9614899f9c736a18ec0cace3d5a09a59f2fd91caae14c6da81116c9d8f4'
_PARAMETERS = ('q_ptr', 'q_out_ptr', 'q_weight_ptr', 'q_in_stride',
               'q_out_stride', 'kv_ptr', 'kv_out_ptr', 'kv_weight_ptr',
               'kv_in_stride', 'kv_out_stride', 'eps', 'Q_SIZE', 'KV_SIZE',
               'BLOCK_SIZE', 'launch_pdl')
_TENSOR_PARAMETERS = ('q_ptr', 'q_out_ptr', 'q_weight_ptr',
                      'kv_ptr', 'kv_out_ptr', 'kv_weight_ptr')


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


class _KernelLaunch:
    """Delegate a fixed vLLM JIT handle; preserve its actual false constexpr.

    The public bridge drops a launch_pdl keyword even when it is a kernel
    parameter. Passing original bound kernel arguments positionally avoids
    that collision without changing the kernel, grid, options or value.
    """
    def __init__(self, kernel, platform):
        self._kernel = kernel
        self._platform = platform

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def call(*args, **kwargs):
            if (kwargs.get('launch_pdl') is not False or not _native_cuda()
                    or self._platform.is_arch_support_pdl()):
                return launch(*args, **kwargs)
            signature = self._kernel.signature
            kernel_kwargs = {k: v for k, v in kwargs.items()
                             if k in signature.parameters}
            options = {k: v for k, v in kwargs.items()
                       if k not in signature.parameters}
            bound = signature.bind(*args, **kernel_kwargs)
            if not all(isinstance(bound.arguments[name], jt.Var)
                       and bound.arguments[name].is_cuda
                       for name in _TENSOR_PARAMETERS):
                return launch(*args, **kwargs)
            return launch(*bound.args, **bound.kwargs, **options)

        return call


def patch_qkv_rmsnorm_launch(module):
    kernel = getattr(module, '_fused_q_kv_rmsnorm_kernel', None)
    if kernel is None or isinstance(kernel, _KernelLaunch):
        return False
    signature = getattr(kernel, 'signature', None)
    fn = getattr(kernel, 'fn', None)
    if (not isinstance(signature, inspect.Signature)
            or not callable(fn)
            or signature != inspect.signature(fn)
            or tuple(signature.parameters) != _PARAMETERS
            or any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                   or p.default is not inspect.Parameter.empty
                   for p in signature.parameters.values())
            or any(signature.parameters[name].annotation is not module.tl.constexpr
                   for name in _PARAMETERS[-4:])
            or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
            != _KERNEL_SHA256
            or hashlib.sha256(inspect.getsource(module).encode()).hexdigest()
            != _MODULE_SHA256):
        raise RuntimeError('vLLM fused Q/KV RMSNorm kernel source/signature changed')
    set_attr(module, '_fused_q_kv_rmsnorm_kernel', _KernelLaunch(kernel, module.current_platform))
    return True


PATCHES = {
    'vllm.models.common.ops.fused_qk_rmsnorm': patch_qkv_rmsnorm_launch,
}
