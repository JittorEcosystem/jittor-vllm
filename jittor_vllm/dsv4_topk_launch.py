"""Preserve the pinned DSV4 kernel's non-PDL constexpr at its launch boundary."""
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_MODULE_SHA256 = '7782e598fe8515f8dfa3141cd74612cf131f7c60759ddf18bb3cadbbbe65b090'
_KERNEL_SHA256 = '1776a4afcd7f21254bc7955a91667a78c0b972e49e567a9c71caa55d51d6fc0e'
_PARAMETERS = ('gating_output_ptr', 'correction_bias_ptr', 'topk_weights_ptr',
               'topk_ids_ptr', 'routed_scaling_factor', 'NUM_EXPERTS',
               'BLOCK_N', 'launch_pdl')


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
                       for name in _PARAMETERS[:4]):
                return launch(*args, **kwargs)
            return launch(*bound.args, **bound.kwargs, **options)

        return call


def patch_dsv4_launch(module):
    kernel = getattr(module, '_dsv4_topk_kernel', None)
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
                   for name in _PARAMETERS[-3:])
            or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
            != _KERNEL_SHA256
            or hashlib.sha256(inspect.getsource(module).encode()).hexdigest()
            != _MODULE_SHA256):
        raise RuntimeError('vLLM DSV4 TopK kernel source/signature changed')
    set_attr(module, '_dsv4_topk_kernel', _KernelLaunch(kernel, module.current_platform))
    return True


PATCHES = {
    'vllm.model_executor.layers.fused_moe.router.dsv4_topk': patch_dsv4_launch,
}
