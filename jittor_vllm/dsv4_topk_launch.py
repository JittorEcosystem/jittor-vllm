"""Preserve the pinned DSV4 kernel's non-PDL constexpr at its launch boundary."""
import inspect

import jittor as jt

from ._guards import NonPdlKernelLaunch, native_cuda, patch_non_pdl_triton_kernel

_MODULE_SHA256 = '7782e598fe8515f8dfa3141cd74612cf131f7c60759ddf18bb3cadbbbe65b090'
_KERNEL_SHA256 = '1776a4afcd7f21254bc7955a91667a78c0b972e49e567a9c71caa55d51d6fc0e'
_PARAMETERS = ('gating_output_ptr', 'correction_bias_ptr', 'topk_weights_ptr',
               'topk_ids_ptr', 'routed_scaling_factor', 'NUM_EXPERTS',
               'BLOCK_N', 'launch_pdl')


def _native_cuda():
    return native_cuda(jt)


class _KernelLaunch(NonPdlKernelLaunch):
    """Module-owned wrapper class for the pinned DSV4 TopK Triton kernel."""


def patch_dsv4_launch(module):
    return patch_non_pdl_triton_kernel(
        module,
        attr_name='_dsv4_topk_kernel',
        parameters=_PARAMETERS,
        constexpr_tail=3,
        tensor_parameters=_PARAMETERS[:4],
        module_sha256=_MODULE_SHA256,
        kernel_sha256=_KERNEL_SHA256,
        label='vLLM DSV4 TopK kernel',
        native_cuda_fn=lambda: _native_cuda(),
        wrapper_cls=_KernelLaunch,
        var_type_fn=lambda: jt.Var,
    )


PATCHES = {
    'vllm.model_executor.layers.fused_moe.router.dsv4_topk': patch_dsv4_launch,
}
