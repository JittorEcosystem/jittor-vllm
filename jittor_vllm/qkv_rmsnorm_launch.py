"""Preserve the pinned Q/KV RMSNorm kernel's non-PDL constexpr at its launch boundary."""
import inspect

import jittor as jt

from ._guards import NonPdlKernelLaunch, native_cuda, patch_non_pdl_triton_kernel

_MODULE_SHA256 = 'abc078b15d5ef04494916be97b3cf7a828aa103c420e7cbc3c9d2ff777e6595b'
_KERNEL_SHA256 = 'f041a9614899f9c736a18ec0cace3d5a09a59f2fd91caae14c6da81116c9d8f4'
_PARAMETERS = ('q_ptr', 'q_out_ptr', 'q_weight_ptr', 'q_in_stride',
               'q_out_stride', 'kv_ptr', 'kv_out_ptr', 'kv_weight_ptr',
               'kv_in_stride', 'kv_out_stride', 'eps', 'Q_SIZE', 'KV_SIZE',
               'BLOCK_SIZE', 'launch_pdl')
_TENSOR_PARAMETERS = ('q_ptr', 'q_out_ptr', 'q_weight_ptr',
                      'kv_ptr', 'kv_out_ptr', 'kv_weight_ptr')


def _native_cuda():
    return native_cuda(jt)


class _KernelLaunch(NonPdlKernelLaunch):
    """Module-owned wrapper class for the pinned Q/KV RMSNorm Triton kernel."""


def patch_qkv_rmsnorm_launch(module):
    return patch_non_pdl_triton_kernel(
        module,
        attr_name='_fused_q_kv_rmsnorm_kernel',
        parameters=_PARAMETERS,
        constexpr_tail=4,
        tensor_parameters=_TENSOR_PARAMETERS,
        module_sha256=_MODULE_SHA256,
        kernel_sha256=_KERNEL_SHA256,
        label='vLLM fused Q/KV RMSNorm kernel',
        native_cuda_fn=lambda: _native_cuda(),
        wrapper_cls=_KernelLaunch,
        var_type_fn=lambda: jt.Var,
    )


PATCHES = {
    'vllm.models.common.ops.fused_qk_rmsnorm': patch_qkv_rmsnorm_launch,
}
