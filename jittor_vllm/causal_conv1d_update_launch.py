"""Preserve the pinned Mamba update kernel's non-PDL launch binding."""
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_MODULE_SHA256 = '044d005cfe59fd0818ed421274e04f3e8dd679b8cdb64fca9f4422f2643484b2'
_KERNEL_SHA256 = 'f8dcae253740970b050e85470adf89402600f8a087baa37f07a2a2eaa9e4998a'
_PARAMETERS = ('x_ptr', 'w_ptr', 'bias_ptr', 'conv_state_ptr', 'conv_state_indices_ptr', 'num_accepted_tokens_ptr', 'query_start_loc_ptr', 'block_idx_last_scheduled_token', 'initial_state_idx', 'o_ptr', 'batch', 'dim', 'seqlen', 'state_len', 'num_cache_lines', 'stride_x_seq', 'stride_x_dim', 'stride_x_token', 'stride_w_dim', 'stride_w_width', 'stride_conv_state_seq', 'stride_conv_state_dim', 'stride_conv_state_tok', 'stride_state_indices', 'stride_o_seq', 'stride_o_dim', 'stride_o_token', 'null_block_id', 'HAS_BIAS', 'KERNEL_WIDTH', 'SILU_ACTIVATION', 'IS_VARLEN', 'IS_APC_ENABLED', 'IS_SPEC_DECODING', 'NP2_STATELEN', 'HAS_NULL_BLOCK', 'BLOCK_N', 'launch_pdl')
_CONSTEXPR = ('dim', 'seqlen', 'state_len', 'stride_x_seq', 'stride_x_dim', 'stride_w_dim', 'stride_w_width', 'stride_conv_state_seq', 'stride_conv_state_dim', 'stride_conv_state_tok', 'stride_state_indices', 'stride_o_seq', 'stride_o_dim', 'null_block_id', 'HAS_BIAS', 'KERNEL_WIDTH', 'SILU_ACTIVATION', 'IS_VARLEN', 'IS_APC_ENABLED', 'IS_SPEC_DECODING', 'NP2_STATELEN', 'HAS_NULL_BLOCK', 'BLOCK_N', 'launch_pdl')
_TENSORS = ('x_ptr', 'w_ptr', 'conv_state_ptr', 'o_ptr')
_OPTIONAL_TENSORS = ('bias_ptr', 'conv_state_indices_ptr', 'num_accepted_tokens_ptr',
                     'query_start_loc_ptr', 'block_idx_last_scheduled_token', 'initial_state_idx')


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def _finish_readers():
    jt.sync_all()


class _KernelLaunch:
    def __init__(self, kernel, platform):
        self._kernel, self._platform = kernel, platform

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def call(*args, **kwargs):
            if (kwargs.get('launch_pdl') is not False or not _native_cuda()
                    or self._platform.is_arch_support_pdl()):
                return launch(*args, **kwargs)
            signature = self._kernel.signature
            kernel_kwargs = {k: v for k, v in kwargs.items() if k in signature.parameters}
            options = {k: v for k, v in kwargs.items() if k not in signature.parameters}
            bound = signature.bind(*args, **kernel_kwargs)
            tensors = [bound.arguments[name] for name in _TENSORS]
            tensors += [bound.arguments[name] for name in _OPTIONAL_TENSORS
                        if bound.arguments[name] is not None]
            if not all(isinstance(tensor, jt.Var) and tensor.is_cuda for tensor in tensors):
                return launch(*args, **kwargs)
            # Indexed/cloned readers can remain lazy when this kernel writes
            # the original input/output and convolution state externally.
            _finish_readers()
            return launch(*bound.args, **bound.kwargs, **options)

        return call


def patch_causal_conv1d_update_launch(module):
    kernel = getattr(module, '_causal_conv1d_update_kernel', None)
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
                   for name in _CONSTEXPR)
            or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != _KERNEL_SHA256
            or hashlib.sha256(inspect.getsource(module).encode()).hexdigest() != _MODULE_SHA256):
        raise RuntimeError('vLLM causal conv1d update kernel source/signature changed')
    set_attr(module, '_causal_conv1d_update_kernel', _KernelLaunch(kernel, module.current_platform))
    return True


PATCHES = {
    'vllm.model_executor.layers.mamba.ops.causal_conv1d': patch_causal_conv1d_update_launch,
}
