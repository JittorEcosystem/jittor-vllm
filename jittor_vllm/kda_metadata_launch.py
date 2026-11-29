"""Preserve pinned KDA metadata/state gather kernels' non-PDL constexpr."""
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_MODULE_SHA256 = '7bea662e79cd2e402a22568cc3aeb80276cde3b2fd271b3c839c196fa7f7ee60'
_KERNELS = {
    '_get_aligned_state_indices_kernel': (
        '9b6c2d940a2d31f2fae97b9bcebe9f72258641d3658f3a91e7751cd2988c4123',
        ('block_table_ptr', 'seq_lens_ptr', 'state_indices_ptr', 'block_table_stride_0', 'block_table_stride_1', 'seq_lens_stride', 'state_indices_stride_0', 'state_indices_stride_1', 'num_requests', 'CACHE_BLOCK_SIZE', 'NUM_STATE_SLOTS', 'BLOCK_STATE_SLOTS', 'BLOCK_ROWS', 'launch_pdl'),
        ('block_table_ptr', 'seq_lens_ptr', 'state_indices_ptr'),
        ('block_table_stride_0', 'block_table_stride_1', 'seq_lens_stride', 'state_indices_stride_0', 'state_indices_stride_1', 'CACHE_BLOCK_SIZE', 'NUM_STATE_SLOTS', 'BLOCK_STATE_SLOTS', 'BLOCK_ROWS', 'launch_pdl')),
    '_stage_spec_decode_metadata_kernel': (
        'add42c66c2c7ae7f5e0abea246ead429cf466fe5919ac0cdbde8dbbd5bdbe8f2',
        ('state_indices_ptr', 'query_start_loc_ptr', 'num_accepted_tokens_ptr', 'staged_state_indices_ptr', 'staged_query_start_loc_ptr', 'staged_num_accepted_tokens_ptr', 'state_indices_stride_0', 'state_indices_stride_1', 'staged_state_indices_stride_0', 'staged_state_indices_stride_1', 'num_spec_decodes', 'batch_size', 'NUM_STATE_SLOTS', 'BLOCK_STATE_SLOTS', 'NULL_STATE_ID', 'BLOCK_ROWS', 'launch_pdl'),
        ('state_indices_ptr', 'query_start_loc_ptr', 'num_accepted_tokens_ptr', 'staged_state_indices_ptr', 'staged_query_start_loc_ptr', 'staged_num_accepted_tokens_ptr'),
        ('state_indices_stride_0', 'state_indices_stride_1', 'staged_state_indices_stride_0', 'staged_state_indices_stride_1', 'NUM_STATE_SLOTS', 'BLOCK_STATE_SLOTS', 'NULL_STATE_ID', 'BLOCK_ROWS', 'launch_pdl')),
}


_GATHER_MODULE_SHA256 = '5198bb6de6d91c583a5f65d926412a76ee04a06fa72aaba76eaf156b27cd0523'
_GATHER_KERNEL_SHA256 = '9fab98b8cc3859e568002f1a4a72a561d26621d17ae11927613cc9043bc3e826'
_GATHER_PARAMETERS = ('state_ptr', 'indices_ptr', 'has_initial_state_ptr', 'output_ptr',
                      'stride_state_batch', 'stride_indices', 'stride_has_initial_state',
                      'row_size', 'BLOCK_SIZE', 'launch_pdl')


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


class _KernelLaunch:
    """Keep metadata, math and launch options; bind false constexpr positionally."""
    def __init__(self, kernel, platform, tensors, writes_existing=False):
        self._kernel = kernel
        self._platform = platform
        self._tensors = tensors
        self._writes_existing = writes_existing

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def call(*args, **kwargs):
            signature = self._kernel.signature
            pdl = kwargs.get('launch_pdl', args[-1]
                             if len(args) == len(signature.parameters) else None)
            if (pdl is not False or not _native_cuda()
                    or self._platform.is_arch_support_pdl()):
                return launch(*args, **kwargs)
            kernel_kwargs = {k: v for k, v in kwargs.items()
                             if k in signature.parameters}
            options = {k: v for k, v in kwargs.items()
                       if k not in signature.parameters}
            bound = signature.bind(*args, **kernel_kwargs)
            if not all(isinstance(bound.arguments[name], jt.Var)
                       and bound.arguments[name].is_cuda
                       for name in self._tensors):
                return launch(*args, **kwargs)
            if self._writes_existing:
                # Staging writes caller-owned persistent buffers outside the lazy
                # graph. Finish pending readers before the original raw write.
                jt.sync_all()
            return launch(*bound.args, **bound.kwargs, **options)

        return call


def patch_kda_metadata_launch(module):
    kernels = {name: getattr(module, name, None) for name in _KERNELS}
    if all(isinstance(kernel, _KernelLaunch) for kernel in kernels.values()):
        return False
    if all(kernel is None for kernel in kernels.values()):
        return False
    # Validate both boundaries before installing either owned replacement.
    if hashlib.sha256(inspect.getsource(module).encode()).hexdigest() != _MODULE_SHA256:
        raise RuntimeError('vLLM KDA metadata kernel source/signature changed')
    for name, (source_hash, parameters, tensors, constexpr) in _KERNELS.items():
        kernel = kernels[name]
        signature = getattr(kernel, 'signature', None)
        fn = getattr(kernel, 'fn', None)
        if (isinstance(kernel, _KernelLaunch)
                or not isinstance(signature, inspect.Signature)
                or not callable(fn)
                or signature != inspect.signature(fn)
                or tuple(signature.parameters) != parameters
                or any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                       or p.default is not inspect.Parameter.empty
                       for p in signature.parameters.values())
                or any(signature.parameters[key].annotation is not module.tl.constexpr
                       for key in constexpr)
                or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != source_hash):
            raise RuntimeError('vLLM KDA metadata kernel source/signature changed')
    for name, kernel in kernels.items():
        set_attr(module, name, _KernelLaunch(kernel, module.current_platform,
                                            _KERNELS[name][2],
                                            name == '_stage_spec_decode_metadata_kernel'))
    return True


def patch_gather_initial_states_launch(module):
    kernel = getattr(module, '_gather_initial_states_kernel', None)
    if kernel is None or isinstance(kernel, _KernelLaunch):
        return False
    signature = getattr(kernel, 'signature', None)
    fn = getattr(kernel, 'fn', None)
    if (not isinstance(signature, inspect.Signature)
            or not callable(fn)
            or signature != inspect.signature(fn)
            or tuple(signature.parameters) != _GATHER_PARAMETERS
            or any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                   or p.default is not inspect.Parameter.empty
                   for p in signature.parameters.values())
            or any(signature.parameters[name].annotation is not module.tl.constexpr
                   for name in _GATHER_PARAMETERS[-3:])
            or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
            != _GATHER_KERNEL_SHA256
            or hashlib.sha256(inspect.getsource(module).encode()).hexdigest()
            != _GATHER_MODULE_SHA256):
        raise RuntimeError('vLLM gather initial states kernel source/signature changed')
    # The upstream helper allocates fresh output: no caller storage is overwritten.
    set_attr(module, '_gather_initial_states_kernel',
             _KernelLaunch(kernel, module.current_platform, _GATHER_PARAMETERS[:4]))
    return True


PATCHES = {
    'vllm.models.kimi_k3.nvidia.kda_metadata': patch_kda_metadata_launch,
    'vllm.model_executor.layers.mamba.ops.gather_initial_states': patch_gather_initial_states_launch,
}
