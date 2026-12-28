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


from ._guards import (
    NonPdlKernelLaunch,
    native_cuda,
    patch_non_pdl_triton_kernel,
    verify_triton_kernel_contract,
)


def _native_cuda():
    return native_cuda(jt)


class _KernelLaunch(NonPdlKernelLaunch):
    """Module-owned wrapper class for the pinned KDA Triton kernels."""


def _wrap_kda_kernel(kernel, platform, tensors, writes_existing=False):
    return _KernelLaunch(
        kernel,
        platform,
        tensors,
        native_cuda_fn=lambda: _native_cuda(),
        writes_existing=writes_existing,
        accept_positional_pdl=True,
        sync_fn=lambda: jt.sync_all(),
        var_type_fn=lambda: jt.Var,
    )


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
        if isinstance(kernel, _KernelLaunch):
            raise RuntimeError('vLLM KDA metadata kernel source/signature changed')
        verify_triton_kernel_contract(
            kernel,
            module=module,
            parameters=parameters,
            constexpr_names=constexpr,
            kernel_sha256=source_hash,
            label='vLLM KDA metadata kernel',
        )
    for name, kernel in kernels.items():
        set_attr(module, name, _wrap_kda_kernel(
            kernel, module.current_platform, _KERNELS[name][2],
            writes_existing=(name == '_stage_spec_decode_metadata_kernel'),
        ))
    return True


def patch_gather_initial_states_launch(module):
    # The upstream helper allocates fresh output: no caller storage is overwritten.
    return patch_non_pdl_triton_kernel(
        module,
        attr_name='_gather_initial_states_kernel',
        parameters=_GATHER_PARAMETERS,
        constexpr_tail=3,
        tensor_parameters=_GATHER_PARAMETERS[:4],
        module_sha256=_GATHER_MODULE_SHA256,
        kernel_sha256=_GATHER_KERNEL_SHA256,
        label='vLLM gather initial states kernel',
        native_cuda_fn=lambda: _native_cuda(),
        wrapper_cls=_KernelLaunch,
        writes_existing=False,
        accept_positional_pdl=True,
        sync_fn=lambda: jt.sync_all(),
        var_type_fn=lambda: jt.Var,
    )


_RECURRENT_MODULE_SHA256 = 'bffe3fc24af947695fd278e62298eec7e00d89db1bbcc405bcb1768f4bc9af54'
_RECURRENT_KERNEL_SHA256 = '3f4c2bfbad2c45467a2e7f8a6d37bc4a6107bbe5e40312d6636c5f2911d31114'
_RECURRENT_PARAMETERS = ('q', 'k', 'v', 'g', 'beta', 'A_log', 'dt_bias', 'out', 'state', 'cu_seqlens', 'state_indices', 'num_accepted_tokens', 'lower_bound', 'scale', 'N', 'T', 'H', 'K', 'V', 'BK', 'BV', 'stride_qkv_token', 'stride_g_token', 'stride_beta_token', 'stride_out_token', 'stride_state_token', 'stride_indices_seq', 'IS_SPEC_DECODING', 'USE_QK_L2NORM_IN_KERNEL', 'USE_GATE_IN_KERNEL', 'APPLY_BETA_SIGMOID', 'HAS_DT_BIAS', 'USE_LOWER_BOUND', 'num_stages', 'launch_pdl')
_RECURRENT_CONSTEXPR = ('scale', 'H', 'K', 'V', 'BK', 'BV', 'stride_qkv_token', 'stride_g_token', 'stride_out_token', 'stride_state_token', 'stride_indices_seq', 'IS_SPEC_DECODING', 'USE_QK_L2NORM_IN_KERNEL', 'USE_GATE_IN_KERNEL', 'APPLY_BETA_SIGMOID', 'HAS_DT_BIAS', 'USE_LOWER_BOUND', 'num_stages', 'launch_pdl')
_RECURRENT_TENSORS = ('q', 'k', 'v', 'g', 'beta', 'out', 'state', 'cu_seqlens', 'state_indices')
_RECURRENT_OPTIONAL = ('A_log', 'dt_bias', 'num_accepted_tokens')
_RECURRENT_HEURISTIC_SHA256 = {'IS_SPEC_DECODING': '4cf81bc9b45ae764fd9bf0cc694e0bafd0c12c6cbfe493c7a8097e32916c893a', 'HAS_DT_BIAS': '615da40c9a1da346285f606a7ee54a33281ec0fcc47ce0f663fd3dc32d3f1ee7', 'USE_LOWER_BOUND': '75c1f06d3c432c735cd0df1c165a5a56751d2c9c01a8139dbc13c3195e7f5fe5'}
_PACKED_RECURRENT_KERNEL_SHA256 = '95c9c810caaf7fc5e5d0b0e1f526a47bc3e6f430588504e9a544680191c33628'
_PACKED_RECURRENT_PARAMETERS = ('mixed_qkv', 'raw_g', 'raw_beta', 'A_log', 'dt_bias', 'out', 'state', 'state_indices', 'lower_bound', 'scale', 'stride_mixed_token', 'stride_g_token', 'stride_beta_token', 'stride_state_token', 'stride_state_indices', 'H', 'K', 'V', 'BK', 'BV', 'SOFTPLUS_THRESHOLD', 'USE_LOWER_BOUND', 'launch_pdl')
_PACKED_RECURRENT_CONSTEXPR = ('scale', 'stride_mixed_token', 'stride_g_token', 'stride_state_token', 'H', 'K', 'V', 'BK', 'BV', 'SOFTPLUS_THRESHOLD', 'USE_LOWER_BOUND', 'launch_pdl')
_PACKED_RECURRENT_TENSORS = ('mixed_qkv', 'raw_g', 'raw_beta', 'A_log', 'dt_bias', 'out', 'state', 'state_indices')


class _RecurrentLaunch:
    """Rebind after original heuristics; preserve the two num_stages roles."""
    def __init__(self, kernel, platform):
        self._kernel = kernel
        self._platform = platform

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def run(self, *args, grid=None, warmup=False, **kwargs):
        # Restrict this workaround to the pinned caller's keyword stage option.
        # A positional-only stage would retain Native's default compiler option.
        if (warmup or kwargs.get('launch_pdl') is not False
                or 'num_stages' not in kwargs or not _native_cuda()
                or self._platform.is_arch_support_pdl()):
            return self._kernel.run(*args, grid=grid, warmup=warmup, **kwargs)
        signature = self._kernel.signature
        parameters = {k: v for k, v in kwargs.items() if k in signature.parameters}
        options = {k: v for k, v in kwargs.items() if k not in signature.parameters}
        bound = signature.bind(*args, **parameters)
        tensors = [bound.arguments[name] for name in _RECURRENT_TENSORS]
        tensors += [bound.arguments[name] for name in _RECURRENT_OPTIONAL
                    if bound.arguments[name] is not None]
        if not all(isinstance(t, jt.Var) and t.is_cuda for t in tensors):
            return self._kernel.run(*args, grid=grid, warmup=warmup, **kwargs)
        # The bridge extracts this keyword into compiler options before binding
        # the positional constexpr. Preserve the original value in both places.
        options['num_stages'] = kwargs['num_stages']
        options['launch_pdl'] = kwargs['launch_pdl']
        # The original kernel updates caller-owned recurrent state and output.
        jt.sync_all()
        return self._kernel.run(*bound.args, **bound.kwargs,
                                grid=grid, warmup=warmup, **options)


def patch_kda_recurrent_launch(module):
    original = getattr(module, 'fused_recurrent_kda_fwd_kernel', None)
    packed = getattr(module, 'fused_recurrent_kda_packed_decode_kernel', None)
    if original is None and packed is None:
        return False
    if (isinstance(getattr(original, 'fn', None), _RecurrentLaunch)
            and isinstance(packed, _KernelLaunch)):
        return False
    if (isinstance(getattr(original, 'fn', None), _RecurrentLaunch)
            or isinstance(packed, _KernelLaunch)):
        raise RuntimeError('vLLM recurrent KDA kernel source/signature changed')
    kernel = getattr(original, 'fn', None)
    heuristics = getattr(original, 'values', None)
    _, fn = verify_triton_kernel_contract(
        kernel,
        module=module,
        parameters=_RECURRENT_PARAMETERS,
        constexpr_names=_RECURRENT_CONSTEXPR,
        kernel_sha256=_RECURRENT_KERNEL_SHA256,
        label='vLLM recurrent KDA kernel',
        verify_source=False,
        precheck_before_constexpr=lambda: (
            tuple(getattr(original, 'arg_names', ())) == _RECURRENT_PARAMETERS
        ),
    )
    if (not isinstance(heuristics, dict)
            or tuple(heuristics) != ('IS_SPEC_DECODING', 'HAS_DT_BIAS', 'USE_LOWER_BOUND')
            or any(not callable(v) or hashlib.sha256(inspect.getsource(v).encode()).hexdigest()
                   != _RECURRENT_HEURISTIC_SHA256[n] for n, v in heuristics.items())
            or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != _RECURRENT_KERNEL_SHA256
            or hashlib.sha256(inspect.getsource(module).encode()).hexdigest() != _RECURRENT_MODULE_SHA256):
        raise RuntimeError('vLLM recurrent KDA kernel source/signature changed')
    expected_outer = module.triton.heuristics(heuristics)(kernel)
    if (type(original) is not type(expected_outer)
            or set(vars(original)) != set(vars(expected_outer))):
        raise RuntimeError('vLLM recurrent KDA outer heuristic ownership changed')
    verify_triton_kernel_contract(
        packed,
        module=module,
        parameters=_PACKED_RECURRENT_PARAMETERS,
        constexpr_names=_PACKED_RECURRENT_CONSTEXPR,
        kernel_sha256=_PACKED_RECURRENT_KERNEL_SHA256,
        label='vLLM packed recurrent KDA kernel',
    )
    # Original heuristics run once, before leaf positionalization. Reentering
    # them afterward would duplicate their computed keyword arguments.
    wrapped = module.triton.heuristics(heuristics)(_RecurrentLaunch(kernel, module.current_platform))
    set_attr(module, 'fused_recurrent_kda_fwd_kernel', wrapped)
    set_attr(module, 'fused_recurrent_kda_packed_decode_kernel',
             _wrap_kda_kernel(packed, module.current_platform, _PACKED_RECURRENT_TENSORS, True))
    return True


PATCHES = {
    'vllm.models.kimi_k3.nvidia.kda_metadata': patch_kda_metadata_launch,
    'vllm.model_executor.layers.mamba.ops.gather_initial_states': patch_gather_initial_states_launch,
    'vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent': patch_kda_recurrent_launch,
}
