"""Shared runtime capability, tensor-span, and pinned-source guards."""
import hashlib
import inspect
import sys

import jittor as jt
from jittor.compat.transaction import TransactionConflict, set_attr


def native_cuda(jittor_module=None):
    """Return True only when native CUDA acceleration is enabled."""
    backend = jt if jittor_module is None else jittor_module
    cap = backend.capability.accelerator("cuda")
    return bool(cap.enabled and cap.evidence.get("build_backend") == "cuda")


def dtype_name(tensor):
    """Return a normalized dtype name without a ``torch.`` prefix."""
    return str(tensor.dtype).removeprefix("torch.")


def byte_span(tensor):
    """Return ``(start, end)`` device byte range for a contiguous tensor."""
    n = tensor.numel()
    if not n:
        return (0, 0)
    start = tensor.data_ptr()
    return (start, start + n * tensor.element_size())


def strided_byte_span(tensor):
    """Return ``(start, end)`` device byte range covering a non-negative-stride view."""
    n = tensor.numel()
    if not n:
        return (0, 0)
    start = tensor.data_ptr()
    stride_fn = getattr(tensor, "stride", None)
    if stride_fn is None:
        span = n
    else:
        span = 1 + sum((int(size) - 1) * int(st) for size, st in zip(tensor.shape, stride_fn()))
    return (start, start + span * tensor.element_size())


def spans_overlap(first, second):
    """Return True when two non-empty ``(start, end)`` byte spans intersect."""
    lo, hi = first
    a, b = second
    return lo < hi and a < b and lo < b and a < hi


def check_disjoint_outputs(outputs, inputs, message, *, strided=False):
    """Raise ``ValueError`` if any output overlaps another output or any input."""
    span_fn = strided_byte_span if strided else byte_span
    out_list = tuple(outputs)
    in_list = tuple(inputs)
    out_cache = {}
    in_cache = {}

    def out_span(idx):
        if idx not in out_cache:
            out_cache[idx] = span_fn(out_list[idx])
        return out_cache[idx]

    def in_span(idx):
        if idx not in in_cache:
            in_cache[idx] = span_fn(in_list[idx])
        return in_cache[idx]

    for i in range(len(out_list)):
        span = out_span(i)
        for j in range(len(in_list)):
            if spans_overlap(span, in_span(j)):
                raise ValueError(message)
        for j in range(i + 1, len(out_list)):
            if spans_overlap(span, out_span(j)):
                raise ValueError(message)


def require_native_cuda_tensors(
    tensors,
    cuda_message,
    device_message,
    *,
    native_cuda_fn=None,
    jittor_module=None,
    reference=None,
):
    """Validate native CUDA capability, tensor types, placement, and shared device."""
    backend = jt if jittor_module is None else jittor_module
    is_cuda_ready = native_cuda(backend) if native_cuda_fn is None else native_cuda_fn()
    if not is_cuda_ready or any(
        not isinstance(t, backend.Var) or not t.is_cuda for t in tensors
    ):
        raise NotImplementedError(cuda_message)
    ref = tensors[0] if reference is None else reference
    if any(t.device != ref.device for t in tensors):
        raise ValueError(device_message)


def align16_bf16(tensor, jittor_module=None):
    """Clone a BF16 tensor when non-contiguous or not 16-byte storage-aligned."""
    contig_fn = getattr(tensor, "is_contiguous", None)
    off_fn = getattr(tensor, "storage_offset", None)
    if contig_fn is not None and off_fn is not None:
        if not contig_fn() or (int(off_fn()) & 7) != 0:
            return tensor.clone()
        return tensor
    backend = jt if jittor_module is None else jittor_module
    if isinstance(tensor, backend.Var):
        torch_mod = sys.modules.get("torch")
        tensor_cls = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
        if isinstance(tensor_cls, type) and issubclass(tensor_cls, backend.Var):
            if (not tensor_cls.is_contiguous(tensor)
                    or (int(tensor_cls.storage_offset(tensor)) & 7) != 0):
                return tensor.clone()
            return tensor
    return tensor.clone()


def register_library_fragment(
    torch_module,
    namespace_name,
    operators,
    *,
    conflict_message,
    owner_message,
):
    """Register ``(name, schema, impl)`` entries under an owned transactional Library."""
    namespaces = vars(torch_module.ops).get("_namespaces", {})
    namespace = namespaces.get(namespace_name)
    if namespace is not None and any(
        name in vars(namespace).get("_ops", {}) for name, _, _ in operators
    ):
        raise TransactionConflict(conflict_message)
    fragment = torch_module.library.Library(namespace_name, "FRAGMENT")
    if not getattr(fragment, "_transactional_registry", False):
        raise RuntimeError(owner_message)
    for name, schema, implementation in operators:
        fragment.define(schema)
        fragment.impl(name, implementation)
    return tuple(name for name, _, _ in operators)


def partially_overlaps(first, second):
    """Return True when two non-empty contiguous tensors partially overlap."""
    n1, n2 = first.numel(), second.numel()
    if not n1 or not n2:
        return False
    a, b = first.data_ptr(), second.data_ptr()
    if a == b:
        return False
    a_end = a + n1 * first.element_size()
    b_end = b + n2 * second.element_size()
    return a < b_end and b < a_end


def require_source_contract(
    target, expected_params, expected_sha256, label, *, inspect_module=inspect
):
    """Raise ``RuntimeError`` when a pinned upstream target drifts."""
    if (tuple(inspect_module.signature(target).parameters) != expected_params
            or hashlib.sha256(inspect_module.getsource(target).encode()).hexdigest()
            != expected_sha256):
        raise RuntimeError(f"{label} source/signature changed")


class NonPdlKernelLaunch:
    """Delegate a pinned vLLM Triton JIT handle while preserving ``launch_pdl=False``.

    Older Jittor Triton bridges drop a ``launch_pdl`` keyword even when it is
    declared as a kernel parameter. Passing the bound kernel arguments
    positionally avoids that collision without altering the kernel, grid,
    compiler options, or argument values.
    """

    def __init__(
        self,
        kernel,
        platform,
        tensor_parameters,
        native_cuda_fn=native_cuda,
        *,
        writes_existing=False,
        accept_positional_pdl=False,
        sync_fn=None,
        var_type_fn=None,
    ):
        self._kernel = kernel
        self._platform = platform
        self._tensor_parameters = tuple(tensor_parameters)
        self._native_cuda = native_cuda_fn
        self._writes_existing = writes_existing
        self._accept_positional_pdl = accept_positional_pdl
        self._sync_fn = sync_fn
        self._var_type_fn = var_type_fn

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def call(*args, **kwargs):
            if self._accept_positional_pdl:
                signature = self._kernel.signature
                pdl = kwargs.get(
                    "launch_pdl",
                    args[-1] if len(args) == len(signature.parameters) else None,
                )
            else:
                pdl = kwargs.get("launch_pdl")
            if (pdl is not False
                    or not self._native_cuda()
                    or self._platform.is_arch_support_pdl()):
                return launch(*args, **kwargs)
            if not self._accept_positional_pdl:
                signature = self._kernel.signature
            kernel_kwargs = {
                k: v for k, v in kwargs.items() if k in signature.parameters
            }
            options = {
                k: v for k, v in kwargs.items() if k not in signature.parameters
            }
            bound = signature.bind(*args, **kernel_kwargs)
            var_type = jt.Var if self._var_type_fn is None else self._var_type_fn()
            if not all(
                isinstance(bound.arguments[name], var_type)
                and bound.arguments[name].is_cuda
                for name in self._tensor_parameters
            ):
                return launch(*args, **kwargs)
            if self._writes_existing:
                if self._sync_fn is not None:
                    self._sync_fn()
                else:
                    jt.sync_all()
            return launch(*bound.args, **bound.kwargs, **options)

        return call


def verify_triton_kernel_contract(
    kernel,
    *,
    module,
    parameters,
    constexpr_names,
    kernel_sha256,
    label,
    verify_source=True,
    precheck_before_constexpr=None,
):
    """Verify a pinned Triton kernel's signature, constexpr annotations, and source SHA-256."""
    signature = getattr(kernel, "signature", None)
    fn = getattr(kernel, "fn", None)
    if (not isinstance(signature, inspect.Signature)
            or not callable(fn)
            or signature != inspect.signature(fn)
            or tuple(signature.parameters) != parameters
            or (precheck_before_constexpr is not None and not precheck_before_constexpr())
            or any(
                p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                or p.default is not inspect.Parameter.empty
                for p in signature.parameters.values()
            )
            or any(
                signature.parameters[name].annotation is not module.tl.constexpr
                for name in constexpr_names
            )
            or (verify_source
                and hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != kernel_sha256)):
        raise RuntimeError(f"{label} source/signature changed")
    return signature, fn


def patch_non_pdl_triton_kernel(
    module,
    *,
    attr_name,
    parameters,
    constexpr_tail,
    tensor_parameters,
    module_sha256,
    kernel_sha256,
    label,
    native_cuda_fn=native_cuda,
    wrapper_cls=NonPdlKernelLaunch,
    writes_existing=False,
    accept_positional_pdl=False,
    sync_fn=None,
    var_type_fn=None,
):
    """Verify and wrap a pinned Triton kernel that takes a ``launch_pdl`` constexpr."""
    kernel = getattr(module, attr_name, None)
    if kernel is None or isinstance(kernel, wrapper_cls):
        return False
    verify_triton_kernel_contract(
        kernel,
        module=module,
        parameters=parameters,
        constexpr_names=parameters[-constexpr_tail:],
        kernel_sha256=kernel_sha256,
        label=label,
    )
    if hashlib.sha256(inspect.getsource(module).encode()).hexdigest() != module_sha256:
        raise RuntimeError(f"{label} source/signature changed")
    set_attr(
        module,
        attr_name,
        wrapper_cls(
            kernel,
            module.current_platform,
            tensor_parameters,
            native_cuda_fn,
            writes_existing=writes_existing,
            accept_positional_pdl=accept_positional_pdl,
            sync_fn=sync_fn,
            var_type_fn=var_type_fn,
        ),
    )
    return True
