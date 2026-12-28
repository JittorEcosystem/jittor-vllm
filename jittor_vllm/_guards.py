"""Shared runtime capability, tensor-span, and pinned-source guards."""
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr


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


def require_source_contract(target, expected_params, expected_sha256, label):
    """Raise ``RuntimeError`` when a pinned upstream target drifts."""
    if (tuple(inspect.signature(target).parameters) != expected_params
            or hashlib.sha256(inspect.getsource(target).encode()).hexdigest()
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
