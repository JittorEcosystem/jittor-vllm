"""Keep vLLM's small LoRA metadata reductions on one device.

The pinned Jittor ``unique(return_counts=True)`` mixes a CUDA index with a
CPU counts tensor.  vLLM already copies the resulting metadata into its CUDA
kernel buffers, so preparing the token-to-LoRA mapping on CPU preserves the
upstream ordering and counts without changing the framework's global unique.
"""

from functools import wraps
import inspect

from jittor.compat.transaction import set_attr


def patch_lora_kernel_meta(module):
    cls = module.LoRAKernelMeta
    if getattr(cls, "_jittor_cpu_lora_mapping", False):
        return False
    original = cls.prepare_tensors
    if tuple(inspect.signature(original).parameters) != ("self", "token_lora_mapping"):
        raise RuntimeError("Unsupported vLLM LoRAKernelMeta.prepare_tensors signature")

    @wraps(original)
    def prepare_tensors(self, token_lora_mapping):
        if token_lora_mapping.device.type == "cuda":
            token_lora_mapping = token_lora_mapping.cpu()
        return original(self, token_lora_mapping)

    set_attr(cls, "prepare_tensors", prepare_tensors)
    set_attr(cls, "_jittor_cpu_lora_mapping", True)
    return True


def _patch_lora_launch(module, name):
    """Pass the pinned LoRA kernel's launch_pdl constexpr as a kernel arg.

    Jittor's Triton bridge drops a ``launch_pdl`` keyword as launch metadata,
    even when the vLLM kernel declares it as its final required constexpr.
    Positional binding avoids that ambiguity.  PDL itself is not implemented
    by the bridge, so a request to enable it must fail explicitly.
    """
    kernel = getattr(module, name)
    if getattr(kernel, "_jittor_lora_launch_pdl", False):
        return False
    parameters = tuple(inspect.signature(kernel.fn).parameters)
    if not parameters or parameters[-1] != "launch_pdl":
        raise RuntimeError("Unsupported vLLM LoRA Triton kernel signature")
    original = kernel.run

    def run(*args, **kwargs):
        if "launch_pdl" in kwargs:
            flag = kwargs.pop("launch_pdl")
            if bool(flag):
                raise RuntimeError("Jittor LoRA Triton bridge does not support PDL")
            if len(args) != len(parameters) - 1:
                raise RuntimeError("Unexpected vLLM LoRA Triton launch arguments")
            args = (*args, flag)
        elif len(args) >= len(parameters) and bool(args[len(parameters) - 1]):
            raise RuntimeError("Jittor LoRA Triton bridge does not support PDL")
        return original(*args, **kwargs)

    set_attr(kernel, "run", run)
    set_attr(kernel, "_jittor_lora_launch_pdl", True)
    return True


def patch_lora_expand(module):
    return _patch_lora_launch(module, "_lora_expand_kernel")


def patch_lora_shrink(module):
    return _patch_lora_launch(module, "_lora_shrink_kernel")


PATCHES = {
    "vllm.lora.ops.triton_ops.lora_kernel_metadata": patch_lora_kernel_meta,
    "vllm.lora.ops.triton_ops.lora_expand_op": patch_lora_expand,
    "vllm.lora.ops.triton_ops.lora_shrink_op": patch_lora_shrink,
}
