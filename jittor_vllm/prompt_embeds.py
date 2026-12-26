"""Dense-only prompt-embedding deserialization for the Jittor Torch frontend.

vLLM guards ``torch.load`` with PyTorch's process-global sparse-invariant flag.
The pinned Jittor frontend has no such flag and its restricted archive loader
does not reconstruct sparse tensors. Reject non-dense archives explicitly
before entering vLLM's unchanged shape, dtype, and model validation path.
"""

import base64
from io import BytesIO
import inspect
import pickletools
from zipfile import BadZipFile, ZipFile

from jittor.compat.transaction import set_attr


_DENSE_GLOBALS = frozenset({
    "torch._utils _rebuild_tensor",
    "torch._utils _rebuild_tensor_v2",
    "collections OrderedDict",
    *("torch " + storage for storage in (
        "DoubleStorage", "FloatStorage", "HalfStorage", "BFloat16Storage",
        "LongStorage", "IntStorage", "ShortStorage", "CharStorage",
        "ByteStorage", "BoolStorage")),
})


def _require_dense_tensor_archive(embed):
    """Admit only ordinary Torch dense-tensor ZIP archives.

    The pinned Jittor ``torch.load(weights_only=True)`` restricted unpickler
    additionally rejects globals outside its own allowlist. In particular it
    has no sparse-tensor rebuild function, so sparse payloads cannot bypass
    this preflight through ``torch.load``.
    """
    try:
        payload = base64.b64decode(embed, validate=True)
        with ZipFile(BytesIO(payload)) as archive:
            names = [name for name in archive.namelist()
                     if name.endswith("/data.pkl")]
            if len(names) != 1:
                raise ValueError("expected one Torch tensor pickle")
            program = archive.read(names[0])
        globals_seen = set()
        for op, arg, _ in pickletools.genops(program):
            if op.name == "GLOBAL":
                globals_seen.add(arg)
            elif op.name in {"STACK_GLOBAL", "EXT1", "EXT2", "EXT4"}:
                raise ValueError("dynamic pickle globals are not permitted")
        if "torch._utils _rebuild_tensor_v2" not in globals_seen and \
           "torch._utils _rebuild_tensor" not in globals_seen:
            raise ValueError("archive does not rebuild a dense tensor")
        if not globals_seen <= _DENSE_GLOBALS:
            raise ValueError("archive contains non-dense tensor globals")
    except (ValueError, BadZipFile, EOFError, IndexError, KeyError) as error:
        from vllm.exceptions import VLLMValidationError

        raise VLLMValidationError(
            "`prompt_embeds` must be a serialized dense Torch tensor: " + str(error),
            parameter="prompt_embeds",
        ) from error


def patch_embed_utils(module):
    if getattr(module, "_jittor_dense_archive_guard", False):
        return False

    import torch
    from vllm.exceptions import VLLMValidationError

    # Fail closed if a different Torch frontend or loader is installed. The
    # archive preflight relies on Jittor's pinned restricted unpickler.
    if inspect.getmodule(torch.load).__name__ != "jittor.compat.torch.serialization.portable":
        raise RuntimeError("Prompt embedding adapter requires Jittor's restricted torch.load")
    def load_dense_prompt_embeds(model_config, embed):
        if not model_config.enable_prompt_embeds:
            raise VLLMValidationError(
                "You must set `--enable-prompt-embeds` to input `prompt_embeds`.",
                parameter="prompt_embeds",
            )
        _require_dense_tensor_archive(embed)
        tensor = torch.load(BytesIO(base64.b64decode(embed, validate=True)),
                            weights_only=True, map_location=torch.device("cpu"))
        if not isinstance(tensor, torch.Tensor):
            raise VLLMValidationError(
                "`prompt_embeds` payload did not deserialize to a torch.Tensor.",
                parameter="prompt_embeds",
            )
        # The archive preflight admits only dense tensor rebuilds. The Jittor
        # tensor has no sparse storage or to_dense() method.
        if tensor.dim() > 2:
            tensor = tensor.squeeze(0)
        if tensor.dim() != 2:
            raise VLLMValidationError(
                "`prompt_embeds` must be a 2D tensor of shape "
                f"(num_tokens, hidden_size); got shape {tuple(tensor.shape)}.",
                parameter="prompt_embeds",
            )
        expected_hidden_size = model_config.get_hidden_size()
        if tensor.shape[1] != expected_hidden_size:
            raise VLLMValidationError(
                f"`prompt_embeds` hidden_size {tensor.shape[1]} does not match "
                f"the model's hidden_size {expected_hidden_size}.",
                parameter="prompt_embeds",
            )
        expected_dtype = model_config.dtype
        if tensor.dtype != expected_dtype:
            if not tensor.is_floating_point():
                raise VLLMValidationError(
                    f"`prompt_embeds` dtype {tensor.dtype} is not a floating-point "
                    f"type, cannot safely cast to the model's dtype {expected_dtype}.",
                    parameter="prompt_embeds",
                )
            tensor = tensor.to(expected_dtype)
        return tensor

    set_attr(module, "safe_load_prompt_embeds", load_dense_prompt_embeds)
    set_attr(module, "safe_load_prompt_embeds_async", module.make_async(load_dense_prompt_embeds))
    set_attr(module, "_jittor_dense_archive_guard", True)
    return True


def patch_msgpack_encoder(module):
    """Use plain shape integers on the API server → EngineCore boundary."""
    encoder = module.MsgpackEncoder
    if getattr(encoder, "_jittor_plain_tensor_shape", False):
        return False
    original = encoder._encode_tensor

    def encode_tensor(self, tensor):
        dtype, shape, data = original(self, tensor)
        return dtype, tuple(int(extent) for extent in shape), data

    set_attr(encoder, "_encode_tensor", encode_tensor)
    set_attr(encoder, "_jittor_plain_tensor_shape", True)
    return True


PATCHES = {
    "vllm.renderers.embed_utils": patch_embed_utils,
    "vllm.v1.serial_utils": patch_msgpack_encoder,
}
