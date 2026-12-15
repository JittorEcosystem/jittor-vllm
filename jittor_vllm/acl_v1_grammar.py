# SPDX-License-Identifier: Apache-2.0
# V1 request alignment follows the pinned vLLM implementation (vLLM contributors).
"""Source-bound V1 grammar masking with ACL-supported integer composition.

This does not change device labels or xgrammar's global backend selection. Only
vLLM's owned V1 basic profile uses this provider; other profiles retain upstream.
"""
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
import sys
from types import CodeType

TARGET = "vllm.v1.structured_output.utils"
SOURCES = {
    "vllm/v1/structured_output/utils.py": "74d93c112ced568ae6234db904e6ae3e9bf46b2be6454a86bdbb919b0efc8976",
    "vllm/v1/worker/gpu_model_runner.py": "3970d7b764f80847842e10fc20f0e3f4f3da84cd97d042bb92db6e99147337e2",
}
XGRAMMAR_VERSION = "0.2.8"
XGRAMMAR_SOURCES = {
    "xgrammar/matcher.py": "02fe4d9507c7feb3c7498306d47be52751a332fb7499c375483768898eb46f01",
    "xgrammar/kernels/apply_token_bitmask_inplace_torch.py": "91a1e3b5d1593daf34bddde54ac906d4d27ffad5231416e4ac22a66c36f79e00",
}
_MARKER = "_jittor_acl_v1_grammar"


def selected(environment=None):
    env = os.environ if environment is None else environment
    return (env.get("JT_BACKEND") == "acl"
            and env.get("JITTOR_VLLM_PLATFORM") == "acl"
            and env.get("JITTOR_VLLM_ACL_BASIC_ENGINE") == "1"
            and env.get("VLLM_USE_V2_MODEL_RUNNER") == "0"
            and env.get("JITTOR_VLLM_ACL_PRIVATE_GENERATOR") != "1")


def verify_sources(vllm_root, xgrammar_root):
    """Host-only exact source check, also usable by the receiver before import."""
    for root, sources in ((vllm_root, SOURCES), (xgrammar_root, XGRAMMAR_SOURCES)):
        root = Path(root).resolve(strict=True)
        for relative, expected in sources.items():
            path = (root / relative).resolve(strict=True)
            if (not path.is_relative_to(root)
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
                raise RuntimeError("V1 grammar source changed: " + relative)


def verify_original(module, source):
    """Reject replaced globals, decorators and code despite a correct disk SHA."""
    original = module.apply_grammar_bitmask
    source = Path(source).resolve(strict=True)
    if (module.__name__ != TARGET or sys.modules.get(TARGET) is not module
            or not inspect.isfunction(original)
            or original.__globals__ is not vars(module)
            or original.__module__ != TARGET
            or Path(original.__code__.co_filename).resolve(strict=True) != source
            or original.__defaults__ is not None or original.__kwdefaults__ is not None
            or original.__closure__ is not None):
        raise RuntimeError("V1 grammar callable/module ownership changed")
    code = compile(source.read_bytes(), original.__code__.co_filename, "exec",
                   dont_inherit=True, optimize=sys.flags.optimize)
    expected = next(x for x in code.co_consts
                    if isinstance(x, CodeType) and x.co_name == "apply_grammar_bitmask")
    if original.__code__ != expected:
        raise RuntimeError("V1 grammar live bytecode changed")
    return original


def mask_logits(torch, logits, bitmask, vocab_size=None, indices=None):
    """Preserve xgrammar's in-place low-32-bit contract without device shifts.

    Signed int32 words are sign-extended to int64. AND with positive powers
    2**0 through 2**31 therefore extracts exactly the original low 32 bits,
    including bit31, without floating division or a RightShift/LeftShift op.
    This math helper does not activate a runtime or claim device qualification.
    """
    if logits.ndim != 2 or bitmask.ndim != 2:
        raise ValueError("V1 grammar logits and bitmask must be matrices")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("V1 grammar logits must be FP16/BF16/FP32")
    if bitmask.dtype != torch.int32:
        raise TypeError("V1 grammar packed words must be signed int32")
    if logits.device != bitmask.device:
        raise ValueError("V1 grammar operands must share their device")
    width = min(logits.shape[1], bitmask.shape[1] * 32)
    vocab_size = width if vocab_size is None else vocab_size
    if type(vocab_size) is not int or not 0 <= vocab_size <= width:
        raise ValueError("V1 grammar vocabulary exceeds logits or packed mask")
    if indices is None:
        if logits.shape[0] != bitmask.shape[0]:
            raise ValueError("V1 grammar aligned rows differ")
        words = bitmask
    else:
        if isinstance(indices, torch.Tensor):
            if (indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64)
                    or indices.device != logits.device):
                raise ValueError("V1 grammar indices must be a resident integer vector")
        elif not isinstance(indices, (list, tuple)) or any(type(i) is not int for i in indices):
            raise TypeError("V1 grammar indices must be an integer vector/list")
        words = bitmask[indices]
    tokens = torch.arange(vocab_size, dtype=torch.int64, device=logits.device)
    word_ids = tokens // 32
    bit_ids = tokens - word_ids * 32
    powers = torch.tensor(tuple(1 << bit for bit in range(32)),
                          dtype=torch.int64, device=logits.device)
    expanded = torch.index_select(words.to(torch.int64), 1, word_ids)
    allowed = (expanded & torch.index_select(powers, 0, bit_ids)) != 0
    if indices is None:
        logits[:, :vocab_size] = logits[:, :vocab_size].masked_fill(allowed == 0, float("-inf"))
    else:
        logits[indices, :vocab_size] = logits[indices, :vocab_size].masked_fill(allowed == 0, float("-inf"))
    return None


def align_mask(torch, grammar_bitmask, structured_ids, req_ids, spec_tokens, rows, pin_memory):
    """Keep original V1 compact-mask sorting and speculative row offsets."""
    positions, cumulative_offset = {}, 0
    structured = set(structured_ids)
    for batch_index, req_id in enumerate(req_ids):
        logit_index = batch_index + cumulative_offset
        cumulative_offset += len(spec_tokens.get(req_id, ()))
        if req_id in structured:
            positions[req_id] = logit_index
    tensor = torch.full((rows, grammar_bitmask.shape[1]), -1,
                        dtype=torch.from_numpy(grammar_bitmask[:0]).dtype,
                        pin_memory=pin_memory)
    array = tensor.numpy()
    out_indices, cumulative_index = [], 0
    for req_id in structured_ids:
        count = len(spec_tokens.get(req_id, ()))
        logit_idx = positions.get(req_id)
        if logit_idx is not None:
            for i in range(1 + count):
                array[logit_idx + i] = grammar_bitmask[cumulative_index + i]
                out_indices.append(logit_idx + i)
        cumulative_index += 1 + count
    # Native Torch.numpy aliases CPU storage, whereas Jittor's public numpy
    # returns a snapshot. Publish the assembled Host metadata explicitly into
    # the existing (possibly pinned) staging tensor before its H2D copy.
    tensor.copy_(torch.from_numpy(array))
    return tensor, out_indices


def frontend(logits):
    """Authenticate actual ACL storage; API device spelling is not evidence."""
    import jittor as jt
    import torch
    from .runtime import _assert_frontend
    from .acl_platform import _require_acl, device_identity
    from .acl_doctor import checked_tensor
    _assert_frontend(jt, torch)
    _require_acl()
    ordinal = device_identity()["user_device"]
    checked_tensor(jt, torch, logits, user_device=ordinal)
    return jt, torch, ordinal


def patch(module):
    if not selected():
        return False
    original = module.apply_grammar_bitmask
    if hasattr(module, _MARKER):
        if getattr(module, _MARKER) is original:
            return False
        raise RuntimeError("V1 grammar installed callable replaced externally")
    from importlib import metadata
    if metadata.version("xgrammar") != XGRAMMAR_VERSION:
        raise RuntimeError("V1 grammar requires the pinned xgrammar version")
    vllm_root = metadata.distribution("vllm").locate_file("")
    xgr_root = metadata.distribution("xgrammar").locate_file("")
    verify_sources(vllm_root, xgr_root)
    original = verify_original(module, Path(vllm_root) / "vllm/v1/structured_output/utils.py")

    @wraps(original)
    def apply(scheduler_output, grammar_output, input_batch, logits):
        if not selected():
            return original(scheduler_output, grammar_output, input_batch, logits)
        jt, torch, ordinal = frontend(logits)
        sorted_mask, indices = align_mask(torch, grammar_output.grammar_bitmask,
            grammar_output.structured_output_request_ids, input_batch.req_ids,
            scheduler_output.scheduled_spec_decode_tokens, logits.shape[0], module.PIN_MEMORY)
        bitmask = sorted_mask.to(logits.device, non_blocking=True)
        index_tensor = None
        if len(indices) != logits.shape[0]:
            index_tensor = module.async_tensor_h2d(indices, dtype=torch.int32, device=logits.device)
        from .acl_doctor import checked_tensor
        checked_tensor(jt, torch, bitmask, user_device=ordinal)
        if index_tensor is not None:
            checked_tensor(jt, torch, index_tensor, user_device=ordinal)
        return mask_logits(torch, logits, bitmask, indices=index_tensor)

    from jittor.compat.transaction import set_attr
    set_attr(module, "apply_grammar_bitmask", apply)
    set_attr(module, _MARKER, apply)
    return True


PATCHES = {TARGET: patch}
