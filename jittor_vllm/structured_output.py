"""CPU bitmask storage and Ascend ACL bitmask application for vLLM XGrammar.

XGrammar writes masks through DLPack, and vLLM's scheduler reads the same CPU
storage directly as NumPy. Keeping this vLLM-owned buffer in a writable NumPy
allocation guarantees external DLPack writes remain visible to NumPy views
without copy-back.

On Ascend ACL, XGrammar's Torch bitmask kernels emit ``RightShift`` (which lacks
an ACL launcher) and vLLM's V2 ``StructuredOutputsWorker`` launches a CUDA
Triton kernel. When ACL is active, both paths use an ACL-native ``BitwiseAnd``
bit-unpacking kernel with contiguous row slices so structured outputs execute on
device with zero backend fallback.
"""

import warnings

import numpy as np

from jittor.compat.transaction import active_transaction, set_attr

_VALID_XGRAMMAR_BACKENDS = frozenset(
    {"auto", "cpu", "cuda", "triton", "torch_compile", "torch_native"}
)
_BIT_VALUES_CACHE = {}


class _CPUGrammarBitmask(np.ndarray):
    """NumPy storage with the two Torch methods used by vLLM's scheduler."""

    def fill_(self, value):
        scalar = value.item() if hasattr(value, "item") else value
        self.fill(int(scalar))
        return self

    def numpy(self):
        # Preserve the no-copy alias returned by Native Torch's .numpy().
        return np.asarray(self)


def _acl_active():
    try:
        import jittor as jt
        from .buffers import _acl_active as _buffers_acl_active

        return bool(_buffers_acl_active(jt))
    except Exception:
        return False


def _bit_values_for(torch, device):
    key = (id(torch), id(getattr(torch, "from_numpy", None)), str(device))
    cached = _BIT_VALUES_CACHE.get(key)
    if cached is not None and getattr(cached, "device", None) == device:
        return cached
    arr = (np.uint32(1) << np.arange(32, dtype=np.uint32)).view(np.int32)
    tensor = torch.from_numpy(arr).to(device)
    if len(_BIT_VALUES_CACHE) >= 16:
        _BIT_VALUES_CACHE.clear()
    _BIT_VALUES_CACHE[key] = tensor
    return tensor


def _register_bit_cache_undo():
    tx = active_transaction()
    if tx is not None and hasattr(tx, "record_undo"):
        tx.record_undo(_BIT_VALUES_CACHE.clear)


def _normalize_row_indices(indices, batch_size):
    if hasattr(indices, "detach"):
        raw = indices.detach().cpu().tolist()
    elif isinstance(indices, np.ndarray):
        raw = indices.tolist()
    else:
        raw = list(indices)
    if isinstance(raw, int):
        raw = [raw]
    out = []
    for item in raw:
        idx = int(item)
        if idx < 0:
            idx += batch_size
        if idx < 0 or idx >= batch_size:
            raise IndexError(
                f"index {item} is out of bounds for dimension 0 with size {batch_size}"
            )
        out.append(idx)
    return out


def _acl_apply_token_bitmask_rows(
    torch,
    logits,
    bitmask,
    *,
    vocab_size=None,
    indices=None,
    mask_trailing=False,
):
    """Apply packed int32 bitmask onto device logits using ACL-native BitwiseAnd."""
    int32_dtype = getattr(torch, "int32", None)
    if int32_dtype is not None and bitmask.dtype != int32_dtype:
        raise ValueError(f"bitmask must have dtype int32, got {bitmask.dtype}")
    if indices is not None and (len(logits.shape) < 2 or len(bitmask.shape) < 2):
        raise IndexError(
            "indices requires at least 2D logits and bitmask, "
            f"got shapes {tuple(logits.shape)} and {tuple(bitmask.shape)}"
        )

    full_vocab = int(logits.shape[-1])
    bitmask_words = int(bitmask.shape[-1])
    masked_width = bitmask_words * 32
    if vocab_size is None:
        apply_v = min(full_vocab, masked_width)
    else:
        apply_v = int(vocab_size)
        if apply_v < 0 or apply_v > full_vocab:
            raise ValueError(
                f"vocab_size {apply_v} is out of range for logits width {full_vocab}"
            )
        if not mask_trailing and apply_v > masked_width:
            raise ValueError(
                f"vocab_size {apply_v} exceeds bitmask capacity {masked_width}"
            )
    if apply_v == 0 and not mask_trailing:
        return

    words = min((apply_v + 31) // 32, bitmask_words)
    unpacked_v = min(apply_v, words * 32)
    bit_vals = _bit_values_for(torch, logits.device)
    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)

    if indices is None:
        if unpacked_v > 0:
            bm = bitmask[..., :words]
            allowed = (
                (bm.unsqueeze(-1) & bit_vals)
                .reshape(*bm.shape[:-1], words * 32)[..., :unpacked_v]
                != 0
            )
            logits[..., :unpacked_v] = torch.where(
                allowed, logits[..., :unpacked_v], neg_inf
            )
        if mask_trailing and unpacked_v < full_vocab:
            logits[..., unpacked_v:] = neg_inf
        return

    logit_rows = _normalize_row_indices(indices, int(logits.shape[0]))
    bm_rows_idx = _normalize_row_indices(indices, int(bitmask.shape[0]))
    if not logit_rows:
        return

    if unpacked_v > 0:
        bm_rows = torch.cat(
            [bitmask[r : r + 1, ..., :words] for r in bm_rows_idx], dim=0
        )
        allowed = (
            (bm_rows.unsqueeze(-1) & bit_vals)
            .reshape(*bm_rows.shape[:-1], words * 32)[..., :unpacked_v]
            != 0
        )
        for k, r in enumerate(logit_rows):
            row_slice = logits[r : r + 1, ..., :unpacked_v]
            logits[r : r + 1, ..., :unpacked_v] = torch.where(
                allowed[k : k + 1], row_slice, neg_inf
            )
    if mask_trailing and unpacked_v < full_vocab:
        for r in logit_rows:
            logits[r : r + 1, ..., unpacked_v:] = neg_inf


def patch_xgrammar_backend(module):
    cls = module.XgrammarBackend
    if getattr(cls, "_jittor_numpy_bitmask", False):
        return False

    def allocate_token_bitmask(self, max_num_seqs):
        import xgrammar as xgr

        shape = xgr.get_bitmask_shape(max_num_seqs, self.vocab_size)
        return np.full(shape, -1, dtype=np.int32).view(_CPUGrammarBitmask)

    set_attr(cls, "allocate_token_bitmask", allocate_token_bitmask)
    set_attr(cls, "_jittor_numpy_bitmask", True)
    return True


def _wrap_xgrammar_apply(orig):
    def apply_token_bitmask_inplace(
        logits,
        bitmask,
        *,
        vocab_size=None,
        indices=None,
        backend="auto",
    ):
        if (
            not _acl_active()
            or getattr(getattr(logits, "device", None), "type", "cpu") == "cpu"
            or backend == "cpu"
        ):
            return orig(
                logits,
                bitmask,
                vocab_size=vocab_size,
                indices=indices,
                backend=backend,
            )
        if bitmask.device != logits.device:
            raise ValueError(
                "logits and bitmask should be on the same device. "
                f"But got logits.device: {logits.device}, bitmask.device: {bitmask.device}"
            )
        if backend not in _VALID_XGRAMMAR_BACKENDS:
            raise ValueError(
                f"Unknown backend: {backend}. The value should be one of them: "
                '["auto", "cpu", "cuda", "triton", "torch_compile", "torch_native"]'
            )
        if vocab_size is None:
            masked_width = int(bitmask.shape[-1]) * 32
            if masked_width < int(logits.shape[-1]):
                warnings.warn(
                    f"The bitmask covers only {masked_width} tokens but logits have "
                    f"{logits.shape[-1]}, so logits[..., {masked_width}:] are left unmasked. "
                    "Allocate the bitmask with the full vocab size, or pass vocab_size explicitly.",
                    stacklevel=2,
                )
        import torch

        _acl_apply_token_bitmask_rows(
            torch,
            logits,
            bitmask,
            vocab_size=vocab_size,
            indices=indices,
            mask_trailing=False,
        )

    apply_token_bitmask_inplace._jittor_acl_bitmask = True
    apply_token_bitmask_inplace._jittor_acl_bitmask_orig = orig
    return apply_token_bitmask_inplace


def patch_xgrammar_apply(module):
    if getattr(module, "_jittor_acl_bitmask_patched", False):
        return False
    orig = getattr(module, "apply_token_bitmask_inplace", None)
    if orig is None:
        return False
    if getattr(orig, "_jittor_acl_bitmask", False):
        raw_orig = getattr(orig, "_jittor_acl_bitmask_orig", None)
        if raw_orig is None:
            return False
        # Top-level xgrammar re-exports matcher.apply_token_bitmask_inplace
        # after the matcher hook has already replaced it; reset the slot to
        # raw_orig before set_attr so uninstall rolls back this export too.
        setattr(module, "apply_token_bitmask_inplace", raw_orig)
        wrapped = orig
    else:
        wrapped = _wrap_xgrammar_apply(orig)
    set_attr(module, "apply_token_bitmask_inplace", wrapped)
    set_attr(module, "_jittor_acl_bitmask_patched", True)
    _register_bit_cache_undo()
    return True


def patch_v2_structured_outputs_worker(module):
    cls = getattr(module, "StructuredOutputsWorker", None)
    if cls is None or getattr(cls, "_jittor_acl_bitmask", False):
        return False
    orig = cls.apply_grammar_bitmask
    build_mapping = module._build_grammar_mapping

    def apply_grammar_bitmask(self, logits, input_batch, grammar_req_ids, grammar_bitmask):
        if (
            not _acl_active()
            or getattr(getattr(logits, "device", None), "type", "cpu") == "cpu"
        ):
            return orig(self, logits, input_batch, grammar_req_ids, grammar_bitmask)
        if not grammar_req_ids:
            return
        mapping = build_mapping(
            input_batch.req_ids,
            grammar_req_ids,
            input_batch.cu_num_logits_np,
            input_batch.num_draft_tokens_per_req,
            self.num_bonus_tokens,
            self.mask_stride,
        )
        if int(grammar_bitmask.shape[0]) != len(mapping):
            raise ValueError(
                f"grammar_bitmask row count ({grammar_bitmask.shape[0]}) "
                f"does not match grammar mapping length ({len(mapping)})"
            )
        cu = input_batch.cu_num_logits.detach().cpu().numpy()
        active_bm = []
        active_lg = []
        for bm_idx, mapping_idx in enumerate(mapping):
            req_idx = mapping_idx // self.mask_stride
            pos_idx = mapping_idx % self.mask_stride
            base_idx = int(cu[req_idx])
            num_req_logits = int(cu[req_idx + 1]) - base_idx
            if pos_idx < num_req_logits:
                active_bm.append(bm_idx)
                active_lg.append(base_idx + pos_idx)
        if not active_bm:
            return

        import torch

        raw_bm = (
            grammar_bitmask.detach().cpu().numpy()
            if hasattr(grammar_bitmask, "detach")
            else grammar_bitmask
        )
        bm_np = np.ascontiguousarray(raw_bm[active_bm], dtype=np.int32)
        bm_dev = torch.from_numpy(bm_np).to(logits.device)
        vocab = int(logits.shape[-1])
        words = min((vocab + 31) // 32, int(bm_dev.shape[-1]))
        unpacked_v = min(vocab, words * 32)
        bit_vals = _bit_values_for(torch, logits.device)
        neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)

        if unpacked_v > 0:
            bm = bm_dev[:, :words]
            allowed = (
                (bm.unsqueeze(-1) & bit_vals)
                .reshape(len(active_lg), words * 32)[:, :unpacked_v]
                != 0
            )
        if active_lg == list(range(int(logits.shape[0]))):
            if unpacked_v > 0:
                logits[:, :unpacked_v] = torch.where(
                    allowed, logits[:, :unpacked_v], neg_inf
                )
            if unpacked_v < vocab:
                logits[:, unpacked_v:] = neg_inf
        else:
            for k, r in enumerate(active_lg):
                if unpacked_v > 0:
                    row_slice = logits[r : r + 1, :unpacked_v]
                    logits[r : r + 1, :unpacked_v] = torch.where(
                        allowed[k : k + 1], row_slice, neg_inf
                    )
                if unpacked_v < vocab:
                    logits[r : r + 1, unpacked_v:] = neg_inf

    set_attr(cls, "apply_grammar_bitmask", apply_grammar_bitmask)
    set_attr(cls, "_jittor_acl_bitmask", True)
    _register_bit_cache_undo()
    return True


PATCHES = {
    "vllm.v1.structured_output.backend_xgrammar": patch_xgrammar_backend,
    "vllm.v1.worker.gpu.structured_outputs": patch_v2_structured_outputs_worker,
    "xgrammar.matcher": patch_xgrammar_apply,
    "xgrammar": patch_xgrammar_apply,
}
