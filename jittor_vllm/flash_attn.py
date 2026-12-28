"""vLLM's flash-attention bundle, answered from Jittor's paged attention.

vLLM's FlashAttention backend imports ``vllm.vllm_flash_attn`` -- a compiled
wheel that a source checkout does not carry. It uses packed variable-length
attention for prefill, single-token attention against a paged cache for
decode, cache writes, and rotary embedding in the vision encoder. The code
here provides those vLLM-shaped signatures.

The bundle also carries pieces this backend never reaches -- an FA3 scheduler
and CUTE kernels -- which vLLM imports while deciding what to use. Those
resolve permissively, so a version that reaches for one more of them does not
fail at import.
"""

import math
import os
import sys
import weakref

import jittor as jt

from jittor.compat.permissive import PermissiveModule, install_permissive_package
from jittor.compat.diagnostics import EXPECTED, swallowed
from jittor.compat.transaction import owned_runtime_hook, active_transaction, set_attr, runtime_owns_module

# torch is the shim itself, and this module is imported while the shim is still
# installing, so it cannot be reached at module scope -- only from a call, by
# which time vLLM is importable and the shim is long finished.

_BUNDLE = "vllm.vllm_flash_attn"
_INTERFACE = _BUNDLE + ".flash_attn_interface"


def _is_acl_device_tensor(tensor):
    dev_type = getattr(getattr(tensor, "device", None), "type", "")
    if getattr(tensor, "_is_meta", False) or dev_type == "meta":
        return False
    pb = getattr(tensor, "placement_backend", None)
    if pb is not None and int(pb) >= 0:
        return int(pb) == 2
    return dev_type in ("cuda", "npu")


def _acl_same_device(*tensors):
    devs = set()
    for t in tensors:
        idx = getattr(getattr(t, "device", None), "index", None)
        if idx is None:
            did = getattr(t, "device_id", None)
            if did is not None and int(did) >= 0:
                idx = int(did)
        if idx is not None and int(idx) >= 0:
            devs.add(int(idx))
    return len(devs) <= 1


def _acl_vit_rope_available():
    try:
        from jittor.kernels import acl_apply_rotary_emb, has_acl_apply_rotary_emb
        return bool(callable(acl_apply_rotary_emb) and has_acl_apply_rotary_emb())
    except Exception:
        return False


def _acl_varlen_attn_available():
    try:
        from jittor.kernels import acl_varlen_attention, has_acl_varlen_attention
        return bool(callable(acl_varlen_attention) and has_acl_varlen_attention())
    except Exception:
        return False


def _acl_fia_available():
    try:
        from jittor.kernels import acl_fused_infer_attention, has_acl_fused_infer_attention
        return bool(callable(acl_fused_infer_attention) and has_acl_fused_infer_attention())
    except Exception:
        return False


def apply_rotary_emb(x, cos, sin, interleaved=False, inplace=False,
                     seqlen_offsets=0, cu_seqlens=None, max_seqlen=None):
    """FlashAttention rotary's non-mutating dense inference form.

    The vision encoder passes ``[batch, seq, heads, dim]`` with one cosine and
    sine row per sequence position.  Reject the packed, offset, and in-place
    forms until they have an implementation; a permissive module used to return
    an object for this call instead of a tensor.
    """
    if (inplace or cu_seqlens is not None or max_seqlen is not None or
            not isinstance(seqlen_offsets, int) or seqlen_offsets != 0):
        raise NotImplementedError("unsupported FlashAttention rotary form")
    if (len(x.shape) != 4 or len(cos.shape) != 2 or cos.shape != sin.shape or
            x.shape[1] != cos.shape[0] or 2 * cos.shape[1] > x.shape[-1]):
        raise ValueError("invalid FlashAttention rotary input shapes")

    import torch
    from .buffers import _acl_active

    x_dt = str(x.dtype).replace("torch.", "")
    if (not interleaved
            and _acl_active(jt)
            and getattr(jt.flags, "no_grad", 0)
            and x_dt in ("bfloat16", "float16")
            and _is_acl_device_tensor(x)
            and _is_acl_device_tensor(cos)
            and _is_acl_device_tensor(sin)
            and _acl_same_device(x, cos, sin)
            and 0 < int(x.shape[0]) <= 0x7FFFFFFF
            and 0 < int(x.shape[1]) <= 0x7FFFFFFF
            and 0 < int(x.shape[2]) <= 0x7FFFFFFF
            and int(cos.shape[1]) > 0
            and int(x.shape[-1]) <= 256
            and (int(x.shape[0]) * int(x.shape[1]) * int(x.shape[2]) * int(x.shape[-1]) * 2) <= 0x3FFFFFFFFFFFFFFF
            and _acl_vit_rope_available()):
        from jittor.kernels import acl_apply_rotary_emb
        out = acl_apply_rotary_emb(x, cos, sin, interleaved=False)
        return out if isinstance(out, torch.Tensor) else torch.as_tensor(out)

    rotary_dim = 2 * cos.shape[-1]
    rotated, tail = x[..., :rotary_dim], x[..., rotary_dim:]
    cos = cos.to(x.dtype).unsqueeze(0).unsqueeze(2)
    sin = sin.to(x.dtype).unsqueeze(0).unsqueeze(2)
    if interleaved:
        first, second = rotated[..., ::2], rotated[..., 1::2]
        rotated = torch.stack((first * cos - second * sin,
                               second * cos + first * sin), dim=-1).flatten(-2)
    else:
        first, second = rotated.chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin,
                             second * cos + first * sin), dim=-1)
    return torch.cat((rotated, tail), dim=-1) if tail.shape[-1] else rotated


_HOST_LENGTHS_CACHE = {}


def host_lengths(tensor):
    """Bring a small metadata tensor to the host as plain ints.

    Part of this module's surface because the caller is meant to do it once for
    a whole forward pass: the paged-attention entry points take these lists so
    that walking many layers costs one device-to-host sync, not one per layer.
    """
    if isinstance(tensor, jt.Var):
        ver = tensor._autograd_version() if hasattr(tensor, "_autograd_version") else -1
        if ver >= 0:
            tid = id(tensor)
            entry = _HOST_LENGTHS_CACHE.get(tid)
            if entry is not None and entry[0] is tensor and entry[1] == ver and entry[2] == tuple(tensor.shape):
                return entry[3]
            try:
                vals = [int(value) for value in tensor.cpu().numpy().tolist()]
            except EXPECTED as exc:
                swallowed("vllm/flash_attn.py host_lengths: return [int(value) for value in tensor.cpu().numpy().to...", exc)
                vals = [int(value) for value in tensor]
            if len(_HOST_LENGTHS_CACHE) >= 32:
                _HOST_LENGTHS_CACHE.clear()
            _HOST_LENGTHS_CACHE[tid] = (tensor, ver, tuple(tensor.shape), vals)
            return vals
    try:
        return [int(value) for value in tensor.cpu().numpy().tolist()]
    except EXPECTED as exc:
        swallowed("vllm/flash_attn.py host_lengths: return [int(value) for value in tensor.cpu().numpy().to...", exc)
        return [int(value) for value in tensor]


def flash_attn_varlen_func(query=None, key=None, value=None, cu_seqlens_q=None,
                           cu_seqlens_k=None,
                           max_seqlen_q=None, max_seqlen_k=None,
                           softmax_scale=None, causal=False, window_size=None,
                           alibi_slopes=None, softcap=0.0, out=None,
                           block_table=None, **kwargs):
    """Packed variable-length attention over a batch with no padding.

    ``query`` is ``[total_q, heads, dim]`` and the two cumulative-length arrays
    say where each sequence starts. Grouped-query attention arrives as fewer
    key/value heads than query heads, repeated to match.
    """
    # The public vLLM 0.29 entry point uses q/k/v keywords and seqused_k
    # for paged caches. Keep the older packed positional calls intact.
    resolved = []
    for name, tensor in (("q", query), ("k", key), ("v", value)):
        if name in kwargs:
            if tensor is not None:
                raise TypeError("multiple values for " + name)
            tensor = kwargs.pop(name)
        if tensor is None:
            raise TypeError("missing required FlashAttention tensor: " + name)
        resolved.append(tensor)
    query, key, value = resolved
    if block_table is not None:
        from .flash_attn_paged import attention
        return attention(
            query, key, value, cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k, softmax_scale, causal,
            window_size, alibi_slopes, softcap, out, block_table, **kwargs)

    import torch
    import torch.nn.functional as functional
    from .buffers import _acl_active

    out_dtype = query.dtype
    query_heads, dim = query.shape[1], query.shape[2]
    if softmax_scale is None:
        softmax_scale = dim ** -0.5

    # Native BF16/FP16 ACL fast path: avoid casting to FP32 and repeating KV
    # heads on Ascend 910B3 where SDPA dispatches directly to fused CANN
    # FlashAttention / FusedInferAttention with native GQA & BSND support.
    if (_acl_active(jt)
            and str(out_dtype).replace("torch.", "") in ("bfloat16", "float16")
            and key.dtype == out_dtype and value.dtype == out_dtype
            and (window_size is None or tuple(window_size) == (-1, -1))
            and alibi_slopes is None and softcap == 0.0):
        starts_q = host_lengths(cu_seqlens_q)
        starts_k = host_lengths(cu_seqlens_k)
        # Single-call zero-copy TND / BSND FusedInferAttentionScoreV2 fast path on Ascend 910B:
        # collapses multi-segment varlen loop + torch.cat + 4x transpose contiguous copies,
        # and handles ViT head dims 64 < D < 128 (such as D=72) via Core acl_varlen_attention.
        if (not causal and getattr(jt.flags, "no_grad", 0)
                and query.ndim == 3 and key.ndim == 3 and value.ndim == 3
                and tuple(int(x) for x in key.shape) == tuple(int(x) for x in value.shape)
                and int(key.shape[2]) == int(dim)
                and int(query_heads) > 0 and int(key.shape[1]) > 0
                and (int(query_heads) % int(key.shape[1])) == 0
                and _is_acl_device_tensor(query)
                and _is_acl_device_tensor(key)
                and _is_acl_device_tensor(value)
                and _acl_same_device(query, key, value)
                and (int(dim) in (64, 128, 192) or 64 < int(dim) < 128)
                and len(starts_q) >= 2 and len(starts_q) == len(starts_k)
                and starts_q[0] == 0 and starts_k[0] == 0
                and starts_q[-1] == int(query.shape[0])
                and starts_k[-1] == int(key.shape[0])
                and all(starts_q[i] < starts_q[i + 1] and starts_k[i] < starts_k[i + 1]
                        for i in range(len(starts_q) - 1))):
            combined = None
            scale_f = float(softmax_scale)
            if math.isfinite(scale_f) and scale_f > 0.0 and _acl_varlen_attn_available():
                from jittor.kernels import acl_varlen_attention
                combined = acl_varlen_attention(
                    query, key, value, starts_q, starts_k, scale=scale_f,
                )
            elif int(dim) in (64, 128, 192) and _acl_fia_available():
                from jittor.kernels import acl_fused_infer_attention
                q_c = query if query._storage_is_contiguous() else query.contiguous()
                k_c = key if key._storage_is_contiguous() else key.contiguous()
                v_c = value if value._storage_is_contiguous() else value.contiguous()
                kv_heads = int(k_c.shape[1])
                if len(starts_q) == 2:
                    combined = acl_fused_infer_attention(
                        int(query_heads), kv_heads, float(softmax_scale),
                        layout="BSND", sparse_mode=0, inner_precise=0,
                    )(q_c.unsqueeze(0), k_c.unsqueeze(0), v_c.unsqueeze(0)).squeeze(0)
                else:
                    combined = acl_fused_infer_attention(
                        int(query_heads), kv_heads, float(softmax_scale),
                        layout="TND", sparse_mode=0, inner_precise=0,
                        actual_seq_lengths=starts_q[1:],
                        actual_seq_lengths_kv=starts_k[1:],
                    )(q_c, k_c, v_c)
            if combined is not None:
                if not isinstance(combined, torch.Tensor):
                    combined = torch.as_tensor(combined)
                if out is not None:
                    out.copy_(combined)
                    return out
                return combined
        results = []
        for index in range(len(starts_q) - 1):
            sq0, sq1 = starts_q[index], starts_q[index + 1]
            sk0, sk1 = starts_k[index], starts_k[index + 1]
            q_i = query if (sq0 == 0 and sq1 == int(query.shape[0])) else query[sq0:sq1]
            k_i = key if (sk0 == 0 and sk1 == int(key.shape[0])) else key[sk0:sk1]
            v_i = value if (sk0 == 0 and sk1 == int(value.shape[0])) else value[sk0:sk1]
            attended = functional.scaled_dot_product_attention(
                q_i.unsqueeze(0).transpose(1, 2),
                k_i.unsqueeze(0).transpose(1, 2),
                v_i.unsqueeze(0).transpose(1, 2),
                is_causal=bool(causal), scale=float(softmax_scale),
                enable_gqa=(query_heads != int(k_i.shape[1])))
            results.append(attended.transpose(1, 2).squeeze(0))
        combined = torch.cat(results, dim=0) if len(results) > 1 else results[0]
        if out is not None:
            out.copy_(combined)
            return out
        return combined

    # In fp32 throughout: query arrives fresh while key/value come back from a
    # cache, so the two can differ in dtype, and the attention itself loses
    # accuracy in fp16.
    query, key, value = query.float32(), key.float32(), value.float32()
    query_heads, dim = query.shape[1], query.shape[2]
    if softmax_scale is None:
        softmax_scale = dim ** -0.5
    starts_q = host_lengths(cu_seqlens_q)
    starts_k = host_lengths(cu_seqlens_k)
    repeats = query_heads // key.shape[1]
    results = []
    for index in range(len(starts_q) - 1):
        q_i = query[starts_q[index]:starts_q[index + 1]]
        k_i = key[starts_k[index]:starts_k[index + 1]]
        v_i = value[starts_k[index]:starts_k[index + 1]]
        if repeats > 1:
            k_i = k_i.repeat_interleave(repeats, dim=1)
            v_i = v_i.repeat_interleave(repeats, dim=1)
        attended = functional.scaled_dot_product_attention(
            q_i.transpose(0, 1).unsqueeze(0),
            k_i.transpose(0, 1).unsqueeze(0),
            v_i.transpose(0, 1).unsqueeze(0),
            is_causal=bool(causal), scale=float(softmax_scale))
        results.append(
            attended.squeeze(0).transpose(0, 1).contiguous().cast(out_dtype))
    combined = torch.cat(results, dim=0) if len(results) > 1 else results[0]
    if out is not None:
        out.copy_(combined)
        return out
    return combined


def flash_attn_with_kvcache(query, key_cache, value_cache, key=None, value=None,
                            cache_seqlens=None, block_table=None,
                            softmax_scale=None, causal=False, window_size=None,
                            alibi_slopes=None, softcap=0.0, out=None, **kwargs):
    """One query token per sequence, attending over everything cached so far.

    The caches are paged as ``[blocks, block_size, heads, dim]``; each row of
    ``block_table`` lists the blocks belonging to one sequence, and
    ``cache_seqlens`` says how much of the last one is filled. Attention is not
    causal here -- a single query token may see the whole history.
    """
    import torch
    import torch.nn.functional as functional

    out_dtype = query.dtype
    query = query.float32()
    query_heads, dim = query.shape[-2], query.shape[-1]
    block_size, kv_heads = key_cache.shape[1], key_cache.shape[2]
    if softmax_scale is None:
        softmax_scale = dim ** -0.5
    repeats = query_heads // kv_heads
    lengths = host_lengths(cache_seqlens)
    results = []
    for row in range(query.shape[0]):
        length = lengths[row]
        blocks = block_table[row, :-(-length // block_size)]
        keys = key_cache[blocks].reshape(-1, kv_heads, dim)[:length].float32()
        values = value_cache[blocks].reshape(-1, kv_heads, dim)[:length].float32()
        if repeats > 1:
            keys = keys.repeat_interleave(repeats, dim=1)
            values = values.repeat_interleave(repeats, dim=1)
        attended = functional.scaled_dot_product_attention(
            query[row].reshape(-1, query_heads, dim).transpose(0, 1).unsqueeze(0),
            keys.transpose(0, 1).unsqueeze(0),
            values.transpose(0, 1).unsqueeze(0),
            is_causal=False, scale=float(softmax_scale))
        results.append(attended.squeeze(0).transpose(0, 1))
    stacked = torch.stack(results, dim=0).cast(out_dtype)
    if out is not None:
        out.copy_(stacked.reshape(out.shape))
        return out
    return stacked.reshape(query.shape)


def flash_attn_varlen_paged(query, kv_cache, cu_seqlens_q, seqused_k,
                            block_table, softmax_scale, causal, cq=None,
                            sk=None, cur_k=None, cur_v=None,
                            decode_fast_path=False):
    """vLLM's unified V1 attention, in terms of Jittor's paged attention.

    Choosing between the fused decode kernel, a batched path for a uniform
    batch, and a per-request loop is :func:`jittor.nn.paged_attention`'s job.
    What stays here is the vLLM-shaped signature and the host-side metadata the
    caller has already converted once for the whole forward pass.
    """
    return jt.nn.paged_attention(
        query, kv_cache, cu_seqlens_q, seqused_k, block_table,
        scale=softmax_scale, causal=causal, query_lengths=cq, key_lengths=sk)


def reshape_and_cache_kv_v1(key, value, kv_cache, slot_mapping, slots=None,
                            no_sync=False):
    """Write this step's key/value into vLLM's V1 paged cache.

    The write has to be visible to the attention that reads it, which under
    lazy execution means forcing it. ``no_sync`` is for the path where
    attention reads the current key/value directly and this write is only for
    the *next* token -- there the caller's own end-of-layer sync is enough.
    """
    jt.nn.reshape_and_cache(key, value, kv_cache, slot_mapping, slots=slots)
    if no_sync:
        return
    jt.sync([kv_cache])


def reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping,
                            kv_cache_dtype="auto", k_scale=None, v_scale=None):
    """The same write against separate key and value caches."""
    block_size = key_cache.shape[1]
    for token, slot in enumerate(host_lengths(slot_mapping)):
        if slot < 0:
            continue
        block, offset = slot // block_size, slot % block_size
        key_cache[block, offset] = key[token]
        value_cache[block, offset] = value[token]


def _no_scheduler_metadata(*args, **kwargs):
    """FA3 plans its work ahead; the path taken here does not."""
    return None


@owned_runtime_hook("vllm.flash_attention")
def install():
    """Publish ``vllm.vllm_flash_attn`` and return the module names it owns."""
    from types import ModuleType
    layers_name = _BUNDLE + ".layers"
    rotary_name = layers_name + ".rotary"

    if all(runtime_owns_module("vllm.flash_attention", sys.modules, name)
           for name in (_BUNDLE, _INTERFACE, layers_name, rotary_name)):
        return (_BUNDLE, _INTERFACE, layers_name, rotary_name)
    published = []
    bundle = PermissiveModule(_BUNDLE)
    bundle.flash_attn_varlen_func = flash_attn_varlen_func
    bundle.flash_attn_with_kvcache = flash_attn_with_kvcache
    bundle.get_scheduler_metadata = _no_scheduler_metadata
    bundle.__version__ = "2.6.1"
    active_transaction().replace_module(sys.modules, _BUNDLE, bundle)
    published.append(_BUNDLE)
    # V1 reaches the same three entry points by this longer path as well.
    interface = PermissiveModule(_INTERFACE)
    interface.flash_attn_varlen_func = flash_attn_varlen_func
    interface.flash_attn_with_kvcache = flash_attn_with_kvcache
    interface.get_scheduler_metadata = _no_scheduler_metadata
    active_transaction().replace_module(sys.modules, _INTERFACE, interface)
    published.append(_INTERFACE)
    layers = PermissiveModule(layers_name)
    layers.__path__ = []
    rotary = ModuleType(rotary_name)
    rotary.apply_rotary_emb = apply_rotary_emb
    rotary.apply_rotary_emb_func = apply_rotary_emb
    active_transaction().replace_module(sys.modules, layers_name, layers)
    active_transaction().replace_module(sys.modules, rotary_name, rotary)
    set_attr(bundle, "layers", layers)
    set_attr(layers, "rotary", rotary)
    published.extend((layers_name, rotary_name))
    # The whole subtree, unlike torch.fx's named list: `vllm.vllm_flash_attn`
    # is a compiled wheel a source checkout does not carry, so absence is the
    # expected state for every name under it and there is no real analysis
    # underneath that a stub could silently stand in for. The implemented
    # entry points are published above and keep their real implementation --
    # the import machinery consults the module table before any finder.
    # Without this the pieces the docstring calls permissive (the FA3
    # scheduler and CUTE kernels) raise
    # ImportError at vLLM's module scope, which is what the allowlist added in
    # 36c88b7a did to this caller.
    install_permissive_package(_BUNDLE, sys.meta_path, allow=(_BUNDLE + ".*",),
                               transaction=active_transaction())
    return tuple(published)


def patch_attention_impl(module):
    """Route V1's FlashAttention backend through Jittor's paged attention.

    V1 does one unified variable-length attention against the paged cache and
    writes this step's keys and values into that cache separately. Both go
    through :mod:`jittor.nn` here.

    Two things about the shape of this function are load-bearing. The metadata
    it needs on the host -- slot mapping, sequence starts, sequence lengths --
    is identical for every decoder layer in one forward pass, so it is
    converted once per metadata object rather than once per layer; that
    conversion is a device-to-host sync, and doing it per layer was the largest
    single cost in a decode step. And the lazy graph has to be broken
    periodically or it grows with the square of the layer count and never
    finishes compiling; the cache write is ordered before the attention read by
    the graph itself, so this sync is only bounding the residual stream.
    """

    impl = getattr(module, "FlashAttentionImpl", None)
    if impl is None or getattr(impl, "_jittor_paged_attention", False):
        return False
    layers_between_syncs = _layers_between_syncs()
    counter = [0]
    metadata_cache = {}

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        if attn_metadata is None:      # the profiling pass has no cache yet
            return output.fill_(0)
        tokens = attn_metadata.num_actual_tokens
        # A decode step has one query token per request. Both CUDA kernels the
        # paged-attention primitive prefers -- the cache scatter and the fused
        # decode attention -- take their metadata as tensors, so this path
        # never needs the host lists. Reading them back here would make the
        # whole forward a host-read trace and graph replay would refuse it;
        # the lists are only an optimisation for the portable prefill loop.
        decode = (getattr(attn_metadata, "max_query_len", None) == 1
                  and tokens == int(attn_metadata.seq_lens.numel()))
        slots = starts = lengths = None
        if not decode:
            slots, starts, lengths = _host_metadata(attn_metadata, metadata_cache)
        if (key is not None and value is not None and kv_cache is not None
                and kv_cache.numel() > 0
                and attn_metadata.slot_mapping is not None):
            reshape_and_cache_kv_v1(
                key[:tokens], value[:tokens], kv_cache,
                attn_metadata.slot_mapping, slots=slots, no_sync=True)
        attended = flash_attn_varlen_paged(
            query[:tokens], kv_cache, attn_metadata.query_start_loc,
            attn_metadata.seq_lens, attn_metadata.block_table, self.scale,
            attn_metadata.causal, cq=starts, sk=lengths)
        output[:tokens] = attended.reshape(
            (tokens,) + tuple(output.shape[1:]))
        counter[0] += 1
        if counter[0] % layers_between_syncs == 0:
            jt.sync_all()
        return output

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        """Already done: forward writes the cache immediately before reading it.

        V1 calls this once per layer as well, which would double every write
        and pay an unconverted host sync for the slot mapping each time.
        """
        return

    set_attr(impl, "forward", forward)
    set_attr(impl, "do_kv_cache_update", do_kv_cache_update)
    set_attr(impl, "_jittor_paged_attention", True)
    return True


def _layers_between_syncs():
    raw = os.environ.get("JITTOR_VLLM_LAYERS_PER_SYNC", "16")
    try:
        return max(1, int(raw))
    except ValueError:
        return 16


def _host_metadata(attn_metadata, cache):
    """Convert one forward pass's metadata to host lists, once."""

    key = id(attn_metadata)
    entry = cache.get(key)
    if entry is None:
        entry = (host_lengths(attn_metadata.slot_mapping),
                 host_lengths(attn_metadata.query_start_loc),
                 host_lengths(attn_metadata.seq_lens))
        cache[key] = entry
        try:
            # Drop the entry with the metadata object, so a later object
            # reusing its id cannot pick up stale lengths.
            weakref.finalize(attn_metadata, cache.pop, key, None)
        except TypeError:
            if len(cache) > 256:
                cache.clear()
    return entry


#: Module path -> the patch that runs once that module has defined its classes.
PATCHES = {
    "vllm.v1.attention.backends.flash_attn": patch_attention_impl,
}
