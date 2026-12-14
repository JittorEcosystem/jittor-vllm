"""vLLM's non-FP8 attention-state merge, using public device primitives.

The private _C ABI orders output_lse immediately after output. LSE is in
natural-log units and has logical [heads,tokens] shape. Empty merged heads
retain prefix_output, matching the compiled vLLM implementation.
"""
import jittor as jt


def _validate(output, output_lse, prefix, prefix_lse, suffix, suffix_lse,
              prefill, output_scale):
    if output_scale is not None:
        raise NotImplementedError("ACL attention-state merge does not implement FP8 output")
    shape = tuple(output.shape)
    if len(shape) != 3 or tuple(prefix.shape) != shape or tuple(suffix.shape) != shape:
        raise ValueError("attention states require matching [tokens,heads,head_size]")
    dtype = str(prefix.dtype).removeprefix('torch.')
    if dtype not in ('float32', 'float16', 'bfloat16'):
        raise TypeError("attention-state merge requires FP32, FP16 or BF16")
    if output.dtype != prefix.dtype or suffix.dtype != prefix.dtype:
        raise TypeError("attention-state output and inputs must have the same dtype")
    tokens, heads, dim = map(int, shape)
    if tokens < 0 or heads <= 0 or dim <= 0 or dim % (4 if dtype == 'float32' else 8):
        raise ValueError("attention head size must satisfy the native packed-element alignment")
    for lse in (prefix_lse, suffix_lse, output_lse):
        if lse is not None and (tuple(lse.shape) != (heads, tokens)
                               or str(lse.dtype).removeprefix('torch.') != 'float32'):
            raise TypeError("attention LSE requires FP32 [heads,tokens]")
    if prefix_lse is None or suffix_lse is None:
        raise TypeError("both input LSE tensors are required")
    if prefill is None:
        prefill = tokens
    if type(prefill) is not int or not 0 <= prefill <= tokens:
        raise ValueError("prefill_tokens_with_context must be an integer in [0,tokens]")
    return prefill


def _merge_values(prefix, prefix_lse, suffix, suffix_lse, prefill):
    # Normalize FA2's +inf empty sentinel without modifying either input.
    p = jt.where(prefix_lse == float('inf'), float('-inf'), prefix_lse)
    s = jt.where(suffix_lse == float('inf'), float('-inf'), suffix_lse)
    maximum = jt.maximum(p, s)
    # C++ fmaxf returns the non-NaN operand when only one operand is NaN.
    maximum = jt.where(p != p, s, jt.where(s != s, p, maximum))
    empty = maximum == float('-inf')
    safe_maximum = jt.where(empty, 0.0, maximum)
    pe = jt.exp(p - safe_maximum)
    se = jt.exp(s - safe_maximum)
    denominator = jt.where(empty, 1.0, pe + se)
    ps = (pe / denominator).transpose(1, 0).unsqueeze(-1)
    ss = (se / denominator).transpose(1, 0).unsqueeze(-1)
    p32, s32 = prefix.cast('float32'), suffix.cast('float32')
    combined = p32 * ps + s32 * ss
    combined = jt.where(empty.transpose(1, 0).unsqueeze(-1), p32, combined)
    lse = jt.where(empty, float('-inf'), jt.log(denominator) + safe_maximum)
    in_prefix = jt.arange(int(prefix.shape[0])) < prefill
    combined = jt.where(in_prefix.reshape((-1, 1, 1)), combined, s32)
    # Suffix-only positions preserve the original LSE, including +inf.
    lse = jt.where(in_prefix.reshape((1, -1)), lse, suffix_lse)
    return combined.cast(prefix.dtype), lse


def merge_attn_states(output, output_lse, prefix_output, prefix_lse,
                      suffix_output, suffix_lse, prefill_tokens_with_context,
                      output_scale=None):
    prefill = _validate(output, output_lse, prefix_output, prefix_lse,
                        suffix_output, suffix_lse, prefill_tokens_with_context,
                        output_scale)
    from .acl_kv_cache import _device_contract
    tensors = (output, prefix_output, prefix_lse, suffix_output, suffix_lse)
    _device_contract(tensors + ((output_lse,) if output_lse is not None else ()))
    return _merge_into(output, output_lse, prefix_output, prefix_lse,
                       suffix_output, suffix_lse, prefill)


def _merge_into(output, output_lse, prefix_output, prefix_lse,
                suffix_output, suffix_lse, prefill):
    if int(output.shape[0]) == 0:
        return
    with jt.no_grad():
        merged, lse = _merge_values(prefix_output, prefix_lse, suffix_output,
                                    suffix_lse, prefill)
        output.copy_(merged)
        if output_lse is not None:
            output_lse.copy_(lse)
