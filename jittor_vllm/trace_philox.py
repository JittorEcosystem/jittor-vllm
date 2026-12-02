"""Stateless Philox-4x32-10 backend math for the pinned V2 sampler.

Counter/key layout and signed-fold uniform conversion follow Triton 3.5.0
language/random.py. This is not a torch.Generator or a reservation in any global
RNG. All integer and floating operations execute through the real frontend.
"""
_MASK = 0xffffffff
_SCALE = 4.6566127342e-10


def _multiply_word(value, constant):
    # 16-bit partial products keep intermediates below 2**49. Avoid signed
    # int64 overflow while computing both halves of unsigned 32x32 multiply.
    # Exact integer division/multiplication expresses the fixed shifts without
    # requiring missing ACL shift launchers; signed high seed words use floor.
    lower = (value & 65535) * constant
    upper = (value // 65536) * constant + (lower // 65536)
    return upper // 65536, ((upper & 65535) * 65536) | (lower & 65535)


def counter_words(c0, c1, c2, c3, k0, k1):
    from .trace_replay import _tensors
    _, torch = _tensors(c0, c1, c2, c3, k0, k1)
    values = (c0, c1, c2, c3, k0, k1)
    if any(x.dtype != torch.int64 for x in values):
        raise ValueError("Philox word tensors require genuine int64 storage")
    if any(bool(((x < 0) | (x > _MASK)).any()) for x in values):
        raise ValueError("Philox counter/key words must be unsigned 32-bit values")
    for _ in range(10):
        ah, al = _multiply_word(c0, 0xD2511F53)
        bh, bl = _multiply_word(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = bh ^ c1 ^ k0, bl, ah ^ c3 ^ k1, al
        k0 = (k0 + 0x9E3779B9) & _MASK
        k1 = (k1 + 0xBB67AE85) & _MASK
    return c0, c1, c2, c3


def randint4x(seed, offset):
    from .trace_replay import _tensors
    _, torch = _tensors(seed, offset)
    if seed.dtype != torch.int64 or offset.dtype != torch.int64:
        raise ValueError("Philox seed/offset tensors require int64")
    zero = torch.zeros_like(seed + offset)
    return counter_words(offset & _MASK, (offset // 4294967296) & _MASK, zero, zero,
                         seed & _MASK, (seed // 4294967296) & _MASK)


def uniform32(seed, offset):
    from .trace_replay import _tensors
    _, torch = _tensors(seed, offset)
    word = randint4x(seed, offset)[0]
    # Triton bitcasts to signed32, then replaces negative x with ~x. This
    # folded mapping is not division by 2**32 and must not be substituted.
    folded = torch.where(word >= 0x80000000, _MASK - word, word)
    return folded.to(torch.float32) * _SCALE


def sample(logits, expanded_idx_mapping, temperature, seed, pos,
           apply_temperature, is_drafting, logits_cache=None,
           logits_cache_col=None, use_fp64=False):
    from .trace_replay import _tensors
    _, torch = _tensors(logits, expanded_idx_mapping, temperature, seed, pos)
    if (logits.ndim != 2 or logits.shape[1] == 0
            or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or expanded_idx_mapping.ndim != 1
            or expanded_idx_mapping.dtype not in (torch.int32, torch.int64)
            or logits.shape[0] != expanded_idx_mapping.shape[0]
            or pos.shape != expanded_idx_mapping.shape or pos.dtype not in (torch.int32, torch.int64)
            or temperature.ndim != 1 or temperature.dtype != torch.float32
            or seed.shape != temperature.shape or seed.dtype != torch.int64):
        raise ValueError("V2 stateless Gumbel operand shape/dtype changed")
    if any(type(x) is not bool for x in (apply_temperature, is_drafting, use_fp64)):
        raise TypeError("V2 sampler flags must be actual booleans")
    if logits_cache is not None or logits_cache_col is not None:
        raise NotImplementedError("V2 draft/logits-cache protocol remains unsupported")
    if bool((expanded_idx_mapping >= temperature.numel()).any()):
        raise IndexError("V2 Gumbel request mapping exceeds sampling state")
    if bool((pos < 0).any()) or (is_drafting and bool((pos >= (1 << 63)-(1 << 30)).any())):
        raise ValueError("V2 sampling position is negative or draft salt would overflow")
    if not logits.shape[0]:
        return torch.empty((0,), dtype=torch.int64, device=logits.device)
    if not temperature.numel():
        return logits.argmax(dim=-1).to(torch.int64)
    indices = expanded_idx_mapping.to(torch.int64).clamp(min=0)
    actual = torch.where(expanded_idx_mapping >= 0, temperature.gather(0, indices), 0.)
    if bool(((actual < 0) | ~torch.isfinite(actual)).any()):
        raise ValueError("V2 temperature must be finite and nonnegative")
    if not bool((actual != 0.).any()):
        return logits.argmax(dim=-1).to(torch.int64)
    if use_fp64:
        raise NotImplementedError("V2 FP64 Gumbel conversion remains unsupported")
    stream_seed = seed.gather(0, indices)
    position = pos.to(torch.int64)
    offsets = position + (1 << 30) if is_drafting else position
    draw_seed = randint4x(stream_seed, offsets)[0]
    keys = torch.arange(logits.shape[1], device=logits.device, dtype=torch.int64)
    uniform = uniform32(draw_seed[:, None], keys[None, :]).clamp(min=_SCALE)
    noise = -torch.log(-torch.log1p(-uniform))
    safe_temperature = torch.where(actual == 0., 1., actual)[:, None]
    values = logits.to(torch.float32)
    if apply_temperature:
        values = values / safe_temperature
    values = torch.where((actual != 0.)[:, None], values + noise, values)
    return values.argmax(dim=-1).to(torch.int64)
