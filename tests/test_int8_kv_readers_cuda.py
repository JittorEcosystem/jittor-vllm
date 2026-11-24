"""CUDA-only frozen INT8 KV write/old-reader checks; no model claim."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_per_token_head_quant as write_cache,
)
from vllm.v1.kv_cache_interface import KVQuantMode


def array(t):
    t = t.detach()
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.cpu().numpy().copy()


def save(name, value):
    if os.environ.get('B1_OUT'):
        np.save(Path(os.environ['B1_OUT']) / (name + '.npy'), value)


def cache(shape, dtype, fill, padding=8):
    padded = tuple(shape[:-1]) + (shape[-1] + padding,)
    count = int(np.prod(padded))
    base = torch.full((count + 32,), fill, dtype=dtype, device='cuda')
    view = base[16:16 + count].view(padded)[..., :shape[-1]]
    return base, view


@pytest.mark.parametrize('case,dtype,tokens,heads,d,dv,block,slots', [
    ('mixed', torch.bfloat16, 4, 2, 64, 32, 16, [0, -1, 17, -1]),
    ('positive', torch.float16, 3, 1, 8, 8, 4, [3, 0, 1]),
    ('padding', torch.float32, 4, 3, 32, 64, 16, [-1, -2, -1, -5]),
    ('empty', torch.bfloat16, 0, 2, 16, 16, 4, []),
    ('empty_max', torch.float16, 0, 8, 64, 32, 16, []),
])
@torch.inference_mode()
def test_frozen_old_readers_and_cache_backing(case, dtype, tokens, heads, d, dv, block, slots):
    """No Host observation between creation of old readers and external write."""
    pattern = np.array([-127., -2.5, -1.5, -.5, .5, 1.5, 2.5, 127.], np.float32)
    key = torch.tensor(np.resize(pattern, (tokens, heads, d)), dtype=dtype, device='cuda')
    val = torch.tensor(np.resize(pattern[::-1].copy(), (tokens, heads, dv)), dtype=dtype, device='cuda')
    slot = torch.tensor(slots, dtype=torch.int64, device='cuda')
    pairs = [cache((2, block, heads, d), torch.int8, 3),
             cache((2, block, heads, dv), torch.int8, -5),
             cache((2, block, heads), torch.float32, 2., 2),
             cache((2, block, heads), torch.float32, 3., 2)]
    bases, buffers = zip(*pairs)
    pointers = [t.data_ptr() for t in buffers]
    strides = [tuple(t.stride()) for t in buffers]
    aliases = [t[...] for t in buffers]
    # Complete initializers before constructing the old lazy readers. Merely
    # allocating/resolving a pointer must not materialize these later clones.
    initial = [array(t) for t in buffers]
    base_expected = [array(t) for t in bases]
    expected = [v.copy() for v in initial]
    for step in range(2):
        old = [t.clone() for t in buffers]
        old_consumers = [t.float() + 7. for t in buffers]
        old_expected = [v.copy() for v in expected]
        k = key if step == 0 else -key * .5
        v = val if step == 0 else -val * .5
        result = write_cache(k, v, *buffers, slot, kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD)
        assert result is None
        keys, values = array(k).astype(np.float32), array(v).astype(np.float32)
        for token, s in enumerate(slots):
            if s < 0:
                continue
            b, off = divmod(s, block)
            for data, out, scales in [(keys, expected[0], expected[2]), (values, expected[1], expected[3])]:
                amax = np.max(np.abs(data[token]), axis=-1)
                scale = np.maximum(amax / np.float32(127.), np.float32(1e-6))
                # Pinned Triton kernel explicitly rounds half away from zero,
                # then clamps and truncates at the INT8 store.
                q = data[token] * (np.float32(1.) / scale[:, None])
                quantized = np.clip(q + np.where(q >= 0, np.float32(.5), np.float32(-.5)), -128., 127.).astype(np.int8)
                out[b, off] = quantized
                scales[b, off] = scale
        for i, (buf, alias, before, consumer, want, was) in enumerate(zip(buffers, aliases, old, old_consumers, expected, old_expected)):
            assert buf.data_ptr() == pointers[i] == alias.data_ptr()
            assert tuple(buf.stride()) == strides[i]
            actual = array(buf)
            np.testing.assert_array_equal(actual, want)
            np.testing.assert_array_equal(array(alias), want)
            np.testing.assert_array_equal(array(before), was)
            np.testing.assert_array_equal(array(consumer), was.astype(np.float32) + 7.)
            assert np.isfinite(actual).all()
            save(f'{case}_{step}_buffer{i}', actual)
            save(f'{case}_{step}_old{i}', array(before))
            # Audit actual parent storage including offset and head padding.
            padded_shape = tuple(buf.shape[:-1]) + (int(buf.shape[-1]) + (8 if i < 2 else 2),)
            parent = base_expected[i][16:-16].reshape(padded_shape)
            parent[..., :buf.shape[-1]] = want
            np.testing.assert_array_equal(array(bases[i]), base_expected[i])
            save(f'{case}_{step}_backing{i}', array(bases[i]))
    save(f'{case}_key', array(key))
    save(f'{case}_value', array(val))
    save(f'{case}_slots', np.asarray(slots, dtype=np.int64))


@torch.inference_mode()
@pytest.mark.parametrize('bad', ['missing_mode', 'unknown_keyword'])
def test_invalid_call_rejected_without_writing(bad):
    key = torch.ones((1, 1, 8), dtype=torch.bfloat16, device='cuda')
    val = -key
    kc = torch.full((1, 4, 1, 8), 3, dtype=torch.int8, device='cuda')
    vc = torch.full_like(kc, -5)
    ks = torch.ones((1, 4, 1), dtype=torch.float32, device='cuda')
    vs = torch.full_like(ks, 2)
    slots = torch.tensor([0], dtype=torch.int64, device='cuda')
    outputs = (kc, vc, ks, vs)
    ptr = [t.data_ptr() for t in outputs]
    before = [array(t) for t in outputs]
    args = (key, val, kc, vc, ks, vs, slots)
    with pytest.raises(TypeError):
        if bad == 'missing_mode':
            write_cache(*args)
        else:
            write_cache(*args, kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD, unexpected=True)
    for i, t in enumerate(outputs):
        assert t.data_ptr() == ptr[i]
        np.testing.assert_array_equal(array(t), before[i])
