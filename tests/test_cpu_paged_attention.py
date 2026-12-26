"""Compare CPU paged attention with a separate dense NumPy calculation."""

import os

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("JITTOR_VLLM_CPU_WHEEL") != "1" or os.environ.get("JT_BACKEND") != "cpu",
        reason="requires the verified CPU vLLM wheel and the Jittor CPU runtime",
    ),
]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_paged_attention(dtype):
    import jittor as jt
    import numpy as np
    import torch
    from vllm import _custom_ops as ops

    assert torch.Tensor._frontend_backend is jt
    tp = getattr(torch, dtype)
    rng = np.random.default_rng(920)

    def tensor(shape):
        return torch.tensor(rng.normal(size=shape).astype(np.float32), dtype=tp)

    def host(x):
        return x.float().cpu().numpy()

    keys = tensor((10, 2, 8))
    values = tensor((10, 2, 8))
    cache = torch.zeros((5, 2, 4, 16), dtype=tp)
    table = torch.tensor([[3, 1], [4, 2]], dtype=torch.int32)
    slots = torch.tensor([12, 13, 14, 15, 4, 5, 16, 17, 18, -1], dtype=torch.int64)
    kc, vc = cache.view(5, 2, 8, 8).chunk(2, dim=2)
    ops.cpu_attn_reshape_and_cache(keys, values, kc, vc, slots, "vec")
    expected = np.zeros((5, 2, 8, 8), dtype=np.float32)
    kh, vh = host(keys), host(values)
    for i, slot in enumerate(slots.tolist()[:-1]):
        page, offset = divmod(slot, 4)
        expected[page, :, offset] = kh[i]
        expected[page, :, offset + 4] = vh[i]
    np.testing.assert_array_equal(host(cache).reshape(expected.shape), expected)

    kc, vc = cache.view(5, 2, 8, 8).chunk(2, dim=2)
    for causal, counts in [(True, [4, 1]), (False, [6, 3]), (True, [1, 1])]:
        q = tensor((sum(counts), 4, 8))
        out = torch.zeros((sum(counts) + 1, 4, 8), dtype=tp)
        starts = torch.tensor([0, counts[0], sum(counts)], dtype=torch.int32)
        sizes = torch.tensor([6, 3], dtype=torch.int32)
        plan = ops.cpu_attn_get_scheduler_metadata(
            2, 4, 2, 8, sizes, tp, starts, causal, -1, "vec", True
        )
        ops.cpu_attention_with_kv_cache(
            q, kc, vc, out[:-1], starts, sizes, 0.5, causal, None, -1, table, 0., plan, None
        )
        ref = np.zeros_like(host(out))
        qh = host(q)
        for n, (size, pre, start) in enumerate([(6, 0, 0), (3, 6, counts[0])]):
            for i in range(counts[n]):
                end = pre + (size - counts[n] + i + 1 if causal else size)
                for h in range(4):
                    score = kh[pre:end, h // 2] @ qh[start + i, h] * 0.5
                    w = np.exp(score - score.max())
                    ref[start + i, h] = w @ vh[pre:end, h // 2] / w.sum()
        rtol, atol = (0.012, 0.008) if dtype == "bfloat16" else (3.e-5, 3.e-6)
        np.testing.assert_allclose(host(out), ref, rtol=rtol, atol=atol)

    with pytest.raises(NotImplementedError):
        ops.cpu_attn_reshape_and_cache(keys, values, kc, vc, slots, "vec", kv_cache_dtype="fp8")
    assert jt.core.backend_fallback_count() == 0


def test_mrope_prompt_and_completion_alias():
    import jittor as jt
    import numpy as np
    import torch
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    from vllm.v1.utils import CpuGpuBuffer

    assert torch.Tensor._frontend_backend is jt
    buf = CpuGpuBuffer((3, 8), dtype=torch.int64, device=torch.device("cpu"), pin_memory=False)
    buf.cpu.fill_(-7)
    buf.cpu[:, :2] = torch.tensor([[0, 1], [0, 3], [3, 1]], dtype=torch.int64)
    expected = buf.cpu.numpy().copy()
    for offset, context, size in [(2, 12, 3), (5, 15, 1)]:
        for target in (buf.np, expected):
            MRotaryEmbedding.get_next_input_positions_tensor(target, offset, -1, context, size)
        np.testing.assert_array_equal(buf.cpu.numpy(), expected)
    assert expected.tolist() == [
        [0, 1, 11, 12, 13, 14, -7, -7],
        [0, 3, 11, 12, 13, 14, -7, -7],
        [3, 1, 11, 12, 13, 14, -7, -7],
    ]
    with pytest.raises(ValueError):
        MRotaryEmbedding.get_next_input_positions_tensor(buf.np, 7, -1, 17, 2)
    assert jt.core.backend_fallback_count() == 0


def _op_inputs():
    import torch

    return [
        torch.tensor([0, 2, 2, 4], dtype=torch.int32),
        torch.tensor([3, 4, 2, 7], dtype=torch.int64),
        torch.tensor([[1, 2], [-1, -1], [2, 0], [-2, -2]], dtype=torch.int32),
        torch.full((6,), -11, dtype=torch.int64),
        4,
    ]


def test_slot_mapping_with_empty_sequence_and_unused_capacity():
    import torch

    args = _op_inputs()
    torch.ops._C.compute_slot_mapping_kernel_impl(*args)
    assert args[3].tolist() == [7, 8, 10, 3, -11, -11]


@pytest.mark.parametrize("bad", [
    "zero", "negative", "missing-row", "offset", "positions", "destination",
    "logical-page", "physical-page", "float-table", "float-offsets",
    "float-positions", "narrow-destination", "overflow", "nested-positions",
])
def test_slot_mapping_validates_the_whole_batch_before_copy(bad):
    import torch

    starts, pos, table, dest, block = _op_inputs()
    if bad == "zero":
        block = 0
    elif bad == "negative":
        block = -4
    elif bad == "missing-row":
        table = table[:2]
    elif bad == "offset":
        starts = torch.tensor([0, 2, 1, 4], dtype=torch.int32)
    elif bad == "positions":
        pos = pos[:3]
    elif bad == "destination":
        dest = dest[:3]
    elif bad == "logical-page":
        pos[-1] = 8
    elif bad == "physical-page":
        table[2, 1] = -1
    elif bad == "float-table":
        table = table.float()
    elif bad == "float-offsets":
        starts = starts.float()
    elif bad == "float-positions":
        pos = pos.float()
    elif bad == "narrow-destination":
        dest = dest.int()
    elif bad == "overflow":
        table = table.long()
        table[2, 1] = 1 << 61
    elif bad == "nested-positions":
        pos = pos.reshape(4, 1)
    before = dest.tolist()
    with pytest.raises(ValueError):
        torch.ops._C.compute_slot_mapping_kernel_impl(starts, pos, table, dest, block)
    assert dest.tolist() == before


@pytest.mark.parametrize("bad", ["range", "negative", "float", "matrix"])
def test_bad_tail_slot_does_not_publish_either_cache_half(bad):
    import torch
    from vllm import _custom_ops as ops

    kv = torch.ones((3, 1, 4))
    cache = torch.zeros((2, 1, 4, 4))
    kc, vc = cache.chunk(2, dim=2)
    slots = torch.tensor([0, 1, 4 if bad == "range" else -2 if bad == "negative" else 2],
                         dtype=torch.int64)
    if bad == "float":
        slots = slots.float()
    elif bad == "matrix":
        slots = slots[:, None]
    with pytest.raises(ValueError):
        ops.cpu_attn_reshape_and_cache(kv, kv, kc, vc, slots, "vec")
    assert cache.abs().sum().item() == 0


@pytest.mark.parametrize("fault", ["page", "negative", "short", "bad-row", "float-table",
                                   "stale", "wrong-type", "mask", "empty", None])
def test_validate_all_sequences_before_writing_output(fault):
    import torch
    from vllm import _custom_ops as ops

    # An empty row separates two active sequences. The final row can fail after
    # a valid first row, leaving the caller's output and both KV views intact.
    kc = torch.zeros((2, 1, 2, 4))
    vc = torch.tensor([1., 3., 5., 7.]).view(2, 1, 2, 1).expand(2, 1, 2, 4).contiguous()
    table = torch.tensor([[0, -1], [-1, -1], [0, 1]], dtype=torch.int32)
    offsets = torch.tensor([0, 1, 1, 3], dtype=torch.int32)
    sizes = torch.tensor([2, 0, 4], dtype=torch.int32)
    if fault == "empty":
        offsets = torch.zeros((4,), dtype=torch.int32)
    q = torch.zeros((3, 2, 4))
    out = torch.full_like(q, -9.)
    flags = torch.tensor([False, True, True], dtype=torch.bool)
    plan = ops.cpu_attn_get_scheduler_metadata(
        3, 2, 1, 4, sizes, q.dtype, offsets, False, -1, "vec", False,
        dynamic_causal=flags)
    if fault in ("negative", "page"):
        table[2, 1] = -1 if fault == "negative" else 2
    elif fault == "short":
        table = table[:, :1]
    elif fault == "bad-row":
        table = table[:2]
    elif fault == "float-table":
        table = table.float()
    elif fault == "stale":
        plan[2, 3] = 1
    elif fault == "wrong-type":
        plan = plan.float()
    elif fault == "mask":
        flags = flags.int()

    def call():
        ops.cpu_attention_with_kv_cache(
            q, kc, vc, out, offsets, sizes, 0.5, False, None, -1,
            table, 0., plan, None, dynamic_causal=flags)

    if fault in ("empty", None):
        call()
    else:
        with pytest.raises(ValueError):
            call()
    expected = [2., 3., 4.] if fault is None else [-9.] * 3
    assert out.tolist() == [[[x] * 4] * 2 for x in expected]
    assert kc.sum().item() == 0 and vc.sum().item() == 64
