"""Numerical checks for vLLM's private CPU decode and expert operators."""

import math
import os

import numpy as np
import pytest


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("JITTOR_VLLM_CPU_WHEEL") != "1" or os.environ.get("JT_BACKEND") != "cpu",
        reason="requires the verified CPU vLLM wheel and the Jittor CPU runtime",
    ),
]


@pytest.fixture
def frontend():
    import jittor as jt
    import torch
    from vllm import _custom_ops as ops

    assert torch.Tensor._frontend_backend is jt
    yield torch, ops
    assert jt.core.backend_fallback_count() == 0


def test_cpu_registration_keeps_existing_operators(frontend):
    from jittor_vllm import custom_ops

    torch, _ = frontend
    names = ("prepack_moe_weight", "cpu_fused_moe", "mla_decode_kvcache", "gelu_quick")
    before = {name: getattr(torch.ops._C, name) for name in names}
    registered = custom_ops.register(torch)
    for name in names:
        assert registered.count(name) == 1
        assert getattr(torch.ops._C, name) is before[name]


def test_fp4_overloads_are_import_only(frontend):
    torch, _ = frontend
    quant = torch.ops._C.scaled_fp4_quant
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    scale = torch.ones(1)
    out = torch.full((1, 8), 17, dtype=torch.uint8)
    out_scale = torch.full((1, 1), 23, dtype=torch.uint8)
    with pytest.raises(NotImplementedError, match="scaled_fp4_quant"):
        quant(x, scale, False)
    with pytest.raises(NotImplementedError, match=r"scaled_fp4_quant\.out"):
        quant.out(x, scale, False, output=out, output_scale=out_scale)
    np.testing.assert_array_equal(out.numpy(), np.full((1, 8), 17, dtype=np.uint8))
    np.testing.assert_array_equal(out_scale.numpy(), np.array([[23]], dtype=np.uint8))


def test_quick_gelu_writes_original_buffer(frontend):
    torch, _ = frontend
    values = np.array([[-4., -0.3, 0., 1., 3.]], np.float32)
    x = torch.tensor(values)
    output = torch.full_like(x, -7)
    alias = output.view(-1)
    torch.ops._C.gelu_quick(output, x)
    expected = values / (1. + np.exp(-1.702 * values))
    np.testing.assert_allclose(alias.numpy(), expected.ravel(), rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(x.numpy(), values)
    with pytest.raises(ValueError):
        torch.ops._C.gelu_quick(output[:, :1], x)


def test_mla_decode_reads_only_live_pages(frontend):
    torch, ops = frontend
    rng = np.random.default_rng(92)
    query = rng.normal(size=(3, 2, 6)).astype(np.float32)
    cache = rng.normal(size=(4, 3, 6)).astype(np.float32)
    cache[1, 2] = np.nan
    table = torch.tensor([[3, 1], [0, -1], [-1, -1]], dtype=torch.int32)
    lengths = torch.tensor([5, 2, 0], dtype=torch.int32)
    out = torch.full((3, 2, 4), -9., dtype=torch.float32)
    ops.mla_decode_kvcache_cpu(out, torch.tensor(query), torch.tensor(cache), 0.5, table, lengths)
    expected = np.zeros((3, 2, 4), dtype=np.float32)
    for i, kv in enumerate((np.concatenate([cache[3], cache[1, :2]]), cache[0, :2])):
        scores = query[i] @ kv.T * 0.5
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        expected[i] = (weights / weights.sum(axis=-1, keepdims=True)) @ kv[:, :4]
    np.testing.assert_allclose(out.numpy(), expected, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("length,page", [(1, -1), (1, 2), (4, 0), (-1, 0)])
def test_invalid_mla_request_leaves_all_outputs_intact(frontend, length, page):
    torch, ops = frontend
    out = torch.full((2, 1, 3), -4., dtype=torch.float32)
    with pytest.raises(ValueError):
        ops.mla_decode_kvcache_cpu(
            out, torch.ones((2, 1, 5)), torch.ones((2, 3, 5)), 1.,
            torch.tensor([[0], [page]], dtype=torch.int32),
            torch.tensor([2, length], dtype=torch.int32),
        )
    np.testing.assert_array_equal(out.numpy(), np.full((2, 1, 3), -4., dtype=np.float32))


def _reference_activation(x, act):
    if act == "swigluoai":
        gate = np.minimum(x[::2], 7.)
        up = np.clip(x[1::2], -7., 7.)
        return (up + 1.) * gate / (1. + np.exp(-1.702 * gate))
    gate, up = np.split(x, 2)
    if act == "silu":
        return gate * up / (1. + np.exp(-gate))
    if act == "gelu":
        smooth = np.vectorize(math.erf)(gate / math.sqrt(2.))
    else:
        smooth = np.tanh(math.sqrt(2. / math.pi) * (gate + 0.044715 * gate**3))
    return 0.5 * gate * (1. + smooth) * up


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh", "swigluoai"])
@pytest.mark.parametrize("skip_weighted", [False, True])
def test_cpu_moe_routes_with_and_without_bias(frontend, act, skip_weighted):
    torch, ops = frontend
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 8)).astype(np.float32)
    w13 = rng.normal(0, 0.2, (3, 8, 8)).astype(np.float32)
    w2 = rng.normal(0, 0.2, (3, 8, 4)).astype(np.float32)
    bias13 = rng.normal(0, 0.2, (3, 8)).astype(np.float32)
    bias2 = rng.normal(0, 0.2, (3, 8)).astype(np.float32)
    ids = np.array([[2, 0], [1, 2], [0, 0]], dtype=np.int32)
    weights = np.array([[0.8, 0.2], [0.3, 0.7], [0.2, 0.8]], dtype=np.float32)
    if skip_weighted:
        ids, weights = ids[:, :1].copy(), weights[:, :1].copy()
    packed = []
    for w in (w13, w2):
        packed.append(ops.cpu_prepack_moe_weight(torch.tensor(w), "vec"))
        np.testing.assert_array_equal(packed[-1].numpy(), w)
    y = ops.cpu_fused_moe(
        torch.tensor(x), *packed, None if skip_weighted else torch.tensor(bias13),
        None if skip_weighted else torch.tensor(bias2), torch.tensor(weights),
        torch.tensor(ids), act, "vec", skip_weighted,
    )
    expected = np.zeros_like(x)
    for row, routes in enumerate(ids):
        for route, expert in enumerate(routes):
            h = x[row] @ w13[expert].T
            if not skip_weighted:
                h += bias13[expert]
            z = _reference_activation(h, act) @ w2[expert].T
            expected[row] += z if skip_weighted else (z + bias2[expert]) * weights[row, route]
    np.testing.assert_allclose(y.numpy(), expected, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("tokens", [1, 0])
def test_cpu_moe_rejects_preweighted_multiple_routes_before_write(frontend, tokens):
    torch, _ = frontend
    output = torch.full((tokens, 4), -7., dtype=torch.float32)
    with pytest.raises(ValueError, match="skip_weighted"):
        torch.ops._C.cpu_fused_moe(
            output, torch.ones((tokens, 4)), torch.ones((2, 6, 4)), torch.ones((2, 4, 3)),
            None, None, torch.ones((tokens, 2)), torch.zeros((tokens, 2), dtype=torch.int32),
            True, "silu", "vec",
        )
    np.testing.assert_array_equal(output.numpy(), np.full((tokens, 4), -7., dtype=np.float32))


def test_cpu_moe_accepts_upstream_keyword_arguments(frontend):
    torch, _ = frontend
    weight = torch.ones((1, 2, 1))
    packed = torch.zeros_like(weight)
    torch.ops._C.prepack_moe_weight(weight=weight, packed_weight=packed, isa="vec")
    np.testing.assert_array_equal(packed.numpy(), weight.numpy())
    output = torch.full((1, 1), -7., dtype=torch.float32)
    torch.ops._C.cpu_fused_moe(
        output=output, input=torch.ones((1, 1)), w13=packed, w2=torch.ones((1, 1, 1)),
        w13_bias=None, w2_bias=None, topk_weights=torch.ones((1, 1)),
        topk_id=torch.zeros((1, 1), dtype=torch.int32), skip_weighted=True, act="silu", isa="vec",
    )
    np.testing.assert_allclose(output.numpy(), [[1. / (1. + math.exp(-1.))]], rtol=1e-6)


def test_invalid_expert_leaves_output_intact(frontend):
    torch, _ = frontend
    output = torch.full((2, 4), -2., dtype=torch.float32)
    with pytest.raises(ValueError, match="expert index"):
        torch.ops._C.cpu_fused_moe(
            output, torch.ones((2, 4)), torch.ones((2, 6, 4)), torch.ones((2, 4, 3)),
            None, None, torch.ones((2, 1)), torch.tensor([[0], [2]], dtype=torch.int32),
            False, "silu", "vec",
        )
    np.testing.assert_array_equal(output.numpy(), np.full((2, 4), -2., dtype=np.float32))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_low_precision_expert_rounds_activation_before_down_projection(frontend, dtype):
    torch, ops = frontend
    tp = getattr(torch, dtype)
    x = torch.ones((1, 1), dtype=tp)
    w13 = ops.cpu_prepack_moe_weight(torch.ones((1, 2, 1), dtype=tp), "vec")
    w2 = ops.cpu_prepack_moe_weight(torch.full((1, 1, 1), 8., dtype=tp), "vec")
    # The exact power-of-two scale and the cancelling bias expose even a
    # one-bit change in the hidden projection's rounding point.
    bias = torch.tensor([[-8. / (1. + math.exp(-1.))]], dtype=tp)
    y = ops.cpu_fused_moe(
        x, w13, w2, None, bias, torch.ones((1, 1)),
        torch.zeros((1, 1), dtype=torch.int32), "silu", "vec",
    )
    assert y.dtype == tp
    np.testing.assert_array_equal(y.float().numpy(), np.zeros((1, 1), dtype=np.float32))
