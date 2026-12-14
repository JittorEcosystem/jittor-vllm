"""Same-input Native and Adapter CUDA tests for FP16/U4B8 Marlin MoE."""
import importlib
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cuda


K = N = 128
EXPERTS = 4
TOP_K = 2
GUARD = 16
CASES = (
    pytest.param(3, 16, 1, False, id="m3-b16-channel-plain"),
    pytest.param(3, 16, K // 32, True, id="m3-b16-g32-weighted"),
    pytest.param(17, 32, 1, True, id="m17-b32-channel-weighted"),
    pytest.param(17, 32, K // 32, False, id="m17-b32-g32-plain"),
)


def _routes(m, block):
    rows = m * TOP_K
    by_expert = [[] for _ in range(EXPERTS)]
    for token in range(m):
        for rank in range(TOP_K):
            expert = (token + rank * (EXPERTS // TOP_K)) % EXPERTS
            by_expert[expert].append(token * TOP_K + rank)
    sorted_ids, expert_ids = [], []
    for expert, routed_rows in enumerate(by_expert):
        padded = routed_rows + [rows] * (-len(routed_rows) % block)
        sorted_ids.extend(padded)
        expert_ids.extend([expert] * (len(padded) // block))
    return (
        np.array(sorted_ids, dtype=np.int32),
        np.array(expert_ids, dtype=np.int32),
        np.array([len(sorted_ids)], dtype=np.int32),
    )


def _frozen_inputs(m, block, groups):
    rng = np.random.Generator(np.random.PCG64(17029))
    a = rng.normal(0.0, 0.125, size=(m, K)).astype(np.float16)
    second_a = rng.normal(0.0, 0.125, size=(m, K)).astype(np.float16)
    sorted_ids, expert_ids, padded_count = _routes(m, block)
    inputs = {
        "b_q_weight": rng.integers(
            -(2**31), 2**31, (EXPERTS, K // 16, 2 * N), dtype=np.int32
        ),
        "b_scales": np.full((EXPERTS, groups, N), 1 / 128, dtype=np.float16),
        "sorted_token_ids": sorted_ids,
        "expert_ids": expert_ids,
        "num_tokens_past_padded": padded_count,
        "topk_weights": rng.uniform(0.125, 0.875, size=(m, TOP_K)).astype(np.float32),
    }
    return a, second_a, inputs


@pytest.fixture
def cuda():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Marlin MoE requires CUDA SM80 or newer")
    importlib.import_module("vllm._custom_ops")
    from vllm.scalar_type import scalar_types

    return torch, scalar_types.uint4b8.id


def _to_cuda(torch, values):
    return torch.tensor(values, dtype=getattr(torch, values.dtype.name), device="cuda")


def _workspace(torch):
    sms = torch.cuda.get_device_properties(torch.device("cuda")).multi_processor_count
    return torch.zeros((4 * sms,), dtype=torch.int32, device="cuda")


def _output(torch, m):
    initial = np.full(m * TOP_K * N + 2 * GUARD, -19, dtype=np.float16)
    initial[:GUARD] = -73
    initial[-GUARD:] = 79
    backing = _to_cuda(torch, initial)
    output = backing[GUARD:-GUARD].view(m * TOP_K, N)
    return initial, backing, output


def _array(tensor):
    return tensor.detach().cpu().numpy().copy()


def _assert_bytes(actual, expected, name):
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name
    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8), err_msg=name)


def _gemm(torch, b_type_id, a, output, inputs, workspace, m, block, multiply):
    return torch.ops._moe_C.moe_wna16_marlin_gemm(
        a, output, inputs["b_q_weight"], None, inputs["b_scales"], None, None,
        None, None, None, workspace, inputs["sorted_token_ids"], inputs["expert_ids"],
        inputs["num_tokens_past_padded"], inputs["topk_weights"], block, TOP_K,
        multiply, b_type_id, m, N, K, True, False, True, False, -1, -1, -1,
    )


@pytest.mark.parametrize("m,block,groups,multiply", CASES)
def test_marlin_gemm_repeated_cuda(cuda, m, block, groups, multiply, request):
    torch, b_type_id = cuda
    first_a, second_a, frozen = _frozen_inputs(m, block, groups)
    a = _to_cuda(torch, first_a)
    inputs = {name: _to_cuda(torch, values) for name, values in frozen.items()}
    workspace = _workspace(torch)
    initial, backing, output = _output(torch, m)
    alias = output.view(-1)

    live = (a, output, alias, backing, workspace, *inputs.values())
    pointers = [tensor.data_ptr() for tensor in live]
    out_ptr = output.data_ptr()
    assert out_ptr == alias.data_ptr() == backing.data_ptr() + GUARD * output.element_size()
    assert out_ptr % 16 == 0

    previous = initial[GUARD:-GUARD].reshape(m * TOP_K, N)
    results = []
    for step, expected_a in enumerate((first_a, second_a)):
        if step:
            a.copy_(_to_cuda(torch, expected_a))

        old_clone = output.clone()
        old_reader = output.float() + 3.0
        returned = _gemm(torch, b_type_id, a, output, inputs, workspace, m, block, multiply)
        assert returned.is_cuda and returned.dtype == torch.float16
        current_reader = returned.float() * 2.0 + 1.0

        observed = _array(current_reader)
        actual = _array(output)
        assert np.isfinite(actual).all()
        assert np.any(actual != previous)
        np.testing.assert_array_equal(observed, actual.astype(np.float32) * 2.0 + 1.0)
        _assert_bytes(_array(old_clone), previous, "old clone")
        np.testing.assert_array_equal(_array(old_reader), previous.astype(np.float32) + 3.0)
        _assert_bytes(_array(returned), actual, "returned output")
        _assert_bytes(_array(alias), actual.reshape(-1), "output alias")
        backing_values = _array(backing)
        _assert_bytes(backing_values[:GUARD], initial[:GUARD], "leading guard")
        _assert_bytes(backing_values[-GUARD:], initial[-GUARD:], "trailing guard")
        _assert_bytes(backing_values[GUARD:-GUARD], actual.reshape(-1), "output backing")
        _assert_bytes(_array(a), expected_a, "activation")
        for name, tensor in inputs.items():
            _assert_bytes(_array(tensor), frozen[name], name)
        assert not _array(workspace).any()
        assert returned.data_ptr() == out_ptr
        assert [tensor.data_ptr() for tensor in live] == pointers
        results.append(actual)
        previous = actual

    capture = os.environ.get("MARLIN_CAPTURE")
    if capture:
        directory = Path(capture)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / f"{request.node.callspec.id}.npz",
            first=results[0], second=results[1], first_a=first_a, second_a=second_a, **frozen,
        )


@pytest.mark.skipif(
    os.environ.get("B1_ROLE") != "jittor",
    reason="Malformed metadata and locks are only safe to pass to the Adapter",
)
@pytest.mark.parametrize(
    "invalid,message",
    (
        pytest.param("activation_shape", "activation, packed weight, scale or output shape", id="activation-shape"),
        pytest.param("scale_dtype", "requires FP16 A/C/scales", id="scale-dtype"),
        pytest.param("duplicate_route", "unique valid routes", id="duplicate-route"),
        pytest.param("route_out_of_range", "unique valid routes", id="route-out-of-range"),
        pytest.param("expert_out_of_range", "invalid expert", id="expert-out-of-range"),
        pytest.param("padding_before_route", "unique valid routes", id="padding-before-route"),
        pytest.param("invalid_padded_count", "whole number of padded routing blocks", id="invalid-padded-count"),
        pytest.param("small_workspace", "workspace is too small", id="small-workspace"),
        pytest.param("dirty_workspace", "workspace must be zero initialized", id="dirty-workspace"),
        pytest.param("overlapping_output", "cannot overlap other operands", id="overlapping-output"),
    ),
)
def test_marlin_gemm_rejects_without_mutation(cuda, invalid, message):
    import jittor as jt

    torch, b_type_id = cuda
    m, block = 3, 16
    rows = m * TOP_K
    a_values, _, frozen = _frozen_inputs(m, block, K // 32)
    if invalid == "activation_shape":
        a_values = a_values[:, :-1].copy()
    elif invalid == "scale_dtype":
        frozen["b_scales"] = frozen["b_scales"].astype(np.float32)
    elif invalid == "duplicate_route":
        frozen["sorted_token_ids"][1] = frozen["sorted_token_ids"][0]
    elif invalid == "route_out_of_range":
        frozen["sorted_token_ids"][0] = rows + 1
    elif invalid == "expert_out_of_range":
        frozen["expert_ids"][0] = EXPERTS
    elif invalid == "padding_before_route":
        frozen["sorted_token_ids"][0] = rows
    elif invalid == "invalid_padded_count":
        frozen["num_tokens_past_padded"][0] -= 1

    a = _to_cuda(torch, a_values)
    assert isinstance(a, jt.Var) and a.is_cuda
    inputs = {name: _to_cuda(torch, values) for name, values in frozen.items()}
    workspace = _workspace(torch)
    _, backing, output = _output(torch, m)
    if invalid == "small_workspace":
        workspace = workspace[:1]
    elif invalid == "dirty_workspace":
        workspace[0] = 1
    elif invalid == "overlapping_output":
        output = inputs["b_scales"].view(-1)[:rows * N].view(rows, N)
        assert output.data_ptr() == inputs["b_scales"].data_ptr()

    live = {
        "activation": a, "workspace": workspace, "output": output,
        "alias": output.view(-1), "backing": backing, **inputs,
    }
    assert isinstance(output, jt.Var) and isinstance(workspace, jt.Var)
    before = {name: (tensor.data_ptr(), _array(tensor)) for name, tensor in live.items()}
    with pytest.raises(ValueError, match=message):
        _gemm(torch, b_type_id, a, output, inputs, workspace, m, block, True)
    for name, tensor in live.items():
        pointer, values = before[name]
        assert tensor.data_ptr() == pointer, name
        _assert_bytes(_array(tensor), values, name)
