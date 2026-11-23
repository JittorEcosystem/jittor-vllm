"""Weighted eager fused RMSNorm preserves caller storage and pending readers."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import vllm.kernels  # Register the unchanged IR provider implementations.
from vllm import _custom_ops as ops, ir


def round_dtype(value, dtype):
    return torch.tensor(value, dtype=dtype, device='cpu').float().numpy()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape,epsilon', [((3, 64), 1e-6), ((2, 3, 128), 1e-5)])
@torch.inference_mode()
def test_weighted_fused_storage_readers_and_ir_overloads(dtype, shape, epsilon):
    count = int(np.prod(shape))
    sequence = np.arange(count, dtype=np.int32).reshape(shape)
    # These dyadic sums are exactly representable in all three input formats,
    # keeping this storage regression independent of sum-rounding differences.
    values = ((sequence % 31 - 15) / 16).astype(np.float32)
    residual_values = ((sequence % 17 - 8) / 32).astype(np.float32)
    weight_values = ((np.arange(shape[-1]) % 13 + 8) / 16).astype(np.float32)
    weight = torch.tensor(weight_values, dtype=dtype, device='cuda')
    offset = 16
    x_parent = torch.full((count+2*offset,), -19., dtype=dtype, device='cuda')
    r_parent = torch.full((count+2*offset,), -23., dtype=dtype, device='cuda')
    x = x_parent[offset:offset+count].view(shape)
    residual = r_parent[offset:offset+count].view(shape)
    x.copy_(torch.tensor(values, dtype=dtype, device='cuda'))
    residual.copy_(torch.tensor(residual_values, dtype=dtype, device='cuda'))
    x_sibling = x_parent[offset:offset+count].view(shape)
    r_sibling = r_parent[offset:offset+count].view(shape)
    aliases = (x, residual, x_parent, r_parent, x_sibling, r_sibling)
    # Materialize storage aliases before the writes. Pending clone readers
    # are created later, immediately before each operator call.
    pointers = [value.data_ptr() for value in aliases]
    tolerance = ir.ops.fused_add_rms_norm.get_tolerance(dtype)
    for step in range(2):
        before = x.float().cpu().numpy().copy()
        previous = residual.float().cpu().numpy().copy()
        weights = weight.float().cpu().numpy().copy()
        summed = round_dtype(before + previous, dtype)
        scale = np.float32(1.) / np.sqrt(np.mean(
            summed * summed, axis=-1, keepdims=True, dtype=np.float32) + np.float32(epsilon))
        expected = round_dtype(round_dtype(summed * scale, dtype) * weights, dtype)

        # The default overload must leave its input allocations and values
        # intact, while returning separate normalized and carried buffers.
        default_x, default_r = x.clone(), residual.clone()
        default_pointers = (default_x.data_ptr(), default_r.data_ptr())
        with ir.ops.fused_add_rms_norm.set_priority(['vllm_c']):
            default_output, default_carried = ir.ops.fused_add_rms_norm(
                default_x, default_r, weight, epsilon)
        assert default_output.data_ptr() != default_pointers[0]
        assert default_carried.data_ptr() != default_pointers[1]
        np.testing.assert_array_equal(default_x.float().cpu().numpy(), before)
        np.testing.assert_array_equal(default_r.float().cpu().numpy(), previous)

        pending_x, pending_r = x.clone(), residual.clone()
        # No host read or explicit sync is allowed between creating these
        # readers and the write. Public copy_ owns their lifetime handling.
        if step == 0:
            assert ops.fused_add_rms_norm(x, residual, weight, epsilon) is None
            output, carried = x, residual
        else:
            with ir.ops.fused_add_rms_norm.set_priority(['vllm_c']):
                output, carried = ir.ops.fused_add_rms_norm.maybe_inplace(
                    x, residual, weight, epsilon)
        consumed_x, consumed_r = output.float()+1, carried.float()+1
        assert output.data_ptr() == pointers[0] and carried.data_ptr() == pointers[1]
        assert [value.data_ptr() for value in aliases] == pointers
        actual = output.float().cpu().numpy()
        actual_carried = carried.float().cpu().numpy()
        np.testing.assert_allclose(actual, expected, **tolerance)
        np.testing.assert_array_equal(actual_carried, summed)
        np.testing.assert_array_equal(consumed_x.cpu().numpy(), actual+1)
        np.testing.assert_array_equal(consumed_r.cpu().numpy(), summed+1)
        np.testing.assert_array_equal(pending_x.float().cpu().numpy(), before)
        np.testing.assert_array_equal(pending_r.float().cpu().numpy(), previous)
        np.testing.assert_array_equal(x_sibling.float().cpu().numpy(), actual)
        np.testing.assert_array_equal(r_sibling.float().cpu().numpy(), actual_carried)
        for parent, expected_rows, sentinel in ((x_parent, actual, -19.),
                                                (r_parent, actual_carried, -23.)):
            parent_values = parent.float().cpu().numpy()
            assert np.all(parent_values[:offset] == sentinel)
            assert np.all(parent_values[offset+count:] == sentinel)
            np.testing.assert_array_equal(parent_values[offset:offset+count], expected_rows.reshape(-1))
        np.testing.assert_array_equal(weight.float().cpu().numpy(), weights)
        torch.testing.assert_close(output, default_output, atol=0., rtol=0.)
        torch.testing.assert_close(carried, default_carried, atol=0., rtol=0.)
        root = os.environ.get('B1_OUT')
        if root:
            suffix = str(dtype).split('.')[-1] + '_' + 'x'.join(map(str, shape)) + '_' + str(step) + '.npy'
            for name, value in (('input', before), ('residualinput', previous), ('weight', weights),
                                ('output', actual), ('carried', actual_carried),
                                ('default_output', default_output.float().cpu().numpy()),
                                ('default_carried', default_carried.float().cpu().numpy())):
                np.save(Path(root) / ('fused_rmsnorm_' + name + '_' + suffix), value, allow_pickle=False)
        if step == 0:
            x.copy_(torch.tensor(values * -.5, dtype=dtype, device='cuda'))
            residual.copy_(torch.tensor(residual_values * .25, dtype=dtype, device='cuda'))
