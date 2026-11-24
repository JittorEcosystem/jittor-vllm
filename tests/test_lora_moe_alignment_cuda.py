"""Frozen LoRA routing, enable-state changes, output backing and reuse checks."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops

# rows, topk, experts, block, slots, mapped, int64
CASES = [(1, 2, 4, 4, 1, False, False), (17, 3, 8, 4, 3, False, True),
         (65, 6, 128, 16, 4, True, False), (200, 12, 64, 16, 4, False, True),
         (33, 2, 64, 128, 2, True, False), (0, 2, 8, 16, 1, False, True),
         (257, 6, 257, 16, 32, False, False), (8, 2, 8, 1, 2, False, False),
         (1, 2, 992, 16, 64, False, True), (2, 3, 8, 4, 1, False, True)]


def canonical(raw, experts, block, total):
    ids, exp, _ = raw
    ids = ids.copy()
    for s in range(total.size):
        if total[s] < 0: continue
        for e in range(experts):
            positions = np.flatnonzero(np.repeat(exp[s], block)[:ids.shape[1]] == e)
            ids[s, positions] = np.sort(ids[s, positions])
    return ids


@pytest.mark.parametrize('rows,topk,experts,block,slots,mapped,int64', CASES)
def test_route_membership_lifecycle_and_backing(rows, topk, experts, block, slots, mapped, int64):
    rng = np.random.default_rng(62)
    npdtype = np.int64 if int64 else np.int32
    values = rng.integers(0, experts, size=(rows, topk), dtype=npdtype)
    if values.size >= 3: values.flat[:3] = [-1, experts, experts + 2]
    token_map = rng.integers(-1, slots, size=rows, dtype=np.int32)
    if (rows, topk, experts, slots, int64) == (2, 3, 8, 1, True):
        values[:] = [[0, 2**32, 2**32 + 1], [-2**32, -2**32 - 1, 2**63 - 1]]
        token_map[:] = 0
    active = np.full(slots + 2, -1, np.int32)
    active[:slots + 1] = np.arange(-1, slots, dtype=np.int32)
    active[-1] = 0  # Native ignores entries after the first max_loras+1.
    if slots == 2: active[2] = 99
    enabled = np.ones(slots + 1, np.int32)
    if slots > 1: enabled[0] = 0
    mapping = np.arange(experts, dtype=np.int32)
    if mapped:
        mapping[:] = -1; mapping[::2] = np.arange((experts + 1) // 2, dtype=np.int32)[::-1]
    n = values.size; capacity = min(n * block, n + experts * (block - 1))
    capacity = ((capacity + block - 1) // block) * block
    blocks = (capacity + block - 1) // block
    inputs = [torch.tensor(values, device='cuda', dtype=torch.int64 if int64 else torch.int32),
              torch.tensor(token_map, device='cuda', dtype=torch.int32),
              torch.tensor(enabled, device='cuda', dtype=torch.int32),
              torch.tensor(active, device='cuda', dtype=torch.int32)]
    mp = torch.tensor(mapping, device='cuda', dtype=torch.int32) if mapped else None
    sizes = [slots * capacity, slots * blocks, slots]
    guards = [torch.full((x + 2,), -93, device='cuda', dtype=torch.int32) for x in sizes]
    outputs = [x[1:size + 1] for x, size in zip(guards, sizes)]
    before = [np.full((slots, capacity), -93, np.int32), np.full((slots, blocks), -93, np.int32), np.full(slots, -93, np.int32)]
    tensors = [*inputs, *guards, *outputs] + ([mp] if mapped else [])
    pointers = [x.data_ptr() for x in tensors]
    label = f'{rows}_{topk}_{experts}_{block}_{slots}_{int(mapped)}_{int(int64)}'
    for step in range(2):
        if step:
            values = np.where((values >= 0) & (values < experts), (values + 1) % experts, values).astype(npdtype)
            token_map = np.where(token_map < 0, slots - 1, (token_map + 1) % slots).astype(np.int32)
            enabled[:] = 1
            if slots > 1: enabled[-2] = 0
            active[:slots + 1] = active[:slots + 1][::-1]
            if slots > 2: active[active == 1] = -1
            inputs[0].copy_(torch.tensor(values, device='cuda', dtype=inputs[0].dtype))
            inputs[1].copy_(torch.tensor(token_map, device='cuda', dtype=torch.int32))
            inputs[2].copy_(torch.tensor(enabled, device='cuda', dtype=torch.int32))
            inputs[3].copy_(torch.tensor(active, device='cuda', dtype=torch.int32))
        # A pending lazy reader must retain the previous output after external stores.
        old = [x.clone() for x in outputs]
        assert ops.moe_lora_align_block_size(inputs[0], inputs[1], experts, block, slots,
            capacity, blocks, *outputs, inputs[2], inputs[3], mp) is None
        int(outputs[2].sum().item())  # Immediate CUDA consumer; no test pre-sync.
        raw = [outputs[0].cpu().numpy().reshape(slots, capacity), outputs[1].cpu().numpy().reshape(slots, blocks), outputs[2].cpu().numpy()]
        expected = [x.copy() for x in before]
        # Native get_local_expert_id assigns each route to C++ int before checking.
        flat = values.astype(np.int32).reshape(-1)
        valid = (flat >= 0) & (flat < experts)
        local = np.where(valid, mapping[np.clip(flat, 0, experts - 1)], -1) if mapped else flat
        for slot in range(slots):
            if slot not in active[:slots + 1] or not enabled[slot]: continue
            expected[0][slot] = n; expected[1][slot] = -1; offset = 0
            for expert in range(experts):
                ids = np.flatnonzero(valid & (local == expert) & (np.repeat(token_map, topk) == slot))
                pad = ((ids.size + block - 1) // block) * block
                expected[0][slot, offset:offset + ids.size] = ids
                expected[1][slot, offset // block:(offset + pad) // block] = expert
                offset += pad
            expected[2][slot] = offset
        np.testing.assert_array_equal(raw[1], expected[1]); np.testing.assert_array_equal(raw[2], expected[2])
        normalized = canonical(raw, experts, block, expected[2])
        np.testing.assert_array_equal(normalized, canonical(expected, experts, block, expected[2]))
        for i, (guard, array, previous) in enumerate(zip(guards, raw, before)):
            np.testing.assert_array_equal(guard.cpu().numpy(), np.concatenate([[-93], array.reshape(-1), [-93]]))
            np.testing.assert_array_equal(old[i].cpu().numpy().reshape(previous.shape), previous)
        for t, ref in zip(inputs, [values, token_map, enabled, active]): np.testing.assert_array_equal(t.cpu().numpy(), ref)
        if mapped: np.testing.assert_array_equal(mp.cpu().numpy(), mapping)
        assert pointers == [x.data_ptr() for x in tensors]
        root = os.environ.get('B1_OUT')
        if root:
            for i, array in enumerate([normalized, raw[1], raw[2]]): np.save(Path(root) / f'lora_{label}_s{step}_o{i}.npy', array, allow_pickle=False)
            for i, array in enumerate(raw): np.save(Path(root) / f'raw_lora_{label}_s{step}_o{i}.npy', array, allow_pickle=False)
        before = [x.copy() for x in raw]
