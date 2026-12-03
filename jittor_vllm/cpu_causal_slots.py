"""CPU slot metadata and its original V1 registry warmup use one provider."""
from functools import wraps
import sys
from types import CodeType

from jittor.compat.transaction import set_attr
from . import cpu_generation as api

SOURCE_SHA256 = '15ba042b9e55a7ff79cde1fd1be598ec4d038a569556324ed83e2dbd8c66dac4'
_MARKER = '_jittor_cpu_causal_slot_provider'


def stage_slots(table, counts, starts, positions, block_size, max_tokens,
                pad_id, destination):
    import numpy as np
    import torch
    from .buffers import _acl_compute_v1_slot_mapping
    api.tensors(destination)
    table, counts = np.asarray(table), np.asarray(counts)
    if (table.ndim != 2 or counts.ndim != 1 or table.shape[0] != len(counts)
            or table.dtype != np.int32 or counts.dtype != np.int32
            or np.any(counts < 0) or np.any(counts > table.shape[1])
            or destination.dtype != torch.int64
            or tuple(destination.shape) != (max_tokens,)):
        raise ValueError('CPU causal slot storage/counts changed')
    for row, count in zip(table, counts):
        if np.any(row[:count] < 0):raise ValueError('CPU causal physical block must be nonnegative')
    host = _acl_compute_v1_slot_mapping(table, counts, starts, positions,
                                       block_size, max_tokens, pad_id)
    destination.copy_(torch.from_numpy(host))
    destination.sync()


def warmup_slots(key, pad_id):
    import numpy as np
    import torch
    api.frontend()
    for name in ('kv_cache_block_size', 'blocks_per_kv_block',
                 'cp_kv_cache_interleave_size', 'block_table_stride', 'block_size'):
        if type(getattr(key, name)) is not int or getattr(key, name) <= 0:
            raise ValueError('Invalid CPU causal slot warmup key: ' + name)
    if (key.total_cp_world_size != 1 or key.total_cp_rank != 0
            or key.kv_cache_block_size % key.blocks_per_kv_block):
        raise NotImplementedError('CPU causal slot warmup requires singleton CP')
    # Triton specialization representatives are not runtime block geometry.
    size = key.kv_cache_block_size // key.blocks_per_kv_block
    destination = torch.empty((4,), dtype=torch.int64, device='cpu')
    stage_slots(np.array([[2, 5]], dtype=np.int32), np.array([2], dtype=np.int32),
                [0, 3], [0, size - 1, size], size, 4, pad_id, destination)
    expected = np.array([2 * size, 3 * size - 1, 5 * size, pad_id], dtype=np.int64)
    if not np.array_equal(destination.numpy(), expected):
        raise RuntimeError('CPU causal slot warmup produced incorrect mapping')


def patch(module):
    api.frontend()
    path = api.guard_module(module, SOURCE_SHA256)
    if getattr(module, _MARKER, None) is not None:
        compute, warmup = getattr(module, _MARKER)
        if (module.BlockTable.compute_slot_mapping is not compute
                or module.ComputeSlotMappingKernel.compile is not warmup):
            raise RuntimeError('CPU causal slot provider ownership changed')
        return False
    top = compile(path.read_bytes(), str(path), 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    originals = []
    for cls, name in ((module.BlockTable, 'compute_slot_mapping'),
                      (module.ComputeSlotMappingKernel, 'compile')):
        cls_code = next(c for c in top.co_consts if isinstance(c, CodeType) and c.co_name == cls.__name__)
        expected = next(c for c in cls_code.co_consts if isinstance(c, CodeType) and c.co_name == name)
        method = getattr(cls, name)
        if (method.__code__ != expected or method.__globals__ is not vars(module)
                or method.__closure__ is not None):
            raise RuntimeError('Original CPU causal slot callable changed: ' + name)
        originals.append(method)
    original_compute, original_compile = originals

    @wraps(original_compute)
    def compute(self, num_reqs, query_start_loc, positions):
        if not api.selected():return original_compute(self, num_reqs, query_start_loc, positions)
        api.tensors(query_start_loc, positions, self.slot_mapping.gpu)
        import torch
        if (type(self) is not module.BlockTable or str(self.device) != 'cpu'
                or self.pcp_world_size != 1 or self.dcp_world_size != 1
                or self.pcp_rank != 0 or self.dcp_rank != 0):
            raise NotImplementedError('CPU causal slots require original singleton CPU BlockTable')
        if self.slot_mapping_mode == module.SlotMappingMode.NONE:return
        if (self.slot_mapping_mode != module.SlotMappingMode.TOKEN_TO_KV_SLOT
                or type(num_reqs) is not int or not 0 <= num_reqs <= self.max_num_reqs
                or query_start_loc.ndim != 1 or positions.ndim != 1
                or query_start_loc.dtype not in (torch.int32, torch.int64)
                or positions.dtype not in (torch.int32, torch.int64)):
            raise ValueError('CPU causal slot request metadata changed')
        stage_slots(self.block_table.np[:num_reqs], self.num_blocks_per_row[:num_reqs],
                    query_start_loc.numpy()[:num_reqs + 1], positions.numpy(),
                    self.block_size, self.max_num_batched_tokens, module.PAD_SLOT_ID,
                    self.slot_mapping.gpu)

    @wraps(original_compile)
    def warmup(self, key):
        if not api.selected():return original_compile(self, key)
        api.frontend()
        if (type(self) is not module.ComputeSlotMappingKernel
                or type(key) is not module.ComputeSlotMappingKernel.CompileKey
                or module._COMPUTE_SLOT_MAPPING_KERNEL is not self):
            raise RuntimeError('CPU causal slot warmup receiver/key changed')
        return warmup_slots(key, module.PAD_SLOT_ID)

    set_attr(module.BlockTable, 'compute_slot_mapping', compute)
    set_attr(module.ComputeSlotMappingKernel, 'compile', warmup)
    set_attr(module, _MARKER, (compute, warmup))
    return True
