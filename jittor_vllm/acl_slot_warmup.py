"""Warm the selected V1 ACL metadata provider through vLLM's real registry.

The ACL slot mapping uses the CPU block-table mirror and an explicit H2D copy.
It does not use Triton. Keep registration/key expansion intact, and warm that
same provider rather than asking a disabled Triton decorator to compile it.
"""
from functools import wraps
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import CodeType

from jittor.compat.transaction import set_attr

SOURCE_SHA256 = "15ba042b9e55a7ff79cde1fd1be598ec4d038a569556324ed83e2dbd8c66dac4"


def stage_slots(table, counts, starts, positions, block_size, max_tokens,
                pad_id, destination, device):
    from .buffers import _acl_compute_v1_slot_mapping
    import torch
    host = _acl_compute_v1_slot_mapping(
        table, counts, starts, positions, block_size, max_tokens, pad_id)
    destination.copy_(torch.from_numpy(host).to(device))


def warmup_slots(compile_key, pad_id):
    from .acl_greedy import require_environment
    from .acl_platform import device_identity, tensor_identity
    import numpy as np
    import torch

    require_environment()
    mapping = device_identity()
    # The last two fields are Triton specialization representatives, not the
    # runtime stride/block size. Recover the actual kernel size from constexprs.
    for name in ("kv_cache_block_size", "blocks_per_kv_block",
                 "cp_kv_cache_interleave_size", "block_table_stride", "block_size"):
        if type(getattr(compile_key, name)) is not int or getattr(compile_key, name) <= 0:
            raise ValueError("Invalid ACL slot warmup key: " + name)
    if (compile_key.total_cp_world_size != 1 or compile_key.total_cp_rank != 0
            or compile_key.kv_cache_block_size % compile_key.blocks_per_kv_block):
        raise NotImplementedError("ACL slot warmup requires the supported single-CP layout")
    block_size = compile_key.kv_cache_block_size // compile_key.blocks_per_kv_block
    device = "cuda:%d" % mapping["user_device"]
    destination = torch.empty((4,), dtype=torch.int64, device=device)
    stage_slots(np.array([[2, 5]], dtype=np.int32), [2], [0, 3],
                [0, block_size - 1, block_size], block_size, 4, pad_id,
                destination, device)
    # This synchronizes the real selected provider and checks its ACL residency.
    identity = tensor_identity(destination)
    expected = np.array([2 * block_size, 3 * block_size - 1, 5 * block_size, pad_id],
                        dtype=np.int64)
    if not np.array_equal(destination.cpu().numpy(), expected):
        raise RuntimeError("ACL slot provider warmup produced incorrect mapping")
    print(json.dumps(dict(stage="ACL_SLOT_MAPPING_WARMUP", provider="host-metadata+ACL-copy",
                          **identity)), flush=True)


def patch_slot_warmup(module):
    cls = module.ComputeSlotMappingKernel
    original = cls.compile

    @wraps(original)
    def compile_slot(self, compile_key):
        import jittor as jt
        from .buffers import _acl_active
        if not _acl_active(jt):
            return original(self, compile_key)
        path = Path(module.__file__).resolve(strict=True)
        if (module.__name__ != "vllm.v1.worker.block_table"
                or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256
                or Path(inspect.getfile(original)).resolve() != path
                or cls.__module__ != module.__name__
                or type(module._COMPUTE_SLOT_MAPPING_KERNEL) is not cls):
            raise RuntimeError("ACL slot warmup source/provider changed")
        source_code = compile(path.read_bytes(), original.__code__.co_filename,
                              "exec", dont_inherit=True, optimize=sys.flags.optimize)
        cls_code = next(c for c in source_code.co_consts
                        if isinstance(c, CodeType) and c.co_name == cls.__name__)
        fn_code = next(c for c in cls_code.co_consts
                       if isinstance(c, CodeType) and c.co_name == "compile")
        if (original.__code__ != fn_code or original.__globals__ is not vars(module)
                or original.__closure__ is not None or original.__defaults__ is not None
                or original.__kwdefaults__ is not None):
            raise RuntimeError("ACL slot warmup callable changed")
        if type(self) is not cls or type(compile_key) is not cls.CompileKey:
            raise RuntimeError("ACL slot warmup receiver/key changed")
        return warmup_slots(compile_key, module.PAD_SLOT_ID)

    set_attr(cls, 'compile', compile_slot)
