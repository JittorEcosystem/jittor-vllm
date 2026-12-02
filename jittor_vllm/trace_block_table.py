"""Explicit synchronous V2 KV metadata, without advertising mapped UVA.

This component retains upstream BlockTables ownership, append and dummy-run
methods. Storage publication, typed pointer metadata construction and the two
Triton launches are adapted.
Full V2 Engine admission and CUDA graph support remain separate contracts.
"""
import ast
from functools import wraps
import inspect
from types import CodeType

from . import trace_replay as api

TARGET = 'vllm.v1.worker.gpu.block_table'
SOURCE_SHA256 = '61c004315d5af7e7eae4e2a9e6be92ea82c520327690a7f55a73bb9ce95f520a'
_MARKER = '_jittor_explicit_trace_blocks'


def allocation_source(source, filename):
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'BlockTables')
    init = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '__init__')
    counts = [0, 0, 0]
    for node in ast.walk(init):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == 'StagedWriteTensor':
            node.func.id = '_jittor_trace_staged'; counts[0] += 1
        elif node.func.id == 'UvaBackedTensor':
            node.func.id = '_jittor_trace_published'
            node.keywords.append(ast.keyword(arg='device', value=ast.Name(id='device', ctx=ast.Load())))
            counts[1] += 1
    publish = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'apply_staged_writes')
    for node in ast.walk(publish):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'copy_to_uva':
            field = node.func.value
            if (not isinstance(field, ast.Attribute) or field.attr != 'num_blocks'
                    or not isinstance(field.value, ast.Name) or field.value.id != 'self'
                    or node.args or node.keywords):
                raise RuntimeError('BlockTables publication AST changed')
            node.func.attr = 'publish'; counts[2] += 1
    if counts != [1, 1, 1]:
        raise RuntimeError('BlockTables allocation/publication AST changed')
    return compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), filename, 'exec', dont_inherit=True)


def _materialize(*values):
    # The explicit-copy profile is synchronous. Do not claim an asynchronous
    # lifetime, UVA alias or a completed ACL launch from lazy metadata alone.
    jt, torch = api._frontend()
    if any(type(value) is not torch.Tensor or not isinstance(value, jt.Var) for value in values):
        raise TypeError("Block metadata requires actual frontend-owned Tensors")
    for value in values:
        value.sync()
    return api._tensors(*values)


def _pointer_metadata(addresses, device):
    """Upload already typed host addresses, without an accelerator dtype cast."""
    import numpy as np
    jt, torch = api._frontend()
    addresses = tuple(addresses)
    if any(type(address) is not int or not 0 <= address < 2 ** 64 for address in addresses):
        raise ValueError('Block pointers must be unsigned 64-bit Python addresses')
    # from_numpy retains the actual uint64 CPU allocation through DLPack.
    # tensor(list, dtype=uint64) on the pinned frontend first creates int64,
    # then asks ACL Cast for an unsupported uint64 output. These are Python
    # pointer metadata, so create their exact bytes before the public upload.
    host = torch.from_numpy(np.asarray(addresses, dtype=np.uint64))
    host.sync()
    if (type(host) is not torch.Tensor or not isinstance(host, jt.Var)
            or host.dtype != torch.uint64 or tuple(host.shape) != (len(addresses),)
            or str(host.device) != 'cpu'):
        raise RuntimeError('Block pointer host metadata changed dtype/shape/placement')
    result = host.to(device)
    _materialize(result)
    if result.dtype != torch.uint64 or tuple(result.shape) != (len(addresses),):
        raise RuntimeError('Block pointer upload changed dtype or shape')
    return result


def make_ptr_tensor(self, x):
    values = tuple(x)
    _materialize(*values)
    return _pointer_metadata((value.data_ptr() for value in values), self.device)


def _mapping(owner, mapping):
    _, torch = _materialize(mapping)
    if mapping.ndim != 1 or mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError('Block mapping requires a real integer vector')
    if bool(((mapping < 0) | (mapping >= owner.max_num_reqs)).any()):
        raise IndexError('Block request mapping exceeds its allocation')
    return torch


def gather(self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
    owner, mapping, padded = self, idx_mapping, num_reqs_padded
    torch = _mapping(owner, mapping)
    count = mapping.shape[0]
    if type(padded) is not int or not count <= padded <= owner.max_num_reqs:
        raise ValueError('Block request padding exceeds its allocation')
    if out is None:
        out = tuple(owner.input_block_tables)
    else:
        if not isinstance(out, tuple) or len(out) != 1 or out_ptrs is None:
            raise ValueError('Explicit block output needs its actual pointer metadata')
        _materialize(out_ptrs)
        if (out_ptrs.dtype != torch.uint64 or out_ptrs.shape != (1,)
                or int(out_ptrs[0]) != out[0].data_ptr()):
            raise ValueError('Block output pointer metadata disagrees with storage')
    src, dst = owner.block_tables[0].gpu, out[0]
    counts = owner.num_blocks.gpu
    _materialize(mapping, src, dst, counts)
    if dst.shape != src.shape or dst.dtype != torch.int32:
        raise ValueError('Block output shape/dtype changed')
    plans = []
    for row in range(count):
        index = int(mapping[row]); n = int(counts[0, index])
        if not 0 <= n <= src.shape[1]:
            raise IndexError('Published block count exceeds its row')
        plans.append((row, index, n))
    # The original kernel leaves unused tails of real rows alone and zeros
    # every padded row. Do not silently turn these into different semantics.
    for row, index, n in plans:
        if n:
            dst[row, :n] = src[index, :n]
    if padded > count:
        dst[count:padded].zero_()
    dst.sync()
    return (dst[:padded],)


def slots(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None):
    owner, mapping, starts, padded = self, idx_mapping, query_start_loc, num_tokens_padded
    torch = _mapping(owner, mapping)
    target = owner.slot_mappings if out is None else out
    _materialize(mapping, starts, positions, target, owner.block_tables[0].gpu, owner.num_blocks.gpu)
    n = mapping.shape[0]
    if (starts.dtype not in (torch.int32, torch.int64) or starts.ndim != 1
            or starts.shape[0] != n + 1 or positions.ndim != 1 or positions.dtype != torch.int64
            or target.dtype != torch.int64 or target.shape != owner.slot_mappings.shape):
        raise ValueError('Slot metadata shape/dtype changed')
    boundaries = [int(x) for x in starts]
    actual = boundaries[-1]
    if (boundaries[0] != 0 or any(a > b for a, b in zip(boundaries, boundaries[1:]))
            or type(padded) is not int or not 0 <= actual <= padded <= target.shape[1]
            or actual > positions.shape[0]):
        raise ValueError('Slot token boundaries exceed their allocation')
    if bool((positions[:actual] < 0).any()):
        raise IndexError('Negative cache position')
    kernel_size = owner.kernel_block_sizes[0]
    plans = []
    if owner._slot_mapping_enabled[0]:
        for batch in range(n):
            begin, end = boundaries[batch:batch + 2]
            if begin == end:
                continue
            index = int(mapping[batch]); pos = positions[begin:end]
            block_index = pos // kernel_size
            valid_blocks = int(owner.num_blocks.gpu[0, index])
            if bool((block_index >= valid_blocks).any()):
                raise IndexError('Cache position exceeds the published block count')
            row = owner.block_tables[0].gpu[index]
            ids = row.gather(0, block_index.to(torch.int64)).to(torch.int64)
            if bool((ids < 0).any()):
                raise IndexError('Negative physical cache block')
            # Positive kernel_size and nonnegative positions were validated above.
            # Reuse the exact integer quotient; no unsupported ACL Mod launcher.
            offset = pos - block_index * kernel_size
            plans.append((begin, end, ids * kernel_size + offset))
    # Match the original last program: clear all unused capacity, not only
    # the returned padded prefix, so a subsequent chunk sees no stale slots.
    target.fill_(-1)
    for begin, end, values in plans:
        target[0, begin:end] = values
    target.sync()
    return target[:, :padded]


def patch(module):
    if not api.selected() or getattr(module, _MARKER, False):
        return False
    api._frontend()
    source, path = api._guard_module(module)
    original = module.BlockTables
    compiled = compile(source, str(path), 'exec', dont_inherit=True)
    cls = next(x for x in compiled.co_consts if isinstance(x, CodeType) and x.co_name == 'BlockTables')
    for name, fn in vars(original).items():
        if inspect.isfunction(fn):
            code = next((x for x in cls.co_consts if isinstance(x, CodeType) and x.co_name == name), None)
            if fn.__code__ != code or fn.__globals__ is not vars(module):
                raise RuntimeError('BlockTables loaded method changed: ' + name)
    if module.PAD_SLOT_ID != -1:
        raise RuntimeError('Original PAD_SLOT_ID changed')
    ns = dict(vars(module), _jittor_trace_staged=api.PublishedStagedTensor,
              _jittor_trace_published=api.PublishedMetadata)
    exec(allocation_source(source, str(path)), ns)
    adapted = ns['BlockTables']; initialize = adapted.__init__
    signature = inspect.signature(initialize)
    @wraps(initialize)
    def init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs); bound.apply_defaults(); v = bound.arguments
        if (len(v['block_sizes']) != 1 or len(v['kernel_block_sizes']) != 1
                or len(v['max_num_blocks_per_group']) != 1
                or v['cp_size'] != 1 or v['cp_rank'] != 0 or v['cp_interleave'] != 1):
            raise NotImplementedError('Trace block component currently requires one KV group without context parallelism')
        sizes = [v['block_sizes'][0], v['kernel_block_sizes'][0], v['max_num_blocks_per_group'][0], v['max_num_reqs'], v['max_num_batched_tokens']]
        if any(type(x) is not int or x <= 0 for x in sizes) or sizes[0] % sizes[1]:
            raise ValueError('Invalid KV/kernel block allocation sizes')
        initialize(self, *args, **kwargs)
    from jittor.compat.transaction import set_attr
    adapted.__init__ = init
    adapted._make_ptr_tensor = make_ptr_tensor
    adapted.gather_block_tables = gather
    adapted.compute_slot_mappings = slots
    set_attr(module, 'BlockTables', adapted)
    set_attr(module, _MARKER, True)
    return True
