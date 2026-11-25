"""Metadata-only rejection contracts; actual byte correctness requires CUDA."""
from types import SimpleNamespace

import pytest
from jittor_vllm import indexer_gather as op
from test_mla_cache_gather_contract import Tensor as BaseTensor, activate


class Tensor(BaseTensor):
    def element_size(self):
        return 1 if self.dtype == "uint8" else 4


def inputs():
    return [Tensor((3,64,132),'uint8',16384),Tensor((4,128),'uint8',65536),
            Tensor((4,4),'uint8',131072),Tensor((2,1),'int32',262144),
            Tensor((3,),'int32',524288)]


@pytest.mark.parametrize('case',[
    'backend','cpu','device','dtype','cache_rank','key_width','scale_shape',
    'table_rank','cu_shape','meta_dtype','meta_stride','cache_stride',
    'key_stride','unaligned','output_overlap','input_overlap',
])
def test_invalid_metadata_rejected_before_kernel_or_device_reads(case,monkeypatch):
    activate(monkeypatch);args=inputs()
    monkeypatch.setattr(op,'import_module',lambda name:pytest.fail('invalid metadata reached kernel'))
    if case=='backend':monkeypatch.setattr(op.jt,'capability',SimpleNamespace(accelerator=lambda name:SimpleNamespace(enabled=False,evidence={})))
    elif case=='cpu':args[0].is_cuda=False
    elif case=='device':args[2].device='cuda:1'
    elif case=='dtype':args[1].dtype='float16'
    elif case=='cache_rank':args[0].shape=(3,8448)
    elif case=='key_width':args[1].shape=(4,64)
    elif case=='scale_shape':args[2].shape=(3,4)
    elif case=='table_rank':args[3].shape=(2,)
    elif case=='cu_shape':args[4].shape=(2,)
    elif case=='meta_dtype':args[3].dtype='int64'
    elif case=='meta_stride':args[3].contiguous=False
    elif case=='cache_stride':args[0].strides=(8448,132,2)
    elif case=='key_stride':args[1].contiguous=False
    elif case=='unaligned':args[0].ptr+=1
    elif case=='output_overlap':args[2].ptr=args[1].ptr
    elif case=='input_overlap':args[1].ptr=args[0].ptr
    with pytest.raises((ValueError,NotImplementedError)):op.gather(*args)


def test_search_widens_request_bounds_before_pointer_index_arithmetic():
    import ast
    from pathlib import Path
    source=(Path(op.__file__).parent/'cuda_indexer_gather.py').read_text()
    tree=ast.parse(source)
    helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_request_midpoint')
    text=ast.unparse(helper)
    assert text.count('.to(tl.int64)')==2
    assert 'lo + (hi - lo) // 2' in text
    assert 'lo = tl.full((), 0, tl.int64)' in source
    assert 'hi = tl.full((), ROWS, tl.int64)' in source
    assert 'mid = _request_midpoint(lo, hi)' in source
