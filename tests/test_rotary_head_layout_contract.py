"""vLLM explicit-Head to public packed-RoPE boundary (opaque Host tensors)."""
import math
from types import SimpleNamespace

import pytest
from jittor_vllm import layers


class Tensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def numel(self):
        return math.prod(self.shape)

    def reshape(self, shape):
        shape = tuple(int(n) for n in shape)
        if -1 in shape:
            width = -math.prod(shape)
            assert self.numel() % width == 0
            shape = tuple(self.numel() // width if n == -1 else n for n in shape)
        assert math.prod(shape) == self.numel()
        return Tensor(shape)


@pytest.mark.parametrize('qshape,kshape,positions,expected', [
    ((2,3,5,8),(2,3,2,8),(2,3),((2,3,40),(2,3,16))),
    ((6,5,8),(6,2,8),(6,),((6,40),(6,16))),
    ((2,3,5,8),(6,16),(6,),((6,40),(6,16))),
    ((2,3,40),(2,3,16),(2,3),((2,3,40),(2,3,16))),
    ((6,40),(6,16),(6,),((6,40),(6,16))),
])
def test_explicit_heads_keep_position_rows_and_independent_gqa(monkeypatch,qshape,kshape,positions,expected):
    calls=[];cache=object()
    class Rope:
        head_size=8
        rotary_dim=4
        is_neox_style=False
        def _match_cos_sin_cache_dtype(self,query):
            assert query is q
            return cache
        def forward_native(self,*args):
            raise AssertionError('must use the same public rotary primitive')
    def rotate(pos,query,key,actual_cache,**kw):
        assert pos is p and actual_cache is cache
        assert kw==dict(head_size=8,rotary_dim=4,is_neox=False)
        calls.append((query,key))
        return Tensor(query.shape),Tensor(key.shape)
    monkeypatch.setattr(layers,'jt',SimpleNamespace(nn=SimpleNamespace(rotary_embedding=rotate)))
    p,q,k=Tensor(positions),Tensor(qshape),Tensor(kshape)
    assert layers.patch_rotary_embedding(SimpleNamespace(RotaryEmbedding=Rope))
    a,b=Rope().forward_native(p,q,k)
    assert (a.shape,b.shape)==(qshape,kshape)
    assert tuple(t.shape for t in calls[0])==expected
    if expected[0]==qshape:assert calls[0][0]is q
    if expected[1]==kshape:assert calls[0][1]is k
    assert (q.shape,k.shape)==(qshape,kshape)
