"""Persistent ABI admission; opaque metadata is not numerical evidence."""
import pytest
from jittor_vllm import persistent_topk as api, custom_ops
from test_dsa_decode_topk_contract import Tensor


def args():
    return [Tensor((2,600),65536), Tensor((2,1),131072,'int32'),
            Tensor((2,512),262144,'int32'), Tensor((4096,),524288,'uint8'),512,600]


def test_abi_row_lengths_and_original_output(monkeypatch):
    xs=args();calls=[]
    xs[1].reshape=lambda *shape:xs[1]
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'decode',lambda *a:calls.append(a))
    assert api.persistent(*xs)is None
    assert calls==[(xs[0],1,xs[1],xs[2],2,600,1,512)]
    assert ('persistent_topk',api.SCHEMA)in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['persistent_topk']is api.persistent


@pytest.mark.parametrize('case,error',[
 ('cpu',NotImplementedError),('device',ValueError),('k',ValueError),
 ('bool_k',ValueError),('logits_columns',ValueError),('max',NotImplementedError),('logits_rank',ValueError),
 ('lengths_rank',ValueError),('lengths_size',ValueError),('lengths_contiguous',ValueError),
 ('workspace_dtype',ValueError),('workspace_rank',ValueError),('workspace_contiguous',ValueError),
 ('workspace_overlap',ValueError),('backend',NotImplementedError)])
def test_reject_before_launch(monkeypatch,case,error):
    xs=args();monkeypatch.setattr(api,'_native_cuda',lambda:case!='backend')
    if case=='cpu':xs[3].is_cuda=False
    elif case=='device':xs[1].device='cuda:1'
    elif case=='k':xs[4]=256
    elif case=='bool_k':xs[4]=True
    elif case=='max':xs[5]=32769
    elif case=='logits_columns':xs[0].strides=(1200,2)
    elif case=='logits_rank':xs[0].shape=(1200,)
    elif case=='lengths_rank':xs[1].shape=(1,1,2)
    elif case=='lengths_size':xs[1].shape=(3,)
    elif case=='lengths_contiguous':xs[1].contiguous=False
    elif case=='workspace_dtype':xs[3].dtype='int8'
    elif case=='workspace_rank':xs[3].shape=(2,2048)
    elif case=='workspace_contiguous':xs[3].contiguous=False
    elif case=='workspace_overlap':xs[3].ptr=xs[2].ptr
    monkeypatch.setattr(api,'decode',lambda *a:pytest.fail('rejected input launched'))
    with pytest.raises(error):api.persistent(*xs)


@pytest.mark.parametrize('cols,max_seq_len',[(32769,600),(600,32769),(300000,600),(600,300000)])
def test_independent_limits_reject_before_delegate(monkeypatch,cols,max_seq_len):
    xs=args();xs[0]=Tensor((2,cols),65536)
    xs[5]=max_seq_len
    xs[1].ptr=8_000_000;xs[2].ptr=16_000_000;xs[3].ptr=32_000_000
    xs[1].reshape=lambda *shape:xs[1]
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'decode',lambda *a:pytest.fail('out-of-scope Persistent delegated'))
    with pytest.raises(NotImplementedError):api.persistent(*xs)


@pytest.mark.parametrize('cols,max_seq_len',[(32768,600),(600,32768),(32768,32768)])
def test_legal_independent_limits_keep_original_objects(monkeypatch,cols,max_seq_len):
    xs=args();xs[0]=Tensor((2,cols),65536);xs[5]=max_seq_len
    xs[1].ptr=8_000_000;xs[2].ptr=16_000_000;xs[3].ptr=32_000_000
    xs[1].reshape=lambda *shape:xs[1]
    calls=[]
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'decode',lambda *a:calls.append(a))
    assert api.persistent(*xs)is None
    assert calls==[(xs[0],1,xs[1],xs[2],2,cols,1,512)]
