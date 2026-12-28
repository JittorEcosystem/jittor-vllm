"""V2 length transport/control contracts; real storage checked separately on CUDA."""
from types import SimpleNamespace
from uuid import uuid4
import hashlib
import inspect
import sys
import numpy as np
import pytest
import jittor as jt
from jittor.compat.transaction import runtime_hook, TransactionConflict
from jittor_vllm import encoder_lengths as patch

class Tensor(jt.Var):
    def __init__(self,a,device='cuda',dtype='int32'):
        self.a=np.asarray(a,dtype=np.int32);self.device=device;self.is_cuda=device=='cuda'
        self.dtype=dtype;self.ndim=self.a.ndim
    def numel(self):return self.a.size
    def to(self,*,device):return Tensor(self.a,device,self.dtype)
    def copy_(self,src,non_blocking=False):
        assert non_blocking is True
        self.a[...] = src.a
        return self
    def __getitem__(self,k):return Tensor(self.a[k],self.device,self.dtype)

class Cross:pass

def fixture(monkeypatch):
    trace=[]
    class State:
        def _get_encoder_seq_lens(self,req_ids,attn_groups,for_capture,num_reqs):
            trace.append((req_ids,attn_groups,for_capture,num_reqs))
            return 'original'
    module=SimpleNamespace(EncoderDecoderModelState=State,CrossAttentionSpec=Cross)
    monkeypatch.setattr(patch,'_native_cuda',lambda:True)
    monkeypatch.setattr(inspect,'getsource',lambda _: 'pinned')
    monkeypatch.setattr(patch,'_SOURCE',hashlib.sha256(b'pinned').hexdigest())
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(int32='int32',from_numpy=lambda a:Tensor(a,'cpu')))
    state=State();backing=np.full(6,-77,dtype=np.int32);state.encoder_seq_lens_gpu=Tensor(backing[1:5]);state.max_encoder_len=1500
    def feature(n):return SimpleNamespace(mm_position=SimpleNamespace(get_num_embeds=lambda:n))
    state.encoder_cache=SimpleNamespace(mm_features={'a':[feature(2),feature(3)],'b':[feature(7)]})
    groups=[[SimpleNamespace(kv_cache_spec=Cross())],[SimpleNamespace(kv_cache_spec=object())],[SimpleNamespace(kv_cache_spec=Cross())]]
    return module,state,groups,trace,backing

@pytest.mark.parametrize('capture,ids,count,expected',[(False,['b','missing','a'],3,[7,0,5,0]),(True,[],2,[1500,1500,0,0]),(False,[],0,[0,0,0,0]),(False,['a','b'],4,[5,7,0,0])])
def test_group_lengths_tail_alias_and_guard(monkeypatch,capture,ids,count,expected):
    module,state,groups,trace,backing=fixture(monkeypatch);parent=state.encoder_seq_lens_gpu;alias=parent[:];pointer=parent.a.ctypes.data;original=type(state)._get_encoder_seq_lens
    with runtime_hook('lengths-'+str(uuid4()))as owner:
        assert patch.patch_encoder_lengths(module)
        result=state._get_encoder_seq_lens(ids,groups,capture,count)
        assert list(result)==[0,2];assert result[0][0]is result[2][0];assert result[0][1]is result[2][1]
        assert result[0][1].tolist()==expected[:count]
        assert parent.a.tolist()==alias.a.tolist()==expected
        assert parent.a.ctypes.data==pointer and state.encoder_seq_lens_gpu is parent
        assert result[0][0].a.tolist()==expected[:count];assert backing[[0,-1]].tolist()==[-77,-77]
        assert trace==[]
        owner.rollback()
    assert type(state)._get_encoder_seq_lens is original

@pytest.mark.parametrize('ids,count',[(['a','b'],2),(['b','a'],2),([],0)])
def test_repeated_reorder_and_empty_updates(monkeypatch,ids,count):
    module,state,groups,_,_=fixture(monkeypatch)
    with runtime_hook('lengths-'+str(uuid4())):
        patch.patch_encoder_lengths(module)
        state._get_encoder_seq_lens(['a','b'],groups,False,2)
        result=state._get_encoder_seq_lens(ids,groups,False,count)
        expected=[{'a':5,'b':7}[k]for k in ids]+[0]*(4-count)
        assert state.encoder_seq_lens_gpu.a.tolist()==expected
        assert result[0][1].tolist()==expected[:count]

def test_no_cross_attention_group_still_publishes_state(monkeypatch):
    module,state,_,_,_=fixture(monkeypatch)
    with runtime_hook('lengths-'+str(uuid4())):
        patch.patch_encoder_lengths(module)
        assert state._get_encoder_seq_lens(['a'],[[]],False,1)=={}
        assert state.encoder_seq_lens_gpu.a.tolist()==[5,0,0,0]

@pytest.mark.parametrize('invalid',[-1,5,True,1.2])
def test_invalid_count_rejected_before_mutation(monkeypatch,invalid):
    module,state,groups,_,_=fixture(monkeypatch);before=state.encoder_seq_lens_gpu.a.copy()
    with runtime_hook('lengths-'+str(uuid4())):
        patch.patch_encoder_lengths(module)
        with pytest.raises((TypeError,ValueError)):state._get_encoder_seq_lens([],groups,False,invalid)
        np.testing.assert_array_equal(state.encoder_seq_lens_gpu.a,before)

def test_invalid_storage_and_overflow_rejected_before_write(monkeypatch):
    module,state,groups,_,_=fixture(monkeypatch);before=state.encoder_seq_lens_gpu.a.copy()
    with runtime_hook('lengths-'+str(uuid4())):
        patch.patch_encoder_lengths(module);state.encoder_seq_lens_gpu.dtype='int64'
        with pytest.raises(ValueError):state._get_encoder_seq_lens(['a'],groups,False,1)
        state.encoder_seq_lens_gpu.dtype='int32';state.max_encoder_len=1<<40
        with pytest.raises(ValueError):state._get_encoder_seq_lens([],groups,True,1)
        np.testing.assert_array_equal(state.encoder_seq_lens_gpu.a,before)

def test_non_cuda_delegation_and_idempotence(monkeypatch):
    module,state,groups,trace,_=fixture(monkeypatch)
    with runtime_hook('lengths-'+str(uuid4())):
        assert patch.patch_encoder_lengths(module);assert not patch.patch_encoder_lengths(module)
        monkeypatch.setattr(patch,'_native_cuda',lambda:False)
        assert state._get_encoder_seq_lens(['a'],groups,False,1)=='original';assert trace

@pytest.mark.parametrize('drift',['source','signature'])
def test_source_and_signature_guard_no_partial_registration(monkeypatch,drift):
    module,state,_,_,_=fixture(monkeypatch)
    if drift=='source':monkeypatch.setattr(patch,'_SOURCE','0'*64)
    else:type(state)._get_encoder_seq_lens=lambda self:None
    before=type(state)._get_encoder_seq_lens
    with runtime_hook('lengths-'+str(uuid4())):
        with pytest.raises(RuntimeError):patch.patch_encoder_lengths(module)
        assert type(state)._get_encoder_seq_lens is before and not getattr(type(state),patch._MARKER,False)

def test_foreign_replacement_conflict_is_not_clobbered(monkeypatch):
    module,state,_,_,_=fixture(monkeypatch);foreign=lambda self:None
    with pytest.raises(TransactionConflict):
        with runtime_hook('lengths-'+str(uuid4())):
            patch.patch_encoder_lengths(module);type(state)._get_encoder_seq_lens=foreign
            raise ValueError('trigger normal exceptional rollback')
    assert type(state)._get_encoder_seq_lens is foreign
