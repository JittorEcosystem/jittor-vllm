"""Public FA2 keyword routing; no numerical or device acceptance here."""
from types import SimpleNamespace

import jittor as jt
import pytest
from jittor_vllm import flash_attn as bundle
from jittor_vllm import flash_attn_paged as paged


class Tensor(jt.Var):
    next_pointer = 100000
    def __init__(self, shape, dtype="bfloat16", device="cuda:0"):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith("cuda")
        self.pointer = Tensor.next_pointer
        Tensor.next_pointer += 10000000
        self.contiguous = True
    def is_contiguous(self):return self.contiguous
    def data_ptr(self):return self.pointer
    def numel(self):
        size = 1
        for n in self.shape:size *= n
        return size
    def element_size(self):return 4 if self.dtype == "int32" else 2


def inputs():
    return dict(q=Tensor((135,8,128)),k=Tensor((2048,16,2,128)),
                v=Tensor((2048,16,2,128)),cu_seqlens_q=Tensor((4,),"int32"),
                seqused_k=Tensor((3,),"int32"),block_table=Tensor((3,83),"int32"),
                max_seqlen_q=129,max_seqlen_k=1328,causal=True,fa_version=2,
                out=Tensor((135,8,128)))


@pytest.fixture(autouse=True)
def enable_cuda(monkeypatch):
    monkeypatch.setattr(paged,'_clear_empty_rows',lambda *args:None)
    monkeypatch.setattr(jt.capability,"accelerator",lambda name:
        SimpleNamespace(enabled=True,evidence={"build_backend":"cuda"}))


def test_public_keywords_forward_original_storage(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(paged,"_upstream",lambda:lambda **kw:calls.append(kw))
    result=bundle.flash_attn_varlen_func(**args)
    assert result is args['out']
    for name in ('q','k','v','out','cu_seqlens_q','seqused_k','block_table'):
        assert calls[0][name] is args[name]
    assert calls[0]['causal'] is True
    assert calls[0]['softmax_scale']==128**-.5
    assert calls[0]['window_size']==(-1,-1)


def test_legacy_packed_arguments_still_bind_before_paged_routing(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(paged,"_upstream",lambda:lambda **kw:calls.append(kw))
    q,k,v,cu=(args.pop(n)for n in ('q','k','v','cu_seqlens_q'))
    assert bundle.flash_attn_varlen_func(q,k,v,cu,**args) is args['out']
    assert calls[0]['q'] is q


@pytest.mark.parametrize('case,error',[
    ('both_k_lengths',ValueError),('missing_used',ValueError),
    ('cpu',NotImplementedError),('device',ValueError),('dtype',NotImplementedError),
    ('gqa',ValueError),('metadata',ValueError),('shape',ValueError),
    ('max_length',ValueError),('stride',NotImplementedError),('out_shape',ValueError),
    ('alias',ValueError),('quantization',NotImplementedError),('window',NotImplementedError),
    ('fa3',NotImplementedError),('softcap',NotImplementedError),('lse',NotImplementedError),
    ('dropout',NotImplementedError),('unknown',TypeError)])
def test_invalid_or_unimplemented_form_fails_before_kernel(monkeypatch,case,error):
    args=inputs()
    if case=='both_k_lengths':args['cu_seqlens_k']=Tensor((4,),'int32')
    if case=='missing_used':args.pop('seqused_k')
    if case=='cpu':args['q'].is_cuda=False
    if case=='device':args['k'].device='cuda:1'
    if case=='dtype':args['v'].dtype='float32'
    if case=='gqa':args['q'].shape=(135,7,128)
    if case=='metadata':args['seqused_k'].dtype='int64'
    if case=='shape':args['v'].shape=(2048,16,3,128)
    if case=='max_length':args['max_seqlen_k']=2000
    if case=='stride':args['k'].contiguous=False
    if case=='out_shape':args['out'].shape=(1,8,128)
    if case=='alias':args['out'].pointer=args['q'].pointer
    if case=='quantization':args['q_descale']=object()
    if case=='window':args['window_size']=(255,0)
    if case=='fa3':args['fa_version']=3
    if case=='softcap':args['softcap']=30.
    if case=='lse':args['return_softmax_lse']=True
    if case=='dropout':args['dropout_p']=.1
    if case=='unknown':args['made_up_option']=1
    def reject():raise AssertionError('invalid call reached kernel import')
    monkeypatch.setattr(paged,'_upstream',reject)
    with pytest.raises(error):bundle.flash_attn_varlen_func(**args)


def test_duplicate_q_keyword_rejected():
    args=inputs()
    with pytest.raises(TypeError,match='multiple values'):
        bundle.flash_attn_varlen_func(query=args['q'],**args)


def test_missing_q_rejected():
    args=inputs();args.pop('q')
    with pytest.raises(TypeError,match='missing required'):
        bundle.flash_attn_varlen_func(**args)


def test_upstream_source_drift_rejected(monkeypatch):
    paged._upstream.cache_clear()
    monkeypatch.setattr(paged,'import_module',lambda name:SimpleNamespace(unified_attention=inputs))
    with pytest.raises(RuntimeError,match='source changed'):paged._upstream()
    paged._upstream.cache_clear()


def test_empty_row_guard_is_scoped_to_causal_and_original_output(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(paged,'_upstream',lambda:lambda **kw:None)
    monkeypatch.setattr(paged,'_clear_empty_rows',lambda *a:calls.append(a))
    assert bundle.flash_attn_varlen_func(**args) is args['out']
    assert calls==[(args['out'],args['cu_seqlens_q'],args['seqused_k'],129)]
    calls.clear();args['causal']=False
    assert bundle.flash_attn_varlen_func(**args) is args['out'] and not calls
