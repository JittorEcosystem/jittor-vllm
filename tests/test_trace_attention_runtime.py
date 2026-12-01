"""Real synchronous CPU causal cache provider against Native Torch."""
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from jittor_vllm.trace_attention import Implementation,Metadata,TraceCPUAttentionBackend

pytestmark=pytest.mark.runtime


def t(values,dtype=torch.float32):return torch.tensor(values,dtype=dtype,device='cpu')


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_gqa_real_strided_kv_writes_prefill_and_decode_match_native(dtype):
    oracle=json.loads((Path(__file__).parent/'fixtures/trace_attention_native.json').read_text())
    q,k,v,qd,kd,vd=[t(oracle[name],dtype)for name in('q','k','v','qd','kd','vd')]
    # Two real layer views share one raw allocation with gaps between blocks.
    raw=torch.full((4,2,1,4,8),-91.,dtype=dtype,device='cpu')
    cache=raw[:,1]
    assert not cache.is_contiguous()
    pointer=cache.data_ptr();impl=Implementation(2,4,.5,1)
    impl.do_kv_cache_update(None,k,v,cache,t([4,5,6,12,13],torch.int64))
    assert raw[1,1,0,0,:4].tolist()==k[0,0].tolist()
    assert raw[1,1,0,0,4:].tolist()==v[0,0].tolist()
    assert raw[:,0].tolist()==torch.full((4,1,4,8),-91.,dtype=dtype,device='cpu').tolist()
    meta=Metadata(5,t([0,3,5],torch.int32),t([3,2],torch.int32),t([[1,0],[3,0]],torch.int32),t([4,5,6,12,13],torch.int64))
    out=torch.zeros_like(q)
    assert impl.forward(None,q,k,v,cache,meta,out) is out
    np.testing.assert_allclose(out.float().numpy(),oracle['results'][str(dtype)]['prefill'],rtol=1e-5 if dtype==torch.float32 else 3e-3,atol=1e-6 if dtype==torch.float32 else 3e-3)
    impl.do_kv_cache_update(None,kd,vd,cache,t([7,14],torch.int64))
    meta=Metadata(2,t([0,1,2],torch.int32),t([4,3],torch.int32),t([[1,0],[3,0]],torch.int32),t([7,14],torch.int64))
    out=torch.zeros_like(qd)
    impl.forward(None,qd,kd,vd,cache,meta,out)
    np.testing.assert_allclose(out.float().numpy(),oracle['results'][str(dtype)]['decode'],rtol=1e-5 if dtype==torch.float32 else 3e-3,atol=1e-6 if dtype==torch.float32 else 3e-3)
    assert cache.data_ptr()==pointer


@pytest.mark.parametrize('bad',[[-2],[99],[1.5]])
def test_bad_slots_fail_before_cache_mutation(bad):
    cache=torch.full((2,1,4,8),-9.,device='cpu');held=cache.clone()
    impl=Implementation(2,4,.5,1);k=torch.ones(1,1,4,device='cpu')
    slots=t(bad,torch.float32 if bad==[1.5]else torch.int64)
    with pytest.raises((ValueError,IndexError)):impl.do_kv_cache_update(None,k,k,cache,slots)
    assert cache.tolist()==held.tolist()


def test_unsupported_attention_modes_are_not_advertised_or_silently_enabled():
    from vllm.v1.attention.backend import AttentionType,AttentionCGSupport
    assert TraceCPUAttentionBackend.get_builder_cls()._cudagraph_support==AttentionCGSupport.NEVER
    assert not TraceCPUAttentionBackend.supports_non_causal()
    for kw in ({'sliding_window':4},{'kv_cache_dtype':'fp8'},{'attn_type':AttentionType.ENCODER},{'alibi_slopes':[1,2]}):
        with pytest.raises(NotImplementedError):Implementation(2,4,.5,1,**kw)


def test_one_block_attention_pack_is_an_independent_snapshot():
    # Native torch.cat([tensor]) allocates. A retained read of the packed
    # block must not become another write-through cache view in compat.
    import sys
    impl=Implementation(2,4,.5,1)
    cache=torch.arange(32,dtype=torch.float32,device='cpu').reshape(1,1,4,8)
    q=torch.ones(1,2,4,device='cpu');out=torch.empty_like(q)
    meta=Metadata(1,t([0,1],torch.int32),t([1],torch.int32),t([[0]],torch.int32),t([0],torch.int64))
    held={}
    def capture(frame,event,arg):
        if frame.f_code is Implementation.forward.__code__ and event=='return':
            held['packed']=frame.f_locals['packed']
    previous=sys.getprofile()
    try:
        sys.setprofile(capture)
        impl.forward(None,q,None,None,cache,meta,out)
    finally:
        sys.setprofile(previous)
    packed=held['packed'];before=packed.clone();before.sync()
    assert packed.data_ptr()!=cache.data_ptr()
    impl.do_kv_cache_update(None,t([[[91.,92.,93.,94.]]]),t([[[81.,82.,83.,84.]]]),cache,t([0],torch.int64))
    assert packed.tolist()==before.tolist()
    assert cache[0,0,0,:4].tolist()==[91.,92.,93.,94.]


def test_automatic_replay_is_refused_before_cache_write():
    import jittor as jt
    impl=Implementation(2,4,.5,1)
    cache=torch.full((1,1,4,8),-9.,device='cpu');cache.sync()
    k=torch.ones(1,1,4,device='cpu');slots=t([0],torch.int64)
    with jt.flag_scope(auto_graph_replay=1):
        with pytest.raises(RuntimeError,match='JT_AUTO_GRAPH_REPLAY=0'):
            impl.do_kv_cache_update(None,k,k,cache,slots)
    assert cache.tolist()==torch.full_like(cache,-9.).tolist()
