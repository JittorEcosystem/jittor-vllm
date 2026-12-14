"""Safety metadata and transactional registration; not CUDA math evidence."""
from types import SimpleNamespace
from uuid import uuid4
import jittor as jt
import pytest
from jittor.compat import transaction as tx
from jittor_vllm import marlin_moe as ops, moe_ops


def test_valid_routing_preserves_metadata():
    ids=[0,2,4,5,1,3,5,5];experts=[0,1]
    before=(ids.copy(),experts.copy())
    assert ops._validate_routes(ids,experts,8,5,2,4) is None
    assert (ids,experts)==before
    assert ops._validate_routes(list(range(8)),[0,1],8,8,2,4) is None


@pytest.mark.parametrize('case',['total','capacity','alignment','experts_length','expert_negative',
                                'expert_range','negative','range','duplicate','missing','after_padding'])
def test_invalid_routing_rejected_without_mutation(case):
    ids=[0,2,4,5,1,3,5,5];experts=[0,1];total=8
    if case=='total':total=4
    if case=='capacity':total=12
    if case=='alignment':total=7
    if case=='experts_length':experts=[0]
    if case=='expert_negative':experts[0]=-1
    if case=='expert_range':experts[0]=2
    if case=='negative':ids[0]=-1
    if case=='range':ids[0]=6
    if case=='duplicate':ids[1]=0
    if case=='missing':ids[2]=5
    if case=='after_padding':ids[1]=5
    before=(ids.copy(),experts.copy())
    with pytest.raises(ValueError):ops._validate_routes(ids,experts,total,5,2,4)
    assert (ids,experts)==before


@pytest.mark.parametrize('case',['aligned','unaligned','output_input','output_workspace','workspace_input'])
def test_storage_regions(case):
    regions=[(i*4096,i*4096+256) for i in range(1,10)]
    if case=='aligned':assert ops._check_storage(regions) is None;return
    if case=='unaligned':regions[0]=(4097,4353)
    if case=='output_input':regions[-2]=regions[0]
    if case=='output_workspace':regions[-2]=regions[-1]
    if case=='workspace_input':regions[-1]=regions[3]
    with pytest.raises(ValueError):ops._check_storage(regions)


def test_real_registered_implementation_and_rollback(monkeypatch):
    monkeypatch.setattr(jt,'Function',type('NoAutograd',(),{}),raising=False)
    from jittor.compat.torch import library as api
    dispatcher=api._OpsDispatcher(None)
    monkeypatch.setattr(api,'_library_state',lambda:{'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher,library=api);name='marlin-moe-'+uuid4().hex
    with tx.runtime_hook(name):
        assert 'moe_wna16_marlin_gemm' in moe_ops.register(target)
    bound=dispatcher._moe_C.moe_wna16_marlin_gemm
    assert bound._schema=='_moe_C::'+ops.SCHEMA
    assert bound._implementations['CompositeExplicitAutograd'] is ops.moe_wna16_marlin_gemm
    tx.release_runtime_hooks(name)
    assert dispatcher._namespaces=={}
