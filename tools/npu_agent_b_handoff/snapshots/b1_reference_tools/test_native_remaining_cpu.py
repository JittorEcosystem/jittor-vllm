"""CPU checks validate gates/plans, never simulate native DataView execution."""
from pathlib import Path
import copy
import importlib.util
import json
import sys
import ast
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import remaining_batch as p
import approved_cache_transition as transition
import native_dataview as native
from test_basic_batch_cpu import safe_record,identity,context_sources
from test_basic_batch_cpu import test_actual_original_math_and_observer as original_math
import tensor_lifecycle_observation as lifecycle
import native_controller
import remaining_batch_controller

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('wrong',[False,True])
def test_three_original_math(context_sources,monkeypatch,node,wrong):
    original_math(context_sources,monkeypatch,node,wrong)

def local_failure(node):
    t,r,o,c=safe_record(node);e=t['pooler_node_evidence']
    t['exit_code']=r['test_process_exit_code']=o['process_exit_code']=1
    o['normal_exit']=False;t['reports'][1]['outcome']='failed';t['npu_assertion_evidence_complete']=False
    e['original_call_failed']=True;e['first_error']=dict(type='RuntimeError',message='Sampler Tensor failed execution ACL placement/residency')
    e['pytest_call_exception']=dict(type='RuntimeError');e['execution'].pop('output')
    e['observations']=dict(execution={role:dict(tensor_origin={'contract_matches':True},fields={k:dict(observed=value,matches=(k!='location'),error=None) for k,value in dict(device='npu:0',location='none',placement_backend=2,device_id=0).items()},first_rejected_field='location') for role in ['output']})
    return t,r,o,c

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('fault',[None,'backend','ordinal','cpu','getter','missing_witness','witness_device','wrong_source','fallback','Core','cleanup','timeout','native_error'])
def test_fail_stays_fail_but_safe_local_evidence_gap_may_continue(node,fault):
    t,r,o,c=local_failure(node);e=t['pooler_node_evidence'];obs=e['observations']['execution']['output'];log=''
    if fault=='backend':obs['fields']['placement_backend']['observed']=1
    elif fault=='ordinal':obs['fields']['device_id']['observed']=1
    elif fault=='cpu':obs['fields']['location']['observed']='cpu'
    elif fault=='getter':obs['fields']['location']['error']={'type':'RuntimeError'}
    elif fault=='missing_witness':e.pop('witness')
    elif fault=='witness_device':e['witness']['physical']=2
    elif fault=='wrong_source':e['witness']['selected'][0]['site']='/other/op.py:1'
    elif fault=='fallback':t['fallback_finally']=1
    elif fault=='Core':t['core_sha256']='WRONG'
    elif fault=='cleanup':e['cleanup_completed']=False
    elif fault=='timeout':r['timed_out']=True
    elif fault=='native_error':log='ACL_ERROR_RT_DEVICE_UNAVAILABLE'
    assert p.continuation_decision(t,r,o,node,c,True,log)['safe_candidate'] is (fault is None)
    assert p.node_status(t,r,o,node)=='FAIL'

@pytest.mark.parametrize('fault',[None,'missing','mutated','escape','new_Core','budget'])
def test_approved_predecessor_cache_delta(fault):
    initial=[dict(path='/private/cache/old.so',bytes=1,sha256='A'),dict(path='/private/cache/jittor.lock',bytes=1,sha256='B')]
    post=copy.deepcopy(initial);post[1]['sha256']='C';post.append(dict(path='/private/cache/op.so',bytes=2,sha256='D'))
    if fault=='missing':post.pop(0)
    elif fault=='mutated':post[0]['sha256']='X'
    elif fault=='escape':post[-1]['path']='/outside/op.so'
    elif fault=='new_Core':post[-1]['path']='/private/cache/jittor_core.so'
    elif fault=='budget':post[-1]['bytes']=513*1024**2
    if fault:
        with pytest.raises(AssertionError):transition.validate_transition(initial,post,['/private/cache'])
    else:assert transition.validate_transition(initial,post,['/private/cache'])==post

@pytest.mark.parametrize('fault',[None,'case','rejection','fallback','mapping','restore','status'])
def test_native_acceptance_schema_is_not_native_execution(fault):
    r=dict(status='PASS_NATIVE_DATAVIEW_ONLY',Host_context_restored=True,cases=[dict(case=k,passed=True) for k in ['shared_pointer_two_views_bidirectional_writes','old_allocation_retained_across_holder_rebind_delete','last_DataView_release']],rejections=[{}]*7,sdk_mapping=dict(physical=3,user=0,logical=3),**{k:0 for k in ['fallback_before','fallback_after','fallback_after_scope','fallback_finally']})
    if fault=='case':r['cases'].pop()
    elif fault=='rejection':r['rejections'].pop()
    elif fault=='fallback':r['fallback_finally']=1
    elif fault=='mapping':r['sdk_mapping']['physical']=2
    elif fault=='restore':r['Host_context_restored']=False
    elif fault=='status':r['status']='FAIL'
    if fault:
        with pytest.raises(RuntimeError):native.validate_result(r)
    else:native.validate_result(r)

def test_passive_lifecycle_does_not_materialize():
    class Tensor:
        id=7;is_finished=False;device='npu:0';placement_backend=2;device_id=0
        def location(self):return 'none'
        def sync(self):raise AssertionError('forbidden materialization')
        def numpy(self):raise AssertionError('forbidden readback')
    row=lifecycle.snapshot(Tensor(),'future_original_assertion_boundary')
    assert row['fields']['location']['value']=='none' and row['fields']['id']['value']==7
    assert not row['adds_sync'] and not row['adds_Tensor_work']

def test_no_Platt_selected_and_old_runner_and_assertions_unchanged():
    assert len(p.NODES)==3 and all('platt' not in n for n in p.NODES)
    p.check_sources()
    root=Path(__file__).resolve().parents[1]
    old=root.parents[1]/'worktrees/agent-b-basic-semantics-20261116-r41'
    assert (root/'tools/run_upstream_tests.py').read_bytes()==(old/'tools/run_upstream_tests.py').read_bytes()
    tree=ast.parse((root/'tools/native_dataview.py').read_text())
    # Native import is deliberately inside the guarded execution function.
    assert not any(isinstance(n,ast.Import) and any(a.name=='jittor' for a in n.names) for n in tree.body)

@pytest.mark.parametrize('which',['native','remaining'])
@pytest.mark.parametrize('fault',[None,'scope','Core_build','manifest','device'])
def test_new_grants_do_not_reuse_old_or_other_scope(which,fault):
    c=dict(run_id='FROZEN_NEW_SCOPE',nodes=[dict(node=n) for n in p.NODES])
    g=dict(execution_authorized=True,once=True,run_id=c['run_id'],manifest_sha256='EXACT',physical_devices=[3],core_build_attempts=0,retries=0,models=0,attention=0,hccl_world=0)
    if which=='native':g.update(native_workers=1,core_load_attempts=1,official_nodes=[]);module=native_controller
    else:
        g.update(agent_a_release_ack=True,shared_hccl_conflict_cleared=True,core_load_attempts=3,batch_worker_attempts=3,official_nodes=list(p.NODES),official_test_max_calls_per_node=1,batch_device_timeout_seconds=900,count_worker_attempts=0,sampler_worker_attempts=0,pooler_worker_attempts=3,stop_policy='CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT',continue_on_isolated_node_failure=True,management_queries_max=3);module=remaining_batch_controller
    if fault=='scope':g['run_id']='OLD_OR_DIFFERENT_SCOPE'
    elif fault=='Core_build':g['core_build_attempts']=1
    elif fault=='manifest':g['manifest_sha256']='WRONG'
    elif fault=='device':g['physical_devices']=[2]
    if fault:
        with pytest.raises(AssertionError):module.validate_grant(c,'EXACT',g)
    else:module.validate_grant(c,'EXACT',g)

def test_changed_cache_without_successful_named_predecessor_rejected(tmp_path):
    f=tmp_path/'jittor.lock';f.write_text('old')
    initial=[dict(path=str(f),bytes=f.stat().st_size,sha256=transition.sha(f))]
    c=dict(cache_roots=[str(tmp_path)])
    assert transition.resolve(c,initial)==initial
    f.write_text('new')
    with pytest.raises(AssertionError,match='unapproved'):transition.resolve(c,initial)
