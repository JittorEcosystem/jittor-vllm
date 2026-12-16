"""r35 actual event replay and isolated-failure/safety policy CPU contracts.

Management, process and ACL leaves below are explicit fixtures, never hardware.
"""
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import pooler_batch as p
import pooler_batch_controller as controller
import pooler_packet_binding as binding
from test_pooler_batch_cpu import evidence

R35=ROOT.parents[1]/'_state/agent-b-pooler-batch-20261116-r35'

def test_actual_r35_rejected_code_event_replay():
    raw=json.loads((R35/'future-run/nodes/01-relu/pooler.json').read_text())
    e=raw['pooler_node_evidence'];node=p.NODES[0]
    old_path=str(R35.parents[1]/'worktrees/agent-b-pooler-batch-20261116-r35')
    # Exact same installed implementation origin; no report rewriting needed.
    assert str(p.IMPLEMENTATION)+':158' in e['early_history']
    old_source=subprocess.check_output(['git','--no-optional-locks','-C',str(ROOT),'show','71d59393ddf8382f52a02e8d408a1d0a5c0da121:tools/pooler_batch.py'],text=True)
    old_names=next(ast.literal_eval(n.value) for n in ast.parse(old_source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='COMPUTE_OPS' for t in n.targets))
    rows=p.selected_events(node,e['before'],e['early_history'])
    assert len(rows)==1 and rows[0]['sequence']==5 and rows[0]['operation']=='code'
    assert not [r for r in rows if r['operation'] in old_names]  # Original RED.
    p.validate_witness(p.make_witness(node,e['before'],e['early_history'],e['worker_pid']),node)
    # This is a source-bound replay, never a retroactive r35 L1 PASS.
    assert e['execution']=={} and raw['npu_assertion_evidence_complete'] is False
    assert raw['runner_sha256']!=hashlib.sha256((ROOT/'tools/run_upstream_tests.py').read_bytes()).hexdigest()

@pytest.mark.parametrize('fault',['other_site','assertion_site','stale','backend','ordinal','overwrite','structural','mutated'])
def test_actual_code_event_stays_exact_and_strict(fault):
    e=json.loads((R35/'future-run/nodes/01-relu/pooler.json').read_text())['pooler_node_evidence']
    raw=e['early_history'];site=str(p.IMPLEMENTATION)+':158'
    if fault=='other_site':raw=raw.replace(site,site[:-3]+'115')
    elif fault=='assertion_site':raw=raw.replace(site,'/official/test_pooler_activations.py:138')
    elif fault=='stale':raw=raw.replace('seq=5 ','seq=3 ')
    elif fault=='backend':raw=raw.replace('backend=acl','backend=cuda')
    elif fault=='ordinal':raw=raw.replace('device=0','device=1')
    elif fault=='overwrite':raw=raw.replace('overwritten=0','overwritten=1')
    elif fault=='structural':raw=raw.replace('op=code id=35 python='+site,'op=clone id=37 python='+site)
    if fault=='mutated':
        w=p.make_witness(p.NODES[0],e['before'],raw,os.getpid());w['selected'][0]['sequence']=6
        with pytest.raises(RuntimeError):p.validate_witness(w,p.NODES[0])
    else:
        with pytest.raises(RuntimeError):p.selected_events(p.NODES[0],e['before'],raw)

def safe_record(node):
    e=evidence(node);e['cleanup_completed']=True
    t=dict(collected=[node],collection_errors=[],exit_code=0,npu_assertion_evidence_complete=True,
        reports=[dict(nodeid=node,when=k,outcome='passed') for k in ('setup','call','teardown')],
        pooler_node_evidence=e,core_file='CPU_CORE',core_sha256='CPU_CORE_SHA',runner_sha256='CPU_RUNNER_SHA',
        platform_guard=dict(exact_class_identity=True,fields={k:dict(observed=v,matches=True) for k,v in dict(device_type='cuda',physical_backend='acl',dist_backend='hccl').items()}),
        npu_identity=dict(sdk_mapping=dict(backend='acl',api_device_type='cuda',runtime_masked=True,user_device=0,logical_device=3,physical_device=3)),
        probe_tensor=dict(owner='jittor.Var',device='npu:0',location='device',placement_backend=2,device_id=0,tensor_origin={'contract_matches':True}),
        fallback_policy='error',**{k:0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally')})
    receipt=dict(test_process_exit_code=0,timed_out=False)
    outer=dict(process_exit_code=0,normal_exit=True,timed_out=False,forced_signals=[],session_closeout={'forced_groups':[]})
    config=dict(core_file='CPU_CORE',core_sha256='CPU_CORE_SHA',executor_binding={'runner_sha256':'CPU_RUNNER_SHA'})
    return t,receipt,outer,config

def node_failure(t,receipt,outer,kind):
    e=t['pooler_node_evidence'];t['exit_code']=receipt['test_process_exit_code']=outer['process_exit_code']=1
    outer['normal_exit']=False;t['reports'][1]['outcome']='failed';t['npu_assertion_evidence_complete']=False
    e['original_call_failed']=True;e.pop('witness',None);e['execution']={}
    if kind=='numerical':
        e['original_exception']=dict(type='AssertionError',file=str(p.OFFICIAL),line=e['assertion_lines'][0],message='original numeric mismatch')
        e['pytest_call_exception']=dict(type='AssertionError',message='original numeric mismatch')
    else:
        msg='Pooler evidence refused: fresh original '+p.SPECS[e['node']]['semantic']+' ACL submit missing'
        e['first_error']=dict(type='RuntimeError',message=msg)
        e['pytest_call_exception']=dict(type='RuntimeError',message=msg)

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('kind',['pass','numerical','evidence'])
def test_failure_remains_failed_but_may_be_isolated(node,kind):
    t,r,o,c=safe_record(node)
    if kind!='pass':node_failure(t,r,o,kind)
    d=p.continuation_decision(t,r,o,node,c,True,'')
    assert d['safe_candidate'] is True and all(d['critical_checks'].values())
    assert p.node_status(t,r,o,node)==('PASS' if kind=='pass' else 'FAIL')

@pytest.mark.parametrize('fault',['cleanup','unconfirmed_cleanup','session','forced','timeout','signal_exit','core','runner','platform','sdk','probe','fallback','missing_report','setup','teardown','skip','context','graph_cpu','graph_backend','graph_ordinal','native_error','unknown_error','wrong_exception','wrong_assertion_source'])
def test_unsafe_or_unclassified_failure_stops(fault):
    node=p.NODES[0];t,r,o,c=safe_record(node);node_failure(t,r,o,'numerical');e=t['pooler_node_evidence'];clean=True;log=''
    if fault=='cleanup':e['cleanup_error']=dict(type='RuntimeError',message='sync failed')
    elif fault=='unconfirmed_cleanup':e.pop('cleanup_completed')
    elif fault=='session':clean=False
    elif fault=='forced':o['forced_signals']=['SIGTERM']
    elif fault=='timeout':r['timed_out']=True
    elif fault=='signal_exit':r['test_process_exit_code']=-11
    elif fault=='core':t['core_sha256']='wrong'
    elif fault=='runner':t['runner_sha256']='wrong'
    elif fault=='platform':t['platform_guard']['exact_class_identity']=False
    elif fault=='sdk':t['npu_identity']['sdk_mapping']['physical_device']=2
    elif fault=='probe':t['probe_tensor']['location']='cpu'
    elif fault=='fallback':t['fallback_finally']=1
    elif fault=='missing_report':t['reports'].pop()
    elif fault in ('setup','teardown'):t['reports'][0 if fault=='setup' else 2]['outcome']='failed'
    elif fault=='skip':t['reports'][1]['outcome']='skipped'
    elif fault=='context':e['device_context']['restored']=False
    elif fault=='graph_cpu':e['graph']['input'].update(device='cpu',placement_backend=0)
    elif fault=='graph_backend':e['graph']['output']['placement_backend']=1
    elif fault=='graph_ordinal':e['graph']['input']['device_id']=1
    elif fault=='native_error':log='ACL_ERROR_RT_DEVICE_UNAVAILABLE 507035'
    elif fault=='unknown_error':e['original_exception']['type']='ValueError'
    elif fault=='wrong_exception':e['pytest_call_exception']['type']='RuntimeError'
    elif fault=='wrong_assertion_source':e['original_exception']['file']='/some/fixture.py'
    assert p.continuation_decision(t,r,o,node,c,clean,log)['safe_candidate'] is False

CARD='| 3     910B3 | OK | 96.0 38 |\n| 0 | 0000:82:00.0 | 3428 / 65536 |\n| No running processes found in NPU 3 |'
def snapshot():return dict(physical_device=3,chip=0,soc='Ascend 910B3',free_mib=62108,bus_row='0000:82:00.0',processes=[])

@pytest.mark.parametrize('fault',[None,'health','ordinal','chip','soc','memory','pci','tasks','missing_health'])
def test_management_only_next_node_admission(fault):
    s=snapshot();excerpt=CARD
    if fault=='health':excerpt=excerpt.replace(' OK ',' WARN ')
    elif fault=='ordinal':s['physical_device']=2
    elif fault=='chip':s['chip']=1
    elif fault=='soc':s['soc']='Other'
    elif fault=='memory':s['free_mib']=100
    elif fault=='pci':s['bus_row']='other'
    elif fault=='tasks':s['processes']=['foreign process']
    elif fault=='missing_health':excerpt=''
    if fault:
        with pytest.raises(RuntimeError):p.validate_card3_snapshot(s,excerpt,'0000:82:00.0')
    else:assert p.validate_card3_snapshot(s,excerpt,'0000:82:00.0')['health']=='OK'

@pytest.mark.parametrize('previous',['PASS','FAIL','BLOCKED'])
@pytest.mark.parametrize('safe',[False,True])
def test_transition_requires_actual_safe_receipt(previous,safe):
    rows=[dict(status=previous,continuation=dict(safe_to_continue=safe)),dict(status='NOT_RUN')]
    if safe:binding.transition(rows,1,'PASS');assert rows[1]['status']=='PASS'
    else:
        with pytest.raises(RuntimeError):binding.transition(rows,1,'PASS')

@pytest.mark.parametrize('index',[0,1,2,3])
@pytest.mark.parametrize('mode',['pass','numerical','evidence','fallback','unknown','missing_report','management','core_boundary','verification_budget'])
def test_actual_controller_continues_only_safe_independent_nodes(tmp_path,monkeypatch,index,mode):
    rows=[dict(node=n,evidence=str(tmp_path/'future-run/nodes'/str(i)/'pooler.json')) for i,n in enumerate(p.NODES)]
    _,_,_,fixed=safe_record(p.NODES[0])
    c=dict(fixed,uid=os.getuid(),host_pid_namespace=os.readlink('/proc/self/ns/pid'),controller_cwd=str(tmp_path),nodes=rows,
        commands=[['CPU_ONLY',n] for n in p.NODES],environment={},kernel_lock={'CPU_FIXTURE':True},
        expected_pci_bus='0000:82:00.0',runner=str(ROOT/'tools/run_upstream_tests.py'),cache_roots=[])
    attempts=[];events=[];proofs=[];clock=[0.0]
    import time
    monkeypatch.setattr(time,'monotonic',lambda:clock[0])
    def between(config):
        events.append('source-verification')
        if mode=='verification_budget' and len(attempts)==index:clock[0]=1100
    def write(path,obj):
        with Path(path).open('x') as f:json.dump(obj,f)
    def read(path):return json.loads(Path(path).read_text())
    rfd,wfd=os.pipe()
    def run(command,env,directory,label,timeout):
        i=len(attempts);node=p.NODES[i];attempts.append(node);t,r,o,_=safe_record(node)
        if i==index:
            if mode in ('numerical','evidence','management','core_boundary'):node_failure(t,r,o,'numerical' if mode=='numerical' else 'evidence')
            elif mode=='fallback':t['fallback_finally']=1
            elif mode=='unknown':node_failure(t,r,o,'numerical');t['pooler_node_evidence']['original_exception']['type']='ValueError'
            elif mode=='missing_report':t['reports']=[]
        pid=dict(pid=100+i,uid=os.getuid(),start_ticks=1000+i)
        r.update(test_process_identity=pid)
        write(directory/'pooler.json',t);write(directory/'pooler.json.process.json',r);write(directory/'pooler.json.launch.json',dict(test_process=pid))
        (directory/'pooler-controller.stderr').write_text('');(directory/'pooler-controller.stdout').write_text('')
        return o
    def continuation(config,host,utilities,acceptance,current_output):
        i=len(attempts)-1;proofs.append(i)
        if i==index and mode in ('management','core_boundary'):raise RuntimeError('unsafe boundary '+mode)
        return dict(health='OK',core_unchanged=True,own_lock_still_held=True)
    host=SimpleNamespace(STAGE=tmp_path,identity=lambda pid:dict(pid=pid),write_once=write,
        acquire_existing_kernel=lambda *a:(events.append('CPU_LOCK_LEAF') or wfd),
        parse_snapshot=lambda *a:snapshot(),run_bounded=run)
    utilities=SimpleNamespace(lease_lines=lambda *a:[],card3_excerpt=lambda *a:CARD)
    injected=dict(HERE=tmp_path,STARTUP_IDENTITY={'CPU_FIXTURE':True},Path=Path,os=os,hashlib=hashlib,importlib=importlib,
        subprocess=SimpleNamespace(run=lambda *a,**k:SimpleNamespace(returncode=0,stdout=CARD,stderr='')),
        read=read,sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest(),
        verify=lambda:(events.append('identity') or c,'CPU_ONLY'),validate_grant=lambda *a:None,
        host_helpers=lambda *a:(utilities,host),verify_files=lambda:None,verify_between_nodes=between,
        verify_continuation=continuation,
        checked_binding=lambda *a:SimpleNamespace(transition=binding.transition,validate_worker_receipt=lambda *a:True),
        close_test_session=lambda *a:dict(session_observed=True,forced_groups=[],remaining_live_processes=[]),
        assess=lambda *a:dict(status='L1_PASS_SINGLE_NODE_ONLY'))
    for name,value in injected.items():monkeypatch.setattr(controller,name,value,raising=False)
    write(tmp_path/'grant.json',{});write(tmp_path/'RUN_MANIFEST.json',{})
    try:rc=controller.device(tmp_path/'grant.json')
    finally:os.close(rfd)
    result=read(tmp_path/'future-run/RESULT.json')
    stop=mode in ('fallback','unknown','missing_report','management','core_boundary','verification_budget')
    # Last-node continuation management is intentionally not requested.
    if mode in ('management','core_boundary') and index==3:stop=False
    count=index if mode=='verification_budget' else index+1 if stop else 4
    assert len(attempts)==count
    assert events.index('identity')<events.index('CPU_LOCK_LEAF')
    assert rc==(0 if mode=='pass' else 1)
    assert result['management_queries']<=4
    if mode in ('numerical','evidence') or (mode in ('management','core_boundary') and index==3):
        assert result['nodes'][index]['status']=='FAIL'
        assert all(r['status']=='PASS' for i,r in enumerate(result['nodes']) if i!=index)
        assert result['status']=='COMPLETE_SELECTED_BATCH_WITH_NONPASS'
        assert result['first_error'] and result['node_errors']
    if stop:assert all(row['status']=='NOT_RUN' for row in result['nodes'][index+1:])

def test_actual_boundary_guard_rejects_changed_core_before_management(tmp_path,monkeypatch):
    config=dict(core_file='core',core_sha256='expected',core_stamp='stamp')
    monkeypatch.setattr(controller,'sha',lambda p:'changed',raising=False)
    with pytest.raises(AssertionError,match='Core changed'):
        controller.verify_continuation(config,None,None,None,tmp_path)

def test_old_grant_cannot_enable_new_continuation_policy():
    c=dict(run_id='CPU_ONLY',nodes=[{'node':n} for n in p.NODES])
    old=json.loads((R35/'ROOT_GO.json').read_text());old.update(run_id=c['run_id'],manifest_sha256='CPU_ONLY')
    with pytest.raises(AssertionError):controller.validate_grant(c,'CPU_ONLY',old)

