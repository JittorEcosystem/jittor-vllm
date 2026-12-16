"""Original CPU math, strict passive witnesses and isolated-failure safety.

Native Torch performs math. Native Jittor/device/history/process leaves are
explicit fixtures, never claims of complete frontend or device execution.
"""
import ast
from abc import ABC,abstractmethod
from collections.abc import Set
import copy
from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
from typing import TypeAlias

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import basic_batch as p
import basic_batch_controller as controller
import basic_packet_binding as binding
import pooler_batch as prior
from test_pooler_batch_cpu import context_sources

torch.set_num_threads(1)
R40=ROOT.parents[1]/'_state/agent-b-pooler-resumed-20261116-r40'
R35=ROOT.parents[1]/'_state/agent-b-pooler-batch-20261116-r35'

def source_exec(path,env):
    tree=ast.parse(Path(path).read_text())
    # Only native package/discovery/type imports are projected. Every original
    # definition/body/default/assertion and literal retains its original AST.
    tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
    tree.body.insert(0,ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0))
    ast.fix_missing_locations(tree)
    exec(compile(tree,str(path),'exec'),env)

def original_cpu_sources(node,monkeypatch):
    p.check_sources();spec=p.SPECS[node]
    # Parameter metadata is the explicit CPU projection; not a fake Tensor,
    # collective, device provider or model engine.
    def params(**kw):return SimpleNamespace(task=kw.get('task','embed'),dimensions=kw.get('dimensions'),use_activation=kw.get('use_activation'),**{k:v for k,v in kw.items() if k not in ('task','dimensions','use_activation')})
    env=dict(__name__='cpu_original_pooler_metadata',torch=torch,nn=torch.nn,np=np,dataclass=dataclass,
        ABC=ABC,abstractmethod=abstractmethod,Set=Set,TypeAlias=TypeAlias,pytest=pytest,
        PoolingParams=params,PoolingTask=str,PIN_MEMORY=False)
    meta=ModuleType(env['__name__']);meta.__dict__.update(env);monkeypatch.setitem(sys.modules,meta.__name__,meta)
    source_exec(p.SITE/'vllm/v1/pool/metadata.py',meta.__dict__)
    env.update({n:meta.__dict__[n] for n in ('PoolingCursor','PoolingMetadata','PoolingStates')})
    mod=ModuleType(spec['module']);mod.__file__=str(spec['implementation']);mod.__dict__.update(env,__name__=spec['module'])
    source_exec(spec['implementation'],mod.__dict__);monkeypatch.setitem(sys.modules,spec['module'],mod)
    test=dict(env,**{k:v for k,v in mod.__dict__.items() if not k.startswith('__')})
    test['__name__']='cpu_original_official_tests'
    test_module=ModuleType(test['__name__']);test_module.__dict__.update(test)
    monkeypatch.setitem(sys.modules,test_module.__name__,test_module);test=test_module.__dict__
    source_exec(spec['official'],test)
    cl,fn=node.split('::')[1:]
    return test,mod,getattr(test[cl](),fn)

def identity(node,role,stage):
    return dict(role=role,stage=stage,owner='jittor.Var',tensor_origin={'contract_matches':True},device='npu:0',
        location='none' if stage=='graph' else 'device',placement_backend=2,device_id=0,
        shape=p.SPECS[node]['roles'][role],dtype='torch.float32',
        sdk_mapping=dict(backend='acl',api_device_type='cuda',user_device=0,logical_device=3,physical_device=3,runtime_masked=True),sdk_mapping_scope='authenticated_runtime_mapping')

def history(node,seq=9):
    spec=p.SPECS[node]
    return ('[Recent launch candidates] backend=acl device=0 stream=unknown (device-wide error); overwritten=0; unavailable_threads=0; unrecorded_origin_captures=0\n'
        +f'  seq={seq} stream=123 op=code id=35 python={spec["implementation"]}:{spec["sites"][0]}')

def evidence(node):
    spec=p.SPECS[node]
    tree=ast.parse(spec['official'].read_text());cl,fn=node.split('::')[1:]
    f=next(x for c in tree.body if isinstance(c,ast.ClassDef) and c.name==cl for x in c.body if isinstance(x,ast.FunctionDef) and x.name==fn)
    lines=sorted(x.lineno for x in ast.walk(f) if isinstance(x,ast.Assert))
    before=dict(active=None,thread=1,recorded_default='cpu')
    return dict(node=node,parameters=p.PARAMS[node],sources=p.SOURCES,worker_pid=123,calls=1,returns=1,official_returns=1,same_original_locals=True,
        assertion_lines=lines,observed_assertion_lines=lines,factory_context_observed='cuda:0',cleanup_completed=True,
        graph={k:identity(node,k,'graph') for k in spec['roles']},execution={k:identity(node,k,'execution') for k in spec['roles']},
        device_context=dict(sources=p.CONTEXT_MODULES,scope='pytest_runtest_call_only',api='with torch.device("cuda:0")',before=before,after=before,inside=dict(active='cuda:0',thread=1),restored=True,adds_tensor_work=False,adds_sync=False,manual_device_set=False),
        witness=p.make_witness(node,history(node,3),history(node),123))

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('wrong_math',[False,True])
def test_actual_original_math_and_observer(context_sources,monkeypatch,node,wrong_math):
    test,mod,fn=original_cpu_sources(node,monkeypatch)
    tm,fm,proxy,backend,sets=context_sources
    monkeypatch.setattr(p,'public_context_modules',lambda target:prior.public_context_modules(proxy))
    semantic=p.SPECS[node]['semantic']
    if wrong_math:
        if semantic=='matrix_projection' or p.SPECS[node].get('weight_attr'):
            old=torch.nn.Linear.forward;calls=[0]
            def incorrect_first(self,x):
                calls[0]+=1
                return torch.zeros((x.shape[0],self.out_features)) if calls[0]==1 else old(self,x)
            monkeypatch.setattr(torch.nn.Linear,'forward',incorrect_first)
        elif semantic=='affine_calibration':
            cls=mod.TokenClassifierPoolerHead;old=cls.__init__
            def wrong_sigma(self,*a,**kw):old(self,*a,**kw);self.logit_sigma=3.0
            monkeypatch.setattr(cls,'__init__',wrong_sigma)
        elif semantic in ('score_center','score_scale'):
            cls=mod.ClassifierPoolerHead;old=cls.__init__
            def wrong_calibration(self,*a,**kw):
                old(self,*a,**kw)
                if semantic=='score_center':self.logit_mean=3.0
                else:self.logit_sigma=2.0
            monkeypatch.setattr(cls,'__init__',wrong_calibration)
        elif semantic=='list_stack':
            old=torch.stack;calls=[0]
            def wrong_first(values,*a,**kw):
                calls[0]+=1;out=old(values,*a,**kw)
                return torch.zeros_like(out) if calls[0]==1 else out
            monkeypatch.setattr(torch,'stack',wrong_first)
        else:
            old=test['_make_pooling_cursor']
            def wrong_cursor(*a,**kw):
                cursor=old(*a,**kw);cursor.first_token_indices_gpu[:]=1;return cursor
            test['_make_pooling_cursor']=wrong_cursor
    current=[0]
    def snapshot(value,observation,stage):
        assert isinstance(value,torch.Tensor) and str(value.device)=='cpu'
        observation.update(CPU_TEST_BOUNDARY=True,shape=list(value.shape))
        # The observer labels roles; shape/dtype are still the actual CPU values.
        return dict(identity(node,next(iter(p.SPECS[node]['roles'])),stage),shape=list(value.shape),dtype=str(value.dtype))
    def launch_history():current[0]+=1;return history(node,3 if current[0]==1 else 9)
    record={};observer=p.BasicObserver(SimpleNamespace(nodeid=node,obj=fn),snapshot,record,launch_history)
    with p.PublicDeviceScope(proxy,observer.e):
        sys.setprofile(observer.observe);sys.settrace(observer.trace)
        try:
            if wrong_math:
                with pytest.raises(AssertionError):fn()
                observer.e['original_call_failed']=True
            else:fn()
        finally:sys.setprofile(None);sys.settrace(None)
    assert tm.active_device_context() is None
    if wrong_math:
        with pytest.raises(RuntimeError):observer.complete()
        assert observer.e['original_exception']['type']=='AssertionError'
    else:
        observer.complete();assert observer.e['calls']==observer.e['returns']==observer.e['official_returns']==1

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('fault',[None,'CPU','backend','ordinal','physical','getter','missing_role','wrong_shape','wrong_dtype','location','fallback','missing_phase','bad_exit','wrong_node'])
def test_strict_acceptance(node,fault):
    e=evidence(node);t=dict(collected=[node],collection_errors=[],reports=[dict(nodeid=node,when=w,outcome='passed') for w in ('setup','call','teardown')],pooler_node_evidence=e,exit_code=0,npu_assertion_evidence_complete=True,
        **{k:0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally')})
    r=dict(test_process_exit_code=0,timed_out=False);o=dict(process_exit_code=0,normal_exit=True,timed_out=False,forced_signals=[])
    row=e['execution']['output']
    if fault=='CPU':row.update(device='cpu',location='cpu',placement_backend=0)
    elif fault=='backend':row['placement_backend']=1
    elif fault=='ordinal':row['device_id']=1
    elif fault=='physical':row['sdk_mapping']['physical_device']=2
    elif fault=='getter':row['tensor_origin']['contract_matches']=False
    elif fault=='missing_role':e['execution'].pop(next(iter(e['execution'])))
    elif fault=='wrong_shape':row['shape']=[999]
    elif fault=='wrong_dtype':row['dtype']='torch.float16'
    elif fault=='location':row['location']='none'
    elif fault=='fallback':t['fallback_finally']=1
    elif fault=='missing_phase':t['reports'].pop()
    elif fault=='bad_exit':r['test_process_exit_code']=1
    elif fault=='wrong_node':e['witness']['node']='other'
    assert p.node_status(t,r,o,node)==('PASS' if fault is None else 'FAIL')

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('fault',['missing','unrelated','assertion','backend','ordinal','stale','overwrite','no_origin','structural','tamper','cross_worker'])
def test_acl_evidence_stays_exact(node,fault):
    before=history(node,3);early=history(node)
    spec=p.SPECS[node];site=str(spec['implementation'])+':'+str(spec['sites'][0])
    if fault=='missing':early=before
    elif fault=='unrelated':early=early.replace(site,'/other/math.py:1')
    elif fault=='assertion':early=early.replace(site,str(spec['official'])+':1')
    elif fault=='backend':early=early.replace('backend=acl','backend=cuda')
    elif fault=='ordinal':early=early.replace('device=0','device=1')
    elif fault=='stale':early=early.replace('seq=9','seq=3')
    elif fault=='overwrite':early=early.replace('overwritten=0','overwritten=1')
    elif fault=='no_origin':early=early.replace('unrecorded_origin_captures=0','unrecorded_origin_captures=1')
    elif fault=='structural':early=early.replace('op=code','op=clone')
    if fault in ('tamper','cross_worker'):
        e=evidence(node)
        if fault=='tamper':e['witness']['selected'][0]['sequence']=10
        else:e['worker_pid']=999
        with pytest.raises(RuntimeError):p.validate_evidence(e,node)
    else:
        with pytest.raises(RuntimeError):p.make_witness(node,before,early,123)

def test_failed_snapshot_preserves_existing_raw_observation_without_relaxing():
    observer=prior.PoolerObserver.__new__(prior.PoolerObserver);observer.e={'execution':{}};observer.node=prior.NODES[3]
    def fail(value,obs,stage):obs.update(fields={'location':{'observed':'cpu','matches':False}},first_rejected_field='location');raise RuntimeError('original rejection')
    observer.snapshot=fail
    with pytest.raises(RuntimeError,match='original rejection'):observer.capture('output',object(),'execution')
    assert observer.e['observations']['execution']['output']['first_rejected_field']=='location'
    assert observer.e['execution']=={}

def test_actual_sigmoid_report_is_not_arbitrary_acl_proof():
    t=json.loads((R40/'future-run/nodes/02-sigmoid/pooler.json').read_text());e=t['pooler_node_evidence']
    assert 'backend=acl device=0' in e['early_history']
    assert str(prior.IMPLEMENTATION)+':115' not in e['early_history']
    with pytest.raises(RuntimeError,match='sigmoid ACL submit missing'):prior.selected_events(prior.NODES[1],e['before'],e['early_history'])
    assert t['fallback_finally']==0 and not e.get('original_exception')

def test_actual_L2_failure_does_not_invent_missing_fields():
    e=json.loads((R40/'future-run/nodes/04-normalize/pooler.json').read_text())['pooler_node_evidence']
    assert e['first_error']['message']=='Sampler Tensor failed execution ACL placement/residency'
    assert set(e['execution'])=={'input'} and 'output' not in e['observations']['execution']
    assert e['witness']['selected'] and not e.get('original_exception')

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('operation',['mapped_matmul','matmul_trans_1','reindex','reindex_reduce'])
def test_new_native_compute_names_still_require_exact_site(node,operation):
    early=history(node).replace('op=code','op='+operation)
    assert p.selected_events(node,history(node,3),early)[0]['operation']==operation
    bad=early.replace(str(p.SPECS[node]['implementation']),'/unrelated/op.py')
    with pytest.raises(RuntimeError):p.selected_events(node,history(node,3),bad)

@pytest.mark.parametrize('mode',['controller','worker'])
@pytest.mark.parametrize('fault',[None,'path','SHA','mode','namespace','cwd','PYTHONPATH','code_path'])
def test_actual_import_receipt_refuses_identity_mismatch(mode,fault):
    modules={n:dict(path='/cpu/tools/'+n+'.py',sha256='CPU_SHA_'+n) for n in binding.MODULES}
    c=dict(python_executable='CPU_PY',runner='/cpu/tools/run_upstream_tests.py',controller_cwd='/cpu/packet',worker_cwd='/cpu/official',
        executor_binding=dict(modules=modules,controller_pythonpath='CPU_PATH',worker_pythonpath='CPU_PATH_TOOLS'))
    o=dict(mode=mode,python_executable=c['python_executable'],cwd=c[mode+'_cwd'],pythonpath=c['executor_binding'][mode+'_pythonpath'],
        modules=copy.deepcopy(modules),function_code_paths=dict(execute=c['runner'],main=c['runner']),snapshot=c['worker_cwd'],framework_modules=[],device_calls=0,core_loads=0,locks_acquired=0,
        plan=dict(status='PREPARED_NOT_EXECUTED',framework_imported=False,cwd=c['worker_cwd'],command=['CPU_PY','-u','-c','CPU_ONLY',c['runner'],p.NODES[0]]))
    if fault=='path':o['modules']['run_upstream_tests']['path']='/old/r28/run_upstream_tests.py'
    elif fault=='SHA':o['modules']['basic_batch']['sha256']='WRONG_SHA'
    elif fault=='mode':o['mode']='other'
    elif fault=='namespace':o['framework_modules']=['jittor']
    elif fault=='cwd':o['cwd']='/old/root'
    elif fault=='PYTHONPATH':o['pythonpath']='WRONG_PATH'
    elif fault=='code_path':o['function_code_paths']['execute']='/other/module.py'
    if fault:
        with pytest.raises(RuntimeError):binding.validate_observation(c,o,mode)
    else:binding.validate_observation(c,o,mode)

def test_old_device_guards_and_official_files_stay_fixed():
    import subprocess
    old=subprocess.check_output(['git','-C',str(ROOT),'show','300219a0060ab9ddded6a87913c3f20202c8083e:tools/run_upstream_tests.py'],text=True)
    now=(ROOT/'tools/run_upstream_tests.py').read_text()
    funcs=lambda s:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    a,b=funcs(old),funcs(now)
    assert all(a[name]==b[name] for name in a if name not in ('execute','main'))
    lock=json.loads((ROOT/'upstream/lock.json').read_text())['files']
    for node in p.NODES:
        relative=node.split('::')[0];file=ROOT/'upstream/vllm'/relative
        assert hashlib.sha256(file.read_bytes()).hexdigest()==lock[relative]
    assert not {'jittor_core','torch_npu'}&set(sys.modules)

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('fails',[False,True])
def test_actual_runner_hook_uses_basic_observer_and_restores(context_sources,monkeypatch,node,fails):
    ns,mod,fn=original_cpu_sources(node,monkeypatch)
    tm,fm,proxy,backend,sets=context_sources
    monkeypatch.setattr(p,'public_context_modules',lambda target:prior.public_context_modules(proxy))
    count=[0];cleanups=[];record={'npu_identity':{'sdk_mapping':identity(node,'output','graph')['sdk_mapping']}}
    def history():count[0]+=1;return globals()['history'](node,3 if count[0]==1 else 9)
    def snapshot(value,jt,mapping,stage,observation):
        assert isinstance(value,torch.Tensor) and str(value.device)=='cpu'
        observation['CPU_TEST_BOUNDARY']=True
        return dict(identity(node,'output',stage),shape=list(value.shape),dtype=str(value.dtype))
    def cleanup(flag):
        assert tm.active_device_context() is None;cleanups.append(flag)
    tree=ast.parse((ROOT/'tools/run_upstream_tests.py').read_text())
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    cls=next(n for n in ast.walk(execute) if isinstance(n,ast.ClassDef) and n.name=='Evidence')
    env=dict(pytest=pytest,sys=sys,device='npu',torch=proxy,jt=SimpleNamespace(sync_all=cleanup),record=record,
        POOLER_NODES=prior.NODES,BASIC_NODES=p.NODES,PoolerObserver=prior.PoolerObserver,BasicObserver=p.BasicObserver,
        PublicDeviceScope=p.PublicDeviceScope,npu_sampler_tensor_identity=snapshot,npu_sampler_launch_history=lambda jt:history())
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(ROOT/'tools/run_upstream_tests.py'),'exec'),env)
    item=SimpleNamespace(nodeid=node,obj=fn);gen=env['Evidence']().pytest_runtest_call(item)
    assert tm.active_device_context() is None and next(gen) is None
    assert str(tm.active_device_context())=='cuda:0'
    if not fails:fn()
    outcome=SimpleNamespace(excinfo=(ValueError,ValueError('CPU original call exception'),None) if fails else None)
    with pytest.raises(StopIteration):gen.send(outcome)
    assert tm.active_device_context() is None and sys.gettrace() is None and sys.getprofile() is None and cleanups==[True]
    assert record['pooler_node_evidence']['device_context']['restored'] is True
    assert record['pooler_node_evidence']['cleanup_completed'] is True
    if fails:assert record['pooler_node_evidence']['pytest_call_exception']['type']=='ValueError'
    else:p.validate_evidence(record['pooler_node_evidence'],node)


# Same reviewed r40 safety contracts, exercised with the new exact four-node catalog.
CARD='| 3     910B3 | OK | 96.0 38 |\n| 0 | 0000:82:00.0 | 3428 / 65536 |\n| No running processes found in NPU 3 |'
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
        e['original_exception']=dict(type='AssertionError',file=str(p.SPECS[e['node']]['official']),line=e['assertion_lines'][0],message='original numeric mismatch')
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
