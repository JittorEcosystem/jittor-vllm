"""Targeted CPU tests; native math, pinned context sources, explicit ACL leaves.

No native Jittor/Core is imported. These are executor acceptance tests, not
device/complete-conftest PASS evidence.
"""
import ast
import builtins
from collections import namedtuple
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import threading
import types
import typing
from types import ModuleType,SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import pooler_batch as p

HEADER='\n[Recent launch candidates] backend=acl device=0 stream=unknown; overwritten=0; unavailable_threads=0; unrecorded_origin_captures=0'

def history(node,sequence=9):
    return HEADER+'\n  seq='+str(sequence)+' stream=42 op=fused_op id=0 fused_ids=[13,2] python='+str(p.IMPLEMENTATION)+':'+str(p.SPECS[node]['line'])

def identity(stage,node):
    return dict(stage=stage,owner='jittor.Var',tensor_origin={'contract_matches':True},device='npu:0',
        location='none' if stage=='graph' else 'device',placement_backend=2,device_id=0,
        shape=p.SPECS[node]['shape'],dtype='torch.float32',sdk_mapping_scope='authenticated_runtime_mapping',
        sdk_mapping=dict(backend='acl',api_device_type='cuda',user_device=0,physical_device=3,runtime_masked=True))

def evidence(node):
    state=dict(active=None,recorded_default='cpu',thread=1)
    return dict(node=node,parameters=p.PARAMS[node],sources=dict(p.SOURCES),worker_pid=os.getpid(),
        calls=1,returns=1,official_returns=1,same_original_locals=True,
        assertion_lines=[100],observed_assertion_lines=[100],factory_context_observed='cuda:0',
        graph={k:identity('graph',node) for k in ('input','output')},
        execution={k:identity('execution',node) for k in ('input','output')},
        device_context=dict(api='with torch.device("cuda:0")',scope='pytest_runtest_call_only',sources=p.CONTEXT_MODULES,
            before=state,inside=dict(state,active='cuda:0'),after=state,restored=True,
            adds_tensor_work=False,adds_sync=False,manual_device_set=False),
        witness=p.make_witness(node,history(node,3),history(node,9),os.getpid()))

@pytest.mark.parametrize('node',p.NODES)
def test_full_frozen_acceptance_positive(node):p.validate_evidence(evidence(node),node)

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('fault',['cpu','backend','ordinal','physical','getter','lazy_execution','shape','dtype',
    'missing_event','other_site','stale_event','event_backend','event_device','event_overwritten','event_lost_origin',
    'witness_mutated','wrong_node','different_worker','call_failed','assertion_missing','context_restoration','context_absent',
    'context_wrong_source','extra_sync','extra_tensor','source_sha'])
def test_full_frozen_acceptance_negative(node,fault):
    e=evidence(node);x=e['execution']['output'];w=e['witness']
    if fault=='cpu':x.update(device='cpu',location='cpu',placement_backend=0)
    elif fault=='backend':x['placement_backend']=1
    elif fault=='ordinal':x['device_id']=1
    elif fault=='physical':x['sdk_mapping']['physical_device']=2
    elif fault=='getter':x['tensor_origin']['contract_matches']=False
    elif fault=='lazy_execution':x['location']='none'
    elif fault=='shape':x['shape']=[99]
    elif fault=='dtype':x['dtype']='torch.float16'
    elif fault=='missing_event':e.pop('witness')
    elif fault=='other_site':w['early']=history(p.NODES[(p.NODES.index(node)+1)%4])
    elif fault=='stale_event':w['early']=history(node,3)
    elif fault=='event_backend':w['early']=history(node).replace('backend=acl','backend=cuda')
    elif fault=='event_device':w['early']=history(node).replace('device=0','device=1')
    elif fault=='event_overwritten':w['early']=history(node).replace('overwritten=0','overwritten=1')
    elif fault=='event_lost_origin':w['early']=history(node).replace('unrecorded_origin_captures=0','unrecorded_origin_captures=1')
    elif fault=='witness_mutated':w['selected'][0]['sequence']=100
    elif fault=='wrong_node':e['node']='other'
    elif fault=='different_worker':e['worker_pid']=os.getpid()+1
    elif fault=='call_failed':e['original_call_failed']=True
    elif fault=='assertion_missing':e['observed_assertion_lines']=[]
    elif fault=='context_restoration':e['device_context']['restored']=False
    elif fault=='context_absent':e['factory_context_observed']=None
    elif fault=='context_wrong_source':e['device_context']['sources']={}
    elif fault=='extra_sync':w['added_sync']=True
    elif fault=='extra_tensor':w['added_tensor_work']=True
    elif fault=='source_sha':e['sources']={}
    # Prove bad native events are rejected even when someone recomputes the
    # serialization seal; this is not just a checksum test.
    if fault.startswith('event_') or fault in ('other_site','stale_event','extra_sync','extra_tensor'):
        w['sha256']=hashlib.sha256(p.canonical({k:v for k,v in w.items() if k!='sha256'})).hexdigest()
    with pytest.raises(RuntimeError):p.validate_evidence(e,node)

def compile_selected(path,names,ns):
    tree=ast.parse(Path(path).read_text());selected=[]
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names:selected.append(n)
        elif isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id in names for k in n.targets):selected.append(n)
        elif isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id in names:selected.append(n)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),ns)

@pytest.fixture
def context_sources(monkeypatch):
    """Real compat context/resolver Python; native backend queries are metadata leaves."""
    names=p.CONTEXT_MODULES;tp=names['jittor.compat.torch.types']['path'];fp=names['jittor.compat.torch.frontend']['path']
    tm=ModuleType('jittor.compat.torch.types');tm.__file__=tp
    current=[0];sets=[]
    def set_device(i):sets.append(i);current[0]=i
    backend=SimpleNamespace(Var=type('CPUPlacementMetadataVar',(),{}),current_device=lambda:current[0],set_device=set_device,
        compiler=SimpleNamespace(has_acl=1),core=SimpleNamespace(registered_backends=lambda:['cpu','acl'],backend_device_count=lambda name:1,current_device=lambda:current[0]))
    tm.__dict__.update(threading=threading,typing=typing,jt=backend,EXPECTED=(RuntimeError,),
        swallowed=lambda *a:pytest.fail('unexpected swallowed device failure'))
    compile_selected(tp,{'device','kind_of','_check_type','_check_index','_is_index','_DEVICE_TYPES','_accelerator_type','_DEVICE_CTX_STACK','_DEFAULT_DEVICE_CONTEXT','_default_device_stack','active_device_context'},tm.__dict__)
    fm=ModuleType('jittor.compat.torch.frontend');fm.__file__=fp
    original_import=builtins.__import__
    def importer(name,globals=None,locals=None,fromlist=(),level=0):
        if name=='types' and level==1:return tm
        return original_import(name,globals,locals,fromlist,level)
    fm.__dict__.update(__builtins__=dict(vars(builtins),__import__=importer))
    compile_selected(fp,{'_DEFAULT_DEVICE','default_device','set_default_device_spelling','_placement_request'},fm.__dict__)
    monkeypatch.setitem(sys.modules,tm.__name__,tm);monkeypatch.setitem(sys.modules,fm.__name__,fm)
    proxy=SimpleNamespace(device=tm.device)
    return tm,fm,proxy,backend,sets

@pytest.mark.parametrize('fails',[False,True])
def test_actual_public_context_routes_original_resolver_and_restores(context_sources,fails):
    tm,fm,torch,backend,sets=context_sources;e={}
    assert fm._placement_request(backend,None)==(0,0)
    def original_factory_default():return fm._placement_request(backend,None)
    try:
        with p.PublicDeviceScope(torch,e):
            assert original_factory_default()==(2,0)
            assert fm._placement_request(backend,'cpu')==(0,0)  # Explicit CPU is never overridden.
            with pytest.raises(RuntimeError,match='Invalid'):fm._placement_request(backend,'cuda:1')
            if fails:raise ValueError('original test error')
    except ValueError:
        assert fails
    assert fm._placement_request(backend,None)==(0,0)
    assert e['device_context']['restored'] and not sets

@pytest.mark.parametrize('fault',['class','module','sha','outer_context'])
def test_public_context_fail_closed(context_sources,monkeypatch,fault):
    tm,fm,torch,backend,sets=context_sources
    if fault=='class':torch.device=lambda *a:None
    elif fault=='module':monkeypatch.delitem(sys.modules,tm.__name__)
    elif fault=='sha':monkeypatch.setattr(p,'CONTEXT_MODULES',{k:dict(v,sha256='0'*64) for k,v in p.CONTEXT_MODULES.items()})
    elif fault=='outer_context':tm.device('cpu').__enter__()
    try:
        with pytest.raises(RuntimeError):
            with p.PublicDeviceScope(torch,{}):pytest.fail('must not reach original call')
    finally:
        if fault=='outer_context':tm.active_device_context().__exit__()
    assert not sets

def original_cpu_sources():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from abc import ABC,abstractmethod
    from typing import TypeVar,Callable
    assert torch.__version__=='2.13.0+cpu' and torch.version.cuda is None and 'jittor' not in sys.modules
    ns=dict(__name__='cpu_original_pooler',torch=torch,nn=nn,F=F,ABC=ABC,abstractmethod=abstractmethod,Callable=Callable,
        _T=TypeVar('_T',torch.Tensor,list[torch.Tensor]),logger=SimpleNamespace(warning=lambda *a,**k:None))
    compile_selected(p.IMPLEMENTATION,{'PoolerActivation','PoolerNormalize','PoolerMultiLabelClassify','PoolerClassify','LambdaPoolerActivation'},ns)
    compile_selected(p.OFFICIAL,{n.split('::')[1] for n in p.NODES},ns)
    return torch,ns

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('bad_math',[False,True])
def test_real_observer_original_cpu_math_and_assertions(context_sources,monkeypatch,node,bad_math):
    torch,ns=original_cpu_sources();tm,fm,proxy,backend,sets=context_sources
    mod=ModuleType('vllm.model_executor.layers.pooler.activations');mod.__file__=str(p.IMPLEMENTATION);mod.__dict__.update(ns)
    monkeypatch.setitem(sys.modules,'vllm.model_executor.layers.pooler.activations',mod)
    # Explicit CPU boundary: real compat context Python, native CPU math and
    # source, ACL Tensor/history leaves are test fixtures. Production uses the
    # unchanged actual Jittor/getter/SDK/native-builtin guards.
    original_modules=p.public_context_modules
    monkeypatch.setattr(p,'public_context_modules',lambda target:original_modules(proxy))
    cls_name,method_name=node.split('::')[1:];item=SimpleNamespace(nodeid=node,obj=getattr(ns[cls_name](),method_name))
    if bad_math:
        method=mod.__dict__[p.SPECS[node]['cls']].forward_chunk
        # Keep the original operation frame/source; corrupt its functional
        # provider only inside this isolated CPU source namespace.
        if p.SPECS[node]['semantic']=='relu':monkeypatch.setattr(ns['nn'].ReLU,'forward',lambda self,x:torch.zeros_like(x))
        else:
            name={'sigmoid':'sigmoid','softmax':'softmax','normalize':'normalize'}[p.SPECS[node]['semantic']]
            monkeypatch.setattr(ns['F'],name,lambda x,*a,**k:torch.ones_like(x) if name=='sigmoid' else torch.zeros_like(x))
    samples=[]
    def snapshot(value,observation,stage):
        assert type(value) is torch.Tensor and str(value.device)=='cpu'
        samples.append((stage,list(value.shape)))
        row=identity(stage,node);row['shape']=list(value.shape);return row
    count=[0]
    def launch_history():count[0]+=1;return history(node,3 if count[0]==1 else 9)
    record={};observer=p.PoolerObserver(item,snapshot,record,launch_history)
    with torch.device('cpu'):
        with p.PublicDeviceScope(proxy,observer.e):
            sys.setprofile(observer.observe);sys.settrace(observer.trace)
            try:
                if bad_math:
                    with pytest.raises(AssertionError):item.obj()
                    observer.e['original_call_failed']=True
                else:item.obj()
            finally:sys.settrace(None);sys.setprofile(None)
    if bad_math:
        with pytest.raises(RuntimeError):observer.complete()
    else:
        observer.complete();assert count[0]==2 and len(samples)==4
        assert observer.e['device_context']['restored'] and observer.e['observed_assertion_lines']==observer.assertions
        assert observer.e['graph']['input']['shape']==p.SPECS[node]['shape']

@pytest.mark.parametrize('bad',['fallback','report','skip','nonzero','forced','missing_witness'])
def test_report_and_exit_checks(bad):
    node=p.NODES[0];test=dict(collected=[node],collection_errors=[],pooler_node_evidence=evidence(node),
        reports=[dict(nodeid=node,when=k,outcome='passed') for k in ('setup','call','teardown')],
        exit_code=0,npu_assertion_evidence_complete=True,**{k:0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally')})
    receipt=dict(test_process_exit_code=0,timed_out=False);outer=dict(process_exit_code=0,normal_exit=True,timed_out=False,forced_signals=[])
    assert p.node_status(test,receipt,outer,node)=='PASS'
    if bad=='fallback':test['fallback_finally']=1
    elif bad=='report':test['reports'].pop()
    elif bad=='skip':test['reports'][1]['outcome']='skipped'
    elif bad=='nonzero':receipt['test_process_exit_code']=1
    elif bad=='forced':outer['forced_signals']=['SIGTERM']
    elif bad=='missing_witness':test['pooler_node_evidence'].pop('witness')
    assert p.node_status(test,receipt,outer,node)!='PASS'

def test_original_guards_and_prior_workflows_unchanged():
    import subprocess
    old=ast.parse(subprocess.check_output(['git','--no-optional-locks','-C',str(ROOT),'show','61476d1e13c12d7506f0a09545eab6793892d937:tools/run_upstream_tests.py'],text=True))
    new=ast.parse((ROOT/'tools/run_upstream_tests.py').read_text())
    functions=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)}
    a,b=functions(old),functions(new)
    assert set(a)==set(b)
    for name in a.keys()-{'execute','main'}:assert a[name]==b[name],name
    assert 'torch.device' not in (ROOT/'tools/run_upstream_tests.py').read_text().split('class Evidence:')[0]

@pytest.mark.parametrize('node',p.NODES)
@pytest.mark.parametrize('fails',[False,True])
def test_actual_runner_hook_scopes_only_call_and_restores_before_cleanup(context_sources,monkeypatch,node,fails):
    torch,ns=original_cpu_sources();tm,fm,proxy,backend,sets=context_sources
    mod=ModuleType('vllm.model_executor.layers.pooler.activations');mod.__dict__.update(ns);mod.__file__=str(p.IMPLEMENTATION)
    monkeypatch.setitem(sys.modules,'vllm.model_executor.layers.pooler.activations',mod)
    original_modules=p.public_context_modules
    monkeypatch.setattr(p,'public_context_modules',lambda target:original_modules(proxy))
    cls,fn=node.split('::')[1:];item=SimpleNamespace(nodeid=node,obj=getattr(ns[cls](),fn))
    if fails:
        if p.SPECS[node]['semantic']=='relu':monkeypatch.setattr(ns['nn'].ReLU,'forward',lambda self,x:torch.zeros_like(x))
        else:
            name={'sigmoid':'sigmoid','softmax':'softmax','normalize':'normalize'}[p.SPECS[node]['semantic']]
            monkeypatch.setattr(ns['F'],name,lambda x,*a,**k:torch.ones_like(x) if name=='sigmoid' else torch.zeros_like(x))
    counter=[0];cleanups=[];record={'npu_identity':{'sdk_mapping':identity('graph',node)['sdk_mapping']}}
    def history():counter[0]+=1;return globals()['history'](node,3 if counter[0]==1 else 9)
    def snapshot(value,jt,mapping,stage,observation):
        assert type(value) is torch.Tensor and str(value.device)=='cpu'
        return identity(stage,node)
    def cleanup(flag):
        assert tm.active_device_context() is None
        cleanups.append(flag)
    tree=ast.parse((ROOT/'tools/run_upstream_tests.py').read_text())
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    cls_ast=next(n for n in ast.walk(execute) if isinstance(n,ast.ClassDef) and n.name=='Evidence')
    env=dict(pytest=pytest,sys=sys,device='npu',torch=proxy,jt=SimpleNamespace(sync_all=cleanup),record=record,
        POOLER_NODES=p.NODES,PoolerObserver=p.PoolerObserver,PublicDeviceScope=p.PublicDeviceScope,
        npu_sampler_tensor_identity=snapshot,npu_sampler_launch_history=lambda jt:history())
    exec(compile(ast.Module(body=[cls_ast],type_ignores=[]),str(ROOT/'tools/run_upstream_tests.py'),'exec'),env)
    assert tm.active_device_context() is None  # Setup boundary.
    gen=env['Evidence']().pytest_runtest_call(item)
    assert next(gen) is None and str(tm.active_device_context())=='cuda:0'
    outcome=SimpleNamespace(excinfo=None)
    try:
        with torch.device('cpu'):
            if fails:
                try:item.obj()
                except AssertionError:outcome.excinfo=sys.exc_info()
                assert outcome.excinfo is not None
            else:item.obj()
    finally:
        try:gen.send(outcome)
        except StopIteration:pass
    assert tm.active_device_context() is None and cleanups==[True]
    assert record['pooler_node_evidence']['device_context']['restored']
    if not fails:p.validate_evidence(record['pooler_node_evidence'],node)
    else:
        with pytest.raises(RuntimeError):p.validate_evidence(record['pooler_node_evidence'],node)

# Updated batch continuation and fatal-stop integration tests live in
# test_pooler_coverage_cpu.py; the r35 first-non-PASS contract is archived outside Git.

@pytest.mark.parametrize('fault',['old_runner','wrong_sha','wrong_module','wrong_commit','wrong_order','extra_node'])
def test_binding_rejects_identity_before_device(tmp_path,monkeypatch,fault):
    import pooler_packet_binding as binding
    source=dict(executor='reviewed',executor_worktree=str(ROOT))
    config=dict(executor_commit='reviewed',runner=str(ROOT/'tools/run_upstream_tests.py'),python_executable='/python',
        executor_binding={'commit':'reviewed'},nodes=[dict(node=n,evidence=str(tmp_path/'future-run/nodes'/str(i)/'pooler.json')) for i,n in enumerate(p.NODES)])
    config['commands']=[binding.command(config,i) for i in range(4)]
    if fault=='old_runner':config['commands'][0][2]='/old-r28/tools/run_upstream_tests.py'
    elif fault=='wrong_commit':config['executor_commit']='wrong'
    elif fault=='wrong_order':config['nodes'].reverse()
    elif fault=='extra_node':config['nodes'].append(dict(node='other',evidence='other'))
    else:
        # Exercise the actual-import observation guard, without spawning a
        # device-capable process or trusting a declared module name.
        config.update(controller_cwd='/state',worker_cwd='/upstream')
        config['executor_binding'].update(controller_pythonpath='',worker_pythonpath='/tools',modules={'pinned':'source'})
        o=dict(mode='controller',python_executable='/python',cwd='/state',pythonpath='',modules={'pinned':'wrong' if fault=='wrong_sha' else '/shadow'},function_code_paths=dict(execute=config['runner'],main=config['runner']),snapshot='/upstream',framework_modules=[],device_calls=0,core_loads=0,locks_acquired=0)
        with pytest.raises(RuntimeError):binding.validate_observation(config,o,'controller')
        return
    with pytest.raises(RuntimeError):binding.validate_static(config,source,dict(source=source,files=[]))
