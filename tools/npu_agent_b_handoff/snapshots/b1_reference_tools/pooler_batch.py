"""Four original Pooler nodes: public call-only device scope, passive proof.

No replacement math, Tensor evaluation, synchronization or migration is added.
Native history is read at original entry/return, not started or cleared.
"""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
# Metadata binding only. Runtime config/manifest and the SDK independently
# authenticate this physical mask; logical/user ordinal remains zero.
PHYSICAL_DEVICE=int(os.environ.get('JITTOR_VLLM_ACL_PHYSICAL_DEVICES','0'))
if PHYSICAL_DEVICE not in (0,1,4):
    raise ValueError('Observer physical device outside approved 0/1/4 mapping')
EXPECTED_LOGICAL_DEVICE=0
EXPECTED_PCI_BUS={0:'0000:C1:00.0',1:'0000:C2:00.0',4:'0000:01:00.0'}[PHYSICAL_DEVICE]
SITE = Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages')
OFFICIAL = ROOT/'upstream/vllm/tests/model_executor/layers/test_pooler_activations.py'
IMPLEMENTATION = SITE/'vllm/model_executor/layers/pooler/activations.py'
PREFIX = 'tests/model_executor/layers/test_pooler_activations.py::'
NODES = (
    PREFIX+'TestLambdaPoolerActivation::test_applies_custom_fn',
    PREFIX+'TestPoolerMultiLabelClassify::test_large_negative_maps_near_zero',
    PREFIX+'TestPoolerClassify::test_num_labels_ge_2_uses_softmax',
    PREFIX+'TestPoolerNormalize::test_single_vector',
)
SPECS = dict(zip(NODES, (
    dict(semantic='relu', cls='LambdaPoolerActivation', shape=[1,3], line=158, expression='self.fn(pooled_data)'),
    dict(semantic='sigmoid', cls='PoolerMultiLabelClassify', shape=[1,3], line=115, expression='F.sigmoid(pooled_data)'),
    dict(semantic='softmax', cls='PoolerClassify', shape=[2,4], line=142, expression='F.softmax(pooled_data, dim=-1)'),
    dict(semantic='normalize', cls='PoolerNormalize', shape=[1,64], line=110, expression='F.normalize(pooled_data, p=2, dim=-1)'),
)))
# Prospective exact math-only roles: original tests require values, not an
# independently retained result allocation. Input/probe/copy storage stays strict.
# Historical fourteen FAIL stay immutable; this never proves why storage is absent.
POST_ASSERT_MATH_RESULT_ROLES = {'tests/model_executor/layers/test_pooler_activations.py::TestPoolerNormalize::test_single_vector': ('output',),
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenClassifierPoolerHead::test_platt_scaling_combined': ('output',),
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenClassifierPoolerHead::test_logit_sigma': ('output',),
 'tests/model_executor/layers/test_pooler_activations.py::TestPoolerNormalize::test_output_has_unit_norm': ('output',),
 'tests/model_executor/layers/test_pooler_heads.py::TestEmbeddingPoolerHead::test_activation_uniform_true': ('output',),
 'tests/model_executor/layers/test_pooler_heads.py::TestEmbeddingPoolerHead::test_matryoshka_then_activation': ('output',),
 'tests/model_executor/layers/test_pooler_heads.py::TestClassifierPoolerHead::test_activation_uniform_true': ('output',),
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenEmbeddingPoolerHead::test_activation_true': ('output',),
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenEmbeddingPoolerHead::test_matryoshka_then_activation': ('output',),
 'tests/model_executor/layers/test_pooler_activations.py::TestPoolerNormalize::test_forward_list': ('output0',
                                                                                                    'output1'),
 'tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_computes_mean': ('output',),
 'tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_uniform_values_return_same': ('output',),
 'tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_multiple_sequences': ('output',),
 'tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_upcasts_to_float32': ('output',)}
PARAMS = {n: dict(device_context='cuda:0', shape=s['shape'], dtype='torch.float32') for n,s in SPECS.items()}
for _node,_roles in POST_ASSERT_MATH_RESULT_ROLES.items():
    if _node in PARAMS:PARAMS[_node].update(math_result_roles=list(_roles),allocation_contract='original_math_without_independent_output_allocation')
CONTEXT_MODULES = {
    'jittor.compat.torch.types': dict(path=str(SITE/'jittor/compat/torch/types.py'), sha256='fb290436ae2d3028309215b04bb777e0d0021399e2152e9571f222db63cb24ca'),
    'jittor.compat.torch.frontend': dict(path=str(SITE/'jittor/compat/torch/frontend.py'), sha256='d21fe6cec710d13c7cde0775cd53a6462969ba6d2e2ecd012e3dbdd11bf41e36'),
}
SOURCES = {
    str(OFFICIAL): 'd779cb1988ade221fcdc2b59771e65fc307b11dd349d1385fc2605769b2edb83',
    str(IMPLEMENTATION): '965bb3a9068c326e26a8438981ffa7a6b9bf910eae5ec9420e830135d7510d21',
    **{r['path']:r['sha256'] for r in CONTEXT_MODULES.values()},
}
# Pinned native ACL CodeOp is a compute submission too (r35 actual seq5).
# Exact original operation site, fresh high-water, ownership and all other
# witness gates still apply; an arbitrary code/clone/assertion event cannot pass.
COMPUTE_OPS = ('fused_op', 'unary', 'binary', 'ternary', 'reduce', 'softmax', 'code')
STOP_POLICY = 'CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT'

def require(ok, message):
    if not ok: raise RuntimeError('Pooler evidence refused: '+message)

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()

def check_sources():
    for path,digest in SOURCES.items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'source SHA: '+path)
    tree=ast.parse(IMPLEMENTATION.read_text())
    for spec in SPECS.values():
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==spec['cls'])
        fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward_chunk')
        require(any(isinstance(x,ast.Return) and x.lineno==spec['line'] and ast.unparse(x.value)==spec['expression'] for x in fn.body), 'original math origin AST')

def public_context_modules(torch):
    result={}
    for name,row in CONTEXT_MODULES.items():
        mod=sys.modules.get(name)
        require(mod is not None and str(Path(mod.__file__).resolve())==row['path'],'loaded context module '+name)
        require(hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()==row['sha256'],'context source '+name)
        result[name]=mod
    types=result['jittor.compat.torch.types']; frontend=result['jittor.compat.torch.frontend']
    require(torch.device is types.device,'public device class identity')
    for fn in (types.device.__enter__,types.device.__exit__,types.active_device_context):
        require(inspect.isfunction(fn) and str(Path(fn.__code__.co_filename).resolve())==types.__file__,'public context code source')
    require(inspect.isfunction(frontend.default_device) and str(Path(frontend.default_device.__code__.co_filename).resolve())==frontend.__file__,'recorded default getter source')
    return types,frontend

class PublicDeviceScope:
    """Read source-bound state; enter/exit only the public torch.device API.

    The existing active_device_context/default_device helpers are passive reads,
    not private setters or a substitute allocation. Factory success is proved
    separately from the same original input's real Tensor metadata.
    """
    def __init__(self,torch,evidence):
        self.types,self.frontend=public_context_modules(torch)
        self.context=torch.device('cuda:0'); self.torch=torch; self.restore_default=evidence.get('restore_original_default_device') is True; self.e=evidence.setdefault('device_context',{})
        self.e.update(api='with torch.device("cuda:0")', scope='pytest_runtest_call_only',
            sources=CONTEXT_MODULES, adds_tensor_work=False, adds_sync=False, manual_device_set=False)

    def state(self):
        active=self.types.active_device_context()
        return dict(active=str(active) if active is not None else None,
                    recorded_default=str(self.frontend.default_device()),thread=threading.get_ident())

    def __enter__(self):
        self.e['before']=self.state()
        require(self.e['before']['active'] is None,'unexpected outer factory context')
        self.context.__enter__()
        try:
            self.e['inside']=self.state()
            require(self.e['inside']['active']=='cuda:0' and self.e['inside']['thread']==self.e['before']['thread'],'public context did not enter')
            return self
        except BaseException:
            self.context.__exit__(*sys.exc_info())
            self.e['after']=self.state();self.e['restored']=self.e['after']==self.e['before']
            raise

    def __exit__(self,*exc):
        try:
            result=self.context.__exit__(*exc)
        finally:
            if self.restore_default:
                # Original Sampler tests set their own default. Restore only
                # after all original work, through the same public API.
                setter=self.torch.set_default_device
                source=Path(setter.__code__.co_filename).resolve()
                require(str(source)=='/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/compat/torch/installers/core.py' and hashlib.sha256(source.read_bytes()).hexdigest()=='f04edc41864a767f705be98f6d1462edf5f26b0b3acf437b2d4887c697bf5322','public default restore source')
                changed=self.frontend.default_device()!=self.e['before']['recorded_default']
                if changed:setter(self.e['before']['recorded_default'])
                self.e['public_default_restore']=dict(changed=changed,source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),after_original_test=True,added_tensor_work=False)
            self.e['after']=self.state();self.e['restored']=self.e['after']==self.e['before']
        require(result is False and self.e['restored'],'public context suppressed error or did not restore')
        return False

def validate_identity(t,stage,node):
    require(t.get('stage')==stage and t.get('owner')=='jittor.Var' and t.get('tensor_origin',{}).get('contract_matches') is True,'Tensor/getter owner')
    require(t.get('device')=='npu:0' and t.get('placement_backend')==2 and t.get('device_id')==0,'ACL2/user0 Tensor')
    require(t.get('shape')==SPECS[node]['shape'] and t.get('dtype')=='torch.float32','original Tensor shape/dtype')
    math_result=stage=='execution' and t.get('role') in POST_ASSERT_MATH_RESULT_ROLES.get(node,())
    require(t.get('location') in (('none','device') if stage=='graph' or math_result else ('device',)),'stage-specific residence')
    if math_result:
        require(t.get('allocation_scope')==('DEVICE_STORAGE_OBSERVED' if t['location']=='device' else 'NO_STANDALONE_ALLOCATION_OBSERVED'),'honest math allocation observation')
    m=t.get('sdk_mapping',{})
    require(m.get('backend')=='acl' and m.get('api_device_type')=='cuda' and m.get('user_device')==0 and m.get('logical_device')==EXPECTED_LOGICAL_DEVICE and m.get('physical_device')==PHYSICAL_DEVICE and m.get('runtime_masked') is True and t.get('sdk_mapping_scope')=='authenticated_runtime_mapping','SDK physical device')

def parse_history(raw):
    from sampler_evidence import parse_launch_history
    require(type(raw) is str and len(raw)<65536,'bounded native history')
    for key in ('overwritten','unavailable_threads','unrecorded_origin_captures'):
        match=re.search(r'\b'+key+r'=(\d+)',raw)
        require(match is not None and int(match[1])==0,'history incomplete: '+key)
    return parse_launch_history(raw)

def selected_events(node,before,early):
    old=parse_history(before);new=parse_history(early)
    high=max((r['sequence'] for r in old),default=0)
    expected=str(IMPLEMENTATION)+':'+str(SPECS[node]['line'])
    rows=[r for r in new if r['sequence']>high and r['site']==expected and r['operation'] in COMPUTE_OPS]
    require(bool(rows),'fresh original '+SPECS[node]['semantic']+' ACL submit missing')
    return rows

def make_witness(node,before,early,worker_pid):
    w=dict(node=node,worker_pid=worker_pid,before=before,early=early,
        selected=selected_events(node,before,early),backend='acl',user=0,physical=PHYSICAL_DEVICE,
        source_sha256=SOURCES[str(IMPLEMENTATION)],capture_count=1,
        boundary='original_test_return_after_unchanged_assertions',
        same_original_input=True,same_original_output=True,added_tensor_work=False,added_sync=False)
    require(len(canonical(w))<=196608,'bounded detached witness')
    w['sha256']=hashlib.sha256(canonical(w)).hexdigest()
    return w

def validate_witness(w,node):
    require(type(w) is dict,'missing detached witness')
    payload={k:v for k,v in w.items() if k!='sha256'}
    require(len(canonical(payload))<=196608 and hashlib.sha256(canonical(payload)).hexdigest()==w.get('sha256'),'witness overwritten')
    require(w.get('node')==node and type(w.get('worker_pid')) is int and w['worker_pid']>0 and w.get('backend')=='acl' and w.get('user')==0 and w.get('physical')==PHYSICAL_DEVICE,'witness node/worker/device')
    require(w.get('source_sha256')==SOURCES[str(IMPLEMENTATION)] and w.get('capture_count')==1 and w.get('boundary')=='original_test_return_after_unchanged_assertions','witness source/boundary')
    require(w.get('same_original_input') is True and w.get('same_original_output') is True and w.get('added_tensor_work') is False and w.get('added_sync') is False,'witness references/no added work')
    require(w.get('selected')==selected_events(node,w['before'],w['early']),'event association')

def validate_evidence(e,node):
    require(node in NODES and e.get('node')==node and e.get('parameters')==PARAMS[node],'node/parameters')
    require(e.get('sources')==SOURCES,'source bindings')
    require(not e.get('first_error') and not e.get('original_call_failed') and not e.get('original_exception'),'original call/evidence failure')
    require(e.get('calls')==e.get('returns')==e.get('official_returns')==1,'one original operation/test')
    require(e.get('same_original_locals') is True,'original input/output references')
    require(e.get('assertion_lines')==e.get('observed_assertion_lines') and bool(e.get('assertion_lines')),'all original assertion sites')
    require(e.get('factory_context_observed')=='cuda:0','original factory context')
    for stage in ('graph','execution'):
        require(set(e.get(stage,{}))=={'input','output'},'missing Tensor observations')
        for t in e[stage].values():validate_identity(t,stage,node)
    c=e.get('device_context',{})
    require(c.get('sources')==CONTEXT_MODULES and c.get('scope')=='pytest_runtest_call_only' and c.get('api')=='with torch.device("cuda:0")','public context source/scope')
    require(c.get('before',{}).get('active') is None and c.get('inside',{}).get('active')=='cuda:0' and c['inside']['thread']==c['before']['thread'],'context entry')
    require(c.get('restored') is True and c.get('after')==c['before'],'context restoration')
    require(c.get('adds_tensor_work') is False and c.get('adds_sync') is False and c.get('manual_device_set') is False,'no manufactured allocation')
    validate_witness(e.get('witness'),node)
    require(e.get('worker_pid')==e['witness']['worker_pid'],'same worker witness')

def reports_passed(test,node):
    if test.get('collected')!=[node] or test.get('collection_errors'):return False
    reports=test.get('reports',[])
    if len(reports)!=3 or {r['when'] for r in reports}!={'setup','call','teardown'} or any(r['nodeid']!=node or r['outcome']!='passed' or r.get('wasxfail') for r in reports):return False
    try:validate_evidence(test.get('pooler_node_evidence',{}),node)
    except (RuntimeError,KeyError,TypeError):return False
    return True

def node_status(test,receipt,outer,node):
    if not test.get('reports'):return 'BLOCKED'
    if not reports_passed(test,node):return 'FAIL'
    if not (test.get('exit_code')==0 and test.get('npu_assertion_evidence_complete') is True and receipt.get('test_process_exit_code')==0 and receipt.get('timed_out') is False and outer.get('process_exit_code')==0 and outer.get('normal_exit') is True and not outer.get('timed_out') and not outer.get('forced_signals') and all(test.get(k)==0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally'))):return 'FAIL'
    return 'PASS'

def continuation_decision(test,receipt,outer,node,config,session_clean,stderr):
    """Failure stays failed; decide whether a fresh independent worker is safe.

    This is not L1 acceptance. A controller must also verify unchanged sources,
    Core/stamp, original held lock and a fresh healthy, empty NPU3 snapshot.
    Unknown/native/initialization failures stop; only original assertions and
    the enumerated passive witness gaps are isolated nonfatal outcomes.
    """
    checks={}
    checks['session_clean']=session_clean is True and not outer.get('forced_signals') and not outer.get('session_closeout',{}).get('forced_groups')
    checks['natural_terminal']=receipt.get('test_process_exit_code') in (0,1) and outer.get('process_exit_code') in (0,1) and receipt.get('timed_out') is False and outer.get('timed_out') is False
    checks['private_core']=test.get('core_file')==config['core_file'] and test.get('core_sha256')==config['core_sha256']
    checks['runner']=test.get('runner_sha256')==config['executor_binding']['runner_sha256']
    g=test.get('platform_guard',{})
    checks['platform']=g.get('exact_class_identity') is True and all(g.get('fields',{}).get(k,{}).get('observed')==v and g['fields'][k].get('matches') is True for k,v in dict(device_type='cuda',physical_backend='acl',dist_backend='hccl').items())
    m=test.get('npu_identity',{}).get('sdk_mapping',{})
    checks['sdk']=m.get('backend')=='acl' and m.get('api_device_type')=='cuda' and m.get('runtime_masked') is True and m.get('user_device')==0 and m.get('logical_device')==EXPECTED_LOGICAL_DEVICE and m.get('physical_device')==PHYSICAL_DEVICE
    probe=test.get('probe_tensor',{})
    checks['probe']=probe.get('owner')=='jittor.Var' and probe.get('device')=='npu:0' and probe.get('location')=='device' and probe.get('placement_backend')==2 and probe.get('device_id')==0 and probe.get('tensor_origin',{}).get('contract_matches') is True
    checks['zero_fallback']=test.get('fallback_policy')=='error' and all(test.get(k)==0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally'))
    reports=test.get('reports',[])
    checks['complete_pytest']=test.get('collected')==[node] and not test.get('collection_errors') and len(reports)==3 and {r.get('when') for r in reports}=={'setup','call','teardown'} and all(r.get('nodeid')==node and not r.get('wasxfail') and (r.get('outcome')=='passed' if r.get('when')!='call' else r.get('outcome') in ('passed','failed')) for r in reports)
    e=test.get('pooler_node_evidence',{})
    checks['existing_cleanup_completed']=e.get('cleanup_completed') is True and not e.get('cleanup_error')
    context=e.get('device_context',{})
    checks['context_restored']=context.get('restored') is True and context.get('before')==context.get('after') and context.get('before',{}).get('active') is None
    try:
        require(set(e.get('graph',{}))=={'input','output'},'graph missing')
        for t in e['graph'].values():validate_identity(t,'graph',node)
        checks['graph']=True
    except (RuntimeError,KeyError,TypeError):checks['graph']=False
    # A known assertion is not an excuse to hide a device/runtime error emitted
    # during cleanup. Capture only matching markers, not arbitrary log contents.
    fault=re.findall(r'ACL_ERROR\w*|aclError\w*|rtError\w*|\b(?:EZ9999|EH9999|507035|507051|SIGSEGV|SIGABRT)\b|Segmentation fault|device (?:lost|fault)|aclrtSynchronize\w*[^\n]*(?:fail|error)',stderr,re.IGNORECASE)
    checks['no_native_error_markers']=not fault
    result=dict(safe_candidate=False,critical_checks=checks,native_error_markers=fault,reason='CRITICAL_GUARD_OR_CLEANUP_FAILED')
    if not all(checks.values()):return result
    if node_status(test,receipt,outer,node)=='PASS':
        return dict(result,safe_candidate=True,reason='NODE_PASS')
    if test.get('exit_code')!=1 or receipt.get('test_process_exit_code')!=1 or outer.get('process_exit_code')!=1:
        return dict(result,reason='UNEXPECTED_NONPASS_EXIT')
    original=e.get('original_exception',{})
    if original.get('type')=='AssertionError' and e.get('pytest_call_exception',{}).get('type')=='AssertionError' and original.get('file')==str(OFFICIAL) and original.get('line') in e.get('assertion_lines',[]) and e.get('calls')==e.get('returns')==1 and not e.get('first_error'):
        return dict(result,safe_candidate=True,reason='ISOLATED_ORIGINAL_NUMERICAL_ASSERTION')
    error=e.get('first_error',{})
    message=error.get('message','')
    known=(message=='Pooler evidence refused: fresh original '+SPECS[node]['semantic']+' ACL submit missing' or
        message in ['Pooler evidence refused: history incomplete: '+k for k in ('overwritten','unavailable_threads','unrecorded_origin_captures')])
    if error.get('type')=='RuntimeError' and e.get('pytest_call_exception',{}).get('type')=='RuntimeError' and known and not original and e.get('calls')==e.get('returns')==e.get('official_returns')==1 and e.get('same_original_locals') is True:
        return dict(result,safe_candidate=True,reason='ISOLATED_PASSIVE_ACL_WITNESS_GAP')
    return dict(result,reason='UNKNOWN_OR_NONISOLATED_FAILURE_STOP')

def card4_excerpt(raw):
    lines=raw.splitlines();keep=[]
    for index,line in enumerate(lines):
        if re.match(r'^\|\s*4\s+910B3\s*\|',line):keep.extend(lines[index:index+3])
        elif re.search(r'No running processes found in NPU\s+4\s*\|',line):keep.append(line)
        elif re.match(r'^\|\s*4\s+0\s*\|\s*\d+\s*\|',line):keep.append(line)
    return '\n'.join(keep)+'\n'

def validate_card4_snapshot(snapshot,excerpt,pci):
    raise RuntimeError('Legacy empty-device gate forbidden in classified shared entry; use exact Guard')


class PoolerObserver:
    def __init__(self,item,snapshot,record,history):
        check_sources();self.node=item.nodeid
        require(self.node in NODES and not getattr(getattr(item,'callspec',None),'params',{}),'fixed original unparameterized node')
        self.code=item.obj.__code__;self.snapshot=snapshot;self.history=history;self.sealed=None
        require(str(Path(self.code.co_filename).resolve())==str(OFFICIAL),'original test code file')
        cls_name,method_name=self.node.split('::')[1:]
        require(item.obj.__qualname__==cls_name+'.'+method_name,'original test class/method')
        mod=sys.modules.get('vllm.model_executor.layers.pooler.activations')
        require(mod is not None and str(Path(mod.__file__).resolve())==str(IMPLEMENTATION),'actual Pooler module')
        self.provider=getattr(mod,SPECS[self.node]['cls']);self.method=self.provider.forward_chunk
        require(str(Path(self.method.__code__.co_filename).resolve())==str(IMPLEMENTATION),'actual operation code source')
        tree=ast.parse(OFFICIAL.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==cls_name)
        fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==method_name)
        self.assertions=sorted(x.lineno for x in ast.walk(fn) if isinstance(x,ast.Assert))
        self.types,self.frontend=public_context_modules(sys.modules['torch'])
        self.e=record.setdefault('pooler_node_evidence',dict(node=self.node,parameters=PARAMS[self.node],sources=dict(SOURCES),worker_pid=os.getpid(),calls=0,returns=0,official_returns=0,graph={},execution={},assertion_lines=self.assertions,observed_assertion_lines=[]))

    def capture(self,name,tensor,stage):
        observation={}
        try:
            math_result=stage=='execution' and name in POST_ASSERT_MATH_RESULT_ROLES.get(self.node,())
            row=self.snapshot(tensor,observation,stage,allocation_required=False) if math_result else self.snapshot(tensor,observation,stage)
            row=dict(row,role=name)
            if math_result:row['allocation_scope']='DEVICE_STORAGE_OBSERVED' if row['location']=='device' else 'NO_STANDALONE_ALLOCATION_OBSERVED'
        finally:
            self.e.setdefault('observations',{}).setdefault(stage,{})[name]=observation
        self.e[stage][name]=row;validate_identity(row,stage,self.node)

    def observe(self,frame,event,arg):
        try:
            if frame.f_code is self.method.__code__ and event=='call':
                self.e['calls']+=1;require(self.e['calls']==1,'repeated target operation')
                require(type(frame.f_locals['self']) is self.provider,'exact target Pooler class')
                active=self.types.active_device_context();self.e['factory_context_observed']=str(active) if active is not None else None
                require(self.e['factory_context_observed']=='cuda:0','factory device context absent')
                self.input=frame.f_locals['pooled_data'];self.capture('input',self.input,'graph');self.e['before']=self.history()
            if frame.f_code is self.method.__code__ and event=='return':
                self.e['returns']+=1
                if arg is None:return
                self.output=arg;self.capture('output',arg,'graph')
            if frame.f_code is self.code and event=='return':
                self.e['official_returns']+=1
                if self.e.get('original_exception'):return
                require(self.e['calls']==self.e['returns']==self.e['official_returns']==1,'premature/repeated original return')
                self.e['same_original_locals']=frame.f_locals.get('x') is self.input and frame.f_locals.get('out') is self.output
                require(self.e['same_original_locals'],'original input/output locals differ')
                self.e['early_history']=self.history()  # Preserve the raw report even if association refuses.
                w=make_witness(self.node,self.e['before'],self.e['early_history'],os.getpid())
                self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
                self.capture('input',self.input,'execution');self.capture('output',self.output,'execution')
        except Exception as error:
            self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),event=event,function=frame.f_code.co_name,source=frame.f_code.co_filename,line=frame.f_lineno));raise

    def trace(self,frame,event,arg):
        if frame.f_code is not self.code:return None
        if event=='line' and frame.f_lineno in self.assertions:
            require(frame.f_lineno not in self.e['observed_assertion_lines'],'repeated original assertion')
            self.e['observed_assertion_lines'].append(frame.f_lineno)
        if event=='exception':
            self.e.setdefault('original_exception',dict(type=arg[0].__name__,message=str(arg[1])[:1000],file=frame.f_code.co_filename,line=frame.f_lineno))
        return self.trace

    def complete(self):
        require(self.sealed is not None and self.sealed==canonical(self.e.get('witness')),'independent witness lost or changed')
        validate_evidence(self.e,self.node)
