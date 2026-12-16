"""Three fixed official penalty workflows; passive evidence, no replacement math."""
import ast
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import struct
import sys

PREFIX='tests/v1/sample/test_sampler.py::'
NODES=(PREFIX+'test_sampler_presence_penalty[2.0-1-cuda:0]',
       PREFIX+'test_sampler_frequency_penalty[2.0-1-cuda:0]',
       PREFIX+'test_sampler_repetition_penalty[1.9-1-cuda:0]')
KINDS=dict(zip(NODES,('presence','frequency','repetition')))
PARAMS=dict(zip(NODES,({'presence_penalty':2.0,'batch_size':1,'device':'cuda:0'},
                     {'frequency_penalty':2.0,'batch_size':1,'device':'cuda:0'},
                     {'repetition_penalty':1.9,'batch_size':1,'device':'cuda:0'})))
ROOT=Path(__file__).resolve().parents[1]
SITE=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages')
SOURCES={str(ROOT/'upstream/vllm/tests/v1/sample/test_sampler.py'):'ee73dd66f7d2c5f9e69aa9b59fdcc79a4bdf4517d4564f2a36ee21ff6f43f640',
 str(SITE/'vllm/v1/sample/sampler.py'):'f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216',
 str(SITE/'vllm/model_executor/layers/utils.py'):'bc4f5701aad407bdd5a7f02872dfb1e14b75d247199619e218482555451502fe',
 str(SITE/'vllm/v1/sample/ops/penalties.py'):'4debfcf247b3887478d2b9ec98f108756bbed2805462777ef6b56f3bdf4ce682',
 str(SITE/'jittor_vllm/custom_ops.py'):'980ee4f178473c8ef16d110d05a7d80b7b2e9e156a325c6f6ba0c09ffc2fb9ae'}
EXPECTED_SITE=str(SITE/'vllm/model_executor/layers/utils.py')+':88'
INITIAL=struct.unpack('f',struct.pack('f',0.01))[0]

def require(ok,message):
    if not ok:raise RuntimeError('Support batch evidence refused: '+message)

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()

def check_sources():
    for path,d in SOURCES.items():require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==d,'pinned source changed: '+path)
    tree=ast.parse(Path(EXPECTED_SITE.rsplit(':',1)[0]).read_text())
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='apply_penalties')
    require(isinstance(fn.body[-2],ast.AugAssign) and fn.body[-2].lineno==88 and
        ast.unparse(fn.body[-2])=='logits -= presence_penalties.unsqueeze(dim=1) * output_mask',
        'last original penalty mutation provenance')

def validate_identity(x,stage):
    require(x.get('owner')=='jittor.Var' and x.get('tensor_origin',{}).get('contract_matches') is True,'Tensor/getter source')
    require(x.get('stage')==stage and x.get('device')=='npu:0' and x.get('placement_backend')==2 and
        x.get('device_id')==0 and x.get('location') in (('none','device') if stage=='graph' else ('device',)), 'ACL Tensor residency')
    require(x.get('shape')==[1,1024] and x.get('dtype')=='torch.float32','logits shape/dtype')
    m=x.get('sdk_mapping',{})
    require(m.get('backend')=='acl' and m.get('api_device_type')=='cuda' and m.get('physical_device')==3 and
        m.get('user_device')==0 and m.get('runtime_masked') is True and
        x.get('sdk_mapping_scope')=='authenticated_runtime_mapping','physical SDK mapping')

def launches(before,after):
    from sampler_evidence import parse_launch_history
    old=parse_launch_history(before);new=parse_launch_history(after)
    high=max((r['sequence'] for r in old),default=0)
    selected=[r for r in new if r['sequence']>high and r['site']==EXPECTED_SITE and r['operation'] in ('fused_op','ternary')]
    require(bool(selected),'fresh exact penalty-output ACL submit missing')
    return selected

def make_witness(node,before,after,boundary):
    require(node in NODES,'unapproved node')
    w=dict(node=node,before=before,early=after,selected=launches(before,after),boundary=boundary,
        capture_count=1,backend='acl',user=0,physical=3,source_sha256=SOURCES[EXPECTED_SITE.rsplit(':',1)[0]],
        added_tensor_work=False,added_sync=False)
    require(len(canonical(w))<=196608,'bounded witness')
    w['sha256']=hashlib.sha256(canonical(w)).hexdigest()
    return w

def validate_witness(w,node):
    require(type(w) is dict,'missing witness')
    payload={k:v for k,v in w.items() if k!='sha256'}
    require(len(canonical(payload))<=196608 and hashlib.sha256(canonical(payload)).hexdigest()==w.get('sha256'),'overwritten witness')
    require(w.get('node')==node and w.get('capture_count')==1 and w.get('backend')=='acl' and
        w.get('user')==0 and w.get('physical')==3 and w.get('added_tensor_work') is False and
        w.get('added_sync') is False and w.get('source_sha256')==SOURCES[EXPECTED_SITE.rsplit(':',1)[0]],'witness source/device/scope')
    require(w.get('boundary')==dict(name='after_original_cpu_before_assertion_loop',same_input=True,same_output=True), 'original evaluation boundary')
    require(launches(w['before'],w['early'])==w['selected'],'event association')

def validate_values(e):
    kind=KINDS[e['node']];values=e.get('values');out=e.get('output_token_ids');prompt=e.get('prompt_token_ids')
    require(type(values) is list and len(values)==1 and len(values[0])==1024 and
        all(type(v) in (int,float) and math.isfinite(v) for v in values[0]),'finite original readback')
    require(type(out) is list and len(out)==1 and type(prompt) is list and len(prompt)==1,'original token lists')
    require(all(type(v) is int and 0<=v<1024 for v in out[0]+prompt[0]),'token ordinal')
    from collections import Counter
    counts=Counter(out[0]);seen=set(out[0])|set(prompt[0])
    # Original assertions remain authoritative. Additional full-vocabulary rank
    # checks use exact ordering/equality, without introducing an L2 tolerance.
    groups={}
    for i,v in enumerate(values[0]):
        key=(int(i in counts) if kind=='presence' else counts[i]) if kind!='repetition' else int(i in seen)
        groups.setdefault(key,set()).add(v)
    require(0 in groups and len(groups)>1,'nonvacuous penalized/unpenalized coverage')
    require(groups[0]=={INITIAL} and all(len(v)==1 for v in groups.values()),'unpenalized constant or equal-count values changed')
    order=[next(iter(groups[k])) for k in sorted(groups)]
    require(all(a>b for a,b in zip(order,order[1:])),'penalty numerical ordering')

def validate_evidence(e,node):
    require(node in NODES and e.get('node')==node and e.get('parameters')==PARAMS[node],'node/parameter binding')
    require(not e.get('first_error') and not e.get('original_call_failed'),'original call/evidence error')
    require(e.get('calls')==e.get('returns')==e.get('official_returns')==1 and e.get('same_object') is True,'single original in-place call')
    require(e.get('sources')==SOURCES,'source SHA bindings')
    for stage in ('graph','execution'):
        require(set(e.get(stage,{}))=={'input','output'},'missing Tensor evidence')
        for x in e[stage].values():validate_identity(x,stage)
    require(e.get('readback')==dict(device='cpu',location='cpu',placement_backend=0),'original CPU readback')
    validate_witness(e.get('witness'),node);validate_values(e)

def reports_passed(record,node):
    if record.get('collected')!=[node] or record.get('collection_errors'):return False
    r=record.get('reports',[])
    if len(r)!=3 or {x['when'] for x in r}!={'setup','call','teardown'} or any(
        x['nodeid']!=node or x['outcome']!='passed' or x.get('wasxfail') for x in r):return False
    try:validate_evidence(record.get('batch_node_evidence',{}),node)
    except (RuntimeError,TypeError,KeyError):return False
    return True

class PenaltyObserver:
    def __init__(self,item,snapshot,record,history):
        check_sources();self.node=item.nodeid
        require(self.node in NODES and dict(item.callspec.params)==PARAMS[self.node],'exact selected parameters')
        self.snapshot=snapshot;self.history=history;self.code=item.obj.__code__;self.sealed=None
        require(Path(self.code.co_filename).resolve()==ROOT/'upstream/vllm/tests/v1/sample/test_sampler.py','official code source')
        self.method=sys.modules['vllm.v1.sample.sampler'].Sampler.apply_penalties
        require(Path(self.method.__code__.co_filename).resolve()==SITE/'vllm/v1/sample/sampler.py','original method code')
        self.helper=item.obj.__globals__['_create_default_sampling_metadata'].__code__
        fn=next(x for x in ast.parse(Path(self.code.co_filename).read_text()).body if isinstance(x,ast.FunctionDef) and x.name==self.code.co_name)
        cpu_index=next(i for i,x in enumerate(fn.body) if isinstance(x,ast.Assign) and isinstance(x.value,ast.Call) and
            isinstance(x.value.func,ast.Attribute) and x.value.func.attr=='cpu')
        self.edge=fn.body[cpu_index+1].lineno
        self.e=record.setdefault('batch_node_evidence',dict(node=self.node,parameters=PARAMS[self.node],sources=dict(SOURCES),calls=0,returns=0,official_returns=0,graph={},execution={}))

    def capture(self,name,value,stage):
        observation={};row=self.snapshot(value,observation,stage)
        self.e.setdefault('observations',{}).setdefault(stage,{})[name]=observation
        self.e[stage][name]=row;validate_identity(row,stage)

    def observe(self,frame,event,arg):
        try:
            if frame.f_code is self.helper and event=='return':
                self.e['prompt_token_ids']=copy.deepcopy(frame.f_locals['prompt_token_ids'])
            if frame.f_code is self.method.__code__ and event=='call':
                self.e['calls']+=1;require(self.e['calls']==1,'repeat method')
                self.input=frame.f_locals['logits'];self.capture('input',self.input,'graph')
                self.e['output_token_ids']=copy.deepcopy(frame.f_locals['output_token_ids'])
                self.e['before']=self.history()
            if frame.f_code is self.method.__code__ and event=='return':
                self.e['returns']+=1
                if arg is None:return
                self.output=arg;self.e['same_object']=arg is self.input
                require(self.e['same_object'],'in-place object changed');self.capture('output',arg,'graph')
            if frame.f_code is self.code and event=='return':
                self.e['official_returns']+=1;self.readback=frame.f_locals.get('logits')
        except Exception as error:
            self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),phase=event,function=frame.f_code.co_name));raise

    def trace(self,frame,event,arg):
        if frame.f_code is not self.code:return None
        if event=='line' and frame.f_lineno==self.edge and 'batch_idx' not in frame.f_locals:
            try:
                require(self.sealed is None and self.e['returns']==1,'repeat/early capture')
                require(frame.f_locals.get('fake_logits') is self.input,'same original input')
                # The original .cpu() has returned; no Tensor work is added.
                w=make_witness(self.node,self.e['before'],self.history(),dict(name='after_original_cpu_before_assertion_loop',same_input=frame.f_locals.get('fake_logits') is self.input,same_output=self.output is self.input))
                self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
                self.capture('input',self.input,'execution');self.capture('output',self.output,'execution')
            except Exception as error:
                self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),phase='after_original_cpu_before_assertions',function='trace'));raise
        return self.trace

    def complete(self):
        try:
            require(self.sealed is not None and self.sealed==canonical(self.e.get('witness')),'independent witness lost/changed')
            self.e['readback']=dict(device=str(self.readback.device),location=self.readback.location(),placement_backend=self.readback.placement_backend)
            require(self.e['readback']==dict(device='cpu',location='cpu',placement_backend=0),'readback is not already CPU')
            self.e['values']=self.readback.tolist()
            validate_evidence(self.e,self.node)
        except Exception as error:
            self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),phase='after_original_assertions',function='complete'));raise

def node_status(test,receipt,outer,node):
    """No nonzero/skip/missing evidence can be promoted by another node."""
    if not test.get('reports'):return 'BLOCKED'
    if not reports_passed(test,node):return 'FAIL'
    if not (test.get('exit_code')==0 and test.get('npu_assertion_evidence_complete') is True and
        receipt.get('test_process_exit_code')==0 and receipt.get('timed_out') is False and
        outer.get('process_exit_code')==0 and outer.get('normal_exit') is True and
        not outer.get('timed_out') and not outer.get('forced_signals') and
        all(test.get(k)==0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally'))):return 'FAIL'
    return 'PASS'
