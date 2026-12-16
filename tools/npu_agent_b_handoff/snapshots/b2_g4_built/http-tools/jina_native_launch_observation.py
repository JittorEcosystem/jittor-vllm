"""Passive, bounded native launch witnesses for original Jina model requests.

Reads an already-loaded native builtin only. Never loads a Core, adds Tensor work,
queries the device, synchronizes, or changes model/request/initialization behavior.
A missing visible exact-source launch is evidence failure, not inferred success.
"""
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time

MODEL = 'jinaai/jina-embeddings-v3'
PROFILES = {'jina_encoder_original':'JINA_NATIVE_SOURCE_BINDING.json', 'qwen3_pooling_original_http':'QWEN_NATIVE_SOURCE_BINDING.json'}


def parse_history(raw):
    assert type(raw) is str and len(raw) < 65536, 'bounded native launch history'
    assert '[Recent launch candidates] backend=acl device=0 stream=' in raw
    rows = []
    for line in raw.splitlines():
        if not line.startswith('  seq='): continue
        match = re.fullmatch(r'  seq=(\d+) stream=(\d+) op=(\S+) id=(\d+)(?: fused_ids=\[[^\]]*\])? python=(.+)', line)
        assert match is not None, 'unknown frozen native record schema'
        rows.append(dict(sequence=int(match[1]), stream=int(match[2]), operation=match[3], operation_id=int(match[4]), site=match[5]))
    assert len({r['sequence'] for r in rows}) == len(rows), 'duplicate native sequence'
    return rows


def fresh_witness(before, after, site, operations=('fused_op', 'matmul', 'mapped_matmul')):
    initial, final = parse_history(before), parse_history(after)
    high = max((r['sequence'] for r in initial), default=0)
    selected = [r for r in final if r['sequence'] > high and r['site'] == site
                and r['operation'] in operations]
    return dict(before_high_sequence=high, visible_new_exact_source=selected,
                after_visible_sequences=[r['sequence'] for r in final], bounded_visibility_only=True,
                claims_exhaustive_history=False)


def verify_binding_sources(profile):
    assert profile in PROFILES, 'unknown native source profile'
    binding = json.loads(Path(__file__).with_name(PROFILES[profile]).read_text())
    for row in binding['sources'].values():
        assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256'], 'native source identity'
    assert binding['attention_emission_contract'] == 'EXACT_ACL_ATTENTION_CODE_PROGRAM_NATIVE_RANGE_V2'
    assert binding['native_operations'] == ['code'], 'exact ACL attention CodeOp name required; cast/fused-op not admitted'
    assert 'return "code";' in Path(binding['sources']['native_codeop']['path']).read_text()
    return binding


def validate_attention_metadata(emission, binding):
    """Accept only the actual attention CodeOp within its original emission call."""
    assert emission['schema'] == 'EXACT_ACL_ATTENTION_CODE_PROGRAM_NATIVE_RANGE_V2'
    assert emission['source'] == binding['sources']['acl_emitter']
    assert emission['frontend_site'] == binding['exact_attention_site']
    name, count = emission['runner'], len(emission['input_object_identities'])
    assert name in ('FlashAttention', 'PromptFlashAttention')
    output_count = 3 if name == 'FlashAttention' else 1
    assert count == 7 if name == 'FlashAttention' else count in (3, 4)
    expected = '\n// aclop\n' + name + 'OpRunner op;\n'
    expected += ''.join('op.add(in%d, true);\n' % i for i in range(count))
    expected += ''.join('op.add(out%d, false);\n' % i for i in range(output_count))
    expected += 'apply_acl_code_attributes(op, data, "acl_attr.", "' + name + '");\nop.run();'
    assert emission['cuda_src'] == expected, 'exact original attention runner program required'
    data = emission['typed_data']
    assert data and all(type(k) is str and type(v) in (int, float) and math.isfinite(v) for k,v in data.items())
    marker = 'acl_attr.op.' + name.encode().hex()
    assert [k for k in data if k.startswith('acl_attr.op.')] == [marker] and data[marker] == 1.0
    assert len(emission['output_object_identities']) == output_count
    assert all(type(i) is int and i > 0 for i in emission['input_object_identities'] + emission['output_object_identities'])


TRACE_FIELDS = 'seq,kind,batch,name,t_start,t_alloc,t_end,device,fused,shapes,site,out_bytes,stack,range,t_compile,compile_ns,stacks'.split(',')
TRACE_LAYOUT = 'ops:'+','.join(TRACE_FIELDS)+';batches:batch,parent,t_begin,t_planned,t_compiled,t_launched,t_end;waits:t_begin,t_end,batch;memory:t,kind,device,bytes,allocator,allocation,op,var,var_desc,producer,site;truncated:0'


def parse_native_trace(trace, contract):
    assert trace['layout']==TRACE_LAYOUT, 'native trace layout mismatch or truncation'
    raw, strings = trace['ops'], trace['strings']
    assert type(raw) is list and all(type(v) is int for v in raw) and len(raw)%17==0
    assert len(raw)//17<=contract['receiver_max_ops'], 'native op record budget exceeded'
    assert type(strings) is list and len(strings)<=contract['receiver_max_strings'] and all(type(v) is str for v in strings)
    assert sum(len(v.encode())for v in strings)<=contract['receiver_max_string_bytes']
    assert len(json.dumps(trace,separators=(',',':')).encode())<=contract['receiver_max_json_bytes']
    records=[dict(zip(TRACE_FIELDS,raw[i:i+17]))for i in range(0,len(raw),17)]
    assert len({r['seq']for r in records})==len(records), 'duplicate native trace sequence'
    for r in records:
        assert 0<=r['name']<len(strings) and -1<=r['site']<len(strings)
        assert r['t_start']<=r['t_alloc']<=r['t_end'], 'unfinished native trace record'
    return records,strings


def validate_submitted_attention(emission,binding,window):
    validate_attention_metadata(emission,binding)
    assert emission['pid']==window['pid'] and emission['window']==window['ordinal']
    assert emission['request_ids']==window['scheduled_request_ids'], 'old or foreign request metadata'
    label='B2_ORIGINAL_ATTENTION:%d:%d:%d:'%(window['pid'],window['ordinal'],emission['emitter_frame_identity'])
    label+=hashlib.sha256(json.dumps(dict(cuda_src=emission['cuda_src'],typed_data=emission['typed_data']),sort_keys=True).encode()).hexdigest()
    assert emission['range_label']==label
    records,strings=parse_native_trace(window['native_step_trace'],binding['trace_contract'])
    ranges=[r for r in records if r['kind']==2 and r['seq']==emission['native_range_id'] and strings[r['name']]==label]
    assert len(ranges)==1, 'exact original attention emission native range missing'
    span=ranges[0]
    assert window['native_start_ns']<=span['t_start']<=span['t_end']<=window['native_completion_ns']
    selected=[r for r in records if r['kind']==0 and r['range']==span['seq']]
    # The range may finish before lazy execution begins. Only native execution
    # records carrying the original Op construction range constitute submission.
    assert len(selected)<=1, 'ambiguous native operations for one original CodeOp'
    if not selected:return []
    row=selected[0];name=strings[row['name']]
    assert name=='code' or name.startswith('code.'), 'original attention must execute its real CodeOp'
    assert row['device']==0 and row['fused']==0 and row['out_bytes']>0 and row['batch']>=0
    assert row['site']>=0 and strings[row['site']]==binding['exact_attention_site'], 'wrong original attention source'
    assert span['t_start']<=row['t_start']<=row['t_end']<=window['native_completion_ns']
    return [dict(sequence=row['seq'],operation=name,site=strings[row['site']],native_range_id=span['seq'],
                 device=row['device'],out_bytes=row['out_bytes'],t_start=row['t_start'],t_end=row['t_end'])]


def validate_receipt(receipt,expected_pid,minimum_requests):
    profile=receipt['profile'];assert profile in PROFILES
    binding=json.loads(Path(__file__).with_name(PROFILES[profile]).read_text())
    assert receipt['schema']=='POOLING_NATIVE_CODE_RANGE_SUBMISSION_V2'
    assert receipt['exact_attention_site']==binding['exact_attention_site'] and receipt['source_bindings']==binding['sources']
    assert receipt['core_path']==binding['core_identity']['path'] and receipt['core_sha256']==binding['core_identity']['sha256']
    assert receipt['pid']==expected_pid and not receipt['errors'] and not receipt['pending_model_windows']
    assert receipt['source_checks_passed'] is receipt['native_builtin_verified'] is True
    assert receipt['added_syncs']==receipt['added_tensor_operations']==receipt['Core_loads_by_observer']==0
    apis=receipt['native_trace_builtins'];assert set(apis)==set(binding['trace_contract']['api_names'])
    for name,row in apis.items():
        assert row['name']==name and row['inspect_isbuiltin'] is True and row['export_identity_verified'] is True
        assert row['core_path']==receipt['core_path'] and row['core_sha256']==receipt['core_sha256'] and row['object_identity']>0
    complete=receipt['completed_windows'];assert complete and receipt['entered_model_windows']==len(complete)
    request_ids=set()
    for w in complete:
        assert w['pid']==expected_pid and w['request_ids'] and w['encoder_returns'] and w['output_object_identity']
        assert w['completion_edge'] in ('original_execute_model_return_after_original_pooling_cpu_copy','original_async_get_output_return_after_original_event_synchronize')
        derived={}
        for emission in w['attention_emissions']:
            for row in validate_submitted_attention(emission,binding,w):
                assert row['sequence'] not in derived;derived[row['sequence']]=row
        assert derived, 'BLOCKED_EVIDENCE: metadata creation without actual exact native CodeOp execution is insufficient'
        assert w['matched_native_launches']==list(derived.values())
        assert all(r['return_object_identity']and r['operand_object_identities']for r in w['encoder_returns'])
        assert len(w['pooler_output_object_identities'])==len(w['request_ids'])
        request_ids.update(w['finished_request_ids'])
    assert len(request_ids)==minimum_requests, 'incomplete original request ID coverage'
    return dict(actual_request_ids=sorted(request_ids),completed_model_windows=len(complete),
                witnessed_native_submissions=sum(len(w['matched_native_launches'])for w in complete),visibility='exact original CodeOp construction-range/native-execution correlation; not creation metadata')


class NativeLaunchObservation:
    def __init__(self,config):
        self.config=config;self.output=Path(config['output']);self.pid=os.getpid()
        self.active=None;self.windows=[];self.completed=[];self.errors=[];self.pending_emissions={}
        self.trace_open=False;self.native_verified=False;self.native_apis={};self.native_api_objects={};self.core_object=None
        self.profile_name=config.get('native_submission_profile','jina_encoder_original')
        self.binding=verify_binding_sources(self.profile_name)
        self.runner=self.binding['sources']['runner']['path'];self.encoder=self.binding['sources']['encoder']['path'];self.site=self.binding['exact_attention_site']
        self.frontend_function=self.binding.get('frontend_function','encoder_attention');self.operand_names=tuple(self.binding.get('frontend_operands',['query','key','value']))
        assert str(Path(config['installed_product_directory'])/self.binding.get('frontend_relative_source','acl_jina.py'))==self.encoder
        assert self.binding['sources']['encoder']['sha256']==config['product_payload'][self.binding.get('frontend_relative_source','acl_jina.py')]
        assert self.binding['sources']['attention']['sha256']==config['product_payload']['flash_attn.py']

    def persist(self,kind,row):
        with (self.output/('JINA_NATIVE_LAUNCH_%s.%s.jsonl'%(self.pid,kind))).open('a')as f:json.dump(dict(row,observer_pid=self.pid,monotonic_ns=time.monotonic_ns()),f);f.write('\n')

    def api(self,name):
        jt=sys.modules.get('jittor');assert jt is not None and getattr(jt,'core',None)is not None
        core=jt.core;path=Path(core.__file__).resolve()
        assert path==Path(self.config['core_file']).resolve()
        if self.core_object is None:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==self.config['core_sha256'];self.core_object=core
        else:assert core is self.core_object, 'already-loaded Core object changed'
        api=core.__dict__[name];assert inspect.isbuiltin(api) and api.__name__==name
        if name in self.native_api_objects:assert api is self.native_api_objects[name], 'native trace export identity changed'
        else:
            self.native_api_objects[name]=api
            self.native_apis[name]=dict(name=name,module=getattr(api,'__module__',None),qualname=getattr(api,'__qualname__',None),inspect_isbuiltin=True,export_identity_verified=True,object_identity=id(api),core_path=str(path),core_sha256=self.config['core_sha256'])
        self.native_verified=True
        return api

    def start(self):
        if self.trace_open:return
        for name in self.binding['trace_contract']['api_names']:self.api(name)
        assert self.api('step_trace_active')()==0, 'existing foreign trace must not be replaced'
        self.api('step_trace_start')(1);self.trace_open=True

    def snapshot(self):
        trace=dict(layout=self.api('step_trace_layout')(),ops=list(self.api('step_trace_ops')()),strings=list(self.api('step_trace_strings')()))
        parse_native_trace(trace,self.binding['trace_contract'])
        return trace

    def complete(self,window,value,edge):
        request_ids=list(value.req_ids);assert request_ids and set(request_ids).issubset(set(window['request_ids']))
        pooler_output=value.pooler_output;assert type(pooler_output)is list and len(pooler_output)==len(request_ids)
        window['native_completion_ns']=self.api('step_trace_now')()
        window['native_step_trace']=self.snapshot()
        record=dict(pid=self.pid,ordinal=window['ordinal'],request_ids=request_ids,scheduled_request_ids=window['request_ids'],
                    finished_request_ids=[r for r,t in zip(request_ids,pooler_output)if t is not None],pooler_output_object_identities=[id(t)if t is not None else None for t in pooler_output],
                    native_start_ns=window['native_start_ns'],native_completion_ns=window['native_completion_ns'],native_step_trace=window['native_step_trace'],
                    encoder_returns=window['encoder_returns'],output_object_identity=id(value),output_type=type(value).__module__+'.'+type(value).__qualname__,
                    completion_edge=edge,attention_emissions=window['attention_emissions'])
        self.persist('native_completed_before_assertions',record)
        selected={}
        for emission in record['attention_emissions']:
            for row in validate_submitted_attention(emission,self.binding,record):selected[row['sequence']]=row
        record['matched_native_launches']=list(selected.values());self.completed.append(record);window['complete']=True
        self.persist('completed',record)
        if all(w['complete']for w in self.windows):self.api('step_trace_stop')();self.trace_open=False

    def profile(self,frame,event,value):
        if event not in ('call','return'):return
        code=frame.f_code
        try:
            if code.co_filename==self.runner and code.co_name=='execute_model':
                if event=='call':
                    request_ids=list(frame.f_locals['scheduler_output'].num_scheduled_tokens)
                    if not request_ids:return
                    assert all(type(x)is str and x for x in request_ids)
                    self.start();self.active=dict(ordinal=len(self.windows),frame=id(frame),request_ids=request_ids,native_start_ns=self.api('step_trace_now')(),encoder_returns=[],attention_emissions=[],complete=False)
                    self.windows.append(self.active)
                elif self.active is not None and self.active['frame']==id(frame):
                    if value is not None and hasattr(value,'req_ids'):self.complete(self.active,value,'original_execute_model_return_after_original_pooling_cpu_copy')
                    self.active=None
            elif self.active is not None and code.co_filename==self.binding['sources']['acl_emitter']['path']and code.co_name=='acl_emit':
                if event=='call':
                    parent=frame.f_back;lineage=[]
                    for _ in range(32):
                        if parent is None:break
                        lineage.append((parent.f_code.co_filename,parent.f_code.co_name,parent.f_lineno,parent.f_locals));parent=parent.f_back
                    attention=[v for v in lineage if v[0]==self.binding['sources']['acl_attention']['path']and v[1]=='__call__']
                    frontend=[v for v in lineage if v[0]==self.binding['sources']['attention']['path']and v[1]=='flash_attn_varlen_func'and v[2]==81]
                    if not attention or not frontend:return
                    owner=attention[0][3].get('self');name={'FlashAttentionACL':'FlashAttention','PromptFlashAttentionACL':'PromptFlashAttention'}.get(type(owner).__name__)
                    if name is None:return
                    program=frame.f_locals['program'];metadata=dict(cuda_src=program.cuda_src,typed_data=dict(program.data))
                    label='B2_ORIGINAL_ATTENTION:%d:%d:%d:'%(self.pid,self.active['ordinal'],id(frame))+hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
                    range_id=self.api('step_trace_range_begin')(label);assert range_id>=0
                    self.pending_emissions[id(frame)]=dict(schema=self.binding['attention_emission_contract'],source=self.binding['sources']['acl_emitter'],frontend_site=self.site,runner=name,pid=self.pid,window=self.active['ordinal'],request_ids=self.active['request_ids'],input_object_identities=[id(v)for v in frame.f_locals['inputs']],cuda_header=program.cuda_header,emitter_frame_identity=id(frame),actual_runner_object_identity=id(owner),range_label=label,native_range_id=range_id,**metadata)
                elif id(frame)in self.pending_emissions:
                    emission=self.pending_emissions.pop(id(frame));self.api('step_trace_range_end')(emission['native_range_id'])
                    assert type(value)in(list,tuple);emission['output_object_identities']=[id(v)for v in value]
                    validate_attention_metadata(emission,self.binding)
                    self.active['attention_emissions'].append(emission);self.persist('attention_created_not_submitted',emission)
            elif code.co_filename==self.encoder and code.co_name==self.frontend_function and event=='return'and self.active is not None:
                self.active['encoder_returns'].append(dict(source=self.encoder,function=self.frontend_function,source_sha256=self.binding['sources']['encoder']['sha256'],return_object_identity=id(value)if value is not None else None,return_type=type(value).__module__+'.'+type(value).__qualname__,operand_object_identities={key:id(frame.f_locals[key])for key in self.operand_names}))
            elif code.co_filename==self.runner and code.co_name=='get_output'and event=='return':
                if type(frame.f_locals.get('self')).__name__!='AsyncGPUPoolingModelRunnerOutput'or value is None:return
                ids=set(value.req_ids);candidates=[w for w in self.windows if not w['complete']and ids.issubset(set(w['request_ids']))]
                assert len(candidates)==1;self.complete(candidates[0],value,'original_async_get_output_return_after_original_event_synchronize')
        except (KeyboardInterrupt,SystemExit,GeneratorExit):raise
        except Exception as error:
            row=dict(type=type(error).__name__,error=str(error),event=event,source=code.co_filename,line=frame.f_lineno);self.errors.append(row);self.persist('errors',row)

    def finish(self):
        if self.trace_open:self.api('step_trace_stop')();self.trace_open=False
        receipt=dict(schema='POOLING_NATIVE_CODE_RANGE_SUBMISSION_V2',profile=self.profile_name,pid=self.pid,ppid=os.getppid(),core_path=self.config['core_file'],core_sha256=self.config['core_sha256'],source_checks_passed=True,source_bindings=self.binding['sources'],native_builtin_verified=self.native_verified,native_trace_builtins=self.native_apis,trace_contract=self.binding['trace_contract'],entered_model_windows=len(self.windows),pending_model_windows=[w['ordinal']for w in self.windows if not w['complete']],exact_attention_site=self.site,completed_windows=self.completed,errors=self.errors,added_syncs=0,added_tensor_operations=0,Core_loads_by_observer=0,history_visibility='full bounded native step trace; exact original CodeOp range; creation metadata alone is not execution')
        with(self.output/('JINA_NATIVE_SUBMISSION.%s.json'%self.pid)).open('x')as out:json.dump(receipt,out,indent=2)
        return receipt
