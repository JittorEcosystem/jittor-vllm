"""Host grammar/source tests only; no fake Core, device, registry or native PASS."""
import argparse,copy,hashlib,importlib.util,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert sys.flags.isolated and sys.dont_write_bytecode
sys.addaudithook(lambda e,v: (_ for _ in ()).throw(RuntimeError('Host Core/Runtime forbidden')) if e=='import' and v[0].split('.')[0] in ('jittor','jittor_core','torch','vllm','acl') else None)
t=Path(__file__).resolve().parent;spec=importlib.util.spec_from_file_location('actual_range_receiver',t/'jina_native_launch_observation.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);b=m.verify_binding_sources('jina_encoder_original');records=[]
def pos(name,fn):fn();records.append(dict(name=name,status='PASS_EXPECTED_ACCEPT'))
def neg(name,fn):
 try:fn()
 except(AssertionError,KeyError,TypeError,ValueError)as error:records.append(dict(name=name,status='PASS_EXPECTED_REJECT',error=str(error)))
 else:raise AssertionError('negative accepted: '+name)
assert 'step_trace_note_op_built(this)' in Path(b['sources']['native_op_construction']['path']).read_text()
text=Path(b['sources']['step_trace_implementation']['path']).read_text();assert 'built_in_range[op->id] = it->seq' in text and 'built_in_range.find(root->id)' in text
assert 'if (mode & st_memory) record_existing_allocations();' in text
pos('actual_pinned_native_Op_id_range_survives_lazy_until_real_execution',lambda:None)
# Labelled pure grammar fixture; it is never written as a device execution receipt.
program='\n// aclop\nFlashAttentionOpRunner op;\n'+''.join('op.add(in%d, true);\n'%i for i in range(7))+''.join('op.add(out%d, false);\n'%i for i in range(3))+'apply_acl_code_attributes(op, data, "acl_attr.", "FlashAttention");\nop.run();'
e=dict(schema=b['attention_emission_contract'],source=copy.deepcopy(b['sources']['acl_emitter']),frontend_site=b['exact_attention_site'],runner='FlashAttention',input_object_identities=list(range(1,8)),output_object_identities=[8,9,10],cuda_src=program,typed_data={'acl_attr.op.'+'FlashAttention'.encode().hex():1.0},pid=123,window=0,request_ids=['fixture-request'],emitter_frame_identity=456,native_range_id=0)
e['range_label']='B2_ORIGINAL_ATTENTION:123:0:456:'+hashlib.sha256(json.dumps(dict(cuda_src=e['cuda_src'],typed_data=e['typed_data']),sort_keys=True).encode()).hexdigest()
strings=['',e['range_label'],'code',b['exact_attention_site']]
def rec(**kw):
 d={k:0 for k in m.TRACE_FIELDS};d.update(kw);return[d[k]for k in m.TRACE_FIELDS]
span=rec(seq=0,kind=2,batch=-1,name=1,t_start=110,t_alloc=110,t_end=120,device=-1,site=-1,range=-1)
submit=rec(seq=1,kind=0,batch=0,name=2,t_start=200,t_alloc=201,t_end=210,device=0,site=3,range=0,out_bytes=4096)
w=dict(pid=123,ordinal=0,scheduled_request_ids=['fixture-request'],native_start_ns=100,native_completion_ns=250,native_step_trace=dict(layout=m.TRACE_LAYOUT,strings=strings,ops=span+submit))
def require(e,w):
 rows=m.validate_submitted_attention(e,b,w);assert rows,'created metadata lacks actual native CodeOp execution';return rows
pos('labelled_fixture_lazy_execute_after_emit_range_end_accepted_only_with_submit',lambda:require(e,w))
for name,mutate in [('missing_submit_created_only',lambda e,w:w['native_step_trace'].update(ops=span)),('wrong_range',lambda e,w:w['native_step_trace']['ops'].__setitem__(17+13,999)),('wrong_source',lambda e,w:w['native_step_trace']['strings'].__setitem__(3,'/wrong:81')),('cast_line66',lambda e,w:w['native_step_trace']['strings'].__setitem__(3,b['exact_attention_site'].rsplit(':',1)[0]+':66')),('wrong_device',lambda e,w:w['native_step_trace']['ops'].__setitem__(17+7,1)),('old_request',lambda e,w:e.update(request_ids=['old-request'])),('truncated',lambda e,w:w['native_step_trace'].update(layout=m.TRACE_LAYOUT.replace('truncated:0','truncated:1'))),('wrong_program',lambda e,w:e.update(cuda_src='GeluOpRunner op;')),('wrong_typed_operation',lambda e,w:e.update(typed_data={'wrong':1})),('not_executed_code',lambda e,w:w['native_step_trace']['strings'].__setitem__(2,'cast')),('outside_original_model_window',lambda e,w:w.update(native_completion_ns=205)),('duplicate_execution',lambda e,w:w['native_step_trace']['ops'].extend(rec(seq=2,kind=0,batch=0,name=2,t_start=211,t_alloc=212,t_end=213,device=0,site=3,range=0,out_bytes=4096))),('wrong_emitter_source_SHA',lambda e,w:e['source'].update(sha256='0'*64)),('wrong_parent_window',lambda e,w:e.update(window=1))]:
 d,v=copy.deepcopy(e),copy.deepcopy(w);mutate(d,v);neg(name,lambda d=d,v=v:require(d,v))
contract=copy.deepcopy(b['trace_contract']);contract['receiver_max_ops']=1
neg('bounded_record_count_refused',lambda:m.parse_native_trace(w['native_step_trace'],contract))
contract=copy.deepcopy(b['trace_contract']);contract['receiver_max_string_bytes']=1
neg('bounded_string_bytes_refused',lambda:m.parse_native_trace(w['native_step_trace'],contract))
contract=copy.deepcopy(b['trace_contract']);contract['receiver_max_json_bytes']=1
neg('bounded_snapshot_bytes_refused',lambda:m.parse_native_trace(w['native_step_trace'],contract))
assert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm','acl'))
result=dict(status='PASS_HOST_NATIVE_RANGE_CONTRACT_ONLY_NOT_NATIVE_EXECUTION',cases=len(records),records=records,trace_contract=b['trace_contract'],source_quantification='native table cap 2^20 per kind; no native string-table hard byte cap. Receiver refuses >65536 ops/8192 strings/4MiB strings/32MiB snapshot, per natural completed window; clears only at next native step_trace_start when all prior original windows complete. Mode1 ops payload at receiver cap=8912896 bytes excluding native/container overhead. Host fixtures never become device evidence.',actual_Core_export_identity='NOT_RUN_RUNTIME_ONLY',actual_attention_CodeOp_submission='NOT_RUN_ROOT_REAL_WORKFLOW_REQUIRED',added_syncs=0,Core_loads=0,Core_builds=0,NPU_calls=0)
with a.output.open('x')as out:json.dump(result,out,indent=2);out.write('\n')
print(json.dumps(dict(status=result['status'],cases=len(records))))
