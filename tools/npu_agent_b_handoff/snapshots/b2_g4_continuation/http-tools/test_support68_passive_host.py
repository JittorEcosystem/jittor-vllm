"""Pure stdlib contracts. No substitute Runtime/Core, tensor or vLLM module."""
import ast,copy,importlib.util,json,sys,tempfile,hashlib
from pathlib import Path

def denied(event,args):
 if event=='import'and args and args[0].split('.')[0]in ('jittor','jittor_core','torch','vllm','acl'):raise RuntimeError('Host Runtime import refused')
sys.addaudithook(denied)
path=Path(__file__).with_name('support68_step_trace.py');spec=importlib.util.spec_from_file_location('actual_passive_receiver',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
def check(name,fn):fn();checks.append(dict(name=name,status='PASS'))
def rejects(fn):
 try:fn()
 except (AssertionError,KeyError,ValueError):return
 raise AssertionError('negative accepted')
def metadata():return dict(scheduled={'req-original':9},total=9,new_ids=['req-original'],new_computed_tokens={'req-original':0},prompt_lengths={'req-original':9},cached_output_tokens={},cached_computed_tokens={},resumed_ids=[],spec_tokens=False)
def select_prefill():assert m.select_window(metadata(),None,0)==('prefill','req-original')
check('actual_Host_fields_prefill',select_prefill)
dec=metadata();dec.update(scheduled={'req-original':1},total=1,new_ids=[],cached_output_tokens={'req-original':1},cached_computed_tokens={'req-original':9})
def select_decode():assert m.select_window(dec,'req-original',1)==('first_decode','req-original')
check('same_sequence_first_decode',select_decode)
for name,edit in [('spec_tokens',dict(spec_tokens=True)),('mixed_batch',dict(scheduled={'req-original':1,'other':1},total=2)),('decode_context',dict(new_ids=['req-original'])),('decode_multi_token',dict(scheduled={'req-original':2},total=2)),('decode_no_original_output',dict(cached_output_tokens={})),('resumed_decode',dict(resumed_ids=['req-original'])),('bad_total',dict(total=9))]:
 v=copy.deepcopy(dec);v.update(edit);check('reject_'+name,lambda v=v:rejects(lambda:m.select_window(v,'req-original',1)))
def wrong_request():assert m.select_window(dec,'other-sequence',1)is None
check('wrong_request_not_selected',wrong_request)
def zero():
 v=metadata();v.update(scheduled={},total=0);assert m.select_window(v,None,0)is None
check('zero_work_not_selected',zero)
def closed():assert m.select_window(dec,'req-original',2)is None
check('only_two_windows',closed)
fields=m.FIELDS;layout=';'.join(k+':'+','.join(v)for k,v in fields.items())+';memory:t,kind,device,bytes,allocator,allocation,op,var,var_desc,producer,site;truncated:0'
op=dict(zip(fields['ops'],[0,0,1,0,100,110,180,0,0,0,0,64,0,-1,120,20,0]));raw=dict(layout=layout,strings=['','code'],ops=list(op.values()),batches=[1,0,90,95,150,0,190],waits=[140,160,1])
def raw_ok():
 r=m.parse_trace(raw);assert r['op_host_scope_ns_union']==80 and r['op_compile_accumulated_ns_sum']==20 and r['wait_host_scope_ns_union']==20 and not r['truncated'] and r['device_kernel_timing']is False
check('native_grammar_fixture_not_native_PASS',raw_ok)
for name,field,value in [('wrong_layout','layout',layout.replace('t_alloc','wrong')),('truncated_record','ops',raw['ops'][:-1]),('wrong_string_id','strings',[]),('bool_is_not_int','waits',[False,1,1]),('negative_compile','ops',raw['ops'][:-2]+[-1,0]),('backward_wait','waits',[5,4,1]),('duplicate_layout_key','layout',layout+';truncated:0')]:
 v=copy.deepcopy(raw);v[field]=value;check('reject_'+name,lambda v=v:rejects(lambda:m.parse_trace(v)))
def truncation():
 v=copy.deepcopy(raw);v['layout']=layout[:-1]+'1';assert m.parse_trace(v)['completeness']=='UNKNOWN_TRUNCATED'
check('native_truncated_never_complete',truncation)
def union():assert m.union_ns([(1,10),(2,3),(8,12),(20,22)])==13
check('nested_intervals_union_no_double_count',union)
seen={}
def original_host_return():return None
def original_host_exception():raise ValueError('original error preserved')
def host_profile(frame,event,value):
 if event=='return'and frame.f_code in (original_host_return.__code__,original_host_exception.__code__):seen[frame.f_code.co_name]=m.normal_return(frame)
def natural_return_boundaries():
 old=sys.getprofile();sys.setprofile(host_profile)
 try:
  original_host_return()
  try:original_host_exception()
  except ValueError:pass
 finally:sys.setprofile(old)
 assert seen==dict(original_host_return=True,original_host_exception=False)
check('real_Host_return_vs_exception_unwind',natural_return_boundaries)
binding=json.loads(path.with_name('SUPPORT68_MODE1_SOURCE_BINDING.json').read_text());compiled=0
for relative,(_,names)in m.WATCHED.items():
 row=binding['sources'][relative];assert m.sha(row['path'])==row['sha256'];codes=m.source_codes(row['path'],names);assert set(codes)==set(names);compiled+=len(codes)
checks.append(dict(name='compile_exact_original_boundary_sources_without_executing',status='PASS',original_functions=compiled))
source=path.read_text();tree=ast.parse(source)
for n in ast.walk(tree):
 if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute):assert n.func.attr not in ('sync','sync_all','execute_model','sample_tokens','tolist','numpy','item','data_ptr','get_output'),n.func.attr
assert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm','acl'))
assert not any(x in Path('/proc/self/maps').read_text()for x in ('jittor_core','libascendcl','libtorch_npu'))
checks.append(dict(name='passive_source_AST_no_tensor_call_and_actual_Host_absence',status='PASS'))
# Execute only this pure flag predicate from the actual hook AST. No module
# startup, fake registry, or Runtime objects are constructed.
hook_tree=ast.parse(path.with_name('engine_subprocess_site').joinpath('sitecustomize.py').read_text())
node=next(n for n in hook_tree.body if isinstance(n,ast.FunctionDef)and n.name=='require_registry_engine_flags')
ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
flags=ns['require_registry_engine_flags'];keys=('JITTOR_VLLM_ACL_BASIC_ENGINE','JITTOR_VLLM_ACL_GREEDY_ENGINE','JITTOR_VLLM_ACL_POOLING_ENGINE','JITTOR_VLLM_ACL_TENSORIZER')
e68=dict(zip(keys,('1','1','0','1')));e11=dict(zip(keys,('0','1','1','0')))
check('original_68_registry_flags_preserved',lambda:flags(dict(support68_step_trace_profile=m.PROFILE,environment=e68),e68))
check('original_11_registry_flags_preserved',lambda:flags(dict(environment=e11),e11))
check('reject_cross_workflow_registry_flags',lambda:rejects(lambda:flags(dict(support68_step_trace_profile=m.PROFILE,environment=e11),e11)))
check('reject_unknown_registry_profile',lambda:rejects(lambda:flags(dict(support68_step_trace_profile='unknown',environment=e68),e68)))
check('reject_changed_actual_registry_flags',lambda:rejects(lambda:flags(dict(support68_step_trace_profile=m.PROFILE,environment=e68),e11)))
envpath=path.with_name('received_engine_environment.py');envspec=importlib.util.spec_from_file_location('actual_68_host_env',envpath);envhelper=importlib.util.module_from_spec(envspec);envspec.loader.exec_module(envhelper)
original_config=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-support68-http-failure-cleanup-1200-physical2-20261203/RUN_CONFIG.json')
original_env=json.loads(original_config.read_text())['environment']
check('original_68_actual_Host_environment_contract',lambda:envhelper.require_environment(original_env))
for key,value in [('JITTOR_VLLM_ACL_BASIC_ENGINE','0'),('JITTOR_VLLM_ACL_POOLING_ENGINE','1'),('JITTOR_VLLM_ACL_TENSORIZER','0'),('PYTHONDONTWRITEBYTECODE','0')]:
 bad=dict(original_env);bad[key]=value;check('reject_68_environment_'+key,lambda bad=bad:rejects(lambda:envhelper.require_environment(bad)))
output=Path(sys.argv[1]);result=dict(status='PASS_PURE_STDLIB_HOST_CONTRACTS_NOT_NATIVE_TRACE',checks=checks,count=len(checks),source_sha256=m.sha(path),binding_sha256=m.sha(path.with_name('SUPPORT68_MODE1_SOURCE_BINDING.json')),Core_loads=0,NPU_calls=0,actual_native_exports_verified=False,actual_two_windows='NOT_RUN',fixtures='Explicit plain Host metadata/raw arrays only; no fake Core/Runtime/registry/modules')
with output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(dict(status=result['status'],count=len(checks),receipt=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest())))
