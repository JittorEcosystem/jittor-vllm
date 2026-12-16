"""Incremental stdlib-only audit. No substitute Core, Runtime or native PASS."""
import ast,copy,hashlib,importlib.util,json,sys
from pathlib import Path
sys.addaudithook(lambda event,args:(_ for _ in ()).throw(RuntimeError('Runtime import denied'))if event=='import'and args and args[0].split('.')[0]in('torch','vllm','jittor','jittor_core','acl')else None)
p=Path(__file__).with_name('support68_step_trace.py');spec=importlib.util.spec_from_file_location('actual_boundary_receiver',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
def check(name,fn):fn();checks.append(dict(name=name,status='PASS'))
def reject(fn):
 try:fn()
 except(AssertionError,KeyError,ValueError):return
 raise AssertionError('invalid record accepted')
layout=';'.join(k+':'+','.join(v)for k,v in m.FIELDS.items())+';memory:'+m.MEMORY_FIELDS+';truncated:0'
raw=dict(layout=layout,strings=['','op','1,2'],ops=[0,0,0,1,100,110,180,0,3,0,-1,64,987654321,-1,120,20,2],batches=[0,-1,90,95,150,0,190],waits=[140,160,0])
def abi_positive():
 r=m.parse_trace(raw);assert r['completeness']=='RAW_NATIVE_NOT_TRUNCATED'and r['op_compile_accumulated_ns_sum']==20 and r['op_compile_wall_union_ns'].startswith('UNKNOWN')
 assert r['actual_ACL_compute']=='NOT_ESTABLISHED_BY_MODE1_HOST_TRACE'
check('actual17col_semantics_large_memory_stack_fused_count_site_minus1',abi_positive)
for name,index,value in [('shapes_sid',9,99),('stacks_sid',16,99),('unknown_kind',1,7),('negative_seq',0,-1),('negative_batch',2,-2),('negative_range',13,-2),('negative_stack',12,-1),('negative_fused',8,-1),('negative_device',7,-2),('int64_overflow',12,1<<63),('bool_not_int64',12,True)]:
 v=copy.deepcopy(raw);v['ops'][index]=value;check('reject_'+name,lambda v=v:reject(lambda:m.parse_trace(v)))
for name,edit in [('memory_ABI',dict(layout=layout.replace(m.MEMORY_FIELDS,'t,kind'))),('unknown_layout_kind',dict(layout=layout+';unknown:x')),('nonempty_sid0',dict(strings=['bad','op','1,2'])),('partial17col',dict(ops=raw['ops'][:-1])),('populated_unimplemented_launch_time',dict(batches=[0,-1,90,95,150,160,190])),('duplicate_batch',dict(batches=raw['batches']*2))]:
 v=copy.deepcopy(raw);v.update(edit);check('reject_'+name,lambda v=v:reject(lambda:m.parse_trace(v)))
def empty_unknown():
 v=copy.deepcopy(raw);v.update(ops=[],batches=[],waits=[]);assert m.parse_trace(v)['completeness']=='UNKNOWN_NO_EXECUTOR_OP_OR_GRAPH'
check('empty_trace_never_actual_compute_or_complete',empty_unknown)
def range_only_unknown():
 v=copy.deepcopy(raw);v['ops'][1]=2;v['ops'][7]=-1;assert m.parse_trace(v)['completeness']=='UNKNOWN_NO_EXECUTOR_OP_OR_GRAPH'
check('range_metadata_only_never_executor_complete',range_only_unknown)
def open_batch_unknown():
 v=copy.deepcopy(raw);v['batches'][-1]=0;assert m.parse_trace(v)['completeness']=='UNKNOWN_OPEN_BATCH'
check('open_batch_remains_incomplete',open_batch_unknown)
def partial_refs():
 v=copy.deepcopy(raw);v['layout']=layout[:-1]+'1';v['ops'][2]=999;v['ops'][13]=999;v['waits'][2]=999;assert m.parse_trace(v)['completeness']=='UNKNOWN_TRUNCATED'
check('truncated_missing_batch_range_links_remain_valid_unknown',partial_refs)
def observer():
 # Plain receiver state only. There is NO Core/module/Runtime object fixture.
 o=m.NaturalStepObservation.__new__(m.NaturalStepObservation);o.disabled=False;o.trace_open=False;o.trace_mutation_depth=0;o.trace_ownership='NOT_STARTED';o.errors=[];o.exports={};o.codes={};o.active=dict(boundary='INCOMPLETE_NO_NATURAL_SAMPLE_RETURN',sample_frame=None,execute_frame=-1);return o

def native_identity_metadata(name,builtin,depth=0,foreign=True):
 # stdlib builtins are explicit identity fixtures, NOT purported native APIs.
 o=observer();o.trace_open=True;o.trace_ownership='OWNED_MODE1';o.trace_mutation_depth=depth;o.exports={name:builtin};cb=o.profile;prior=sys.getprofile();sys.setprofile(cb)
 try:
  result=builtin([1,2,3]);assert result in(3,6)
  assert sys.getprofile()is cb
 finally:sys.setprofile(prior)
 if foreign:
  assert o.disabled and not o.trace_open and o.trace_ownership=='LOST_FOREIGN_NATIVE_MUTATION'
  assert o.active['boundary']=='INCOMPLETE_FOREIGN_NATIVE_MUTATION'and len(o.errors)==1
  # The real receiver stop becomes a no-op once ownership has been lost;
  # no api attribute/Core exists, so any attempted native call would fail.
  o._stop()
 else:assert not o.disabled and o.trace_open and not o.errors
check('actual_stdlib_c_call_external_start_identity_diagnostic_only',lambda:native_identity_metadata('step_trace_start',len))
check('actual_stdlib_c_call_external_stop_identity_diagnostic_only',lambda:native_identity_metadata('step_trace_stop',len))
check('actual_stdlib_c_call_external_clear_identity_diagnostic_only',lambda:native_identity_metadata('step_trace_clear',sum))
check('owned_start_depth_not_misidentified',lambda:native_identity_metadata('step_trace_start',len,depth=1,foreign=False))
check('owned_stop_depth_not_misidentified',lambda:native_identity_metadata('step_trace_stop',len,depth=1,foreign=False))
def wrong_builtin():
 o=observer();o.trace_open=True;o.exports={'step_trace_clear':sum};assert o._foreign_mutation('c_call',len)is False and o.trace_open and not o.errors
check('different_builtin_not_name_or_arbitrary_call_match',wrong_builtin)
sentinel=ValueError('actual original Host exception')
def original_host_failure():raise sentinel
def preserve_exception():
 o=observer();o.codes={(original_host_failure.__code__.co_filename,original_host_failure.__code__.co_qualname):('__main__',original_host_failure.__code__)};cb=o.profile;prior=sys.getprofile();sys.setprofile(cb)
 try:
  try:original_host_failure()
  except ValueError as e:assert e is sentinel
  else:raise AssertionError('original exception swallowed')
  assert sys.getprofile()is cb
 finally:sys.setprofile(prior)
 assert o.disabled and o.active['boundary']=='INCOMPLETE_ORIGINAL_EXCEPTION_UNWIND'and o.errors
check('real_watched_Host_exception_original_object_preserved',preserve_exception)
tree=ast.parse(p.read_text());klass=next(n for n in tree.body if isinstance(n,ast.ClassDef));mut=next(n for n in klass.body if isinstance(n,ast.FunctionDef)and n.name=='_foreign_mutation');assert not any(isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr in('api','_mutate_trace')for n in ast.walk(mut));checks.append(dict(name='foreign_mutation_path_no_native_API_calls_AST',status='PASS'))
assert not any(x in sys.modules for x in('jittor','jittor_core','torch','vllm','acl'));assert not any(x in Path('/proc/self/maps').read_text()for x in('jittor_core','libascendcl','libtorch_npu'))
out=Path(sys.argv[1]);result=dict(status='PASS_INCREMENTAL_ABI_OWNERSHIP_EXCEPTION_HOST_ONLY',checks=checks,count=len(checks),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),binding_sha256=hashlib.sha256(p.with_name('SUPPORT68_MODE1_SOURCE_BINDING.json').read_bytes()).hexdigest(),native_builtin_positive='NOT_RUN',actual_windows='NOT_RUN',old35_tests_repeated=False,Core_loads=0,Core_builds=0,NPU_calls=0,fixtures='Explicit rawHost arrays and real stdlib builtin c_call identities; no fake Core/Runtime/modules/tensors')
with out.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(dict(status=result['status'],count=len(checks),receipt=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest())))
