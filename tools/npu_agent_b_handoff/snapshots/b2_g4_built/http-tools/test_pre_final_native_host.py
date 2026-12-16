"""Incremental Host evidence ordering; no fake Core or product module objects."""
import argparse,ast,copy,hashlib,importlib.util,json,os,sys,tempfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--previous-source',required=True,type=Path);p.add_argument('--actual-failed-final',required=True,type=Path);p.add_argument('--actual-passed-final',required=True,type=Path);p.add_argument('--config',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
assert sys.flags.isolated and sys.dont_write_bytecode
sys.addaudithook(lambda e,v: (_ for _ in ()).throw(RuntimeError('Host Runtime import forbidden')) if e=='import'and v[0].split('.')[0]in('jittor','jittor_core','torch','vllm','acl')else None)
t=Path(__file__).resolve().parent;source=t/'engine_subprocess_site/sitecustomize.py';spec=importlib.util.spec_from_file_location('actual_pre_final_native_hook',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
records=[]
def pos(name,fn):fn();records.append(dict(name=name,status='PASS_EXPECTED_ACCEPT'))
def neg(name,fn):
 try:fn()
 except(AssertionError,KeyError,TypeError,ValueError)as e:records.append(dict(name=name,status='PASS_EXPECTED_REJECT',error=str(e)))
 else:raise AssertionError('negative accepted: '+name)
failed=json.loads(a.actual_failed_final.read_text());passed=json.loads(a.actual_passed_final.read_text());c=json.loads(a.config.read_text())
assert failed['status']=='FAIL_ENGINE_FINAL'and failed['events']['process_exit_code']==1 and 'native'not in failed
pos('actual_prior_exit1_final_missing_native_reproduced_from_saved_evidence',lambda:None)
pos('actual_No_Core_Host_read_returns_false_without_Runtime_import',lambda: (_ for _ in ()).throw(AssertionError())if m.read_loaded_native()!=dict(Core_loaded=False)else None)
with tempfile.TemporaryDirectory(prefix='support11-native-order-Host-only-')as temp:
 output=Path(temp);identity=dict(pid=os.getpid(),scope='ACTUAL_HOST_TEST_PROCESS_NOT_ENGINE');events=dict(failed['events'])
 native=m.persist_native_before_final(output,identity,events);q=output/('engine-spawn-%s.pre-final-native.json'%os.getpid());raw=json.loads(q.read_text())
 assert raw['status']=='ACTUAL_NATIVE_OBSERVATION_ONLY_NOT_FINAL_PASS'and raw['native']==native==dict(Core_loaded=False)
 assert raw['events']==failed['events']and raw['identity']==identity
 pos('actual_Host_No_Core_observation_durable_even_for_original_exit1_events',lambda:None)
 def lifecycle_node(path):
  tree=ast.parse(path.read_text());observe=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='observe_engine_spawn');finish=next(n for n in observe.body if isinstance(n,ast.FunctionDef)and n.name=='finish');body=next(n for n in finish.body if isinstance(n,ast.Try)).body
  node=next(n for n in body if isinstance(n,ast.Assert)and 'registered'in ast.unparse(n.test));return node,body
 old,_=lifecycle_node(a.previous_source/'tools/engine_subprocess_site/sitecustomize.py');new,body=lifecycle_node(source)
 assert ast.dump(old)==ast.dump(new)
 pos('original_lifecycle_assertion_AST_exact_unchanged',lambda:None)
 assert isinstance(body[0],ast.Assign)and isinstance(body[0].value,ast.Call)and body[0].value.func.id=='persist_native_before_final'
 pos('actual_native_read_and_durable_write_precede_state_nativeObserver_and_lifecycle_asserts',lambda:None)
 expr=compile(ast.Expression(new.test),str(source),'eval')
 def check(events):assert eval(expr,{'dict':dict},{'registered':True,'events':events})
 neg('actual_prior_exit1_events_remain_FAIL_after_observation',lambda:check(failed['events']))
 pos('nominal_exit0_lifecycle_accepted_by_same_original_assert',lambda:check(dict(bootstrap_calls=1,bootstrap_returns=1,process_returns=1,process_exit_code=0)))
 assert q.exists()and json.loads(q.read_text())==raw
 pos('later_failed_lifecycle_does_not_remove_or_rewrite_actual_observation',lambda:None)
 # Saved genuine previous Core fields validate the unchanged predicates only;
 # no current Core is loaded and no fake product/Core module is installed.
 actual=passed['native'];assert passed['status']=='PASS_ACTUAL_ENGINE_FINAL'
 pos('saved_actual_Core_native_fields_original_predicates_accept',lambda:m.validate_loaded_native(actual,c))
 for name,key,value in [('wrong_Core_path','core_file','/wrong/Core.so'),('wrong_Core_SHA','core_sha256','0'*64),('wrong_Framework_origin','framework_file','/wrong/jittor/__init__.py'),('nonzero_fallback','fallback_final',1),('source_not_current','source_current',False),('wrong_backend','backend','cpu')]:
  bad=copy.deepcopy(actual);bad[key]=value;neg(name,lambda bad=bad:m.validate_loaded_native(bad,c))
assert not any(n in sys.modules for n in('jittor','jittor_core','torch','vllm','acl'))
result=dict(status='PASS_INCREMENTAL_HOST_PRE_FINAL_NATIVE_ORDER_AND_ORIGINAL_REFUSALS',cases=len(records),records=records,hook=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),actual_old_early_failure=dict(path=str(a.actual_failed_final),sha256=hashlib.sha256(a.actual_failed_final.read_bytes()).hexdigest(),exit_code=1,native_missing=True,original_FAIL_preserved=True),saved_prior_Core_fields_are_Host_predicate_input_only=True,current_actual_loaded_Core_observation='NOT_RUN_RUNTIME_REQUIRED',actual_Host_No_Core_observation=True,Core_loads=0,NPU_calls=0,product_modules_imported=[])
with a.output.open('x')as out:json.dump(result,out,indent=2);out.write('\n')
print(json.dumps(dict(status=result['status'],cases=len(records))))
