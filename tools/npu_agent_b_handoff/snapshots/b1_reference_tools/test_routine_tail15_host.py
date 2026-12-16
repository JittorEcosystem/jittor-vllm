"""Read real historical receipt and reject inconsistent runner bindings before any launch."""
import copy,hashlib,json,pathlib,subprocess,sys
T=pathlib.Path(__file__).resolve().parent;BASE=T.parents[2];OLD=BASE/'routine-shared-resume-20261207'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def audit(event,args):
 if event=='import' and str(args[0]).split('.')[0]in {'jittor','jittor_core','torch','vllm','acl','torch_npu'}:raise RuntimeError(('FORBIDDEN_RUNTIME',args[0]))
 if event=='subprocess.Popen':assert args[1]==[sys.executable,'-I','-S','-B',str(pathlib.Path(__file__).resolve()),'--historical'],'only exact readonly historical evaluator allowed'
sys.addaudithook(audit)
if '--historical'in sys.argv:
 sys.path.insert(0,str(OLD/'executor/tools'));import basic_batch
 result=json.loads((OLD/'execution/future-run/RESULT.json').read_text());row=result['nodes'][0];p=pathlib.Path(row['result']);test=json.loads(p.read_text());receipt=json.loads(p.with_name('pooler.json.process.json').read_text());outer=json.loads(p.with_name('pooler-controller.process.json').read_text());stderr=p.with_name('pooler-controller.stderr').read_text();cfg=json.loads((OLD/'RUN_CONFIG.json').read_text())
 assert row['status']=='PASS'and row['assessment']['l1']=='PASS_SINGLE_NODE_ONLY'and all(row['assessment']['acceptance_checks'].values())
 red=basic_batch.continuation_decision(test,receipt,outer,row['node'],cfg,True,stderr);assert {k for k,v in red['critical_checks'].items()if not v}=={'runner'}
 corrected=copy.deepcopy(cfg);corrected['executor_binding']['runner_sha256']=corrected['executor_binding']['modules']['run_upstream_tests']['sha256'];green=basic_batch.continuation_decision(test,receipt,outer,row['node'],corrected,True,stderr);assert green['safe_candidate']and green['reason']=='NODE_PASS'and all(green['critical_checks'].values())
 print(json.dumps(dict(first_actual_L1_PASS_preserved=True,selector=row['node'],seconds=receipt['duration_seconds'],red=red,green=green,original_files=[dict(path=str(p),sha256=sha(p))for p in (OLD/'RUN_CONFIG.json',OLD/'execution/future-run/RESULT.json',p,p.with_name('pooler.json.process.json'),p.with_name('pooler-controller.process.json'),p.with_name('pooler-controller.stderr'))])));raise SystemExit(0)
sys.path.insert(0,str(T));import basic_batch as b,remaining_packet_binding as gate
scope=json.loads((T.parents[1]/'SELECTED_NODES.json').read_text())['nodes'];assert len(scope)==15 and scope==list(b.ROUTINE_FULLHEAD_NODES[1:]);assert b.validate_routine_fullhead_scope(scope);b.check_sources()
rejects=[]
for name,invalid in [('empty',[]),('duplicate',[scope[0],scope[0]]),('reverse',scope[::-1]),('outside',['tests/unknown.py::test_unknown'])]:
 try:b.validate_routine_fullhead_scope(invalid)
 except RuntimeError:rejects.append(name)
 else:raise AssertionError(name+' accepted')
assert b.validate_routine_fullhead_scope([scope[-1]])
cfg=json.loads((OLD/'RUN_CONFIG.json').read_text())
try:gate.validate_runner_identity(cfg)
except RuntimeError:rejects.append('actual_old_stale_runner_hash')
else:raise AssertionError('actual stale runner hash accepted')
cfg['executor_binding']['runner_sha256']=cfg['executor_binding']['modules']['run_upstream_tests']['sha256'];assert gate.validate_runner_identity(cfg)
for name,mutate in [('wrong_standalone_sha',lambda c:c['executor_binding'].update(runner_sha256='0'*64)),('wrong_module_sha',lambda c:c['executor_binding']['modules']['run_upstream_tests'].update(sha256='0'*64)),('wrong_module_path',lambda c:c['executor_binding']['modules']['run_upstream_tests'].update(path='/wrong/runner.py'))]:
 c=copy.deepcopy(cfg);mutate(c)
 try:gate.validate_runner_identity(c)
 except RuntimeError:rejects.append(name)
 else:raise AssertionError(name+' accepted')
r=subprocess.run([sys.executable,'-I','-S','-B',str(pathlib.Path(__file__).resolve()),'--historical'],capture_output=True,text=True,timeout=10);assert r.returncode==0,r.stderr;history=json.loads(r.stdout);assert history['selector']not in scope
print(json.dumps(dict(status='PASS_HOST_TAIL15_SCOPE_AND_ACTUAL_RUNNER_RED_GREEN',tail_nodes=15,negative_cases=rejects,historical_actual_receipt_evaluation=history,Core_loads=0,Core_builds=0,ACL_Runtime_calls=0,lock_calls=0,historical_evidence_modified=False,changed_only='source-exact ordered subset scope plus strict redundant runner-binding consistency gate'),indent=2))
