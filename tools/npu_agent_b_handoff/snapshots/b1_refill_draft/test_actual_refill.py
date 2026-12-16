"""Bounded new Host integration: real producer, real inventory, real SQL shapes.

The sole SQL ledger below is explicitly HOST_TEST_NOT_AUTHORITY and contains no
actual NPU attempts. No actual user approval, parent, GO or Runtime is produced.
"""
from pathlib import Path
import copy,importlib.util,json,sqlite3,subprocess,sys,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE/'runtime'))
def audit(event,args):
 if event=='import'and args and args[0].split('.')[0]in('jittor','jittor_core','jit_utils_core','torch','vllm','acl'):raise RuntimeError('Host-only refill test refused Runtime import')
sys.addaudithook(audit)
import auto_refill as refill
import parent_controller_adapter as adapter
import continuous_parent as lifecycle
import screening_controller as controller

def main():
 root=HERE/'host-evidence';root.mkdir(exist_ok=False);ledger=root/'HOST_ONLY_LEDGER.sqlite3'
 (root/'HOST_FIXTURE.json').write_text(json.dumps({'schema':'HOST_TEST_NOT_AUTHORITY','actual_user_approval':False,'actual_NPU_attempts':0,'ledger':str(ledger)},indent=2)+'\n')
 production_request=refill.pin(HERE/'PERMISSION_REQUEST.json');scope=copy.deepcopy(refill.read(production_request['path']))
 scope['schema']='HOST_TEST_NOT_AUTHORITY_FINITE_SCREENING_REFILL_V4';scope['status']='HOST_ONLY_NO_EXECUTION_PERMISSION';scope['qualification_trial']['allowed']=False
 scope['derived_state_paths']['child_directory_prefix']=HERE.name+'-HOST_ONLY-child-';scope['derived_state_paths']['cumulative_ledger_path']=str(ledger);scope['derived_state_paths']['stage_output']=str(root/'HOST_ONLY_parent_run')
 host_request=root/'HOST_ONLY_REQUEST.json';host_request.write_text(json.dumps(scope,indent=2)+'\n');request=refill.pin(host_request)
 base=Path(scope['manifest']['path']);base=Path(refill.read(base)['pins'][0]['path'])
 initialized=refill.initialize_parent_ledger(ledger,request['sha256'],scope['limits']);assert initialized['reservations_added']==0 and initialized['Core_imports_reserved']==0
 assert refill.initialize_parent_ledger(ledger,request['sha256'],scope['limits'])['new']is False
 assert refill.cumulative_snapshot(ledger,request['sha256'])['counts']['batches']==0
 reviews=[Path(p['path'])for p in scope['parent_derived_child_policy']['source_review_pins']]
 def next_packet():return refill.refill_next_child(parent_request=request,reviews=reviews,base_config=base,ledger_path=ledger,output_root=HERE,physical=0,batch_size=1)
 produced=[];host_calls=[];terminal_records=[];first_result=next_packet()
 # Before reservation planning is idempotent; no duplicate execution grant.
 again=next_packet();assert again['descriptor']==first_result['descriptor'];assert ledger.exists()and refill.cumulative_snapshot(ledger,request['sha256'])['counts']['batches']==0
 def select():
  result=next_packet()
  if result['status']=='SOURCE_REVIEWED_INVENTORY_EXHAUSTED':return[]
  assert result['status']=='UNSIGNED_CHILD_DRAFT_CREATED_NOT_EXECUTABLE';d=refill.read(result['descriptor']['path']);d['_refill']=result;return[d]
 def claim(d):
  result=d['_refill'];cfg=refill.read(d['config']['path'])
  reservation=adapter.bridge.reserve_accounting_only(ledger,request['sha256'],scope['limits'],ordinal=d['parent_packet_ordinal'],nodes=d['nodes'],candidate=d['candidate'],core_sha=d['Core']['sha256'],physical=d['physical_device'],seconds=cfg['device_seconds'],wait_seconds=cfg['prelaunch_wait']['max_wait_seconds'])
  con=sqlite3.connect(ledger);con.execute('CREATE TABLE IF NOT EXISTS child_launches(ordinal INTEGER PRIMARY KEY,key TEXT UNIQUE,state TEXT,grant TEXT,terminal TEXT)')
  con.execute('INSERT INTO child_launches VALUES(?,?,?,?,NULL)',(d['parent_packet_ordinal'],reservation['child_key'],'RUNNING','HOST_TEST_NOT_AUTHORITY_NO_GRANT'));con.commit();con.close()
  # Original legacy exact-field checker, no forged full production authority.
  grant=adapter.legacy_fields(cfg,d['config']['path']);grant.update(HOST_TEST_NOT_AUTHORITY=True,request_sha256=d['request']['sha256'],not_before=time.time()-1,expires=time.time()+3600,user_authority_evidence={'HOST_TEST_NOT_AUTHORITY':True})
  controller.validate_legacy_authorization_fields(cfg,Path(d['config']['path']),grant)
  try:controller.validate_authorization(cfg,Path(d['config']['path']),grant)
  except RuntimeError as e:assert'Host fixture'in str(e)
  else:raise AssertionError('Host fixture unexpectedly accepted as production authority')
  produced.append(result);return{'reservation':reservation}
 def execute(d,action):
  code=1 if not host_calls else 0
  command=[sys.executable,'-I','-S','-B','-c','import sys;sys.exit(%d)'%code]
  process=subprocess.run(command,capture_output=True,timeout=5);host_calls.append({'command':command,'rc':process.returncode,'node_id':d['nodes'][0],'NOT_OFFICIAL_TEST_EXECUTION':True})
  return {'status':'HOST_ASSERTION_FAIL'if process.returncode else'HOST_PASS','safe_to_continue':True,'NOT_NPU_EVIDENCE':True,'node_id':d['nodes'][0]}
 def terminal(d,action,result):
  con=sqlite3.connect(ledger);con.execute('UPDATE child_launches SET state=?,terminal=?WHERE ordinal=?',('FINISHED',json.dumps(result),d['parent_packet_ordinal']));con.commit();con.close();terminal_records.append(result)
 states=[]
 result=lifecycle.run_lifecycle(select,authorize=lambda:None,claim=claim,execute=execute,terminal=terminal,persist=states.append,stop_requested=lambda:False)
 assert len(produced)==len(host_calls)==4 and len({r['selected_nodes'][0]for r in produced})==4
 assert[call['rc']for call in host_calls]==[1,0,0,0]and result['status']=='QUALIFIED_INBOX_EXHAUSTED'
 # Cumulative state excludes the first failed Host selector and consumes ordinal
 # exactly once. It never records these as official NPU results.
 snap=refill.cumulative_snapshot(ledger,request['sha256']);assert snap['counts']['batches']==4 and snap['counts']['nodes']==4
 negatives=[]
 def refuse(name,fn):
  try:fn()
  except Exception as error:negatives.append({'name':name,'error':repr(error)})
  else:raise AssertionError('must reject '+name)
 cfg=refill.read(produced[0]['config']['path']);node=produced[0]['selected_nodes'][0]
 refuse('duplicate ordinal/physical variant',lambda:adapter.bridge.reserve_accounting_only(ledger,request['sha256'],scope['limits'],ordinal=0,nodes=[node],candidate=cfg['candidate'],core_sha=cfg['Core']['sha256'],physical=1,seconds=600,wait_seconds=120))
 refuse('different parent cannot reset cumulative ledger',lambda:refill.cumulative_snapshot(ledger,'0'*64))
 bad=copy.deepcopy(refill.read(base));bad['candidate']['adapter']='0'*40;badbase=root/'BAD_BASE.json';badbase.write_text(json.dumps(bad))
 refuse('wrong candidate',lambda:refill.refill_next_child(parent_request=request,reviews=reviews,base_config=badbase,ledger_path=ledger,output_root=HERE,physical=0,batch_size=1))
 con=sqlite3.connect(ledger);con.execute('UPDATE child_launches SET state=?WHERE ordinal=3',('RUNNING',));con.commit();con.close()
 refuse('unresolved child blocks refill',next_packet)
 con=sqlite3.connect(ledger);con.execute('UPDATE child_launches SET state=?WHERE ordinal=3',('FINISHED',));con.commit();con.close()
 refuse('no approved parent qualification trial',lambda:adapter.require_production_readiness())
 bad_schema=root/'INCOMPLETE_LEDGER.sqlite3';con=sqlite3.connect(bad_schema);con.execute('CREATE TABLE child_launches(ordinal INTEGER PRIMARY KEY,key TEXT UNIQUE,state TEXT,grant TEXT,terminal TEXT)');con.commit();con.close()
 refuse('preexisting incomplete schema is not an empty parent',lambda:refill.initialize_parent_ledger(bad_schema,request['sha256'],scope['limits']))
 formal=refill.read(production_request['path']);assert not list(HERE.parent.glob(formal['derived_state_paths']['child_directory_prefix']+'*'))
 # Both integration sites must share the actual Root module/ContextVar,
 # while the actual cache validator refuses this explicitly unapproved parent.
 cache_validator=scope['cache_transition_validator'];cache_policy=scope['cache_transition_policy']
 module=adapter.load_exact_cache_validator(cache_validator);token=module._CHAIN.set(('HOST_CONTEXT_ONLY',))
 try:
  same=adapter.load_exact_cache_validator(cache_validator);assert same is module and same._CHAIN.get()==('HOST_CONTEXT_ONLY',)
  unsigned=root/'UNAPPROVED_PARENT.json';unsigned.write_text(json.dumps({'schema':'HOST_TEST_NOT_AUTHORITY','execution_authorized':False}))
  pb={'parent':adapter.pin(unsigned),'validator':adapter.pin(HERE/'parent_controller_adapter.py')}
  refuse('actual Root cache validator rejects unapproved parent',lambda:refill.verified_cache_response({'HOST_TEST_NOT_AUTHORITY':True},pb,cache_validator,cache_policy))
  assert adapter.load_exact_cache_validator(cache_validator)is module and module._CHAIN.get()==('HOST_CONTEXT_ONLY',)
 finally:module._CHAIN.reset(token)
 # Actual original source/fixtures and runtime files remain pinned in every new
 # config, but no original pytest function was executed in this Host harness.
 report={'schema':'REAL_INVENTORY_REAL_PRODUCER_REFILL_HOST_RESULT_V4','status':'PASS_HOST_ONLY','new_checks':9,
  'actual_original_nodes_drafted':4,'functions':1,'actual_producer_calls':4,'same_lifecycle_callback_starts':1,'host_subprocess_rc':[x['rc']for x in host_calls],
  'initialized_actual_run_schema':initialized,'formal_request':production_request,'Host_only_request':request,'formal_derived_prefix_remains_empty':True,'generated':produced,'negatives':negatives,'result':result,'cumulative':snap,'host_calls':host_calls,
  'Native_tests':0,'Jittor_NPU_tests':0,'Core_imports':0,'Core_builds':0,'ROOT_GO_created':False,'formal_ledger_modified':False}
 (root/'ACTUAL_REFILL_RESULT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'drafts':4,'host_rc':[x['rc']for x in host_calls],'negative_checks':len(negatives),'real_NPU_tests':0},indent=2))
if __name__=='__main__':main()
