"""Final V4-only integration: one real unsigned draft and actual cache module.
Host fixture is not authority, a real original node is never executed here.
"""
from pathlib import Path
import copy,json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
def audit(event,args):
 if event=='import'and args and args[0].split('.')[0]in('jittor','jittor_core','jit_utils_core','torch','vllm','acl'):raise RuntimeError('Host-only final integration refused Runtime import')
sys.addaudithook(audit)
import auto_refill as refill
import parent_controller_adapter as a
root=HERE/'host-final-evidence';root.mkdir(exist_ok=True)
formal=refill.pin(HERE/'PERMISSION_REQUEST.json');scope=copy.deepcopy(refill.read(formal['path']))
scope['schema']='HOST_TEST_NOT_AUTHORITY_FINAL_POLICY_V4';scope['status']='HOST_ONLY_NO_EXECUTION_PERMISSION';scope['qualification_trial']['allowed']=False
ledger=root/'HOST_ONLY_LEDGER.sqlite3';scope['derived_state_paths']['child_directory_prefix']=HERE.name+'-HOST_FINAL-child-'
scope['derived_state_paths']['cumulative_ledger_path']=str(ledger);scope['derived_state_paths']['stage_output']=str(root/'HOST_ONLY_parent_run')
request_path=root/'HOST_ONLY_REQUEST.json';request_path.write_text(json.dumps(scope,indent=2)+'\n');request=refill.pin(request_path)
init=refill.initialize_parent_ledger(ledger,request['sha256'],scope['limits'])
assert init['reservations_added']==0 and init['Core_imports_reserved']==0
base=Path(refill.read(scope['manifest']['path'])['pins'][0]['path'])
reviews=[Path(x['path'])for x in scope['parent_derived_child_policy']['source_review_pins']]
draft=refill.refill_next_child(parent_request=request,reviews=reviews,base_config=base,ledger_path=ledger,output_root=HERE,physical=0,batch_size=1)
assert draft['status']=='UNSIGNED_CHILD_DRAFT_CREATED_NOT_EXECUTABLE'and len(draft['selected_nodes'])==1
assert refill.cumulative_snapshot(ledger,request['sha256'])['counts']['nodes']==0
cfg=refill.read(draft['config']['path']);assert cfg['parent_legacy_entry']==refill.pin(HERE/'runtime/host_check_entry.py')
binding=scope['cache_transition_validator'];policy=scope['cache_transition_policy']
assert policy['sha256']=='6b09e5aea2a15f0f037f3320b12a5c494644239a3437ee939e26ef7eab3f96ee'
assert binding['sha256']=='c4df915a045110e080fd56b453c81d4ee4fbfd41b274c546712a6fca4889c5c5'
m=a.load_exact_cache_validator(binding)
with m.transition_scope(request['sha256'],1):
 assert a.load_exact_cache_validator(binding)is m
 with m.transition_scope(request['sha256'],0):assert len(m._CHAIN.get())==2
 try:
  with m.transition_scope(request['sha256'],1):raise AssertionError('nondecreasing recursion accepted')
 except m.Refused:pass
assert m._CHAIN.get()==()
unsigned=root/'UNAPPROVED_PARENT.json';unsigned.write_text(json.dumps({'schema':'HOST_TEST_NOT_AUTHORITY','execution_authorized':False}))
pb={'parent':a.pin(unsigned),'validator':a.pin(HERE/'parent_controller_adapter.py')}
try:refill.verified_cache_response({'parent_sha256':request['sha256'],'ordinal':0},pb,binding,policy)
except Exception as error:
 actual_error=repr(error);assert'No genuine approved V2 parent supplied'in str(error),actual_error
else:raise AssertionError('unapproved parent was accepted')
assert a.load_exact_cache_validator(binding)is m and m._CHAIN.get()==()
try:a.load_exact_cache_validator(dict(binding,sha256='0'*64))
except Exception as error:wrong_hash_error=repr(error)
else:raise AssertionError('wrong source SHA accepted')
assert not list(HERE.parent.glob(refill.read(formal['path'])['derived_state_paths']['child_directory_prefix']+'*'))
result={'status':'PASS_HOST_ONLY_FINAL_POLICY_V4','formal_request':formal,'Host_only_request':request,'draft':draft,'initialized_ledger':init,'shared_runtime_entry':cfg['parent_legacy_entry'],'Root_policy':policy,'Root_validator':binding,'actual_shared_ContextVar':True,'real_unapproved_parent_rejection':actual_error,'wrong_validator_SHA_rejection':wrong_hash_error,'formal_derived_prefix_empty':True,'runtime_imports':0,'Core_imports':0,'Core_builds':0,'NPU_tests':0,'user_authorizations_created':0,'ROOT_GO_created':False,'production_qualification':'NOT_RUN'}
(root/'FINAL_V4_RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
