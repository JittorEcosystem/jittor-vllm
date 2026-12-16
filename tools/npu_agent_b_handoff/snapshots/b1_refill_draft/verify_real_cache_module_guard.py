"""New loader integration only; real Root validator, no Runtime/authority."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
def audit(event,args):
 if event=='import'and args and args[0].split('.')[0]in('jittor','jittor_core','jit_utils_core','torch','vllm','acl'):raise RuntimeError('Host-only cache guard refused Runtime import')
sys.addaudithook(audit)
import parent_controller_adapter as a
import auto_refill as refill
scope=refill.read(HERE/'PERMISSION_REQUEST.json');identity=refill.sha(HERE/'PERMISSION_REQUEST.json');binding=scope['cache_transition_validator'];policy=scope['cache_transition_policy']
m=a.load_exact_cache_validator(binding)
with m.transition_scope(identity,1):
 same=a.load_exact_cache_validator(binding);assert same is m and same._CHAIN.get()==((identity,1),)
 with same.transition_scope(identity,0):assert a.load_exact_cache_validator(binding)._CHAIN.get()==((identity,1),(identity,0))
 try:
  with same.transition_scope(identity,1):raise AssertionError('must refuse nondecreasing chain')
 except m.Refused:pass
assert m._CHAIN.get()==()
unsigned=HERE/'host-evidence/UNAPPROVED_PARENT.json'
pb={'parent':a.pin(unsigned),'validator':a.pin(HERE/'parent_controller_adapter.py')}
try:refill.verified_cache_response({'parent_sha256':identity,'ordinal':0},pb,binding,policy)
except Exception as error:
 actual_error=repr(error);assert'No genuine approved V2 parent supplied'in str(error),actual_error
else:raise AssertionError('actual Root authenticator accepted an unapproved parent')
assert a.load_exact_cache_validator(binding)is m and m._CHAIN.get()==()
bad=dict(binding,sha256='0'*64)
try:a.load_exact_cache_validator(bad)
except Exception as error:wrong_hash_error=repr(error)
else:raise AssertionError('wrong module digest accepted')
result={'status':'PASS_HOST_ONLY','same_actual_module_and_ContextVar':True,'descending_chain_across_loader_calls':True,'same_ordinal_rejected':True,
 'real_Root_parent_authentication_error':actual_error,'wrong_validator_SHA_error':wrong_hash_error,'new_cache_receipt_created':False,'Runtime_imports':0,
 'supersedes_limitation':'Original ACTUAL_REFILL_RESULT cache-negative had an incomplete previous-info fixture and stopped at KeyError before parent authentication; this supplemental actual call reaches the real Root authenticator.'}
(HERE/'host-evidence/ACTUAL_SHARED_MODULE_GUARD_RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
