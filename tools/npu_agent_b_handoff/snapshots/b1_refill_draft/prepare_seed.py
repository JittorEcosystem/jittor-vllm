"""Real Host preparation, no authority/Runtime; do not run frozen output twice."""
from pathlib import Path
import importlib.util,json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
def audit(event,args):
 if event=='import'and args and args[0].split('.')[0]in('jittor','jittor_core','jit_utils_core','torch','vllm','acl'):raise RuntimeError('Host-only seed preparation refused Runtime import')
sys.addaudithook(audit)
import produce_child_drafts as p
ROOT=HERE.parent/'b1-parent-cache-transition-policy-20261215'
binding={'policy':{'path':str(ROOT/'PROPOSED_CACHE_TRANSITION_POLICY_V4.json'),'sha256':'6b09e5aea2a15f0f037f3320b12a5c494644239a3437ee939e26ef7eab3f96ee'},'validator':{'path':str(ROOT/'cache_transition_v2.py'),'sha256':'c4df915a045110e080fd56b453c81d4ee4fbfd41b274c546712a6fca4889c5c5'}}
result=p.prepare(sorted((HERE/'review-inbox').glob('*.json')),p.BASE,HERE,HERE/'runtime',0,parent_cache_binding=binding)
p.write(HERE/'ACTUAL_SEED_PRODUCER_RESULT.json',result)
print(json.dumps(result,indent=2))
