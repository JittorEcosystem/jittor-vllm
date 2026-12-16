#!/usr/bin/env python3
"""Real formal metadata verifier with explicit Runtime imports denied."""
import json,sys
from pathlib import Path
SITE=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b1-f2b-ce3-host-reception-20261205/env311/lib/python3.11/site-packages')
def guard(event,args):
 if event=='import'and args and args[0]in('jittor','jittor_core','jit_utils_core','torch','vllm','acl'):raise RuntimeError('Host precheck refused Runtime import: '+args[0])
sys.addaudithook(guard);sys.path.insert(0,str(SITE));TARGET=Path(__file__).resolve().parents[1]/'site';sys.path.insert(0,str(TARGET))
from jittor_vllm.acl_installation import verify
result=verify()
assert result['Core_imported']is False and result['critical_source_files_checked']==48
from importlib import metadata,machinery
roles={r:metadata.distribution(r)for r in ('jittor','jittor-compat','jittor-vllm','vllm')}
result['actual_distributions']={r:dict(version=d.version,metadata_path=str(d._path),direct_url=d.read_text('direct_url.json'))for r,d in roles.items()}
for name in ('jittor','jittor_vllm','vllm'):
 spec=machinery.PathFinder.find_spec(name,[str(TARGET),str(SITE)]);expected=TARGET if name=='jittor_vllm' else SITE;assert spec and Path(spec.origin).resolve().is_relative_to(expected);result.setdefault('actual_module_sources',{})[name]=spec.origin
assert not {'jittor','jittor_core','jit_utils_core','torch','vllm','acl'}&set(sys.modules)
print(json.dumps(dict(status='PASS_REAL_HOST_INSTALLATION_NO_RUNTIME',Core_imports=0,Runtime_calls=0,actual=result),indent=2))
