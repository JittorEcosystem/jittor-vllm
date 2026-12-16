"""Current V2 lease bridge; no old grant, compiler invocation or Core import."""
import json,os,time
from pathlib import Path
from screening_common import require

def bridge(lease,fd,now):
 require(lease['schema']=='B1_ROUTINE_SHARED_EXISTING_OFD_V1','foreign parent lease')
 require(type(fd)is int and fd>2,'invalid inherited fd')
 remaining=lease['deadline']-now
 require(0<remaining<=1500,'compiler lease must fit finite current 1500s stage')
 return dict(schema='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1',parent=lease['parent'],max_seconds=remaining,deadline=lease['deadline'],lock_path=lease['lock_path'],metadata=lease['metadata'])

def bind_current_lease(env,lease,fd,output):
 require(not any(k.startswith('F2B_')for k in env),'old f2b environment forbidden')
 value=bridge(lease,fd,time.monotonic());output=Path(output);output.mkdir(exist_ok=False)
 env.update(F2B_HOST_LEASE=json.dumps(value),F2B_HOST_LEASE_FD=str(fd),F2B_HOST_RECEIPT_DIR=str(output))
