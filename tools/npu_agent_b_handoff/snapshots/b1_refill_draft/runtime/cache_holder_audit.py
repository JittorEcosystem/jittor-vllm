"""Exact saved-byte audit for the two genuine frozen R12 holder writers."""
import hashlib,json,math
from pathlib import Path
PYTHON_LOCK_SOURCE_SHA='516d262896334538ce14af0323361e868a24bf479540a12167455c6ad189ebf2'
def require(ok,msg):
 if not ok:raise ValueError('CACHE_INTEGRITY: '+msg)
def sha_data(data):return hashlib.sha256(data).hexdigest()
def python_holder(config,raw,imports,row,data):
 expected=Path(config['Core']['path']).parents[2]/'jittor.lock';require(Path(row['path'])==expected,'not exact native cache holder')
 source=Path(config['framework_directory'])/'build/utils/lock.py';require(sha_data(source.read_bytes())==PYTHON_LOCK_SOURCE_SHA,'Python writer source differs')
 require(type(data)is bytes and 0<len(data)<=4096 and len(data)==row['bytes']and sha_data(data)==row['sha256'],'saved/live holder bytes differ')
 who=raw['worker_process']['process'];require(imports['worker_pid']==who['pid'],'worker PID differs');command=raw['worker_process']['command'];require(command==config['worker_command'],'actual worker command differs')
 first=imports['worker_entry_wall_ns'];last=imports['worker_exit_observation_wall_ns'];require(type(first)is int and type(last)is int and 0<=last-first<=(config['worker_seconds']+2)*10**9,'worker time window invalid')
 holder=json.loads(data.decode('utf8'));require(type(holder)is dict and list(holder)==['pid','time','cmd'],'Python holder key/order differs')
 require(type(holder['pid'])is int and holder['pid']==who['pid'],'foreign holder PID')
 require(type(holder['time'])is float and math.isfinite(holder['time'])and first/10**9<=holder['time']<=last/10**9,'Python float outside exact actual worker window')
 expected_cmd=' '.join(command)[:512];require(holder['cmd']==expected_cmd,'Python cmd differs from actual argv without native trailing space')
 # Reconstruct the exact frozen json.dumps + utf8[:4095] + newline expression.
 regenerated=json.dumps(dict(pid=who['pid'],time=holder['time'],cmd=expected_cmd)).encode('utf8')[:4095]+b'\n'
 require(regenerated==data,'Python holder bytes not exact original writer output')
 return dict(writer='PYTHON_LOCK_EXACT_FROZEN_WRITE_HOLDER',holder=holder,source=dict(path=str(source),sha256=PYTHON_LOCK_SOURCE_SHA),exact_native_or_python_bytes=True,raw_hex=data.hex())
def holder(config,raw,imports,row,strict,data=None,*,saved_only=False):
 try:
  result=strict.native_lock_bytes(config,raw,imports,row);require(data is None,'saved Python bytes supplied for a Native writer');result['writer']='NATIVE_CPP_EXACT_SPRINTF';return result
 except strict.CacheIntegrityError as native_error:
  # Source/pid/window/command/data must ALL satisfy the real Python writer;
  # native rejection never itself permits an arbitrary JSON refresh.
  require(not saved_only or data is not None,'offline Python holder is missing exact saved bytes')
  return python_holder(config,raw,imports,row,Path(row['path']).read_bytes()if data is None else data)
def cache_delta(config,raw,imports,before,after,strict,*,saved_python_holder_bytes=None):
 roots=[Path(p)for p in config['cache_roots']];require(len(roots)==2 and all(p.is_absolute()for p in roots),'exact two native private cache roots required')
 require(all(any(Path(p).is_relative_to(root)for root in roots)for p in set(before)|set(after)),'inventory escape')
 missing=sorted(set(before)-set(after));require(not missing,'protected files missing')
 added=[after[p]for p in sorted(set(after)-set(before))];require(len(added)<=512 and sum(x['bytes']for x in added)<=512*1024**2,'finite shim delta exceeded')
 origins=[strict.shim_origin(config,row)for row in added]
 changed=[dict(before=before[p],after=after[p])for p in sorted(before)if before[p]!=after[p]];require(len(changed)<=1,'more than exact holder changed')
 if saved_python_holder_bytes is not None:
  require(type(saved_python_holder_bytes)is dict and set(saved_python_holder_bytes)<={row['after']['path']for row in changed},'saved holder data includes an unknown/unchanged path')
  for row in changed:
   if row['after']['path']in saved_python_holder_bytes:
    data=saved_python_holder_bytes[row['after']['path']];require(type(data)is bytes and len(data)==row['after']['bytes']and sha_data(data)==row['after']['sha256'],'saved holder data differs from exact after snapshot')
 writers=[holder(config,raw,imports,row['after'],strict,None if saved_python_holder_bytes is None else saved_python_holder_bytes.get(row['after']['path']),saved_only=saved_python_holder_bytes is not None)for row in changed]
 return dict(added=origins,changed=changed,missing=missing,native_or_python_holder_refresh=writers,unknown_writer_allowed=False)
