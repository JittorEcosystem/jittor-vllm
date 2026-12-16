"""Small Host-only running-receipt/complete-warning guards. No device imports."""
import hashlib,json,os,re,stat,time
from pathlib import Path
CPU_FALLBACK_WARNING=re.compile(r'(?:NPU backend[^\n]{0,300}fall\s?back to run on the CPU|operator[^\n]{0,300}fallback to run on the CPU)',re.I)
class AuthorizationStop(RuntimeError):pass

def running_authority(path,expected_sha,now=None):
 p=Path(path)
 if not p.is_file()or p.is_symlink()or p.resolve(strict=True)!=p or p.stat().st_uid!=os.getuid():raise AuthorizationStop('Running Native grant identity/owner changed')
 data=p.read_bytes()
 if hashlib.sha256(data).hexdigest()!=expected_sha:raise AuthorizationStop('Running Native grant SHA changed')
 g=json.loads(data);now=time.time()if now is None else now
 if not g['issued_epoch']<=now<g['expires_epoch']:raise AuthorizationStop('Running Native grant expired/not yet valid')
 return g

def complete_log_audit(stderr,stdout,maximum):
 paths=[Path(stderr),Path(stdout)]
 if type(maximum)is not int or maximum!=16777216:raise RuntimeError('Native log limit not reviewed')
 data=[]
 for p in paths:
  s=p.lstat()
  if p.is_symlink()or not stat.S_ISREG(s.st_mode)or s.st_uid!=os.getuid():raise RuntimeError('Native worker log identity differs')
  with p.open('rb')as f:value=f.read(maximum+1)
  data.append(value)
 if sum(map(len,data))>maximum:raise RuntimeError('Native complete stdout/stderr byte budget exhausted')
 if CPU_FALLBACK_WARNING.search(data[0].decode(errors='replace')):raise RuntimeError('Actual Native NPU-to-CPU fallback warning observed in complete stderr')
 return {'status':'NO_EXPLICIT_CPU_FALLBACK_WARNING_OBSERVED_NOT_ZERO_PROOF','fallback_count':'UNKNOWN','zero_fallback_proven':False,'strict_pair_eligible':False,'files':[{'path':str(p),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}for p,b in zip(paths,data)]}
