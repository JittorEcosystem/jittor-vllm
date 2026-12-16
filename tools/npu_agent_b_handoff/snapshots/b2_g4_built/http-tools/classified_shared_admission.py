"""Approved classified Host-only shared admission. No ACL import or device changes."""
import json,os,re,subprocess,time
from pathlib import Path

class SharedResourceConflict(RuntimeError):pass

def management(raw,card):
 lines=raw.splitlines();indices=[i for i,l in enumerate(lines)if re.match(r'^\|\s*'+str(card)+r'\s+910B3\s*\|',l)]
 assert len(indices)==1,'Hardware mapping UNKNOWN'
 i=indices[0];assert re.search(r'\|\s*OK\s*\|',lines[i]),'Device health not OK'
 row=lines[i+1];bus=re.search(r'0000:[0-9A-Fa-f:.]+',row);pairs=re.findall(r'(\d+)\s*/\s*(\d+)',row);assert bus and len(pairs)==2
 used,total=map(int,pairs[-1]);assert total==65536 and 0<=used<=total
 util=re.search(r'0000:[0-9A-Fa-f:.]+\s*\|\s*(\d+)',row);assert util
 pids=re.findall(r'^\|\s*'+str(card)+r'\s+0\s*\|\s*(\d+)\s*\|\s*([^|]*)\|\s*(\d+)\s*\|',raw,re.M)
 empty=re.findall(r'No running processes found in NPU\s+'+str(card)+r'\s*\|',raw)
 assert (pids and not empty)or(len(empty)==1 and not pids),'Process table UNKNOWN'
 return dict(physical=card,pci=bus.group(),used_mib=used,total_mib=total,free_mib=total-used,AICore_pct=int(util.group(1)),processes=[dict(pid=int(p),name=n.strip(),memory_mib=int(m))for p,n,m in pids])

def proc(pid):
 q=Path('/proc')/str(pid);before=(q/'stat').read_text().rsplit(')',1)[1].split()
 uid=q.stat().st_uid;raw=(q/'cmdline').read_bytes();argv=[x.decode(errors='replace')for x in raw.split(b'\0')if x];command=raw.replace(b'\0',b' ').decode(errors='replace').strip()
 after=(q/'stat').read_text().rsplit(')',1)[1].split()
 if before[19]!=after[19]:raise ProcessLookupError('PID identity changed during read')
 argv,redacted,truncated=redact_arguments(argv)
 return dict(pid=pid,uid=uid,ppid=int(after[1]),pgid=int(after[2]),start_ticks=int(after[19]),state=after[0],session=int(after[3]),command=' '.join(argv).strip(),argv=argv,command_complete=not(redacted or truncated),command_redacted=redacted,command_truncated=truncated,cpu_ticks=int(after[11])+int(after[12]))

def redact_arguments(argv):
 secret={'token','api-key','password','passwd','secret','access-key','access-token','hf-token','auth-token','authorization','private-key','client-secret'}
 out=[];redacted=False;hide_next=False;truncated=False;remaining=8192
 for value in argv:
  if hide_next:piece='REDACTED';hide_next=False;redacted=True
  else:
   name=value.split('=',1)[0].lstrip('-').lower().replace('_','-')
   sensitive=value.startswith('-')and(name in secret or any(name.endswith('-'+x)for x in secret))
   if sensitive:
    redacted=True
    if '='in value:piece=value.split('=',1)[0]+'=REDACTED'
    else:piece=value;hide_next=True
   else:piece=value
  if len(piece)>2048:piece=piece[:2048]+'[TRUNCATED]';truncated=True
  if len(piece)>remaining:out.append('[ARGV_TRUNCATED]');truncated=True;break
  out.append(piece);remaining-=len(piece)+1
 return out,redacted,truncated

def save_private_result(path,value):
 fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
 with os.fdopen(fd,'w')as stream:
  os.fchmod(stream.fileno(),0o600);json.dump(value,stream,indent=2);stream.write('\n')

def observe_process(pid):
 start=time.time_ns()
 try:
  identity=proc(pid)
  return dict(pid=pid,status='VISIBLE_IDENTITY_ONLY_NOT_AUTHORIZATION',identity=identity,observed_begin_wall_ns=start,observed_end_wall_ns=time.time_ns())
 except OSError as error:
  return dict(pid=pid,status='UNKNOWN',identity=None,error_type=type(error).__name__,error=str(error),observed_begin_wall_ns=start,observed_end_wall_ns=time.time_ns())

def observe_management_processes(raw):
 # Read process identity only, never environment or Runtime. Save even PIDs on
 # other cards before any admission assertion; observation grants no eligibility.
 rows=re.findall(r'^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]*)\|\s*(\d+)\s*\|',raw,re.M)
 observations={}
 for card,chip,pid,name,memory in rows:
  pid=int(pid)
  if pid not in observations:observations[pid]=observe_process(pid)
  observations[pid].setdefault('driver_rows',[]).append(dict(physical=int(card),chip=int(chip),name=name.strip(),memory_mib=int(memory)))
 return observations

def evaluate(snapshot,config,identities,previous,own_identities=None,prelaunch=True):
 assert type(config['physical_device'])is int and config['physical_device']==1 and config['physical_pci']=='0000:C2:00.0'and config['user_device']==0
 assert snapshot['physical']==config['physical_device']and snapshot['pci']==config['physical_pci']
 assert snapshot['free_mib']>=config['minimum_free_mib'],'Insufficient current free HBM'
 own_identities=own_identities or {};extern=[];own=[];now=time.monotonic()
 for row in snapshot['processes']:
  pid=row['pid'];ident=identities.get(pid)
  if pid in own_identities:
   expected=own_identities[pid]
   if ident is not None:assert ident['uid']==expected['uid']and ident['start_ticks']==expected['start_ticks'],'Own PID reused'
   assert expected['uid']==os.getuid(),'Own process UID mismatch';own.append(row);continue
  expect=config['allowed_idle_contexts'].get(str(pid));assert expect is not None,'Unknown or unapproved external device process '+str(pid)
  assert ident is not None,'Driver-listed external PID not visible'
  assert ident['uid']==expect['uid']and ident['start_ticks']==expect['start_ticks'],'External identity changed'
  assert ident.get('command_complete',True),'External command identity incomplete/redacted'
  assert ident['command']==expect['command']and ident['state']in('S','I','R'),'External task no longer idle Ray context'
  assert row['memory_mib']<=expect['maximum_idle_memory_mib'],'External context memory increased'
  prev=previous.get(pid)
  if prev:
   dt=now-prev['observed_monotonic'];dc=(ident['cpu_ticks']-prev['cpu_ticks'])/os.sysconf('SC_CLK_TCK')
   assert dt>0 and dc>=0 and dc/dt<=config['external_cpu_fraction_limit'],'External CPU activity resumed'
  previous[pid]=dict(cpu_ticks=ident['cpu_ticks'],observed_monotonic=now)
  extern.append(dict(**row,identity=ident))
 assert sum(r['memory_mib']for r in own)<=config['own_reported_memory_watch_mib'],'Own memory watch threshold exceeded; not a hard allocator cap'
 if prelaunch or not own:assert snapshot['AICore_pct']==0,'Other compute observed before our context or during admission'
 return dict(snapshot=snapshot,external_idle=extern,own_contexts=own,watch_threshold_is_not_hard_memory_cap=True,utilization_attribution='Global AICore not attributed to external PID while verified own context computes')

def evaluate_recorded_management(raw,config,previous,own_identities,prelaunch,result,persist):
 observations=observe_management_processes(raw)
 result.update(process_identity_observations=observations,observation_grants_no_qualification=True,own_identities_seen=own_identities or {})
 persist(result)  # Actual identity values are saved before every admission assertion.
 assert result.get('management_returncode',0)==0,'Management query failed'
 snap=management(raw,config['physical_device']);result['snapshot']=snap
 identities={pid:row['identity']for pid,row in observations.items()}
 result.update(evaluate(snap,config,identities,previous,own_identities,prelaunch),status='PASS_SHARED_RESOURCE_CHECK',guard_cpu_baseline=previous)
 return result

class Guard:
 def __init__(self,config,directory):self.config=config;self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True);self.previous={};self.counter=0
 def check(self,own_identities=None,prelaunch=False):
  self.counter+=1;base=self.directory/('sample-%04d'%self.counter);q=subprocess.run(['/usr/local/bin/npu-smi','info'],capture_output=True,text=True,timeout=15);base.with_suffix('.stdout').write_text(q.stdout);base.with_suffix('.stderr').write_text(q.stderr)
  result=dict(wall_ns=time.time_ns(),management_returncode=q.returncode,prelaunch=prelaunch)
  try:
   evaluate_recorded_management(q.stdout,self.config,self.previous,own_identities,prelaunch,result,lambda value:save_private_result(base.with_suffix('.json'),value))
  except BaseException as e:
   result.update(status='BLOCKED_SHARED_RESOURCE',error_type=type(e).__name__,error=str(e));save_private_result(base.with_suffix('.json'),result);raise SharedResourceConflict(str(e))from e
  save_private_result(base.with_suffix('.json'),result);return result
