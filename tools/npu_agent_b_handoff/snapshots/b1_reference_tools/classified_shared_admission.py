"""Approved classified Host-only shared admission. No ACL import or device changes."""
import json,os,re,subprocess,time
from pathlib import Path

APPROVED_PHYSICAL_PCI={0:'0000:C1:00.0',1:'0000:C2:00.0',4:'0000:01:00.0'}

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
 q=Path('/proc')/str(pid);st=(q/'stat').read_text().rsplit(')',1)[1].split()
 return dict(pid=pid,uid=q.stat().st_uid,start_ticks=int(st[19]),state=st[0],session=int(st[3]),command=(q/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace').strip(),cpu_ticks=int(st[11])+int(st[12]))

def evaluate(snapshot,config,identities,previous,own_identities=None,prelaunch=True):
 assert config['physical_device'] in APPROVED_PHYSICAL_PCI and config['user_device']==0
 assert config['physical_pci']==APPROVED_PHYSICAL_PCI[config['physical_device']]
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

class Guard:
 def __init__(self,config,directory):self.config=config;self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True);self.previous={};self.counter=0
 def check(self,own_identities=None,prelaunch=False):
  self.counter+=1;base=self.directory/('sample-%04d'%self.counter);q=subprocess.run(['/usr/local/bin/npu-smi','info'],capture_output=True,text=True,timeout=15);base.with_suffix('.stdout').write_text(q.stdout);base.with_suffix('.stderr').write_text(q.stderr)
  result=dict(wall_ns=time.time_ns(),management_returncode=q.returncode,prelaunch=prelaunch)
  try:
   assert q.returncode==0,'Management query failed'
   snap=management(q.stdout,self.config['physical_device']);identities={}
   for row in snap['processes']:
    try:identities[row['pid']]=proc(row['pid'])
    except(FileNotFoundError,ProcessLookupError):identities[row['pid']]=None
   result.update(evaluate(snap,self.config,identities,self.previous,own_identities,prelaunch),status='PASS_SHARED_RESOURCE_CHECK',guard_cpu_baseline=self.previous)
  except BaseException as e:
   result.update(status='BLOCKED_SHARED_RESOURCE',error_type=type(e).__name__,error=str(e));base.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');raise SharedResourceConflict(str(e))from e
  base.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');return result
