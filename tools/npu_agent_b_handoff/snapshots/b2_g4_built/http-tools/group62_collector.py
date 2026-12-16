"""Own official Jaeger lifecycle, called only after real formal admission."""
import hashlib,json,os,signal,subprocess,time,urllib.request
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2)+'\n')
def identity(pid):
 p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
 return dict(pid=pid,uid=p.stat().st_uid,start=int(s[19]),session=int(s[3]),argv=(p/'cmdline').read_bytes().decode().split('\0')[:-1])
def verify(c):
 b=Path(c['collector_binary']);assert hashlib.sha256(b.read_bytes()).hexdigest()==c['collector_binary_sha256']
 plan=Path(c['collector_plan']);assert hashlib.sha256(plan.read_bytes()).hexdigest()==c['collector_plan_sha256']
 r=read(plan);assert r['binary']==str(b)and r['storage']=='memory'and r['maximum_retained_traces']==1000
 assert c['device_phase_timeout_seconds']+120<=r['bounded_lifecycle']['max_collector_wall_seconds']==10800
 assert all(x['address']=='127.0.0.1'for x in r['required_bindings'])
 assert c['collector_start_timeout_seconds']==30 and c['collector_stop_timeout_seconds']==30
 return r
def require_ports_free(c):
 plan=verify(c);ports={x['port']for x in plan['required_bindings']};busy=[]
 for table in('tcp','tcp6','udp','udp6'):
  for line in (Path('/proc/net')/table).read_text().splitlines()[1:]:
   f=line.split();port=int(f[1].rsplit(':',1)[1],16)
   if port in ports and (table.startswith('udp')or f[3]=='0A'):busy.append(dict(table=table,port=port,uid=int(f[7]),inode=f[9]))
 assert not busy,'Collector ports occupied: '+repr(busy)
 return dict(status='PASS_READ_ONLY_REAL_HOST_COLLECTOR_PORTS_FREE',ports=sorted(ports),listeners=busy)
def local_json(url,timeout=2):
 opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with opener.open(url,timeout=timeout)as r:
  assert r.status==200
  b=r.read(4194305);assert len(b)<=4194304
  return json.loads(b)
def require_live(out):
 ready=read(out/'COLLECTOR_READY.json')
 for key in('owner','collector'):
  expected=ready[key];assert identity(expected['pid'])==expected,'owned official collector identity changed'
 return dict(status='PASS_EXACT_OWN_COLLECTOR_STILL_LIVE',collector=ready['collector'])
def start(c,out):
 plan=verify(c);free=require_ports_free(c);assert not (out/'COLLECTOR_START.json').exists()
 command=plan['bounded_lifecycle']['outer_watchdog_argv'];assert command[:4]==['/usr/bin/timeout','--signal=TERM','--kill-after=30s','10800s']and command[4:]==[c['collector_binary']]
 so=(out/'collector.stdout').open('xb');se=(out/'collector.stderr').open('xb')
 process=subprocess.Popen(command,cwd=out,env=plan['clean_environment'],stdout=so,stderr=se,start_new_session=True)
 so.close();se.close();owner=identity(process.pid);assert owner['uid']==os.getuid()and owner['session']==owner['pid']and owner['argv']==command
 handle=dict(process=process,owner=owner,plan=plan)
 dump(out/'COLLECTOR_START.json',dict(owner=owner,argv=command,binary_sha256=c['collector_binary_sha256'],plan_sha256=c['collector_plan_sha256'],fresh_ports=free))
 try:
  deadline=time.monotonic()+30
  while True:
   assert process.poll()is None,'official collector exited during startup'
   assert identity(process.pid)==owner
   try:
    body=local_json(plan['health_url']);assert body['status']=='Server available';break
   except (OSError,ValueError,KeyError,AssertionError):
    if time.monotonic()>=deadline:raise TimeoutError('Official Jaeger health startup timeout')
    time.sleep(.5)
  children=(Path('/proc')/str(process.pid)/'task'/str(process.pid)/'children').read_text().split();assert len(children)==1
  actual=identity(int(children[0]));assert actual['uid']==owner['uid']and actual['session']==owner['session']and actual['argv']==[c['collector_binary']]
  handle['collector']=actual;dump(out/'COLLECTOR_READY.json',dict(owner=owner,collector=actual,health=body,scope='Readiness only; not Support acceptance'));return handle
 except BaseException:
  stop(c,out,handle);raise
def session_live(session):
 rows=[]
 for item in os.scandir('/proc'):
  if not item.name.isdecimal():continue
  try:
   if item.stat().st_uid!=os.getuid():continue
   data=(Path(item.path)/'stat').read_text().rsplit(')',1)[1].split()
   if int(data[3])==session and data[0]not in('Z','X'):rows.append(identity(int(item.name)))
  except (FileNotFoundError,ProcessLookupError):pass
 return rows
def stop(c,out,h):
 process=h['process'];owner=h['owner'];sent=[]
 if process.poll()is None:
  assert identity(process.pid)==owner
  os.killpg(owner['session'],signal.SIGTERM);sent.append('SIGTERM_EXACT_OWN_SESSION')
  try:process.wait(timeout=30)
  except subprocess.TimeoutExpired:
   assert identity(process.pid)==owner;os.killpg(owner['session'],signal.SIGKILL);sent.append('SIGKILL_EXACT_OWN_SESSION');process.wait(timeout=5)
 collector=h.get('collector');deadline=time.monotonic()+2
 while session_live(owner['session'])and time.monotonic()<deadline:time.sleep(.1)
 remaining=session_live(owner['session']);assert not remaining,'owned collector session still has live processes: '+repr(remaining)
 free=require_ports_free(c)
 receipt=dict(status='PASS_OWN_OFFICIAL_COLLECTOR_STOP_AND_PORT_RELEASE',owner=owner,collector=collector,exit_code=process.returncode,signals=sent,ports=free)
 dump(out/'COLLECTOR_STOP.json',receipt)
 assert not any('SIGKILL'in x for x in sent)and process.returncode in(0,-15,143),'collector did not close naturally within finite TERM grace'
 return receipt
