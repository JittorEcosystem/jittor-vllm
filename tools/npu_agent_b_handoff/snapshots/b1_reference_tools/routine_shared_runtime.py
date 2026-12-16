"""Glue only for approved classified Guard and existing exact OFD lifecycle."""
import hashlib,importlib.util,json,os,time,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent
APPROVED_PHYSICAL_PCI={0:'0000:C1:00.0',1:'0000:C2:00.0',4:'0000:01:00.0'}
def physical_device(config):
 devices=config['physical_devices']
 assert type(devices)is list and len(devices)==1 and type(devices[0])is int
 physical=devices[0];assert physical in APPROVED_PHYSICAL_PCI,'unapproved physical device'
 assert config['expected_pci_bus']==APPROVED_PHYSICAL_PCI[physical],'physical/PCI binding differs'
 return physical
def device_environment(config):
 physical=physical_device(config);environment=config['environment']
 assert environment['ASCEND_RT_VISIBLE_DEVICES']==str(physical)
 assert environment['JITTOR_VLLM_ACL_PHYSICAL_DEVICES']==str(physical)
 assert environment['B_ALLOCATED_NPU']==str(physical)
 if 'ASCEND_VISIBLE_DEVICES'in environment:assert environment['ASCEND_VISIBLE_DEVICES']==str(physical)
 assert environment['ASCEND_DEVICE_ID']=='0'and environment['JT_HCCL_LOCAL_RANK']=='0'
 return physical
def local(name):
 p=HERE/(name+'.py');s=importlib.util.spec_from_file_location('routine_bound_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def shared_config(config):
 physical=physical_device(config)
 c=config['classified_shared_admission'];assert type(c['physical_device'])is int and c['physical_device']==physical
 assert c['physical_pci']==APPROVED_PHYSICAL_PCI[physical]and type(c['user_device'])is int and c['user_device']==0
 assert c['minimum_free_mib']>=49152 and c['own_reported_memory_watch_mib']<=24576
 assert 0<c['external_cpu_fraction_limit']<=0.1
 return c
def previous_admission(grant,config):
 r=grant['shared_pre_admission'];p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'];v=json.loads(p.read_text())
 assert v['status']=='PASS_SHARED_RESOURCE_CHECK'and v['snapshot']['physical']==shared_config(config)['physical_device']
 assert 0<time.time_ns()-v['wall_ns']<120*10**9,'stale shared resource proof'
 return {int(k):r for k,r in v['guard_cpu_baseline'].items()}
def own_sessions(host,seen,node_output):
 own=dict(seen)
 if node_output is None:return own
 path=Path(node_output)/'pooler.json.launch.json'
 if not path.exists():return own
 r=json.loads(path.read_text());who=r['test_process'];assert who['uid']==os.getuid()and r['session_id']==who['pid']
 try:assert host.identity(who['pid'])==who,'pytest PID reused'
 except(FileNotFoundError,ProcessLookupError):return own
 for p in host.live_session(who['pid']):own[p['pid']]=p
 return own
def guarded_check(guard,maximum,**kwargs):
 assert guard.counter<maximum,'finite shared management budget exhausted'
 return guard.check(**kwargs)
def attach_lease():
 b=json.loads(os.environ['B1_ROUTINE_LIFETIME_LEASE']);fd=int(os.environ['B1_ROUTINE_LIFETIME_FD']);h=local('routine_host_lifecycle');me=h.identity(os.getpid())
 assert me['ppid']==b['parent']['pid']and h.same_process(b['parent'])
 assert b['schema']=='B1_ROUTINE_SHARED_EXISTING_OFD_V1'and 0<b['deadline']-time.monotonic()<=3600
 h.validate_lock(fd,b['lock_path'],b['metadata']);os.set_inheritable(fd,True)
 return fd,h.ParentWatch(b['parent'],shutdown_signal=signal.SIGTERM,deadline=b['deadline'])
def child_lease(environment,fd):
 h=local('routine_host_lifecycle');b=json.loads(environment['B1_ROUTINE_LIFETIME_LEASE']);b['parent']=h.identity(os.getpid());env=dict(environment);env['B1_ROUTINE_LIFETIME_LEASE']=json.dumps(b);return env
