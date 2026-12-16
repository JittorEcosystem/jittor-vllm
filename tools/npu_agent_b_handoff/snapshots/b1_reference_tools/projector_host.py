"""r27 gated host supervisor; requires a new explicit external ROOT_GO. No framework imports or extra device probes.

Runs the immutable requested controller once after read-only host/source and
host-visible A/B conflict checks. The frozen controller owns device admission.
"""
import datetime, hashlib, importlib.util, json, os, socket, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parents[2]
OUTPUT=HERE/'execution'
MANIFEST=None
REQUEST=None

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(name,value):
 with (OUTPUT/name).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False);f.write('\n')
def who(pid):
 root=Path('/proc')/str(pid); f=(root/'stat').read_text().rsplit(') ',1)[1].split()
 return dict(pid=pid,uid=root.stat().st_uid,start_ticks=int(f[19]),pid_namespace=os.readlink(root/'ns/pid'))
def validate_controller_command(config, request, packet_root):
 """Bind the supervisor to this frozen controller before any child launch."""
 packet_root=Path(packet_root)
 expected=[config['python_executable'],'-I','-S','-B',
  str(packet_root/'executor/tools/projector_packet.py'),'--device','--grant',
  str(packet_root/'ROOT_GO.json')]
 assert config.get('device_command')==expected, 'config device command is not the frozen controller'
 assert request.get('command')==expected, 'request command must equal the frozen controller command'
 source=request['source']
 assert source.get('executor_worktree')==str(packet_root/'executor'), 'controller source worktree mismatch'
 assert source.get('executor')==request.get('executor_commit')==config.get('executor_commit'), 'controller source commit mismatch'
 assert config.get('physical_devices')==request.get('physical_devices')==source.get('physical_devices')==[0], 'controller physical device mismatch'
 assert config.get('expected_pci_bus')==request.get('pci_bus')=='0000:C1:00.0', 'controller PCI mismatch'
 env=config['environment']
 assert env.get('ASCEND_RT_VISIBLE_DEVICES')==env.get('JITTOR_VLLM_ACL_PHYSICAL_DEVICES')=='0' and env.get('ASCEND_DEVICE_ID')=='0', 'controller device mapping mismatch'
 assert request.get('manifest_sha256')==sha(packet_root/'RUN_MANIFEST.json'), 'request is bound to a stale manifest'
 assert request.get('official_nodes')==config.get('official_nodes')==source.get('official_nodes') and len(config['official_nodes'])==3, 'controller selector scope mismatch'
 return expected

def main(prepare_only=False):
 global MANIFEST,REQUEST
 if prepare_only:
  grant=None;MANIFEST=sha(HERE/'RUN_MANIFEST.json');REQUEST=sha(HERE/'PERMISSION_REQUEST.json')
 else:
  grant=read(HERE/'ROOT_GO.json')
  assert grant.get('execution_authorized') is True and grant.get('once') is True
  assert grant.get('authorization_source'), 'new explicit user authorization must be recorded'
  MANIFEST=grant['manifest_sha256'];REQUEST=grant['permission_request_sha256']
 assert isinstance(MANIFEST,str) and isinstance(REQUEST,str) and len(MANIFEST)==len(REQUEST)==64
 start=time.monotonic_ns(); now=datetime.datetime.now(datetime.timezone.utc).isoformat()
 assert socket.gethostname()=='cscg-hw00' and os.getuid()==10028
 assert os.readlink('/proc/self/ns/pid')=='pid:[4026531836]'
 assert OUTPUT.is_dir() and not any(OUTPUT.iterdir()), 'execution output is not pristine'
 assert sha(HERE/'RUN_MANIFEST.json')==MANIFEST and sha(HERE/'PERMISSION_REQUEST.json')==REQUEST
 request=read(HERE/'PERMISSION_REQUEST.json'); source=request['source']
 assert len(read(HERE/'RUN_MANIFEST.json')['files'])==request['manifest_files']
 assert source['adapter']=='4b942c22fc24666d5c3cbf116950039c77103c10'
 assert source['executor']==request['executor_commit']
 assert source['framework_compat']=='0a23c2410cf3571e15200466b4caf4019f90d8cf'
 spec=importlib.util.spec_from_file_location('frozen_r22_packet',HERE/'executor/tools/projector_packet.py')
 packet=importlib.util.module_from_spec(spec);spec.loader.exec_module(packet)
 config,digest=packet.verify_prelaunch();assert digest==MANIFEST
 validate_controller_command(config,request,HERE)
 if not prepare_only:packet.validate_grant(config,MANIFEST,grant)
 for directory,commit in [(source['executor_worktree'],source['executor']),(source['product_worktree'],source['adapter'])]:
  head=subprocess.check_output(['git','--no-optional-locks','-C',directory,'rev-parse','HEAD'],text=True).strip()
  status=subprocess.check_output(['git','--no-optional-locks','-C',directory,'status','--porcelain'],text=True).strip()
  assert head==commit and not status,'source worktree changed'
 installed=read(HERE/'ACTUAL_INSTALLATION.json')
 for row in installed['adapter_payload']:assert sha(row['path'])==row['sha256']==sha(row['source'])
 for path,d in installed['adapter_metadata_files'].items():assert sha(path)==d
 if prepare_only:
  assert request['execution_authorized'] is False and not any(OUTPUT.iterdir())
  receipt=dict(status='PASS_ACTUAL_HOST_PREPARE_ONLY_NO_DEVICE',adapter=source['adapter'],executor=source['executor'],manifest_sha256=MANIFEST,permission_request_sha256=REQUEST,actual_payload_files=len(installed['adapter_payload']),host='cscg-hw00',uid=10028,device_queries=0,core_loads=0,locks_acquired=0,execution_empty=True)
  with (HERE/'prepare/HOST_PREPARE_ONLY.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
  print(json.dumps(receipt),flush=True)
  return 0
 # The prior source-only STOP declarations are evidence, not a new personal ack.
 previous=read(Path(config['historical_reference_root'])/'agent-b-count-product-circular-20261112-r18/HOST_PRELAUNCH.json')
 stops=[]
 for row in previous['agent_a_stop_declarations']:
  assert sha(row['path'])==row['sha256'],'A prior release/source-only record changed'
  stops.append(row)
 ar7=Path(config['historical_reference_root'])/'agent-a-acl-tensor-metadata-audit-20261112-r7/REPORT.txt'
 assert '完成后停止' in ar7.read_text();stops.append(dict(path=str(ar7),sha256=sha(ar7),next_action='Historical completed/source-only STOP; not a fresh personal reply'))
 ar8=Path(config['historical_reference_root'])/'agent-a-count-wait-import-fix-20261112-r8/REPORT.txt'
 assert '本轮完成后停止' in ar8.read_text();stops.append(dict(path=str(ar8),sha256=sha(ar8),next_action='Frozen r8 source-only STOP; not a fresh personal reply'))
 ar10=Path(config['historical_reference_root'])/'agent-a-count-import-chain-20261113-r10/REPORT.txt'
 assert '本轮交付后停止' in ar10.read_text();stops.append(dict(path=str(ar10),sha256=sha(ar10),next_action='Frozen r10 source-only STOP; not a fresh personal reply'))
 ar11=Path(config['historical_reference_root'])/'agent-a-count-stream-annotation-20261114-r11/REPORT.txt'
 assert '本轮完成后停止' in ar11.read_text();stops.append(dict(path=str(ar11),sha256=sha(ar11),next_action='Frozen r11 source-only STOP; not a fresh personal reply'))
 actors=[];conflicts=[];unknown=[]
 tags=('agent-a-','agent-b-','npu029-','npu-formal029-product','hccl')
 for root in Path('/proc').iterdir():
  if not root.name.isdigit():continue
  try:
   if root.stat().st_uid!=10028:continue
   command=(root/'cmdline').read_bytes().lower()
   matched=[tag for tag in tags if tag.encode() in command]
   if not matched:continue
   identity=who(int(root.name)); handles=[]
   try:
    for fd in (root/'fd').iterdir():
     try:target=os.readlink(fd)
     except FileNotFoundError:continue
     if target.startswith(('/dev/davinci','/dev/devmm','/dev/hisi_hdc')):handles.append(dict(fd=int(fd.name),target=target))
   except PermissionError:
    unknown.append(identity)
   # Do not save command lines, environments, unrelated users or descriptors.
   row=dict(identity,markers=matched,device_handles=handles,self=int(root.name)==os.getpid())
   actors.append(row)
   if handles:conflicts.append(row)
  except (FileNotFoundError,ProcessLookupError):continue
 assert not unknown,'tagged process device handles UNKNOWN'
 assert not conflicts,'host-visible A/B or HCCL device task conflict'
 assert len(read(config['cache_inventory'])['files'])==request['cache_files']==config['cache_expected_files']
 pre=dict(status='PASS_HOST_IDENTITY_FULL_CONTROLLER_PRELOCK_VERIFICATION_PENDING',started_utc=now,
  channel='exec_command require_escalated; new explicit user basic semantics ROOT GO',supervisor=who(os.getpid()),
  host='cscg-hw00',host_namespace=os.readlink('/proc/self/ns/pid'),manifest_sha256=MANIFEST,
  permission_request_sha256=REQUEST,bound_files=request['manifest_files'],actual_adapter_python_files_checked=len(installed['adapter_payload']),
  cache_files=len(config.get('_cache_rows',read(config['cache_inventory'])['files'])),core_sha256=config['core_sha256'],executor_import_identity=packet.STARTUP_IDENTITY,agent_a_stop_declarations=stops,
  live_actor_processes=actors,conflicting_actor_device_processes=conflicts,unreadable_tagged_processes=unknown,
  opaque_service_fds='UNKNOWN_NOT_DECLARED_EMPTY',full_input_Core_cache_verification='controller_before_lock',device_queries=0,core_loads=0,core_builds=0,
  coordination_basis='Explicit new basic semantics ROOT GO plus saved A source-only STOP records and current host-visible tagged-process device-handle audit. Frozen controller still must acquire original inode lock and fresh NPU3 management admission.')
 write('HOST_PRELAUNCH.json',pre)
 packet.validate_grant(config,MANIFEST,grant)
 assert not {'jittor','torch','vllm','jittor_core','torch_npu'} & set(sys.modules)
 command=request['command']
 print(json.dumps(dict(status='HOST_PRELAUNCH_PASS_STARTING_FROZEN_CONTROLLER',manifest_sha256=MANIFEST)),flush=True)
 with (OUTPUT/'DEVICE_EXECUTOR.stdout').open('x') as out,(OUTPUT/'DEVICE_EXECUTOR.stderr').open('x') as err:
  child=subprocess.Popen(command,cwd=OUTPUT,stdout=out,stderr=err,start_new_session=True)
  identity=who(child.pid)
  write('DEVICE_EXECUTOR_LAUNCH.json',dict(command=command,controller=identity,supervisor=who(os.getpid()),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),start_monotonic_ns=time.monotonic_ns(),host_prelaunch_sha256=sha(OUTPUT/'HOST_PRELAUNCH.json')))
  status=child.wait()
 write('DEVICE_EXECUTOR_EXIT.json',dict(controller=identity,exit_code=status,elapsed_seconds=(time.monotonic_ns()-start)/1e9,wait_method='subprocess.Popen.wait',supervisor_signals_sent=0))
 print(json.dumps(dict(status='FROZEN_CONTROLLER_FINISHED',exit_code=status)),flush=True)
 return status if status>=0 else 128-status
if __name__=='__main__':
 prepare_only=sys.argv[1:]==['--prepare-only']
 assert prepare_only or not sys.argv[1:],'only exact prepare-only or original device entry'
 try:raise SystemExit(main(prepare_only))
 except Exception as error:
  value=dict(type=type(error).__name__,first_error=str(error),traceback=traceback.format_exc(),device_calls_by_supervisor=0,retries=0)
  if prepare_only:
   with (HERE/'prepare/HOST_PREPARE_FIRST_ERROR.json').open('x') as f:json.dump(value,f,indent=2);f.write('\n')
  else:write('HOST_LAUNCH_FIRST_ERROR.json',value)
  raise
