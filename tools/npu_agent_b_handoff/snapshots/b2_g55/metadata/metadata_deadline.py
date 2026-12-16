"""New read-only metadata child; retain same inherited OFD and original deadline."""
import hashlib,importlib.util,json,os,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent;I=json.loads((P/'INPUTS.json').read_text())
assert Path(sys.executable).resolve()==Path(I['interpreter']['realpath']) and hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()==I['interpreter']['sha256']
def checked(k):
 r=I[k];p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'];return str(p)
spec=importlib.util.spec_from_file_location('exact_old_host_lease',checked('host_lifecycle'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
b=json.loads(os.environ['F2B_HOST_LEASE']);fd=int(os.environ['F2B_HOST_LEASE_FD']);assert b['schema']=='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1';remaining=b['deadline']-time.monotonic();assert 0<remaining<=b['max_seconds']<=1500
h.validate_lock(fd,b['lock_path'],b['metadata']);os.set_inheritable(fd,True)
assert sys.argv[1:]==['-b',os.environ['F2B_METADATA_PYTHON_TARGET']]
target=Path(sys.argv[2]);assert target.resolve()==Path(I['python']['realpath']) and hashlib.sha256(target.read_bytes()).hexdigest()==I['python']['sha256']
parent=h.identity(os.getppid());assert parent['uid']==os.getuid()and h.same_process(b['parent']);duration=min(5.0,remaining*.8);grace=min(0.5,remaining*.1)
row=dict(kind='READONLY_FILE_METADATA_ONLY',pid=os.getpid(),parent=parent,lock=h.lock_metadata(fd),absolute_deadline=b['deadline'],duration=duration,argv=[checked('file')]+sys.argv[1:],Core_imports=0,Runtime_calls=0)
with(Path(os.environ['F2B_HOST_RECEIPT_DIR'])/('readonly-file-%d.json'%os.getpid())).open('x')as f:json.dump(row,f)
argv=[checked('timeout'),'--signal=TERM','--kill-after=%.6fs'%grace,'%.6fs'%duration,checked('file')]+sys.argv[1:];os.execve(argv[0],argv,dict(os.environ))
