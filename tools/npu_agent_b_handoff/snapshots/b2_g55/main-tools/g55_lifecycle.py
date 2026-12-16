"""Independent G55 lease/identity adapter. Never calls phase budgets or creates GO."""
import hashlib,importlib.util,json,os,pathlib,signal,sys,time
D=pathlib.Path(__file__).resolve().parent
HANDLES=[]
def local(name):
 s=importlib.util.spec_from_file_location('g55_'+name,D/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def validate_task_binding(c,b,intent,mode,now,manifest_sha):
 assert mode in ('prepare','main','registry')
 assert b['schema']=='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1'and b['stage_role']=='support55'
 assert b['g55_task_id']==c['run_id']and b['mode']==mode
 assert b['enforce_source_purpose']is True
 assert intent['task_id']==c['run_id']and intent['budgets']==c['independent_budgets']and intent['budgets']['Core_builds']==0
 assert intent['manifest']['sha256']==manifest_sha
 assert b['deadline']<=intent['deadline']
 if mode!='registry':assert b['parent']==intent['controller']
 assert b['max_seconds']<=c['independent_budgets']['prepare_seconds'if mode=='prepare'else'main_seconds']
 assert 0<b['deadline']-now<=b['max_seconds']
 return True
def attach(mode):
 assert mode in ('prepare','main','registry')
 c=json.loads((D/'RUN_CONFIG.json').read_text());p=pathlib.Path(c['qualified_phase_root'])
 assert not any(n in sys.modules for n in ('jittor','torch','vllm','jittor_core','jit_utils_core','acl'))
 forward=local('fd_forwarding_g55');h=forward.h;b=json.loads(os.environ['F2B_HOST_LEASE']);fd=int(os.environ['F2B_HOST_LEASE_FD'])
 intent=json.loads((D/'execution/ROOT_ONCE_INTENT.json').read_text())
 manifest=pathlib.Path(os.environ['G55_ROOT_MANIFEST']);assert intent['manifest']['path']==str(manifest)
 validate_task_binding(c,b,intent,mode,time.monotonic(),sha(manifest))
 assert os.environ['JITTOR_HOME']==c['environment']['JITTOR_HOME']and os.environ['JT_BUILD_CC_PATH']==c['environment']['JT_BUILD_CC_PATH']
 assert os.environ['JITTOR_NO_BUILD']=='1'
 h.validate_lock(fd,b['lock_path'],b['metadata']);os.environ['G55_PROCESS_ROLE']=mode
 out=D/'execution'/('main'if mode=='registry'else mode);assert pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR'])==out
 purpose=local('g55_purpose');handle=forward.install(fd,b,[list(sys.orig_argv)],role='g55-'+mode,command_authorizer=purpose.authorize);HANDLES.append((forward,handle))
 events=[]
 def audit(event,args):
  if event=='import'and args[0]=='jittor_core'and len(args)>1 and args[1]:
   f=pathlib.Path(args[1]).resolve();assert f==pathlib.Path(c['core_file']).resolve()and sha(f)==c['core_sha256']
   assert not events,'duplicate Core import in one process';events.append({'path':str(f),'sha256':sha(f),'pid':os.getpid(),'role':mode})
   (out/('CORE_IMPORT_%s_%d.json'%(mode,os.getpid()))).write_text(json.dumps(events[0],indent=2)+'\n')
 sys.addaudithook(audit)
 me=h.identity(os.getpid());(out/('LEASE_%s_%d.json'%(mode,os.getpid()))).write_text(json.dumps({'identity':me,'binding':b,'lease':handle},indent=2)+'\n')
 return c,out,events
