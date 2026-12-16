"""Local durable failure candidate handoff; no remote messages, no A ACK claim."""
import hashlib,json,os,re,secrets
from pathlib import Path

def require(ok,msg):
 if not ok:raise RuntimeError('A_INBOX_CONTRACT: '+msg)
def sha_bytes(data):return hashlib.sha256(data).hexdigest()
def canonical(value):return (json.dumps(value,ensure_ascii=True,sort_keys=True,indent=2)+'\n').encode('utf8')
def publish(inbox,config_path,queue_path,phase_id,event,expected_config_sha256):
 inbox=Path(inbox);config_path=Path(config_path);queue_path=Path(queue_path)
 require(inbox.is_absolute()and inbox.resolve(strict=True)==inbox and not inbox.is_symlink(),'noncanonical inbox')
 require(re.fullmatch('[A-Z0-9_]{1,32}',event)is not None,'invalid event')
 cfg_bytes=config_path.read_bytes();cfg=json.loads(cfg_bytes);cfg_sha=sha_bytes(cfg_bytes);require(re.fullmatch('[0-9a-f]{64}',expected_config_sha256)is not None and cfg_sha==expected_config_sha256,'config changed after approved controller identity');queue_bytes=queue_path.read_bytes();queue=json.loads(queue_bytes)
 require(queue['schema']=='SCREENING_FAILURE_CANDIDATES_NOT_DIAGNOSED_V1'and queue['automatic_product_bug_claim']is False and queue['formal_ledger_modified']is False,'not an observed screening candidate queue')
 require(cfg['phase_id']==phase_id and cfg['Core_builds']==0,'phase/Core identity differs')
 require(isinstance(queue['groups'],list),'missing groups')
 if not queue['groups']:return dict(status='NO_FAILURE_CANDIDATES',config_sha256=cfg_sha,event=event,A_ACK=False)
 for group in queue['groups']:
  require(group['affected_node_count']==len(group['nodes'])and group['root_cause_candidate'],'group identity/count differs')
  for node in group['nodes']:
   require(node['formal_pass']is False and node['Native_result']=='NOT_RUN'and node['candidate']==cfg['candidate']and node['Core']==cfg['Core'],'node identity/scope differs')
   require(node['status']in('SCREENING_ASSERTION_FAIL','SCREENING_BLOCKED_UNSAFE','SCREENING_UNKNOWN','SCREENING_BLOCKED_COLLECTION'),'not an actual failure candidate')
   require(node['first_error']and node['reproduction'].get('original_selector')==node['node_id'],'missing real first error or selector')
   require(node['reproduction'].get('worker_cannot_run_bare')is True and node['reproduction'].get('consumed_grant_must_not_be_reused')is True,'missing replay safety caveat')
 payload=dict(schema='B1_SCREENING_LOCAL_FAILURE_HANDOFF_V1',phase_id=phase_id,run_id=cfg['run_id'],event=event,config=dict(path=str(config_path),sha256=cfg_sha),candidate=cfg['candidate'],Core=cfg['Core'],physical_devices=cfg['physical_devices'],Native_result='NOT_RUN',mode='SCREENING_ONLY_NOT_FORMAL_PASS',A_ACK=False,automatic_product_bug_claim=False,root_cause_status='OBSERVED_ERROR_CLUSTER_CANDIDATE_NOT_DIAGNOSED',failure_queue=dict(path=str(queue_path),sha256=sha_bytes(queue_bytes)),groups=queue['groups'],handoff_transport='LOCAL_PERSISTENT_JSON_NOT_EXTERNAL_MESSAGE',grant_reuse_allowed=False)
 data=canonical(payload);filename='B1_SCREENING_'+cfg_sha+'_'+event+'_'+sha_bytes(data)+'.json'
 fd=os.open(inbox,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW);stage=None;published=False
 try:
  require(os.fstat(fd).st_uid==os.getuid(),'inbox belongs to another UID')
  try:
   prior=os.open(filename,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=fd)
  except FileNotFoundError:prior=None
  if prior is not None:
   with os.fdopen(prior,'rb')as stream:existing=stream.read()
   require(existing==data,'existing delivery differs; never overwrite');published=False
  else:
   stage='.B1_PENDING_'+str(os.getpid())+'_'+secrets.token_hex(12)
   tmp=os.open(stage,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=fd)
   with os.fdopen(tmp,'wb')as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
   try:os.link(stage,filename,src_dir_fd=fd,dst_dir_fd=fd,follow_symlinks=False);published=True
   except FileExistsError:
    existing_fd=os.open(filename,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=fd)
    with os.fdopen(existing_fd,'rb')as stream:existing=stream.read()
    require(existing==data,'racing delivery differs; never overwrite')
   os.fsync(fd)
  return dict(status='PUBLISHED'if published else'ALREADY_PRESENT_IDENTICAL',path=str(inbox/filename),sha256=sha_bytes(data),config_sha256=cfg_sha,event=event,A_ACK=False)
 finally:
  if stage is not None:
   try:os.unlink(stage,dir_fd=fd)
   except FileNotFoundError:pass
  os.close(fd)
