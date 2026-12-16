"""Root-planned exact NPU1/PCIC2; approved shared evaluator without ACL."""
import importlib.util,json,math,os,time
from pathlib import Path
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('group3_approved_shared',P/'classified_shared_admission.py');shared=importlib.util.module_from_spec(s);s.loader.exec_module(shared)
_PREVIOUS={}
def require_config(c):
 assert c['physical_device']in(0,1)
 assert c['management_query_interval_seconds']==5 and c['management_queries_max']==math.ceil(c['device_phase_timeout_seconds']/5)+8
 assert (c['device_phase_timeout_seconds'],c['management_queries_max'])==(1080,224)
 assert (c['physical_device'],c['physical_pci'],c['user_device'])==(c['physical_device'],{0:'0000:C1:00.0',1:'0000:C2:00.0'}[c['physical_device']],0)
 assert type(c['expected_logical_device'])is int and c['expected_logical_device']>=0
 sh=c['classified_shared_admission'];assert (sh['physical_device'],sh['physical_pci'],sh['user_device'])==(c['physical_device'],{0:'0000:C1:00.0',1:'0000:C2:00.0'}[c['physical_device']],0)
 assert (sh['minimum_free_mib'],sh['own_reported_memory_watch_mib'],sh['external_cpu_fraction_limit'])==(49152,24576,.1)
 for k in ('B_ALLOCATED_NPU','JITTOR_VLLM_ACL_PHYSICAL_DEVICES','ASCEND_RT_VISIBLE_DEVICES'):assert c['environment'][k]==str(c['physical_device'])
 assert c['environment']['ASCEND_DEVICE_ID']=='0'and c['environment']['JITTOR_NO_BUILD']=='1'
 argv=c['public_argv'];assert argv[argv.index('--gpu-memory-utilization')+1]=='0.25'and argv[argv.index('--kv-cache-memory-bytes')+1]=='1073741824'
 return sh

def evaluate_resource_text(resources,text,c,identity_log=None):
 sh=require_config(c);result={}
 persist=(lambda value:shared.save_private_result(identity_log,value))if identity_log is not None else(lambda value:None)
 shared.evaluate_recorded_management(text,sh,_PREVIOUS,None,True,result,persist)
 result['status']='PASS_SHARED_INITIAL_SAMPLE_NOT_FINAL_ADMISSION'
 return result

class RuntimeMonitor:
 def __init__(self,c,output,identity):
  self.c=c;self.guard=shared.Guard(require_config(c),Path(output)/'classified-shared-checks');self.guard.previous=_PREVIOUS
  time.sleep(.5);self.guard.check(prelaunch=True)
 def check(self,own):
  assert self.guard.counter<self.c['management_queries_max']-1,'Finite total management budget exhausted (one original controller query reserved)'
  return self.guard.check(own_identities=own,prelaunch=False)
