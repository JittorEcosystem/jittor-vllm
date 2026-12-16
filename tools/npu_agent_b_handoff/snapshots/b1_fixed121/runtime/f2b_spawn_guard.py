"""Reuse source-bound f2b metadata forwarding; deny any Python/Core/aux child."""
import json,os,sys
from pathlib import Path
from screening_common import load,require
OLD=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b1-f2b-rms-readonly-file-corrected-request-20261207')

def forbid_runtime_child(args):
 if isinstance(args,(list,tuple))and args:
  require(Path(args[0]).resolve()!=Path(sys.executable).resolve(),'zero auxiliary/Core Python subprocess budget')

def install():
 forwarding=load('f2b_new_cohort_exact_forwarding',OLD/'fd_forwarding.py')
 purpose=load('f2b_new_cohort_exact_metadata_purpose',OLD/'source_purpose.py')
 def authorize(args,kwargs):
  forbid_runtime_child(args)
  result=purpose.authorize(args,kwargs)
  require(result['kind']in('ldconfig','uname','original_build_run_cmd','python-config-headers','readonly-file'),'foreign spawn purpose')
  return result
 fd=int(os.environ['F2B_HOST_LEASE_FD']);binding=json.loads(os.environ['F2B_HOST_LEASE'])
 return forwarding.install(fd,binding,[],role='new_f2b_screening_worker_zero_aux_Corebuild',command_authorizer=authorize)
