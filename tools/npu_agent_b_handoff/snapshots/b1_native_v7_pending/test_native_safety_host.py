"""Actual stdlib Host children only; no Torch/NPU modules or fabricated device info."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,time,unittest
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from native_safety import running_authority,complete_log_audit,AuthorizationStop
from native_common import process,validate_config
from native_controller import cleanup_own_session
LIMIT=16777216
class HostSafety(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def child(self,source):
  out=self.root/'stdout';err=self.root/'stderr'
  with out.open('xb')as so,err.open('xb')as se:p=subprocess.Popen([sys.executable,'-I','-S','-B','-c',source],stdout=so,stderr=se,start_new_session=True)
  return p,out,err
 def fixture(self,seconds=1):
  p=self.root/'HOST_RECEIPT_FIXTURE_NOT_A_GO.json';now=time.time();p.write_text(json.dumps({'schema':'HOST_TEST_FIXTURE_NOT_EXECUTION_AUTHORITY','issued_epoch':now-1,'expires_epoch':now+seconds}));return p,hashlib.sha256(p.read_bytes()).hexdigest()
 def test_01_actual_short_child_terminal_cpu_warning_rejected(self):
  p,out,err=self.child("import sys,time;time.sleep(.01);sys.stderr.write('CAUTION: The operator aten::logit is currently not supported on the NPU backend. Now this operator will fallback to run on the CPU.\\n')");self.assertEqual(p.wait(timeout=2),0)
  with self.assertRaisesRegex(RuntimeError,'complete stderr'):complete_log_audit(err,out,LIMIT)
 def test_02_actual_eager_log_keeps_fallback_unknown(self):
  p,out,err=self.child("import sys;print('normal Host output');sys.stderr.write('TorchDynamo graph fallback to eager\\n')");self.assertEqual(p.wait(timeout=2),0);r=complete_log_audit(err,out,LIMIT);self.assertEqual(r['fallback_count'],'UNKNOWN');self.assertFalse(r['zero_fallback_proven']);self.assertFalse(r['strict_pair_eligible'])
 def test_03_changed_fixture_stops_only_actual_owned_child(self):
  receipt,digest=self.fixture();p,out,err=self.child('import time;time.sleep(5)');identity=process(p.pid)
  try:
   running_authority(receipt,digest);receipt.write_text(receipt.read_text()+' ')
   with self.assertRaisesRegex(AuthorizationStop,'SHA changed'):running_authority(receipt,digest)
  finally:cleanup=cleanup_own_session(p,identity,grace=.2)
  self.assertIsNotNone(p.poll());self.assertTrue(cleanup['forced_cleanup']);self.assertTrue(all(r['pid']==p.pid for r in cleanup['signals']))
 def test_04_expired_fixture_stops_only_actual_owned_child(self):
  receipt,digest=self.fixture(.08);p,out,err=self.child('import time;time.sleep(5)');identity=process(p.pid)
  try:
   with self.assertRaisesRegex(AuthorizationStop,'expired'):
    while True:running_authority(receipt,digest);time.sleep(.01)
  finally:cleanup=cleanup_own_session(p,identity,grace=.2)
  self.assertIsNotNone(p.poll());self.assertTrue(cleanup['forced_cleanup'])
 def test_05_overlay_and_optional_jit_switch_cannot_be_removed(self):
  c=json.loads((HERE/'physical0/CONFIG.json').read_text())
  for mutate in ('path','switch','compile_docs'):
   x=json.loads(json.dumps(c))
   if mutate=='path':x['native_host_overlay']['path']=str(self.root)
   elif mutate=='switch':x['environment'].pop('TVM_FFI_DISABLE_TORCH_C_DLPACK')
   else:x['environment']['XGRAMMAR_BUILD_DOCS']='1'
   path=self.root/(mutate+'.json');path.write_text(json.dumps(x))
   with self.assertRaises(RuntimeError):validate_config(path)
if __name__=='__main__':unittest.main(verbosity=2)
