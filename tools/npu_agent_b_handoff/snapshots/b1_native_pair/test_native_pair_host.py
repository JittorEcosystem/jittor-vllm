"""Protocol tests only: constructed Host records are NEVER runtime evidence."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
spec = importlib.util.spec_from_file_location('pair', Path(__file__).with_name('native_pair.py'))
pair = importlib.util.module_from_spec(spec); spec.loader.exec_module(pair)

class PairContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        p = Path(self.tmp.name)/'host_fixture.txt'; p.write_text('HOST_PROTOCOL_FIXTURE_NOT_NPU_EVIDENCE')
        self.j = {'backend':'JITTOR_NPU','status':'PASS','node_id':'tests/example.py::test[1]',
                  'evidence_path':str(p),'evidence_sha256':pair.sha(p),'source_path':str(p),'source_sha256':pair.sha(p),
                  'input_contract_sha256':'a'*64,'physical_device':1,'device_model':'910B3','evidence_complete':True,
                  'framework_identity':{'commit':'host-fixture'},'core_identity':{'sha256':'host-fixture'},'device_provenance':{'physical':1},
                  'proof':{k:True for k in ('original_pytest_node','original_test_entered','original_assertions','full_setup_call_teardown','real_npu_execution','exact_operator_source','zero_fallback','natural_exit','candidate_verified','resources_and_lock_verified')}}
        self.n = copy.deepcopy(self.j); self.n['backend']='NATIVE_TORCH_NPU'
        self.n['proof'].update(independent_torch=True,jittor_not_loaded=True)
    def test_exact_pair_protocol(self): self.assertEqual(pair.pair_result(self.n,self.j),'STRICT_DUAL_NPU_PASS')
    def test_no_native_is_screening(self): self.assertEqual(pair.pair_result(None,self.j),'UNPAIRED_SCREENING')
    def test_cpu_reference_refused(self):
        self.n['backend']='NATIVE_TORCH_CPU'; self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_compat_reference_refused(self):
        self.n['proof']['independent_torch']=False; self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_no_operator_provenance(self):
        self.j['proof']['exact_operator_source']=False; self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_original_skip_is_not_pass(self):
        self.n['status']='SKIP'; self.assertEqual(pair.pair_result(self.n,self.j),'BLOCKED')
    def test_parameter_identity(self):
        self.n['node_id']='tests/example.py::test[2]'; self.assertEqual(pair.pair_result(self.n,self.j),'PAIR_IDENTITY_MISMATCH')
    def test_input_identity(self):
        self.n['input_contract_sha256']='b'*64; self.assertEqual(pair.pair_result(self.n,self.j),'PAIR_IDENTITY_MISMATCH')
    def test_device_identity(self):
        self.n['physical_device']=0; self.assertEqual(pair.pair_result(self.n,self.j),'PAIR_IDENTITY_MISMATCH')
    def test_evidence_sha_mutation(self):
        self.n['evidence_sha256']='b'*64; self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_natural_exit_required(self):
        self.j['proof']['natural_exit']=False; self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_one_fail(self):
        self.j['status']='FAIL'; self.j['first_error']='original assertion'; self.j['proof']['original_assertion_or_exception']=True; self.assertEqual(pair.pair_result(self.n,self.j),'SINGLE_SIDE_FAIL')
    def test_both_fail(self):
        self.j['status']=self.n['status']='FAIL'
        for r in (self.j,self.n): r['first_error']='original assertion'; r['proof']['original_assertion_or_exception']=True
        self.assertEqual(pair.pair_result(self.n,self.j),'BOTH_FAIL')
    def test_incomplete_fail(self):
        self.j['status']='FAIL'; self.j['evidence_complete']=False; self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError): pair.aggregate([self.n,self.n])
    def test_fake_failure_rejected(self):
        self.j['status']='FAIL'; self.j['first_error']='error'; self.j['proof']['original_assertion_or_exception']=True; self.j['evidence_sha256']='0'*64
        self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_failure_identity_mismatch(self):
        self.j['status']='FAIL'; self.j['node_id']='different::node'; self.assertEqual(pair.pair_result(self.n,self.j),'PAIR_IDENTITY_MISMATCH')
    def test_missing_core_identity(self):
        self.j['core_identity']=None; self.assertEqual(pair.pair_result(self.n,self.j),'EVIDENCE_INCOMPLETE')
    def test_cpu_separate_category(self):
        self.n['backend']='NATIVE_TORCH_CPU'; self.n['proof']['real_native_cpu_execution']=True
        self.assertEqual(pair.pair_result(self.n,self.j),'INDEPENDENT_CPU_REFERENCE_ONLY')
    def test_per_side_verified_counts(self):
        result=pair.aggregate([self.n,self.j]); self.assertEqual(result['side_counts']['VERIFIED_NATIVE_TORCH_NPU_PASS'],1); self.assertEqual(result['side_counts']['VERIFIED_JITTOR_NPU_PASS'],1)
    def test_unpaired_valid_failure(self):
        self.j['status']='FAIL'; self.j['first_error']='original assertion'; self.j['proof']['original_assertion_or_exception']=True
        self.assertEqual(pair.pair_result(None,self.j),'SINGLE_SIDE_FAIL')
    def test_unpaired_fake_failure(self):
        self.j['status']='FAIL'; self.assertEqual(pair.pair_result(None,self.j),'EVIDENCE_INCOMPLETE')
if __name__=='__main__': unittest.main()
