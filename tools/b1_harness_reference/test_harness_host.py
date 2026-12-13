"""Isolated controller contract tests; these are NOT official CUDA results."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from test_harness import Harness, digest, proc_identity, write_json


class ControllerContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = Path(self.tmp.name)
        inv = self.r/'inventory.csv'
        fields = ['official_node_id','file','primary_category']
        self.nodes = ['tests/test_unit.py::test_case[%d]' % i for i in range(6)]
        with inv.open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
            for n in self.nodes:
                w.writerow(dict(zip(fields,[n,'tests/test_unit.py','01'])))
        matrix=self.r/'history.csv'
        with matrix.open('w') as f:
            w=csv.DictWriter(f,fieldnames=['official_node_id','historical_strict_exit0_fallback0_PP']);w.writeheader()
            w.writerow({'official_node_id':self.nodes[5],'historical_strict_exit0_fallback0_PP':'True'})
        self.cfg={'state_dir':str(self.r/'state'),'inventory':str(inv),
                  'adapter_worktree':str(self.r/'test-only-worktree'),
                  'historical_matrix':str(matrix),
                  'exact_source_identity':{'adapter_head':'test-only-identity'},
                  'resource_policy':{'simulation':True},'initial_batch_size':3,
                  'eligibility':{n:{'approved':True,'device':'cpu','priority':1} for n in self.nodes}}
        self.cp=self.r/'config.json';write_json(self.cp,self.cfg)
        self.h=Harness(self.cp);self.h.import_inventory()

    def tearDown(self):
        self.h.db.close();self.tmp.cleanup()

    def test_duplicate_inventory_import_keeps_unique_tasks(self):
        self.assertEqual(self.h.import_inventory(),0)
        self.assertEqual(self.h.db.execute('select count(*) from tasks').fetchone()[0],6)

    def test_historical_strict_is_not_current_strict(self):
        s=self.h.db.execute('select state,reason from tasks where node=?',(self.nodes[5],)).fetchone()
        self.assertEqual(s[0],'BLOCKED');self.assertIn('VERSION_IMPACT',s[1])

    def test_plan_is_readonly(self):
        plan=self.h.choose();self.assertEqual(len(plan['ordered_node_ids']),3)
        self.assertEqual(self.h.db.execute("select count(*) from tasks where state='RESERVED'").fetchone()[0],0)

    def test_atomic_reservations_never_overlap(self):
        a=self.h.choose(True);b=self.h.choose(True)
        self.assertFalse(set(a['ordered_node_ids']) & set(b['ordered_node_ids']))
        self.assertEqual(len(a['ordered_node_ids'])+len(b['ordered_node_ids']),5)
        self.assertEqual(a['reservation_sha256'],digest(a['reservation']))

    def test_priority_is_honoured(self):
        with self.h.db:
            self.h.db.execute('update tasks set priority=0 where node=?',(self.nodes[3],))
        self.assertEqual(self.h.choose()['ordered_node_ids'],[self.nodes[3]])

    def test_raw_pass_precedes_new_work(self):
        with self.h.db:
            self.h.db.execute("update tasks set state='RAW_PASS' where node=?",(self.nodes[4],))
        p=self.h.choose();self.assertTrue(p['pass_only_revalidation'])
        self.assertEqual(p['ordered_node_ids'],[self.nodes[4]])

    def test_raw_pass_owner_nonzero_is_not_strict(self):
        p={'setup':'passed','call':'passed','teardown':'passed'}
        self.assertEqual(self.h.node_state(p,p,{'owner_exit_code':1},{} )[0],'RAW_PASS')

    def test_failure_is_retained(self):
        p={'setup':'passed','call':'passed','teardown':'passed'}
        f=dict(p,call='failed')
        self.assertEqual(self.h.node_state(p,f,{},{} )[0],'FAIL')

    def test_xpass_is_not_silently_strict_pass(self):
        p={'setup':'passed','call':'passed','teardown':'passed','status':'XPASS'}
        self.assertEqual(self.h.node_state(p,p,{},{} )[0],'BLOCKED')

    def test_export_does_not_count_inventory_as_call(self):
        s=self.h.export()
        self.assertEqual(s['actual_unique_official_nodes_with_CALL'],0)
        self.assertEqual(s['files_with_actual_CALL'],0)
        self.assertTrue((self.r/'state'/'reports'/'STRICT_PASS_LEDGER.csv').is_file())

    def test_new_source_identity_does_not_inherit_strict(self):
        with self.h.db:
            self.h.db.execute("update tasks set state='STRICT_PASS' where node=?",(self.nodes[0],))
        changed=dict(self.cfg)
        changed['exact_source_identity']={'adapter_head':'other-test-only-identity'}
        q=self.r/'new_config.json';write_json(q,changed)
        second=Harness(q)
        try:
            second.import_inventory()
            self.assertEqual(second.report()['scheduler_states']['STRICT_PASS'],0)
        finally:
            second.db.close()

    def test_foreign_pid_namespace_prevents_recovery(self):
        ident=proc_identity(os.getpid());ident['pid_namespace']='pid:[foreign]'
        write_json(self.r/'state'/'batches'/'foreign'/'process.json',{'identity':ident})
        with self.assertRaisesRegex(RuntimeError,'NAMESPACE_UNVERIFIABLE'):
            self.h.recover()

    def test_actual_subprocess_mixed_failure_continues_and_raw_pass_is_revalidated(self):
        """Real controller subprocess scheduling; pytest payloads are fixtures."""
        w=self.r/'fixture_git';w.mkdir()
        subprocess.run(['git','init','-q',str(w)],check=True)
        subprocess.run(['git','-C',str(w),'-c','user.name=HostFixture',
                        '-c','user.email=fixture@example.invalid','commit','-q',
                        '--allow-empty','-m','Host simulation only'],check=True)
        head=subprocess.check_output(['git','-C',str(w),'rev-parse','HEAD'],text=True).strip()
        backend=self.r/'fixture_backend.py'
        backend.write_text('''import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan');p.add_argument('--role');a=p.parse_args()
x=json.loads(Path(a.plan).read_text());o=Path(x['output_dir'])/a.role;o.mkdir()
rows=[]
for n in x['ordered_node_ids']:
 fail=n.endswith('[0]')
 rows.append({'nodeid':n,'status':'FAIL' if fail else 'PASS',
              'setup':'passed','call':'failed' if fail else 'passed','teardown':'passed',
              'failed_phase':'call' if fail else None,'short_error':'HOST_ONLY_SIMULATED_ASSERTION' if fail else None})
rc=1 if any(r['status']=='FAIL' for r in rows) else 0
raw={}
for n in ('stdout','stderr','evidence'):
 f=o/(n+'.json');f.write_text(json.dumps({'HOST_SIMULATION_NOT_OFFICIAL_RESULT':True,'rows':rows}))
 raw[n+'_path']=str(f);raw[n+'_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
r={'batch_id':x['batch_id'],'role':a.role,'source_identity':x['exact_source_identity'],
   'verified_source_identity':x['exact_source_identity'],'status':'COMPLETE',
   'planned_node_ids':x['ordered_node_ids'],'collected_node_ids':x['ordered_node_ids'],'launch':{'exit_code':rc},
   'pytest':{'process_exit_code':rc,'runner_phase':'complete','per_node':rows},
   'fallback':{'delta':0},'resource':{'gate_pass':True,'cleanup_pass':True},
   'core':{'unchanged':True,'before_sha256':'HOST_ONLY_FIXTURE','after_sha256':'HOST_ONLY_FIXTURE'},'raw':raw}
(o/'receipt.json').write_text(json.dumps(r))
''')
        cfg=dict(self.cfg,adapter_worktree=str(w),execution_backend=str(backend),
                 python=sys.executable,backend_receipt_contract='HOST_SIMULATION_ONLY')
        cfg['exact_source_identity']={'adapter_head':head,'framework_pin':'FIXTURE',
                                      'upstream_commit':'FIXTURE','source_sha256_by_path':{}}
        write_json(self.cp,cfg)
        second=Harness(self.cp)
        try:
            second.import_inventory();second.run()
            status=second.report()['scheduler_states']
            self.assertEqual(status['FAIL'],1)
            self.assertEqual(status['STRICT_PASS'],4)
            self.assertEqual(status['RAW_PASS'],0)
            self.assertEqual(second.db.execute('select count(*) from batches where version=?',
                                               (second.version,)).fetchone()[0],3)
            exported=second.export()
            self.assertEqual(exported['actual_unique_official_nodes_with_CALL'],5)
        finally:
            second.db.close()

    def test_skip_not_pass(self):
        p={'setup':'passed','call':'skipped','teardown':'passed'}
        self.assertEqual(self.h.node_state(p,p,{},{} )[0],'BLOCKED')

    def test_missing_role_is_interrupted(self):
        self.assertEqual(self.h.node_state(None,{}, {},{})[0],'INTERRUPTED')

    def test_strict_requires_all_explicit_gates(self):
        p={'setup':'passed','call':'passed','teardown':'passed'}
        r={'owner_exit_code':0,'fallback_count':0,'resource_gate_pass':True,
           'source_identity_pass':True,'core_identity_pass':True,'cleanup_pass':True}
        self.assertEqual(self.h.node_state(p,p,r,r)[0],'STRICT_PASS')
        for key in r:
            s=dict(r);s.pop(key)
            self.assertEqual(self.h.node_state(p,p,s,r)[0],'RAW_PASS',key)

    def test_resume_preserves_completed_and_recovers_reserved(self):
        self.h.choose(True)
        with self.h.db:
            self.h.db.execute("update tasks set state='STRICT_PASS' where node=?",(self.nodes[4],))
        self.h.recover()
        s=self.h.db.execute('select state from tasks where node=?',(self.nodes[4],)).fetchone()[0]
        self.assertEqual(s,'STRICT_PASS')
        self.assertEqual(self.h.db.execute("select count(*) from tasks where state='RESERVED'").fetchone()[0],0)

    def test_live_backend_recovery_refused(self):
        p=self.r/'state'/'batches'/'fake'/'process.json'
        write_json(p,{'identity':proc_identity(os.getpid())})
        with self.assertRaisesRegex(RuntimeError,'STILL_ALIVE'):
            self.h.recover()

    def test_control_stop_does_not_signal_other_process(self):
        self.h.control('stop');self.assertEqual(self.h.requested(),'stop')
        self.assertIsNotNone(proc_identity(os.getpid()))


if __name__=='__main__':
    unittest.main(verbosity=2)
