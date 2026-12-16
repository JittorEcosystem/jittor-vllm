"""B-only CPU fixtures and saved history replay; no Tensor, framework or device work."""
import copy,hashlib,json,re,unittest
from pathlib import Path
import basic_batch as b
U=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/subagent-b1-unit-20261118')
P=json.loads((U/'ring-target-visibility-review-20261120/PROPOSAL.json').read_text())
ROWS=[r for r in P['rows'] if 'test_sampler_' in r['node']]

def raw(row):
    p=Path(row['raw']);assert hashlib.sha256(p.read_bytes()).hexdigest()==row['raw_sha256']
    return json.loads(p.read_text())['pooler_node_evidence']

def reseal(w):
    w['sha256']=hashlib.sha256(b.canonical({k:v for k,v in w.items() if k!='sha256'})).hexdigest();return w

def envelope(node,w):
    """Declared synthetic metadata, solely exercise unchanged validators."""
    spec=b.SPECS[node];mapping=dict(backend='acl',api_device_type='cuda',user_device=0,physical_device=3,runtime_masked=True)
    e=dict(node=node,parameters=b.PARAMS[node],sources=b.SOURCES,calls=1,returns=1,official_returns=1,same_original_locals=True,assertion_lines=[410],observed_assertion_lines=[410],worker_pid=w['worker_pid'],witness=w)
    for stage in ['graph','execution']:
        e[stage]={k:dict(role=k,shape=shape,stage=stage,owner='jittor.Var',tensor_origin={'contract_matches':True},dtype=spec.get('role_dtypes',{}).get(k,'torch.float32'),device='npu:0',placement_backend=2,device_id=0,location='device',sdk_mapping=mapping.copy(),sdk_mapping_scope='authenticated_runtime_mapping') for k,shape in spec['roles'].items()}
    state={'active':None,'thread':123};e['device_context']=dict(sources=b.CONTEXT_MODULES,scope='pytest_runtest_call_only',api='with torch.device("cuda:0")',before=state.copy(),inside={'active':'cuda:0','thread':123},after=state.copy(),restored=True,adds_tensor_work=False,adds_sync=False,manual_device_set=False)
    return e

class VisibleTarget(unittest.TestCase):
    def test_six_saved_reports_preserve_real_positive_overwrite_and_exact_visible_target(self):
        self.assertEqual(len(ROWS),6)
        for r in ROWS:
            e=raw(r);before,after=b.target_visible_history(e['before'],e['early_history'])
            high=max(v['sequence'] for v in before);selected=[v for v in after if v['sequence']>high and v['site'] in {x['site'] for x in r['selected_fresh_exact_visible']} and v['operation'] in b.COMPUTE_OPS]
            self.assertEqual(selected,r['selected_fresh_exact_visible']);self.assertGreater(r['after_counters']['overwritten'],0)
            if r['node'] in b.SPECS:
                w=b.make_witness(r['node'],e['before'],e['early_history'],e['worker_pid']);b.validate_witness(w,r['node']);self.assertFalse(w['exhaustive_history_claim']);b.validate_evidence(envelope(r['node'],w),r['node'])
    def test_wrong_backend_missing_target_wrong_source_and_stale_sequences_refuse(self):
        r=ROWS[4];e=raw(r);n=r['node'];target=str(b.SAMPLER)+':394'
        bad=[e['early_history'].replace('backend=acl device=0','backend=cpu device=0'),e['early_history'].replace('backend=acl device=0','backend=acl device=1'), '\n'.join(v for v in e['early_history'].splitlines() if target not in v), e['early_history'].replace(target,str(b.SAMPLER)+':395')]
        for h in bad:
            with self.assertRaises(RuntimeError):b.selected_events(n,e['before'],h)
        late=re.sub(r'seq=\d+', 'seq=999999',e['before'])
        with self.assertRaises(RuntimeError):b.selected_events(n,late,e['early_history'])
    def test_missing_ambiguous_negative_regressing_or_loss_counters_refuse(self):
        e=raw(ROWS[4]);before=e['before'];early=e['early_history']
        for key in ['overwritten','unavailable_threads','unrecorded_origin_captures']:
            for h in [re.sub(key+r'=\d+',key+'=-1',early),re.sub(key+r'=\d+',key+'=1',early) if key!='overwritten' else early+' overwritten=2',early+' '+key+'=0',re.sub(key+r'=\d+',key+'=-1',early)+' '+key+'=0']:
                with self.assertRaises(RuntimeError):b.target_visible_history(before,h)
        with self.assertRaises(RuntimeError):b.target_visible_history(before.replace('overwritten=0','overwritten=1'),early)
    def test_cross_node_worker_wrong_sdk_source_or_tampered_envelope_refuse(self):
        r=ROWS[4];n=r['node'];e=raw(r);w=b.make_witness(n,e['before'],e['early_history'],e['worker_pid']);valid=envelope(n,w)
        for field,value in [('physical',2),('user',1),('worker_pid',0),('source_sha256','0'*64),('node',ROWS[3]['node']),('exhaustive_history_claim',True),('evicted_events_declared_unrelated',True)]:
            bad=copy.deepcopy(w);bad[field]=value;reseal(bad)
            with self.assertRaises(RuntimeError):b.validate_witness(bad,n)
        bad=copy.deepcopy(w);bad['selected'][0]['sequence']+=1
        with self.assertRaises(RuntimeError):b.validate_witness(bad,n)
        for mutate in [lambda x:x.update(worker_pid=x['worker_pid']+1),lambda x:x['execution']['input']['sdk_mapping'].update(physical_device=2),lambda x:x['execution']['input'].update(location='cpu'),lambda x:x.update(official_returns=0),lambda x:x.update(calls=2)]:
            bad=copy.deepcopy(valid);mutate(bad)
            with self.assertRaises(RuntimeError):b.validate_evidence(bad,n)
    def test_outside_exact_six_scope_keeps_original_strict_rule(self):
        r=ROWS[4];e=raw(r);n='tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[1-2-cuda:0]'
        with self.assertRaises(RuntimeError):b.selected_events(n,e['before'],e['early_history'])
        self.assertNotIn('tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_chunked_accumulation',b.TARGET_VISIBLE_SAMPLER_NODES)
if __name__=='__main__':unittest.main(verbosity=2)
