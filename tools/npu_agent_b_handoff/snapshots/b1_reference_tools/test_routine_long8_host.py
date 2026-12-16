"""Exact original long RoPE parameter/source acceptance; no collection or runtime import."""
import hashlib,json,sys
from pathlib import Path
T=Path(__file__).resolve().parent;BASE=T.parents[2];NEW=T.parents[1]
def audit(event,args):
 if event=='import'and str(args[0]).split('.')[0]in {'jittor','jittor_core','torch','torch_npu','acl','vllm'}:raise RuntimeError(('FORBIDDEN_RUNTIME',args[0]))
 if event=='subprocess.Popen':raise RuntimeError('No subprocess required in source-only long8 validation')
sys.addaudithook(audit);sys.path.insert(0,str(T));import basic_batch as b
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
nodes=json.loads((NEW/'SELECTED_NODES.json').read_text())['nodes'];old16=json.loads((BASE/'routine-shared-resume-20261207/SELECTED_NODES.json').read_text())['nodes']
expected=[f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{d}-None-{h}-17-8192-5-{shape}-False]'for shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape')for h in (80,120)for d in (0,1)]
assert nodes==expected and len(nodes)==8 and b.validate_routine_fullhead_scope(nodes)and b.validate_routine_fullhead_scope(old16);b.check_sources()
rows=[]
for node in nodes:
 s=b.SPECS[node];c=s['callspec'];dtype=c['dtype'];expected_dtype={r:('torch.int32'if r=='positions'else dtype)for r in s['roles']}
 assert s['role_dtypes']==expected_dtype and s['sites']==[97]and s['required_assertion_lines']==[108,115]and c['rotary_dim']is None and c['seq_len']==8192 and c['head_size']in(80,120)and c['use_key']is True and c['is_neox_style']is False
 assert s['implementation']==s['provider_code_source']==b.R112_LAYERS and b.SOURCES[str(b.R112_LAYERS)]==b.R112_LAYERS_SHA256
 rows.append(dict(node=node,callspec=c,roles=s['roles'],role_dtypes=s['role_dtypes'],original_assertions=s['required_assertion_lines'],ACL_source_site=s['sites']))
negative=[]
for name,invalid in [('empty',[]),('duplicate',[nodes[0],nodes[0]]),('reverse',nodes[::-1]),('wrong_head',[nodes[0].replace('-80-17-','-96-17-')]),('wrong_seq',[nodes[0].replace('-8192-5-','-11-5-')]),('wrong_neox',[nodes[0][:-6]+'True]']),('wrong_key',[nodes[0].replace('[True-','[False-')])]:
 try:b.validate_routine_fullhead_scope(invalid)
 except RuntimeError:negative.append(name)
 else:raise AssertionError('invalid original scope accepted: '+name)
ledger=BASE.parent/'npu-test-coordination-20261118/OFFICIAL_NODE_RESULTS.json';j=json.loads(ledger.read_text());assert not set(nodes)&{r['node']for r in j['current_NPU_results']}
print(json.dumps(dict(status='PASS_HOST_SOURCE_EXACT_LONG8_ONLY',selected=rows,negative_cases_rejected=negative,prior_sixteen_scope_preserved=True,ledger=dict(path=str(ledger),sha256=sha(ledger),current_distinct=len(j['current_NPU_results']),selection_intersection=[]),official_test=dict(path=str(b.ROPE_TEST),sha256=sha(b.ROPE_TEST)),product_source=dict(path=str(b.R112_LAYERS),sha256=b.R112_LAYERS_SHA256),Core_loads=0,Core_builds=0,ACL_Runtime_calls=0,NPU_queries=0,collect_only=False),indent=2))
