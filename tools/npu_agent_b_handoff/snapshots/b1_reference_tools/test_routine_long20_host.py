"""Source-only twenty original long RoPE selector regression, without Runtime or collection."""
import hashlib,json,sys
from pathlib import Path
T=Path(__file__).resolve().parent;NEW=T.parents[1];BASE=T.parents[2]
def audit(event,args):
 if event=='import'and str(args[0]).split('.')[0]in {'jittor','jittor_core','torch','vllm','acl','torch_npu'}:raise RuntimeError(('FORBIDDEN_RUNTIME',args[0]))
 if event=='subprocess.Popen':raise RuntimeError('No subprocess required for exact profile/source check')
sys.addaudithook(audit);sys.path.insert(0,str(T));import basic_batch as b
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
nodes=json.loads((NEW/'SELECTED_NODES.json').read_text())['nodes'];false=json.loads((BASE/'routine-fullhead-long8-20261207/SELECTED_NODES.json').read_text())['nodes'];true=list(b.ROUTINE_NEOX_LONG_NODES)
assert len(false)==8 and len(true)==12 and nodes==false+true and len(set(nodes))==20 and b.validate_routine_fullhead_scope(nodes);b.check_sources()
old16=json.loads((BASE/'routine-shared-resume-20261207/SELECTED_NODES.json').read_text())['nodes'];assert b.validate_routine_fullhead_scope(old16)
rows=[]
for node in nodes:
 s=b.SPECS[node];c=s['callspec'];h=c['head_size'];width=h if c['rotary_dim']is None else c['rotary_dim'];q=[5,8192,17,h]
 assert s['roles']==dict(input=q,key=q,positions=[5,8192],cache=[8192,width],output0=q,output1=q)
 assert s['role_dtypes']=={r:('torch.int32'if r=='positions'else c['dtype'])for r in s['roles']}
 assert s['sites']==[97]and s['required_assertion_lines']==[108,115]and s['early_line']==114 and s['completed_assertion_line']==108 and s['compute_ops']==b.PRIOR_COMPUTE_OPS and s['original_reference_target']is True
 assert s['implementation']==s['provider_code_source']==b.R112_LAYERS and b.SOURCES[str(b.R112_LAYERS)]==b.R112_LAYERS_SHA256
 if node in true:
  template=node.replace('-17-8192-5-','-17-11-5-');old=b.SPECS[template];assert c==dict(old['callspec'],seq_len=8192)
  allowed={'semantic','callspec','roles','padded_original_shape','expected_query_stride'}
  assert {k:v for k,v in s.items()if k not in allowed}=={k:v for k,v in old.items()if k not in allowed}
  assert not(c['rotary_dim']is None and c['tensor_shape_fn']=='_get_batch_tensor_shape')
 else:template='PREVIOUS_FROZEN_LONG8_PROFILE'
 rows.append(dict(node=node,matching_short_template=template,callspec=c,roles=s['roles'],role_dtypes=s['role_dtypes']))
negative=[]
invalid=[('empty',[]),('duplicate',[nodes[0],nodes[0]]),('reverse',nodes[::-1]),('wrong_head',[nodes[8].replace('-80-17-','-96-17-')]),('wrong_rotary',[nodes[8].replace('-32-80-','-16-80-')]),('wrong_sequence',[nodes[8].replace('-8192-5-','-42-5-')]),('wrong_key',[nodes[8].replace('[True-','[False-')])]
for h in(80,120):
 for d in(0,1):invalid.append((f'excluded_fullhead_NeoX_batch_{h}_{d}',[f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{d}-None-{h}-17-8192-5-_get_batch_tensor_shape-True]']))
for name,scope in invalid:
 try:b.validate_routine_fullhead_scope(scope)
 except RuntimeError:negative.append(name)
 else:raise AssertionError(name+' accepted')
ledger=BASE.parent/'npu-test-coordination-20261118/OFFICIAL_NODE_RESULTS.json';j=json.loads(ledger.read_text());assert not set(nodes)&{r['node']for r in j['current_NPU_results']}
print(json.dumps(dict(status='PASS_HOST_EXACT_LONG20_SOURCE_AND_TEMPLATES',selected=rows,negative_cases_rejected=negative,prior_sixteen_scope_preserved=True,exact_eight_false_then_twelve_true=True,ledger=dict(path=str(ledger),sha256=sha(ledger),current_distinct=len(j['current_NPU_results']),selected_intersection=[]),official_test=dict(path=str(b.ROPE_TEST),sha256=sha(b.ROPE_TEST)),product_source=dict(path=str(b.R112_LAYERS),sha256=b.R112_LAYERS_SHA256),Core_loads=0,Core_builds=0,ACL_Runtime_calls=0,device_queries=0,collect_only=False),indent=2))
