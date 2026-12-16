"""Bounded pure graph/native-report checks; no Jittor/Core import or math substitute."""
import ast,copy,hashlib
import pytest
import basic_batch as b

def debug(n,pointer=0):
    return b.parse_var_debug(f'Var({n}:1:0:0:i1:o1:s0:n0:g0,float32,,{pointer:x})[3,2]')

def evidence():
    node=b.COPY_POOL_NODES[0]
    # One actual CopyOp can own two output views: native count follows the
    # real producer group, never output/list length.
    proof=dict(input_boundary='original_provider_entry_graph_identity_not_claimed_allocation',added_tensor_work=False,added_sync=False,input_before=debug(1),input_after_original_rebind=debug(9),public_clone_calls=[dict(input=debug(1),output=debug(4),source=str(b.TOK_METHODS),line=69)],outputs_return={'output0':debug(6),'output1':debug(8)},outputs_execution={'output0':debug(6,0x1000),'output1':debug(8,0x1010)},return_graph=dict(nodes_info=[debug(1)['raw'],'Op(2:1:0:0:i1:o1:s0:g0,copy->4)',debug(4)['raw'],'Op(5:1:0:0:i1:o1:s0:g0,strided_view->6)',debug(6)['raw'],'Op(7:1:0:0:i1:o1:s0:g0,strided_view->8)',debug(8)['raw']],inputs=[[],[0],[1],[2],[3],[2],[5]]),copy_node_ids=[2])
    identity=dict(stage='graph',role='input',owner='jittor.Var',tensor_origin={'contract_matches':True},device='npu:0',placement_backend=2,device_id=0,location='none',dtype='torch.float32',shape=[3,2],sdk_mapping_scope='authenticated_runtime_mapping',sdk_mapping=dict(backend='acl',api_device_type='cuda',user_device=0,physical_device=3,runtime_masked=True))
    e=dict(copy_proof=proof,current_original_input_snapshot=identity,witness={'selected':[{'operation':'copy','sequence':9,'site':str(b.TOK_METHODS)+':69'}]})
    return node,e

def seal(e):
    p=e['copy_proof'];p.pop('sha256',None)
    before,after=p['input_before'],p['input_after_original_rebind']
    if 'input_mutation_identity' not in p:p['input_mutation_identity']='VAR_REBOUND' if before['var_id']!=after['var_id'] else ('SAME_VAR_SAME_STORAGE' if before['pointer']==after['pointer'] else 'SAME_VAR_STORAGE_CHANGED')
    p['sha256']=hashlib.sha256(b.canonical(p)).hexdigest()

def test_one_actual_copy_group_with_two_output_views():
    node,e=evidence();seal(e);b.validate_copy_proof(e,node)
    assert len(e['witness']['selected'])==1 and len(e['copy_proof']['outputs_return'])==2

@pytest.mark.parametrize('fault',['wrong_ancestor','clone_not_copy','wrong_count','unallocated_output','wrong_mutation_observation','debug_mismatch','wrong_site','missing_output','graph_alias'])
def test_reject_unproved_copy_even_after_reseal(fault):
    node,e=evidence();p=e['copy_proof']
    if fault=='wrong_ancestor':p['return_graph']['inputs'][1]=[]
    elif fault=='clone_not_copy':e['witness']['selected'][0]['operation']='clone'
    elif fault=='wrong_count':e['witness']['selected']*=2
    elif fault=='unallocated_output':p['outputs_execution']['output0']=debug(6,0)
    elif fault=='wrong_mutation_observation':p['input_mutation_identity']='INVENTED'
    elif fault=='debug_mismatch':p['input_before']['var_id']=99
    elif fault=='wrong_site':p['public_clone_calls'][0]['line']=70
    elif fault=='missing_output':p['outputs_return'].pop('output1')
    elif fault=='graph_alias':p['return_graph']['nodes_info'][1]=p['return_graph']['nodes_info'][1].replace('copy','clone')
    seal(e)
    with pytest.raises((RuntimeError,KeyError)):b.validate_copy_proof(e,node)

def test_original_sources_and_zero_after_provider_call():
    tree=ast.parse(b.TEST_METHODS.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='TestAllPool')
    impl=ast.parse(b.TOK_METHODS.read_text());target=next(x for x in impl.body if isinstance(x,ast.ClassDef) and x.name=='AllPool');forward=next(x for x in target.body if isinstance(x,ast.FunctionDef) and x.name=='forward')
    for node in b.COPY_POOL_NODES:
        spec=b.SPECS[node];fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==node.split('::')[-1].split('[')[0])
        out_line=next(x.lineno for x in fn.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='out' for t in x.targets))
        assert any(isinstance(x,ast.Call) and ast.unparse(x.func)=='hidden.zero_' and x.lineno>out_line for x in ast.walk(fn))
        assert any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='clone' and x.lineno in spec['sites'] for x in ast.walk(forward))
        assert spec['compute_ops']==('copy',)

def test_official_storage_preserving_zero_allows_same_var():
    node,e=evidence();e['copy_proof']['input_after_original_rebind']=debug(1);seal(e);b.validate_copy_proof(e,node)
    assert e['copy_proof']['input_mutation_identity']=='SAME_VAR_SAME_STORAGE'
