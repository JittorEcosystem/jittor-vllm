"""Small new-path checks only; native CPU/math and declared metadata leaves.

No Jittor/Core import, device calls, original test edits, or ACL PASS claims.
"""
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType
import pytest
from test_pooler_batch_cpu import context_sources, compile_selected, original_cpu_sources, HEADER
import pooler_batch as p
import basic_batch as b

@pytest.mark.parametrize('node',b.LIST_METHOD_NODES[:2])
def test_actual_list_original_assertions_and_passive_roles(context_sources,monkeypatch,node):
    torch,ns=original_cpu_sources();tm,fm,proxy,backend,sets=context_sources
    mod=ModuleType('vllm.model_executor.layers.pooler.activations');mod.__file__=str(b.ACT);mod.__dict__.update(ns)
    monkeypatch.setitem(sys.modules,'vllm.model_executor.layers.pooler.activations',mod)
    public=b.public_context_modules;monkeypatch.setattr(b,'public_context_modules',lambda target:public(proxy))
    cls,fn=node.split('::')[1:];item=SimpleNamespace(nodeid=node,obj=getattr(ns[cls](),fn))
    def snapshot(value,observation,stage):
        assert type(value) is torch.Tensor and str(value.device)=='cpu'
        return dict(stage=stage,owner='jittor.Var',tensor_origin={'contract_matches':True},device='npu:0',location='none' if stage=='graph' else 'device',placement_backend=2,device_id=0,shape=list(value.shape),dtype=str(value.dtype),sdk_mapping_scope='authenticated_runtime_mapping',sdk_mapping=dict(backend='acl',api_device_type='cuda',user_device=0,physical_device=3,runtime_masked=True))
    count=[0]
    def history():
        count[0]+=1
        return HEADER+f'\n  seq={3 if count[0]==1 else 9} stream=42 op=fused_op id=0 fused_ids=[13,2] python={b.ACT}:{b.SPECS[node]["sites"][0]}'
    observer=b.BasicObserver(item,snapshot,{},history)
    with torch.device('cpu'),p.PublicDeviceScope(proxy,observer.e):
        sys.setprofile(observer.observe);sys.settrace(observer.trace)
        try:item.obj()
        finally:sys.setprofile(None);sys.settrace(None)
    observer.complete()
    assert set(observer.e['execution'])=={'input0','input1','output0','output1'}
    assert observer.e['assertion_counts']=={str(k):b.SPECS[node]['assertion_repeat'] for k in observer.assertions}
    observer.e['assertion_counts'][str(observer.assertions[-1])]-=1
    with pytest.raises(RuntimeError,match='iterations'):observer.complete()
    assert not sets

class MetadataTensor:
    device='cpu';placement_backend=0;device_id=-1;shape=[2];dtype='torch.int64'
    def location(self):return 'cpu'

@pytest.mark.parametrize('fault',[None,'original_exception','wrong_source','wrong_device','wrong_backend'])
def test_actual_public_cpu_scope_restores_and_rejects(context_sources,monkeypatch,fault):
    tm,fm,proxy,backend,sets=context_sources
    ns=dict(torch=proxy,PoolingCursor=object,PoolingMetadata=object,PoolingParams=object,PoolingStates=object)
    compile_selected(b.TEST_METHODS,{'_CPU','_make_pooling_cursor','_make_metadata','TestLastPool'},ns)
    item=SimpleNamespace(obj=ns['TestLastPool']().test_extracts_last_token)
    def origin(t):return {'contract_matches':True}
    origin.__code__=origin.__code__.replace(co_filename=str(b.ROOT/'tools/run_upstream_tests.py') if fault!='wrong_source' else '/wrong/runner.py')
    def snapshot(*args):raise AssertionError('No ACL Tensor snapshot/compute in Host helper scope')
    snapshot.__globals__['npu_tensor_origin_snapshot']=origin
    monkeypatch.setitem(sys.modules,'torch',proxy)
    with p.PublicDeviceScope(proxy,{}):
        if fault=='wrong_source':
            with pytest.raises(RuntimeError,match='provenance'):b.HostMetadataScope(item,tm,fm,{},snapshot)
            return
        scope=b.HostMetadataScope(item,tm,fm,{},snapshot)
        frame=SimpleNamespace(f_code=ns['_make_metadata'].__code__,f_locals={'device':tm.device('cuda:0' if fault=='wrong_device' else 'cpu')})
        if fault=='wrong_device':
            with pytest.raises(RuntimeError,match='CPU argument'):scope.observe(frame,'call',None)
            assert str(tm.active_device_context())=='cuda:0';return
        scope.observe(frame,'call',None);assert fm._placement_request(backend,None)==(0,0)
        assert str(tm.active_device_context())=='cpu'
        tensor=MetadataTensor()
        if fault=='wrong_backend':tensor.placement_backend=2
        meta=SimpleNamespace(prompt_lens=tensor,pooling_cursor=SimpleNamespace(**{k:tensor for k in ('prompt_lens_cpu','seq_lens_cpu','num_scheduled_tokens_cpu','first_token_indices_gpu','last_token_indices_gpu')}))
        if fault=='wrong_backend':
            with pytest.raises(RuntimeError,match='Host placement'):scope.observe(frame,'return',meta)
        else:
            scope.observe(frame,'return',None if fault=='original_exception' else meta)
            if fault=='original_exception':
                with pytest.raises(RuntimeError,match='helper complete'):scope.complete()
            else:scope.complete()
        assert str(tm.active_device_context())=='cuda:0' and fm._placement_request(backend,None)==(2,0)
    assert tm.active_device_context() is None and not sets

def test_exact_new_operation_sites():
    import ast
    for node in b.LIST_METHOD_NODES[2:]:
        spec=b.SPECS[node];tree=ast.parse(spec['implementation'].read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==spec['provider'])
        fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==spec['method'])
        expected='hidden_states[pooling_cursor.last_token_indices_gpu]' if spec['provider']=='LastPool' else 'segment_sums / prompt_lens.unsqueeze(1)'
        assert any(isinstance(x,ast.Return) and x.lineno==spec['sites'][0] and ast.unparse(x.value)==expected for x in fn.body)
