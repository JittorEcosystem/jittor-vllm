"""Only bounded B observer state/context checks; metadata leaves are declared CPU doubles, not ACL evidence."""
import ast,sys
from types import SimpleNamespace
import pytest
from test_pooler_batch_cpu import context_sources,compile_selected
from test_pooler_list_metadata_cpu import MetadataTensor
import basic_batch as b
import pooler_batch as p

@pytest.mark.parametrize('mode',['two_passes','missing_second','third_call','original_exception'])
def test_two_original_helper_calls_restore(context_sources,monkeypatch,mode):
    tm,fm,proxy,backend,sets=context_sources
    ns=dict(torch=proxy,PoolingCursor=object,PoolingMetadata=object,PoolingParams=object,PoolingStates=object)
    compile_selected(b.TEST_METHODS,{'_CPU','_make_pooling_cursor','_make_metadata','TestLastPool'},ns)
    item=SimpleNamespace(obj=ns['TestLastPool']().test_extracts_last_token)
    def origin(t):return {'contract_matches':True}
    origin.__code__=origin.__code__.replace(co_filename=str(b.ROOT/'tools/run_upstream_tests.py'))
    def snapshot(*args):raise AssertionError('No ACL Tensor or compute in helper test')
    snapshot.__globals__['npu_tensor_origin_snapshot']=origin;monkeypatch.setitem(sys.modules,'torch',proxy)
    with p.PublicDeviceScope(proxy,{}):
        scope=b.HostMetadataScope(item,tm,fm,{},snapshot,expected_calls=2)
        frame=SimpleNamespace(f_code=ns['_make_metadata'].__code__,f_locals={'device':tm.device('cpu')})
        tensor=MetadataTensor();meta=SimpleNamespace(prompt_lens=tensor,pooling_cursor=SimpleNamespace(**{k:tensor for k in ('prompt_lens_cpu','seq_lens_cpu','num_scheduled_tokens_cpu','first_token_indices_gpu','last_token_indices_gpu')}))
        count=1 if mode=='missing_second' else 2
        for i in range(count):
            scope.observe(frame,'call',None);assert str(tm.active_device_context())=='cpu'
            scope.observe(frame,'return',None if mode=='original_exception' and i==1 else meta)
            assert str(tm.active_device_context())=='cuda:0'
        if mode in ('missing_second','original_exception'):
            with pytest.raises(RuntimeError,match='helper complete'):scope.complete()
        else:scope.complete();assert len(scope.rows['passes'])==2
        if mode=='third_call':
            with pytest.raises(RuntimeError,match='bounded original helper'):scope.observe(frame,'call',None)
            assert str(tm.active_device_context())=='cuda:0'
    assert tm.active_device_context() is None and not sets

def test_original_two_call_and_mixed_none_source_contract():
    tree=ast.parse(b.TEST_METHODS.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='TestAllPool')
    for node in b.MULTI_POOL_NODES:
        spec=b.SPECS[node];fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==node.split('::')[-1])
        assert sum(isinstance(x,ast.Call) and ast.unparse(x.func)=='pooler' for x in ast.walk(fn))==spec.get('provider_calls',1)
        assert sum(isinstance(x,ast.Call) and ast.unparse(x.func)=='_make_metadata' for x in ast.walk(fn))==spec.get('metadata_calls',1)
        if spec.get('provider_calls')==2:
            assert 'chunk1.zero_()' in ast.unparse(fn) and 'torch.equal(out2[0], expected)' in ast.unparse(fn)
            impl=ast.parse(b.TOK_METHODS.read_text());assert any(isinstance(x,ast.Call) and x.lineno==96 and ast.unparse(x.func)=='torch.concat' for x in ast.walk(impl))
        else:assert 'out[1] is None' in ast.unparse(fn) and spec['none_outputs']==(1,)
