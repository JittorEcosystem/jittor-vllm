"""Only new source/optional Host-role checks; no framework/Core or device."""
import ast
import sys
from types import SimpleNamespace
import pytest
from test_pooler_batch_cpu import context_sources,compile_selected
from test_pooler_list_metadata_cpu import MetadataTensor
import pooler_batch as p
import basic_batch as b

def test_three_exact_original_filter_origins_and_fixture():
    tree=ast.parse(b.TOK_METHODS.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='StepPool');fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward')
    assigns={x.lineno:ast.unparse(x) for x in ast.walk(fn) if isinstance(x,ast.Assign)}
    assert assigns[131]=='data = data[:, returned_token_ids]' and assigns[136]=='data = data[idx]'
    official=ast.parse(b.TEST_METHODS.read_text());testcls=next(x for x in official.body if isinstance(x,ast.ClassDef) and x.name=='TestStepPool')
    fixture=next(x for x in testcls.body if isinstance(x,ast.FunctionDef) and x.name=='_make_step_pool')
    assert any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='patch' and ast.literal_eval(x.args[0])=='vllm.model_executor.layers.pooler.tokwise.methods.get_current_vllm_config' for x in ast.walk(fixture))
    assert len(b.STEP_POOL_NODES)==3
    for node in b.STEP_POOL_NODES:
        spec=b.SPECS[node];test=next(x for x in testcls.body if isinstance(x,ast.FunctionDef) and x.name==node.split('::')[-1])
        assert spec['sites']==([131] if 'filters_by_returned' in test.name else [136])
        assert spec['list_outputs']==1 and spec['assertion_repeat']==1 and spec['host_metadata_token_ids']
        assert len([x for x in ast.walk(test) if isinstance(x,ast.Assert)])==2

@pytest.mark.parametrize('fault',[None,'missing','wrong_backend'])
def test_optional_original_token_metadata_cpu_scope(context_sources,monkeypatch,fault):
    tm,fm,proxy,backend,sets=context_sources
    ns=dict(torch=proxy,PoolingCursor=object,PoolingMetadata=object,PoolingParams=object,PoolingStates=object,StepPool=object)
    compile_selected(b.TEST_METHODS,{'_CPU','_make_pooling_cursor','_make_metadata','TestStepPool'},ns)
    item=SimpleNamespace(obj=ns['TestStepPool']().test_filters_by_step_tag_id)
    def origin(t):return {'contract_matches':True}
    origin.__code__=origin.__code__.replace(co_filename=str(b.ROOT/'tools/run_upstream_tests.py'))
    def snapshot(*args):raise AssertionError('Host metadata must not invoke ACL snapshot')
    snapshot.__globals__['npu_tensor_origin_snapshot']=origin
    monkeypatch.setitem(sys.modules,'torch',proxy)
    with p.PublicDeviceScope(proxy,{}):
        scope=b.HostMetadataScope(item,tm,fm,{},snapshot,True)
        frame=SimpleNamespace(f_code=ns['_make_metadata'].__code__,f_locals={'device':tm.device('cpu')})
        scope.observe(frame,'call',None)
        tensor=MetadataTensor();token=MetadataTensor()
        if fault=='wrong_backend':token.placement_backend=2
        meta=SimpleNamespace(prompt_lens=tensor,prompt_token_ids_cpu=(None if fault=='missing' else token),prompt_token_ids=token,pooling_cursor=SimpleNamespace(**{k:tensor for k in ('prompt_lens_cpu','seq_lens_cpu','num_scheduled_tokens_cpu','first_token_indices_gpu','last_token_indices_gpu')}))
        if fault:
            with pytest.raises(RuntimeError):scope.observe(frame,'return',meta)
        else:
            scope.observe(frame,'return',meta);scope.complete();assert len(scope.rows['tensors'])==8
        assert str(tm.active_device_context())=='cuda:0'
    assert tm.active_device_context() is None and not sets
