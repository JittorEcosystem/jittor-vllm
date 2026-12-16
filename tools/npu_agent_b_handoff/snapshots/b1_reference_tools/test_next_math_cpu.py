"""Small executor-only boundary tests. Native ACL leaves are explicit CPU fixtures."""
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import basic_batch as p
import pooler_batch as scope
from test_pooler_batch_cpu import context_sources,compile_selected

@pytest.mark.parametrize('node',p.NEXT_NODES)
def test_fixed_original_profile_and_fresh_exact_event(node):
    p.check_sources();s=p.SPECS[node];tree=ast.parse(s['official'].read_text())
    parts=node.split('::')[1:];cls,fn=parts if len(parts)==2 else (None,parts[0].split('[')[0])
    body=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==cls).body if cls else tree.body
    assert any(isinstance(x,ast.FunctionDef) and x.name==fn for x in body)
    origin=ast.parse(s['implementation'].read_text());assert any(getattr(x,'lineno',None) in s['sites'] and isinstance(x,(ast.Return,ast.Assign)) for x in ast.walk(origin))
    raw='[Recent launch candidates] backend=acl device=0 stream=unknown; overwritten=0; unavailable_threads=0; unrecorded_origin_captures=0\n'
    h=lambda seq,site:raw+f'  seq={seq} stream=41 op=fused_op id=3 fused_ids=[1,2] python={site}'
    site=str(s['implementation'])+':'+str(s['sites'][0]);before=h(3,site);early=h(9,site)
    w=p.make_witness(node,before,early,123);p.validate_witness(w,node)
    assert w['selected'][0]['sequence']==9
    for wrong in [h(3,site),h(9,site+'9'),early.replace('backend=acl','backend=cpu'),early.replace('overwritten=0','overwritten=1')]:
        with pytest.raises(RuntimeError):p.selected_events(node,before,wrong)
    tamper=copy.deepcopy(w);tamper['selected'][0]['sequence']=88
    with pytest.raises(RuntimeError):p.validate_witness(tamper,node)

@pytest.mark.parametrize('fails',[False,True])
def test_original_public_default_restore_after_call(context_sources,fails):
    tm,fm,proxy,backend,sets=context_sources
    src=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/compat/torch/installers/core.py')
    env=dict(_misc_context=lambda:SimpleNamespace(),_set_install_flag=lambda *a:None,_restore_default_device_index=lambda ctx:None,_record_default_device=fm.set_default_device_spelling)
    compile_selected(src,{'set_default_device'},env);proxy.set_default_device=env['set_default_device']
    e=dict(restore_original_default_device=True)
    try:
        with scope.PublicDeviceScope(proxy,e):
            # Explicit metadata leaf for the original Sampler default change;
            # actual source-bound public setter handles restoration.
            fm.set_default_device_spelling('cuda:0')
            if fails:raise ValueError('original failure')
    except ValueError:assert fails
    assert fm.default_device()=='cpu' and e['device_context']['restored']
    assert e['device_context']['public_default_restore']['after_original_test'] and not sets

def test_bad_words_native_cpu_helper_and_legitimate_noop():
    import torch,importlib.util
    assert torch.version.cuda is None and 'jittor' not in sys.modules
    spec=importlib.util.spec_from_file_location('original_bad_words_cpu',p.BAD_WORDS);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    x=torch.full((1,8),0.01);mod.apply_bad_words(x,{0:[[1],[2,3]]},[[4,2]])
    assert x[0,1]==-float('inf') and x[0,3]==-float('inf') and x[0,0]!=-float('inf')
    y=torch.full((1,8),0.01);mod.apply_bad_words(y,{0:[[2,3]]},[[4,5]])
    assert torch.equal(y,torch.full((1,8),0.01))
