"""Small file-only checks for the new pre-agreed batch verification boundary.

Temporary file contents model input identity, never a Core/device/Tensor.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('linear_packet_under_test',Path(__file__).with_name('projector_packet.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data) if isinstance(data,(dict,list)) else data)
    return str(path)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@pytest.fixture
def inputs(tmp_path,monkeypatch):
    lab=tmp_path/'lab';here=lab/'packet';executor=here/'executor';venv=lab/'venv';product=lab/'product'
    runner=save(executor/'tools/run_upstream_tests.py','runner')
    helper=save(executor/'tools/remaining_packet_binding.py','helper')
    original=save(executor/'upstream/test_official.py','original assertions')
    payload=save(venv/'site-packages/product.py','actual installed product')
    source_payload=save(product/'product.py','actual installed product')
    metadata=save(venv/'site-packages/product.dist-info/METADATA','metadata')
    cache=lab/'private-cache';core=save(cache/'core.so','frozen Core bytes');stamp=save(cache/'stamp.json','frozen stamp')
    admission=save(lab/'old-helper.py','original lock/admission helper')
    r14=save(lab/'old-supervisor.py','original safe supervisor')
    guard=save(lab/'probe-guard.py','exact two-stamp guard')
    before=save(here/'probe-before.json','exact before');after=save(here/'probe-after.json','exact after')
    save(here/'PROBE_REFRESH_POLICY.json',dict(guard_path=guard,before_snapshot=before,after_snapshot=after))
    save(here/'ACTUAL_INSTALLATION.json',dict(adapter_payload=[dict(path=payload,source=source_payload)],adapter_metadata_files={metadata:digest(metadata)}))
    source=dict(executor_worktree=str(executor),product_worktree=str(product),lab_root=str(lab),official_and_implementation_sources={original:digest(original)},batch_modules={'run_upstream_tests':dict(path=runner,sha256=digest(runner))},packet_binding_guard=dict(path=helper))
    source_path=save(here/'SOURCE_IDENTITY.json',source)
    config=dict(runner=runner,python_executable=str(venv/'bin/python'),source_identity=source_path,core_file=core,core_stamp=stamp,r14_controller=r14,admission_helpers=admission,cache_roots=[str(cache)])
    save(here/'RUN_CONFIG.json',config);save(here/'CORE_REUSE_AUDIT.json',{'stamp_sha256':digest(stamp)})
    archive=save(lab/'archive/old-evidence.json','historical sealed result')
    external=save(tmp_path/'external/runtime-library.so','native ABI dependency')
    paths=[str(x) for x in lab.rglob('*') if x.is_file()]+[external]
    manifest=dict(files=[dict(path=x,sha256=digest(x)) for x in paths])
    save(here/'RUN_MANIFEST.json',manifest);config['_manifest_sha256']=digest(here/'RUN_MANIFEST.json')
    monkeypatch.setattr(p,'HERE',here)
    return config,manifest,dict(runner=runner,payload=payload,original=original,archive=archive,external=external)

def test_actual_runtime_scoped_and_archived_tree_excluded(inputs):
    c,m,paths=inputs;selected={r['path'] for r in p.runtime_boundary_rows(c,m)}
    assert {paths[k] for k in ('runner','payload','original','external')}<=selected
    assert paths['archive'] not in selected

@pytest.mark.parametrize('key',['runner','payload','original'])
def test_runtime_mutation_refused_before_cache_or_device(inputs,key):
    c,m,paths=inputs;Path(paths[key]).write_text('unexpected change')
    with pytest.raises(AssertionError,match='runtime input changed'):p.verify_between_nodes(c)

def test_changed_manifest_refused_before_scope_parsing(inputs):
    c,m,_=inputs;Path(p.HERE/'RUN_MANIFEST.json').write_text('{}')
    with pytest.raises(AssertionError,match='frozen Manifest changed'):p.verify_between_nodes(c)

def test_missing_actual_dependency_cannot_shrink_scope(inputs):
    c,m,paths=inputs;bad=copy.deepcopy(m);bad['files']=[r for r in bad['files'] if r['path']!=paths['payload']]
    with pytest.raises(AssertionError,match='missing actual runtime'):p.runtime_boundary_rows(c,bad)

@pytest.mark.parametrize('fault',['foreign_node','extra_worker','extra_time','old_contract'])
def test_new_exact_scope_rejects_expansion(fault):
    c=dict(nodes=[dict(node='tests/model_executor/layers/test_pooler_heads.py::'+n) for n in ('TestClassifierPoolerHead::test_classifier','TestTokenClassifierPoolerHead::test_classifier','TestTokenEmbeddingPoolerHead::test_projector')],core_load_attempts=3,pooler_worker_attempts=3,batch_device_timeout_seconds=900,retries=0,core_build_attempts=0,environment={'JT_BUILD_NVCC_FLAGS':''},verification_contract='ONE_FULL_PRELOCK_BATCH_BOUNDARY_WITH_CRITICAL_NODE_BOUNDARIES_V1')
    p.validate_scope(c)
    if fault=='foreign_node':c['nodes'][0]['node']='already-passed-or-foreign'
    elif fault=='extra_worker':c['core_load_attempts']=4
    elif fault=='extra_time':c['batch_device_timeout_seconds']=901
    else:c['verification_contract']='old full-scan contract'
    with pytest.raises(AssertionError):p.validate_scope(c)
