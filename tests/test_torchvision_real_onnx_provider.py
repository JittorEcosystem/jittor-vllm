"""Host guard tests; fixture providers never enter framework namespaces."""
import hashlib
import importlib.machinery
import types
import pytest
from jittor_vllm import torchvision_onnx as boundary

@pytest.fixture
def providers(tmp_path, monkeypatch):
    compiler = types.SimpleNamespace(__file__=str(tmp_path/'compiler.py'))
    provider = types.SimpleNamespace(__file__=str(tmp_path/'onnx.py'))
    for module, source in ((compiler,b'registration fixture\n'), (provider,b'export fixture\n')):
        from pathlib import Path
        Path(module.__file__).write_bytes(source)
    compiler._api_onnx_register_custom_op_symbolic = lambda *args: None
    provider.export = lambda *args: None
    public = types.SimpleNamespace(export=provider.export,
        register_custom_op_symbolic=compiler._api_onnx_register_custom_op_symbolic)
    monkeypatch.setattr(boundary,'IMPLEMENTED_COMPILER_SHA256',hashlib.sha256(b'registration fixture\n').hexdigest(),raising=False)
    monkeypatch.setattr(boundary,'IMPLEMENTED_ONNX_SHA256',hashlib.sha256(b'export fixture\n').hexdigest(),raising=False)
    return public,compiler,provider


def test_reviewed_real_provider_preserves_registration_route(providers):
    assert boundary._provider_mode(*providers) == 'implemented'

@pytest.mark.parametrize('change',['export','registration','compiler_source','onnx_source','missing_registration'])
def test_changed_real_provider_rejected(providers,change):
    public,compiler,provider=providers
    if change == 'export': public.export=lambda *args: None
    elif change == 'registration': public.register_custom_op_symbolic=lambda *args: None
    elif change == 'missing_registration': del public.register_custom_op_symbolic
    else:
        from pathlib import Path
        target=compiler if change=='compiler_source' else provider
        with Path(target.__file__).open('ab') as stream:stream.write(b'# changed\n')
    with pytest.raises(boundary.UnsupportedOnnxImport):boundary._provider_mode(*providers)


def test_original_loader_is_returned_for_reviewed_provider(monkeypatch,tmp_path):
    path=tmp_path/'__init__.py';path.write_text('original=1\n')
    loader=importlib.machinery.SourceFileLoader('torchvision',str(path))
    spec=importlib.machinery.ModuleSpec('torchvision',loader,origin=str(path),is_package=True)
    monkeypatch.setattr(boundary,'_require_integration',lambda:'implemented')
    monkeypatch.setattr(boundary.importlib.machinery.PathFinder,'find_spec',lambda *args:spec)
    checked=[]
    monkeypatch.setattr(boundary,'_check_original_sources',lambda name,filename:checked.append((name,filename)),raising=False)
    assert boundary.find_spec('torchvision') is spec
    assert spec.loader is loader
    assert checked == [('torchvision',str(path))]


def test_unreviewed_original_sources_rejected(monkeypatch,tmp_path):
    path=tmp_path/'__init__.py';path.write_text('unreviewed=1\n')
    loader=importlib.machinery.SourceFileLoader('torchvision',str(path))
    spec=importlib.machinery.ModuleSpec('torchvision',loader,origin=str(path),is_package=True)
    monkeypatch.setattr(boundary,'_require_integration',lambda:'implemented')
    monkeypatch.setattr(boundary.importlib.machinery.PathFinder,'find_spec',lambda *args:spec)
    with pytest.raises(boundary.UnsupportedOnnxImport,match='source'):
        boundary.find_spec('torchvision')


def test_unrelated_import_does_not_probe_provider(monkeypatch):
    monkeypatch.setattr(boundary,'_require_integration',lambda:pytest.fail('unrelated import'))
    assert boundary.find_spec('torchvision.transforms') is None

@pytest.mark.parametrize('bad',['owner','backend','distribution','module_version','vision_version','framework_version','inactive'])
def test_integration_guard_rejects_wrong_owner_or_version(providers,monkeypatch,bad):
    import builtins
    public,compiler,provider=providers
    jt=types.SimpleNamespace(__version__='2.0.2')
    torch=types.SimpleNamespace(onnx=public)
    owner=lambda value: jt if bad!='owner' else object()
    domain=types.SimpleNamespace(namespace_owner=owner,onnx=provider)
    versions={'vllm':'0.29.0+cpu','torchvision':boundary.TORCHVISION_VERSION}
    if bad=='distribution':versions['vllm']='0.30.0'
    if bad=='vision_version':versions['torchvision']='0.28.1'
    if bad=='framework_version':jt.__version__='2.0.3'
    def import_local(name,globals=None,locals=None,fromlist=(),level=0):
        if level: return types.SimpleNamespace(bootstrap=types.SimpleNamespace(_installed=bad!='inactive'))
        return {'jittor':jt,'torch':torch,'jittor.compat.torch':domain,
                'jittor.compat.torch.installers':types.SimpleNamespace(compiler=compiler)}[name]
    namespace=dict(boundary._require_integration.__globals__)
    namespace.update(__builtins__=dict(vars(builtins),__import__=import_local),
        metadata=types.SimpleNamespace(version=versions.__getitem__),
        sys=types.SimpleNamespace(modules={'vllm':types.SimpleNamespace(__version__='0.30.0' if bad=='module_version' else '0.29.0')}),
        selected=lambda:True,import_backend_selected=lambda value:bad!='backend')
    require=types.FunctionType(boundary._require_integration.__code__,namespace)
    with pytest.raises(boundary.UnsupportedOnnxImport):require()


@pytest.mark.parametrize('changed',['__init__.py','_autograd_registrations.py','_meta_registrations.py','ops/__init__.py','ops/_register_onnx_ops.py',None])
def test_full_original_source_guards(tmp_path,monkeypatch,changed):
    files={'__init__.py':'PACKAGE_SHA256','_autograd_registrations.py':'AUTOGRAD_SHA256',
           '_meta_registrations.py':'META_REGISTRATION_SHA256','ops/__init__.py':'SOURCE_SHA256',
           'ops/_register_onnx_ops.py':'REGISTRATION_SHA256'}
    for name,constant in files.items():
        source=('source for '+name).encode()
        p=tmp_path/name;p.parent.mkdir(exist_ok=True);p.write_bytes(source)
        monkeypatch.setattr(boundary,constant,hashlib.sha256(source).hexdigest())
    if changed:
        (tmp_path/changed).write_bytes(b'changed')
        with pytest.raises(boundary.UnsupportedOnnxImport,match='source'):
            boundary._check_original_sources('torchvision',str(tmp_path/'__init__.py'))
    else:boundary._check_original_sources('torchvision',str(tmp_path/'__init__.py'))
