"""Host view control flow with real NumPy aliases and opaque native holders.

The native C descriptor is an explicit unit-test boundary, not a Jittor view
or model PASS. Source/descriptor refusals are tested separately.
"""
import gc
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from _support.paths import compat_source
from jittor.compat.transaction import InstallTransaction
from jittor_vllm import acl_host_storage as host, buffers
from test_acl_doctor import provider_wheel  # noqa: F401


@pytest.fixture
def view_inputs(monkeypatch):
    monkeypatch.setenv('JT_BACKEND', 'acl')
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM', 'acl')
    class Holder:
        placement_backend = 0
        device = 'cpu'
        dtype = 'torch.int32'
        _location = 'cpu'
        def __init__(self):
            self.owner = np.arange(6, dtype=np.int32).reshape(2, 3).copy()
            self.calls = []
        @property
        def shape(self):
            return self.owner.shape
        @property
        def data(self):
            raise AssertionError('Do not read the Torch .data property')
        def sync(self):
            self.calls.append('sync')
        def location(self):
            return self._location
        def data_ptr(self):
            return self.owner.__array_interface__['data'][0]
        def stride(self):
            return tuple(s // self.owner.dtype.itemsize for s in self.owner.strides)
    value = Holder()
    class Descriptor:
        def __get__(self, tensor, native_type):
            tensor.calls.append('public-base-data')
            return tensor.owner.view()
    descriptor = Descriptor()
    jt = NS(Var=Holder)
    torch = NS(Tensor=Holder)
    monkeypatch.setitem(sys.modules, 'jittor', jt)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(host, '_public_descriptor', lambda *args: descriptor)
    return NS(value=value, jt=jt, torch=torch, descriptor=descriptor, Holder=Holder)


def test_view_is_real_numpy_alias_with_no_copy_or_torch_data(view_inputs):
    v = view_inputs.value
    array = host.host_array(v)
    assert np.shares_memory(array, v.owner) and not array.flags.owndata
    array[0, 1] = 91
    assert v.owner[0, 1] == 91
    v.owner[1, 2] = 42
    assert array[1, 2] == 42
    assert v.calls == ['sync', 'public-base-data', 'sync']


def test_retained_numpy_fixture_view_and_reacquisition_after_rebind(view_inputs):
    # NumPy-owned fixture lifetime only. The native exact-allocation lease is
    # established by pinned C source, not exercised by this opaque holder.
    v = view_inputs.value
    old_owner = weakref.ref(v.owner)
    old = host.host_array(v)
    v.owner = np.full((2, 3), 8, dtype=np.int32)
    new = host.host_array(v)
    assert not np.shares_memory(old, new)
    del v, view_inputs
    gc.collect()
    assert old_owner() is not None and old[0, 0] == 0 and new[0, 0] == 8
    old[0, 0] = 19
    assert new[0, 0] == 8


@pytest.mark.parametrize('fault', ['device', 'backend', 'residency', 'readonly', 'copy',
                                  'shape', 'dtype', 'stride', 'pointer', 'drift'])
def test_incorrect_or_copied_view_is_rejected(view_inputs, monkeypatch, fault):
    v, desc = view_inputs.value, view_inputs.descriptor
    original = type(desc).__get__
    if fault == 'device':
        v.device = 'npu:0'
    elif fault == 'backend':
        v.placement_backend = 2
    elif fault == 'residency':
        v._location = 'device'
    else:
        def produce(self, tensor, native_type):
            array = original(self, tensor, native_type)
            if fault == 'readonly':
                array.flags.writeable = False
            elif fault == 'copy':
                array = array.copy()
            elif fault == 'shape':
                array = array.reshape(6)
            elif fault == 'dtype':
                tensor.dtype = 'torch.float32'
            elif fault == 'stride':
                monkeypatch.setattr(tensor, 'stride', lambda: (99, 1))
            elif fault == 'pointer':
                array = np.zeros_like(array).view()
            elif fault == 'drift':
                tensor.owner = tensor.owner.copy()
            return array
        monkeypatch.setattr(type(desc), '__get__', produce)
    with pytest.raises(RuntimeError, match='CPU|shared storage'):
        host.host_array(v)


@pytest.mark.parametrize('backend,platform', [('cuda', 'cuda'), ('cuda', 'acl'), ('acl', 'cuda')])
def test_helper_refuses_non_explicit_acl(view_inputs, monkeypatch, backend, platform):
    monkeypatch.setenv('JT_BACKEND', backend)
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM', platform)
    with pytest.raises(RuntimeError, match='explicit ACL'):
        host.host_array(view_inputs.value)


def test_public_descriptor_rejects_python_property_even_with_owner_metadata(monkeypatch):
    import jittor as jt
    import torch
    from jittor.compat import torch as domain
    monkeypatch.setattr(domain, 'namespace_owner', lambda module: jt, raising=False)
    monkeypatch.setattr(jt, 'core', NS(Var=jt.Var), raising=False)
    monkeypatch.setattr(jt.Var, 'data', property(lambda self: np.arange(1)), raising=False)
    with pytest.raises(RuntimeError, match='Core descriptor'):
        host._public_descriptor(jt, torch, torch.Tensor())


@pytest.mark.parametrize('fault', ['namespace', 'native_same_as_torch', 'subclass', 'core_type'])
def test_owner_and_native_lineage_mismatch_refused(monkeypatch, fault):
    import jittor as jt
    import torch
    from jittor.compat import torch as domain
    monkeypatch.setattr(domain, 'namespace_owner', lambda module: None if fault == 'namespace' else jt, raising=False)
    monkeypatch.setattr(jt, 'core', NS(Var=object if fault == 'core_type' else jt.Var), raising=False)
    if fault == 'native_same_as_torch':
        monkeypatch.setattr(jt, 'Var', torch.Tensor)
    value = type('Foreign', (torch.Tensor,), {})() if fault == 'subclass' else torch.Tensor()
    with pytest.raises(RuntimeError, match='independent'):
        host._public_descriptor(jt, torch, value)


@pytest.fixture
def source_contract(tmp_path, monkeypatch):
    import shutil
    root = compat_source().parent
    for relative in host.SOURCE_GUARDS:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
    module = tmp_path / '__init__.py'
    module.write_text('')
    monkeypatch.setattr(host.metadata, 'version', lambda name: '2.0.2')
    compiler = NS(has_acl=True, build_config=NS(backend='acl'), core_build_is_current=lambda: True)
    backend = ModuleType('jittor')
    backend.__file__ = str(module)
    backend.compiler = compiler
    return NS(jt=backend, root=tmp_path)


def test_pinned_native_lease_source_contract(source_contract):
    host._verify_core_sources(source_contract.jt)


@pytest.mark.parametrize('fault', [None, 'manifest', 'version', 'duplicate', 'source',
                                  'record', 'escape', 'stale_core'])
def test_private_native_source_layout(source_contract, provider_wheel, monkeypatch, fault):
    v = source_contract
    for key in ('JT_BACKEND', 'JITTOR_VLLM_PLATFORM'):
        monkeypatch.setenv(key, 'acl')
    monkeypatch.setenv('JITTOR_VLLM_ACL_PRIVATE_GENERATOR', '1')
    monkeypatch.setattr(host, 'PRIVATE_SOURCE_GUARDS', host.SOURCE_GUARDS)
    site, info = provider_wheel('jittor', {
        'jittor/' + rel: (v.root / rel).read_bytes() for rel in host.SOURCE_GUARDS})
    package = v.root / 'python/jittor'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    v.jt.__file__ = str(package / '__init__.py')
    egg = package.parent / 'jittor.egg-info'
    egg.mkdir()
    (egg / 'PKG-INFO').write_text('Name: jittor\nVersion: 2.0.2\n')
    (egg / 'SOURCES.txt').write_text('python/jittor/__init__.py\n' + '\n'.join(host.SOURCE_GUARDS) + '\n')
    if fault == 'manifest': (egg / 'SOURCES.txt').write_text('other.py\n')
    elif fault == 'version': (egg / 'PKG-INFO').write_text('Name: jittor\nVersion: 2.0.3\n')
    elif fault == 'duplicate':
        other = egg.with_name('other.egg-info'); other.mkdir()
        (other / 'PKG-INFO').write_text((egg / 'PKG-INFO').read_text())
    elif fault == 'source': (v.root / next(iter(host.SOURCE_GUARDS))).write_text('changed')
    elif fault == 'record': (info / 'RECORD').write_text('')
    elif fault == 'escape':
        path = v.root / next(iter(host.SOURCE_GUARDS))
        external = v.root.parent / (v.root.name + '-external')
        external.write_bytes(path.read_bytes()); path.unlink(); path.symlink_to(external)
    elif fault == 'stale_core': v.jt.compiler.core_build_is_current = lambda: False
    if fault:
        with pytest.raises(RuntimeError): host._verify_core_sources(v.jt)
    else:
        host._verify_core_sources(v.jt)
        monkeypatch.setenv('JITTOR_VLLM_ACL_PRIVATE_GENERATOR', '0')
        with pytest.raises(FileNotFoundError): host._verify_core_sources(v.jt)


@pytest.mark.parametrize('fault', ['version', 'source', 'stale_core', 'cuda', 'no_acl', 'escape'])
def test_native_lease_source_and_core_drift_refused(source_contract, monkeypatch, tmp_path, fault):
    v = source_contract
    if fault == 'version':
        monkeypatch.setattr(host.metadata, 'version', lambda name: '2.0.3')
    elif fault in ('source', 'escape'):
        path = v.root / next(iter(host.SOURCE_GUARDS))
        if fault == 'source':
            path.write_bytes(path.read_bytes() + b'\n')
        else:
            external = tmp_path.parent / (tmp_path.name + '-outside')
            external.write_bytes(path.read_bytes())
            path.unlink()
            path.symlink_to(external)
    elif fault == 'stale_core':
        v.jt.compiler.core_build_is_current = lambda: False
    elif fault == 'cuda':
        v.jt.compiler.build_config.backend = 'cuda'
    elif fault == 'no_acl':
        v.jt.compiler.has_acl = False
    with pytest.raises(RuntimeError, match='versions|source changed|current ACL'):
        host._verify_core_sources(v.jt)


@pytest.mark.parametrize('field,tensor_name', list(buffers._INPUT_BATCH_HOST_ARRAYS.items()))
def test_all_input_batch_fields_use_same_shared_view_dispatch(view_inputs, field, tensor_name):
    batch = NS(**{tensor_name: view_inputs.value})
    prop = buffers._host_array_property(tensor_name)
    array = prop.fget(batch)
    array[...] = 4
    prop.fset(batch, 7)
    assert np.all(array == 7) and np.shares_memory(array, view_inputs.value.owner)


def test_cpu_gpu_buffer_opt_in_and_reacquisition(view_inputs):
    class Buffer:
        pass
    module = NS(CpuGpuBuffer=Buffer)
    tx = InstallTransaction('CPU buffer view routing')
    tx.acquire()
    try:
        assert buffers.patch_cpu_gpu_buffer(module)
    finally:
        tx.release()
    try:
        buffer = Buffer()
        buffer.cpu = view_inputs.value
        with pytest.raises(AttributeError):
            _ = buffer.np
        buffer.np = object()  # Original constructor opt-in; snapshot is ignored.
        assert np.shares_memory(buffer.np, buffer.cpu.owner)
        old = buffer.np
        buffer.cpu.owner = np.zeros((2, 3), dtype=np.int32)
        assert not np.shares_memory(old, buffer.np)
    finally:
        tx.rollback()


def test_cuda_dispatch_preserves_original_property(monkeypatch):
    monkeypatch.setenv('JT_BACKEND', 'cuda')
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM', 'cuda')
    sentinel = object()
    assert buffers._host_storage_array(NS(data=sentinel)) is sentinel


def test_prompt_helper_writes_the_returned_storage(view_inputs, monkeypatch):
    class Batch:
        pass
    module = NS(InputBatch=Batch, PIN_MEMORY=False)
    tx = InstallTransaction('Prompt helper host storage')
    tx.acquire()
    try:
        assert buffers.patch_input_batch_host_arrays(module)
    finally:
        tx.release()
    try:
        batch = Batch()
        batch.num_reqs = 2
        batch.vocab_size = 32
        tokens = view_inputs.Holder()
        tokens.owner[:] = [[4, 5, 6], [8, 9, 10]]
        lengths = view_inputs.Holder()
        lengths.owner = np.array([3, 2], dtype=np.int32)
        batch.token_ids_cpu_tensor = tokens
        batch.num_prompt_tokens_cpu_tensor = lengths
        def empty(shape, *, device, dtype, pin_memory):
            assert device == 'cpu' and not pin_memory
            result = view_inputs.Holder()
            result.owner = np.empty(shape, dtype=np.int64)
            result.dtype = 'torch.int64'
            return result
        monkeypatch.setattr(view_inputs.torch, 'empty', empty, raising=False)
        monkeypatch.setattr(view_inputs.torch, 'int64', 'int64', raising=False)
        result = batch._make_prompt_token_ids_cpu_tensor()
        np.testing.assert_array_equal(result.owner, [[4, 5, 6], [8, 9, 32]])
        batch.num_reqs = 0
        with pytest.raises(ValueError, match='zero-size'):
            batch._make_prompt_token_ids_cpu_tensor()
    finally:
        tx.rollback()
