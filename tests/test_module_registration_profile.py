"""Actual artifact/source qualification; no Tensor or device capability claim."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from jittor_vllm import acl_installation as api, acl_scope, runtime


def test_registration_source_is_part_of_exact_framework_contract():
    root = Path(os.environ['JITTOR_VLLM_TEST_META_SOURCE'])
    source = root / '_core/module.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == api.META_SOURCE_SHA256['jittor/_core/module.py']
    assert api.COMMIT == acl_scope.FRAMEWORK_COMMIT


def test_parent_archive_cannot_masquerade_as_registration_fix():
    origin = {'url': 'https://github.com/Jittor/jittor/archive/3b97c9c653a21d3382e9a88d6749883bd74cb792.tar.gz', 'archive_info': {}}
    dist = SimpleNamespace(read_text=lambda name: json.dumps(origin))
    with pytest.raises(runtime.PrerequisiteError, match='exact approved'):
        api._origin(dist, 'jittor')


@pytest.mark.parametrize('role', ['jittor', 'jittor-compat'])
def test_changed_local_package_is_refused(role, tmp_path):
    path = tmp_path / 'changed.whl'
    path.write_bytes(b'not-the-approved-framework-artifact')
    origin = {'url': path.as_uri(), 'archive_info': {}}
    dist = SimpleNamespace(read_text=lambda name: json.dumps(origin))
    with pytest.raises(runtime.PrerequisiteError, match='exact approved'):
        api._origin(dist, role)


@pytest.mark.parametrize('relative', [
    'jittor/backends/acl/include/acl_runtime.h',
    'jittor/backends/acl/include/ascendc_launch_capture_source.h',
    'jittor/backends/acl/kernels/native/base_op_acl.cc',
    'jittor/backends/acl/src/acl_fused_ascendc.cc',
    'jittor/backends/acl/src/backend.cc',
    'jittor/_runtime/introspection.py',
    'jittor/src/core/exec_runner.cc',
    'jittor/src/runtime/launch_diagnostics.cc',
    'jittor/src/runtime/launch_diagnostics.h',
])
def test_launch_capture_runtime_is_part_of_installed_source_contract(relative):
    from importlib.metadata import distribution
    # Read the normally installed distribution; never import the native runtime.
    source = Path(distribution('jittor').locate_file(relative))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == api.META_SOURCE_SHA256[relative]
    assert len(api.META_SOURCE_SHA256) == 38


@pytest.mark.parametrize('commit', [
    '0a23c2410cf3571e15200466b4caf4019f90d8cf',
    '242b11e8b4f5e4ad56ccf9387ca50534044b72d4',
    'a2e9e772b63964c43b405cb9f8cb9415fb5516e1',
])
def test_pre_capture_candidate_origin_is_refused(commit):
    origin = {'url': 'https://github.com/Jittor/jittor/archive/' + commit + '.tar.gz'}
    dist = SimpleNamespace(read_text=lambda name: json.dumps(origin))
    with pytest.raises(runtime.PrerequisiteError, match='exact approved'):
        api._origin(dist, 'jittor')
