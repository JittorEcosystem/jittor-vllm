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
