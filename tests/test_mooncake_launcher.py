"""Authentication and exact-source contracts; no model, GPU, or real credentials."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mooncake_launcher', ROOT / 'tools/prepare_mooncake_launcher.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def local_model(tmp_path):
    model = tmp_path / 'local model'
    model.mkdir()
    (model / 'config.json').write_text('{"model_type":"qwen3"}')
    return model


def test_local_mode_never_reads_credentials_or_constructs_hub_client(tmp_path):
    class NoCredentials:
        def get(self, key):
            raise AssertionError('Local mode must not read a token')
    def no_client():
        raise AssertionError('Local mode must not contact the Hub')
    assert launcher.check_model(str(local_model(tmp_path)), environ=NoCredentials(), api_factory=no_client) == 'local'


@pytest.mark.parametrize('config', [None, 'not json', '[]'])
def test_incomplete_local_config_is_not_authentication_bypass(tmp_path, config):
    model = tmp_path / 'model';model.mkdir()
    if config is not None:
        (model / 'config.json').write_text(config)
    with pytest.raises(launcher.AdmissionError, match='config.json'):
        launcher.check_model(str(model), environ={})


def test_missing_local_path_is_not_treated_as_hub_repo(tmp_path):
    with pytest.raises(launcher.AdmissionError, match='existing model directory'):
        launcher.check_model(str(tmp_path / 'missing'), environ={})


def test_remote_missing_token_fails_before_hub_access():
    with pytest.raises(launcher.AdmissionError, match='requires HF_TOKEN'):
        launcher.check_model('org/model', environ={}, api_factory=lambda: pytest.fail('network before token'))


def test_remote_checks_identity_and_repository_with_same_credential():
    # This opaque marker is only passed to an in-process fake Hub client.
    # It is never an environment token, network credential or launcher input.
    marker = object();calls = []
    class Hub:
        def whoami(self, *, token):calls.append(('whoami', token))
        def model_info(self, *, repo_id, token):calls.append(('model_info', repo_id, token))
    assert launcher.check_model('org/model', environ={'HF_TOKEN': marker}, api_factory=Hub) == 'remote'
    assert calls == [('whoami', marker), ('model_info', 'org/model', marker)]


@pytest.mark.parametrize('stage', ['identity', 'repository'])
def test_remote_rejects_failed_authentication_or_access_without_leaking_exception(stage):
    calls = []
    class Hub:
        def whoami(self, **kwargs):
            calls.append('identity')
            if stage == 'identity':raise ValueError('private response details')
        def model_info(self, **kwargs):
            calls.append('repository');raise ValueError('private response details')
    with pytest.raises(launcher.AdmissionError, match='authentication or model access failed') as caught:
        launcher.check_model('org/model', environ={'HF_TOKEN': object()}, api_factory=Hub)
    assert 'private response details' not in str(caught.value)
    assert calls == (['identity'] if stage == 'identity' else ['identity', 'repository'])


def test_prepare_changes_only_auth_function_and_keeps_original_proxy(tmp_path):
    output = tmp_path / 'run'
    manifest = launcher.prepare(output)
    original = (launcher.SOURCE_DIR / 'run_mooncake_connector.sh').read_text()
    adapted = (output / 'run_mooncake_connector.sh').read_text()
    assert adapted.replace(launcher.ADAPTED_CHECK, launcher.original_check(original), 1) == original
    assert (output / 'mooncake_connector_proxy.py').read_bytes() == (launcher.SOURCE_DIR / 'mooncake_connector_proxy.py').read_bytes()
    assert manifest['kind'] == 'adapter_prepared_launcher_not_original_official_acceptance'
    subprocess.run(['bash', '-n', str(output / 'run_mooncake_connector.sh')], check=True)
    with pytest.raises(FileExistsError):launcher.prepare(output)


def test_changed_original_is_rejected_without_generating_files(tmp_path):
    source = tmp_path / 'source';source.mkdir()
    for name in launcher.SOURCE_HASHES:
        (source / name).write_bytes((launcher.SOURCE_DIR / name).read_bytes() + b'\n')
    output = tmp_path / 'run'
    with pytest.raises(launcher.AdmissionError, match='Pinned Mooncake source differs'):
        launcher.prepare(output, source)
    assert not output.exists()


def test_output_inside_source_checkout_is_rejected():
    with pytest.raises(launcher.AdmissionError, match='outside the source checkout'):
        launcher.prepare(ROOT / 'not-a-run-directory')


@pytest.mark.parametrize('local', [True, False])
def test_real_generated_shell_admission_stops_before_gpu_or_models(tmp_path, local):
    output = tmp_path / 'run';launcher.prepare(output)
    model = str(local_model(tmp_path)) if local else 'org/model'
    bin_dir = tmp_path / 'bin';bin_dir.mkdir()
    marker = tmp_path / 'gpu-check-invoked'
    # Empty GPU inventory ends the real shell before imports, traps or launch.
    gpu_tool = bin_dir / 'nvidia-smi'
    gpu_tool.write_text('#!/bin/sh\nprintf "%s,%s\\n" "$HF_HUB_OFFLINE" "$TRANSFORMERS_OFFLINE" > "$ADMISSION_GPU_MARKER"\n')
    gpu_tool.chmod(0o700)
    env = os.environ.copy()
    for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'BASH_ENV', 'ENV', 'SHELLOPTS', 'PYTHONPATH'):
        env.pop(key, None)
    env.update(MODEL=model, CUDA_VISIBLE_DEVICES='', ADMISSION_GPU_MARKER=str(marker),
               PATH=str(bin_dir)+os.pathsep+str(Path(sys.executable).parent)+':/usr/bin:/bin')
    proc = subprocess.run(['bash', str(output / 'run_mooncake_connector.sh')], env=env,
                          text=True, capture_output=True, timeout=15)
    assert proc.returncode == 1
    assert marker.exists() is local
    assert 'Launching disaggregated serving' not in proc.stdout
    assert not list(output.glob('*.log'))
    if local:
        assert 'prerequisite passed: local model' in proc.stdout
        assert marker.read_text() == '1,1\n'
    else:
        assert 'requires HF_TOKEN' in proc.stderr
