#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare a reviewable Mooncake launcher copy; never edit the pinned originals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'upstream/vllm/examples/disaggregated/mooncake_connector'
SOURCE_HASHES = {
    'run_mooncake_connector.sh': 'fc83fe720becd8aaf1251615c2b63c69c34dcc174fdea7efe80ea5164f65d325',
    'mooncake_connector_proxy.py': 'f8dd08a4548c2b32464e5dab67aa2a5d8925f5e9caed6403c83e888f509fdd51',
}
ADAPTED_CHECK = '''check_hf_token() {
    python3 ./check_mooncake_auth.py check "$MODEL" || exit 1
    if [[ -d "$MODEL" ]]; then
        # A local-model launch must not resolve secondary resources from the Hub.
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
    fi
}

'''


class AdmissionError(Exception):
    """A safe, credential-free explanation of a failed launch prerequisite."""


def check_model(model, *, environ=None, api_factory=None):
    """Local config admission, or authenticated remote repository access.

    Token values never appear in return values or exceptions. Local mode does
    not read them at all. Authentication is not model execution validation.
    """
    path = Path(model)
    if path.is_dir():
        try:
            config = json.loads((path / 'config.json').read_text())
        except (OSError, ValueError):
            raise AdmissionError('Local model requires a readable JSON config.json.') from None
        if not isinstance(config, dict):
            raise AdmissionError('Local model config.json must contain an object.')
        return 'local'
    if path.exists() or model.startswith(('/', './', '../', '~')):
        raise AdmissionError('Local model path is not an existing model directory.')
    environ = os.environ if environ is None else environ
    token = environ.get('HF_TOKEN')
    if not token:
        raise AdmissionError('Remote model requires HF_TOKEN through the process environment.')
    try:
        if api_factory is None:
            from huggingface_hub import HfApi
            api_factory = HfApi
        api = api_factory()
        api.whoami(token=token)
        api.model_info(repo_id=model, token=token)
    except Exception:
        # Do not relay third-party exceptions: they may contain request data.
        raise AdmissionError('Hugging Face authentication or model access failed; check credentials, permissions and connectivity.') from None
    return 'remote'


def original_check(script):
    start = script.index('check_hf_token() {\n')
    end = script.index('check_num_gpus() {\n', start)
    return script[start:end]


def prepare(output, source_dir=SOURCE_DIR):
    originals = {name: (source_dir / name).read_bytes() for name in SOURCE_HASHES}
    if any(hashlib.sha256(data).hexdigest() != SOURCE_HASHES[name]
           for name, data in originals.items()):
        raise AdmissionError('Pinned Mooncake source differs; review the version before preparing a launcher.')
    script = originals['run_mooncake_connector.sh'].decode()
    guard = original_check(script)
    adapted = script.replace(guard, ADAPTED_CHECK, 1)
    output = Path(output).resolve()
    # Never create logs or generated launchers inside the immutable snapshot.
    if output == ROOT or ROOT in output.parents:
        raise AdmissionError('Choose a fresh output directory outside the source checkout.')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run_mooncake_connector.sh').write_text(adapted)
    (output / 'mooncake_connector_proxy.py').write_bytes(originals['mooncake_connector_proxy.py'])
    (output / 'check_mooncake_auth.py').write_bytes(Path(__file__).read_bytes())
    manifest = {
        'kind': 'adapter_prepared_launcher_not_original_official_acceptance',
        'source_sha256': SOURCE_HASHES,
        'changed_function': 'check_hf_token',
        'changes': 'Local model directory/config admission without token; local offline mode; authenticated remote identity and model access.',
        'model_compute_KV_proxy_and_benchmark_unchanged': True,
        'cleanup_unchanged_requires_process_isolation': True,
        'outputs_sha256': {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                           for name in ('run_mooncake_connector.sh', 'mooncake_connector_proxy.py', 'check_mooncake_auth.py')},
    }
    (output / 'launcher_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('check', help='Check model authentication only; no GPU or model initialization').add_argument('model')
    commands.add_parser('prepare', help='Create an explicitly adapted copy, without starting it').add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == 'check':
            mode = check_model(args.model)
            print('Mooncake authentication prerequisite passed: ' + mode + ' model.')
        else:
            prepare(args.output_dir)
            print('Prepared an Adapter candidate, not an original-official PASS: ' + str(args.output_dir.resolve()))
            print('Before execution, isolate the original process-group/global-pkill cleanup and admit GPU/transport resources.')
    except (AdmissionError, OSError) as error:
        # OSError messages contain filesystem paths, never credential values.
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
