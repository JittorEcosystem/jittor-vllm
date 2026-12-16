"""Host supervision/receiving of the unmodified official HTTP client only."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import traceback


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def process(pid):
    root = Path('/proc') / str(pid)
    words = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, uid=root.stat().st_uid, parent_pid=int(words[1]), session_id=int(words[3]), start_ticks=int(words[19]), argv=(root / 'cmdline').read_bytes().decode().split('\0')[:-1])


def decode_repr(node):
    if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, type(None)):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [decode_repr(value) for value in node.elts]
    if isinstance(node, ast.Dict):
        return {decode_repr(k): decode_repr(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = decode_repr(node.operand)
        assert type(value) in (int, float)
        return -value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.args:
        assert node.func.id in {'Completion', 'CompletionChoice', 'Logprobs', 'CompletionUsage', 'PromptTokensDetails', 'CompletionTokensDetails'}
        assert all(value.arg is not None for value in node.keywords)
        names = [value.arg for value in node.keywords]
        assert len(names) == len(set(names))
        return dict(__type__=node.func.id, **{value.arg: decode_repr(value.value) for value in node.keywords})
    raise AssertionError('unrecognized original Completion repr; never eval output')


def receive_original_client(text):
    candidates = [line for line in text.splitlines() if line.startswith('Completion(')]
    assert len(candidates) == 1, 'one original nonstream completion required'
    parsed = decode_repr(ast.parse(candidates[0], mode='eval').body)
    assert parsed['__type__'] == 'Completion' and parsed['object'] == 'text_completion'
    assert type(parsed['id']) is str and type(parsed['model']) is str
    choices = parsed['choices']
    assert type(choices) is list and len(choices) == 2, 'original n=2'
    assert [value['index'] for value in choices] == [0, 1]
    observed_tokens = 0
    for choice in choices:
        assert choice['__type__'] == 'CompletionChoice'
        assert type(choice['text']) is str and choice['finish_reason'] in ('stop', 'length', 'content_filter')
        logs = choice['logprobs']
        assert type(logs) is dict and logs['__type__'] == 'Logprobs'
        assert all(type(logs[key]) is list for key in ('tokens', 'token_logprobs', 'top_logprobs', 'text_offset'))
        assert len({len(logs[key]) for key in ('tokens', 'token_logprobs', 'top_logprobs', 'text_offset')}) == 1
        assert logs['tokens'] and choice['text'], 'actual original inference output is empty'
        observed_tokens += len(logs['tokens'])
        choice['actual_top_logprobs_decoded_key_counts'] = [len(value) for value in logs['top_logprobs']]
        assert all(type(value) is dict and 0 < len(value) <= 4 for value in logs['top_logprobs']), 'source-bound original logprobs=3 gives at most4 decoded keys; duplicates may merge'
    usage = parsed['usage']
    assert usage['__type__'] == 'CompletionUsage'
    assert type(usage['completion_tokens']) is int and usage['completion_tokens'] == observed_tokens and observed_tokens > 0
    assert type(usage['prompt_tokens']) is int and usage['prompt_tokens'] > 0
    assert usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens']
    parsed['actual_token_counts'] = dict(per_choice=[len(choice['logprobs']['tokens']) for choice in choices], completion=observed_tokens, prompt=usage['prompt_tokens'], total=usage['total_tokens'])
    return dict(original_raw_sha256=hashlib.sha256(candidates[0].encode()).hexdigest(), completion=parsed, original_n=2, original_logprobs=3, max_tokens_override_added=False)


def validate_frozen_core(core, config):
    assert core['path'] == config['core_file'] and core['sha256'] == config['core_sha256']
    assert core['stamp_path'] == config['core_stamp'] and core['stamp_sha256'] == config['core_stamp_sha256']
    assert core['source_current'] is True and core['backend'] == 'acl'


def service_identity(evidence, config, live=True):
    assert evidence['phase'] == 'original_service_worker_verified'
    assert type(evidence['api_parent_pid']) is int
    reports = evidence['workers']
    assert type(reports) is list and len(reports) == 1
    report = reports[0]
    assert report['parent_pid'] == evidence['api_parent_pid'] and report['session'] == evidence['session']
    assert report['pid'] != report['parent_pid'] and report['guard_pid'] == report['pid']
    assert report['uid'] == config['uid'] and report['start_method'] == 'spawn'
    assert report['physical_backend'] == 'acl' and report['frontend'] == 'jittor'
    assert report['fallback_count'] == report['fallback_baseline'] == 0
    assert report['acl_mapping']['physical_device'] == 2 and report['acl_mapping']['user_device'] == 0
    validate_frozen_core(report['core_identity'], config)
    if live:
        api = process(evidence['api_parent_pid'])
        child = process(report['pid'])
        assert api['uid'] == child['uid'] == config['uid']
        assert api['parent_pid'] == os.getpid() and api['session_id'] == api['pid']
        assert api['argv'] == config['worker_command'], 'exact owned API command'
        assert child['parent_pid'] == api['pid']
        assert child['start_ticks'] == report['start_ticks'] and api['start_ticks'] == report['parent_start_ticks']
        return api, child
    return report


def cleanup_failed_client(config, output, record, api):
    """Persist the original failure before a single SIGINT to an exact owned API."""
    assert record['status'] == 'FAIL_ORIGINAL_HTTP_CLIENT'
    dump(output / 'ORIGINAL_HTTP_CLIENT_FAILURE_BEFORE_SHUTDOWN.json', record)
    if api is None:
        record['failure_shutdown'] = dict(status='NO_VERIFIED_API_NO_SIGNAL')
        return
    try:
        assert api['uid'] == config['uid'] == os.getuid(), 'failed client API owner mismatch'
        assert api['parent_pid'] == os.getpid() and api['session_id'] == api['pid'], 'failed client API parent/session mismatch'
        assert api['argv'] == config['worker_command'], 'failed client exact API command mismatch'
        assert process(api['pid']) == api, 'failed client API identity changed; no signal permitted'
        os.kill(api['pid'], signal.SIGINT)
        record['failure_shutdown'] = dict(status='SIGINT_EXACT_OWN_API_AFTER_FAILED_CLIENT', api=api)
    except Exception as error:
        record['failure_shutdown'] = dict(status='REFUSED_NO_SIGNAL', error_type=type(error).__name__, error=str(error))


def run_client_then_shutdown(config, output, record, stop):
    # Called in a Host thread alongside the unchanged bounded original API worker.
    deadline = time.monotonic() + config['http_startup_timeout_seconds']
    api = None
    try:
        path = Path(config['environment']['JITTOR_VLLM_SERVE_EVIDENCE'])
        while not path.exists():
            if stop.is_set():
                raise RuntimeError('original API ended before startup evidence')
            if time.monotonic() >= deadline:
                raise TimeoutError('original service evidence was not produced')
            time.sleep(.5)
        evidence = read(path)
        api, child = service_identity(evidence, config)
        # Real readiness query, not a fabricated server; only before original client.
        while True:
            try:
                with socket.create_connection(('127.0.0.1', 8000), timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('original server not listening')
                assert process(api['pid']) == api
                time.sleep(.5)
        completed = []
        client_env = {key: value for key, value in os.environ.items()
                      if not key.startswith(('JITTOR', 'JT_', 'B2_')) and key not in ('PYTHONPATH', 'PYTHONHOME')}
        client_env.update(JITTOR_TORCH_SHIM='0', PYTHONDONTWRITEBYTECODE='1',
                          HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          VLLM_PLUGINS='', NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
        for client in config['official_pooling_clients']:
            client_path = Path(client['path'])
            assert hashlib.sha256(client_path.read_bytes()).hexdigest() == client['sha256']
            destination = output / ('official-' + client['kind'])
            destination.mkdir(mode=0o700)
            command = [config['native_client_python'], '-I', '-B',
                       config['native_client_observer'], '--entry', str(client_path),
                       '--sha256', client['sha256'], '--kind', client['kind'], '--output', str(destination)]
            command += ['--expected-model', config['expected_response_model']]
            with (destination / 'stdout').open('x') as stdout, (destination / 'stderr').open('x') as stderr:
                result = subprocess.run(command, env=client_env, cwd=destination,
                    stdout=stdout, stderr=stderr, timeout=config['http_client_timeout_seconds'])
            row = dict(kind=client['kind'], official_source=str(client_path),
                       original_sha256=client['sha256'], exit_code=result.returncode, command=command)
            record.setdefault('actual_client_attempts', []).append(row)
            assert result.returncode == 0, 'unchanged original pooling client failed: ' + client['kind']
            receipt = read(destination / 'ORIGINAL_CLIENT_NATIVE_RECEIPT.json')
            assert receipt['status'] == 'PASS_UNCHANGED_ORIGINAL_CLIENT_NATIVE_DECODE'
            assert receipt['actual_original_requests']['requests'] == client['requests']
            assert receipt['Core_loads'] == receipt['extra_HTTP_requests'] == 0
            row['receipt'] = receipt
            row['original_stdout_path'] = str(destination / 'stdout')
            row['original_stdout_sha256'] = hashlib.sha256((destination / 'stdout').read_bytes()).hexdigest()
            row['original_decoded_shapes_stdout'] = [line for line in (destination / 'stdout').read_text().splitlines() if 'torch.Size(' in line]
            completed.append(row)
        expected_kinds=['matryoshka'] if config.get('jina_original_workflow') is True else ['ordinary','base64','bytes']
        expected_requests=1 if expected_kinds==['matryoshka']else 46
        assert [value['kind'] for value in completed] == expected_kinds
        assert sum(value['receipt']['actual_original_requests']['requests'] for value in completed) == expected_requests
        record.update(received=dict(original_entries=completed, original_embedding_requests=expected_requests),
                      service_evidence=evidence, initial_api=api, initial_engine=child)
        record['before_shutdown_api'] = process(api['pid'])
        assert record['before_shutdown_api'] == api, 'API identity changed; no signal permitted'
        assert process(child['pid']) == child
        dump(output / 'ORIGINAL_CLIENT_AND_PRE_SHUTDOWN.json', record)
        os.kill(api['pid'], signal.SIGINT)
        record['intentional_shutdown_signal'] = 'SIGINT_EXACT_OWN_API_AFTER_ORIGINAL_CLIENT'
        record['status'] = 'ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED'
    except BaseException as error:
        record.update(status='FAIL_ORIGINAL_HTTP_CLIENT', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        cleanup_failed_client(config, output, record, api)
    finally:
        dump(output / 'ORIGINAL_HTTP_CLIENT_AND_SHUTDOWN_REQUEST.json', record)


def load_native_validator():
    path = Path(__file__).resolve().with_name('jina_native_launch_observation.py')
    spec = importlib.util.spec_from_file_location('exact_pooling_native_validator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.validate_receipt.__code__.co_filename).resolve() == path, 'native validator function source mismatch'
    return module.validate_receipt


def verify_native_contract(config):
    validator = load_native_validator()
    verifier = validator.__globals__['verify_binding_sources']
    assert Path(verifier.__code__.co_filename).resolve() == Path(__file__).resolve().with_name('jina_native_launch_observation.py')
    return verifier(config.get('native_submission_profile', 'jina_encoder_original'))


def validate_complete(config, output, process_receipt, record):
    assert record['status'] == 'ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED'
    assert process_receipt['normal_exit'] and process_receipt['process_exit_code'] == 0
    assert not process_receipt['forced_signals'] and not process_receipt['session_closeout']['remaining_live_processes']
    evidence = record['service_evidence']
    report = service_identity(evidence, config, live=False)
    starts = [read(p) for p in sorted(output.glob('engine-spawn-*.startup.json'))]
    finals = [read(p) for p in sorted(output.glob('engine-spawn-*.final.json'))]
    assert len(starts) == len(finals) == 1
    start, final = starts[0], finals[0]
    observed = read(output / ('engine-spawn-%s.pre-final-state.json' % final['identity']['pid']))
    assert observed['identity'] == final['identity'] == start
    assert observed['state'] == final['state']
    assert observed['state_differences'] == final['state_differences'] == []
    assert (observed['observed_state_canonical'] == observed['bootstrap_state_canonical']
            == final['observed_state_canonical'] == final['bootstrap_state_canonical'])
    assert final['status'] == 'PASS_ACTUAL_ENGINE_FINAL'
    assert final['identity'] == start
    assert final['events'] == dict(bootstrap_calls=1, bootstrap_returns=1, process_returns=1, process_exit_code=0)
    state = final['state']
    assert start['pid'] == state['pid'] == report['pid'] and start['uid'] == state['uid'] == report['uid']
    assert start['start_ticks'] == state['start_ticks'] == report['start_ticks']
    assert state['session'] == report['session'] == evidence['session']
    assert state['parent_pid'] == report['parent_pid'] == evidence['api_parent_pid']
    assert state['parent_start_ticks'] == report['parent_start_ticks']
    validate_frozen_core(state['core_identity'], config)
    final_core = final['native']
    assert final_core['Core_loaded'] is True and final_core['core_file'] == config['core_file'] and final_core['core_sha256'] == config['core_sha256']
    assert final_core['fallback_final'] == 0 and final_core['source_current'] is True and final_core['backend'] == 'acl'
    assert not list(output.glob('engine-spawn-*.identity-error.json')) and not list(output.glob('engine-spawn-*.startup-refused.json'))
    if config.get('expected_response_model') == 'jinaai/jina-embeddings-v3' or config.get('native_submission_profile') == 'qwen3_pooling_original_http':
        validate_receipt = load_native_validator()
        required = 1 if config.get('jina_original_workflow') is True else 92
        validate_receipt(final['jina_native_submission'],start['pid'],required)
    return dict(status='ORIGINAL_SERVE_AND_ORIGINAL_CLIENT_COMPLETE', client=record, engine_final=final, additional_generation_calls=0, additional_private_RPC_calls=0)
