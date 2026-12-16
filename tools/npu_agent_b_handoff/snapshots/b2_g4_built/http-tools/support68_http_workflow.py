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

# The isolated controller loads this file by spec, without adding tools to
# sys.path. Resolve the real sibling explicitly, independently of global imports.
_budget_path = Path(__file__).resolve().with_name('http_receiver_contract.py')
_budget_spec = importlib.util.spec_from_file_location('exact_http_receiver_budget', _budget_path)
_budget_module = importlib.util.module_from_spec(_budget_spec)
_budget_spec.loader.exec_module(_budget_module)
client_budget = _budget_module.client_budget
assert Path(client_budget.__code__.co_filename).resolve() == _budget_path, 'HTTP budget helper source mismatch'


def verify_native_contract(config):
    """Source-only Support68 binding; never invoke the Support11 attention proof."""
    path = Path(__file__).resolve().with_name('support68_step_trace.py')
    spec = importlib.util.spec_from_file_location('exact_support68_trace_contract', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    binding=module.verify_contract(config)
    sdk=Path(__file__).resolve().with_name('run_original_completion_timed.py')
    spec=importlib.util.spec_from_file_location('exact_original_sdk_passive_timing',sdk)
    timing=importlib.util.module_from_spec(spec);spec.loader.exec_module(timing)
    timing.verify_binding(config)
    return binding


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
    assert report['acl_mapping']['physical_device'] == config['physical_device'] and report['acl_mapping']['user_device'] == 0
    if config.get('support3_original_clients') or config.get('support4_original_batch_chat'):
        # SDK logical ID is not the masked user ordinal; real CANN translation on this bound card is user0 -> logical1 -> physical1.
        assert report['acl_mapping']['runtime_masked'] is True and report['acl_mapping']['backend'] == 'acl'
        assert type(report['acl_mapping']['logical_device']) is int
        assert report['acl_mapping']['logical_device'] == config['expected_logical_device'] == 1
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
        phase_event(output,record,'exact_own_API_SIGINT_intent')
        os.kill(api['pid'], signal.SIGINT)
        record['failure_shutdown'] = dict(status='SIGINT_EXACT_OWN_API_AFTER_FAILED_CLIENT', api=api)
    except Exception as error:
        record['failure_shutdown'] = dict(status='REFUSED_NO_SIGNAL', error_type=type(error).__name__, error=str(error))


def phase_event(output,record,phase,**fields):
    # Diagnostic I/O cannot hide the original error or prevent exact-own cleanup.
    try:
        path=output/'HTTP_PHASE_TIMELINE.jsonl'
        if not record.get('phase_timeline_started'):
            with path.open('x'):pass
            record['phase_timeline_started']=True
        event=dict(phase=phase,wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),
                   boottime_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME),**fields)
        with path.open('a')as stream:stream.write(json.dumps(event)+'\n')
        record.setdefault('passive_phases',[]).append(event)
    except Exception as error:
        record.setdefault('phase_observer_errors',[]).append(dict(type=type(error).__name__,error=str(error)))


def run_client_then_shutdown(config, output, record, stop):
    # Called in a Host thread alongside the unchanged bounded original API worker.
    deadline = time.monotonic() + config['http_startup_timeout_seconds']
    api = None
    try:
        phase_event(output,record,'startup_wait_begin')
        path = Path(config['environment']['JITTOR_VLLM_SERVE_EVIDENCE'])
        while not path.exists():
            if stop.is_set():
                raise RuntimeError('original API ended before startup evidence')
            if time.monotonic() >= deadline:
                raise TimeoutError('original service evidence was not produced')
            time.sleep(.5)
        evidence = read(path)
        api, child = service_identity(evidence, config)
        phase_event(output,record,'original_service_identity_verified')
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
        phase_event(output,record,'original_tcp_ready')
        client_path = Path(config['official_client'])
        assert hashlib.sha256(client_path.read_bytes()).hexdigest() == config['official_client_sha256']
        source_contract = config['http_process_contract']
        serving_source = Path(source_contract['original_completion_serving_source'])
        assert hashlib.sha256(serving_source.read_bytes()).hexdigest() == source_contract['original_completion_serving_sha256']
        tree = ast.parse(client_path.read_bytes())
        request = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'create' and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == 'completions']
        assert len(request) == 1
        keywords = {value.arg: value.value for value in request[0].keywords}
        assert ast.literal_eval(keywords['n']) == 2 and ast.literal_eval(keywords['logprobs']) == 3
        assert ast.literal_eval(keywords['echo']) is False
        assert ast.literal_eval(keywords['prompt']) == 'A robot may not injure a human being'
        assert 'max_tokens' not in keywords, 'no max_tokens override added'
        record['source_verified_original_request'] = dict(n=2, logprobs=3, prompt='A robot may not injure a human being', echo=False, max_tokens_override=False, client_sha256=config['official_client_sha256'])
        assert config['worker_command'][-2:] == ['--config', str(Path(config['worker_command'][-1]))]
        command = [config['worker_command'][0], '-I', '-B', str(Path(__file__).with_name('run_original_completion_timed.py')), '--config', str(config['worker_command'][-1])]
        with (output / 'original-client.stdout').open('x') as stdout, (output / 'original-client.stderr').open('x') as stderr:
            budget = client_budget(config, api['start_ticks'], clock_ticks=os.sysconf('SC_CLK_TCK'), now_boot_seconds=time.clock_gettime(time.CLOCK_BOOTTIME))
            record['applied_client_budget'] = budget
            phase_event(output,record,'original_client_begin',B_outer_budget_seconds=budget['timeout_seconds'],SDK_read_timeout_seconds=600,SDK_default_max_retries=2)
            result = subprocess.run(command, env=config['environment'], cwd=output, stdout=stdout, stderr=stderr, timeout=budget['timeout_seconds'])
        record.update(client_command=command, client_exit_code=result.returncode, service_evidence=evidence, initial_api=api, initial_engine=child)
        phase_event(output,record,'original_client_exit',exit_code=result.returncode)
        timing_path=output/'SDK_ORIGINAL_CALL_TIMING.json'
        if timing_path.exists():
            timing=read(timing_path)
            record['SDK_timing_receipt']=dict(path=str(timing_path),sha256=hashlib.sha256(timing_path.read_bytes()).hexdigest())
            record['SDK_actual_call_counts']=timing['counts']
            record['original_SDK_exception']=timing['original_exception']
            assert timing['source_errors']==[], 'actual original SDK frame identity/defaults changed'
        else:record['SDK_actual_call_counts']='NOT_OBSERVED_NO_RECEIPT; never infer SDK0 from controller retries0'
        record['subsequent_high_level_request']='NOT_APPLICABLE; no second high-level completion is issued'

        assert result.returncode == 0, 'original client failed'
        record['received'] = receive_original_client((output / 'original-client.stdout').read_text())
        assert record['received']['completion']['model'] == config['expected_response_model'], 'original served model changed'
        record['before_shutdown_api'] = process(api['pid'])
        assert record['before_shutdown_api'] == api, 'API identity changed; no signal permitted'
        assert process(child['pid']) == child
        dump(output / 'ORIGINAL_CLIENT_AND_PRE_SHUTDOWN.json', record)
        phase_event(output,record,'exact_own_API_SIGINT_intent')
        os.kill(api['pid'], signal.SIGINT)
        record['intentional_shutdown_signal'] = 'SIGINT_EXACT_OWN_API_AFTER_ORIGINAL_CLIENT'
        record['status'] = 'ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED'
    except BaseException as error:
        record.update(status='FAIL_ORIGINAL_HTTP_CLIENT', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        phase_event(output,record,'original_client_or_startup_exception',error_type=type(error).__name__,error=str(error))
        cleanup_failed_client(config, output, record, api)
    finally:
        dump(output / 'ORIGINAL_HTTP_CLIENT_AND_SHUTDOWN_REQUEST.json', record)


class OriginalHTTPClientFailure(AssertionError):
    """The original client failed; successful response fields are unavailable."""
    def __init__(self, record):
        timing = record.get('HTTPX_timing')
        original = timing.get('original_exception') if isinstance(timing, dict) else None
        self.evidence = dict(status=record.get('status'), error_type=record.get('error_type'),
            error=record.get('error'), traceback=record.get('traceback'),
            client_exit_code=record.get('client_exit_code'),
            original_exception=original, HTTPX_timing=timing,
            completed_cases=record.get('cases'), client_commands=record.get('client_commands'))
        super().__init__('Original HTTP client did not complete: ' + json.dumps(self.evidence, sort_keys=True))


def require_completed_client(record):
    """Reject incomplete receipts before accessing any workflow success fields.

    This is an additional rejection gate, never a replacement for response,
    source, Core, fallback, process or original numerical validation.
    """
    assert isinstance(record, dict), 'HTTP client receipt must be an object'
    if record.get('status') == 'FAIL_ORIGINAL_HTTP_CLIENT':
        raise OriginalHTTPClientFailure(record)
    assert record.get('status') == 'ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED', 'HTTP client completion receipt missing'
    if 'client_exit_code' in record:
        assert record['client_exit_code'] == 0, 'HTTP client successful exit receipt missing'


def validate_complete(config, output, process_receipt, record):
    require_completed_client(record)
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
    return dict(status='ORIGINAL_SERVE_AND_ORIGINAL_CLIENT_COMPLETE', client=record, engine_final=final, additional_generation_calls=0, additional_private_RPC_calls=0)
