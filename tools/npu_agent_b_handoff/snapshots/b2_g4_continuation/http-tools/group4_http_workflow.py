"""Original Support4 five-request client over one genuine inherited service."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
def load(name):
    spec = importlib.util.spec_from_file_location('group4_' + name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
base = load('support68_http_workflow')
binding = load('group4_contract')
verify_native_contract = binding.contract

def receive(c, timing):
    proof = binding.contract(c)
    assert timing['status'] == 'PASS_PASSIVE_ORIGINAL_HTTPX_TIMING'
    assert timing['source_errors'] == [] and timing['original_exception'] is None
    assert (timing['main_calls'], timing['main_return_events'], timing['active_calls_at_exit']) == (1, 1, 0)
    assert timing['original_timeout_unchanged'] is True and timing['request_max_tokens_override_added'] is False
    assert timing['additional_HTTP_requests'] == timing['additional_device_calls'] == 0
    records = timing['records']
    assert len(records) == 5
    # Pure Host schema validation of actual captured bytes, no extra HTTP/tokenizer/readback.
    import jsonschema
    received, ids, generated = [], set(), 0
    for index, (record, expected, count) in enumerate(zip(records, proof['requests'], [1, 2, 2, 2, 2])):
        assert record['index'] == index and record['url'] == c['group4_base_url'] + expected['endpoint']
        assert record['payload'] == expected['payload'] and record['timeout'] == 60 and record['status_code'] == 200
        assert type(record['post_inclusive_ns']) is int and record['post_inclusive_ns'] >= 0
        assert record['returned_monotonic_ns'] - record['started_monotonic_ns'] == record['post_inclusive_ns']
        response = json.loads(base64.b64decode(record['body_base64'], validate=True))
        assert response['model'] == c['expected_response_model'] and response['object'] == 'chat.completion'
        assert type(response['id']) is str and response['id'] and response['id'] not in ids
        ids.add(response['id'])
        choices = response['choices']
        assert type(choices) is list and len(choices) == count
        assert [choice['index'] for choice in choices] == list(range(count))
        for choice in choices:
            assert choice['finish_reason'] in ('stop', 'length', 'content_filter')
            assert choice['message']['role'] == 'assistant'
            content = choice['message']['content']
            assert type(content) is str
            if index == 2:
                assert re.fullmatch(expected['payload']['structured_outputs']['regex'], content)
            if index in (3, 4):
                jsonschema.validate(json.loads(content), expected['payload']['response_format']['json_schema']['schema'])
        usage = response['usage']
        assert all(type(usage[k]) is int for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
        assert usage['prompt_tokens'] > 0 and usage['completion_tokens'] > 0
        assert usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'] <= count * 128
        generated += usage['completion_tokens']
        received.append(dict(index=index, id=response['id'], endpoint=expected['endpoint'],
            conversations=count, usage=usage, choices=choices, post_inclusive_ns=record['post_inclusive_ns']))
    assert generated <= c['generated_tokens_max']
    return dict(status='PASS_FIVE_ORIGINAL_REQUESTS_NINE_CONVERSATIONS_REAL_HTTP_SEMANTICS',
        requests=received, actual_generated_tokens=generated, original_HTTP_requests=5,
        original_conversations=9, original_timeout60_preserved=True,
        request_max_tokens_added=False, additional_HTTP_requests=0, additional_device_calls=0)

def run_client_then_shutdown(c, output, record, stop):
    api = None
    try:
        verify_native_contract(c)
        deadline = time.monotonic() + c['http_startup_timeout_seconds']
        path = Path(c['environment']['JITTOR_VLLM_SERVE_EVIDENCE'])
        base.phase_event(output, record, 'support4_startup_wait_begin')
        while not path.exists():
            if stop.is_set():
                raise RuntimeError('original API ended before Support4 startup evidence')
            if time.monotonic() >= deadline:
                raise TimeoutError('original Support4 startup evidence missing')
            time.sleep(.5)
        evidence = base.read(path)
        api, child = base.service_identity(evidence, c)
        while True:
            try:
                with socket.create_connection(('127.0.0.1', 8000), timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('original Support4 service not ready')
                assert base.process(api['pid']) == api
                time.sleep(.5)
        record.update(service_evidence=evidence, initial_api=api, initial_engine=child)
        assert base.process(api['pid']) == api and base.process(child['pid']) == child
        directory = output / 'original-client'
        directory.mkdir()
        command = [c['worker_command'][0], '-I', '-B', str(HERE / 'run_original_group4.py'),
            '--config', c['worker_command'][-1], '--execute-original']
        timeout = binding.client_budget(c, api['start_ticks'], time.clock_gettime(time.CLOCK_BOOTTIME), os.sysconf('SC_CLK_TCK'))
        record.update(client_command=command, outer_client_timeout_seconds=timeout,
            original_httpx_timeout_seconds=60, requests_retries=0)
        base.phase_event(output, record, 'support4_original_client_begin', outer_client_timeout_seconds=timeout,
            original_httpx_phase_timeout_seconds=60)
        with (directory / 'stdout').open('x') as stdout, (directory / 'stderr').open('x') as stderr:
            result = subprocess.run(command, env=c['environment'], cwd=output,
                stdout=stdout, stderr=stderr, timeout=timeout)
        record['client_exit_code'] = result.returncode
        timing_path = directory / 'HTTPX_ORIGINAL_CALL_TIMING.json'
        if timing_path.exists():
            record['HTTPX_timing'] = base.read(timing_path)
        base.phase_event(output, record, 'support4_original_client_exit', exit_code=result.returncode)
        assert result.returncode == 0, 'original Support4 client failed; see original stdout/stderr/timing'
        record['received'] = receive(c, record['HTTPX_timing'])
        assert base.process(api['pid']) == api and base.process(child['pid']) == child
        base.dump(output / 'ORIGINAL_CLIENT_AND_PRE_SHUTDOWN.json', record)
        base.phase_event(output, record, 'exact_own_API_SIGINT_intent')
        os.kill(api['pid'], signal.SIGINT)
        record.update(status='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED',
            intentional_shutdown_signal='SIGINT_EXACT_OWN_API_AFTER_FIVE_ORIGINAL_SUPPORT4_REQUESTS')
    except BaseException as error:
        record.update(status='FAIL_ORIGINAL_HTTP_CLIENT', error_type=type(error).__name__,
            error=str(error), traceback=traceback.format_exc())
        base.phase_event(output, record, 'support4_original_client_or_startup_exception',
            error_type=type(error).__name__, error=str(error))
        base.cleanup_failed_client(c, output, record, api)
    finally:
        base.dump(output / 'ORIGINAL_HTTP_CLIENT_AND_SHUTDOWN_REQUEST.json', record)

def validate_complete(c, output, process_receipt, record):
    base.require_completed_client(record)
    assert record['received']['status'] == 'PASS_FIVE_ORIGINAL_REQUESTS_NINE_CONVERSATIONS_REAL_HTTP_SEMANTICS'
    assert record['client_exit_code'] == 0
    result = base.validate_complete(c, output, process_receipt, record)
    result.update(status='ORIGINAL_SUPPORT4_FIVE_REQUESTS_NINE_CONVERSATIONS_AND_SERVICE_COMPLETE',
        structured_output_implementation='Original actual service; concrete backend/CPU DLPack/NPU mask path requires actual source evidence and is not inferred merely from client success',
        historical_results_used_for_current_PASS=False)
    return result
