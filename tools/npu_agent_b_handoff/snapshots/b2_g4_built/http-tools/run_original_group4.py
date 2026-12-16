"""Run frozen Support4 main unchanged; passively copy its five real httpx results."""
import argparse
import base64
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import time

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('original_support4_contract', HERE / 'group4_contract.py')
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)

class HTTPXTiming:
    """Inclusive HTTP call spans; these are never pure model/device timings."""
    def __init__(self, c, httpx):
        self.c = c
        self.core_counter_clock_domain = None
        if c.get('core_current_passive_counter'):
            hook_spec = importlib.util.spec_from_file_location('actual_http_clock_source', c['http_receiver_hook']['path'])
            hook = importlib.util.module_from_spec(hook_spec)
            hook_spec.loader.exec_module(hook)
            self.core_counter_clock_domain = hook.counter_clock_domain()
        self.requests = binding.contract(c)['requests']
        self.post_code = httpx.post.__code__
        pins = json.loads((HERE / 'GROUP4_HTTPX_BINDING.json').read_text())
        assert str(Path(self.post_code.co_filename).resolve()) == pins['httpx_post_source']['path']
        assert self.post_code.co_name == 'post'
        assert httpx.Timeout(60).as_dict() == {'connect': 60, 'read': 60, 'write': 60, 'pool': 60}
        assert inspect.signature(httpx.HTTPTransport).parameters['retries'].default == 0
        self.records, self.active, self.errors = [], {}, []
        self.main_calls = self.main_return_events = 0

    def profile(self, frame, event, arg):
        code = frame.f_code
        if code.co_filename == self.c['official_client'] and code.co_name == 'main':
            if event == 'call':
                self.main_calls += 1
            elif event == 'return':
                self.main_return_events += 1
        if code is not self.post_code:
            return
        try:
            if event == 'call':
                index = len(self.records)
                expected = self.requests[index]
                values = frame.f_locals
                row = {'index': index, 'started_monotonic_ns': time.monotonic_ns(),
                    'url': str(values['url']), 'timeout': values.get('timeout'),
                    'payload': json.loads(json.dumps(values.get('json'))),
                    'caller_source': frame.f_back.f_code.co_filename,
                    'caller_line': frame.f_back.f_lineno}
                assert row['url'] == self.c['group4_base_url'] + expected['endpoint']
                assert row['payload'] == expected['payload'] and row['timeout'] == 60
                assert row['caller_source'] == self.c['official_client']
                self.active[id(frame)] = row
            elif event == 'return':
                row = self.active.pop(id(frame))
                row['returned_monotonic_ns'] = time.monotonic_ns()
                row['post_inclusive_ns'] = row['returned_monotonic_ns'] - row['started_monotonic_ns']
                row['status_code'] = arg.status_code if arg is not None else None
                row['body_base64'] = base64.b64encode(arg.content).decode('ascii') if arg is not None else None
                self.records.append(row)
        except BaseException as exc:
            # An observer error invalidates acceptance, but cannot replace an
            # original post/main exception or alter a real return value.
            self.errors.append(dict(type=type(exc).__name__, error=str(exc)))

    def receipt(self, original_exception):
        return {'status': 'PASS_PASSIVE_ORIGINAL_HTTPX_TIMING' if original_exception is None and not self.errors else 'FAIL_ORIGINAL_OR_OBSERVER',
            'records': self.records, 'source_errors': self.errors,
            'clock_domain': self.core_counter_clock_domain,
            'main_calls': self.main_calls, 'main_return_events': self.main_return_events,
            'active_calls_at_exit': len(self.active), 'original_exception': original_exception,
            'original_timeout_unchanged': True, 'request_max_tokens_override_added': False,
            'timing_scope': 'Original httpx.post inclusive Host wall: transport, server queue/generation, response transfer; not pure operator time',
            'additional_HTTP_requests': 0, 'additional_device_calls': 0}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--execute-original', action='store_true')
    args = parser.parse_args()
    c = json.loads(args.config.read_text())
    proof = binding.contract(c)
    # Original public overrides only; no monkeypatch of httpx or payloads.
    old_env = {key: os.environ.get(key) for key in ('VLLM_BASE_URL', 'VLLM_MODEL')}
    os.environ.update(VLLM_BASE_URL=c['group4_base_url'], VLLM_MODEL=c['model_path'])
    try:
        scope = runpy.run_path(c['official_client'], run_name='support4_original_nonmain_import')
        assert scope['MODEL'] == c['model_path'] and scope['BASE_URL'] == c['group4_base_url']
        timing = HTTPXTiming(c, scope['httpx'])
        if not args.execute_original:
            assert not any(name in sys.modules for name in ('jittor', 'torch', 'vllm', 'jittor_core', 'torch_npu', 'acl'))
            print(json.dumps(dict(status='PASS_ORIGINAL_SUPPORT4_NONMAIN_IMPORT_TIMEOUT_SOURCE_CHECK',
                proof=proof, HTTP_requests=0, Runtime_imports=0, NPU_calls=0)))
            return 0
        assert sys.getprofile() is None
        error, pending = None, None
        try:
            sys.setprofile(timing.profile)
            runpy.run_path(c['official_client'], run_name='__main__')
        except BaseException as exc:
            error = dict(type=type(exc).__name__, error=str(exc))
            pending = exc
            raise
        finally:
            sys.setprofile(None)
            try:
                path = Path(c['output']) / 'original-client' / 'HTTPX_ORIGINAL_CALL_TIMING.json'
                with path.open('x') as stream:
                    json.dump(timing.receipt(error), stream, indent=2)
                    stream.write('\n')
            except BaseException:
                if pending is None:
                    raise
                print('Support4 timing receipt write also failed; original exception preserved', file=sys.stderr)
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
