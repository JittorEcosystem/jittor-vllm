"""Closed Support4 original source/public configuration contract; Host only."""
import ast
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_SHA = '1219c74e09d539344d8ac9bb7c2c833d1ed7015ddce6fcacd0ca08d5a5f3f2f6'
TEMPLATE_SHA = 'e18ce33cd7719e103a569a42159d2d8c70ff866e62e16237d748499cdafe7720'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def original_requests(source, model):
    """Read the five literal original payloads without executing any client code."""
    assert sha(source) == SOURCE_SHA
    tree = ast.parse(Path(source).read_bytes())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    values = {'MODEL': model}
    def literal(n):
        if isinstance(n, ast.Name):
            return values[n.id]
        if isinstance(n, ast.Dict):
            return {literal(k): literal(v) for k, v in zip(n.keys, n.values)}
        if isinstance(n, (ast.List, ast.Tuple)):
            return [literal(v) for v in n.elts]
        return ast.literal_eval(n)
    requests = []
    for node in main.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name in ('person_schema', 'book_schema', 'system_msg'):
            values[name] = literal(node.value)
        if isinstance(node.value, ast.Call):
            call = node.value
            if ast.unparse(call.func) == 'httpx.post':
                payload = literal(next(x.value for x in call.keywords if x.arg == 'json'))
                endpoint = '/v1/chat/completions'
            elif ast.unparse(call.func) == 'post_batch':
                payload = literal(call.args[0])
                endpoint = '/v1/chat/completions/batch'
            else:
                continue
            requests.append(dict(endpoint=endpoint, payload=payload, source_line=call.lineno))
    assert len(requests) == 5
    assert [len(r['payload']['messages']) if i else 1 for i, r in enumerate(requests)] == [1, 2, 2, 2, 2]
    assert all('max_tokens' not in r['payload'] and 'max_completion_tokens' not in r['payload'] for r in requests)
    return requests

def contract(c):
    assert c['support4_original_batch_chat'] is True and c['workflow_kind'] == 'http'
    assert not any(c.get(k) for k in ('support3_original_clients', 'support18_original_api',
        'support12_original_score_api', 'support62_original_otlp', 'support62_fastapi_cli',
        'support68_step_trace_profile', 'native_submission_profile', 'official_instrument_prefix'))
    assert c['official_client_sha256'] == SOURCE_SHA and sha(c['official_client']) == SOURCE_SHA
    for key in ('Core_loads_max', 'Core_builds', 'Engine_initializations', 'retries',
        'original_http_requests_max', 'original_conversations_max', 'requests_retries',
        'generated_tokens_max', 'worker_timeout_seconds', 'controller_timeout_seconds',
        'device_phase_timeout_seconds', 'http_client_timeout_seconds', 'http_shutdown_reserve_seconds',
        'http_startup_timeout_seconds', 'management_queries_max', 'management_query_interval_seconds',
        'httpx_timeout_seconds', 'httpx_max_retries'):
        assert type(c[key]) is int, key
    assert c['public_argv'] == ['serve'] + c['official_argv']
    argv = c['official_argv']
    assert len(argv) == len(set(argv)), 'no duplicate server flag/value in closed Support4 argv'
    assert argv == [c['model_path'], '--load-format', 'tensorizer', '--dtype', 'bfloat16',
        '--max-model-len', '128', '--api-server-count', '1', '--host', '127.0.0.1', '--port', '8000',
        '--model-loader-extra-config', '{"tensorizer_config":{"verify_hash":true,"num_readers":1}}',
        '--shutdown-timeout', '60', '--chat-template', c['group4_chat_template'],
        '--gpu-memory-utilization', '0.25', '--kv-cache-memory-bytes', '1073741824']
    assert sha(c['group4_chat_template']) == TEMPLATE_SHA
    assert (c['Core_loads_max'], c['Core_builds'], c['Engine_initializations'], c['retries'],
        c['original_http_requests_max'], c['original_conversations_max'], c['requests_retries'],
        c['generated_tokens_max']) == (2, 0, 1, 0, 5, 9, 0, 1152)
    # Conservative context ceiling, not a request max_tokens override or latency forecast.
    assert c['generation_budget_scope'] == 'ORIGINAL_5_HTTP_9_CONVERSATIONS_CONTEXT128_CONSERVATIVE_1152_NO_REQUEST_MAX_OVERRIDE'
    assert (c['worker_timeout_seconds'], c['controller_timeout_seconds'], c['device_phase_timeout_seconds']) == (960, 1020, 1080)
    assert (c['http_client_timeout_seconds'], c['http_shutdown_reserve_seconds'], c['http_startup_timeout_seconds']) == (300, 60, 600)
    assert (c['management_queries_max'], c['management_query_interval_seconds']) == (224, 5)
    assert c['httpx_timeout_seconds'] == 60 and c['httpx_max_retries'] == 0
    assert c['http_time_profile'] == 'SUPPORT4_ORIGINAL_HTTPX60_OUTER300_WORKER960_V2'
    assert c['group4_base_url'] == 'http://127.0.0.1:8000'
    assert c['expected_response_model'] == c['model_path']
    env = c['environment']
    for key, value in {'JITTOR_VLLM_ACL_BASIC_ENGINE': '1', 'JITTOR_VLLM_ACL_GREEDY_ENGINE': '1',
        'JITTOR_VLLM_ACL_TENSORIZER': '1', 'JITTOR_VLLM_ACL_POOLING_ENGINE': '0',
        'JITTOR_VLLM_ACL_PRIVATE_GENERATOR': '0', 'JITTOR_NO_BUILD': '1', 'JT_PROBE_CACHE': '0',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}.items():
        assert env[key] == value, key
    assert env['PYTHONPATH'] == c['installed_product_target'] + ':' + str(Path(c['http_receiver_hook']['path']).parent) + ':' + str(Path(c['framework_directory']).parent)
    assert c['registry_expected_count'] == 0
    assert c['http_process_contract']['shutdown_timeout_seconds'] == 60
    for row in c['group4_contract_sources']:
        assert sha(row['path']) == row['sha256'], row['path']
    binding = json.loads((HERE / 'GROUP4_HTTPX_BINDING.json').read_text())
    assert sha(binding['httpx_post_source']['path']) == binding['httpx_post_source']['sha256']
    assert sha(binding['httpx_config_source']['path']) == binding['httpx_config_source']['sha256']
    assert sha(binding['httpx_transport_source']['path']) == binding['httpx_transport_source']['sha256']
    requests = original_requests(c['official_client'], c['model_path'])
    if c.get('group4_passive_timing'):
        # The admitted controller uses -I -S: never depend on cwd/sys.path.
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location('exact_sibling_group4_passive_timing', HERE / 'group4_passive_timing.py')
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.verify(c)
    if c.get('core_current_passive_counter'):
        # Exercise the actual Engine hook's strict pure-Host source gate before
        # a formal controller can spend any device budget. No runtime import.
        from importlib.util import spec_from_file_location, module_from_spec
        counter_hook = Path(c['http_receiver_hook']['path'])
        spec = spec_from_file_location('exact_existing_profile_counter_hook', counter_hook)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.load_core_current_counter_module(c)
    return dict(status='PASS_CLOSED_SUPPORT4_SOURCE_ONLY_CONTRACT', requests=requests,
        Core_loads=0, Runtime_imports=0, HTTP_requests=0, NPU_calls=0)

def client_budget(c, api_start_ticks, now_boot_seconds, clock_ticks):
    assert type(api_start_ticks) is int and api_start_ticks >= 0
    assert all(type(v) in (int, float) and math.isfinite(v) for v in (now_boot_seconds, clock_ticks)) and clock_ticks > 0
    elapsed = now_boot_seconds - api_start_ticks / clock_ticks
    assert elapsed >= 0
    remaining = c['worker_timeout_seconds'] - elapsed - c['http_shutdown_reserve_seconds']
    assert remaining > 0, 'worker budget exhausted before original Support4 client'
    return min(c['http_client_timeout_seconds'], remaining)
