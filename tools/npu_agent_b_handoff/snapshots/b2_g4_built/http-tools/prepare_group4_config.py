"""Prepare an unsealed Support4 config only; no dirs/cache/Manifest/Request/GO."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parent
CLIENT = Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-simt-admission-reused-20261118/executor/upstream/vllm/examples/generate/batched_chat_completions_online.py')

def pin(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def bind_config(base, packet_root, temporary_root, executor_commit):
    """Pure copy/retarget of the received baseline; never inspect active caches."""
    assert base['support3_original_clients'] is True
    old_worktree = base['executor_source']
    old_root = str(Path(base['output']).parent)
    old_tmp = base['environment']['TMPDIR']
    packet_root, temporary_root = Path(packet_root), Path(temporary_root)
    assert packet_root.is_absolute() and temporary_root.is_absolute()
    assert str(packet_root) != old_root and str(temporary_root) != old_tmp
    assert str(WORKTREE) != old_worktree
    def retarget(value):
        if isinstance(value, str):
            return value.replace(old_worktree, str(WORKTREE)).replace(old_root, str(packet_root)).replace(old_tmp, str(temporary_root))
        if isinstance(value, list):
            return [retarget(v) for v in value]
        if isinstance(value, dict):
            return {retarget(k): retarget(v) for k, v in value.items()}
        return value
    c = retarget(copy.deepcopy(base))
    for key in list(c):
        if key.startswith(('group3_', 'support3_')) or key in ('original_chat_messages',
            'historical_nonstream_reference', 'http_sdk_default_max_retries', 'http_sdk_read_timeout_seconds',
            'http_client_sdk_timeout_cap_seconds', 'support3_original_clients'):
            c.pop(key)
    template = base['group3_chat_template']
    c.update(run_id='b2-support4-original-http-20261209', support4_original_batch_chat=True,
        executor_source=str(WORKTREE), executor_commit=executor_commit,
        official_client=str(CLIENT), official_client_sha256=pin(CLIENT)['sha256'],
        expected_response_model=c['model_path'], group4_base_url='http://127.0.0.1:8000',
        group4_chat_template=template, original_http_requests_max=5, original_conversations_max=9,
        requests_retries=0, httpx_max_retries=0, httpx_timeout_seconds=60, generated_tokens_max=1152,
        generation_budget_scope='ORIGINAL_5_HTTP_9_CONVERSATIONS_CONTEXT128_CONSERVATIVE_1152_NO_REQUEST_MAX_OVERRIDE',
        http_time_profile='SUPPORT4_ORIGINAL_HTTPX60_OUTER8400_WORKER9120_V1',
        status='HOST_CONFIG_TEMPLATE_NOT_EXECUTION_REQUIRES_ROOT_SEALING',
        actual_original_client_transport='Original httpx.post timeout60; five requests/nine conversations; no retries added',
        budget_rationale='Reuse existing finite G3 outer safety profile only. HTTPX60 remains unchanged per-phase timeout, not a total program wall bound. Context ceiling1152 is conservative 9*128, not a request override or latency prediction.',
        original_chat_messages_scope='All original messages/regex/schema literals are read from SHA-pinned original Support4 source without edits',
        deferred_real_checks=['CPU DLPack bitmask mutation/lifetime in the actual ACL combination',
            'NPU torch_native mask execution', 'original five requests with fixed httpx phase timeout60',
            'actual prompt/completion token usage and complete safe terminal'])
    c['worker_command'] = [base['worker_command'][0], '-B', str(HERE / 'received_engine_worker.py'), '--config', str(packet_root / 'RUN_CONFIG.json')]
    c['environment']['B2_ENGINE_SOURCE_CONFIG'] = str(packet_root / 'RUN_CONFIG.json')
    c['received_entry'] = str(HERE / 'run_public_tensorizer.py')
    c['received_entry_sha256'] = pin(c['received_entry'])['sha256']
    c['host_helpers'] = str(HERE / 'supervision_lifecycle.py')
    c['host_helpers_sha256'] = pin(c['host_helpers'])['sha256']
    # The hook bytes and all original lifecycle hashes stay unchanged; only the
    # isolated worktree path moves. LIFECYCLE_SOURCE_EXPECTATIONS pins that path.
    c['http_receiver_hook']['path'] = str(HERE / 'engine_subprocess_site/sitecustomize.py')
    c['http_receiver_hook']['sha256'] = pin(c['http_receiver_hook']['path'])['sha256']
    c['http_receiver_hook']['source'] = 'Inherited real startup/OFD/typed-state observer with explicit Support4 BASIC flag profile; no added Core calls'
    for row in c['http_process_contract']['lifecycle_sources']:
        if row['path'] == c['http_receiver_hook']['path']:
            row['sha256'] = c['http_receiver_hook']['sha256']
    c['environment']['PYTHONPATH'] = c['installed_product_target'] + ':' + str(HERE / 'engine_subprocess_site') + ':' + str(Path(c['framework_directory']).parent)
    site = Path(c['framework_directory']).parent
    paths = [CLIENT, Path(template), site / 'httpx/_api.py', site / 'httpx/_config.py', site / 'httpx/_transports/default.py',
        site / 'vllm/entrypoints/openai/chat_completion/api_router.py',
        site / 'vllm/entrypoints/openai/chat_completion/batch_serving.py',
        site / 'vllm/entrypoints/openai/chat_completion/protocol.py',
        site / 'vllm/entrypoints/generate/api_router.py', site / 'vllm/entrypoints/serve/utils/api_utils.py',
        site / 'vllm/v1/structured_output/backend_xgrammar.py', site / 'vllm/v1/structured_output/utils.py',
        site / 'xgrammar/matcher.py', site / 'xgrammar/kernels/apply_token_bitmask_inplace_torch.py',
        site / 'jittor/_core/var.py', site / 'jittor/compat/torch/installers/tensor/method_api.py']
    c['group4_contract_sources'] = [pin(path) for path in paths]
    return c

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', type=Path, required=True)
    parser.add_argument('--packet-root', type=Path, required=True)
    parser.add_argument('--temporary-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    commit = subprocess.check_output(['git', '-C', str(WORKTREE), 'rev-parse', 'HEAD'], text=True).strip()
    c = bind_config(json.loads(args.base_config.read_text()), args.packet_root, args.temporary_root, commit)
    spec = importlib.util.spec_from_file_location('prepare_group4_source_gate', HERE / 'group4_contract.py')
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.contract(c)
    with args.output.open('x') as stream:
        json.dump(c, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(status=c['status'], output=str(args.output),
        Runtime_imports=0, HTTP_requests=0, NPU_calls=0, cache_inventories=0, GO_created=False)))

if __name__ == '__main__':
    main()
