"""Run the actual public launcher with frozen original upstream arguments."""
import hashlib
import json
import os
from pathlib import Path
import sys


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    c = json.loads(Path(os.environ['B2_ENGINE_SOURCE_CONFIG']).read_text())
    output = Path(c['output'])
    phase = c['workflow_kind']
    assert phase in ('serialize', 'deserialize', 'http')
    assert os.environ['B2_WORKFLOW_KIND'] == phase
    official = Path(c['official_entry'])
    assert hashlib.sha256(official.read_bytes()).hexdigest() == c['official_entry_sha256']
    from huggingface_hub import set_client_factory
    from huggingface_hub.utils._http import default_client_factory
    def budget_guard(request):
        allowed = request.method == 'HEAD' or (request.method == 'GET' and request.url.host == 'huggingface.co' and request.url.path.startswith('/api/models/facebook/opt-125m'))
        with (output / 'OFFICIAL_HF_REQUESTS.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(method=request.method, host=request.url.host, path=request.url.path, allowed=allowed)) + '\n')
        if not allowed:
            raise RuntimeError('DOWNLOAD_SCOPE_REFUSAL: verified OPT cache must prevent second model-body transfer')
    def budget_factory():
        client = default_client_factory()
        client.event_hooks['request'].insert(0, budget_guard)
        return client
    set_client_factory(budget_factory)
    from jittor_vllm import acl_upstream
    launcher = Path(acl_upstream.__file__).resolve()
    assert str(launcher) == c['public_launcher_source']
    assert hashlib.sha256(launcher.read_bytes()).hexdigest() == c['public_launcher_sha256']
    received = dict(phase=phase, original_main_calls=0, original_main_return_events=0, calls=[], returns=[], observer_errors=[])
    watched = {c['original_tensorizer_loader_source']: {'tensorize_vllm_model', 'serialize_vllm_model', 'serialize_extra_artifacts', 'init_tensorizer_model', 'deserialize_tensorizer_model'}, c['tensorizer_serialization_source']: {'TensorSerializer.write_module', 'TensorSerializer.close', 'TensorDeserializer.load_into_module'}, str(official): {'deserialize'}} if phase != 'http' else {}
    producer=dict(completed=[],errors=[])
    completed_ids=set()
    previous = sys.getprofile()
    def observe(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        code = frame.f_code
        if c.get('support18_original_api') and event=='return' and code.co_filename==str(official) and code.co_name in ('_generate','stream_results'):
            value=frame.f_locals.get('final_output') if code.co_name=='_generate' else frame.f_locals.get('request_output')
            if value is not None and value.finished and value.request_id not in completed_ids:
                completed_ids.add(value.request_id)
                producer['completed'].append(dict(request_id=value.request_id,prompt=value.prompt,finished=value.finished,outputs=[dict(index=o.index,text=o.text,token_ids=list(o.token_ids),finish_reason=o.finish_reason) for o in value.outputs]))

        if event not in ('call', 'return'):
            return
        if phase != 'http' and code.co_filename == str(official) and code.co_name == 'main':
            received['original_main_calls' if event == 'call' else 'original_main_return_events'] += 1
        elif code.co_qualname in watched.get(code.co_filename, set()):
            row = dict(file=code.co_filename, qualname=code.co_qualname, firstlineno=code.co_firstlineno, source_sha256=hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest())
            if event == 'return':
                row['return_type'] = str(type(arg))
                row['boundary'] = 'Return may be exception unwind; normal main and worker exit required'
            received['calls' if event == 'call' else 'returns'].append(row)
    argv = list(c['public_argv'])
    expected = ['example', str(official), '--'] + c['official_argv'] if phase != 'http' or c.get('support18_original_api') else ['serve'] + c['official_argv']
    assert argv == expected
    print(json.dumps(dict(stage='OFFICIAL_ENTRY_START', source=str(official), source_sha256=c['official_entry_sha256'], argv=argv, pid=os.getpid())), flush=True)
    try:
        if phase != 'http' or c.get('support18_original_api'):
            sys.setprofile(observe)
        status = acl_upstream.main(argv)
        assert type(status) is int and status == 0, 'original public entry did not return success'
    finally:
        sys.setprofile(previous)
        if c.get('support18_original_api'):write(output/'ORIGINAL_SERVER_PRODUCER_OUTPUTS.json',producer)
        jt = sys.modules.get('jittor')
        received['fallback_after_original_main'] = int(jt.core.backend_fallback_count()) if jt is not None and getattr(jt, 'core', None) is not None else None
        received['actual_tensorizer_file'] = getattr(sys.modules.get('tensorizer'), '__file__', None)
        received['actual_torch_file'] = getattr(sys.modules.get('torch'), '__file__', None)
        write(output / ('OFFICIAL_TENSORIZER_RECEIPT.json' if phase != 'http' else 'OFFICIAL_HTTP_ENTRY_RETURN.json'), received)
    assert received['fallback_after_original_main'] == 0
    if phase != 'http':
        assert received['original_main_calls'] == received['original_main_return_events'] == 1
        assert Path(received['actual_tensorizer_file']).resolve().is_relative_to(Path(c['extra_dependency_target']))
    print(json.dumps(dict(stage='OFFICIAL_MAIN_RETURNED', phase=phase, fallback=0)), flush=True)


if __name__ == '__main__':
    main()
