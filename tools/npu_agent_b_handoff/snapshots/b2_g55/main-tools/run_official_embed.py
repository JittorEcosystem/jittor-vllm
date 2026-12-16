"""Execute the unchanged official embedding example; observe Python outputs only."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def guard_metadata(config):
    """Builtin-only metadata of the actual existing config; no model/API evaluation."""
    result = {}
    fields = (('model.runner_type', 'model_config', 'runner_type'),
              ('model.convert_type', 'model_config', 'convert_type'),
              ('model.architectures', 'model_config', 'architectures'),
              ('model.quantization', 'model_config', 'quantization'),
              ('config.quant_config', None, 'quant_config'),
              ('config.lora_config', None, 'lora_config'),
              ('model.word_embeddings_untied_by_checkpoint', 'model_config', 'word_embeddings_untied_by_checkpoint'),
              ('parallel.tensor_parallel_size', 'parallel_config', 'tensor_parallel_size'),
              ('parallel.pipeline_parallel_size', 'parallel_config', 'pipeline_parallel_size'))
    for name, owner_name, attribute in fields:
        try:
            owner = config if owner_name is None else getattr(config, owner_name)
            value = getattr(owner, attribute)
            row = dict(type=type(value).__module__ + '.' + type(value).__qualname__)
            if value is None or type(value) in (bool, int, float, str):
                row['value'] = value
            elif type(value) in (list, tuple) and all(type(item) in (bool, int, float, str) or item is None for item in value):
                row['value'] = list(value)
            else:
                row['value_status'] = 'NONBUILTIN_TYPE_ONLY'
            result[name] = row
        except BaseException as error:
            result[name] = dict(value_status='UNRECORDED_FIELD_READ_ERROR', error_type=type(error).__name__, error=str(error))
    return result


def execute():
    config = json.loads(Path(os.environ['B2_ENGINE_SOURCE_CONFIG']).read_text())
    output, official = Path(config['output']), Path(config['official_entry'])
    assert hashlib.sha256(official.read_bytes()).hexdigest() == config['official_entry_sha256']
    assert os.environ.get('JITTOR_VLLM_ACL_BASIC_ENGINE') == '0'
    from jittor_vllm.acl_greedy import require_environment, verify_sources
    from jittor_vllm import runtime
    from jittor_vllm.acl_worker import admitted_devices, validate_user_device
    require_environment()
    verify_sources(importlib.metadata.distribution('vllm').locate_file(''))
    assert len(admitted_devices()) == 1
    index = validate_user_device(int(os.environ['JT_HCCL_LOCAL_RANK']))
    runtime._require_fresh_process()
    jt, torch = runtime._activate_frontend()
    from vllm.platforms import current_platform
    from jittor_vllm._acl_platform import AclPlatform
    assert type(current_platform) is AclPlatform
    received = dict(original_main_calls=0, original_main_return_events=0,
                    outputs=None, pooler_warmups=[], lifecycle_calls=[], observer_errors=[],
                    retirement_diagnostics=[], retirement_observer_errors=[], config_guard_diagnostics=[], scoring_calls=[], maxsim_calls=[], token_encode_calls=[], task_selections=[])
    active, warm, retired = {}, {}, {}
    retirement_file = str(Path(config['installed_product_directory']) / 'acl_pooling.py')
    previous = sys.getprofile()

    def observe(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        try:
            code = frame.f_code
            if code.co_filename == config['original_score_processor'] and code.co_qualname == 'LateInteractionIOProcessor._post_process' and event == 'call':
                received['scoring_calls'].append(dict(file=code.co_filename, qualname=code.co_qualname,
                    source_sha256=hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest(),
                    input_embedding_requests=len(frame.f_locals['outputs']), n_queries=frame.f_locals['n_queries']))
            if code.co_filename == config['original_pooling_offline'] and code.co_qualname == 'PoolingOfflineMixin.__init__' and event == 'return':
                owner = frame.f_locals['self']
                selected = owner.pooling_io_processors.get('late-interaction')
                received['task_selections'].append(dict(pooling_task=owner.pooling_task,
                    late_interaction_processor=type(selected).__module__ + '.' + type(selected).__qualname__))
            if code.co_filename == config['original_pooling_offline'] and code.co_qualname == 'PoolingOfflineMixin.encode' and event == 'return' and type(arg) is list:
                received['token_encode_calls'].append(dict(pooling_task=frame.f_locals.get('pooling_task'),
                    prompts=list(frame.f_locals['prompts']), outputs=[dict(request_id=item.request_id,
                    finished=item.finished, prompt_token_ids=list(item.prompt_token_ids),
                    token_shape=list(item.outputs.data.shape), data_type=type(item.outputs.data).__module__ + '.' + type(item.outputs.data).__qualname__)
                    for item in arg], boundary='Metadata of original encode return; no additional tensor evaluation or readback.'))
            if code.co_filename == config['original_maxsim_source'] and code.co_name == 'compute_maxsim_score' and event == 'call':
                received['maxsim_calls'].append(dict(file=code.co_filename, qualname=code.co_qualname,
                    source_sha256=hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest(),
                    boundary='Original late-interaction operation; no observer Tensor evaluation or placement requirement.'))
            if code.co_filename == retirement_file and code.co_name == '_check_config' and event == 'call':
                received['config_guard_diagnostics'].append(dict(pid=os.getpid(), file=code.co_filename,
                    source_sha256=hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest(),
                    qualname=code.co_qualname, firstlineno=code.co_firstlineno,
                    fields=guard_metadata(frame.f_locals['config']), boundary='Actual original guard call; no Config construction or device/Tensor action.'))
            if code.co_filename == retirement_file and code.co_name == 'hook':
                try:
                    if event == 'call':
                        loc = frame.f_locals
                        child = loc.get('child')
                        if loc.get('name') in ('lm_head', 'logits_processor'):
                            row = dict(name=loc['name'], file=code.co_filename,
                                source_sha256=hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest(),
                                qualname=code.co_qualname,
                                child_type=type(child).__module__ + '.' + type(child).__qualname__)
                            received['retirement_diagnostics'].append(row)
                            retired[id(frame)] = row
                    elif event == 'return' and id(frame) in retired:
                        row = retired.pop(id(frame))
                        child = frame.f_locals.get('child')
                        row['return_type'] = type(arg).__module__ + '.' + type(arg).__qualname__
                        row['returned_module_is_child'] = vars(arg).get('module') is child if hasattr(arg, '__dict__') else False
                        parameters = vars(child).get('_parameters', {}) if hasattr(child, '__dict__') else {}
                        row['parameter_keys_at_return'] = list(parameters)
                        row['weight_parameter_is_None'] = parameters.get('weight') is None
                        row['boundary'] = 'Passive Python reference metadata only; not proof of allocation release or successful exception-free return.'
                except BaseException as error:
                    received['retirement_observer_errors'].append(dict(type=type(error).__name__, error=str(error)))
            if code.co_filename == str(official) and code.co_name == 'main':
                if event == 'call':
                    received['original_main_calls'] += 1
                elif event == 'return':
                    received['original_main_return_events'] += 1
                    local = frame.f_locals
                    if 'outputs' not in local:
                        received['return_boundary'] = 'Original main unwound before outputs; use FIRST_ERROR'
                        return
                    cls = vars(sys.modules['vllm.outputs'])['ScoringRequestOutput']
                    rows = []
                    assert local['query'] == config['official_query']
                    assert list(local['documents']) == config['official_documents']
                    assert len(local['outputs']) == len(local['documents'])
                    for document, item in zip(local['documents'], local['outputs']):
                        assert type(item) is cls
                        score = item.outputs.score
                        assert type(score) is float
                        rows.append(dict(type=type(item).__module__ + '.' + type(item).__qualname__,
                            request_id=item.request_id, original_query=local['query'], original_document=document,
                            prompt_token_ids=list(item.prompt_token_ids), finished=item.finished,
                            raw_RequestOutput_repr=repr(item), score=score))
                    received['prompts'], received['outputs'] = config['official_prompts'], rows
                    # No LLM, frame or Tensor survives the callback; vectors are already Python lists.
            elif code.co_filename.endswith('/vllm/v1/worker/gpu_model_runner.py') and code.co_name == '_dummy_pooler_run':
                if event == 'call':
                    row = dict(file=code.co_filename, qualname=code.co_qualname,
                               firstlineno=code.co_firstlineno, source_sha256=hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest(), return_events=0)
                    received['pooler_warmups'].append(row)
                    warm[id(frame)] = row
                elif event == 'return' and id(frame) in warm:
                    row = warm.pop(id(frame))
                    row['return_events'] += 1
                    row['return_type'] = type(arg).__module__ + '.' + type(arg).__qualname__
            elif '/vllm/' in code.co_filename and code.co_name in ('shutdown', '__del__'):
                if event == 'call' and len(received['lifecycle_calls']) < 64:
                    row = dict(filename=code.co_filename, name=code.co_name,
                               qualname=code.co_qualname, firstlineno=code.co_firstlineno)
                    received['lifecycle_calls'].append(row)
                    active[id(frame)] = row
                elif event == 'return' and id(frame) in active:
                    active.pop(id(frame))['return_type'] = type(arg).__module__ + '.' + type(arg).__qualname__
        except BaseException as error:
            if len(received['observer_errors']) < 8:
                received['observer_errors'].append(dict(type=type(error).__name__, error=str(error)))

    with jt.runtime.scope(use_cuda=1, device_id=index, backend_fallback='error'):
        from g55_device import capture
        capture(jt, output / 'NATIVE_CORE_AND_SDK_MAPPING.json', config)
        assert int(jt.core.backend_fallback_count()) == 0
        sys.argv = [str(official)] + config['official_argv']
        print(json.dumps(dict(stage='OFFICIAL_ENTRY_START', source=str(official),
            source_sha256=config['official_entry_sha256'], argv=sys.argv, pid=os.getpid(),
            BASIC_ENGINE=os.environ['JITTOR_VLLM_ACL_BASIC_ENGINE'])), flush=True)
        sys.setprofile(observe)
        try:
            runpy.run_path(str(official), run_name='__main__')
        finally:
            sys.setprofile(previous)
            received['fallback_after_original_main'] = int(jt.core.backend_fallback_count())
            write(output / 'OFFICIAL_REQUEST_OUTPUTS.json', received)
        assert not received['observer_errors'], received['observer_errors']
        assert received['original_main_calls'] == received['original_main_return_events'] == 1
        assert received['prompts'] == config['official_prompts']
        assert len(received['outputs']) == len(config['official_documents'])
        assert all(row['finished'] is True and type(row['score']) is float for row in received['outputs'])
        assert len(received['scoring_calls']) == 1 and received['scoring_calls'][0]['input_embedding_requests'] == 3
        assert len(received['maxsim_calls']) == 2
        assert len(received['token_encode_calls']) == 1
        token_call = received['token_encode_calls'][0]
        assert token_call['pooling_task'] == 'token_embed' and token_call['prompts'] == config['original_token_prompts']
        assert len(token_call['outputs']) == 4 and all(row['finished'] is True and len(row['token_shape']) == 2 for row in token_call['outputs'])
        assert received['task_selections'] == [dict(pooling_task='token_embed', late_interaction_processor='vllm.entrypoints.pooling.scoring.io_processor.LateInteractionIOProcessor')]
        assert received['pooler_warmups'] and all(row['return_events'] == 1 for row in received['pooler_warmups'])
        assert received['fallback_after_original_main'] == 0
        print(json.dumps(dict(stage='OFFICIAL_MAIN_RETURNED', outputs=len(received['outputs']),
            scores=[row['score'] for row in received['outputs']], embedding_requests=7, token_embedding_outputs=4, fallback=0)), flush=True)
        write(output / 'OFFICIAL_ACL_HISTORY.json', dict(backend='acl', user_device=index,
            history=jt.core.async_launch_history('acl', index, -1), auxiliary_only=True))
    assert int(jt.core.backend_fallback_count()) == 0
    # Original example retains ownership of model evaluation, readback and lifecycle.


if __name__ == '__main__':
    execute()
