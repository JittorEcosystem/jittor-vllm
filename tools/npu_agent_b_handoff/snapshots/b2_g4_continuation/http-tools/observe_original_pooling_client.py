"""Passively observe unchanged official clients using real Native Torch transport.

Only observes real requests/returns. Never replaces a client, response, tensor,
HTTP function or decoder; no reference server is created by this program.
"""
import argparse
import base64
import builtins
import hashlib
import importlib.metadata
import json
from pathlib import Path
import runpy
import sys
import traceback

DTYPES = ('float32', 'float16', 'bfloat16', 'fp8_e4m3', 'fp8_e5m2')
ENDIANS = ('native', 'big', 'little')


def expected_grid(kind):
    if kind == 'ordinary':
        return [('base64', 'float32', 'native')]
    formats = ('base64',) if kind == 'base64' else ('bytes', 'bytes_only')
    assert kind in ('base64', 'bytes')
    return [(f, d, e) for f in formats for d in DTYPES for e in ENDIANS]


def validate_grid(grid, kind):
    assert grid == expected_grid(kind), 'original exact ordered dtype/endian/request count'
    return len(grid)


def validate_real_rows(rows, kind):
    grid = [(r['request'].get('encoding_format', 'float'), r['request'].get('embed_dtype', 'float32'), r['request'].get('endianness', 'native')) for r in rows]
    validate_grid(grid, kind)
    for row in rows:
        assert row['status'] == 200 and row['response_bytes'] > 0
        assert len(row['request']['input']) == 2
        assert row['response_file_sha256']
    return dict(requests=len(rows), grid=grid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--entry', type=Path, required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--kind', choices=('ordinary', 'base64', 'bytes', 'matryoshka'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-model')
    a = p.parse_args()
    assert hashlib.sha256(a.entry.read_bytes()).hexdigest() == a.sha256
    import torch
    import requests
    import httpx2
    import vllm.utils.serial_utils as serial
    assert torch.__version__ == '2.13.0+cpu', 'actual independent Native Torch decoder'
    assert list(serial.EMBED_DTYPES) == list(DTYPES) and tuple(serial.ENDIANNESS) == ENDIANS
    assert 'jittor' not in sys.modules and 'jittor_core' not in sys.modules
    sends = {requests.sessions.Session.send.__code__: 'requests', httpx2.Client.send.__code__: 'httpx2'}
    rows, errors, decoded_returns = [], [], []
    prior = sys.getprofile()
    assert prior is None
    def observe(frame, event, value):
        if event == 'c_call' and value is builtins.print and a.kind in ('base64', 'bytes') and frame.f_code.co_filename == str(a.entry) and frame.f_code.co_name == 'main':
            try:
                local = frame.f_locals
                embedding = local['embedding']
                assert type(embedding) is torch.Tensor and embedding.device.type == 'cpu'
                ordinal = len(decoded_returns)
                assert ordinal == len(rows) - 1, 'original decode follows its own actual transport return'
                record = dict(request_ordinal=ordinal, actual_tensor_type=type(embedding).__module__+'.'+type(embedding).__qualname__,
                              shape=list(embedding.shape), dtype=str(embedding.dtype), device=str(embedding.device),
                              values=embedding.tolist(), embed_dtype=local['embed_dtype'], endianness=local['endianness'],
                              encoding_format=local['prompt']['encoding_format'], original_print_line=frame.f_lineno,
                              embedding_size=int(local.get('embedding_size', embedding.shape[-1])))
                if record['encoding_format'] == 'bytes_only':
                    record['actual_decoder_items'] = [dict(index=x.index, embed_dtype=x.embed_dtype, endianness=x.endianness,
                        start=x.start, end=x.end, shape=list(x.shape)) for x in local['items']]
                decoded_returns.append(record)
                with (a.output/'ACTUAL_ORIGINAL_DECODED_VALUES.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            except Exception as error:
                errors.append(dict(type=type(error).__name__,error=str(error),traceback=traceback.format_exc()))
            return
        if event != 'return':
            return
        if a.kind in ('ordinary', 'matryoshka') and frame.f_code.co_filename == str(a.entry) and frame.f_code.co_name == 'main':
            try:
                response=frame.f_locals.get('responses')
                record=dict(request_ordinal=0,actual_response_type=type(response).__module__+'.'+type(response).__qualname__,model=response.model,data=[dict(index=item.index,embedding=item.embedding)for item in response.data])
                decoded_returns.append(record)
                with (a.output/'ACTUAL_ORIGINAL_SDK_DECODED_RETURN.jsonl').open('a')as stream:stream.write(json.dumps(record)+'\n')
            except Exception as error:
                errors.append(dict(type=type(error).__name__,error=str(error),traceback=traceback.format_exc()))
            return
        if frame.f_code not in sends or value is None:
            return
        try:
            request = value.request
            if str(request.url).split('?', 1)[0] != 'http://localhost:8000/v1/embeddings':
                return
            body = request.body if sends[frame.f_code] == 'requests' else request.content
            payload = json.loads(body)
            content = value.content
            destination = a.output / ('http-response-%02d.bin' % len(rows))
            destination.write_bytes(content)
            row = dict(request=payload, status=int(value.status_code), response_bytes=len(content), response_file=str(destination), response_file_sha256=hashlib.sha256(content).hexdigest(), metadata=value.headers.get('metadata'), transport=sends[frame.f_code], source=frame.f_code.co_filename, firstlineno=frame.f_code.co_firstlineno)
            rows.append(row)
            with (a.output / 'ACTUAL_REQUEST_RETURNS.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
        except Exception as error:
            errors.append(dict(type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
    result = dict(kind=a.kind, official_entry=str(a.entry), official_sha256=a.sha256, torch= torch.__file__, torch_version=torch.__version__, serial_source=serial.__file__, Core_loads=0, extra_HTTP_requests=0)
    sys.argv = [str(a.entry)]
    try:
        sys.setprofile(observe)
        runpy.run_path(str(a.entry), run_name='__main__')
        assert not errors, 'passive transport observation failed'
        if a.kind == 'matryoshka':
            import importlib.util
            helper=Path(__file__).with_name('jina_observation_contract.py')
            spec=importlib.util.spec_from_file_location('bound_jina_shape_contract',helper);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            assert type(a.expected_model)is str and a.expected_model
            assert len(decoded_returns)==1,'one real original SDK response'
            assert decoded_returns[0]['actual_response_type']=='openai.types.create_embedding_response.CreateEmbeddingResponse'
            result['actual_original_requests']=module.matryoshka_http(rows,decoded_returns[0],a.expected_model)
        else:
            import importlib.util
            helper=Path(__file__).with_name('pooling_http_output_contract.py')
            spec=importlib.util.spec_from_file_location('bound_full_pooling_contract',helper);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            result['actual_original_requests'] = module.validate(rows,decoded_returns,a.kind,a.expected_model)

        assert 'jittor' not in sys.modules and 'jittor_core' not in sys.modules
        result['status'] = 'PASS_UNCHANGED_ORIGINAL_CLIENT_NATIVE_DECODE'
    except BaseException as error:
        result.update(status='FAIL_ORIGINAL_CLIENT_OR_EVIDENCE', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        sys.setprofile(prior)
        result.update(rows=rows, observer_errors=errors, actual_original_decoded_returns=decoded_returns)
        with (a.output / 'ORIGINAL_CLIENT_NATIVE_RECEIPT.json').open('x') as stream:
            json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
