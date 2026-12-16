"""Validate unchanged official client's original wire data and actual CPU decode.

No transport, model, tensor, or device calls. Unit fixtures are never run receipts.
"""
import base64
import hashlib
import json
from pathlib import Path

DTYPES = ('float32', 'float16', 'bfloat16', 'fp8_e4m3', 'fp8_e5m2')
ENDIANS = ('native', 'big', 'little')
WIDTH = dict(float32=4, float16=2, bfloat16=2, fp8_e4m3=1, fp8_e5m2=1)
LONG_PROMPT = 'The best thing about vLLM is that it supports many different models'
SDK_TYPE = 'openai.types.create_embedding_response.CreateEmbeddingResponse'


def vector(value, dimension):
    assert type(value) is list and len(value) == dimension, 'full original embedding dimension'
    assert all(type(x) in (int, float) for x in value), 'original numeric embedding values'
    return value  # No new numeric threshold, norm, or tolerance.


def expected_grid(kind):
    if kind == 'ordinary':
        return [('base64', 'float32', 'native')]
    assert kind in ('base64', 'bytes')
    formats = ('base64',) if kind == 'base64' else ('bytes', 'bytes_only')
    return [(f, d, e) for f in formats for d in DTYPES for e in ENDIANS]


def metadata_items(items, dtype, endian, dimension, body_length):
    assert type(items) is list and len(items) == 2, 'two original metadata items'
    offset = 0
    for index, item in enumerate(items):
        assert set(item) == {'index', 'embed_dtype', 'endianness', 'start', 'end', 'shape'}
        assert type(item['index']) is int and item['index'] == index
        assert item['embed_dtype'] == dtype and item['endianness'] == endian
        assert item['shape'] == [dimension] and all(type(x) is int for x in item['shape'])
        assert type(item['start']) is type(item['end']) is int
        assert item['start'] == offset and item['end'] == offset + WIDTH[dtype] * dimension, 'exact contiguous original byte spans'
        offset = item['end']
    assert body_length == offset, 'no trailing/truncated embedding bytes'


def validate(rows, decoded, kind, expected_model, dimension=1024):
    assert type(expected_model) is str and expected_model
    assert dimension == 1024, 'original full-dimension pooling contract'
    assert [(r['request'].get('encoding_format', 'float'), r['request'].get('embed_dtype', 'float32'), r['request'].get('endianness', 'native')) for r in rows] == expected_grid(kind)
    assert len(decoded) == len(rows), 'every original client decode must be observed'
    for ordinal, (row, result) in enumerate(zip(rows, decoded)):
        req = row['request']; fmt = req.get('encoding_format', 'float'); dtype = req.get('embed_dtype', 'float32'); endian = req.get('endianness', 'native')
        assert req['model'] == expected_model, 'actual model ID from original models endpoint'
        assert req['input'] == (['Hello my name is', LONG_PROMPT] if kind == 'ordinary' else [LONG_PROMPT, LONG_PROMPT])
        assert 'dimensions' not in req, 'do not shrink original generic dimension'
        raw = Path(row['response_file']).read_bytes()
        assert row['status'] == 200 and len(raw) == row['response_bytes'] > 0
        assert hashlib.sha256(raw).hexdigest() == row['response_file_sha256']
        assert result['request_ordinal'] == ordinal, 'actual transport/decode association'
        if fmt in ('base64', 'float'):
            body = json.loads(raw)
            assert body['model'] == expected_model
            assert type(body['data']) is list and len(body['data']) == 2
            for index, item in enumerate(body['data']):
                assert type(item['index']) is int and item['index'] == index, 'two ordered original output indices'
                if fmt == 'base64':
                    binary = base64.b64decode(item['embedding'], validate=True)
                    assert len(binary) == dimension * WIDTH[dtype], 'full encoded vector byte length'
                else:
                    vector(item['embedding'], dimension)
        elif fmt == 'bytes':
            metadata = json.loads(row['metadata'])
            assert metadata['model'] == expected_model, 'actual bytes response model identity'
            metadata_items(metadata['data'], dtype, endian, dimension, len(raw))
        else:
            assert fmt == 'bytes_only' and not row['metadata'], 'original bytes_only has no metadata header'
            assert len(raw) == 2 * dimension * WIDTH[dtype]
            assert result['embedding_size'] == dimension, 'original bytes_only shape derives from previous actual decode'
            metadata_items(result['actual_decoder_items'], dtype, endian, dimension, len(raw))
        if kind == 'ordinary':
            assert result['actual_response_type'] == SDK_TYPE and result['model'] == expected_model
            assert [x['index'] for x in result['data']] == [0, 1]
            for item in result['data']: vector(item['embedding'], dimension)
        else:
            assert result['embed_dtype'] == dtype and result['endianness'] == endian
            assert result['encoding_format'] == fmt
            assert result['actual_tensor_type'] == 'torch.Tensor'
            assert result['shape'] == [2, dimension] and result['dtype'] == 'torch.float32' and result['device'] == 'cpu'
            assert type(result['values']) is list and len(result['values']) == 2
            for value in result['values']: vector(value, dimension)
    return dict(requests=len(rows), grid=expected_grid(kind), model=expected_model, full_dimension=dimension,
                original_decodes=len(decoded), full_values_saved=True, numerical_threshold_added=False)
