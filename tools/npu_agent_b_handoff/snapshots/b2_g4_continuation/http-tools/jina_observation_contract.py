"""Original Jina entry shape/prompt contracts; no device or model execution."""
import math
PROMPTS = ("Follow the white rabbit.", "Sigue al conejo blanco.", "Suis le lapin blanc.", "跟着白兔走。", "اتبع الأرنب الأبيض.", "Folge dem weißen Kaninchen.")

def vector_metadata(values):
    assert type(values) is list and len(values) == 32, 'original Matryoshka dimensions32'
    assert all(type(value) in (int, float) for value in values), 'actual decoded numeric values required'
    # Diagnostic only. No new norm, tolerance, or numerical threshold is added.
    return dict(dimensions=len(values), all_finite_observed=all(math.isfinite(value) for value in values), values=values)

def offline_pairs(prompts, outputs):
    assert type(prompts) is list and tuple(prompts) == PROMPTS, 'original six prompts/order'
    assert type(outputs) is list and len(outputs) == len(PROMPTS), 'all six original outputs'
    rows=[]
    for index,(prompt,output) in enumerate(zip(prompts, outputs)):
        assert type(output) is dict and output['index'] == index and output['prompt'] == prompt
        row=dict(output)
        row['vector']=vector_metadata(output['embedding'])
        rows.append(row)
    return rows

def matryoshka_http(rows, decoded, expected_model):
    assert len(rows) == 1, 'one original Matryoshka embeddings POST'
    row=rows[0];request=row['request']
    assert request['input'] == [PROMPTS[0]] and request['dimensions'] == 32
    assert request['model'] == expected_model
    # The real SDK selects its encoding; do not infer float from the official
    # client omitting encoding_format. Preserve actual request and raw response.
    assert request.get('encoding_format', 'float') in ('float','base64')
    assert 'embed_dtype' not in request and 'endianness' not in request
    assert row['status'] == 200 and row['response_bytes'] > 0 and row['response_file_sha256']
    assert type(decoded) is dict and decoded['model'] == expected_model
    assert type(decoded['data']) is list and len(decoded['data']) == 1
    data=decoded['data'][0];assert data['index'] == 0
    return dict(requests=1,dimensions=32,actual_encoding_format=request.get('encoding_format','float'),decoded=vector_metadata(data['embedding']))
