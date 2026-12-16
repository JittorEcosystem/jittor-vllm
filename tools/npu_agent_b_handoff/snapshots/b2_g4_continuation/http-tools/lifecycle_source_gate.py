"""Closed real-file lifecycle provenance check; no Runtime/device imports."""
import hashlib,json,pathlib
P=pathlib.Path(__file__).resolve().parent

def verify(config):
    rows=config['http_process_contract']['lifecycle_sources']
    expected=json.loads((P/'LIFECYCLE_SOURCE_EXPECTATIONS.json').read_text())
    # Read actual sources before checking the closed declaration, so the old
    # real packet's precise stale SHA is visible in its Host RED evidence.
    actual=[]
    for row in rows:
        path=pathlib.Path(row['path'])
        assert path.is_absolute() and not path.is_symlink() and path.is_file(),str(path)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==row['sha256'],'lifecycle source changed: '+str(path)+' expected='+row['sha256']+' actual='+digest
        actual.append(dict(path=str(path),sha256=digest))
    assert len(actual)==len(expected) and {x['path']for x in actual}=={x['path']for x in expected},'unknown/missing lifecycle source'
    assert {x['path']:x['sha256']for x in actual}=={x['path']:x['sha256']for x in expected},'unapproved lifecycle source binding'
    return dict(status='PASS_ALL_REAL_LIFECYCLE_SOURCES_BEFORE_DEVICE',sources=actual,Runtime_imports=0,NPU_calls=0)
