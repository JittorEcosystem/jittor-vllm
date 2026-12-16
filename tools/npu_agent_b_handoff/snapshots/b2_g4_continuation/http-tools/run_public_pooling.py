"""Exact public ACL launcher; no Tensorizer/completion policy or extra inference."""
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    c = json.loads(Path(os.environ['B2_ENGINE_SOURCE_CONFIG']).read_text())
    output = Path(c['output'])
    assert c['workflow_kind'] == os.environ['B2_WORKFLOW_KIND'] == 'http'
    from jittor_vllm import acl_upstream
    source = Path(acl_upstream.__file__).resolve()
    assert str(source) == c['public_launcher_source']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == c['public_launcher_sha256']
    assert c['public_argv'] == ['serve'] + c['official_argv']
    assert c['official_argv'][0] == c['model_path']
    assert os.environ['JITTOR_NO_BUILD'] == '1'
    print(json.dumps(dict(stage='OFFICIAL_POOLING_PUBLIC_ENTRY_START', argv=c['public_argv'], pid=os.getpid())), flush=True)
    try:
        result = acl_upstream.main(c['public_argv'])
        assert type(result) is int and result == 0
    finally:
        jt = sys.modules.get('jittor')
        receipt = dict(fallback_after_original_main=int(jt.core.backend_fallback_count()) if jt is not None and getattr(jt, 'core', None) is not None else None)
        with (output / 'OFFICIAL_HTTP_ENTRY_RETURN.json').open('x') as stream:
            json.dump(receipt, stream, indent=2)
    assert receipt['fallback_after_original_main'] == 0
    print(json.dumps(dict(stage='OFFICIAL_POOLING_PUBLIC_ENTRY_RETURN', fallback=0)), flush=True)


if __name__ == '__main__':
    main()
