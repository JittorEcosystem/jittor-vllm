#!/usr/bin/env python3
"""Verify source copies and syntax without importing any archived module/runtime."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-server-sources', action='store_true',
                        help='also compare originals on the recorded server; no writes/imports')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'CODE_SOURCE_MANIFEST.json').read_text())
    seen = set()
    for entry in manifest['source_files']:
        relative = Path(entry['archive_path'])
        if relative.is_absolute() or '..' in relative.parts or str(relative) in seen:
            raise RuntimeError('invalid or duplicate archive path')
        seen.add(str(relative))
        path = root / relative
        if path.is_symlink():
            raise RuntimeError('symlink in source archive')
        raw = path.read_bytes()
        if len(raw) != entry['size'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise RuntimeError('archive identity differs: ' + str(relative))
        if path.suffix == '.py':
            compile(raw, str(relative), 'exec')
        if args.check_server_sources:
            original = Path(entry['original_path'])
            if hashlib.sha256(original.read_bytes()).hexdigest() != entry['sha256']:
                raise RuntimeError('server source changed: ' + str(original))
    actual = {str(p.relative_to(root)) for p in (root / 'snapshots').rglob('*') if p.is_file()}
    if actual != seen:
        raise RuntimeError('unlisted or missing archive files')
    print(json.dumps({'status': 'SOURCE_ARCHIVE_IDENTITY_AND_SYNTAX_PASS',
                      'files': len(seen), 'server_sources_compared': args.check_server_sources,
                      'runtime_imports': 0, 'NPU_executions': 0}))


if __name__ == '__main__':
    main()
