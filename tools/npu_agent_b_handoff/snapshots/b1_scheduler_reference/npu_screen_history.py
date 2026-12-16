#!/usr/bin/env python3
"""Read-only snapshots of generic SCREENING attempts, never hardware acceptance.

The SQLite read transaction includes committed WAL rows. A byte hash of only the
main database would miss those rows, so the immutable receipt binds canonical
logical rows plus the exact config. Reading never opens a writable connection.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3

UPSTREAM = '98dff2a81d747d1dba01a47f939f48c3526d4206'
COLUMNS = ('node', 'status', 'batch', 'record', 'started', 'ended')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(pin):
    path = Path(pin['path'])
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_file() or sha(path) != pin['sha256']:
        raise ValueError('generic history pin differs: ' + str(path))
    return path


def snapshot(config_path):
    path = Path(config_path)
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('generic history needs canonical absolute config')
    cfg = json.loads(path.read_text())
    if cfg.get('schema') != 'GENERIC_NPU_SCREENING_CONFIG_V1' or cfg.get('upstream_commit') != UPSTREAM:
        raise ValueError('generic history config schema/upstream differs')
    if cfg.get('Core_builds') != 0 or not isinstance(cfg.get('candidate'), dict) or not cfg.get('source_pins'):
        raise ValueError('generic history candidate/source identity missing')
    nodes = cfg.get('nodes')
    if not isinstance(nodes, list) or not nodes or len(nodes) != len(set(nodes)) or not all(isinstance(n, str) and '::' in n for n in nodes):
        raise ValueError('generic history exact node scope missing')
    root = Path(cfg['output'])
    database = root / 'screening.sqlite3'
    if not root.is_absolute() or database.resolve(strict=True) != database:
        raise ValueError('generic history database must match canonical config output')
    con = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    try:
        con.execute('PRAGMA query_only=ON')
        con.execute('BEGIN')
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        columns = tuple(r[1] for r in con.execute('PRAGMA table_info(attempts)'))
        if tables != {'attempts'} or columns != COLUMNS:
            raise ValueError('generic history database schema differs')
        rows = [dict(zip(COLUMNS, r)) for r in con.execute('SELECT node,status,batch,record,started,ended FROM attempts ORDER BY node')]
    finally:
        con.close()
    for row in rows:
        if row['node'] not in nodes or not isinstance(row['status'], str) or not row['status'].startswith('SCREENING_'):
            raise ValueError('generic history unbound node/status')
        for key in ('started', 'ended'):
            value = row[key]
            if value is None and key == 'ended':
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('generic history invalid time')
        if row['ended'] is not None and row['ended'] < row['started']:
            raise ValueError('generic history reversed times')
        if row['batch'] is not None and not Path(row['batch']).is_relative_to(root):
            raise ValueError('generic history foreign batch')
        record = json.loads(row['record']) if row['record'] is not None else None
        if record is not None and (not isinstance(record, dict) or record.get('status') != row['status'] or record.get('formal_pass') is not False):
            raise ValueError('generic history record scope/formal claim differs')
    return dict(config=dict(path=str(path), sha256=sha(path)), database=str(database),
                candidate=cfg['candidate'], Core=cfg.get('Core'), upstream_commit=cfg['upstream_commit'],
                snapshot=cfg.get('snapshot'), source_pins=cfg['source_pins'], rows=rows,
                rows_sha256=hashlib.sha256(canonical(rows).encode()).hexdigest())


def create_manifest(config_paths):
    phases = [snapshot(Path(p)) for p in config_paths]
    paths = [p['config']['path'] for p in phases]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError('distinct explicit configs required')
    return dict(schema='generic-screening-attempt-history-v1', formal_pass=False,
                runner_attempts_created=False, source_connections='SQLite mode=ro; query_only; consistent transaction including committed WAL', phases=phases)


def verify_manifest(path, expected_sha):
    path = checked(dict(path=str(path), sha256=expected_sha))
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'generic-screening-attempt-history-v1' or manifest.get('formal_pass') is not False or manifest.get('runner_attempts_created') is not False:
        raise ValueError('generic history cannot promote formal results/runner attempts')
    phases = manifest.get('phases', [])
    if not phases or len({p['config']['path'] for p in phases}) != len(phases):
        raise ValueError('generic history empty/duplicate phase')
    for phase in phases:
        checked(phase['config'])
        if canonical(snapshot(phase['config']['path'])) != canonical(phase):
            raise ValueError('generic history logical rows/config changed since snapshot')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', action='append', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error('receipt exists; preserve history and choose a new output')
    manifest = create_manifest(a.config)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(path=str(a.output.resolve()), sha256=sha(a.output),
                         rows=sum(len(p['rows']) for p in manifest['phases']), formal_pass=False)))


if __name__ == '__main__':
    main()
