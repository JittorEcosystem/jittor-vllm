"""Full-content cache observations; no cached digests or Runtime imports.

Preserves pathlib.rglob file symlink / non-traversed directory symlink behavior.
The bounded pool overlaps independent BeeGFS reads; every file is SHA256-read.
"""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_HASH_WORKERS = 4


def _files(root):
    # rglob('*') on a missing/non-directory root yields no files. A symlink
    # passed AS root is followed, but discovered directory symlinks are not.
    if not Path(root).is_dir():
        return []
    pending = [str(Path(root))]
    found = []
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_file():
                    found.append(entry.path)
    return sorted(found, key=Path)


def _row(path):
    # Hash each current full file, irrespective of unchanged size/mtime.
    before = os.stat(path)
    with open(path, 'rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = os.stat(path)
    identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
                           st.st_ctime_ns)
    if identity(before) != identity(after):
        raise RuntimeError('cache file changed while hashing: ' + path)
    return {'path': path, 'bytes': before.st_size, 'sha256': digest}


def snapshot(roots):
    rows = {}
    # Preserve per-root lexical order and duplicate/overlapping root semantics.
    with ThreadPoolExecutor(max_workers=MAX_HASH_WORKERS,
                            thread_name_prefix='cache-full-sha') as pool:
        for root in roots:
            for row in pool.map(_row, _files(root)):
                rows[row['path']] = row
    return rows
