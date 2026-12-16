#!/usr/bin/env python3
"""Actual unmodified pytest collect entry, Host-only and fail-closed on Runtime."""
import importlib.abc
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ST = HERE.parent
OFFICIAL = ST.parent / 'worktrees/agent-b-npu4-short-batch-20261209/upstream/vllm'
TARGET = HERE / 'formal-vllm'
SITE = ST / 'manual-native-npu-20261209/venv/lib/python3.11/site-packages'

class ForbiddenRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('jittor', 'jittor_vllm', 'vllm_ascend', 'acl'):
            raise RuntimeError('HOST_ONLY_NATIVE_COLLECTION_DENIED_RUNTIME_IMPORT: ' + fullname)

def audit(event, args):
    # find_spec("torch_npu") is legal metadata discovery, not Runtime import.
    # Deny actual import; transformers can otherwise query NPU availability
    # while importing the original test's root conftest.
    if event == 'import' and args and args[0].split('.')[0] == 'torch_npu':
        raise RuntimeError('HOST_ONLY_NATIVE_COLLECTION_DENIED_ACTUAL_RUNTIME_IMPORT: ' + args[0])
    if event in ('socket.connect', 'socket.bind', 'subprocess.Popen', 'os.fork', 'os.posix_spawn'):
        raise RuntimeError('HOST_ONLY_NATIVE_COLLECTION_DENIED: ' + event)
    if event == 'ctypes.dlopen' and args and args[0] is not None:
        name = str(args[0]).lower()
        if any(x in name for x in ('ascend', 'torch_npu', 'libacl', 'libhccl', 'libcuda', 'libcudart', 'davinci')):
            raise RuntimeError('HOST_ONLY_NATIVE_COLLECTION_DENIED_DEVICE_LIBRARY: ' + name)
    if event == 'open' and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        if name.startswith(('/dev/davinci', '/dev/devmm', '/dev/hisi_hdc', '/dev/ascend')):
            raise RuntimeError('HOST_ONLY_NATIVE_COLLECTION_DENIED_DEVICE_OPEN: ' + name)

def main():
    if len(sys.argv) != 2 or not sys.argv[1].startswith('tests/') or '::' not in sys.argv[1]:
        raise SystemExit('Usage: python -I -S -B native_host_collect.py exact/original.py::node')
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', JITTOR_TORCH_SHIM='0',
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONDONTWRITEBYTECODE='1', VLLM_NO_USAGE_STATS='1')
    for k in ('PYTHONPATH', 'JITTOR_VLLM_PLATFORM', 'JT_BACKEND', 'VLLM_PLUGINS'):
        os.environ.pop(k, None)
    sys.path[:0] = [str(TARGET), str(HERE / 'native-dependencies'), str(SITE), str(OFFICIAL)]
    sys.meta_path.insert(0, ForbiddenRuntime()); sys.addaudithook(audit)
    import pytest
    start = time.perf_counter()
    print(json.dumps({'schema': 'HOST_NATIVE_ORIGINAL_COLLECT_ENTRY_V1', 'node': sys.argv[1],
                      'python': sys.executable, 'official_root': str(OFFICIAL), 'runtime_allowed': False}), flush=True)
    os.chdir(OFFICIAL)
    # No --noconftest, no deselection, no source extraction, no fixture replacement.
    code = pytest.main(['--collect-only', '-q', '-p', 'no:cacheprovider', sys.argv[1]])
    print(json.dumps({'collect_exit': int(code), 'seconds': time.perf_counter()-start,
                      'is_real_npu_pass': False, 'is_pair_pass': False,
                      'actual_modules':{n:{'file':getattr(sys.modules[n],'__file__',None),'version':str(getattr(sys.modules[n],'__version__',''))}
                                       for n in ('torch','torch_npu','vllm','vllm._C','jittor','jittor_vllm') if n in sys.modules}}), flush=True)
    return int(code)
if __name__ == '__main__': raise SystemExit(main())
