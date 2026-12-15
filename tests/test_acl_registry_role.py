"""Real upstream exec/spawn processes; no Tensor or hardware claim."""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys


def test_actual_registry_and_engine_process_roles(tmp_path):
    helper=Path(__file__).parent/'_support/registry_role_probe.py'
    root=Path(__file__).resolve().parents[1]
    env=os.environ.copy()
    for key in ('JITTOR_TORCH_SHIM','JITTOR_TORCH_RUNTIME_ROOT','REAL_TORCH_SITE','PYTEST_ADDOPTS','PYTEST_PLUGINS'):
        env.pop(key,None)
    env.update(PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE='1',VLLM_PLUGINS='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',JITTOR_NO_BUILD='1',JITTOR_REGISTRY_PROBE_OUTPUT=str(tmp_path))
    def limits():resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    result=subprocess.run([sys.executable,'-B',str(helper)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,preexec_fn=limits,timeout=180)
    assert result.returncode==0,result.stderr.decode()
    receipt=json.loads((tmp_path/'ACTUAL_REGISTRY_ROLE.json').read_text())
    assert receipt['status']=='ACTUAL_ORIGINAL_REGISTRY_AND_SPAWN_ROLE_CONTRACT_PASS'
    assert receipt['Core_loaded']is False and receipt['NPU']==0
    assert len(receipt['records'])==5
