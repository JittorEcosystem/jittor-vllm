#!/usr/bin/env python3
"""Isolated real controller Host check; fail before any Runtime import."""
import sys
from pathlib import Path
def audit(event,args):
 if event=='import'and args and args[0]in('jittor','jittor_core','jit_utils_core','torch','vllm','acl'):raise RuntimeError('Host-only controller check refused Runtime import: '+args[0])
sys.addaudithook(audit);sys.path.insert(0,str(Path(__file__).resolve().parent))
import json, importlib.metadata
config_path=Path(sys.argv[sys.argv.index('--config')+1])
config=json.loads(config_path.read_text())
for site in reversed(config['environment']['PYTHONPATH'].split(':')):
 if site:sys.path.insert(0,site)
import pytest, pluggy, iniconfig, packaging
assert pytest.__version__=='7.4.4'
assert Path(pytest.__file__).resolve().is_relative_to(Path(config['environment']['PYTHONPATH'].split(':')[0]).resolve())
print('EXACT_PYTHON_PYTEST_DEPENDENCY_PASS',pytest.__version__,flush=True)
from screening_controller import main
raise SystemExit(main())
