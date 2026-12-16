"""Attach only the exact admitted original registry child, before Runtime."""
import os,sys
if os.environ.get('G55_PROCESS_ROLE')=='registry':
 try:
  import importlib.util,pathlib
  root=pathlib.Path(__file__).resolve().parent.parent
  expected=[sys.executable,'-m','vllm.model_executor.models.registry']
  assert list(sys.orig_argv)==expected
  p=root/'g55_lifecycle.py';s=importlib.util.spec_from_file_location('g55_registry_lifecycle',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
  # Parent rebases the inherited metadata to the exact registry subprocess.
  import json
  b=json.loads(os.environ['F2B_HOST_LEASE']);assert b['mode']=='registry'
  m.attach('registry')
 except BaseException:
  import traceback
  traceback.print_exc();os._exit(74)
