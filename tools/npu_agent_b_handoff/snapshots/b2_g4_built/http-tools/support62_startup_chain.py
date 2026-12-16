"""Run the unchanged lifecycle observer before official OTel sitecustomize.

Loaded by this receiver's independent venv .pth. This does not replace the
CPython/OTel sitecustomize and does not import the Framework or native Core.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys
PATH=Path(__file__).resolve().parent/'engine_subprocess_site/sitecustomize.py'
SHA='c08ea41a7500a73095637e33b621db85305a2a9fb51ab0c0a7f47d822cd1ef95'
assert hashlib.sha256(PATH.read_bytes()).hexdigest()==SHA
if '_support62_lifecycle_startup' not in sys.modules:
    spec=importlib.util.spec_from_file_location('_support62_lifecycle_startup',PATH)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    sys._support62_startup_chain={'source':str(PATH),'sha256':SHA,'via':'independent standard venv .pth before official sitecustomize'}
