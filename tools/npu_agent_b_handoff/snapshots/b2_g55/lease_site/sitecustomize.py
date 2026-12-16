"""Private source-bound lease admission before any Framework import."""
import importlib.util
import json
import os
from pathlib import Path
import sys
if os.environ.get('F2B_HOST_LEASE'):
    try:
        path=Path(__file__).resolve().parent.parent/'fd_forwarding.py'
        spec=importlib.util.spec_from_file_location('exact_f2b_child_fd_forwarding',path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        _actual_child_lease=mod.from_environment()
        output=Path(os.environ['F2B_HOST_RECEIPT_DIR'])
        with(output/('python-lease-%d.json'%os.getpid())).open('x')as stream:json.dump(_actual_child_lease,stream)
    except BaseException as error:
        # sitecustomize otherwise suppresses exceptions and continues execution.
        try:
            with(Path(os.environ['F2B_HOST_RECEIPT_DIR'])/('python-refused-%d.json'%os.getpid())).open('x')as stream:
                json.dump(dict(type=type(error).__name__,error=str(error)),stream)
        finally:os._exit(74)
