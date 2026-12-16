"""Actual one-process batch worker; called only with the inherited V2 lease."""
import json
import os
from pathlib import Path
import sys
import time
WORKER_ENTRY_WALL_NS = time.time_ns()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import routine_shared_runtime
lease_fd, lifetime_watch = routine_shared_runtime.attach_lease()
import run_upstream_tests as runner

if __name__ == '__main__':
    config_path = Path(sys.argv[1]).resolve(strict=True)
    config = json.loads(config_path.read_text())
    if os.environ.get('JITTOR_NO_BUILD') != '1':
        raise RuntimeError('existing Core only; building is forbidden')
    if any(name in sys.modules for name in ('torch', 'jittor', 'jittor_core')):
        raise RuntimeError('batch must start without a previously loaded framework')
    native_imports = []
    def audit(event, arguments):
        if (event == 'import' and arguments and arguments[0] == 'jittor_core'
                and len(arguments) > 1 and isinstance(arguments[1], str)
                and arguments[1].endswith('.so')):
            native_imports.append({'module': arguments[0], 'path': arguments[1]})
    sys.addaudithook(audit)
    os.chdir(runner.SNAPSHOT)  # unchanged official relative selectors resolve here
    evidence = Path(config['batch_evidence'])
    status = 2
    try:
        status = runner.execute_single_session('jittor', 'npu', str(evidence),
                                               config['pytest_arguments'])
    except BaseException as error:
        # Preserve the real interpreter termination status even when the
        # frontend fails before execute() can return a pytest status.
        status = ((0 if error.code is None else error.code % 256
                   if isinstance(error.code, int) else 1)
                  if isinstance(error, SystemExit) else 1)
        raise
    finally:
        core = sys.modules.get('jittor_core')
        observation = {'worker_pid': os.getpid(), 'native_import_events': native_imports,
                       'actual_loaded_core': getattr(core, '__file__', None),
                       'native_module_id': id(core) if core else None,
                       'core_builds': 0, 'exit_status': status,
                       'build_guard': os.environ.get('JITTOR_NO_BUILD'),
                       'worker_entry_wall_ns': WORKER_ENTRY_WALL_NS,
                       'worker_exit_observation_wall_ns': time.time_ns(),
                       'scope': 'actual Python audit native import events and final loaded module'}
        with Path(str(evidence) + '.core-imports.json').open('x') as handle:
            json.dump(observation, handle, indent=2)
            handle.write('\n')
    raise SystemExit(status)
