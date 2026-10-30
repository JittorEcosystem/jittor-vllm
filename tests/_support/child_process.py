"""Bounded child execution for this standalone test suite.

Process-group termination and launch behavior adapted from Jittor's
 tests/_helpers/child_process.py at 2772b88f5a40cf0130e89d8256556ed2893d4d68.
Only the used Python-child API is retained. Environment path preparation is
local to this repository; it never searches or injects a Jittor checkout.
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

PYTHON = sys.executable
DEFAULT_TIMEOUT = 600
DRAIN_AFTER_KILL = 5
TIMEOUT_VARIABLES = ("JITTOR_TEST_CHILD_TIMEOUT", "JITTOR_TEST_SUBPROCESS_TIMEOUT")


def child_env(overrides=None, *, inherit=True, without_torch_mode=False, repo_paths=True):
    env = os.environ.copy() if inherit else {}
    env.update(overrides or {})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if without_torch_mode:
        for name in ("REAL_TORCH_SITE", "JITTOR_TORCH_SHIM", "JITTOR_TORCH_INDEPENDENT",
                     "JITTOR_TORCH_PROJECT_ROOT", "JITTOR_TORCH_RUNTIME_ROOT"):
            env.pop(name, None)
    if repo_paths:
        root = str(Path(__file__).resolve().parents[2])
        paths = [root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != root]
        env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def default_timeout(timeout=None):
    """The budget for one child. ``timeout=0`` means "no limit".

    A whole-suite runner has no natural bound -- capping it would only turn a
    long run into a failure -- so it opts out explicitly rather than by
    forgetting to pass anything.
    """
    if timeout is not None:
        return timeout or None
    for name in TIMEOUT_VARIABLES:
        configured = os.environ.get(name, "").strip()
        if configured.isdigit():
            return int(configured)
    return DEFAULT_TIMEOUT


def _timeout_failure(command, seconds):
    printable = command if isinstance(command, str) else " ".join(
        str(part) for part in command)
    return AssertionError(
        "child process did not finish within %d s: %s\n"
        "A cold child compiles the Jittor core, so this is a loaded machine or a "
        "cold cache far more often than a real hang. Raise "
        "JITTOR_TEST_CHILD_TIMEOUT if that is the case." % (seconds, printable)
    )


def _crash_isolated(command, env):
    """Put a shell between pytest and a child that is expected to crash.

    Jittor installs a *process-level* ``SIGCHLD`` handler (see
    ``src/utils/log.cc``). It **used to** quick-exit the parent whenever a
    direct child died from a signal rather than exiting, which made the standard
    technique -- "run the case that segfaults in a child so it cannot take the
    session down" -- do exactly what it was meant to prevent: the child aborts,
    the handler fires inside pytest, and pytest vanishes mid-run with no output
    at all (``-q`` buffers it, so it is lost). It read as "the runner broke", not
    "a test failed", and it cost two partitions an afternoon each (6.C31).

    ``64350894`` (2026-09-03) made that branch report the child and return
    instead, so the bare launch works now: with a parent that has imported
    jittor, a child killed by ``SIGSEGV`` leaves the parent alive and reports
    ``returncode == -11``. The shell is still worth keeping, for one reason: it
    turns a signal death into ``128 + signo`` (134 / 139), the shape the call
    sites here name in their failure messages. Note the converse -- a bare
    launch is the only way to see a negative ``returncode``, which is how
    ``tests/core/test_executor_python_threads.py`` recognises the signal it
    documents. That case must therefore not pass this option.

    ``gdb_path`` is cleared for the same reason ``tools/run_test_suite.py``
    clears it: Jittor's crash handler forks gdb for a backtrace, and gdb
    ptrace-stops the child first -- if gdb then dies, the child stays stopped
    forever and the timeout is the only thing that ends it.
    """
    env = dict(env or {})
    env.setdefault("gdb_path", "")
    if os.name != "posix":
        return command, env
    return ["/bin/sh", "-c", '"$@"; exit $?', "sh"] + command, env


def _kill_process_group(process):
    """SIGKILL the child *and everything it started*.

    ``subprocess.run(timeout=...)`` kills the direct child only, and then goes
    back into ``communicate()`` to drain the pipes. A grandchild -- a dataset
    worker, a compile pool, a job started by the ``crash_isolated`` shell --
    inherited the write end of that pipe and is not killed, so the drain waits
    for *it*: a helper asked for 300 s was measured still waiting at 600 s, and
    a hung grandchild turned into a hung session rather than a failing test
    (9.23).

    Children are started with ``start_new_session=True``, so the child is the
    leader of its own process group and one ``killpg`` reaches every descendant
    that did not deliberately leave it.
    """
    if os.name != "posix":
        process.kill()
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # Already reaped, or it left our session. The direct child is still
        # ours either way.
        try:
            process.kill()
        except ProcessLookupError:
            pass


def _drop_pipes(process):
    """Close the streams, for a survivor that outlived even the group kill.

    Whatever it is, it is not going to be waited for: reading its output is not
    what the caller asked for, and a helper that hangs here is the defect this
    whole path exists to remove.
    """
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is None:
            continue
        try:
            stream.close()
        except (OSError, ValueError):
            pass


def _run(command, env, timeout, cwd, text, check, input, merge_stderr,
         shell=False, inherit=True, without_torch_mode=False, repo_paths=True):
    seconds = default_timeout(timeout)
    # Jittor's own logging is not ASCII (op keys are separated by U+00AB), so
    # decoding a child's output by the ambient locale fails outright under
    # LANG=C. Decode as UTF-8 and never let a stray byte become the failure.
    decoding = {"encoding": "utf-8", "errors": "replace"} if text else {}
    options = dict(
        env=child_env(env, inherit=inherit,
                      without_torch_mode=without_torch_mode,
                      repo_paths=repo_paths),
        cwd=None if cwd is None else str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        shell=shell,
        **decoding
    )
    if input is not None:
        options["stdin"] = subprocess.PIPE
    if os.name == "posix":
        # The child leads its own process group; see _kill_process_group.
        options["start_new_session"] = True
    # Not subprocess.run: its timeout path kills the direct child and then
    # drains, which is exactly the wait a grandchild can hold open forever.
    process = subprocess.Popen(command, **options)
    try:
        stdout, stderr = process.communicate(input, timeout=seconds)
    except subprocess.TimeoutExpired as expired:
        _kill_process_group(process)
        try:
            process.communicate(timeout=DRAIN_AFTER_KILL)
        except subprocess.TimeoutExpired:
            _drop_pipes(process)
            try:
                process.wait(timeout=DRAIN_AFTER_KILL)
            except subprocess.TimeoutExpired:
                pass
        raise _timeout_failure(command, seconds) from expired
    except BaseException:
        # Ctrl-C, or a failure in this process: the same reasoning applies, and
        # leaving a detached group behind would outlive the session.
        _kill_process_group(process)
        _drop_pipes(process)
        try:
            process.wait(timeout=DRAIN_AFTER_KILL)
        except subprocess.TimeoutExpired:
            pass
        raise
    completed = subprocess.CompletedProcess(
        process.args, process.returncode, stdout, stderr)
    if check:
        completed.check_returncode()
    return completed


def run_python_child(args, *, env=None, timeout=None, cwd=None, text=True,
                     check=False, input=None, merge_stderr=False, inherit=True,
                     crash_isolated=False, without_torch_mode=False,
                     repo_paths=True):
    """Run ``[PYTHON, *args]`` against this tree, with a clear timeout.

    ``merge_stderr`` folds stderr into stdout, which is what most callers want
    when they print the child's output on failure.

    ``crash_isolated=True`` for a child that is *expected* to die from a signal
    -- see :func:`_crash_isolated`. Opt-in on purpose: it costs an extra shell
    and turns "killed by a signal" into "exited with 128 + signo", which is not
    what most callers want to assert. A timeout is no longer a reason to avoid
    it: the whole process group is killed, so the shell's own child goes with
    it (9.23).
    """
    command = [PYTHON] + [str(arg) for arg in args]
    if crash_isolated:
        command, env = _crash_isolated(command, env)
    return _run(command, env, timeout, cwd, text, check, input, merge_stderr,
                inherit=inherit, without_torch_mode=without_torch_mode,
                repo_paths=repo_paths)
