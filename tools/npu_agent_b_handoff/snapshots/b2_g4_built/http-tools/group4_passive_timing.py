"""Source-bound Host intervals around original HTTP work; never a device probe.

The existing callback remains authoritative. Its exception is persisted, then
re-raised unchanged. Missing or failed timing is a diagnostic failure, not a
reason to change the original model/client/lifecycle execution.
"""
import dis
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import BuiltinFunctionType, CodeType, ModuleType, FunctionType

PROFILE = 'SUPPORT4_PASSIVE_ORIGINAL_HTTP_HOST_INTERVALS_V1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_binding(config):
    assert sys.version_info[:2] == (3, 11), 'timing code/opcode contract requires actual B2 Python 3.11'
    item = config['group4_passive_timing']
    assert item['profile'] == PROFILE
    path = Path(item['binding'])
    assert sha(path) == item['sha256'], 'passive timing binding changed'
    binding = json.loads(path.read_text())
    assert binding['schema'] == PROFILE
    assert binding['diagnostic_only'] is True
    assert binding['Core_imports_max'] == config['Core_loads_max'] == 2
    assert binding['Core_builds_max'] == config['Core_builds'] == 0
    assert binding['core'] == dict(path=config['core_file'], sha256=config['core_sha256'])
    assert binding['record_limit'] == 8192 and binding['soft_horizon_seconds'] == 120
    assert binding['startup_horizon_seconds'] == config['http_startup_timeout_seconds'] == 600
    assert binding['windows_max'] == 2
    assert binding['milestone_limit'] == 128 and binding['artifact_limit_bytes'] == 16777216
    assert binding['additional_requests_ops_readbacks_syncs_Core_API_calls'] == 0
    assert config['support4_original_batch_chat'] is True
    assert config['httpx_timeout_seconds'] == config['http_process_contract']['shutdown_timeout_seconds'] == 60
    assert config['retries'] == 0
    assert (config['worker_timeout_seconds'], config['controller_timeout_seconds'],
            config['device_phase_timeout_seconds']) == (9120, 9240, 9360)
    return binding


def codes(path):
    result = {}
    def visit(code):
        result[code.co_qualname] = code
        for value in code.co_consts:
            if isinstance(value, CodeType):
                visit(value)
    visit(compile(Path(path).read_bytes(), str(path), 'exec', dont_inherit=True))
    return result


def verify(config):
    binding = read_binding(config)
    assert type(binding['sources']) is list and 1 <= len(binding['sources']) <= 16
    seen = set()
    for row in binding['sources']:
        path = Path(row['path'])
        assert path.is_absolute() and path.resolve() == path
        assert sha(path) == row['sha256'], 'timing target source changed'
        compiled = codes(path)
        assert row['functions'] and len(row['functions']) <= 16
        for name, role in row['functions'].items():
            assert name in compiled and type(role) is str and role
            key = (str(path), name)
            assert key not in seen, 'duplicate timing target'
            seen.add(key)
    assert 1 <= len(seen) <= 64
    owner = binding.get('frozen_compiler_owner')
    if owner:
        expected_path = str(Path(config['framework_directory']) / '_runtime/state.py')
        assert owner == dict(path=expected_path, sha256=sha(expected_path),
                             module='jittor._runtime.state', qualname='_FrozenCompilerModule')
    return binding


def frozen_type_source_matches(cls, expected):
    """Exact known class layout and method code, never generic subclass credit."""
    if not (type(cls) is type and cls.__bases__ == (ModuleType,)
            and cls.__module__ == 'jittor._runtime.state'
            and cls.__qualname__ == '_FrozenCompilerModule'):
        return False
    values = vars(cls)
    if set(values) != {'__module__', '__setattr__', '__delattr__', '__doc__'}:
        return False
    return all(type(values.get(name)) is FunctionType
               and values[name].__code__ == expected['_FrozenCompilerModule.' + name]
               for name in ('__setattr__', '__delattr__'))


def frozen_owner_metadata(module, module_name, binding, expected):
    result = dict(qualified=False, reason='not the exact approved compiler subclass')
    if module_name != 'jittor.build.compiler' or not isinstance(module, ModuleType) or not binding:
        return result
    cls = type(module)
    state = sys.modules.get('jittor._runtime.state')
    runtime_class = vars(state).get('_FrozenCompilerModule') if type(state) is ModuleType else None
    result.update(class_is_canonical_runtime_class=cls is runtime_class,
                  runtime_state_exact_ModuleType=type(state) is ModuleType,
                  class_source_method_codes_match=frozen_type_source_matches(cls, expected),
                  runtime_state_file=None if type(state) is not ModuleType else vars(state).get('__file__'))
    result['qualified'] = bool(result['class_is_canonical_runtime_class']
        and result['runtime_state_exact_ModuleType']
        and result['class_source_method_codes_match']
        and result['runtime_state_file'] == binding['path'])
    if result['qualified']:
        result['reason'] = 'exact canonical runtime class, pinned source and method code'
    return result


def interval_union(rows):
    pairs = sorted((r['begin_ns'], r['end_ns']) for r in rows)
    total = 0
    end = None
    for left, right in pairs:
        assert right >= left
        total += max(0, right - max(left, end if end is not None else left))
        end = max(end if end is not None else right, right)
    return total


class PassiveTiming:
    def __init__(self, config, role, previous):
        setup_begin = time.perf_counter_ns()
        assert role in ('API', 'EngineCore')
        self.binding = verify(config)
        self.config, self.role, self.previous = config, role, previous
        self.frozen_owner_binding = self.binding.get('frozen_compiler_owner')
        self.frozen_owner_codes = {}
        if self.frozen_owner_binding:
            owner = self.frozen_owner_binding
            expected_path = str(Path(config['framework_directory']) / '_runtime/state.py')
            assert owner == dict(path=expected_path, sha256=sha(expected_path),
                                 module='jittor._runtime.state', qualname='_FrozenCompilerModule')
            self.frozen_owner_codes = codes(expected_path)
        self.callback = self._dispatch
        self.thread = threading.get_ident()
        self.output = Path(config['output']) / ('PASSIVE_HTTP_TIMING.%s.%s.json' % (role, os.getpid()))
        self.targets = {}
        for row in self.binding['sources']:
            compiled = codes(row['path'])
            for name, label in row['functions'].items():
                self.targets[(row['path'], name)] = (compiled[name], row['module'], label)
        self.started_ns = time.perf_counter_ns()
        self.setup_wall_ns = self.started_ns - setup_begin
        self.request_started_ns = None
        self.records, self.pending, self.coroutines = [], {}, {}
        self.spans, self.errors, self.milestones = [], [], []
        self.owner_checks, self.owner_seen = [], set()
        self.unqualified_targets, self.excluded_prior_intervals = {}, []
        self.seen = set()
        self.disabled = False
        self.finished = False
        self.events = self.dropped = self.previous_wall_ns = self.previous_cpu_ns = 0
        self.unmeasured_fastpath_events = 0
        self.callback_wall_ns = self.callback_cpu_ns = 0
        self.native_export = None
        self.native_core = None
        self.native_identity = None
        self.mark('READY_SOURCE_BOUND_NO_RUNTIME_CALL')

    def mark(self, name, **fields):
        if len(self.milestones) < self.binding['milestone_limit']:
            self.milestones.append(dict(event=name, wall_ns=time.perf_counter_ns(), **fields))
        self.persist()

    def persist(self):
        try:
            body = json.dumps(self.receipt(), ensure_ascii=False, indent=2) + '\n'
            assert len(body.encode()) <= self.binding['artifact_limit_bytes'], 'timing artifact cap'
            temporary = self.output.with_suffix('.json.tmp')
            with temporary.open('w') as stream:
                stream.write(body)
            os.replace(temporary, self.output)
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception as error:
            self.disabled = True
            if len(self.errors) < 16:
                self.errors.append(dict(scope='observer_persistence', type=type(error).__name__, error=str(error)[:1024]))

    def failure(self, error, scope):
        self.disabled = True
        if len(self.errors) < 16:
            self.errors.append(dict(scope=scope, type=type(error).__name__, error=str(error)[:1024]))
        self.mark('DIAGNOSTIC_DISABLED_ORIGINAL_CONTINUES', scope=scope)

    def _source(self, frame):
        code = frame.f_code
        row = self.targets.get((code.co_filename, code.co_qualname))
        if row is None:
            return None
        expected, module_name, label = row
        module = sys.modules.get(module_name)
        exact_module = type(module) is ModuleType
        # Read the actual module dictionary through the built-in descriptor;
        # unknown subclasses still receive metadata only, never qualification.
        module_globals = ModuleType.__getattribute__(module, '__dict__') if isinstance(module, ModuleType) else None
        frozen = frozen_owner_metadata(module, module_name, self.frozen_owner_binding, self.frozen_owner_codes)
        qualified_module = exact_module or frozen['qualified']
        code_equal = code == expected
        owner_equal = qualified_module and module_globals is frame.f_globals
        file_equal = bool(module_globals is not None and module_globals.get('__file__') == code.co_filename)
        name_equal = frame.f_globals.get('__name__') == module_name
        target = (code.co_filename, code.co_qualname)
        owner_key = (code.co_filename, code.co_qualname, module_name,
                     id(module), id(type(module)), id(frame.f_globals))
        if (owner_key not in self.owner_seen or not code_equal
                or (not (owner_equal and name_equal and file_equal) and target not in self.unqualified_targets)):
            # Persist primitive metadata before any rejecting assertion. Do not
            # call repr/getattr on an unknown provider or relax canonical owner.
            def text(value):
                return value[:4096] if type(value) is str else None
            caller = frame.f_back
            row = dict(expected_module=module_name, role=label,
                source_file=code.co_filename, source_qualname=code.co_qualname,
                source_firstlineno=code.co_firstlineno,
                actual_frame_globals_name=text(frame.f_globals.get('__name__')),
                actual_frame_globals_file=text(frame.f_globals.get('__file__')),
                actual_module_present=module is not None,
                actual_module_type=dict(module=type(module).__module__,
                                        qualname=type(module).__qualname__),
                actual_module_name=text(module_globals.get('__name__')) if module_globals is not None else None,
                actual_module_file=text(module_globals.get('__file__')) if module_globals is not None else None,
                actual_module_identity=id(module) if module is not None else None,
                actual_frame_globals_identity=id(frame.f_globals),
                actual_module_globals_identity=id(module_globals) if module_globals is not None else None,
                exact_ModuleType=exact_module, frozen_compiler_qualification=frozen,
                canonical_module_file_matches=file_equal, globals_identity_matches=owner_equal,
                code_identity_matches=code_equal, globals_name_matches=name_equal,
                caller=None if caller is None else dict(file=caller.f_code.co_filename,
                    qualname=caller.f_code.co_qualname, line=caller.f_lineno),
                recorded_before_assertion=True)
            assert len(self.owner_checks) < 128, 'owner metadata cap'
            self.owner_checks.append(row)
            self.owner_seen.add(owner_key)
            self.persist()
        assert code_equal, 'actual timing target code changed'
        target = (code.co_filename, code.co_qualname)
        if not (owner_equal and name_equal and file_equal):
            if target not in self.unqualified_targets:
                proof = dict(self.owner_checks[-1], qualification='UNQUALIFIED',
                             reason='exact canonical module/globals owner not proved')
                self.unqualified_targets[target] = proof
                def matches(row):
                    source = row.get('source', {})
                    return (source.get('file'), source.get('qualname')) == target
                excluded = [row for row in self.records if matches(row)]
                self.excluded_prior_intervals.extend(excluded)
                self.records = [row for row in self.records if not matches(row)]
                self.pending = {key: row for key, row in self.pending.items() if not matches(row)}
                self.coroutines = {key: row for key, row in self.coroutines.items() if not matches(row)}
                self.spans = [row for row in self.spans if not matches(row)]
                self.mark('TARGET_UNQUALIFIED_ORIGINAL_AND_OTHER_TARGETS_CONTINUE',
                          source_file=target[0], source_qualname=target[1], role=label,
                          excluded_prior_interval_count=len(excluded))
            return None  # No interval or canonical-owner credit for this target.
        if target in self.unqualified_targets:
            return None  # No automatic requalification within a run.
        return label

    def _native(self, argument):
        if type(argument) is not BuiltinFunctionType or argument.__name__ != 'sync_all':
            return False
        jt = sys.modules.get('jittor')
        core = vars(jt).get('core') if type(jt) is ModuleType else None
        if type(core) is not ModuleType or vars(core).get('sync_all') is not argument:
            return False
        if self.native_export is None:
            path = Path(vars(core)['__file__']).resolve(strict=True)
            assert str(path) == self.binding['core']['path']
            assert sha(path) == self.binding['core']['sha256'], 'actual native timing Core changed'
            self.native_core, self.native_export = core, argument
            self.native_identity = dict(path=str(path), sha256=self.binding['core']['sha256'], export='sync_all')
        assert core is self.native_core and argument is self.native_export
        return True

    def _handle(self, frame, event, argument):
        if threading.get_ident() != self.thread:
            return
        now = time.perf_counter_ns()
        label = self._source(frame) if event in ('call', 'return') else None
        # An API can spend most of its original 600s startup allowance before
        # the first client call. Keep startup and first request distinguishable;
        # neither window extends any original supervisor/client deadline.
        if event == 'call' and label in ('api_request', 'execute_model') and self.request_started_ns is None:
            self.request_started_ns = now
            self.mark('FIRST_API_HANDLER_WINDOW' if self.role == 'API' else
                      'FIRST_EXECUTE_MODEL_WINDOW_INCLUDING_POSSIBLE_WARMUP')
        anchor = self.request_started_ns if self.request_started_ns is not None else self.started_ns
        horizon = self.binding['soft_horizon_seconds'] if self.request_started_ns is not None else self.binding['startup_horizon_seconds']
        if now - anchor > horizon * 1000000000:
            self.disabled = True
            self.mark('SOFT_HORIZON_ORIGINAL_CALLBACK_STILL_FORWARDED')
            return
        if len(self.records) + len(self.excluded_prior_intervals) >= self.binding['record_limit']:
            self.dropped += 1
            self.disabled = True
            self.mark('RECORD_CAP_ORIGINAL_CALLBACK_STILL_FORWARDED')
            return
        if event in ('c_call', 'c_return', 'c_exception'):
            if not self._native(argument):
                return
            key = ('native', id(argument))
            label = 'existing_core.sync_all'
            kind = 'native_host_boundary'
            enter, suspend, normal = event == 'c_call', False, event == 'c_return'
        elif event in ('call', 'return'):
            if label is None:
                return
            key, kind = ('python', id(frame)), 'python_active_segment'
            enter = event == 'call'
            opcode = dis.opname[frame.f_code.co_code[frame.f_lasti]] if frame.f_lasti >= 0 else ''
            suspend = not enter and opcode in ('YIELD_VALUE', 'YIELD_FROM')
            normal = not enter and opcode in ('RETURN_VALUE', 'RETURN_CONST')
        else:
            return
        if enter:
            assert key not in self.pending, 'duplicate active timing frame'
            self.pending[key] = dict(role=label, kind=kind,
                window=('first_api_handler' if self.role == 'API' else
                        'first_execute_model_including_possible_warmup') if self.request_started_ns is not None else 'startup',
                begin_ns=now, cpu_begin_ns=time.thread_time_ns())
            if kind == 'python_active_segment':
                self.pending[key]['source'] = dict(file=frame.f_code.co_filename,
                    qualname=frame.f_code.co_qualname, firstlineno=frame.f_code.co_firstlineno)
                caller = frame.f_back
                self.pending[key]['caller'] = None if caller is None else dict(
                    file=caller.f_code.co_filename, qualname=caller.f_code.co_qualname, lineno=caller.f_lineno)
            if kind == 'python_active_segment' and frame.f_code.co_flags & (0x20 | 0x80 | 0x200):
                self.coroutines.setdefault(key, dict(role=label, begin_ns=now, source=self.pending[key]['source']))
            milestone = ('enter', label)
        else:
            row = self.pending.pop(key, None)
            if row is None:
                return  # An already-running function may predate installation.
            row.update(end_ns=now, cpu_end_ns=time.thread_time_ns(), terminal=event,
                       normal_return=normal, suspended=suspend)
            self.records.append(row)
            if key in self.coroutines and not suspend:
                span = self.coroutines.pop(key)
                span.update(end_ns=now, kind='coroutine_span_includes_await', normal_return=normal)
                self.spans.append(span)
            milestone = ('exit', label)
        if milestone not in self.seen:
            self.seen.add(milestone)
            self.mark('FIRST_SOURCE_BOUND_' + milestone[0].upper(), role=label)
        elif len(self.records) and len(self.records) % 256 == 0:
            self.persist()

    def _dispatch(self, frame, event, argument):
        # Forward every original callback exactly once. Unrelated Python/C
        # events need no sidecar clock calls, horizon checks or owner lookups.
        # Fast-path dispatch cost is unmeasured UNKNOWN, never reported as zero.
        eligible = ((event in ('call', 'return') and
                     (frame.f_code.co_filename, frame.f_code.co_qualname) in self.targets)
                    or (event in ('c_call', 'c_return', 'c_exception') and
                        type(argument) is BuiltinFunctionType and argument.__name__ == 'sync_all'))
        if not eligible:
            self.unmeasured_fastpath_events += 1
            if self.previous is not None:
                try:
                    self.previous(frame, event, argument)
                except BaseException as error:
                    try:
                        self.failure(error, 'original_callback_exception_rethrown')
                    except BaseException:
                        self.disabled = True
                    raise
            return
        measuring = not self.disabled and threading.get_ident() == self.thread
        begin = time.perf_counter_ns() if measuring else 0
        cpu = time.thread_time_ns() if measuring else 0
        try:
            if self.previous is not None:
                old_begin = time.perf_counter_ns() if measuring else 0
                old_cpu = time.thread_time_ns() if measuring else 0
                try:
                    self.previous(frame, event, argument)
                except BaseException as error:
                    try:
                        self.failure(error, 'original_callback_exception_rethrown')
                    except BaseException:
                        # Evidence persistence cannot replace the exact
                        # authoritative callback exception being propagated.
                        self.disabled = True
                    raise
                finally:
                    if measuring:
                        self.previous_wall_ns += time.perf_counter_ns() - old_begin
                        self.previous_cpu_ns += time.thread_time_ns() - old_cpu
            if not self.disabled:
                try:
                    self._handle(frame, event, argument)
                except (KeyboardInterrupt, SystemExit, GeneratorExit) as error:
                    try:
                        self.failure(error, 'control_exception_rethrown')
                    except BaseException:
                        self.disabled = True
                    raise
                except Exception as error:
                    self.failure(error, 'timing_observer')
        finally:
            if measuring:
                self.events += 1
                self.callback_wall_ns += time.perf_counter_ns() - begin
                self.callback_cpu_ns += time.thread_time_ns() - cpu

    def install(self):
        assert sys.getprofile() is self.previous, 'profile chain changed before timing install'
        sys.setprofile(self.callback)
        return self

    def receipt(self):
        roles = {}
        for row in self.records:
            roles.setdefault(row['role'], []).append(row)
        return dict(schema=PROFILE, diagnostic_only=True, counts_as_support_PASS=False,
                    pid=os.getpid(), process_role=self.role, thread_id=self.thread,
                    status='DIAGNOSTIC_ERROR' if self.errors else ('PARTIAL_DISABLED' if self.disabled else ('DIAGNOSTIC_PARTIAL_UNQUALIFIED_TARGETS' if self.unqualified_targets else 'HOST_INTERVALS_RECORDED')),
                    finished=self.finished, started_ns=self.started_ns,
                    setup_wall_ns=self.setup_wall_ns,
                    request_started_ns=self.request_started_ns if self.role == 'API' else None,
                    first_execute_model_including_possible_warmup_ns=self.request_started_ns if self.role == 'EngineCore' else None,
                    bounds=dict(record_limit=self.binding['record_limit'], soft_horizon_seconds=self.binding['soft_horizon_seconds'],
                                startup_horizon_seconds=self.binding['startup_horizon_seconds'], windows_max=2),
                    intervals=self.records, pending=list(self.pending.values()), coroutine_spans=self.spans,
                    suspended_or_pending_coroutines=list(self.coroutines.values()), milestones=self.milestones,
                    errors=self.errors, dropped=self.dropped, native_identity=self.native_identity,
                    target_owner_checks=self.owner_checks,
                    unqualified_targets=list(self.unqualified_targets.values()),
                    excluded_prior_intervals_not_in_qualified_totals=self.excluded_prior_intervals,
                    per_role={name:dict(count=len(rows), inclusive_ns=sum(r['end_ns']-r['begin_ns'] for r in rows),
                                       union_ns=interval_union(rows)) for name, rows in roles.items()},
                    all_recorded_union_ns=interval_union(self.records),
                    callback=dict(events=self.events, unmeasured_fastpath_events=self.unmeasured_fastpath_events,
                        measurement_scope='Eligible target callbacks only; unrelated forwarding overhead UNKNOWN', inclusive_wall_ns=self.callback_wall_ns,
                                  inclusive_thread_cpu_ns=self.callback_cpu_ns,
                                  original_callback_wall_ns=self.previous_wall_ns,
                                  original_callback_thread_cpu_ns=self.previous_cpu_ns,
                                  sidecar_measured_wall_ns=self.callback_wall_ns-self.previous_wall_ns,
                                  uninstrumented_CPython_dispatch_overhead='UNKNOWN'),
                    thread_scope='Original callback thread only; other threads and C++ internal work unobserved',
                    interpretation='Instrumented Host intervals overlap and include callback overhead; no disjoint partition or pure kernel/JIT claim. Coroutine spans include awaits; active segments do not.',
                    JIT_internals='UNKNOWN', pure_kernel_time='UNKNOWN',
                    additional_requests_ops_readbacks_syncs_Core_API_calls=0)

    def finish(self):
        if sys.getprofile() is self.callback:
            sys.setprofile(self.previous)
        self.finished = True
        self.mark('FINISH_NO_ADDITIONAL_TARGET_CALLS')
        return self.receipt()
