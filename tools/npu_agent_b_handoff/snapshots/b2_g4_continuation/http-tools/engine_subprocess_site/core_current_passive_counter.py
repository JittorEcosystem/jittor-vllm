"""Bounded observer for an existing lifecycle profile; never installs a profile.

No Framework import, wrappers/rebinding, Tensor access, stacks, sync or device API.
The original function still runs and rejects stale identities on every call.
"""
import hashlib
from pathlib import Path
import time
import types


class CoreCurrentCounter:
    def __init__(self, function, *, source_path, source_sha256, max_calls=8192,
                 max_markers=16, max_intervals=4096):
        path = Path(source_path).resolve(strict=True)
        if (not isinstance(function, types.FunctionType)
                or function.__name__ != 'core_build_is_current'
                or Path(function.__code__.co_filename).resolve(strict=True) != path
                or hashlib.sha256(path.read_bytes()).hexdigest() != source_sha256
                or function.__globals__.get(function.__name__) is not function):
            raise RuntimeError('passive timer source/function owner mismatch')
        if type(max_calls) is not int or not 1 <= max_calls <= 8192:
            raise ValueError('timer call limit')
        if type(max_markers) is not int or not 0 <= max_markers <= 16:
            raise ValueError('timer marker limit')
        if type(max_intervals) is not int or not 1 <= max_intervals <= 4096:
            raise ValueError('timer interval limit')
        self.max_intervals = max_intervals
        self.intervals = []
        self.interval_overflow = False
        self.error_overflow = False
        self.function = function
        self.code = function.__code__
        self.globals = function.__globals__
        self.max_calls = max_calls
        self.max_markers = max_markers
        self.enter_ns = None
        self.calls = self.returns = self.inclusive_ns = 0
        self.results = {'False': 0, 'dict': 0, 'None': 0, 'other': 0}
        self.errors = []
        self.markers = []
        self.attached_monotonic_ns = time.perf_counter_ns()
        self.detached_monotonic_ns = None
        self.source = {'path': str(path), 'sha256': source_sha256}

    def record_error(self, message):
        if len(self.errors) < 16:
            self.errors.append(message[:512])
        else:
            self.error_overflow = True

    def profile(self, frame, event, argument):
        try:
            self._observe(frame, event, argument)
        except Exception as error:
            # Only counter failures are isolated. The original callback and
            # actual target function execute outside this method unchanged.
            self.record_error('counter error: ' + type(error).__name__)

    def _observe(self, frame, event, argument):
        # Only the existing lifecycle callback invokes this; no setprofile here.
        if event not in ('call', 'return') or frame.f_code is not self.code:
            return
        now = time.perf_counter_ns()
        if frame.f_globals is not self.globals or self.globals.get('core_build_is_current') is not self.function:
            self.record_error('target owner changed')
            return
        if event == 'call':
            if self.enter_ns is not None:
                self.record_error('unexpected target recursion')
                return
            if self.calls >= self.max_calls:
                if not self.errors or self.errors[-1] != 'call budget exhausted':
                    self.record_error('call budget exhausted')
                return
            self.calls += 1
            self.enter_ns = now
        else:
            if self.enter_ns is None:
                if not self.errors or self.errors[-1] != 'unmatched target return':
                    self.record_error('unmatched target return')
                return
            start_ns = self.enter_ns
            elapsed = now - start_ns
            self.enter_ns = None
            self.returns += 1
            self.inclusive_ns += elapsed
            # Do not invoke bool/str on any nonbuiltin result or read a Tensor.
            label = 'False' if argument is False else 'dict' if type(argument) is dict else 'None' if argument is None else 'other'
            self.results[label] += 1
            if len(self.intervals) < self.max_intervals:
                self.intervals.append({'entry_monotonic_ns': start_ns,
                                       'return_monotonic_ns': now, 'result_type': label})
            else:
                self.interval_overflow = True
            if len(self.markers) < self.max_markers:
                self.markers.append({'call_index': self.calls,
                                     'return_monotonic_ns': now,
                                     'inclusive_ns': elapsed, 'result_type': label})

    def detach(self):
        if self.detached_monotonic_ns is not None:
            self.record_error('repeated timer detach')
        else:
            self.detached_monotonic_ns = time.perf_counter_ns()

    def snapshot(self):
        return {'schema': 'EXISTING_LIFECYCLE_CORE_CURRENT_COUNTER_V1',
                'source': self.source, 'calls': self.calls, 'returns': self.returns,
                'inclusive_ns': self.inclusive_ns, 'results': dict(self.results),
                'first_returns': list(self.markers), 'errors': list(self.errors),
                'intervals': list(self.intervals), 'interval_overflow': self.interval_overflow,
                'error_overflow': self.error_overflow,
                'target_active': self.enter_ns is not None,
                'attached_monotonic_ns': self.attached_monotonic_ns,
                'recording_detached_monotonic_ns': self.detached_monotonic_ns,
                'observed_until_monotonic_ns': time.perf_counter_ns(),
                'coverage': 'Engine bootstrap return attach until BaseProcess._bootstrap return profile removal; snapshot time is not recording coverage',
                'extra_Tensor_reads': 0, 'extra_operations': 0,
                'inclusive_is_not_disjoint_compute_or_request_time': True}
