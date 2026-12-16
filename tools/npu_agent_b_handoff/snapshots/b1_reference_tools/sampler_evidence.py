"""Bounded evidence for one unchanged official Sampler node; no math replacement."""
import hashlib
import inspect
import json
import math
import re
from pathlib import Path
import struct
import sys

SAMPLER_NODE = 'tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[2-1-cuda:0]'
SAMPLER_SOURCE_SHA256 = 'f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216'
TEST_SOURCE_SHA256 = 'ee73dd66f7d2c5f9e69aa9b59fdcc79a4bdf4517d4564f2a36ee21ff6f43f640'
INITIAL_F32 = struct.unpack('f', struct.pack('f', 0.01))[0]
FIRST_EVALUATION_LINE = 402
WITNESS_BOUNDARY = 'after_first_original_scalar_assert_before_loop_advance'


def _require(ok, message):
    if not ok:
        raise RuntimeError('Sampler evidence refused: ' + message)


def _row(value, kind):
    _require(type(value) is list and len(value) == 1 and
             type(value[0]) is list and len(value[0]) == 1024, kind + ' shape')
    result = value[0]
    if kind == 'mask':
        _require(all(type(v) is bool for v in result), 'mask values must be bool')
    else:
        _require(all(type(v) in (int, float) for v in result), kind + ' numeric values')
    return result


def validate_input(values, mask):
    x, m = _row(values, 'input'), _row(mask, 'mask')
    _require(all(v == INITIAL_F32 for v in x), 'original float32 constant logits changed')
    _require(m == [True] * 2 + [False] * 1022, 'wrong official mask')


def validate_output(values, original):
    out, x = _row(values, 'output'), _row(original, 'input')
    _require(out[:2] == [-math.inf] * 2, 'masked columns must be negative infinity')
    _require(out[2:] == x[2:] and all(math.isfinite(v) for v in out[2:]),
             'unmasked logits changed or are not finite')


def validate_identity(identity, dtype, physical, stage='execution'):
    _require(identity.get('owner') == 'jittor.Var' and
             identity.get('tensor_origin', {}).get('contract_matches') is True,
             'Tensor/getter source owner')
    _require(identity.get('stage') == stage and identity.get('device') == 'npu:0' and
             identity.get('location') in (('none', 'device') if stage == 'graph' else ('device',)) and
             identity.get('placement_backend') == 2 and identity.get('device_id') == 0,
             'Tensor must be device-resident ACL backend2 user0')
    _require(identity.get('shape') == [1, 1024] and identity.get('dtype') == dtype,
             'Tensor dtype/shape')
    sdk = identity.get('sdk_mapping', {})
    _require(sdk.get('backend') == 'acl' and sdk.get('api_device_type') == 'cuda' and
             sdk.get('user_device') == 0 and str(sdk.get('physical_device')) == str(physical)
             and sdk.get('runtime_masked') is True and
             identity.get('sdk_mapping_scope') == 'authenticated_runtime_mapping', 'physical SDK mapping')


def parse_launch_history(raw):
    """Only the pinned native report syntax; missing/truncated evidence refuses."""
    _require(type(raw) is str and len(raw) < 65536, 'bounded native launch report')
    _require('[Recent launch candidates] backend=acl device=0 stream=' in raw,
             'native launch backend/device')
    rows = []
    for line in raw.splitlines():
        if not line.startswith('  seq='):
            continue
        match = re.fullmatch(r'  seq=(\d+) stream=(\d+) op=(\S+) id=(\d+)(?: fused_ids=\[[^\]]*\])? python=(.+)', line)
        _require(match is not None, 'unrecognized launch record')
        rows.append(dict(sequence=int(match[1]), stream=int(match[2]),
                         operation=match[3], operation_id=int(match[4]), site=match[5]))
    return rows


def validate_launches(before, after, source):
    initial, final = parse_launch_history(before), parse_launch_history(after)
    high = max((r['sequence'] for r in initial), default=0)
    expected = str(Path(source).resolve()) + ':394'
    fresh = [r for r in final if r['sequence'] > high and r['site'] == expected
             and r['operation'] in ('fused_op', 'ternary')]
    _require(bool(fresh), 'new original Sampler mask ACL launch is missing')
    return fresh


def _witness_bytes(payload):
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()


def make_launch_witness(before, first_evaluation, source, official_file, context):
    """Detach one existing native report at the original first-evaluation edge.

    This is a read of the public launch history, not a native launch callback.
    The exact source/op/backend/device predicate is unchanged. If that bounded
    report has already lost the mask event, it must refuse rather than infer it.
    """
    selected = validate_launches(before, first_evaluation, source)
    payload = dict(schema='SAMPLER_EARLY_ACL_WITNESS_V1', before=before,
        first_evaluation=first_evaluation, source_file=str(source),
        official_file=str(official_file), context=dict(context), selected=selected,
        capture_count=1, public_read_only_api='async_launch_history(acl,0)',
        added_sync=False, added_tensor_work=False)
    payload['sha256'] = hashlib.sha256(_witness_bytes(payload)).hexdigest()
    validate_launch_witness(payload, source, official_file)
    return payload


def validate_launch_witness(witness, source, official_file):
    _require(type(witness) is dict, 'first-evaluation ACL witness is missing')
    payload = {k: v for k, v in witness.items() if k != 'sha256'}
    _require(len(_witness_bytes(payload)) <= 196608, 'bounded independent ACL witness')
    _require(hashlib.sha256(_witness_bytes(payload)).hexdigest() == witness.get('sha256'),
             'independent ACL witness overwritten or changed')
    _require(witness.get('schema') == 'SAMPLER_EARLY_ACL_WITNESS_V1' and
             type(witness.get('capture_count')) is int and witness.get('capture_count') == 1 and
             witness.get('public_read_only_api') == 'async_launch_history(acl,0)' and
             witness.get('added_sync') is False and witness.get('added_tensor_work') is False,
             'ACL witness collection contract')
    _require(witness.get('source_file') == source and witness.get('official_file') == official_file,
             'ACL witness original source binding')
    _require(witness.get('context') == dict(boundary=WITNESS_BOUNDARY,
        line=FIRST_EVALUATION_LINE, batch_idx=0, previous_token_id=0,
        sampler_method_returns=1, original_input_same=True, original_mask_same=True),
        'ACL witness must follow the first original scalar assertion')
    selected = validate_launches(witness.get('before'), witness.get('first_evaluation'), source)
    _require(selected == witness.get('selected'), 'ACL witness event association changed')
    return selected


def validate_evidence(evidence, physical):
    _require(not evidence.get('first_error') and not evidence.get('original_call_failed'),
             'original call/observer failed')
    _require(evidence.get('node') == SAMPLER_NODE and evidence.get('method_calls') == 1 and
             evidence.get('method_returns') == 1 and evidence.get('official_returns_observed') == 1,
             'one original method and official return required')
    _require(evidence.get('source_sha256') == SAMPLER_SOURCE_SHA256 and
             evidence.get('official_source_sha256') == TEST_SOURCE_SHA256,
             'original source identity')
    for name, dtype in [('input', 'torch.float32'), ('mask', 'torch.bool'), ('output', 'torch.float32')]:
        validate_identity(evidence.get('identities', {}).get(name, {}), dtype, physical)
    for name, dtype in [('input', 'torch.float32'), ('mask', 'torch.bool'), ('output', 'torch.float32')]:
        validate_identity(evidence.get('graph_identities', {}).get(name, {}), dtype, physical, 'graph')
    _require(evidence.get('initial_values_basis') == 'pinned_original_full_literal_not_runtime_read',
             'initial constant provenance')
    validate_input([[INITIAL_F32] * 1024], evidence.get('mask_values'))
    validate_output(evidence.get('output_values'), [[INITIAL_F32] * 1024])
    selected = validate_launch_witness(evidence.get('acl_submission_witness'),
        evidence.get('source_file', ''), evidence.get('official_source_file', ''))
    _require(selected == evidence.get('mask_acl_launches'), 'saved mask submission differs')
    _require(evidence.get('same_input_output_object') is True and
             evidence.get('official_locals_match') is True, 'original in-place object identity')
    _require(evidence.get('readback_device') == 'cpu' and evidence.get('readback_location') == 'cpu' and
             evidence.get('readback_placement_backend') == 0 and
             evidence.get('readback_values') == evidence.get('output_values'),
             'original explicit CPU readback differs')


def reports_passed(record, physical):
    if record.get('collected') != [SAMPLER_NODE] or record.get('collection_errors'):
        return False
    reports = record.get('reports', [])
    if not (len(reports) == 3 and {r['when'] for r in reports} == {'setup', 'call', 'teardown'}
            and all(r['nodeid'] == SAMPLER_NODE and r['outcome'] == 'passed'
                    and not r['wasxfail'] for r in reports)):
        return False
    try:
        validate_evidence(record.get('sampler_evidence', {}), physical)
    except (RuntimeError, TypeError, KeyError):
        return False
    return True


class SamplerObserver:
    """Profile original call/return frames; never wrap or replace their code.

    Necessary source-bound snapshots read the original tensors. No to(), new
    tensor, operation replacement or second sampler invocation occurs.
    """
    def __init__(self, item, snapshot, record, physical, official_file, launch_history):
        self.item = item
        self.snapshot = snapshot
        self.launch_history = launch_history
        self.physical = physical
        self.evidence = record.setdefault('sampler_evidence', dict(
            node=SAMPLER_NODE, method_calls=0, method_returns=0,
            official_returns_observed=0, identities={},
            observation='Graph metadata without evaluation at original method entry/return; execution evidence after original .cpu()/assertions, before cleanup sync; no replacement math.'))
        path = Path(official_file).resolve(strict=True)
        _require(item.nodeid == SAMPLER_NODE and Path(item.obj.__code__.co_filename).resolve() == path,
                 'unexpected official code/node')
        self.evidence['official_source_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.evidence['official_source_file'] = str(path)
        _require(self.evidence['official_source_sha256'] == TEST_SOURCE_SHA256, 'official file changed')
        module = sys.modules.get('vllm.v1.sample.sampler')
        _require(module is not None, 'original Sampler module not already loaded')
        self.method = vars(module)['Sampler'].apply_logits_processors
        self.method_code = self.method.__code__
        src = Path(inspect.getsourcefile(self.method)).resolve(strict=True)
        _require(src == Path(module.__file__).resolve() and
                 Path(self.method_code.co_filename).resolve() == src, 'Sampler code provenance')
        self.evidence.update(source_file=str(src), source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
        _require(self.evidence['source_sha256'] == SAMPLER_SOURCE_SHA256, 'Sampler source changed')
        self.official_code = item.obj.__code__
        self.input = self.mask = None
        self._sealed_launch_witness = None

    @staticmethod
    def attribute_sources(tensor):
        """Describe existing descriptors without invoking them or their getters."""
        sources = {}
        for name in ('device', 'location', 'placement_backend', 'device_id'):
            row = sources[name] = {}
            try:
                descriptor = inspect.getattr_static(tensor, name)
                owner = next((cls for cls in type(tensor).__mro__
                              if vars(cls).get(name) is descriptor), None)
                row['descriptor_type'] = dict(module=type(descriptor).__module__,
                                              qualname=type(descriptor).__qualname__)
                row['defining_class'] = (dict(module=owner.__module__, qualname=owner.__qualname__)
                                         if owner else None)
                function = descriptor.fget if isinstance(descriptor, property) else descriptor
                code = getattr(function, '__code__', None)
                module = sys.modules.get(owner.__module__) if owner else None
                path = code.co_filename if code else vars(module).get('__file__') if module else None
                row['source_kind'] = 'python_getter_or_method' if code else 'defining_class_module'
                if path:
                    source = Path(path).resolve(strict=True)
                    row.update(source_file=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
                else:
                    row.update(source_file=None, source_sha256=None)
            except Exception as error:
                row['error'] = dict(type=type(error).__name__, message=str(error)[:500])
        return sources

    def capture(self, name, tensor, dtype, stage='execution'):
        # Persist the existing strict snapshot's metadata before it can reject.
        # Reuse its reads; do not query the Tensor again or materialize it here.
        observation = self.evidence.setdefault('tensor_observations', {}).setdefault(stage, {}).setdefault(name, {})
        observation['attribute_sources'] = self.attribute_sources(tensor)
        identity = self.snapshot(tensor, observation, stage)
        key = 'graph_identities' if stage == 'graph' else 'identities'
        self.evidence.setdefault(key, {})[name] = identity
        validate_identity(identity, dtype, self.physical, stage)
        return identity

    def observe(self, frame, event, arg):
        try:
            self._observe(frame, event, arg)
        except Exception as error:
            self.evidence.setdefault('first_error', dict(type=type(error).__name__,
                message=str(error), event=event, function=frame.f_code.co_name))
            if frame.f_code is self.official_code and event == 'return':
                # An exceptional return also has arg=None. Defer diagnostics
                # to finish on a successful pytest outcome; preserve any real
                # original exception already unwinding through this frame.
                return
            raise

    def trace_first_evaluation(self, frame, event, arg):
        """Trace only the pinned official frame; never evaluate a Tensor here.

        On the second visit to its for-header, token_id still equals zero:
        the original token0 scalar assertion has just completed, before the
        remaining 1023 assertions can overwrite the native history. The
        existing profile observer continues to own method/return snapshots.
        """
        if frame.f_code is not self.official_code:
            return None
        if (event == 'line' and frame.f_lineno == FIRST_EVALUATION_LINE and
                frame.f_locals.get('token_id') == 0 and
                frame.f_locals.get('batch_idx') == 0):
            try:
                _require(self._sealed_launch_witness is None, 'ACL witness must not be overwritten')
                _require(self.evidence['method_returns'] == 1 and
                         frame.f_locals.get('fake_logits') is self.input and
                         frame.f_locals.get('mask') is self.mask,
                         'first-evaluation frame/input provenance')
                context = dict(boundary=WITNESS_BOUNDARY, line=frame.f_lineno,
                    batch_idx=0, previous_token_id=0, sampler_method_returns=1,
                    original_input_same=True, original_mask_same=True)
                witness = make_launch_witness(self.evidence['launch_history_before'],
                    self.launch_history(), self.evidence['source_file'],
                    self.evidence['official_source_file'], context)
                # Two detached copies: an immutable private string and a JSON
                # payload for delivery. No pointer back into the native ring.
                self._sealed_launch_witness = _witness_bytes(witness)
                self.evidence['acl_submission_witness'] = json.loads(self._sealed_launch_witness)
            except Exception as error:
                self.evidence.setdefault('first_error', dict(type=type(error).__name__,
                    message=str(error), event=WITNESS_BOUNDARY, function='trace_first_evaluation'))
                raise
        return self.trace_first_evaluation

    def _observe(self, frame, event, arg):
        if frame.f_code is self.method_code and event == 'call':
            self.evidence['method_calls'] += 1
            _require(self.evidence['method_calls'] == 1, 'repeated Sampler method')
            self.input = frame.f_locals['logits']
            self.mask = frame.f_locals['sampling_metadata'].allowed_token_ids_mask
            self.capture('input', self.input, 'torch.float32', 'graph')
            self.capture('mask', self.mask, 'torch.bool', 'graph')
            self.evidence['initial_values_basis'] = 'pinned_original_full_literal_not_runtime_read'
            self.evidence['launch_history_before'] = self.launch_history()
        elif frame.f_code is self.method_code and event == 'return':
            self.evidence['method_returns'] += 1
            if arg is None:
                self.evidence['method_return_without_tensor'] = True
                return
            self.evidence['same_input_output_object'] = arg is self.input and frame.f_locals['logits'] is self.input
            _require(self.evidence['same_input_output_object'], 'Sampler did not preserve original in-place object')
            self.output = arg
            self.capture('output', arg, 'torch.float32', 'graph')
        elif frame.f_code is self.official_code and event == 'return':
            self.evidence['official_returns_observed'] += 1
            self.evidence['official_locals_match'] = (frame.f_locals.get('fake_logits') is self.input
                and frame.f_locals.get('mask') is self.mask)
            readback = frame.f_locals.get('logits')
            if readback is None:
                self.evidence['readback_not_reached'] = True
                return
            self.readback = readback

    def complete(self):
        """Only after a successful original call, before existing cleanup sync."""
        try:
            self.evidence['launch_history_after'] = self.launch_history()
            witness = self.evidence.get('acl_submission_witness')
            _require(self._sealed_launch_witness is not None and
                     self._sealed_launch_witness == _witness_bytes(witness),
                     'independent first-evaluation witness missing or overwritten')
            self.evidence['mask_acl_launches'] = validate_launch_witness(witness,
                self.evidence['source_file'], self.evidence['official_source_file'])
            for name, tensor, dtype in [('input', self.input, 'torch.float32'),
                    ('mask', self.mask, 'torch.bool'), ('output', self.output, 'torch.float32')]:
                self.capture(name, tensor, dtype)
            # Values of the original host readback are already evaluated by
            # the official assertions. The mask read below requires actual
            # residency first; it never materializes an unexecuted graph.
            self.evidence['readback_device'] = str(self.readback.device)
            self.evidence['readback_location'] = self.readback.location()
            self.evidence['readback_placement_backend'] = self.readback.placement_backend
            _require(self.evidence['readback_device'] == 'cpu' and
                     self.evidence['readback_location'] == 'cpu' and
                     self.evidence['readback_placement_backend'] == 0,
                     'original readback must already be materialized on CPU')
            self.evidence['mask_values'] = self.mask.tolist()
            self.evidence['readback_values'] = self.readback.tolist()
            self.evidence['output_values'] = self.evidence['readback_values']
            validate_input([[INITIAL_F32] * 1024], self.evidence['mask_values'])
            validate_output(self.evidence['output_values'], [[INITIAL_F32] * 1024])
        except Exception as error:
            self.evidence.setdefault('first_error', dict(type=type(error).__name__,
                message=str(error), event='after_original_assertions_before_cleanup_sync', function='complete'))
            raise

    def finish(self):
        if self.evidence.get('first_error'):
            raise RuntimeError(self.evidence['first_error']['message'])
        validate_evidence(self.evidence, self.physical)
