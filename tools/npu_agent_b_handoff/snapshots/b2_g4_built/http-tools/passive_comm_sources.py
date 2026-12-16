"""Bounded passive evidence; never import Framework or call communication APIs."""
import hashlib
import ast
import json
import marshal
import os
from pathlib import Path
import sys
import time
from types import FunctionType, ModuleType


API = ('is_available', 'is_initialized', 'is_backend_available', 'is_gloo_available',
       'is_hccl_available', 'init_process_group', 'destroy_process_group',
       'get_rank', 'get_world_size', 'get_backend', 'get_default_store', 'FileStore')


class PassiveCommunicationSources:
    def __init__(self, site, capacity=96, dependency_site=None):
        self.site = Path(site)
        dependencies = self.site if dependency_site is None else Path(dependency_site)
        self.files = {str((self.site if p.startswith('jittor_vllm/') else dependencies) / p) for p in (
            'vllm/v1/worker/gpu_worker.py', 'vllm/distributed/parallel_state.py',
            'jittor_vllm/worker.py',
            'jittor_vllm/acl_single_rank.py', 'jittor/compat/torch/installers/distributed.py',
            'jittor/distributed/process_group.py', 'jittor/distributed/store.py')}
        self.capacity, self.previous, self.enabled = capacity, None, False
        self.window_closed = False
        self.rows, self.keys, self.active, self.digests, self.native_ids = [], {}, {}, {}, set()
        self.snapshots, self.errors, self.dropped = [], [], 0
        self.slot_rows, self.slot_active, self.slot_closed = [], {}, False
        self.slot_file = str(self.site / "jittor_vllm/acl_slot_warmup.py")
        self.kv_file = str(self.site / 'jittor_vllm/acl_kv_cache.py')
        self.kv_rows, self.kv_active = [], {}
        tree = ast.parse(Path(self.kv_file).read_text())
        self.kv_sites = {n.lineno: ('K' if ast.unparse(n.func.value).endswith(':dim]') else 'V')
            for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'copy_'}

    def file(self, path):
        if path is None:
            return None
        path = str(path)
        if path not in self.digests:
            p = Path(path)
            self.digests[path] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        return dict(file=path, sha256=self.digests[path],
                    status='HASHED_ACTUAL_FILE' if self.digests[path] else 'UNVERIFIED_NO_FILE')

    def module(self, module):
        if not isinstance(module, ModuleType):
            return None
        d = vars(module)
        loader = d.get('__loader__')
        spec = d.get('__spec__')
        return dict(name=d.get('__name__'), file=self.file(d.get('__file__')),
                    loader_type=None if loader is None else type(loader).__module__ + '.' + type(loader).__qualname__,
                    spec_origin=None if spec is None else vars(spec).get('origin'))

    def code(self, code):
        return dict(filename=code.co_filename, name=code.co_name, qualname=code.co_qualname,
                    firstlineno=code.co_firstlineno,
                    marshal_sha256=hashlib.sha256(marshal.dumps(code)).hexdigest(),
                    bytecode_sha256=hashlib.sha256(code.co_code).hexdigest(),
                    source=self.file(code.co_filename))

    def callable(self, value, depth=0):
        if value is None:
            return None
        module_name = getattr(value, '__module__', None)
        record = dict(object_id=id(value), type=type(value).__module__ + '.' + type(value).__qualname__,
                      declared_module=module_name, qualname=getattr(value, '__qualname__', None),
                      loaded_module=self.module(sys.modules.get(module_name)))
        if isinstance(value, FunctionType):
            record.update(code=self.code(value.__code__), globals_owner=value.__globals__.get('__name__'))
            wrapped = vars(value).get('__wrapped__')
            if wrapped is not None and depth < 3:
                record['wrapped'] = self.callable(wrapped, depth + 1)
        else:
            # Native symbols use their actual loaded extension file/SHA, never an invented .py.
            record['python_code'] = None
            self.native_ids.add(id(value))
        return record

    def snapshot(self, frame):
        gpu = sys.modules.get('vllm.v1.worker.gpu_worker')
        parallel = sys.modules.get('vllm.distributed.parallel_state')
        gd, pd = (vars(m) if isinstance(m, ModuleType) else {} for m in (gpu, parallel))
        ga, pa = gd.get('init_distributed_environment'), pd.get('init_distributed_environment')
        providers = {}
        for name in ('torch', 'torch.distributed', 'vllm.distributed',
                     'jittor.distributed', 'jittor.distributed.process_group'):
            module = sys.modules.get(name)
            if isinstance(module, ModuleType):
                d = vars(module)
                providers[name] = dict(module=self.module(module),
                                       published={n: self.callable(d[n]) for n in API if n in d})
        self.snapshots.append(dict(trigger_frame=self.code(frame.f_code),
            gpu_worker_module=self.module(gpu), parallel_state_module=self.module(parallel),
            gpu_worker_alias=self.callable(ga), parallel_state_callable=self.callable(pa),
            gpu_worker_alias_is_current_parallel_callable=ga is not None and ga is pa,
            providers=providers, meaning='Loaded symbols only; execution requires actual frame/c_call record'))

    def profile_slot(self, frame, event, arg):
        if event == 'call' and frame.f_code.co_filename == self.slot_file and frame.f_code.co_name == 'compile_slot':
            if len(self.slot_rows) >= 64:
                self.dropped += 1
                return
            receiver = frame.f_locals['self']
            kernel = getattr(receiver, 'kernel')
            key = frame.f_locals['compile_key']
            row = dict(event='actual_compile_slot_call', code=self.code(frame.f_code),
                receiver_type=type(receiver).__module__ + '.' + type(receiver).__qualname__,
                receiver_module=self.module(sys.modules.get(type(receiver).__module__)),
                original_kernel=self.callable(kernel),
                original_kernel_warmup=self.callable(getattr(kernel, 'warmup', None)),
                original_kernel_has_warmup=hasattr(kernel, 'warmup'),
                actual_compile_hook=self.callable(type(receiver).__dict__['compile']),
                compile_key=dict(vars(key)), pid=os.getpid())
            self.slot_rows.append(row)
            self.slot_active[id(frame)] = row
        elif event == 'return' and id(frame) in self.slot_active:
            row = self.slot_active.pop(id(frame))
            row['return_type'] = type(arg).__module__ + '.' + type(arg).__qualname__
            row['return_boundary'] = 'Profile return can be exception unwind; use original trace and ACL_SLOT_MAPPING_WARMUP marker to establish successful synchronized readback.'
        elif event == 'return' and frame.f_code.co_filename.endswith('/vllm/model_executor/warmup/jit_warmup.py') and frame.f_code.co_name == 'warmup' and type(frame.f_locals.get('self')).__name__ == 'JitWarmupRegistry':
            self.slot_closed = True
            # Retain only bounded passive KV writer/copy/reader call observation.

    def profile_kv(self, frame, event, arg):
        caller = frame.f_back
        if event == 'call' and frame.f_code.co_filename == self.kv_file and frame.f_code.co_name in ('write_packed', 'compact_for_attention'):
            if len(self.kv_rows) >= 2048:
                self.dropped += 1
                return
            row = dict(event='actual_KV_provider_call', code=self.code(frame.f_code),
                       pid=os.getpid(), function=frame.f_code.co_name)
            self.kv_rows.append(row)
            self.kv_active[id(frame)] = row
        elif event == 'call' and frame.f_code.co_name == '_copy_' and caller is not None and caller.f_code.co_filename == self.kv_file and caller.f_code.co_name == 'write_packed' and caller.f_lineno in self.kv_sites:
            if len(self.kv_rows) >= 2048:
                self.dropped += 1
                return
            loc = caller.f_locals
            row = dict(event='actual_public_KV_copy_call', code=self.code(frame.f_code),
                caller=self.code(caller.f_code), caller_lineno=caller.f_lineno,
                side=self.kv_sites[caller.f_lineno],
                existing_indices={k:loc[k] for k in ('token','slot','block','offset','block_size','dim','tokens','heads') if type(loc.get(k)) is int},
                destination_type=type(frame.f_locals.get('self')).__module__ + '.' + type(frame.f_locals.get('self')).__qualname__,
                source_type=type(frame.f_locals.get('other')).__module__ + '.' + type(frame.f_locals.get('other')).__qualname__,
                pid=os.getpid())
            self.kv_rows.append(row)
            self.kv_active[id(frame)] = row
        elif event == 'return' and id(frame) in self.kv_active:
            row = self.kv_active.pop(id(frame))
            row['return_type'] = type(arg).__module__ + '.' + type(arg).__qualname__
            row['return_boundary'] = 'Profile return can be exception unwind; distinguish with original FIRST_ERROR and downstream original Token/exit evidence. No observer Tensor operation.'

    def profile(self, frame, event, arg):
        try:
            if self.window_closed:
                if self.slot_closed:
                    self.profile_kv(frame, event, arg)
                else:
                    self.profile_slot(frame, event, arg)
                return
            if event == 'call' and frame.f_code.co_filename in self.files:
                code = frame.f_code
                name = code.co_name
                wanted = (name in ('_bootstrap_upstream', 'init_worker_distributed_environment', 'init_distributed_environment',
                    'destroy_distributed_environment', 'initialize', 'shutdown', '_prepare', '_providers',
                    '_identity', '_release', 'init_process_group', 'destroy_process_group', 'is_initialized',
                    'get_rank', 'get_world_size', 'get_backend', 'get_default_store', '_init_process_group',
                    '_destroy_process_group') or name.startswith('_api_dist_is_'))
                if not wanted:
                    return
                if code in self.keys:
                    self.rows[self.keys[code]]['calls'] += 1
                    return
                if len(self.rows) >= self.capacity:
                    self.dropped += 1
                    return
                row = dict(seq=len(self.rows) + 1, event='actual_python_call', calls=1,
                           code=self.code(code), frame_module=frame.f_globals.get('__name__'),
                           globals_is_loaded_module=vars(sys.modules[frame.f_globals['__name__']]) is frame.f_globals,
                           caller=None if frame.f_back is None else self.code(frame.f_back.f_code))
                if name == '_bootstrap_upstream':
                    row['actual_launch_environment'] = dict(pid=os.getpid(), ppid=os.getppid(),
                        VLLM_WORKER_MULTIPROC_METHOD=os.environ.get('VLLM_WORKER_MULTIPROC_METHOD'),
                        VLLM_ENABLE_V1_MULTIPROCESSING=os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING'),
                        meaning='Actual product gate frame in current worker; no Engine child process claimed')
                self.keys[code] = len(self.rows)
                self.rows.append(row)
                self.active[id(frame)] = row
                if name == 'init_worker_distributed_environment' or not self.snapshots:
                    self.snapshot(frame)
            elif event == 'return' and id(frame) in self.active:
                row = self.active.pop(id(frame))
                row['first_return_type'] = type(arg).__module__ + '.' + type(arg).__qualname__
                if type(arg) in (bool, int, str, type(None)):
                    row['first_return_scalar'] = arg if not isinstance(arg, str) else arg[:512]
                row['return_note'] = 'profile return alone does not distinguish exception unwind; use original FIRST_ERROR traceback'
                if frame.f_code.co_name == 'init_worker_distributed_environment':
                    # Initialization evidence only; avoid profiling model/warmup/token computation.
                    self.window_closed = True
                    # Continue only passive slot-provider metadata until the original registry returns.
            elif event == 'c_call' and id(arg) in self.native_ids:
                if len(self.rows) < self.capacity:
                    self.rows.append(dict(seq=len(self.rows) + 1, event='actual_native_call', symbol=self.callable(arg)))
                else:
                    self.dropped += 1
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception as error:
            if len(self.errors) < 8:
                self.errors.append(dict(type=type(error).__name__, message=str(error)))

    def start(self):
        self.previous = sys.getprofile()
        if self.previous is None:
            sys.setprofile(self.profile)
            self.enabled = True
        else:
            self.errors.append(dict(type='ExistingProfiler', message='observer not installed; existing callback retained'))
        return self

    def finish(self, output):
        if self.enabled:
            sys.setprofile(self.previous)
        record = dict(pid=os.getpid(), finished_ns=time.time_ns(),
                      status='ACTUAL_CALLS_RECORDED' if self.rows else 'NO_TARGET_CALL_OBSERVED',
                      auxiliary_only=True, calls=self.rows, loaded_symbol_snapshots=self.snapshots,
                      scope='current worker thread until first GPU worker distributed initializer returns/unwinds',
                      initialization_window_closed=self.window_closed,
                      capacity=self.capacity, overwritten=0, dropped=self.dropped, observer_errors=self.errors,
                      registered_marker='Reuse original ACL_SINGLE_RANK_REGISTERED stdout evidence; no replacement registration',
                      meaning='No API called by observer; singleton is not HCCL communication PASS')
        with Path(output).with_name('ACTUAL_KV_PROVIDER_CALLS.json').open('x') as stream:
            json.dump(dict(pid=os.getpid(), calls=self.kv_rows, capacity=2048,
                dropped=self.dropped, errors=self.errors,
                product_marker='Raw ACL_KV_PACKED_LAYOUT in original stdout supplies original Tensor metadata; marker alone is not write/read/Token completion',
                observer_Tensor_selections=0, observer_syncs=0, observer_readbacks=0,
                observer_migrations=0), stream, indent=2)
            stream.write('\n')
        with Path(output).with_name('ACTUAL_SLOT_WARMUP_SOURCES.json').open('x') as stream:
            json.dump(dict(pid=os.getpid(), actual_compile_calls=self.slot_rows,
                registry_window_closed=self.slot_closed, errors=self.errors,
                original_kernel_None_is_not_a_failure_when_legitimate_ACL_compile_hook_executes=True,
                auxiliary_only=True, device_calls_added=0), stream, indent=2)
            stream.write('\n')
        try:
            with Path(output).open('x') as stream:
                json.dump(record, stream, indent=2)
                stream.write('\n')
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception as error:
            record['write_error'] = dict(type=type(error).__name__, message=str(error))
            print(json.dumps(dict(auxiliary_comm_source_write_error=record['write_error'])), flush=True)
        return record
