"""Two passive original OPT request windows; Host trace, never kernel timing.

Importing this receiver reads source only. Core exports are resolved exclusively
from the original process's already-loaded module, after its real bootstrap.
"""
import dis
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import threading
from types import CodeType

PROFILE = 'SUPPORT68_TWO_NATURAL_SYNC_WINDOWS_MODE1_V1'
ADAPTER = 'f80a181a11a3ccecce00a3f061589af751c71b96'
FRAMEWORK = '242b11e8b4f5e4ad56ccf9387ca50534044b72d4'
FIELDS = {
    'ops': 'seq,kind,batch,name,t_start,t_alloc,t_end,device,fused,shapes,site,out_bytes,stack,range,t_compile,compile_ns,stacks'.split(','),
    'batches': 'batch,parent,t_begin,t_planned,t_compiled,t_launched,t_end'.split(','),
    'waits': 't_begin,t_end,batch'.split(','),
}
MEMORY_FIELDS = 't,kind,device,bytes,allocator,allocation,op,var,var_desc,producer,site'
CAPS = dict(ops=65536, batches=16384, waits=16384, strings=8192, string_bytes=4*1024*1024)
HOST_SOURCE_FUNCTIONS = {'GPUModelRunner._prepare_inputs', '_verify_core_sources', 'core_build_is_current', 'core_source_signature', 'core_build_ingredients', 'core_generator_signature', '_core_output_signature'}
WATCHED = {
    'jittor_vllm/acl_host_storage.py': ('jittor_vllm.acl_host_storage', ['_verify_core_sources']),
    'jittor/build/compiler.py': ('jittor.build.compiler', sorted(HOST_SOURCE_FUNCTIONS - {'_verify_core_sources', 'GPUModelRunner._prepare_inputs'})),
    'vllm/v1/engine/core.py': ('vllm.v1.engine.core', ['EngineCore.step']),
    'vllm/v1/executor/uniproc_executor.py': ('vllm.v1.executor.uniproc_executor', ['UniProcExecutor.execute_model', 'UniProcExecutor.sample_tokens']),
    'vllm/v1/worker/gpu_worker.py': ('vllm.v1.worker.gpu_worker', ['Worker.execute_model', 'Worker.sample_tokens']),
    'vllm/v1/worker/gpu_model_runner.py': ('vllm.v1.worker.gpu_model_runner',
        ['GPUModelRunner.' + n for n in ('execute_model', 'sample_tokens',
         '_model_forward', '_sample', '_bookkeeping_sync', '_to_list', '_prepare_inputs')]),
    'vllm/v1/outputs.py': ('vllm.v1.outputs', ['LogprobsTensors.tolists']),
    'jittor/compat/torch/installers/cuda/api.py':
        ('jittor.compat.torch.installers.cuda.api', ['_Event.record', '_Event.synchronize']),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_contract(config):
    assert config.get('support68_step_trace_profile') == PROFILE
    assert config['workflow_kind'] == 'http'
    assert config['product_commit'] == ADAPTER and config['framework_commit'] == FRAMEWORK
    assert not any(k in config for k in ('native_submission_profile', 'official_pooling_clients', 'jina_original_workflow')), 'Support11 proof/client fields cannot enter Support68'
    path = Path(__file__).with_name('SUPPORT68_MODE1_SOURCE_BINDING.json')
    binding = json.loads(path.read_text())
    assert binding['schema'] == PROFILE and binding['Adapter'] == ADAPTER and binding['Framework'] == FRAMEWORK
    assert config['product_payload'] == binding['product_payload'] and len(config['product_payload']) == 51
    assert config['support68_step_trace_binding'] == dict(path=str(path.resolve()), sha256=sha(path))
    for key in ('Host_source_observation_contract','Host_source_capture'):
        item=binding[key];assert sha(item['path'])==item['sha256']
    capture=json.loads(Path(binding['Host_source_capture']['path']).read_text())
    for row in capture['files']:
        if row['relative'] in ('jittor_vllm/acl_host_storage.py','jittor/build/compiler.py','vllm/v1/worker/gpu_model_runner.py'):
            assert binding['sources'][row['relative']]==dict(path=row['actual_source'],sha256=row['sha256'])
    package = Path(config['installed_product_directory'])
    assert {str(p.relative_to(package)): sha(p) for p in package.rglob('*.py')} == binding['product_payload']
    for row in binding['sources'].values():
        assert sha(row['path']) == row['sha256'], 'original mode1 boundary source changed'
    for key, expected in binding['core_identity'].items():
        assert config[key] == expected, 'original Core identity changed'
    assert sha(config['core_file']) == config['core_sha256']
    assert sha(config['core_stamp']) == config['core_stamp_sha256']
    assert config['official_client_sha256'] == 'c6a0b835c8a7744ae9d4ea1cea5b7a4c407d1518445abcde72aa29cb61cf7a35'
    assert sha(config['official_client']) == config['official_client_sha256']
    assert (config['worker_timeout_seconds'], config['controller_timeout_seconds'],
            config['device_phase_timeout_seconds'], config['http_client_timeout_seconds'],
            config['http_client_sdk_timeout_cap_seconds'], config['http_shutdown_reserve_seconds']) == (2820, 2940, 3060, 2100, 600, 90)
    assert config['http_time_profile']=='SUPPORT68_HTTP_WORKER2820_CLIENT2100_SDK600_RETRY2_RESERVE90_V1'
    assert config['http_sdk_default_max_retries']==2 and config['http_sdk_read_timeout_seconds']==600
    assert config['physical_device']==4 and config['physical_pci']=='0000:01:00.0'
    for key in ('B_ALLOCATED_NPU','JITTOR_VLLM_ACL_PHYSICAL_DEVICES','ASCEND_RT_VISIBLE_DEVICES'):assert config['environment'][key]=='4'
    assert config['generated_tokens_max'] == 'ORIGINAL_OFFICIAL_CLIENT_DEFAULT_UNMODIFIED_NO_OVERRIDE'
    return binding


def source_codes(path, names):
    """Compile exact original bytes for comparison; never execute/import them."""
    found = {}
    def visit(code):
        if code.co_qualname in names:
            found[code.co_qualname] = code
        for item in code.co_consts:
            if isinstance(item, CodeType):
                visit(item)
    visit(compile(Path(path).read_bytes(), str(path), 'exec',
                  dont_inherit=True, optimize=sys.flags.optimize))
    assert set(found) == set(names), 'original function missing'
    return found


def select_window(meta, target, completed):
    """Only original Host SchedulerOutput fields decide the two windows."""
    scheduled = meta['scheduled']
    assert type(scheduled) is dict and all(type(k) is str and type(v) is int and v > 0 for k,v in scheduled.items())
    assert type(meta['total']) is int and meta['total']==sum(scheduled.values())
    if not scheduled or completed >= 2:return None
    assert len(scheduled)==1 and not meta['spec_tokens'], 'mixed/speculative batch outside pinned contract'
    req=next(iter(scheduled))
    context=req in meta['new_ids'] or meta['cached_output_tokens'].get(req)==0
    if completed==0:return ('prefill',req) if context else None
    if req!=target:return None
    assert not context and not meta['new_ids'] and scheduled[req]==1, 'first decode contract changed'
    assert meta['cached_output_tokens'].get(req,0)>0 and req not in meta['resumed_ids']
    return 'first_decode',req


def normal_return(frame):
    """A profile return also fires on exception unwind; inspect the original opcode."""
    return frame.f_lasti>=0 and dis.opname[frame.f_code.co_code[frame.f_lasti]] in ('RETURN_VALUE','RETURN_CONST')


def ancestor(frame, target):
    for _ in range(128):
        if frame is None:return False
        if id(frame)==target:return True
        frame=frame.f_back
    return False


def union_ns(intervals):
    result=0;end=None
    for begin,finish in sorted(intervals):
        assert 0<=begin<=finish
        if end is None or begin>end:result+=finish-begin;end=finish
        elif finish>end:result+=finish-end;end=finish
    return result


def parse_trace(raw):
    """Pure decoder; raw native arrays remain separate from Host-only summaries."""
    parts=[part.split(':',1)for part in raw['layout'].split(';')]
    assert all(len(x)==2 for x in parts) and len({x[0]for x in parts})==len(parts)
    layout=dict(parts);assert layout['truncated']in('0','1')
    assert set(layout)==set(FIELDS)|{'memory','truncated'}
    assert layout['memory']==MEMORY_FIELDS, 'pinned memory layout differs; no memory getter used'
    strings=raw['strings'];assert type(strings)is list and all(type(x)is str for x in strings)
    assert strings and strings[0]=='', 'native string ID0 must be empty'
    parsed={}
    for kind,expected in FIELDS.items():
        fields=layout[kind].split(',');assert fields==expected, 'pinned mode1 ABI differs'
        values=raw[kind];assert type(values)is list and all(type(x)is int and -(1<<63)<=x<(1<<63) for x in values)
        assert len(values)%len(fields)==0, 'partial raw record'
        parsed[kind]=[dict(zip(fields,values[i:i+len(fields)]))for i in range(0,len(values),len(fields))]
    ops=parsed['ops'];assert len({x['seq']for x in ops})==len(ops)
    for row in ops:
        assert row['seq']>=0 and row['kind']in(0,1,2)
        assert row['batch']>=-1 and row['range']>=-1
        assert row['device']>=-1 and row['fused']>=0 and row['stack']>=0
        # stack is a memory_history ID, NOT a string-table index. shapes and
        # stacks are interned strings; mode1's shapes is normally ID0.
        assert all(0<=row[key]<len(strings)for key in ('name','shapes','stacks'))
        assert -1<=row['site']<len(strings)
        assert 0<=row['t_start']<=row['t_alloc']<=row['t_end']
        assert row['t_compile']>=0 and row['compile_ns']>=0 and row['out_bytes']>=0
    for row in parsed['waits']:
        assert 0<=row['t_begin']<=row['t_end'] and row['batch']>=-1
    for row in parsed['batches']:
        assert row['batch']>=0 and row['parent']>=-1
        assert row['t_launched']==0, 'pinned source never populates t_launched'
        times=[row[k]for k in ('t_begin','t_planned','t_compiled','t_end')if row[k]]
        assert times==sorted(times) and all(x>=0 for x in times)
    assert len({x['batch']for x in parsed['batches']})==len(parsed['batches'])
    completeness='RAW_NATIVE_NOT_TRUNCATED'
    if not any(x['kind']in(0,1)for x in ops):completeness='UNKNOWN_NO_EXECUTOR_OP_OR_GRAPH'
    if any(not x['t_end']for x in parsed['batches']):completeness='UNKNOWN_OPEN_BATCH'
    if layout['truncated']=='1':completeness='UNKNOWN_TRUNCATED'
    return dict(counts={k:len(v)for k,v in parsed.items()},truncated=layout['truncated']=='1',
        completeness=completeness,
        device_kernel_timing=False,
        actual_ACL_compute='NOT_ESTABLISHED_BY_MODE1_HOST_TRACE',
        op_host_scope_ns_union=union_ns((x['t_start'],x['t_end'])for x in ops),
        op_compile_accumulated_ns_sum=sum(x['compile_ns']for x in ops),
        op_compile_wall_union_ns='UNKNOWN; t_compile is first scope start, compile_ns is accumulated scopes, not a continuous interval',
        batch_host_scope_ns_union=union_ns((x['t_begin'],x['t_end'])for x in parsed['batches']if x['t_end']),
        wait_host_scope_ns_union=union_ns((x['t_begin'],x['t_end'])for x in parsed['waits']),
        logical_out_bytes_sum=sum(x['out_bytes']for x in ops),physical_copy_bytes='UNKNOWN',kernel_launch_count='UNKNOWN',
        residual_wall_attribution='UNKNOWN; executor entry mutex/async wait precede native batch scope',
        t_launched_is_not_populated_in_pinned_source=True)


class NaturalStepObservation:
    def __init__(self, config):
        self.config = config
        self.binding = verify_contract(config)
        self.codes = {}
        for relative, (module, names) in WATCHED.items():
            path = self.binding['sources'][relative]['path']
            for name, code in source_codes(path, names).items():
                self.codes[(path, name)] = (module, code)
        self.target = None
        self.active = None
        self.windows = []
        self.errors = []
        self.exports = {}
        self.core = None
        self.trace_open = False
        self.policy = None
        self.disabled = False
        self.trace_mutation_depth = 0
        self.trace_ownership = 'NOT_STARTED'

    def api(self, name):
        jt = sys.modules.get('jittor')
        assert jt is not None and getattr(jt, 'core', None) is not None, 'observer cannot load a Core'
        core = jt.core
        assert Path(core.__file__).resolve() == Path(self.config['core_file']).resolve()
        if self.core is None:
            assert sha(core.__file__) == self.config['core_sha256']
            self.core = core
        assert core is self.core, 'loaded Core changed'
        value = core.__dict__[name]
        assert inspect.isbuiltin(value) and value.__name__ == name, 'actual native export required'
        if name in self.exports:
            assert self.exports[name] is value, 'native export changed'
        self.exports[name] = value
        return value

    def _metadata(self, scheduler):
        values = vars(scheduler)
        scheduled = values['num_scheduled_tokens']
        cached = vars(values['scheduled_cached_reqs'])
        new = [vars(item) for item in values['scheduled_new_reqs']]
        return dict(scheduled=dict(scheduled), total=values['total_num_scheduled_tokens'],
            new_ids=[x['req_id'] for x in new],
            new_computed_tokens={x['req_id']:x['num_computed_tokens'] for x in new},
            prompt_lengths={x['req_id']:len(x['prompt_token_ids']) for x in new},
            cached_output_tokens=dict(zip(cached['req_ids'], cached['num_output_tokens'])),
            cached_computed_tokens=dict(zip(cached['req_ids'], cached['num_computed_tokens'])),
            resumed_ids=sorted(cached['resumed_req_ids']),
            spec_tokens=bool(values['scheduled_spec_decode_tokens']))

    def _engine_step(self, frame):
        current=frame.f_back
        for _ in range(128):
            if current is None:break
            if current.f_code.co_qualname=='EngineCore.step':
                expected=self.codes.get((current.f_code.co_filename,current.f_code.co_qualname))
                assert expected is not None and current.f_code==expected[1]
                assert current.f_globals is vars(sys.modules[expected[0]])
                return current
            current=current.f_back
        raise AssertionError('original EngineCore.step ancestry missing')

    def _begin(self, frame):
        runner = frame.f_locals['self']
        scheduler = frame.f_locals['scheduler_output']
        meta = self._metadata(scheduler)
        selected = select_window(meta, self.target, len(self.windows))
        if selected is None:
            return
        assert self.active is None, 'overlapped model windows'
        engine_frame=self._engine_step(frame);engine=engine_frame.f_locals['self']
        assert engine_frame.f_locals['scheduler_output'] is scheduler
        assert engine.batch_queue is None and engine.batch_queue_size==1 and engine.async_scheduling is False
        assert engine.step_fn.__func__.__code__==engine_frame.f_code
        config = runner.vllm_config
        assert runner.use_async_scheduling is False
        assert config.scheduler_config.async_scheduling is False and config.scheduler_config.max_num_seqs == 1
        assert config.scheduler_config.enable_chunked_prefill is False
        assert config.parallel_config.pipeline_parallel_size == 1 and config.max_concurrent_batches == 1
        assert config.parallel_config.tensor_parallel_size==config.parallel_config.data_parallel_size==1
        assert config.speculative_config is None and config.model_config.enforce_eager is True
        self.policy=dict(async_scheduling=runner.use_async_scheduling,max_num_seqs=config.scheduler_config.max_num_seqs,
            chunked_prefill=config.scheduler_config.enable_chunked_prefill,PP=config.parallel_config.pipeline_parallel_size,
            TP=config.parallel_config.tensor_parallel_size,DP=config.parallel_config.data_parallel_size,
            max_concurrent_batches=config.max_concurrent_batches,batch_queue_is_None=engine.batch_queue is None,
            enforce_eager=config.model_config.enforce_eager,prefix_caching=config.cache_config.enable_prefix_caching)
        if selected[0]=='first_decode':
            assert meta['cached_output_tokens'][selected[1]]==len(self.windows[0]['published_sampled_token_ids'])
            assert meta['cached_computed_tokens'][selected[1]]>=self.windows[0]['metadata']['scheduled'][selected[1]]
        for name in self.binding['api_names']:
            self.api(name)
        assert self.api('step_trace_active')() == 0, 'foreign trace remains untouched'
        self._mutate_trace('step_trace_start',1)
        self.trace_open = True
        self.trace_ownership = 'OWNED_MODE1'
        self.target = selected[1]
        self.active = dict(phase=selected[0], req_id=self.target, metadata=meta,
            runner_id=id(runner), scheduler_id=id(scheduler), execute_frame=id(frame), engine_step_frame=id(engine_frame),
            sample_frame=None, native_start_ns=self.api('step_trace_now')(),
            to_list_returns=0, logprob_returns=0, subphases=[], pending_subphases={},
            boundary='INCOMPLETE_NO_NATURAL_SAMPLE_RETURN')

    def _stop(self):
        if not self.trace_open:
            return
        if self.api('step_trace_active')()!=1:
            self.trace_open=False
            self.trace_ownership='LOST_MODE_CHANGED'
            raise AssertionError('owned trace mode changed; do not stop foreign trace')
        self._mutate_trace('step_trace_stop')
        self.trace_open = False
        self.trace_ownership = 'OWNED_STOPPED'
        raw = {name: self.api('step_trace_'+name)() for name in ('layout','strings','ops','batches','waits')}
        raw = {name:list(value) if name not in ('layout',) else value for name,value in raw.items()}
        counts={name:len(raw[name])//len(FIELDS[name])for name in FIELDS}
        string_bytes=sum(len(x.encode())for x in raw['strings'])
        capped=any(counts[name]>CAPS[name]for name in FIELDS)or len(raw['strings'])>CAPS['strings']or string_bytes>CAPS['string_bytes']
        self.active['native_raw_counts_before_receiver_cap']=dict(counts,strings=len(raw['strings']),string_bytes=string_bytes)
        if capped:
            for name in FIELDS:raw[name]=raw[name][:CAPS[name]*len(FIELDS[name])]
            strings=[];size=0
            for value in raw['strings'][:CAPS['strings']]:
                size+=len(value.encode())
                if size>CAPS['string_bytes']:break
                strings.append(value)
            raw['strings']=strings
        self.active['raw']=raw
        self.active['receiver_truncated']=capped
        self.active['host_summary']=dict(completeness='UNKNOWN_RECEIVER_CAP',truncated=True)if capped else parse_trace(raw)

    def _mutate_trace(self,name,*args):
        # Only the two existing owned calls pass this guard. No new native
        # call is introduced by external-mutation observation.
        self.trace_mutation_depth+=1
        try:return self.api(name)(*args)
        finally:self.trace_mutation_depth-=1

    def _foreign_mutation(self,event,value):
        if event!='c_call' or not self.trace_open or self.trace_mutation_depth:return False
        names=('step_trace_start','step_trace_stop','step_trace_clear')
        name=next((n for n in names if n in self.exports and value is self.exports[n]),None)
        if name is None:return False
        self.trace_open=False  # Ownership lost: finish MUST NOT stop their trace.
        self.trace_ownership='LOST_FOREIGN_NATIVE_MUTATION'
        if self.active is not None:self.active['boundary']='INCOMPLETE_FOREIGN_NATIVE_MUTATION'
        self.errors.append(dict(stage='native_trace_ownership',native_builtin=name,
            error='external native mutation observed before its original call; no receiver cleanup mutation issued'))
        self.disabled=True
        return True

    def _complete(self, value):
        window = self.active
        assert type(value).__module__ == 'vllm.v1.outputs' and type(value).__name__ == 'ModelRunnerOutput', 'lazy/foreign output cannot close sync window'
        fields = vars(value)
        assert fields['req_ids'] == [window['req_id']]
        ids = fields['sampled_token_ids']
        assert type(ids) is list and len(ids) == 1 and type(ids[0]) is list and ids[0]
        assert all(type(x) is int for x in ids[0])
        assert fields['logprobs'] is not None and window['to_list_returns'] >= 1 and window['logprob_returns'] >= 1, 'original IDs AND logprobs natural readback required'
        window['native_completion_ns'] = self.api('step_trace_now')()
        window['host_wall_ns'] = window['native_completion_ns'] - window['native_start_ns']
        window['boundary'] = 'ORIGINAL_SYNC_SAMPLE_TOKENS_RETURN_AFTER_IDS_AND_LOGPROBS_READBACK'
        window['output_req_ids'] = list(fields['req_ids'])
        window['published_sampled_token_ids']=list(ids[0])
        self._stop()
        window.pop('pending_subphases')
        self._summarize_host_sources(window)
        self.windows.append(window)
        self.active = None
        if len(self.windows) == 2:
            self.disabled = True
            self._persist()

    def profile(self, frame, event, value):
        if self.disabled:return
        if self._foreign_mutation(event,value):return
        if event not in ('call','return'):
            return
        code = frame.f_code
        expected = self.codes.get((code.co_filename, code.co_qualname))
        if expected is None:
            return
        try:
            module, original = expected
            assert code == original and frame.f_globals is vars(sys.modules[module]), 'original function/source ownership changed'
            name = code.co_qualname
            if name in HOST_SOURCE_FUNCTIONS:
                window=self.active
                if window is None:return
                root=window['sample_frame'] if window['sample_frame'] is not None else window['execute_frame']
                if not ancestor(frame,root):return
                if name=='GPUModelRunner._prepare_inputs':assert id(frame.f_locals['self'])==window['runner_id']
                pending=window.setdefault('host_source_pending',{})
                records=window.setdefault('host_source_records',[])
                counts=window.setdefault('host_source_scopes',{})
                item=counts.setdefault(name,dict(entries=0,returns=0,exception_unwinds=0,host_wall_ns_sum=0,clock='CLOCK_MONOTONIC; nested Host scopes, not kernel time or additive attribution'))
                if event=='call':
                    item['entries']+=1
                    if item['entries']>8192 or len(records)+len(pending)>=8192:
                        window['host_source_truncated']=True;return
                    pending[id(frame)]=dict(function=name,begin_ns=time.monotonic_ns(),frame=id(frame),parent_frame=id(frame.f_back),thread=threading.get_ident())
                elif id(frame) in pending:
                    row=pending.pop(id(frame));row['end_ns']=time.monotonic_ns()
                    row['terminal']='return' if normal_return(frame) else 'exception_unwind'
                    records.append(row);item['host_wall_ns_sum']+=row['end_ns']-row['begin_ns']
                    item['returns' if normal_return(frame) else 'exception_unwinds']+=1
                return
            if event=='return' and not normal_return(frame):
                if self.active is not None:
                    self.active['boundary']='INCOMPLETE_ORIGINAL_EXCEPTION_UNWIND'
                    raise RuntimeError('original watched frame unwound; no natural completion')
                return
            if name == 'GPUModelRunner.execute_model':
                if event == 'call':
                    self._begin(frame)
                    if self.active is not None:self.active['Host_window_begin_monotonic_ns']=time.monotonic_ns()
                elif self.active is not None and id(frame) == self.active['execute_frame']:
                    assert value is None, 'execute_model return is intermediate, not a publish endpoint'
                    self.active['execute_return_ns'] = self.api('step_trace_now')()
                return
            window = self.active
            if window is None:
                return
            if name == 'GPUModelRunner.sample_tokens':
                assert ancestor(frame,window['engine_step_frame'])
                assert id(frame.f_locals['self']) == window['runner_id']
                if event == 'call':
                    state = frame.f_locals['self'].execute_model_state
                    assert id(state.scheduler_output) == window['scheduler_id'], 'SchedulerOutput/ExecuteModelState join changed'
                    window['sample_frame'] = id(frame)
                    window['sample_entry_ns'] = self.api('step_trace_now')()
                else:
                    assert id(frame) == window['sample_frame']
                    window['Host_window_end_monotonic_ns']=time.monotonic_ns()
                    self._complete(value)
                return
            # Count readbacks only under this exact sample call/runner, never
            # an unrelated same-function call elsewhere in the live process.
            root=window['sample_frame'] if window['sample_frame']is not None else window['execute_frame']
            if not ancestor(frame,root):return
            if name.startswith('GPUModelRunner.'):
                assert id(frame.f_locals['self'])==window['runner_id']
            if event == 'call':
                window['pending_subphases'][id(frame)] = (name, self.api('step_trace_now')())
            elif id(frame) in window['pending_subphases']:
                label, begin = window['pending_subphases'].pop(id(frame))
                window['subphases'].append(dict(function=label, begin_ns=begin, end_ns=self.api('step_trace_now')(), host_scope_only=True))
                if name == 'GPUModelRunner._to_list' and type(value) is list:
                    window['to_list_returns'] += 1
                if name == 'LogprobsTensors.tolists' and value is not None:
                    window['logprob_returns'] += 1
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception as error:
            self.errors.append(dict(type=type(error).__name__, error=str(error), source=code.co_filename, function=code.co_qualname, event=event))
            self.disabled = True
            try:
                self._stop()
            except Exception as stop_error:
                self.errors.append(dict(type=type(stop_error).__name__, error=str(stop_error), stage='stop_partial'))
            # Observation failure never forces a product sync or changes its exception.

    def _summarize_host_sources(self,window):
        pending=window.pop('host_source_pending',{})
        window['host_source_unfinished']=list(pending.values())
        for name,item in window.get('host_source_scopes',{}).items():
            rows=[row for row in window.get('host_source_records',[]) if row['function']==name]
            item['unfinished']=sum(row['function']==name for row in pending.values())
            item['host_wall_ns_union_by_thread']={str(thread):union_ns((r['begin_ns'],r['end_ns'])for r in rows if r['thread']==thread)for thread in {r['thread']for r in rows}}
        window['host_source_status']='INCOMPLETE' if pending or window.get('host_source_truncated') else 'CAPTURED_HOST_SCOPES_ONLY'

    def _persist(self):
        path = Path(self.config['output']) / ('SUPPORT68_STEP_TRACE.%s.json' % os.getpid())
        if not path.exists():
            with path.open('x') as stream:
                json.dump(self.receipt(), stream, indent=2)
                stream.write('\n')

    def receipt(self):
        return dict(schema=PROFILE, pid=os.getpid(), profile=self.config['support68_step_trace_profile'],
            product_commit=ADAPTER, framework_commit=FRAMEWORK, completed_windows=self.windows,
            incomplete_window=self.active, errors=self.errors, original_host_policy=self.policy,
            receiver_caps=CAPS,native_per_kind_cap=1<<20,
            native_numeric_storage_cap_bytes=(17+7+3)*8*(1<<20),
            getter_copy_memory='Python integer/list copies and uncapped native strings add memory before receiver caps; not negligible',
            status='TWO_NATURAL_WINDOWS_OBSERVED_HOST_ONLY' if len(self.windows)==2 and not self.errors and all(not w.get('receiver_truncated')and w['host_summary']['completeness']=='RAW_NATIVE_NOT_TRUNCATED'for w in self.windows) else 'INCOMPLETE_OR_OBSERVER_ERROR',
            trace_ownership=self.trace_ownership,
            ownership_observation_scope='Actual builtin c_call on profiled Engine thread plus active-mode check; same-mode reset on an unprofiled thread/native code has no epoch witness in this ABI',
            added_syncs=0, added_tensor_operations=0, Core_loads_by_observer=0,
            device_kernel_timing=False, dominant_timeout_cause='UNKNOWN',
            host_source_scope='Original source verification calls only within selected two original request windows; nested durations overlap; no extra verification call',
            native_exports={name:dict(object_identity=id(value), inspect_isbuiltin=True) for name,value in self.exports.items()})

    def finish(self):
        try:
            self._stop()
            if self.active is not None:self._summarize_host_sources(self.active)
            self._persist()
        except Exception as error:
            self.errors.append(dict(type=type(error).__name__, error=str(error), stage='finish_partial'))
        return self.receipt()
