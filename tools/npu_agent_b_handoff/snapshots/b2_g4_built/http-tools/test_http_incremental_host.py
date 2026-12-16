"""Real owned stdlib cleanup, exact time profiles and typed state Host contracts."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading
import time


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--original-config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--actual-service',type=Path,required=True)
    args=parser.parse_args();assert sys.flags.isolated and sys.dont_write_bytecode
    def deny(event, values):
        if event=='import' and values and values[0].split('.')[0] in ('jittor','jittor_core','torch','vllm','acl'):raise RuntimeError('Host Runtime import refused')
    sys.addaudithook(deny)
    tools=Path(__file__).resolve().parent
    controller=load(tools/'received_engine_packet.py','actual_isolated_controller')
    pins=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (tools/'http_original_workflow.py',tools/'jina_native_launch_observation.py')]
    receiver=controller.load_http_receiver(pins)
    hook=load(tools/'engine_subprocess_site/sitecustomize.py','actual_observer_contract')
    records=[];host_processes=[]
    def pos(name,fn):fn();records.append(dict(name=name,status='PASS_EXPECTED_ACCEPT'))
    def neg(name,fn):
        try:fn()
        except (AssertionError,TypeError,ValueError) as error:records.append(dict(name=name,status='PASS_EXPECTED_REJECT',error=str(error)))
        else:raise AssertionError('negative accepted: '+name)
    import shutil
    with tempfile.TemporaryDirectory(prefix='support11-dynamic-source-') as temp:
        directory=Path(temp)
        for name in ('received_engine_packet.py','http_original_workflow.py','jina_native_launch_observation.py'):
            shutil.copyfile(tools/name,directory/name)
        isolated=load(directory/'received_engine_packet.py','temporary_actual_controller')
        def pins():return [dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (directory/'http_original_workflow.py',directory/'jina_native_launch_observation.py') if p.exists()]
        pos('actual_controller_spec_dynamic_load_without_sys_path',lambda:isolated.load_http_receiver(pins()))
        helper=directory/'jina_native_launch_observation.py';original_helper=helper.read_text();helper.unlink()
        neg('missing_native_helper_rejected_before_worker',lambda:isolated.load_http_receiver(pins()))
        helper.write_text(original_helper+'\nvalidate_receipt = json.loads\n')
        neg('wrong_native_function_source_rejected_before_worker',lambda:isolated.load_http_receiver(pins()))
    original=json.loads(args.original_config.read_text())
    actual_service=json.loads(args.actual_service.read_text())
    pos('actual_prior_SERVICE_frozen_Core_metadata_preserved_Host_only',lambda:receiver.validate_frozen_core(actual_service['workers'][0]['core_identity'],original))
    wrong_core=copy.deepcopy(original);wrong_core['core_sha256']='0'*64
    neg('actual_prior_SERVICE_wrong_Core_SHA_still_rejected',lambda:receiver.validate_frozen_core(actual_service['workers'][0]['core_identity'],wrong_core))
    pos('actual_prior_SERVICE_parent_contract_preserved_offline_only',lambda:receiver.service_identity(actual_service,original,live=False))
    wrong_parent=copy.deepcopy(actual_service);wrong_parent['api_parent_pid']+=1
    neg('actual_prior_SERVICE_wrong_parent_still_rejected',lambda:receiver.service_identity(wrong_parent,original,live=False))
    child_source='''import json,os,signal,sys\nfrom pathlib import Path\nout=Path(sys.argv[1])\ndef done(signum,frame):\n failure=json.loads((out/'ORIGINAL_HTTP_CLIENT_FAILURE_BEFORE_SHUTDOWN.json').read_text())\n assert failure['status']=='FAIL_ORIGINAL_HTTP_CLIENT'\n (out/'HOST_OWNED_PROCESS_EXIT.json').write_text(json.dumps(dict(scope='HOST_STDLIB_ONLY_NOT_API_OR_ENGINECORE',event='SIGINT',failure_persisted_before_signal=True,pid=os.getpid(),ppid=os.getppid(),framework_modules=[n for n in ('jittor','torch','vllm','jittor_core','acl') if n in sys.modules])))\n raise SystemExit(0)\nsignal.signal(signal.SIGINT,done)\nprint('READY',flush=True)\nassert sys.stdin.readline()=='finish\\n'\n(out/'HOST_OWNED_PROCESS_EXIT.json').write_text(json.dumps(dict(scope='HOST_STDLIB_ONLY_NOT_API_OR_ENGINECORE',event='ORDINARY_INPUT_EXIT_NO_SIGINT',pid=os.getpid())))\n'''
    with tempfile.TemporaryDirectory(prefix='support11-owned-host-') as temporary:
        root=Path(temporary);child_file=root/'owned_stdlib_process.py';child_file.write_text(child_source)
        def owned_case(name,mutate=None):
            output=root/name;output.mkdir()
            command=[sys.executable,'-I','-B',str(child_file),str(output)]
            child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
            try:
                assert select.select([child.stdout],[],[],5)[0] and child.stdout.readline().strip()=='READY'
                identity=receiver.process(child.pid)
                config=dict(uid=os.getuid(),worker_command=command)
                try:subprocess.run([sys.executable,'-I','-B','-c','import time;time.sleep(2)'],timeout=.03,capture_output=True)
                except subprocess.TimeoutExpired as error:record=dict(status='FAIL_ORIGINAL_HTTP_CLIENT',error_type=type(error).__name__,error=str(error),scope='HOST_ONLY_REAL_TIMEOUT_NOT_HTTP_INFERENCE')
                else:raise AssertionError('real Host timeout not produced')
                if mutate:mutate(config,identity)
                receiver.cleanup_failed_client(config,output,record,identity)
                assert record['status']=='FAIL_ORIGINAL_HTTP_CLIENT' and record['error_type']=='TimeoutExpired'
                assert json.loads((output/'ORIGINAL_HTTP_CLIENT_FAILURE_BEFORE_SHUTDOWN.json').read_text())['status']=='FAIL_ORIGINAL_HTTP_CLIENT'
                if mutate:
                    assert record['failure_shutdown']['status']=='REFUSED_NO_SIGNAL' and child.poll() is None
                    stdout,stderr=child.communicate('finish\n',timeout=5)
                else:
                    assert record['failure_shutdown']['status']=='SIGINT_EXACT_OWN_API_AFTER_FAILED_CLIENT'
                    stdout,stderr=child.communicate(timeout=5)
                assert child.returncode==0,stderr
                receipt=json.loads((output/'HOST_OWNED_PROCESS_EXIT.json').read_text())
                assert receipt['event']==('ORDINARY_INPUT_EXIT_NO_SIGINT' if mutate else 'SIGINT')
                host_processes.append(dict(name=name,identity=identity,observed_exit=receipt,exit_code=child.returncode,cleanup=record['failure_shutdown']))
                neg(name+'_never_accepted_as_HTTP_workflow_PASS',lambda:receiver.validate_complete({},output,{},record))
            finally:
                if child.poll() is None:
                    child.communicate('finish\n',timeout=5)
        pos('ACTUAL_real_timeout_persisted_before_SIGINT_owned_session_exits0',lambda:owned_case('actual-timeout-cleanup'))
        pos('ACTUAL_wrong_start_ticks_refused_process_survives_no_signal',lambda:owned_case('wrong-ticks',lambda c,i:i.update(start_ticks=i['start_ticks']+1)))
        pos('ACTUAL_wrong_parent_refused_process_survives_no_signal',lambda:owned_case('wrong-parent',lambda c,i:i.update(parent_pid=1)))
        pos('ACTUAL_wrong_command_refused_process_survives_no_signal',lambda:owned_case('wrong-command',lambda c,i:c.update(worker_command=['unowned'])))
        output=root/'no-verified-api';output.mkdir();record={};stop=threading.Event();stop.set()
        receiver.run_client_then_shutdown(dict(http_startup_timeout_seconds=1,environment={'JITTOR_VLLM_SERVE_EVIDENCE':str(output/'never-produced.json')}),output,record,stop)
        assert record['status']=='FAIL_ORIGINAL_HTTP_CLIENT' and record['failure_shutdown']['status']=='NO_VERIFIED_API_NO_SIGNAL'
        assert (output/'ORIGINAL_HTTP_CLIENT_FAILURE_BEFORE_SHUTDOWN.json').exists()
        pos('actual_run_client_failure_branch_persists_error_and_skips_unverified_API',lambda:None)
        # Exact source-derived builtin types; no product/device or registry objects.
        source_state=dict(parent_pid=123,core_identity=dict(sha256='f'*64),runtime_checks=[dict(layouts=[dict(source_shape=(3,2,16),source_stride=(16,48,1),view_shape=(3,2,4),view_stride=(4,12,1))])],flag=True)
        normalized=json.loads(json.dumps(source_state));assert source_state!=normalized
        snapshot=hook.canonical_state(source_state)
        assert snapshot==hook.canonical_state(copy.deepcopy(source_state)) and snapshot!=hook.canonical_state(normalized)
        pos('source_derived_tuple_JSON_mismatch_reproduced_and_exact_typed_snapshot_fixed',lambda:None)
        for name,mutate in [('wrong-Core',lambda d:d['core_identity'].update(sha256='0'*64)),('wrong-parent',lambda d:d.update(parent_pid=124)),('extra-field',lambda d:d.update(extra=1)),('scalar-type',lambda d:d.update(flag=1)),('tuple-to-list',lambda d:d['runtime_checks'][0]['layouts'][0].update(source_shape=[3,2,16]))]:
            changed=copy.deepcopy(source_state);mutate(changed);observed=hook.canonical_state(changed)
            assert snapshot!=observed and hook.state_differences(snapshot,observed)
            pos('strict_all_field_type_value_difference_detects_'+name,lambda:None)
        neg('nonfinite_state_rejected',lambda:hook.canonical_state(float('nan')))
        # Verify and exercise the same durable write used before final assertions.
        tree=ast.parse((tools/'engine_subprocess_site/sitecustomize.py').read_text())
        observe=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='observe_engine_spawn')
        finish=next(n for n in observe.body if isinstance(n,ast.FunctionDef) and n.name=='finish')
        body=next(n for n in finish.body if isinstance(n,ast.Try)).body
        write_index=next(i for i,n in enumerate(body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='write')
        assert all(not isinstance(n,ast.Assert) for n in body[:write_index])
        durable=root/'HOST_TYPED_STATE_BEFORE_ASSERT.json';hook.write(durable,dict(scope='HOST_TYPE_FIXTURE_NOT_ENGINE_FINAL',live_state=source_state,canonical=snapshot))
        assert durable.exists() and json.loads(durable.read_text())['canonical']==snapshot
        pos('live_state_and_exact_types_durable_before_any_final_assertion',lambda:None)
    assert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm','acl'))
    result=dict(status='PASS_SUPPORT11_HOST_OWNED_CLEANUP_TYPED_STATE_AND_DYNAMIC_LOAD_ONLY',cases=len(records),records=records,actual_owned_stdlib_processes=host_processes,
                profile='UNCHANGED_SUPPORT11_7200_7230_7350_CLIENT1800_EACH_SHUTDOWN60',
                prior_failure_reclassified=False,actual_next_EngineCore_final='NOT_RUN_REQUIRES_NEW_FORMAL_WORKFLOW',
                Core_loads=0,Core_builds=0,NPU_calls=0,locks_acquired=0,product_modules_imported=[])
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],cases=len(records),actual_owned_processes=len(host_processes)),indent=2))

if __name__=='__main__':main()
