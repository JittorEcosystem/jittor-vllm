#!/usr/bin/env python3
"""Read-only strict adapter for the frozen P6 projector packet.

Never prepares, grants, queries devices, or executes a controller. Existing raw
receipts are reassessed with the original source-bound acceptance functions.
Unknown evidence stops scheduling rather than becoming a hardware PASS.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

GATES=('original_assertions','exact_acl_callsite','zero_fallback','device_residency',
       'source_identity','isolation','natural_exit','cache_integrity')
FORBIDDEN={'torch','jittor','jittor_core','torch_npu','vllm'}

# Closed reviewed profiles: this is not a generic device-number override.
PROFILES={
 1: {'scope':'THREE_REMAINING_ORIGINAL_NEOX_FALSE_PARTIAL32_NPU1',
     'pci':'0000:C2:00.0','executor':'1b1b6e1cdf88a726ea1099e8e6e65c2c8e2cd453',
     'directory':'rope-neoxfalse-partial32-remaining3-packet6-20261208'},
 0: {'scope':'THREE_REMAINING_ORIGINAL_NEOX_FALSE_PARTIAL32_NPU0',
     'pci':'0000:C1:00.0','executor':'c1f48f7701348ee387b0e1f54261fbb2f5d9980c',
     'directory':'rope-neoxfalse-partial32-remaining3-physical0-20261208',
     'external_acceptance_sha256':'4936495be821ca68252e3974174f064f4d36a0d6e59715e6f17cf966c8ab12aa',
     'external_ledger_after_sha256':'762fb8bbb4d6bc72369e9e06fb58225e7de1edadf87a4033eb67f9af3ae4d336'},
}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def pin(path):
    return {'path':str(Path(path).resolve()),'sha256':digest(path)}


def require(value,message):
    if not value:raise ValueError(message)


def pinned(row):
    require(Path(row['path']).is_absolute() and digest(row['path'])==row['sha256'], 'pin mismatch: '+row['path'])


def historical_ledger_bridge(row,d):
    require(d.get('qualification_kind')=='external-executed-legacy-packet','historical inputs only for external qualification')
    expected=Path(d['legacy_packet_root']).parents[1]/'npu-test-coordination-20261118/OFFICIAL_NODE_RESULTS.json'
    require(Path(row['path'])==expected,'only exact official ledger history may bridge')
    bridge=d['historical_ledger_bridge'];pinned(bridge['before_snapshot'])
    require(bridge['before_snapshot']['sha256']==row['sha256'],'historical ledger bytes differ from frozen M')
    pinned(bridge['after_snapshot'])
    require(bridge['after_snapshot']['sha256']==bridge['after_sha256']==PROFILES[0]['external_ledger_after_sha256'],
            'unreviewed historical after snapshot')
    accepted=d['external_acceptance'];pinned(accepted)
    require(accepted['sha256']==PROFILES[0]['external_acceptance_sha256'],'unreviewed external acceptance')
    before=read(bridge['before_snapshot']['path']);after=read(bridge['after_snapshot']['path'])
    old={r['node']:r for r in before['current_NPU_results']};new={r['node']:r for r in after['current_NPU_results']}
    require(all(new.get(n)==v for n,v in old.items()),'historical formal results changed')
    require(set(new)-set(old)==set(d['nodes']) and all(new[n]['status']=='PASS' and new[n]['backend']=='Jittor ACL'for n in d['nodes']),'ledger bridge not exact accepted three-node addition')
    require(after['results'][:len(before['results'])]==before['results'],'historical result rows modified')
    appended=after['results'][len(before['results']):]
    require(len(appended)==len(d['nodes']) and appended==[new[n]for n in d['nodes']],
            'historical result appendix is not the exact accepted rows')


def noncache_sources(root,config,manifest,descriptor=None):
    cache=[Path(p) for p in config['cache_roots']]
    count=0
    for row in manifest['files']:
        p=Path(row['path'])
        if not any(p.is_relative_to(r) for r in cache):
            try:pinned(row)
            except ValueError:
                require(descriptor is not None,'changed noncache input')
                historical_ledger_bridge(row,descriptor)
            count+=1
    pinned({'path':config['core_file'],'sha256':config['core_sha256']})
    pinned({'path':config['core_stamp'],'sha256':read(root/'CORE_REUSE_AUDIT.json')['stamp_sha256']})
    return count


def contract(descriptor,pristine=False):
    d=read(descriptor);root=Path(d['legacy_packet_root']);require(root.is_absolute(),'absolute legacy root required')
    config=read(root/'RUN_CONFIG.json');source=read(config['source_identity']);manifest=read(root/'RUN_MANIFEST.json')
    require(d['nodes']==[r['node'] for r in config['nodes']], 'exact original suffix nodes required')
    physical=d['physical_device'];require(type(physical)is int and physical in PROFILES,'unreviewed physical profile')
    profile=PROFILES[physical]
    require(root.name==profile['directory'] and config['scope']==profile['scope'],'only exact reviewed P6 profile qualified')
    require(source['executor']==config['executor_commit']==profile['executor'],'unreviewed executor profile')
    require(config['physical_devices']==[physical] and config['expected_pci_bus']==profile['pci'],'physical/PCI profile mismatch')
    require(source['framework_compat']=='0a23c2410cf3571e15200466b4caf4019f90d8cf' and source['adapter']=='4b942c22fc24666d5c3cbf116950039c77103c10','unreviewed candidate')
    require(config['core_sha256']=='72ff193d47ae566be8dc90739ea304571e6bd058b5cc03308d964de07d98afa3','unreviewed Core')
    require(config['environment']['ASCEND_RT_VISIBLE_DEVICES']==config['environment']['JITTOR_VLLM_ACL_PHYSICAL_DEVICES']==str(physical) and config['environment']['ASCEND_DEVICE_ID']=='0','runtime device masks differ')
    require(config['core_build_attempts']==config['retries']==0 and config['environment']['JITTOR_NO_BUILD']=='1','no-build/no-retry contract')
    expected={'framework':source['framework_compat'],'adapter':source['adapter'],
              'core_sha256':config['core_sha256'],'v2_lock_sha256':config['lock_contract_sha256']}
    for key,value in expected.items():require(d.get(key)==value,'descriptor identity differs: '+key)
    lock=read(Path(config['runner']).parents[1]/'upstream/lock.json')
    # The original lock uses the reviewed upstream field; never infer it from
    # filenames or a native CPU installation.
    upstream=lock.get('commit') or lock.get('upstream_commit')
    if upstream is None:
        upstream=lock.get('upstream',{}).get('commit')
    require(upstream==d['upstream_commit'],'official upstream lock mismatch')
    for row in d['pins']:pinned(row)
    host=d['legacy_host_receipt'];pinned(host);receipt=read(host['path'])
    if physical==1:
        require(receipt.get('status')=='PASS_ACTUAL_P6_HOST_PREPARE_ONLY' and receipt.get('exit_code')==0,'original actual Host receipt required')
        require(receipt['manifest_sha256']==digest(root/'RUN_MANIFEST.json') and receipt['permission_request_sha256']==digest(root/'PERMISSION_REQUEST.json'),'Host receipt stale')
        require(all(receipt.get(k)==0 for k in ('Core_imports','Core_builds','NPU_calls','device_queries','locks_acquired')),'Host receipt is not source-only')
        child=receipt['actual_supervisor_receipt'];pinned(child)
        actual=read(child['path']);require(actual==child['fields'],'Host nested receipt mismatch')
    else:
        require(receipt.get('status')=='PASS_ACTUAL_PHYSICAL0_HOST_RECEPTION_NOT_NPU','physical0 actual Host receipt required')
        require(receipt['packet']==str(root) and receipt['executor']==profile['executor'],'Host receipt profile differs')
        for name in ('manifest','request','config'):pinned(receipt[name])
        require(receipt['manifest']['path']==str(root/'RUN_MANIFEST.json') and receipt['request']['path']==str(root/'PERMISSION_REQUEST.json'),'Host receipt source paths differ')
        for name in ('host_prepare','controller_fullcheck'):
            require(receipt[name]['exit_code']==0,'actual Host entry failed')
            for kind in ('stdout','stderr'):pinned(receipt[name][kind])
        child=receipt['host_prepare']['receipt'];pinned(child);actual=read(child['path'])
        require(actual['manifest_sha256']==digest(root/'RUN_MANIFEST.json') and actual['permission_request_sha256']==digest(root/'PERMISSION_REQUEST.json'),'Host prepare stale')
        require(actual['status']=='PASS_ACTUAL_HOST_PREPARE_ONLY_NO_DEVICE' and all(actual.get(k)==0 for k in ('device_queries','core_loads','locks_acquired')),'Host prepare scope differs')
        full=read(receipt['controller_fullcheck']['stdout']['path'])
        require(full['status']=='PASS_CPU_PACKET_AND_ACTUAL_IMPORT_IDENTITY' and full['execution_consumed']is False,'actual full Host check missing')
    count=noncache_sources(root,config,manifest,d)
    for directory,sha in [(source['executor_worktree'],source['executor']), (source['product_worktree'],source['adapter'])]:
        head=subprocess.check_output(['git','--no-optional-locks','-C',directory,'rev-parse','HEAD'],text=True).strip()
        status=subprocess.check_output(['git','--no-optional-locks','-C',directory,'status','--porcelain'],text=True).strip()
        require(head==sha and not status,'legacy source worktree not pristine')
    if pristine:
        output=root/'execution'
        require(output.is_dir() and not any(output.iterdir()),'legacy execution is not pristine')
    require(not FORBIDDEN.intersection(sys.modules),'Runtime import forbidden')
    return d,root,config,source,manifest,count


def preflight(descriptor):
    d,root,config,source,manifest,count=contract(descriptor,True)
    return {'status':'PASS_READONLY_EXISTING_HOST_RECEIPT_AND_SOURCE_PINS',
            'noncache_pins_checked':count,'manifest_sha256':digest(root/'RUN_MANIFEST.json'),
            'execution_pristine':True,'device_calls':0,'Core_imports':0,
            'note':'No write-once prepare was repeated; original controller still owns full prelock cache and fresh resource admission.'}


def original_module(root,name):
    path=root/'executor/tools'/ (name+'.py')
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
    require(not FORBIDDEN.intersection(sys.modules),'legacy Host module imported Runtime')
    return module


def file_rows(path):
    rows=read(path)['files'];result={r['path']:r for r in rows}
    require(len(rows)==len(result),'duplicate snapshot files')
    return result


def cache_closeout(root,config,manifest,raw_rows,external_acceptance=None):
    """Original finite private-cache contract; no blanket mutable-file bypass."""
    out=root/'execution';future=out/'future-run'
    before=file_rows(out/'EFFECTIVE_CACHE_BASELINE.json');post=file_rows(future/'POST_CACHE_OBSERVATION.json')
    require(set(before)<=set(post),'preexisting cache missing')
    actual={str(p):{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)}
            for r in config['cache_roots'] for p in Path(r).rglob('*') if p.is_file()}
    require(actual==post,'actual cache differs from exact saved POST')
    policy=read(root/'PROBE_REFRESH_POLICY.json')
    require(policy.get('unchanged_probe_only') is True,'only P6 unchanged probe policy qualified')
    require(digest(policy['probe_path'])==policy['before_sha256'],'probe changed')
    changed=[p for p in before if before[p]!=post[p]]
    require(set(changed)<={policy['lock_path']},'unknown preexisting cache change')
    identities=[]
    for row in raw_rows:
        identities.append(row['launch']['test_process'])
    if changed:
        record=read(policy['lock_path']);require(set(record)=={'pid','time','cmd'},'native lock record schema differs')
        bypid={r['launch']['test_process']['pid']:r for r in raw_rows}
        require(record['pid'] in bypid,'native lock writer not exact owned original worker')
        row=bypid[record['pid']];outer=row['outer'];start=outer['started_ns']/1e9;end=outer['finished_ns']/1e9
        require(start-1<=record['time']<=end+1,'native lock timestamp outside actual worker')
        expected=' '.join(row['process']['command'])+' '
        require(record['cmd']==expected[:512],'native lock cmd differs from actual /proc-style worker command')
        locksource=Path(config['framework_directory'])/'src/runtime/lock.cc'
        # Existing source/stamp ingredients remain bound. Exact writer and
        # terminal audit, not the basename alone, justify this mutable record.
        stamp=read(config['core_stamp']);info=locksource.stat()
        require(stamp['sources']['src/runtime/lock.cc']==[info.st_mtime_ns,info.st_size],'native lock source stamp changed')
        text=locksource.read_text();require('static void write_holder()' in text and 'ftruncate(lock_fd, 0)' in text and 'self_cmdline()' in text,'unrecognized lock writer')
    added=[post[p] for p in sorted(set(post)-set(before))]
    require(len(added)<=512 and sum(r['bytes'] for r in added)<=512*1024**2,'original private delta bound exceeded')
    cfgroot=Path(config['core_file']).parent
    for row in ([] if external_acceptance else added):
        p=Path(row['path']);require(any(p.is_relative_to(Path(r))for r in config['cache_roots']),'cache escape')
        require('jittor_core' not in p.name and 'build_stamp' not in p.name,'new Core/stamp forbidden')
        # The minimal adapter admits generated operator cache bundles, whose
        # actual key names every generated source and its output. New shims or
        # other output forms need a separately reviewed precise extension.
        require(p.is_relative_to(cfgroot) and p.suffix in ('.cc','.so','.d','.key'),'unqualified new cache output form: '+str(p))
        if p.suffix=='.key':
            argv=shlex.split(p.read_text());require('-o' in argv,'JIT key missing output')
            output=Path(argv[argv.index('-o')+1]);require(str(output) in post and output.suffix=='.so' and output.is_relative_to(cfgroot),'JIT output outside exact private cfg')
            sources=[Path(x)for x in argv if x.endswith('.cc')]
            require(sources and all(s.is_relative_to(cfgroot) and str(s)in post for s in sources),'JIT key not linked to generated private sources')
    for row in ([] if external_acceptance else added):
        p=Path(row['path'])
        if p.suffix=='.so':require(str(p)+'.key' in post,'new JIT binary lacks exact key')
        if p.suffix=='.cc':require(any(str(p) in Path(r['path']).read_text()for r in added if r['path'].endswith('.key')),'new source lacks JIT key association')
    if external_acceptance:
        approved=external_acceptance['approved_cache_delta']
        require([{k:r[k]for k in ('path','bytes','sha256')}for r in approved['added']]==added,'Root accepted added cache rows differ')
        require(approved['changed']==[dict(path=p,before=before[p]['sha256'],after=post[p]['sha256'])for p in sorted(changed)],'Root accepted changed cache rows differ')
        for row in approved['added']:
            require(row['classification']=='EXACT_EXISTING_FORMAL_SHIM_DEPLOYMENT_BYTES_NEW_PROJECT_CACHE_ROOT','unreviewed external cache class')
            counterpart=row['frozen_counterpart'];pinned(counterpart)
            require(counterpart['path']in before and counterpart['sha256']==row['sha256'] and counterpart['bytes']==row['bytes'],'new shim has no exact frozen counterpart')
            require(Path(row['path']).is_relative_to(Path(config['cache_roots'][1])/'jittor/torch-shim'),'new shim outside exact private root')
    close=read(out/'HOST_RUNTIME_CLOSEOUT.json');audit=read(out/'POST_RUN_IDENTITY_AND_CACHE.json')
    require(all(close.get(k)is True for k in ('all_bound_processes_terminal','own_sessions_empty','lock_identity_same','core_unchanged','stamp_unchanged')),'original process/source closeout incomplete')
    require(close.get('lock_holders')==[] and close.get('device_calls')==0,'original lock closeout incomplete')
    require(audit.get('current_equals_saved_post')is True and audit.get('cache_missing')==[] and audit.get('core_unchanged')is True and audit.get('stamp_unchanged')is True,'original cache closeout incomplete')
    require(audit['cache_added']==added,'raw cache added audit differs')
    require({r['path']for r in audit['cache_changed']}==set(changed),'raw cache changed audit differs')
    require({r['path']for r in audit['manifest_content_changes']}<=set(changed),'noncache source changed')
    return {'safe':True,'changed':changed,'added':added,'evidence':[pin(out/'HOST_RUNTIME_CLOSEOUT.json'),pin(out/'POST_RUN_IDENTITY_AND_CACHE.json'),pin(future/'POST_CACHE_OBSERVATION.json')]}


def timing(test,process,outer):
    raw=test.get('timing_ns',{});converted={k:v/1e9 for k,v in raw.items()if type(v)is int and v>=0}
    return {'core_init':'UNKNOWN','pytest':converted.get('pytest_main_including_collection_observer_and_original_cleanup','UNKNOWN'),
            'ACL':'UNKNOWN','closeout':{'original_per_node_cleanup_sync':converted.get('original_per_node_cleanup_sync','UNKNOWN'),
            'original_final_sync':converted.get('original_final_sync','UNKNOWN')},'raw_named_stages':converted,
            'timing_evidence':{'timing_ns':raw,'node_timing_ns':test.get('pooler_node_evidence',{}).get('timing_ns',{}),
            'worker_duration_seconds':process.get('duration_seconds','UNKNOWN')},
            'limits':'Named stages may overlap; Core activation includes more than Core init. ACL hardware time is not inferred from wall time.'}


def verify(descriptor):
    d,root,config,source,manifest,count=contract(descriptor)
    result={k:d[k]for k in ('framework','adapter','upstream_commit','core_sha256','physical_device','v2_lock_sha256')}
    result.update(schema='qualified-npu-packet-result-v1',core_builds=0,core_imports=0,
                  core_imports_complete=False,controller_natural_exit=False,safe_to_continue=False,nodes=[],
                  acceptance_scope='Original frozen P6 only; separate from official ledger',errors=[])
    out=root/'execution';rp=out/'future-run/RESULT.json'
    if not rp.exists():
        result['errors'].append('No original device RESULT; no hardware execution established')
        result['nodes']=[dict(node_id=n,status='NOT_RUN',official_function_entered=False,
                              extra_compute_used_for_acceptance=False,checks={g:False for g in GATES},
                              evidence=[pin(root/'RUN_CONFIG.json')],timing_seconds='UNKNOWN')for n in d['nodes']]
        return result
    external=None
    if d.get('qualification_kind')=='external-executed-legacy-packet':
        approved=d['external_acceptance'];pinned(approved);external=read(approved['path'])
        require(approved['sha256']==PROFILES[d['physical_device']].get('external_acceptance_sha256'),'unreviewed external Root acceptance')
        require(external['schema']=='root-qualified-legacy-npu-batch-v1' and external['status']=='PASS' and external['packet']==str(root),'external acceptance packet/status differs')
        for key in ('manifest','request','raw_result','independent_node_review','host_closeout','post_identity_and_cache','device_exit'):pinned(external[key])
        require(external['manifest']['sha256']==digest(root/'RUN_MANIFEST.json') and external['request']['sha256']==digest(root/'PERMISSION_REQUEST.json'),'external acceptance source identity differs')
        require(external['raw_result']['sha256']==digest(rp),'external acceptance raw RESULT differs')
        require(external['physical_device']==d['physical_device'] and external['logical_ordinal']==0 and external['runtime_mask']==str(d['physical_device']),'external device differs')
        require(external['core_builds']==0 and external['core_process_imports']==3 and external['new_runner_execution_claim']is False,'external execution/import provenance differs')
        require(all(external.get(k)is True for k in ('original_assertions','zero_fallback','natural_exit','lock_released')),'external Root strict acceptance missing')
        require([r['node']for r in external['nodes']]==d['nodes'] and all(r['status']=='PASS'for r in external['nodes']),'external accepted node set differs')
        for node in external['nodes']:pinned(node['receipt'])
        result.update(qualification_kind='external-executed-legacy-packet',runner_attempt_created=False,external_acceptance=approved)
    raw=read(rp);require(raw.get('core_build_attempts')==0,'actual controller Core build count differs')
    require(raw['manifest_sha256']==digest(root/'RUN_MANIFEST.json'),'actual RESULT manifest mismatch')
    require([r['node']for r in raw['nodes']]==d['nodes'],'actual RESULT scope differs')
    sys.path.insert(0,str(root/'executor/tools'))
    original=original_module(root,'projector_packet');profile=original_module(root,'remaining_batch')
    original.validate_scope(config)
    binding=original.checked_binding(config,manifest)
    raw_rows=[]
    for spec,row in zip(config['nodes'],raw['nodes']):
        node=spec['node'];path=Path(spec['evidence']);folder=path.parent
        entry=dict(node_id=node,status='NOT_RUN',official_function_entered=False,
                   extra_compute_used_for_acceptance=False,checks={g:False for g in GATES},
                   evidence=[pin(rp)],timing_seconds='UNKNOWN')
        if row.get('attempts')!=1:
            result['nodes'].append(entry);continue
        if not path.exists():
            entry.update(status='UNKNOWN',error='Actual attempted worker receipt missing');result['nodes'].append(entry);continue
        test=read(path);process=read(str(path)+'.process.json');launch=read(str(path)+'.launch.json');outer=read(folder/'pooler-controller.process.json')
        saved=read(folder/'NODE_RESULT.json');close=row.get('session_closeout',{})
        require(saved==row,'NODE_RESULT differs from batch RESULT')
        require(process==row['process'] and outer==row['controller'],'original process receipts differ')
        require(process['test_process_identity']==launch['test_process'],'actual PID receipts differ')
        clean=close.get('session_observed')is True and close.get('forced_groups')==[] and close.get('remaining_live_processes')==[]
        require(binding.validate_worker_receipt(config,test,process),'original executor binding rejected')
        assessed=original.assess(test,process,outer,config,clean)
        require(assessed==row['assessment'],'original reassessment differs')
        verdict=profile.node_status(test,process,outer,node)
        if verdict=='PASS' and assessed['status']!='L1_PASS_SINGLE_NODE_ONLY':verdict='FAIL'
        require(verdict==row['status'],'original verdict differs')
        logs=(folder/'pooler-controller.stderr').read_text(errors='replace')+'\n'+(folder/'pooler-controller.stdout').read_text(errors='replace')+'\n'+str(test.get('reports',[]))
        continuation=profile.continuation_decision(test,process,outer,node,config,clean,logs)
        if verdict=='FAIL' and profile.node_status(test,process,outer,node)=='PASS':continuation.update(safe_candidate=False,reason='OUTER_ASSESSMENT_MISMATCH')
        require(continuation==row['continuation']['decision'],'original continuation differs')
        e=test.get('pooler_node_evidence',{});ac=assessed.get('acceptance_checks',{})
        entered=e.get('node')==node and e.get('official_returns')==1 and e.get('same_original_locals')is True
        checks={'original_assertions':ac.get('original_evidence_complete')is True,
                'exact_acl_callsite':ac.get('pooler_acl_tensors')is True and entered,
                'zero_fallback':ac.get('all_fallback_points_zero')is True,
                'device_residency':all(ac.get(k)is True for k in ('observed_platform_contract','child_selector_environment','actual_sdk_mapping','pooler_acl_tensors')),
                'source_identity':ac.get('private_core')is True and test.get('upstream_commit')==d['upstream_commit'],
                'isolation':clean and e.get('worker_pid')==launch['test_process']['pid'],
                'natural_exit':all(ac.get(k)is True for k in ('natural_outer_exit','natural_test_exit','owned_sessions_clean')),
                'cache_integrity':False}
        entry.update(status=verdict,official_function_entered=entered,checks=checks,
                     original_assessment=assessed,original_continuation=continuation,
                     timing_seconds=timing(test,process,outer),evidence=[pin(p)for p in (path,Path(str(path)+'.process.json'),Path(str(path)+'.launch.json'),folder/'pooler-controller.process.json',folder/'NODE_RESULT.json',rp)])
        if test.get('core_file')==config['core_file'] and test.get('core_sha256')==config['core_sha256']:result['core_imports']+=1
        raw_rows.append(dict(test=test,process=process,launch=launch,outer=outer,continuation=continuation))
        result['nodes'].append(entry)
    result['core_imports_complete']=len(raw_rows)==raw.get('batch_worker_attempts')==result['core_imports']
    lease=read(out/'future-run/LEASE.json');launch=read(out/'DEVICE_EXECUTOR_LAUNCH.json')
    require(lease['lock']==config['kernel_lock'],'actual V2 lock identity differs')
    require(all(lease['controller'][k]==launch['controller'][k]for k in ('pid','uid','start_ticks')),'actual controller identity differs')
    require(lease.get('proc_locks') and type(lease.get('fd'))is int,'actual V2 held lock proof missing')
    admission=read(out/'future-run/RESOURCE_ADMISSION.json')
    require(admission.get('status')=='PASS_SHARED_RESOURCE_CHECK' and admission['snapshot']['physical']==d['physical_device'] and admission['snapshot']['pci']==config['expected_pci_bus'],'actual physical resource admission differs')
    result['physical_resource_admission']=admission
    result['v2_lease_evidence']=[pin(out/'future-run/LEASE.json'),pin(out/'future-run/LOCK_CLOSEOUT.json')]
    outer_exit=read(out/'DEVICE_EXECUTOR_EXIT.json');result['controller_natural_exit']=outer_exit.get('exit_code')in (0,1) and outer_exit.get('supervisor_signals_sent')==0
    require(read(out/'future-run/LOCK_CLOSEOUT.json')['proc_locks_after_fd_close']==[],'original V2 lock not released')
    try:
        cache=cache_closeout(root,config,manifest,raw_rows,external)
        result['cache_closeout']=cache
        for n in result['nodes']:
            n['checks']['cache_integrity']=True;n['evidence'].extend(cache['evidence'])
        result['safe_to_continue']=result['controller_natural_exit'] and result['core_imports_complete'] and cache['safe'] and all(r['continuation'].get('safe_candidate')is True for r in raw_rows)
    except (ValueError,KeyError,OSError) as error:
        result['errors'].append('strict cache/process closeout: '+str(error))
    for n in result['nodes']:
        if n['status']=='PASS' and (not all(n['checks'].values()) or not result['controller_natural_exit']):n['status']='UNKNOWN'
    require(not FORBIDDEN.intersection(sys.modules),'Runtime imported by verifier')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('preflight','verify'));parser.add_argument('--descriptor',required=True)
    args=parser.parse_args()
    if args.action=='preflight':value=preflight(args.descriptor)
    else:
        value=verify(args.descriptor);path=Path(read(args.descriptor)['result_file']);require(not path.exists(),'verifier output already exists; cannot overwrite evidence')
        with path.open('x')as stream:json.dump(value,stream,indent=2,ensure_ascii=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(value,ensure_ascii=False));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,OSError,AssertionError)as error:
        print(json.dumps({'status':'BLOCKED','error':str(error),'device_calls':0,'Core_imports':0}),file=sys.stderr);raise SystemExit(2)
