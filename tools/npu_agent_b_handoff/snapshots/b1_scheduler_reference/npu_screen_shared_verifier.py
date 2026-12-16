#!/usr/bin/env python3
"""Strict Host closeout of a newly executed, source-bound one-pytest packet.

No tensor/runtime import, device query, authority creation or ledger mutation.
Saved-byte reassessment is deliberately NOT a qualified current result. Live
qualification rechecks the whole cache, frozen sources, processes and V2 lock.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from npu_screen_single_pytest import (FORBIDDEN,GATES,PROFILE,checked,digest,
    node_checks,original_profile,pin,read,require,terminal)
APPROVED_DEVICES={0:'0000:C1:00.0',1:'0000:C2:00.0',4:'0000:01:00.0'}


def bound_original_profile(config):
    """Bind passive metadata while loading the exact frozen Host observer."""
    physical=config['physical_devices'][0]
    require(type(physical)is int and physical in APPROVED_DEVICES and
        config['expected_pci_bus']==APPROVED_DEVICES[physical],'unknown passive device binding')
    keys=('B_ALLOCATED_NPU','JITTOR_VLLM_ACL_PHYSICAL_DEVICES','ASCEND_RT_VISIBLE_DEVICES',
          'ASCEND_DEVICE_ID','JT_HCCL_LOCAL_RANK')
    expected={key:str(physical)if key in keys[:3]else'0'for key in keys}
    require(all(config['environment'].get(key)==value for key,value in expected.items()),
        'passive observer environment differs')
    prior={key:os.environ.get(key)for key in keys}
    try:
        os.environ.update(expected)
        loaded=sys.modules.get('pooler_batch')
        if loaded is not None:
            require(Path(loaded.__file__).resolve()==(Path(config['executor'])/'tools/pooler_batch.py').resolve(),
                'mixed executor observer dependency')
            require(getattr(loaded,'PHYSICAL_DEVICE',0)==physical,'mixed physical observer dependency')
        return original_profile(config)
    finally:
        for key,value in prior.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


class CacheIntegrityError(ValueError):
    """Cache evidence needs review, not a product numerical failure."""


def cache_require(condition,message):
    if not condition:raise CacheIntegrityError('CACHE_INTEGRITY: '+message)


def load_host(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    require(not FORBIDDEN.intersection(sys.modules),'Host audit imported runtime')
    return module


def file_rows(value):
    rows=value['files'];result={}
    for row in rows:
        path=Path(row['path'])
        cache_require(path.is_absolute() and str(path) not in result,'duplicate/nonabsolute inventory path')
        cache_require(type(row['bytes']) is int and row['bytes']>=0 and
            isinstance(row['sha256'],str) and len(row['sha256'])==64,'invalid inventory row')
        result[str(path)]=row
    return result


def native_lock_bytes(config,raw,imports,row):
    """Prove exact native sprintf bytes using the actual finite worker window.

    This also works for historical saved POST hashes without reading a lock
    since refreshed by another worker. It never claims a live cache match.
    """
    expected=Path(config['Core']['path']).parents[2]/'jittor.lock'
    cache_require(Path(row['path'])==expected,'mutation is not this native cache lock')
    who=raw['worker_process']['process']
    cache_require(imports['worker_pid']==who['pid'],'native lock worker PID differs')
    command=raw['worker_process']['command']
    cache_require(command==config['worker_command'],'native worker command differs')
    command=(' '.join(command)+' ').encode()[:512].decode()
    first=imports['worker_entry_wall_ns']//10**9;last=imports['worker_exit_observation_wall_ns']//10**9
    cache_require(0<=last-first<=config['worker_seconds']+2,'unbounded native lock time window')
    candidates=[]
    for second in range(first,last+1):
        data=('{"pid": %d, "time": %d, "cmd": "%s"}\n'%(who['pid'],second,command)).encode()
        if len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']:
            candidates.append(dict(pid=who['pid'],time=second,cmd=command))
    cache_require(len(candidates)==1,'native PID/time/command bytes are not exact')
    source=Path(config['framework_directory'])/'src/runtime/lock.cc'
    text=source.read_text()
    cache_require('write_holder();'in text and 'ftruncate(lock_fd, 0)'in text,
                  'native lock source contract changed')
    return dict(holder=candidates[0],source=pin(source),exact_native_bytes=True)


def shim_origin(config,row):
    """Only actual deployment resources or the exact original AST literal."""
    shim=Path(config['framework_directory'])/'compat/shim';resources=shim/'resources'
    project=Path(config['executor'])/'upstream/vllm'
    key=project.name+'-'+hashlib.sha256(os.fsencode(str(project))).hexdigest()[:16]
    target=Path(config['cache_roots'][1])/'jittor/torch-shim'/key/'site-packages'
    path=Path(row['path'])
    cache_require(path.is_relative_to(target),'new file is outside exact project shim')
    relative=path.relative_to(target)
    cache_require(not any(x in ('.','..')for x in relative.parts),'shim path escape')
    if relative.parts==('sitecustomize.py',):
        source=shim/'build.py';tree=ast.parse(source.read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_write_build_sitecustomize')
        calls=[n for n in ast.walk(function)if isinstance(n,ast.Call) and
            isinstance(n.func,ast.Attribute)and n.func.attr=='write_text']
        cache_require(len(calls)==1 and len(calls[0].args)==1,'sitecustomize generator shape changed')
        value=calls[0].args[0]
        cache_require(isinstance(value,ast.Call) and not value.args and not value.keywords and
            isinstance(value.func,ast.Attribute)and value.func.attr=='lstrip'and
            isinstance(value.func.value,ast.Constant)and isinstance(value.func.value.value,str),
            'sitecustomize is not the exact passive literal.lstrip generator')
        data=value.func.value.value.lstrip().encode();kind='EXACT_ORIGINAL_AST_LITERAL'
    else:
        # Execute only the original read-only deployment planner, never the
        # deploy function/generator. This also binds exact metadata versions,
        # destination membership and the allowed resource file extensions.
        deployment=load_host('actual_readonly_shim_deployment_plan',shim/'deploy.py')
        plan={str(destination):Path(source)for source,destination in
            deployment._plan(str(target),resource_root=str(resources))}
        cache_require(str(path)in plan,'new shim is not in the exact original deployment plan')
        source=plan[str(path)];data=source.read_bytes();kind='EXACT_ORIGINAL_DEPLOYMENT_RESOURCE'
    cache_require(source.resolve().is_relative_to(shim.resolve()),'resource source escape')
    cache_require(len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],
        'new shim bytes do not match exact official resource')
    return dict(output=row,source=pin(source),kind=kind,deployment_source=pin(shim/'deploy.py'))


def cache_delta(config,raw,imports,before,after):
    roots=[Path(x)for x in config['cache_roots']]
    cache_require(len(roots)==2 and all(x.is_absolute()for x in roots),'exact two private cache roots required')
    cache_require(all(any(Path(p).is_relative_to(root)for root in roots)for p in set(before)|set(after)),
        'cache inventory escaped declared roots')
    missing=sorted(set(before)-set(after));cache_require(not missing,'protected files missing')
    added=[after[p]for p in sorted(set(after)-set(before))]
    cache_require(len(added)<=512 and sum(x['bytes']for x in added)<=512*1024**2,'shim delta exceeds finite limit')
    origins=[shim_origin(config,row)for row in added]
    changed=[dict(before=before[p],after=after[p])for p in sorted(before)if before[p]!=after[p]]
    cache_require(len(changed)<=1,'more than the one native lock changed')
    locks=[native_lock_bytes(config,raw,imports,row['after'])for row in changed]
    return dict(added=origins,changed=changed,missing=missing,native_lock_refresh=locks)


def source_contract(packet,descriptor,require_grant=True):
    packet=Path(packet);require(packet.is_absolute() and packet==packet.resolve(),'canonical absolute packet required')
    require(descriptor.get('schema')=='reviewed-npu-packet-v1'and
        descriptor.get('qualification_kind')in (None,'runner-executed'),'unreviewed runner provenance')
    for row in descriptor['pins']:
        require(Path(row['path']).is_absolute()and digest(row['path'])==row['sha256'],'descriptor pin differs')
    pinned_paths={r['path']:r['sha256']for r in descriptor['pins']}
    for name in ('RUN_CONFIG.json','RUN_MANIFEST.json','PERMISSION_REQUEST.json'):
        path=packet/name;require(pinned_paths.get(str(path))==digest(path),'new packet input not descriptor-pinned: '+name)
    c=read(packet/'RUN_CONFIG.json');m=read(packet/'RUN_MANIFEST.json');r=read(packet/'PERMISSION_REQUEST.json')
    g=read(packet/'ROOT_GO.json')if require_grant else None
    require(r['manifest_sha256']==digest(packet/'RUN_MANIFEST.json') and
        r['config_sha256']==digest(packet/'RUN_CONFIG.json'),'new M/R/config binding differs')
    source=checked(m['source'],c['source_identity'])
    require(source['executor_commit']==c['executor_commit'] and source['executor']==c['executor'],
        'source/executor identity differs')
    expected=dict(framework_compat=PROFILE['framework'],adapter=PROFILE['adapter'])
    require(source['candidate']==c['candidate']==expected and source['upstream_commit']==PROFILE['upstream_commit'],
        'unreviewed candidate/cohort')
    require(c['Core']['sha256']==PROFILE['core_sha256'] and c['lock_contract_sha256']==PROFILE['v2_lock_sha256'],
        'unreviewed Core/V2 cohort')
    require(len(c['physical_devices'])==1 and type(c['physical_devices'][0])is int,
        'one exact physical device required')
    physical=c['physical_devices'][0]
    require(physical in APPROVED_DEVICES and c['expected_pci_bus']==APPROVED_DEVICES[physical],
        'unreviewed physical/PCI cohort')
    require(type(descriptor.get('physical_device'))is int,'physical binding must be an integer')
    require(descriptor.get('worker_isolation')=='single-pytest-qualified-v1','wrong scheduler isolation profile')
    for key,value in dict(framework=PROFILE['framework'],adapter=PROFILE['adapter'],
            upstream_commit=PROFILE['upstream_commit'],core_sha256=PROFILE['core_sha256'],
            v2_lock_sha256=PROFILE['v2_lock_sha256'],physical_device=physical).items():
        require(descriptor.get(key)==value,'descriptor/cohort differs: '+key)
    require(descriptor['nodes']==c['nodes']==r['nodes'] and
        1<=len(c['nodes'])<=100 and len(c['nodes'])==len(set(c['nodes'])),'exact distinct nodes differ')
    require(c['Core_builds']==r['Core_builds']==c['retries']==r['retries']==0,
        'build/retry budget differs')
    require(c['Core_imports_max']==r['Core_imports_max']==1 and
        0<c['worker_seconds']==r['worker_seconds']<c['device_seconds']<=1500 and
        r['device_seconds']==c['device_seconds'] and
        r['management_queries_max']==c['management_queries_max'],
        'finite import/time budget differs')
    require(descriptor['core_file']==c['Core']['path'] and descriptor['core_stamp']==c['stamp']['path'],
        'descriptor actual Core/stamp paths differ')
    require(r['authority']==c['authority']and r['physical_devices']==c['physical_devices']and
        r['expected_pci_bus']==c['expected_pci_bus']and r['executor_commit']==c['executor_commit']and
        r['run_id']==c['run_id'],'request/config authority/device/executor differs')
    require(digest(c['authority']['path'])==c['authority']['sha256'],'standing authority changed')
    if require_grant:
        require(g['execution_authorized']is True and g['once']is True and
            g['manifest_sha256']==r['manifest_sha256']and g['permission_request_sha256']==digest(packet/'PERMISSION_REQUEST.json'),
            'new actual ROOT_GO binding missing')
        require(g['nodes']==c['nodes']and g['Core_builds']==g['retries']==0 and
            g['Core_imports_max']==1 and g['device_seconds']==c['device_seconds'],'grant execution budget differs')
        require(g['authority']==c['authority']and g['physical_devices']==c['physical_devices'],'grant authority/device differs')
        checked(g['shared_pre_admission'])
    require(c['environment']['JITTOR_NO_BUILD']=='1' and c['environment']['backend_fallback']=='error' and
        all(c['environment'][k]==str(physical)for k in ('ASCEND_RT_VISIBLE_DEVICES','JITTOR_VLLM_ACL_PHYSICAL_DEVICES','B_ALLOCATED_NPU'))and
        all(c['environment'][k]=='0'for k in ('ASCEND_DEVICE_ID','JT_HCCL_LOCAL_RANK')),
        'build/fallback/device environment differs')
    require(c['batch_evidence']==str(packet/'execution/batch.json')and
        c['worker_command']==[c['python'],'-B',str(Path(c['executor'])/'tools/single_session_entry.py'),str(packet/'RUN_CONFIG.json')],
        'actual worker path/argv differs')
    frozen={row['path']:row for row in m['files']}
    require(len(frozen)==len(m['files']),'duplicate manifest source paths')
    required=[c['cache_inventory'],c['source_identity'],c['authority']['path'],c['lock_binding']['path']]
    required.extend(str(Path(c['executor'])/'tools'/name)for name in
        ('basic_batch.py','pooler_batch.py','run_upstream_tests.py','single_pytest_batch.py',
         'single_session_entry.py','pytest_batch_packet.py'))
    require(all(path in frozen for path in required),'manifest omits required verifier/worker input')
    require(frozen[c['source_identity']]['sha256']==m['source']['sha256'] and
        frozen[str(Path(c['executor'])/'tools/run_upstream_tests.py')]['sha256']==c['runner_sha256'],
        'manifest/source/runner bindings differ')
    for row in m['files']:
        path=Path(row['path'])
        if not any(path.is_relative_to(Path(root))for root in c['cache_roots']):
            require(path.is_absolute() and path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],
                'frozen noncache source changed: '+str(path))
    for dependency in (Path(__file__).resolve(),Path(__file__).with_name('npu_screen_single_pytest.py').resolve()):
        require(pinned_paths.get(str(dependency))==digest(dependency),
            'verifier dependency is not source-pinned: '+str(dependency))
    for name in ('Core','stamp'):
        row=c[name];require(Path(row['path']).stat().st_size==row['bytes'] and digest(row['path'])==row['sha256'],name+' changed')
    require(source['Core']==c['Core'] and source['stamp']==c['stamp'],'source Core/stamp identity differs')
    for relative,expected in read(c['stamp']['path'])['sources'].items():
        path=Path(c['framework_directory'])/relative
        require([path.stat().st_mtime_ns,path.stat().st_size]==expected,'Core native source stamp changed')
    require(subprocess.check_output(['git','--no-optional-locks','-C',c['executor'],'rev-parse','HEAD'],text=True).strip()==c['executor_commit'],
        'current executor commit differs')
    require(not subprocess.check_output(['git','--no-optional-locks','-C',c['executor'],'status','--porcelain'],text=True).strip(),
        'current executor dirty')
    return c,m,r,g


def actual_node_contracts(source,config,original):
    """Inventory history is frozen provenance, not an executable spec field."""
    fields=('node','parameters','specification')
    allowed=set(fields)|{'prior_npu_status','inventory_status','inventory_applicability'}
    rows=source['node_contracts']
    require(all(set(row)<=allowed and set(fields)<=set(row)for row in rows),
        'unknown or missing node contract fields')
    require(all(isinstance(value,str)for row in rows for key,value in row.items()if key not in fields),
        'invalid inventory history metadata')
    actual=[{key:row[key]for key in fields}for row in rows]
    expected=[dict(node=node,parameters=original.PARAMS[node],specification=original.SPECS[node])for node in config['nodes']]
    require(actual==json.loads(json.dumps(expected,default=str)),'source/actual node specifications differ')


def saved_nodes(packet,config,raw,original):
    """Recompute node gates from current packet bytes, never Root verdicts."""
    aggregate=read(config['batch_evidence']);imports=read(config['batch_evidence']+'.core-imports.json')
    require(raw['native_core_imports']==imports,'controller/worker import proof differs')
    terminal(raw['worker_process'],imports)
    require(imports['actual_loaded_core']==config['Core']['path']and
        imports['native_import_events'][0]['path']==config['Core']['path'],'actual imported Core differs')
    require(aggregate['collected']==config['nodes'] and not aggregate['collection_errors'],
        'actual collection differs')
    require(list(aggregate['pooled_nodes'])==config['nodes'][:len(aggregate['pooled_nodes'])],
        'actual node order differs')
    require(raw['Core_builds']==0 and raw['Core_imports']==1 and raw['physical_device']==config['physical_devices'][0],
        'raw Core/device differs')
    require(raw['not_run']==[n for n in config['nodes']if n not in aggregate['pooled_nodes']] and
        [r['node']for r in raw['nodes']]==list(aggregate['pooled_nodes']),
        'controller/aggregate node outcomes differ')
    require(all(v==0 for v in raw['fallback'].values()) and
        all(aggregate.get(k)==0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally')),
        'aggregate fallback differs')
    rows=[]
    for ordinal,node in enumerate(config['nodes'],1):
        if node not in aggregate['pooled_nodes']:
            rows.append(dict(node_id=node,status='NOT_RUN',failure_class='NOT_RUN_SAFETY_STOP',
                official_function_entered=False,extra_compute_used_for_acceptance=False,
                checks={k:False for k in GATES},evidence=[pin(packet/'execution/RESULT.json')],timing_seconds='UNKNOWN'))
            continue
        path=Path(config['batch_evidence']+'.nodes')/('%03d.json'%ordinal);row=read(path)
        require(row==aggregate['pooled_nodes'][node],'aggregate/per-node saved evidence differs')
        checks,entered=node_checks(row,node,ordinal,config,imports,original,
            physical_device=config['physical_devices'][0])
        if entered:require(row['pooler_node_evidence']['sources']==original.SOURCES,'node source identities differ')
        status='PASS'if entered and all(checks.values()) else 'FAIL'
        e=row.get('pooler_node_evidence',{});original_exception=e.get('original_exception')
        failure=None
        if status!='PASS':
            failure='UNKNOWN_REQUIRES_REVIEW'
            if (entered and isinstance(original_exception,dict) and original_exception.get('type')=='AssertionError'
                and original_exception.get('file')==str(original.SPECS[node]['official'])
                and original_exception.get('line')in e.get('assertion_lines',[])
                and e.get('pytest_call_exception',{}).get('type')=='AssertionError' and not e.get('first_error')):
                failure='ORIGINAL_ASSERTION_FAILURE'
            elif e.get('first_error') or row.get('protocol_observer_exception') or row.get('protocol_metadata_errors'):
                failure='EVIDENCE_NOT_PRODUCT'
            if any(x.get('outcome')=='skipped'for x in row.get('reports',[])):status='SKIP';failure='ORIGINAL_SKIP'
        rows.append(dict(node_id=node,status=status,failure_class=failure,checks=checks,
            original_exception=original_exception,first_error=e.get('first_error'),
            official_function_entered=entered,extra_compute_used_for_acceptance=False,
            eligible_formal_execution=entered and all(checks.values()),
            device_input_evidence=[pin(path)]if entered and all(checks.values())else[],
            evidence=[pin(path),pin(packet/'execution/RESULT.json'),pin(config['batch_evidence']),
                pin(config['batch_evidence']+'.core-imports.json')],
            timing_seconds=dict(node_protocol=row['node_protocol_seconds'])))
    return rows,imports


def owned_processes(config,raw,lease):
    """Only bound identities/session must be terminal, not the living scheduler."""
    require(os.getuid()==config['uid']and os.readlink('/proc/self/ns/pid')==config['host_pid_namespace'],
        'Host uid/PID namespace differs')
    identities=[lease['controller'],raw['worker_process']['process']]+raw['worker_process']['observed_session_identities']
    observations=[]
    for expected in identities:
        pid=expected['pid'];start=expected.get('start_ticks',expected.get('start'))
        require(expected['uid']==config['uid'] and type(start)is int,'owned process binding incomplete')
        try:
            path=Path('/proc')/str(pid);fields=(path/'stat').read_text().rsplit(')',1)[1].split()
            same=path.stat().st_uid==expected['uid']and int(fields[19])==start
            require(not same or fields[0]=='Z','bound controller/worker is still live')
            observations.append(dict(expected=expected,status='terminal_zombie'if same else'PID_reused_not_owned'))
        except(FileNotFoundError,ProcessLookupError):observations.append(dict(expected=expected,status='absent'))
    session=raw['worker_process']['process']['pid'];remaining=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            if path.stat().st_uid!=config['uid']:continue
            fields=(path/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0]!='Z'and int(fields[3])==session:remaining.append(int(path.name))
        except(FileNotFoundError,ProcessLookupError):pass
    require(not remaining,'owned worker session remains live')
    return observations


def cache_before(packet,config,manifest):
    """Use a controller-verified chain, never an arbitrary new baseline."""
    contract=config.get('phase_cache_contract')
    if contract is None:
        return file_rows(read(config['cache_inventory'])),[pin(config['cache_inventory'])],None
    require(set(contract)=={'policy','phase_id','expected_predecessor_packet_id'},
        'unknown phase cache contract fields')
    policy=checked(contract['policy'])
    require(policy['schema']=='single-pytest-phase-cache-policy-v1'and
        policy['phase_id']==contract['phase_id'],'phase policy identity differs')
    current=pin(Path(__file__))
    require(all(policy['strict_verifier'].get(k)==value for k,value in current.items()) and
        ('bytes'not in policy['strict_verifier']or policy['strict_verifier']['bytes']==Path(__file__).stat().st_size),
        'phase policy does not bind this exact strict verifier')
    frozen={row['path']:row['sha256']for row in manifest['files']}
    require(frozen.get(contract['policy']['path'])==contract['policy']['sha256'],
        'phase policy not frozen in this manifest')
    controller=Path(config['executor'])/'tools/pytest_batch_packet.py'
    require(frozen.get(str(controller))==digest(controller),'phase controller source not frozen')
    used_path=packet/'execution/PHASE_CACHE_BASELINE_USED.json';used=read(used_path)
    bridge=used.get('prepared_bridge')
    require(bridge is None or set(bridge)=={'path','sha256'},'noncanonical prepared bridge pin')
    # This exact source is separately frozen by M and checked before loading.
    # Its read-only path replays policy/cohort/whole predecessor chain and calls
    # cache_delta; it does not call verify/live_closeout or a runtime initializer.
    module=load_host('actual_frozen_phase_cache_controller',controller)
    expected=module.phase_cache_snapshot(config,manifest,
        prepared_bridge=None if bridge is None else bridge['path'],
        prepared_bridge_sha=None if bridge is None else bridge['sha256'],check_actual=False)
    require(expected==used,'used phase cache baseline differs from the strict chain')
    require(used['phase_id']==contract['phase_id']and
        used['policy_sha256']==contract['policy']['sha256'],'used phase policy binding differs')
    evidence=[pin(used_path),contract['policy'],pin(controller)]
    if bridge is not None:
        require(digest(bridge['path'])==bridge['sha256'],'prepared phase bridge changed')
        evidence.append(bridge)
    return file_rows(used),evidence,dict(phase_id=contract['phase_id'],
        policy=contract['policy'],prepared_bridge=bridge,before_snapshot=pin(used_path),
        producer=policy['strict_verifier'],
        next_bridge_path=str(packet/'execution/PHASE_CACHE_BRIDGE.json'))


def live_closeout(packet,config,raw,imports,manifest):
    lease=read(packet/'execution/LEASE.json');close=read(packet/'execution/LOCK_CLOSEOUT.json')
    require(lease['lock']==close['lock']==config['kernel_lock']and
        close['controller_acquired']is True and close['controller_fd_closed']is True,'V2 lease/close differs')
    launch=read(packet/'execution/ACTUAL_LAUNCH.json')
    require(launch['controller']==lease['controller']and launch['command']==config['worker_command']and
        launch['budget_seconds']==config['worker_seconds'],'actual controller/worker launch differs')
    stderr=packet/'execution/batch-worker.stderr'
    require(stderr.is_file()and stderr.stat().st_size<=64*1024**2,'missing or unbounded original worker stderr')
    faults=re.findall(r'ACL_ERROR\w*|aclError\w*|rtError\w*|\b(?:EZ9999|EH9999|507033|507035|507051|SIGSEGV|SIGABRT)\b|Segmentation fault|device (?:lost|fault)|aclrtSynchronize\w*[^\n]*(?:fail|error)',stderr.read_text(errors='replace'),re.IGNORECASE)
    require(not faults,'native device/runtime error markers require safety review: '+str(faults))
    processes=owned_processes(config,raw,lease)
    binding=config['lock_binding'];require(digest(binding['path'])==binding['sha256'],'V2 binding changed')
    module=load_host('strict_shared_closeout_v2',binding['path']);metadata=module.verify()
    require(module.CONTRACT_SHA==config['lock_contract_sha256']and module.module().row()==config['kernel_lock'],
        'current V2 identity differs')
    lock=config['kernel_lock'];token='%02x:%02x:%d'%(os.major(lock['dev']),os.minor(lock['dev']),lock['ino'])
    holders=[line for line in Path('/proc/locks').read_text().splitlines()if token in line.split()]
    require(not holders,'V2 lock still held')
    before,before_evidence,phase=cache_before(packet,config,manifest)
    post_path=packet/'execution/POST_CACHE_OBSERVATION.json'
    after=file_rows(read(post_path));delta=cache_delta(config,raw,imports,before,after)
    # Full saved-POST comparison, no blanket mutable cache exemptions.
    current={str(path)for root in config['cache_roots']for path in Path(root).rglob('*')if path.is_file()}
    cache_require(current==set(after),'current cache set differs from actual POST')
    for path,row in after.items():
        cache_require(Path(path).stat().st_size==row['bytes']and digest(path)==row['sha256'],
            'current cache bytes differ from POST: '+path)
    frozen={row['path']:row for row in manifest['files']}
    for origin in delta['added']:
        for name in ('source','deployment_source'):
            source=origin[name];cache_require(source['path']in frozen and
                frozen[source['path']]['sha256']==source['sha256'],'new shim resource source not frozen in M')
    native_source=Path(config['framework_directory'])/'src/runtime/lock.cc'
    cache_require(str(native_source)in frozen and frozen[str(native_source)]['sha256']==digest(native_source),
        'native lock source not frozen in M')
    return dict(status='PASS_CURRENT_EXACT_HOST_CACHE_CLOSEOUT',current_exact_saved_POST=True,
        cache_delta=delta,processes=processes,V2_identity=metadata,V2_lock_holders=[],
        phase_cache=phase,
        living_scheduler_not_required_terminal=True,recorded_ns=time.time_ns(),
        evidence=before_evidence+[pin(post_path),pin(packet/'execution/LEASE.json'),pin(packet/'execution/LOCK_CLOSEOUT.json')])


def official_profile_contract(descriptor,config,original):
    source=read(config['source_identity'])
    require(source['official_and_implementation_sources']==original.SOURCES,'source/actual profile origins differ')
    require(set(descriptor.get('official_sources',{}))==set(config['nodes']),'exact official source map required')
    descriptor_pins={row['path']:row['sha256']for row in descriptor['pins']}
    for node,origin in descriptor['official_sources'].items():
        expected=str(original.SPECS[node]['official'])
        require(origin['path']==expected and origin['sha256']==original.SOURCES[expected]and
            descriptor_pins.get(expected)==origin['sha256']and digest(expected)==origin['sha256'],
            'official node source differs: '+node)
    actual_node_contracts(source,config,original)


def preflight_descriptor(descriptor_path):
    """Host reception only; not execution authorization or NPU acceptance."""
    descriptor=read(descriptor_path);packet=Path(descriptor['packet_root'])
    config,manifest,request,grant=source_contract(packet,descriptor,require_grant=False)
    require(grant is None,'Host preflight must not create or inherit a grant')
    original=bound_original_profile(config)
    official_profile_contract(descriptor,config,original)
    require(not FORBIDDEN.intersection(sys.modules),'Host preflight imported runtime')
    return dict(schema='host-single-pytest-descriptor-preflight-v1',status='PASS_HOST_PREFLIGHT',
        execution_status='NOT_RUN',safe_to_continue=False,execution_authorized=False,
        device_imports=0,Core_builds=0,Core_loads=0,packet_root=str(packet),nodes=config['nodes'],
        checked=['source_config_request_manifest','candidate_Core_stamp','device_metadata',
            'executor_source_identity','official_source_map','actual_node_contracts'],
        deferred=['ROOT_GO','actual_resource_admission','actual_result','live_process_V2_cache_closeout'],
        evidence=[pin(packet/name)for name in ('RUN_CONFIG.json','RUN_MANIFEST.json','PERMISSION_REQUEST.json')],
        scope='Pure Host reception; does not qualify any NPU node or authorize device execution')


def verify(descriptor_path):
    descriptor=read(descriptor_path);packet=Path(descriptor['packet_root'])
    config,manifest,request,grant=source_contract(packet,descriptor)
    raw=read(packet/'execution/RESULT.json')
    require(raw['manifest_sha256']==digest(packet/'RUN_MANIFEST.json') and
        raw['request_sha256']==digest(packet/'PERMISSION_REQUEST.json'),'actual result M/R differs')
    require(grant['recorded_ns']<=raw['started_ns']<=raw['finished_ns']and
        raw['elapsed_seconds']<=config['device_seconds']and
        raw['elapsed_seconds']==(raw['finished_ns']-raw['started_ns'])/1e9,'actual finite grant/run time differs')
    original=bound_original_profile(config)
    official_profile_contract(descriptor,config,original)
    admission=read(packet/'execution/RESOURCE_ADMISSION.json')
    require(admission.get('status')=='PASS_SHARED_RESOURCE_CHECK'and
        admission['snapshot']['physical']==config['physical_devices'][0] and admission['snapshot']['pci']==config['expected_pci_bus'],
        'actual physical shared admission differs')
    rows,imports=saved_nodes(packet,config,raw,original)
    # A currently living scheduler is allowed; the actual controller is not.
    closeout=live_closeout(packet,config,raw,imports,manifest)
    for row in rows:
        row['evidence'].extend(closeout['evidence'])
        row['evidence'].extend(pin(packet/name)for name in
            ('RUN_CONFIG.json','RUN_MANIFEST.json','PERMISSION_REQUEST.json','ROOT_GO.json','SOURCE_IDENTITY.json'))
        row['evidence'].append(descriptor['official_sources'][row['node_id']])
    require(not FORBIDDEN.intersection(sys.modules),'Host verifier imported runtime')
    result={k:PROFILE[k]for k in ('framework','adapter','upstream_commit','core_sha256','v2_lock_sha256')}
    result.update(schema='qualified-npu-packet-result-v1',physical_device=config['physical_devices'][0],core_builds=0,
        core_imports=1,core_imports_complete=True,controller_natural_exit=True,
        safe_to_continue=True,nodes=rows,qualification_kind='runner-executed',
        packet_root=str(packet),current_closeout=closeout,
        producer=(closeout['phase_cache']['producer']if closeout['phase_cache']else pin(Path(__file__))),
        provenance='Actual new M/R/ROOT_GO/config/raw and current live Host/cache audit; no old Root verdict inherited')
    return result


def reassess_saved(packet):
    """Offline diagnostics only; deliberately cannot satisfy runner acceptance."""
    packet=Path(packet);config=read(packet/'RUN_CONFIG.json');raw=read(packet/'execution/RESULT.json')
    rows,imports=saved_nodes(packet,config,raw,bound_original_profile(config))
    delta=cache_delta(config,raw,imports,file_rows(read(config['cache_inventory'])),
                     file_rows(read(packet/'execution/POST_CACHE_OBSERVATION.json')))
    for row in rows:
        row['checks']['cache_integrity']=False
        row['eligible_formal_execution']=False
        row['device_input_evidence']=[]
        if row['status']=='PASS':row['status']='PENDING_CURRENT_CLOSEOUT'
    return dict(schema='host-saved-single-pytest-reassessment-v1',safe_to_continue=False,
        live_closeout_performed=False,nodes=rows,saved_cache_delta=delta,
        scope='Saved actual bytes only, not current cache/source/process/V2 qualification; no official PASS awarded')


def phase_bridge(result,qualification_path):
    """Build an acyclic sidecar after the qualified receipt is already saved."""
    phase=result.get('current_closeout',{}).get('phase_cache')
    if phase is None:return None
    require(result['schema']=='qualified-npu-packet-result-v1'and
        result['qualification_kind']=='runner-executed'and result['safe_to_continue']is True,
        'only strict current runner qualification can produce a phase bridge')
    require(read(qualification_path)==result,'saved qualification differs from actual strict result')
    packet=Path(result['packet_root']);config=read(packet/'RUN_CONFIG.json')
    require(phase['next_bridge_path']==str(packet/'execution/PHASE_CACHE_BRIDGE.json'),
        'phase bridge destination differs')
    require(all(row['checks']['zero_fallback']is True for row in result['nodes']),
        'phase bridge requires complete per-node zero fallback proof')
    policy=checked(phase['policy'])
    require(result['producer']==policy['strict_verifier'] and
        all(result['producer'].get(k)==value for k,value in pin(Path(__file__)).items()),
        'phase bridge producer differs')
    return dict(schema='single-pytest-phase-cache-bridge-v1',phase_id=phase['phase_id'],
        policy_sha256=phase['policy']['sha256'],predecessor_packet_id=config['run_id'],
        producer=result['producer'],qualification=pin(qualification_path),
        config=pin(packet/'RUN_CONFIG.json'),manifest=pin(packet/'RUN_MANIFEST.json'),
        request=pin(packet/'PERMISSION_REQUEST.json'),result=pin(packet/'execution/RESULT.json'),
        imports=pin(config['batch_evidence']+'.core-imports.json'),
        before_snapshot=pin(packet/'execution/PHASE_CACHE_BASELINE_USED.json'),
        post_snapshot=pin(packet/'execution/POST_CACHE_OBSERVATION.json'),
        prior_bridge=phase['prepared_bridge'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--descriptor',type=Path);modes.add_argument('--saved-packet',type=Path)
    modes.add_argument('--preflight-descriptor',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    try:
        if args.preflight_descriptor:result=preflight_descriptor(args.preflight_descriptor)
        else:result=verify(args.descriptor)if args.descriptor else reassess_saved(args.saved_packet)
    except Exception as error:
        # Persist the original error without awarding a qualified status or
        # swallowing its traceback/exit code. Existing evidence is never reused.
        result=dict(schema='rejected-shared-packet-verification-v1',
            status='BLOCKED_CACHE_INTEGRITY'if isinstance(error,CacheIntegrityError)else'REJECTED_HOST_CONTRACT',
            safe_to_continue=False,error_type=type(error).__name__,first_error=str(error),
            traceback=traceback.format_exc(),product_failure_inferred=False)
        with args.output.open('x')as stream:json.dump(result,stream,indent=2,ensure_ascii=False);stream.write('\n')
        raise
    with args.output.open('x')as stream:json.dump(result,stream,indent=2,ensure_ascii=False);stream.write('\n')
    if args.descriptor:
        bridge=phase_bridge(result,args.output)
        if bridge is not None:
            path=Path(result['current_closeout']['phase_cache']['next_bridge_path'])
            with path.open('x')as stream:json.dump(bridge,stream,indent=2,ensure_ascii=False);stream.write('\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
