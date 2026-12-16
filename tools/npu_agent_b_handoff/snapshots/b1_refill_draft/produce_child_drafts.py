#!/usr/bin/env python3
"""Host-only extension of existing B1 packet preparation; never authorizes/runs.

Review is per exact original function/source, not a synthetic per-node observer.
Source-reviewed UNKNOWN nodes may produce unsigned proposals, never executable GO.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import shutil
import sys

HERE = Path(__file__).resolve().parent
ST = HERE.parent
OLD = ST / 'b1-continuous-stage-request-20261214'
BASE = ST / 'b1-9456-alias-merge-reception-20261215/physical0/CONFIG.json'
SNAPSHOT = ST.parent / 'worktrees/agent-b-npu4-short-batch-20261209/upstream/vllm'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def write(path, value):
    path = Path(path)
    encoded = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    # Repeated planning is deterministic and must not silently replace a freeze.
    if path.exists():
        need(path.read_text() == encoded, 'existing draft differs; create a new version: ' + str(path))
    else:
        path.write_text(encoded)
    return pin(path)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def qualified_rows(review, config):
    """Validate exact family proof and real current inventory/history, no Runtime."""
    need(review['schema'] == 'SOURCE_REVIEWED_ORIGINAL_FUNCTION_SCREENING_V1', 'unreviewed function schema')
    need(review['formal_pass'] is False and review['qualification_is_execution'] is False, 'false formal/actual claim')
    need(review['candidate'] == config['candidate'] and review['Core'] == config['Core'], 'candidate/Core differs')
    for p in [review['source'], *review['required_sources'], *review['collection']]:
        need(sha(p['path']) == p['sha256'], 'source/collection pin changed')
    source = Path(review['source']['path'])
    need(source == Path(config['snapshot']) / review['test_file'], 'source outside exact snapshot')
    tree = ast.parse(source.read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == review['function']]
    need(len(fn) == 1 and ast.dump(fn[0], include_attributes=False) == review['function_AST'], 'original body/fixture/decorator changed')
    need(review['original_device_compute_path'] is True and review['single_device'] is True and
         type(review['memory_bound_bytes']) is int and 0 < review['memory_bound_bytes'] <= 2048 * 1024**2,
         'no reviewed original lowload device/resource proof')
    hist = load('existing_b1_history', Path(read(OLD/'STAGE_CONFIG.json')['history_filter']['path']))
    old = read(OLD / 'STAGE_CONFIG.json')
    paths = old['history']['prior_screening_databases'] + config.get('prior_screening_databases',[]) + [config['historical_queue'],old['history']['historical_queue'],
        str(ST/'b1-packed-seven-screening-20261214/physical0/run/screening.sqlite3')]
    excluded, current, receipts = hist.collect_history(paths, read(config.get('formal_ledger') or old['history']['formal_ledger'])['results'])
    con = sqlite3.connect('file:' + old['history']['historical_queue'] + '?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        # Exact reviewed function -> all its real inventory parameter IDs.
        inventory = [dict(r) for r in con.execute('SELECT node_id,function_id,status,metadata FROM nodes WHERE function_id=?',
            (review['test_file'] + '::' + review['function'],))]
    finally:
        con.close()
    items = {x['nodeid'] for p in review['collection'] for x in read(p['path'])['items']}
    decisions, selected = [], []
    for row in inventory:
        node = row['node_id']; meta = json.loads(row['metadata'])
        status = 'SOURCE_REVIEWED_UNSIGNED_DRAFT'
        if node in excluded: status = 'EXCLUDED_FORMAL_OR_ANY_ATTEMPT'
        elif row['status'] not in ('UNKNOWN', 'NOT_RUN'): status = 'BLOCKED_CURRENT_STATE_REQUIRES_REVIEW'
        elif meta['official_test_sha256'] != review['source']['sha256']: status = 'BLOCKED_INVENTORY_SOURCE_MISMATCH'
        elif node not in items: status = 'BLOCKED_NO_REAL_ORIGINAL_COLLECTION'
        decisions.append(dict(node_id=node, prior_status=row['status'], decision=status))
        if status == 'SOURCE_REVIEWED_UNSIGNED_DRAFT': selected.append(node)
    return selected, decisions, receipts


def prepare(review_paths, base_config=BASE, target=HERE, runtime_source=None, packet_ordinal=0, *, parent_request_override=None, excluded_parent_nodes=(), batch_size=100, selection_context=None, cache_transition_receipt=None, parent_cache_binding=None):
    need(type(packet_ordinal) is int and 0<=packet_ordinal<20, 'packet ordinal outside single finite parent')
    target=Path(target).absolute()
    need(target.parent==ST and target.resolve()==target, 'versioned output must be canonical direct _state child')
    target.mkdir(exist_ok=True)
    runtime_source=Path(runtime_source or HERE/'runtime').resolve(strict=True)
    (target/'runtime').mkdir(exist_ok=True)
    for path in runtime_source.glob('*.py'):
        destination=target/'runtime'/path.name
        if destination.exists():need(sha(destination)==sha(path), 'existing copied runtime differs')
        else:shutil.copy2(path,destination)
    for name in ('parent_controller_adapter.py','legacy_parent_derived_binding.py','child_source_contract.py','produce_child_drafts.py','continuous_parent.py','auto_refill.py'):
        origin=HERE/name;destination=target/name
        if origin.exists() and origin!=destination:
            if destination.exists():need(sha(destination)==sha(origin),'generated child helper changed')
            else:shutil.copy2(origin,destination)
    base = read(base_config)
    reviews, pins, allnodes, decisions, provenance = [], [], [], [], []
    node_review = {}
    for path in review_paths:
        review = read(path)
        selected, observed, history = qualified_rows(review, base)
        for node in selected:
            need(node not in node_review, 'duplicate node across reviewed functions')
            node_review[node] = review
        reviews.append(review); pins.append(pin(path)); allnodes.extend(selected)
        decisions.extend(observed); provenance.extend(history)
    eligible_nodes = sorted(allnodes)
    need(type(batch_size)is int and 1<=batch_size<=100,'bounded child batch size required')
    need(len(excluded_parent_nodes)==len(set(excluded_parent_nodes)),'duplicate parent exclusions')
    nodes = [n for n in eligible_nodes if n not in set(excluded_parent_nodes)][:batch_size]
    need(len(nodes) <= 100, 'This source-compatible draft batch exceeds existing100-node session bound; split reviewed input before freezing')
    review_bundle = write(target/'FUNCTION_REVIEWS.json', dict(schema='EXPLICIT_SOURCE_FUNCTION_REVIEW_BUNDLE_V1', reviews=pins,
        semantic_review_automatic=False, qualification_is_execution=False))
    write(target/'ACTUAL_INVENTORY_SELECTION.json',dict(schema='REAL_INVENTORY_TO_UNSIGNED_DRAFT_SELECTION_V2',nodes=nodes,decisions=decisions,
        history_databases=provenance,formal_pass=False,actual_NPU_tests=0,
        note='Explicit independent function reviews consumed as data. No source rewrite required to process another reviewed function.'))
    if not nodes:
        return dict(status='NO_QUALIFIED_UNATTEMPTED_NODES', source_qualified_nodes=[], formal_pass=False,
            ROOT_GO_created=False, NPU_calls=0, Core_imports=0, Core_builds=0)
    proposal = dict(schema='PROPOSED_PARENT_DERIVED_CHILD_BINDING_V2',status='PROPOSED_FINITE_QUALIFICATION_TRIAL_NOT_GRANTED',
        old_request=pin(OLD/'PERMISSION_REQUEST.json'),unchanged_candidate=base['candidate'],Core=base['Core'],
        limits=read(OLD/'PERMISSION_REQUEST.json')['limits'], initial_source_reviewed_new_nodes=nodes,derived_descriptor_mode='DETERMINISTIC_REVIEWED_REFILL_V4',
        source_review=review_bundle, source_review_pins=pins, formal_pass=False, execution_permission=False,
        contract_differences=[
          'Old generic bridge requires an independently present exact childgrant and one executiongroup keyed toauthoritySHA. Newproposal allows deterministic childbinding records derived only from one genuinelyapprovedparent, without a newper-node/per-packet userapproval.',
          'Parent phase identity/budget key remainsstable. Eachderivedchild reserves cumulativeattempt/node/import/wait/time once underparentlock beforelaunch; no newphase perappend orbudget reset.',
          'Child group identity must be SHA(parentidentity+packetordinal+exactnodes+candidate/Core); physical0/1variants sharethat childgroup. Old globalauthoritySHA claim must not blocksecondlegitimatechild nor permit duplicatevariant execution.',
          'Actual Runtime still requires exact child config/request bindings, originalsource/collect proof, V2/classifiedresources/cache/B2priority. No self-granted approval or bypass of toolapproval.',
          'Unknowninventory is not executable. Only this exactsource-reviewed function qualifies here; futurefunctionreviews must have equally realsource/fixture/resource/collect evidence.'],
        activation_requirements=['Userapprovalofversionedfiniteparentandderivedchildpolicy','Rootformalparentauthority+toolapproval','Freshresource/V2/cache/B2priority','GenuinefiniteparentqualificationtrialapprovalplusRootHostsourcequalificationandtoolapprovalrequired; actualRuntimequalificationNOT_RUN'],
        no_ROOT_GO_created=True, no_authority_created=True)
    # Parent manifest intentionally excludes derivative configs; no circular R->M->config->R hash.
    corepins=[pin(base_config),pin(OLD/'STAGE_CONFIG.json'),review_bundle,*pins,pin(HERE/'produce_child_drafts.py'),pin(HERE/'parent_controller_adapter.py'),pin(HERE/'legacy_parent_derived_binding.py'),pin(HERE/'child_source_contract.py'),pin(HERE/'continuous_parent.py'),pin(HERE/'auto_refill.py')]
    corepins += [pin(p) for p in sorted((target/'runtime').glob('*.py'))]
    manifest=write(target/'RUN_MANIFEST.json',dict(schema='FINITE_SCREENING_PARENT_PRODUCER_REVIEW_MANIFEST_V2',pins=corepins,
        initial_nodes=nodes,limits=proposal['limits'],Core=base['Core'],source_product_unchanged=True,execution_permission=False))
    request=write(target/'PERMISSION_REQUEST.json',dict(schema='FINITE_SCREENING_PARENT_PRODUCER_PERMISSION_REQUEST_V2',
        status='UNAPPROVED_FINITE_QUALIFICATION_TRIAL_NO_GO',manifest=manifest,candidate=base['candidate'],Core=base['Core'],
        limits=proposal['limits'],refill_batch_size=100,qualification_trial={'allowed':True,'formal_pass':False,'scope':'finite reviewed original nodes only','Core_builds':0,'requires_Root_Host_review':True,'requires_tool_approval':True},physical_devices=[0,1],derived_state_paths={'stage_output':str(target/'parent-run'),'cumulative_ledger_path':str(target/'parent-ledger.sqlite3'),'child_directory_parent':str(ST),'child_directory_prefix':target.name+'-derived-child-','ordinal_width':3,'child_output_suffix':'physical{selected}/run'},initial_source_reviewed_new_nodes=nodes,
        parent_derived_child_policy=proposal,one_stage_approval_not_per_node=True,formal_pass=False,execution_permission=False))
    if parent_cache_binding is not None and parent_request_override is None:
        for item in parent_cache_binding.values():need(sha(item['path'])==item['sha256'],'Root cache policy source changed')
        value=read(request['path']);value['cache_transition_policy']=parent_cache_binding['policy'];value['cache_transition_validator']=parent_cache_binding['validator'];Path(request['path']).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');request=pin(request['path'])
    if parent_request_override is not None:
        need(sha(parent_request_override['path'])==parent_request_override['sha256'],'parent Request changed during producer')
        request=parent_request_override
    selection=write(target/'PARENT_SELECTION.json',dict(schema='PARENT_REFILL_EXACT_NODE_SELECTION_V1',eligible_nodes=eligible_nodes,excluded_parent_nodes=list(excluded_parent_nodes),batch_size=batch_size,nodes=nodes,context=selection_context,execution_permission=False))
    # Exact source profile consumed by the existing source_scope validator.
    bynode=[dict(node_id=n,candidate=base['candidate'],Core=base['Core'],original_source_sha256=node_review[n]['source']['sha256'],
        source=node_review[n]['source'],required_sources=node_review[n]['required_sources'],collection=node_review[n]['collection'],
        family=node_review[n]['test_file']+'::'+node_review[n]['function'],source_fixture_resource_review=True,original_device_compute_path=True,
        qualification_kind='EXACT_ORIGINAL_COLLECT_MATCH',single_device=True,maximum_reported_memory_mib=(node_review[n]['memory_bound_bytes']+1024**2-1)//1024**2,
        formal_pass=False) for n in nodes]
    qual=write(target/'SOURCE_QUALIFICATION.json',dict(schema='REVIEWED_STAGE_SOURCE_QUALIFICATION_V1',candidate=base['candidate'],Core=base['Core'],nodes=bynode,
        formal_pass=False,current_candidate_collect='NOT_RUN_WORKER_MUST_RECHECK'))
    for physical in (0,1):
        part=target/('physical'+str(physical));part.mkdir(exist_ok=True)
        proofpins, overlays = [], []
        for index, node in enumerate(nodes):
            review = node_review[node]
            proof = write(part/('READINESS_PROOF_%03d.json'%index),dict(schema='SOURCE_REVIEWED_SCREENING_OVERLAY_V1',node_id=node,official_source=review['source'],
                old_queue_changed=False,formal_ledger_changed=False,screening_readiness='SOURCE_REVIEWED_FOR_BOUNDED_NPU_SCREENING',formal_pass=False,
                required_sources=review['required_sources'],collection=review['collection']))
            proofpins.append(proof)
            overlays.append(dict(node_id=node,prior_queue_status=next(r['prior_status'] for r in decisions if r['node_id']==node),source=review['source'],
                screening_readiness='READY_FOR_SCREENING',readiness_dependency_overlay=proof['path']))
        overlay=write(part/'CLASSIFICATION_OVERLAY.json',dict(schema='FINITE_AUTOMATIC_SCREENING_CLASSIFICATION_V1',historical_queue_changed=False,
            official_ledger_changed=False,ready_nodes=nodes,nodes=overlays,
            note='Source eligibility overlay only. NoGO, noactualresourceadmission, noNPU/formalpass; oldDBunchanged.'))
        c=copy.deepcopy(base)
        c['parent_child_source_review']=qual;c['parent_review_inputs']=pins;c['parent_refill_selection']=selection
        c['parent_legacy_entry']=pin(HERE/'runtime/host_check_entry.py')
        c['conditional_family_policy']={'parent_source_reviewed_child':True,'formal_ledger_write':False}
        c['runtime_stage_limits']={'batches':1,'new_groups':64,'new_bytes':134217728,'native_log_bytes':16777216}
        for k in ('source_only_readiness','not_run_recovery','unentered_recovery'):c.pop(k,None)
        c.update(run_id=target.name+'-physical'+str(physical),phase_id=target.name+'-physical'+str(physical),
            physical_devices=[physical],expected_pci_bus={0:'0000:C1:00.0',1:'0000:C2:00.0'}[physical],nodes=nodes,
            output=str(part/'run'),batch_sizes=[len(nodes)],max_batches=1,max_core_imports=1,Core_imports_max=1,max_nodes=len(nodes),
            worker_seconds=300,device_seconds=600,screenable_files=sorted({r['test_file'] for r in reviews}),candidate_overlay=overlay,
            source_pins=list({r['source']['path']:r['source'] for r in reviews}.values()))
        for k in ('ASCEND_RT_VISIBLE_DEVICES','JITTOR_VLLM_ACL_PHYSICAL_DEVICES','B_ALLOCATED_NPU'):c['environment'][k]=str(physical)
        c['classified_shared_admission']['physical_device']=physical;c['classified_shared_admission']['physical_pci']=c['expected_pci_bus']
        c['prelaunch_wait']['b2_priority_receipt']=str(target/'B2_PRIORITY.json');c['prelaunch_wait']['max_wait_seconds']=120
        oldcache=read(OLD/'STAGE_CONFIG.json')
        c['cache_receipt']=base['cache_receipt'];c['baseline']=base['baseline'];c['runtime_jit_contract']=base['runtime_jit_contract']
        if cache_transition_receipt is not None:
            verified=cache_transition_receipt['verified_response']
            need(verified.get('schema')=='PARENT_VALIDATED_SAFE_CHILD_POST_CACHE_V1'and verified.get('status')=='VERIFIED_PROSPECTIVE_POST_CACHE_NOT_CURRENT_ADMISSION'and verified.get('activation_allowed')is True,'cache transition is not activated')
            c['baseline']=verified['new_baseline'];c['cache_receipt']=cache_transition_receipt['receipt'];c['parent_cache_transition']=cache_transition_receipt
        scope=write(part/'LOW_LOAD_SOURCE_SCOPE.json',dict(schema='EXACT_PARENT_SOURCE_REVIEWED_LOWLOAD_V1',nodes=nodes,
            Engine_allowed=False,parent_request=request,framework=base['candidate']['framework_compat'],adapter=base['candidate']['adapter'],
            Core=base['Core'],source_review=qual,source_pins=c['source_pins'],minimum_free_mib=49152,own_reported_memory_watch_mib=24576))
        c['low_load_resource_contract']=scope
        rows=c['pins']+[review_bundle,*pins,qual,*proofpins,overlay,scope,request,selection,pin(HERE/'parent_controller_adapter.py'),pin(HERE/'legacy_parent_derived_binding.py'),pin(HERE/'child_source_contract.py'),pin(HERE/'produce_child_drafts.py')]
        rows += [p for review in reviews for p in review['collection']+review['required_sources']]
        rows += [pin(p) for p in sorted((target/'runtime').glob('*.py'))]
        rows += [pin(p) for p in sorted((HERE/'runtime').glob('*.py'))]
        rows += [pin(target/name)for name in ('parent_controller_adapter.py','legacy_parent_derived_binding.py','child_source_contract.py','produce_child_drafts.py','continuous_parent.py','auto_refill.py')if(target/name).exists()]
        if cache_transition_receipt is not None:rows += [c['baseline'],c['cache_receipt'],cache_transition_receipt['validator'],cache_transition_receipt['policy']]+cache_transition_receipt['verified_response']['source_evidence']
        rows += c['source_pins']+oldcache['extra_header_pins']+[c['runtime_jit_contract'],c['baseline'],c['cache_receipt']]
        unique={}
        for row in rows:
            need(row['path'] not in unique or row['sha256']==unique[row['path']]['sha256'],'conflictingpin')
            unique[row['path']]=row
        c['pins']=list(unique.values())
        config=write(part/'CONFIG.json',c)
        childrequest=write(part/'REQUEST.json',dict(schema='GENERIC_NPU_SCREENING_REQUEST_V1',config_sha256=config['sha256'],core_builds=0,
            max_nodes=len(nodes),max_batches=1,max_core_imports=1,auxiliary_new_imports=0,auxiliary_process_imports=0,auxiliary_builds=0,cached_helper_imports_max=5,cached_helper=c['cached_helper'],device_seconds=600,worker_seconds=300,nodes=nodes,
            physical_devices=[physical],formal_pass=False,needs_root_actual_admission=True,
            source_only_actual_collection='DEFERRED_TO_REAL_WORKER_BUDGET_NOT_HOST_PASS',runtime_jit_contract=c['runtime_jit_contract'],
            current_f2b_compiler_lease=True,no_old_go_reuse=True,prelaunch_wait=c['prelaunch_wait'],parent_child_source_review=c['parent_child_source_review'],conditional_family_policy=c['conditional_family_policy'],runtime_stage_limits=c['runtime_stage_limits']))
        if c.get('parent_cache_transition'):
            value=read(childrequest['path']);value['parent_cache_transition']=c['parent_cache_transition'];Path(childrequest['path']).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');childrequest=pin(childrequest['path'])
        entry=pin(HERE/'runtime/host_check_entry.py')
        write(part/'DESCRIPTOR_DRAFT.json',dict(schema='reviewed-generic-screening-packet-draft-v2',qualification_kind='runner-screening-generic-draft-v2',
            status='UNSIGNED_NOT_EXECUTABLE',config=config,request=childrequest,parent_request=request,source_qualification=qual,
            nodes=nodes,physical_device=physical,Core=c['Core'],candidate=c['candidate'],formal_pass=False,execution_authorized=False,
            parent_budget_consumed=False,parent_packet_ordinal=packet_ordinal,grant=None,execute=None,
            preflight=[c['python'],'-I','-S','-B',entry['path'],'--config',config['path'],'check'],
            activation='Versionedparentadaptermayderiveexactlegacybindingonlyfromgenuinelyapprovedfiniteparent; thisdraftneveractsasgrant.'))
    bridge=load('draft_parent_structure_bridge',HERE/'legacy_parent_derived_binding.py')
    variant_check=bridge.validate_variants([read(target/('physical'+str(n))/'DESCRIPTOR_DRAFT.json') for n in (0,1)])
    write(target/'ACTUAL_VARIANT_STRUCTURE_CHECK.json',variant_check)
    write(target/'PROPOSED_PARENT_CONTRACT_V2.json',proposal)
    return dict(status='ACTUAL_UNATTEMPTED_NODE_TO_UNSIGNED_CHILD_DRAFT_PASS',source_qualified_nodes=nodes,
        physical_variants=[0,1],parent_request=request,formal_pass=False,Core_builds=0,Core_imports=0,NPU_calls=0,
        ROOT_GO_created=False,actual_execution='NOT_RUN',initial_source_qualified_count=len(nodes),requested_capacity_is_not_queue=1000)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare'])
    parser.add_argument('--review', action='append', type=Path, default=[])
    parser.add_argument('--review-inbox', type=Path)
    parser.add_argument('--base-config', type=Path, default=BASE)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    parser.add_argument('--runtime-source', type=Path, default=HERE/'runtime')
    parser.add_argument('--packet-ordinal', type=int, default=0)
    args=parser.parse_args()
    paths=args.review + (sorted(args.review_inbox.glob('*.json')) if args.review_inbox else [])
    need(paths and len(paths)==len(set(p.resolve() for p in paths)), 'explicit --review or nonempty review inbox required; duplicates rejected')
    result=prepare(paths,args.base_config,args.output_dir,args.runtime_source,args.packet_ordinal);write(args.output_dir/'ACTUAL_PRODUCER_RESULT.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    raise SystemExit(main())
