"""Proposed Host-only parent-derived reservation bridge. NOT an executor.

One real approved parent may delegate exact child binding without another user
approval. Existing runner activation is not silently changed. No GO is emitted.
"""
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import time

class Refused(ValueError):
    pass

def need(ok,msg):
    if not ok:raise Refused(msg)

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_parent(parent_path, *, now=None):
    """Actual positive requires real supplied direct approval pinned to this scope.

    This package supplies none. Source/data tests of accounting below are NOT a
    fake parent approval and cannot pass this entry point.
    """
    p=Path(parent_path)
    need(p.is_absolute() and p.resolve()==p and not p.is_symlink() and p.stat().st_uid==os.getuid(),'noncanonical or foreign parent')
    parent=json.loads(p.read_text());now=time.time() if now is None else now
    need(parent.get('schema')=='APPROVED_FINITE_SCREENING_PARENT_DERIVATION_V2' and parent.get('execution_authorized') is True,
         'No genuine approved V2 parent supplied')
    a=parent['direct_user_approval'];ap=Path(a['path'])
    need(ap.is_absolute() and ap.resolve()==ap and not ap.is_symlink() and ap.stat().st_uid==os.getuid() and digest(ap)==a['sha256'],'direct approval identity differs')
    evidence=json.loads(ap.read_text())
    # Explicit exact structured review receipt must bind real approval. An old
    # Native, bcaf, or single-packet approval cannot satisfy these fields.
    scope=evidence.get('exact_approved_binding',{})
    need(evidence.get('actual_direct_user_message_recorded') is True and scope.get('request_sha256')==parent['request']['sha256']
         and scope.get('derived_child_policy_sha256')==parent['derived_child_policy']['sha256'], 'approval does not bind this request and proposed policy')
    for name in ('request','manifest','derived_child_policy'):
        item=parent[name];need(digest(item['path'])==item['sha256'],'parent frozeninput changed: '+name)
    request=json.loads(Path(parent['request']['path']).read_text())
    need(request['candidate']==parent['candidate'] and request['Core']==parent['Core'], 'parent candidate/Core not bound to request')
    need(request['manifest']==parent['manifest'] and request['limits']==parent['limits'], 'parent manifest/budget not bound to request')
    policy=json.loads(Path(parent['derived_child_policy']['path']).read_text())
    need(canonical(policy)==canonical(request['parent_derived_child_policy']), 'parent derived policy not bound to request')
    need(parent['not_before']<=now<parent['expires'] and 0<parent['expires']-parent['not_before']<=43200,'parent expired or walllimit expanded')
    need(parent['limits']==dict(max_batches=20,max_new_nodes=1000,total_wall_seconds=43200,max_core_imports=20,
        core_builds=0,auxiliary_new_imports=0,product_retries=0,max_worker_seconds=1500,max_resource_wait_seconds_total=1800,resource_poll_interval_seconds=120),
        'parent finite stage limits differ')
    return parent,digest(p)

def child_key(parent_sha, ordinal, nodes, candidate, core_sha):
    need(type(ordinal)is int and 0<=ordinal<20,'packetordinal outsideparent')
    need(type(nodes)is list and 1<=len(nodes)<=100 and len(nodes)==len(set(nodes)),'invalid uniquechildnodes')
    # Physical card is intentionally excluded. Both permissible variants share
    # one packet key, preventing cross-device double consumption.
    return hashlib.sha256(canonical(dict(parent_sha256=parent_sha,ordinal=ordinal,nodes=nodes,candidate=candidate,Core_sha256=core_sha)).encode()).hexdigest()

def reserve_accounting_only(dbpath,parent_sha,limits,*,ordinal,nodes,candidate,core_sha,physical,seconds,wait_seconds):
    """Pure transactional accounting, not authorization and never a runner.

    Public runtime integration must call derive() below. Host tests may call this
    primitive on a temporary DB and mark all results HOST_TEST_NOT_AUTHORITY.
    """
    need(physical in (0,1) and type(physical)is int,'device not in parent0/1')
    need(type(seconds)is int and 0<seconds<=3600,'childfinite budget')
    need(type(wait_seconds)is int and 0<=wait_seconds<=1800,'childwait outsidebound')
    key=child_key(parent_sha,ordinal,nodes,candidate,core_sha)
    p=Path(dbpath);need(p.parent.is_dir() and p.parent.resolve()==p.parent and p.parent.stat().st_uid==os.getuid(),'ledgerparent invalid')
    if p.exists():need(p.resolve()==p and not p.is_symlink() and p.stat().st_uid==os.getuid(),'ledgerinvalid')
    db=sqlite3.connect(p,timeout=5)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS parent_identity(singleton INTEGER PRIMARY KEY CHECK(singleton=1),sha TEXT NOT NULL,limits TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS reservations(key TEXT PRIMARY KEY,ordinal INTEGER UNIQUE,nodes TEXT,physical INTEGER,seconds INTEGER,wait INTEGER,imports INTEGER)')
        db.execute('CREATE TABLE IF NOT EXISTS attempted_nodes(node TEXT PRIMARY KEY,packet TEXT NOT NULL)')
        db.commit();db.execute('BEGIN IMMEDIATE')
        identity=db.execute('SELECT sha,limits FROM parent_identity WHERE singleton=1').fetchone()
        if identity is None:db.execute('INSERT INTO parent_identity VALUES(1,?,?)',(parent_sha,canonical(limits)))
        else:need(identity==(parent_sha,canonical(limits)),'different parent or alteredlimits cannot reset ledger')
        need(db.execute('SELECT 1 FROM reservations WHERE ordinal=? OR key=?',(ordinal,key)).fetchone()is None,'child/variant alreadyreserved')
        need(not any(db.execute('SELECT 1 FROM attempted_nodes WHERE node=?',(n,)).fetchone() for n in nodes),'node alreadyreserved in parent')
        count,total_time,total_wait,imports=db.execute('SELECT count(*),coalesce(sum(seconds),0),coalesce(sum(wait),0),coalesce(sum(imports),0) FROM reservations').fetchone()
        total_nodes=db.execute('SELECT count(*) FROM attempted_nodes').fetchone()[0]
        need(count+1<=limits['max_batches'] and imports+1<=limits['max_core_imports'] and total_nodes+len(nodes)<=limits['max_new_nodes'], 'cumulativepacket/import/nodebudget exhausted')
        need(total_time+seconds<=limits['total_wall_seconds'] and total_wait+wait_seconds<=limits['max_resource_wait_seconds_total'],'cumulativetime/waitbudget exhausted')
        db.execute('INSERT INTO reservations VALUES(?,?,?,?,?,?,1)',(key,ordinal,canonical(nodes),physical,seconds,wait_seconds))
        db.executemany('INSERT INTO attempted_nodes VALUES(?,?)',[(n,key)for n in nodes]);db.commit()
        return dict(schema='PARENT_DERIVED_RESERVATION_NOT_GO_V2',parent_sha256=parent_sha,child_key=key,
            ordinal=ordinal,nodes=nodes,physical=physical,Core_imports_reserved=1,
            actual_Core_imports='NOT_OBSERVED',Core_builds=0,execution_permission=False,
            cumulative_reserved=dict(batches=count+1,nodes=total_nodes+len(nodes),imports=imports+1,seconds=total_time+seconds,wait_seconds=total_wait+wait_seconds),
            no_new_user_authority_issued=True,requires_original_runner_exact_binding_and_tool_approval=True)
    finally:
        db.close()

def validate_draft(d):
    """Exact real child structure check usable before any parent is approved."""
    need(d.get('schema')=='reviewed-generic-screening-packet-draft-v2' and d.get('execution_authorized') is False
         and d.get('grant') is None and d.get('execute') is None,'not an unsignedchilddraft')
    ordinal=d.get('parent_packet_ordinal')
    need(type(ordinal)is int and 0<=ordinal<20,'missing/invalid parent packet ordinal')
    need(type(d.get('physical_device'))is int and d['physical_device'] in (0,1),'unapproved physical variant')
    for name in ('config','request','source_qualification'):
        need(digest(d[name]['path'])==d[name]['sha256'],'child sourcebinding changed')
    c=json.loads(Path(d['config']['path']).read_text());r=json.loads(Path(d['request']['path']).read_text())
    need(c['nodes']==r['nodes']==d['nodes'] and r['config_sha256']==d['config']['sha256'],'childnode/requestconfig mismatch')
    need(c['physical_devices']==r['physical_devices']==[d['physical_device']],'child physical/request mismatch')
    need(c['candidate']==d['candidate'] and c['Core']==d['Core'],'child configcandidate/Core mismatch')
    need(c['Core_builds']==c['retries']==0 and c['max_batches']==c['max_core_imports']==1 and c['environment']['JITTOR_NO_BUILD']=='1','child widensexecution')
    return c,r

def validate_variants(drafts):
    """Both physical variants share a slot; duplicate or divergent slots refuse.

    This is a finite pre-reviewed list. It does not authorize dynamic new families.
    """
    slots={};groups={}
    for d in drafts:
        validate_draft(d)
        group=child_key(d['parent_request']['sha256'],0,d['nodes'],d['candidate'],d['Core']['sha256'])
        ordinal=d['parent_packet_ordinal']
        need(ordinal not in slots or slots[ordinal]==group,'different children duplicate parent ordinal')
        if group in groups:
            old_ordinal,physical=groups[group]
            need(ordinal==old_ordinal,'same packet variants have different ordinals')
            need(d['physical_device'] not in physical,'duplicate child ordinal/physical variant')
            physical.add(d['physical_device'])
        else:groups[group]=(ordinal,{d['physical_device']})
        slots[ordinal]=group
    return {'distinct_child_slots':len(slots),'physical_variants':len(drafts),'execution_permission':False}

def derive(parent_path,descriptor_draft_path,ledger_path):
    parent,parent_sha=validate_parent(parent_path)
    need(str(Path(ledger_path).resolve())==parent['cumulative_ledger_path'],'alternateledger would resetbudget')
    p=Path(descriptor_draft_path);d=json.loads(p.read_text());c,r=validate_draft(d)
    need(d['candidate']==parent['candidate'] and d['Core']==parent['Core'],'child candidate/Core outsideparent')
    need(d['parent_request']==parent['request'],'child belongs to anotherparentrequest')
    need(c['worker_seconds']<=parent['limits']['max_worker_seconds'],'child workerlimit differs')
    # A fixed list of pre-reviewed descriptors, NOT arbitrary unreviewed refill.
    need(parent.get('qualified_descriptor_sha256',[]).count(digest(p))==1,'childdraft not explicitlyreviewed underparent')
    need(time.time()+c['device_seconds']<=parent['expires'], 'child budget would outlive fixed parent expiry')
    return reserve_accounting_only(ledger_path,parent_sha,parent['limits'],ordinal=d['parent_packet_ordinal'],nodes=d['nodes'],
        candidate=d['candidate'],core_sha=d['Core']['sha256'],physical=d['physical_device'],
        seconds=c['device_seconds'],wait_seconds=c['prelaunch_wait']['max_wait_seconds'])
