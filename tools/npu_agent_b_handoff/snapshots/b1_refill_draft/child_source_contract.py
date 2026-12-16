"""Per-child source review adapter, preserving the fixed121 branch unchanged."""
from pathlib import Path
import importlib.util,json
from parent_controller_adapter import exact_pin,need,read,digest
HERE=Path(__file__).resolve().parent

def proof_for(cfg):
 item=cfg['parent_child_source_review'];proof=read(exact_pin(item));frozen={p['path']:p['sha256']for p in cfg['pins']}
 need(frozen.get(item['path'])==item['sha256'],'child source review not frozen')
 need(proof['schema']=='REVIEWED_STAGE_SOURCE_QUALIFICATION_V1'and proof['candidate']==cfg['candidate']and proof['Core']==cfg['Core']and proof['formal_pass']is False,'child source/candidate differs')
 need(cfg['candidate']=={'framework_compat':'f2b5739f149f80c13d696f45f6c282bcee115296','adapter':'9456fed63b973ebd082163bb52016c11a1cf1c0e'},'unreviewed runtime candidate')
 need([x['node_id']for x in proof['nodes']]==cfg['nodes'],'source exact node list differs')
 need(cfg['max_batches']==cfg['max_core_imports']==1 and cfg['batch_sizes']==[len(cfg['nodes'])]and len(cfg['nodes'])<=100,'child session scope differs')
 need(cfg['Core_builds']==cfg['retries']==0 and cfg['worker_seconds']==300 and cfg['device_seconds']==600,'child finite scope differs')
 spec=importlib.util.spec_from_file_location('child_inventory_producer',HERE/'produce_child_drafts.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 selected=[]
 for r in cfg['parent_review_inputs']:
  exact_pin(r);need(frozen.get(r['path'])==r['sha256'],'independent review missing from pins')
  nodes,_,_=m.qualified_rows(read(r['path']),cfg);selected.extend(nodes)
 if cfg.get('parent_refill_selection'):
  selection=read(exact_pin(cfg['parent_refill_selection']));need(frozen.get(cfg['parent_refill_selection']['path'])==cfg['parent_refill_selection']['sha256'],'selection not frozen')
  need(selection['schema']=='PARENT_REFILL_EXACT_NODE_SELECTION_V1'and selection['eligible_nodes']==sorted(selected),'refill inventory scope changed')
  need(selection['nodes']==cfg['nodes']==[n for n in sorted(selected)if n not in set(selection['excluded_parent_nodes'])][:selection['batch_size']],'refill selection differs')
 else:need(sorted(selected)==cfg['nodes'],'real inventory/history/source review no longer matches child')
 for n in proof['nodes']:
  for p in [n['source'],*n['required_sources'],*n['collection']]:
   exact_pin(p);need(frozen.get(p['path'])==p['sha256'],'source/fixture/collect missing from child freeze')
 return proof
