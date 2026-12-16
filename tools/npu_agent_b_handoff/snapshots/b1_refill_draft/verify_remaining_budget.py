"""Only new finite-next-child budget cases; no old Host suite/Runtime."""
from pathlib import Path
import json,sqlite3,sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import auto_refill as r
scope=r.read(HERE/'host-evidence/HOST_ONLY_REQUEST.json');limits=scope['limits']
ordinary={'batches':1,'nodes':1,'imports':1,'seconds':600,'wait_seconds':120}
assert r.next_child_fits(ordinary,limits)
for key,value in [('seconds',43100),('wait_seconds',1760)]:
 usage=dict(ordinary);usage[key]=value;assert not r.next_child_fits(usage,limits)
# Actual full refill path against a COPY of the marked Host cumulative SQL.
source=sqlite3.connect(HERE/'host-evidence/HOST_ONLY_LEDGER.sqlite3');copy=sqlite3.connect(HERE/'host-evidence/WAIT_BUDGET_FIXTURE.sqlite3');source.backup(copy);source.close()
copy.execute('UPDATE reservations SET wait=1400 WHERE ordinal=0');copy.commit();copy.close()
request=r.pin(HERE/'host-evidence/HOST_ONLY_REQUEST.json');base=Path(r.read(scope['manifest']['path'])['pins'][0]['path']);reviews=[x['path']for x in scope['parent_derived_child_policy']['source_review_pins']]
result=r.refill_next_child(parent_request=request,reviews=reviews,base_config=base,ledger_path=HERE/'host-evidence/WAIT_BUDGET_FIXTURE.sqlite3',output_root=HERE,physical=0,batch_size=1)
assert result['status']=='FINITE_PARENT_BUDGET_EXHAUSTED'
report={'status':'PASS_HOST_ONLY','checks':['ordinary next child fits','remaining whole-phase seconds cannot fit600','remaining wait cannot fit120','full actual refill returns finite-budget status before producer/claim'], 'result':result,'new_reservations':0,'Core_imports':0,'Runtime_calls':0}
(HERE/'host-evidence/REMAINING_BUDGET_RESULT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
