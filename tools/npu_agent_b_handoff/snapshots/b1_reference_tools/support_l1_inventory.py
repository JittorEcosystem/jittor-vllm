"""Read-only 69-group contract and static official selector inventory."""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from support_matrix import example_groups
from validation_report import make_tasks,status

def build():
    read=lambda n:json.loads((ROOT/n).read_text())
    catalog=read('upstream/catalog.json');scope=read('support/scope.json');names=read('support/tasks.json')
    tasks=make_tasks(scope,catalog,names,example_groups)
    assert len(tasks)==69 and tasks[0]['id']=='unit-tests'
    entries={x['id']:x for x in catalog['entries']}
    groups=[];selectors=[]
    for task in tasks:
        sources=sorted({entries[r]['source'] for c in task['cases'] for r in c['catalog_refs']})
        recorded=sorted({n for c in task['cases'] for n in c.get('test_nodes',[])})
        if task['id']=='unit-tests':
            category='MINIMAL_EXECUTOR_EXTENSION_PARTIAL_ONLY'
            requirements=['per-node source/ACL/numeric evidence','most other tests still require per-file review/models/capabilities']
            for source in sources:
                path=ROOT/'upstream/vllm'/source
                if path.suffix!='.py':continue
                tree=ast.parse(path.read_text())
                def walk(body,parents=()):
                    for x in body:
                        if isinstance(x,ast.ClassDef):walk(x.body,parents+(x.name,))
                        elif isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and x.name.startswith('test'):
                            selectors.append(dict(file=source,selector='::'.join((source,*parents,x.name)),
                                line=x.lineno,decorators=[ast.unparse(d) for d in x.decorator_list],
                                fixture_args=[a.arg for a in x.args.args if a.arg not in ('self','cls')],
                                exact_collected_node_id='UNKNOWN_UNTIL_REAL_COLLECTION',
                                status='NOT_RUN',classification='REQUIRES_SOURCE_REVIEW_NOT_AUTOMATIC_ACL_ELIGIBILITY'))
                walk(tree.body)
        else:
            # These are actual example workflows, not pytest groups. Be explicit
            # when the existing contract has no assigned test node.
            category='MODEL_OR_SPECIAL_CAPABILITY_REQUIRED'
            requirements=['representative model/server/workflow assets','explicit workflow-specific L1 contract']
            key=task['id']
            if any(s in key for s in ('parallel','distributed','disaggregated','scale_out','ray','elastic')):
                requirements+=['topology/communication/deployment review; WORLD not authorized by this batch']
            if any(s in key for s in ('deployment','sagemaker','opentelemetry','monitor')):
                requirements+=['external deployment/service; not an ACL tensor node']
            requirements+=['c596 model gate remains blocked; static grouping is not a claim of product support']
        groups.append(dict(id=task['id'],title=task['title'],official_sources=sources,
            official_pytest_selectors=recorded if task['id']=='unit-tests' else [],
            pytest_mapping='All official test files/definitions indexed separately' if task['id']=='unit-tests' else 'NO_PYTEST_MAPPING_IN_EXISTING_CONTRACT; use actual official example sources',
            existing_ascend_group_status=status(task['cases'],'ascend'),category=category,requirements=requirements,
            group_l1='NOT_ACCEPTED_AS_COMPLETE',case_ids=[c['id'] for c in task['cases']]))
    inputs={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
        ['support/tasks.json','support/scope.json','support/results.json','upstream/catalog.json','upstream/lock.json']}
    return dict(groups=groups,static_test_definitions=selectors,contract_sha256=inputs,
        group_counts=dict(total=69,unit_tests=1,example_workflows=68,complete_groups_ready_now=0,
            unit_group_partial_batch_eligible=1,model_or_special_capability_groups=68),
        exact_node_id_limit='AST definitions and decorator expressions are selectors, not expanded collected pytest IDs. No invented example-to-test equivalence.',
        formal_group_pass_limit='Existing renderer only produces partial for selected successful cases. It does not define a 69-group complete-PASS shortcut. Full group scope/required configurations and genuine evidence must be reviewed; no aggregate promotion here.',
        product_and_support_files_modified=False,device_calls=0)

if __name__=='__main__':
    out=Path(sys.argv[1]);out.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n')
