"""Only the new frozen subset guard; no framework/device imports."""
import copy
from remaining_packet_binding import validate_static

def run(config, source, manifest):
    validate_static(config, source, manifest)
    rejected=[]
    for name,nodes in [('empty',[]),('duplicate',[config['nodes'][0],config['nodes'][0]]),('foreign',[dict(config['nodes'][0],node='tests/not-approved.py::test_other')]),('already_passed',[dict(config['nodes'][0],node='tests/model_executor/layers/test_pooler_heads.py::TestEmbeddingPoolerHead::test_list_input_gets_stacked')])]:
        bad=copy.deepcopy(config);bad['nodes']=nodes
        try:validate_static(bad,source,manifest)
        except RuntimeError as error:rejected.append(dict(case=name,error=str(error)))
        else:raise AssertionError(name+' scope accepted')
    for name,update in [('wrong_order',dict(nodes=list(reversed(config['nodes'])))),('extra_core_load',dict(core_load_attempts=4)),('extra_time',dict(batch_device_timeout_seconds=901))]:
        bad=copy.deepcopy(config);bad.update(update)
        try:validate_static(bad,source,manifest)
        except RuntimeError as error:rejected.append(dict(case=name,error=str(error)))
        else:raise AssertionError(name+' scope accepted')
    return dict(correct_original_subset='PASS',negative_cases=rejected,device_calls=0,Core_loads=0)
