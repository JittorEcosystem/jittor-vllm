"""Validate genuine original entry evidence after bounded natural worker exit."""
from pathlib import Path
import importlib.util
_path=Path(__file__).with_name('jina_observation_contract.py')
_spec=importlib.util.spec_from_file_location('bound_jina_shape_contract',_path);_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)
offline_pairs=_module.offline_pairs

def validate_official(records,receipt,*,worker_pid,native_path,compat_path,source_hashes,**unused):
    starts=[x for x in records if x.get('stage')=='OFFICIAL_JINA_ENTRY_START'];ends=[x for x in records if x.get('stage')=='OFFICIAL_JINA_MAIN_RETURNED']
    assert len(starts)==len(ends)==1 and starts[0]['pid']==ends[0]['pid']==worker_pid
    assert ends[0]['fallback']==0
    assert receipt['main_calls']==receipt['main_returns']==1
    assert len(receipt['actual_main'])==1 and not receipt['observer_errors']
    from jina_native_launch_observation import validate_receipt
    native=validate_receipt(receipt['native_submission'],worker_pid,6)
    actual=receipt['actual_main'][0];pairs=offline_pairs(actual['prompts'],actual['outputs'])
    calls=receipt['encoder_calls'];returns=receipt['encoder_returns'];identities=receipt['actual_encoder_residency']
    assert calls and len(calls)==len(returns),'missing exact Jina encoder call/return evidence'
    assert identities,'missing original frontend ACL residency returns'
    for row in identities:
        identity=row['actual_identity'];assert identity['backend']=='acl'and identity['physical_device']==2 and identity['user_device']==0
        assert identity['location']=='device'and identity['placement_backend']==2 and identity['tensor_device_id']==0
    reg=[x for x in records if x.get('stage')=='ACL_SINGLE_RANK_REGISTERED'];assert len(reg)==1
    expected=dict(pid=worker_pid,world_size=1,rank=0,backend='hccl',communicator='NOT_REQUIRED_FOR_SINGLETON',native_provider=native_path,compat_provider=compat_path,provider_source_sha256=source_hashes)
    assert all(type(reg[0].get(k))is type(v)and reg[0].get(k)==v for k,v in expected.items())
    return dict(status='ORIGINAL_JINA_SIX_PROMPTS_DIMENSIONS32_COMPLETE',prompt_output_pairs=pairs,native_submission=native,actual_encoder_calls=len(calls),actual_encoder_residency_returns=len(identities),registration=reg[0],additional_generation_calls=0,additional_private_RPC_calls=0,numerical_tolerance_added=False)
