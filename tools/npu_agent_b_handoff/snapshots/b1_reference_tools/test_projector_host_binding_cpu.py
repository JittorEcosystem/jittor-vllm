"""P5-only host supervisor binding and stale-grant rejection contracts."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

host = load('p5_projector_host', TOOLS / 'projector_host.py')
packet = load('p5_projector_packet', TOOLS / 'projector_packet.py')
config = json.loads((ROOT / 'RUN_CONFIG.json').read_text())
request = json.loads((ROOT / 'PERMISSION_REQUEST.json').read_text())
manifest = packet.sha(ROOT / 'RUN_MANIFEST.json')
request_sha = packet.sha(ROOT / 'PERMISSION_REQUEST.json')

# Exact P5 binding is physical1 / PCI C2 / mask1 / three original suffix selectors.
assert host.validate_controller_command(config, request, ROOT) == config['device_command']
assert config['physical_devices'] == [1]
assert config['expected_pci_bus'] == '0000:C2:00.0'
assert config['environment']['ASCEND_RT_VISIBLE_DEVICES'] == '1'

# Refuse wrong physical card, PCI identity, visibility mask, stale manifest, or four selectors.
for mutate in (
    lambda c, r: c.update(physical_devices=[4]),
    lambda c, r: r.update(pci_bus='0000:01:00.0'),
    lambda c, r: c['environment'].update(ASCEND_RT_VISIBLE_DEVICES='4'),
    lambda c, r: r.update(manifest_sha256='0' * 64),
    lambda c, r: r.update(official_nodes=r['official_nodes'] + [r['official_nodes'][-1]]),
):
    c, r = json.loads(json.dumps(config)), json.loads(json.dumps(request))
    mutate(c, r)
    try:
        host.validate_controller_command(c, r, ROOT)
    except (AssertionError, KeyError):
        pass
    else:
        raise AssertionError('mutated Host controller binding was accepted')

def exact_grant():
    return dict(
        execution_authorized=True, once=True, run_id=config['run_id'],
        manifest_sha256=manifest, permission_request_sha256=request_sha,
        physical_devices=[1], agent_a_release_ack=True,
        shared_hccl_conflict_cleared=True, core_load_attempts=3,
        core_build_attempts=0, batch_worker_attempts=3,
        official_nodes=config['official_nodes'], official_test_max_calls_per_node=1,
        batch_device_timeout_seconds=config['batch_device_timeout_seconds'],
        count_worker_attempts=0, sampler_worker_attempts=0,
        pooler_worker_attempts=3, models=0, attention=0, hccl_world=0,
        retries=0, stop_policy='CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT',
        continue_on_isolated_node_failure=True,
        management_queries_max=config['management_queries_max'])

# Grant contract remains strict for old M/R, wrong card and four-node scope.
grant = exact_grant()
packet.validate_grant(config, manifest, grant)
for key, value in (
    ('manifest_sha256', '1' * 64),
    ('permission_request_sha256', '2' * 64),
    ('physical_devices', [4]),
    ('official_nodes', config['official_nodes'] + [config['official_nodes'][-1]]),
):
    bad = dict(grant)
    bad[key] = value
    try:
        packet.validate_grant(config, manifest, bad)
    except AssertionError:
        pass
    else:
        raise AssertionError('mutated grant field accepted: ' + key)

assert not any(name in sys.modules for name in ('jittor', 'torch', 'vllm', 'jittor_core', 'torch_npu'))
print(json.dumps(dict(status='PASS_P5_HOST_BINDING_AND_STALE_GRANT_NEGATIVES', positive=1,
    rejected_wrong_card=1, rejected_wrong_pci=1, rejected_mask=1, rejected_old_manifest=1,
    rejected_old_request=1, rejected_four_nodes=1, framework_modules=[], device_calls=0,
    core_loads=0, locks_acquired=0)))
