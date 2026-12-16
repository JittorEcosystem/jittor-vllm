"""Future HTTP receiver Host binding and bounded client budget; no Runtime imports."""
import copy
import hashlib
import math
import os
from pathlib import Path

HOOK_SHA256 = "01b8fe9fa66409570be7f2ecc1b93f1656a37618ce986d70baa52c74d6b22e78"
BOUNDED_1200_PROFILE = 'SUPPORT68_HTTP_WORKER1200_CLIENT600_SDK600_RESERVE90_V1'
SDK_LIFECYCLE_PROFILE = 'SUPPORT68_HTTP_WORKER2820_CLIENT2100_SDK600_RETRY2_RESERVE90_V1'

def bind_config(config, hook_path, *, client_cap_seconds, shutdown_reserve_seconds, time_profile='legacy720'):
    """Return a new future-packet config; never edit the frozen input or authorize it."""
    c = copy.deepcopy(config)
    assert c['workflow_kind'] == 'http'
    assert (c['worker_timeout_seconds'], c['controller_timeout_seconds'], c['device_phase_timeout_seconds']) == (720, 750, 900)
    assert time_profile in ('legacy720', BOUNDED_1200_PROFILE, SDK_LIFECYCLE_PROFILE), 'unreviewed HTTP time profile'
    if time_profile == BOUNDED_1200_PROFILE:
        assert client_cap_seconds == 600 and shutdown_reserve_seconds == 90
        c.update(worker_timeout_seconds=1200, controller_timeout_seconds=1230,
                 device_phase_timeout_seconds=1350, http_time_profile=BOUNDED_1200_PROFILE)
    if time_profile == SDK_LIFECYCLE_PROFILE:
        assert client_cap_seconds == 2100 and shutdown_reserve_seconds == 90
        c.update(worker_timeout_seconds=2820,controller_timeout_seconds=2940,
                 device_phase_timeout_seconds=3060,http_time_profile=SDK_LIFECYCLE_PROFILE,
                 http_sdk_default_max_retries=2,http_sdk_read_timeout_seconds=600)
        assert c['http_startup_timeout_seconds']==600
    hook = Path(hook_path).resolve(strict=True)
    assert hook.name == 'sitecustomize.py' and hook.parent.name == 'engine_subprocess_site'
    assert hashlib.sha256(hook.read_bytes()).hexdigest() == HOOK_SHA256
    assert (client_cap_seconds==2100 if time_profile==SDK_LIFECYCLE_PROFILE else 0<client_cap_seconds<=600) and 0 < shutdown_reserve_seconds < c['worker_timeout_seconds']
    parts = c['environment']['PYTHONPATH'].split(os.pathsep)
    assert parts[0] == c['installed_product_target']
    assert not any(Path(p).name == 'engine_subprocess_site' and p != str(hook.parent) for p in parts)
    if str(hook.parent) not in parts:
        parts.append(str(hook.parent))
    c['environment']['PYTHONPATH'] = os.pathsep.join(parts)
    c['http_receiver_hook'] = dict(path=str(hook), sha256=HOOK_SHA256, source='Strict registry/spawn observer with typed live-state snapshots; direct manifest pin required')
    lifecycle = c['http_process_contract']['lifecycle_sources']
    assert not any(Path(row['path']).name == 'sitecustomize.py' and row['path'] != str(hook) for row in lifecycle)
    if not any(row['path'] == str(hook) for row in lifecycle):
        lifecycle.append(dict(path=str(hook), sha256=HOOK_SHA256))
    assert next(row for row in lifecycle if row['path'] == str(hook))['sha256'] == HOOK_SHA256
    assert c['public_argv'] == ['serve'] + c['official_argv']
    argv = c['official_argv']
    assert '--shutdown-timeout' not in argv, 'future binding must not silently replace an existing shutdown setting'
    assert shutdown_reserve_seconds >= 60, 'preserve full official shutdown grace period'
    c['official_argv'] = argv + ['--shutdown-timeout', '60']
    c['public_argv'] = ['serve'] + c['official_argv']
    c['http_process_contract']['shutdown_timeout_seconds'] = 60
    c['environment']['PYTHONDONTWRITEBYTECODE'] = '1'
    if 'PYTHONDONTWRITEBYTECODE' not in c['shared_runtime_environment_keys']:
        c['shared_runtime_environment_keys'].append('PYTHONDONTWRITEBYTECODE')
    c['http_client_timeout_seconds'] = client_cap_seconds
    c['http_client_sdk_timeout_cap_seconds'] = 600
    c['http_shutdown_reserve_seconds'] = shutdown_reserve_seconds
    return c

def client_budget(config, api_start_ticks, *, clock_ticks, now_boot_seconds):
    """Bound original subprocess by actual API age, SDK cap, and fixed worker budget."""
    limits = tuple(config[k] for k in ('worker_timeout_seconds', 'controller_timeout_seconds', 'device_phase_timeout_seconds'))
    assert limits in ((720, 750, 900), (1200, 1230, 1350), (2820, 2940, 3060)), 'unreviewed HTTP time limits'
    cap = config['http_client_timeout_seconds']
    sdk = config['http_client_sdk_timeout_cap_seconds']
    reserve = config['http_shutdown_reserve_seconds']
    lifecycle=limits==(2820,2940,3060)
    if lifecycle:
        assert config['http_time_profile']==SDK_LIFECYCLE_PROFILE
        assert (cap,sdk,reserve)==(2100,600,90)
        assert config['http_sdk_default_max_retries']==2 and config['http_sdk_read_timeout_seconds']==600
        assert config['http_startup_timeout_seconds']==600
    elif limits == (1200, 1230, 1350):
        assert config.get('http_time_profile') == BOUNDED_1200_PROFILE, 'explicit frozen1200 profile required'
        assert (cap, sdk, reserve) == (600, 600, 90), 'exact frozen1200 client/SDK/shutdown profile required'
    else:
        assert config.get('http_time_profile') in (None, 'legacy720'), 'profile and time limits differ'
    worker_limit = limits[0]
    assert all(type(v) in (int, float) and math.isfinite(v) for v in (cap, sdk, reserve, clock_ticks, now_boot_seconds))
    assert type(api_start_ticks) is int and api_start_ticks >= 0
    assert (cap==2100 if lifecycle else 0<cap<=sdk) and sdk==600 and 0<reserve<worker_limit and clock_ticks>0
    elapsed = now_boot_seconds - api_start_ticks / clock_ticks
    assert elapsed >= 0, 'invalid actual API start clock'
    remaining = worker_limit - elapsed - reserve
    assert remaining > 0, 'worker budget exhausted before original client; no request allowed'
    timeout = min(cap, remaining) if lifecycle else min(cap, sdk, remaining)
    assert timeout > 0 and elapsed + timeout + reserve <= worker_limit + 0.000000001
    return dict(timeout_seconds=timeout, client_cap_seconds=cap, official_sdk_cap_seconds=sdk,
                api_start_ticks=api_start_ticks, clock_ticks=clock_ticks,
                now_boot_seconds=now_boot_seconds, api_elapsed_seconds=elapsed,
                worker_limit_seconds=worker_limit, shutdown_reserve_seconds=reserve,
                remaining_client_budget_seconds=remaining,
                clock_source='actual owned API /proc start_ticks and Linux CLOCK_BOOTTIME',
                original_request_modified=False,
                SDK_timeout_overridden=False,SDK_default_max_retries=2 if lifecycle else 'UNCHANGED_NOT_ASSERTED_BY_LEGACY_PROFILE',
                outer_timeout_scope='B subprocess total wall bound; SDK600 is unchanged per-phase read timeout, not a total SDK lifecycle maximum',
                controller_retries=0)

