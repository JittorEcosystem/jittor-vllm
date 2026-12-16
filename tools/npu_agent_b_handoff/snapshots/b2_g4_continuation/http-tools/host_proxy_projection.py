"""Preserve declared external proxies and exact loopback transport bypass in memory."""
KEYS = ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy')
BYPASS_KEYS = ('NO_PROXY', 'no_proxy', 'no_grpc_proxy')
BYPASS_VALUE = 'localhost,127.0.0.1,::1'


def project(config, host_environment):
    policy = config['host_proxy_projection']
    assert policy['allowed_keys'] == list(KEYS)
    assert policy['required_nonempty_keys'] == list(KEYS)
    assert policy['persist_values'] is False
    assert policy['loopback_bypass'] == dict(keys=list(BYPASS_KEYS), value=BYPASS_VALUE)
    base = dict(config['environment'])
    assert not any(key in base for key in KEYS), 'proxy credentials must not be persisted in config'
    for key in BYPASS_KEYS:
        assert base.get(key) == BYPASS_VALUE, 'exact loopback bypass missing or widened: ' + key
    for key in KEYS:
        assert type(host_environment.get(key)) is str and host_environment[key], 'required Host proxy key missing: ' + key
        base[key] = host_environment[key]
    return base
