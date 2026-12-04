#!/usr/bin/env python3
"""Keep the published compatibility matrix aligned with source guards; no JIT."""
import ast
import argparse
import json
from pathlib import Path
import re
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]


def constant(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'frozenset':
        if len(node.args) != 1 or node.keywords:
            raise ValueError('unsupported guard expression')
        return sorted(ast.literal_eval(node.args[0]))
    value = ast.literal_eval(node)
    return json.loads(json.dumps(value))


def validate_framework_source(matrix, project):
    """Require one public immutable archive for the core and its frontend.

    This validates declared installation provenance, not the contents of a
    remote archive or device support. Those still require installation/runtime
    acceptance from the selected commit.
    """
    source = matrix['framework_source']
    commit = source.get('commit')
    repository = source.get('repository')
    # This one unmerged capture candidate is published in its reviewed fork.
    # Other forks/commits cannot use the exception or imply upstream merge.
    capture_fork = (repository == 'https://github.com/chk0410/jittor'
                    and commit == 'aa9d4c42625d0186d1e4a1197219721b94703f35'
                    and source.get('upstream_repository') == 'https://github.com/Jittor/jittor'
                    and source.get('upstream_merged') is False)
    if repository != 'https://github.com/Jittor/jittor' and not capture_fork:
        raise ValueError('framework source must use official Jittor or the exact reviewed capture fork')
    if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('framework source commit must be a full immutable SHA')
    version = source.get('version')
    try:
        parsed_version = Version(version) if isinstance(version, str) else None
    except InvalidVersion:
        parsed_version = None
    if (parsed_version is None or str(parsed_version) != version
            or len(parsed_version.release) != 3 or parsed_version.is_prerelease
            or parsed_version.is_devrelease or parsed_version.is_postrelease
            or parsed_version.epoch != 0 or parsed_version.local is not None
            or parsed_version < Version('2.0.1')):
        raise ValueError('framework source version must be a stable release >= 2.0.1')
    prerequisites = matrix.get('framework_prerequisites')
    if prerequisites is not None and (
            prerequisites.get('source_commit') != commit
            or prerequisites.get('core_version') != version
            or prerequisites.get('frontend_version') != version):
        raise ValueError('framework prerequisite commit/version differs from source pin')
    archive = repository + '/archive/' + commit + '.tar.gz'
    expected = {'jittor': archive, 'jittor-compat': archive + '#subdirectory=compat'}
    dependencies = {}
    for value in project.get('dependencies', []):
        requirement = Requirement(value)
        name = canonicalize_name(requirement.name)
        if name not in expected:
            continue
        if name in dependencies:
            raise ValueError('duplicate framework dependency: ' + name)
        dependencies[name] = requirement
    for name, url in expected.items():
        requirement = dependencies.get(name)
        if requirement is None:
            raise ValueError('missing explicit framework dependency: ' + name)
        if (requirement.url != url or requirement.marker is not None
                or requirement.extras or requirement.specifier):
            raise ValueError('framework dependency must pin the canonical archive and subdirectory: ' + name)


def validate_version_pairs(root, guard):
    expected = [
        {"distribution": "0.29.0", "module": "0.29.0"},
        {"distribution": "0.29.0+cpu", "module": "0.29.0",
         "required_environment": {"JITTOR_VLLM_PLATFORM": "acl", "JT_BACKEND": "acl"},
         "admission_is_not_acl_acceptance": True},
        {"distribution": "0.29.0+cpu", "module": "0.29.0",
         "required_environment": {"JITTOR_VLLM_PLATFORM": "cpu", "JT_BACKEND": "cpu"},
         "required_actual_native_backend": "cpu", "admission_is_not_feature_acceptance": True},
    ]
    if (guard.get("mode") != "exact_distribution_module_pair"
            or guard.get("normalization") != "none"
            or guard.get("accepted_base_versions") != ["0.29.0"]
            or guard.get("accepted_distribution_module_pairs") != expected):
        raise ValueError("exact distribution/module/environment contract drift")
    namespace = {}
    source = root / "jittor_vllm/version_contract.py"
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    pair = namespace["supported_version_pair"]
    for dist in ("0.29.0", "0.29.0+cpu", "0.29.0+cuda", "0.29", "0.30.0", None):
        for module in ("0.29.0", "0.29.0+cpu", None):
            for acl in (True, False, 1, "acl"):
                wanted = module == "0.29.0" and (dist == "0.29.0" or dist == "0.29.0+cpu" and acl is True)
                if pair(dist, module, acl_mode=acl) is not wanted:
                    raise ValueError("version pair helper differs from declaration")
    for dist in ("0.29.0", "0.29.0+cpu", "0.29.0+cuda", "0.30.0", None):
        for module in ("0.29.0", "0.29.0+cpu", None):
            for acl in (True, False, 1, "acl"):
                for cpu in (True, False, 1, "cpu"):
                    wanted = module == "0.29.0" and (dist == "0.29.0" or
                        dist == "0.29.0+cpu" and (acl is True or cpu is True))
                    if pair(dist, module, acl_mode=acl, cpu_mode=cpu) is not wanted:
                        raise ValueError("CPU version admission differs from exact declaration")
    for env, wanted in (({}, False), ({"JT_BACKEND": "cpu"}, False),
                        ({"JITTOR_VLLM_PLATFORM": "cpu"}, False),
                        ({"JITTOR_VLLM_PLATFORM": "cpu", "JT_BACKEND": "acl"}, False),
                        ({"JITTOR_VLLM_PLATFORM": "cpu", "JT_BACKEND": "cpu"}, True)):
        if namespace["cpu_variant_selected"](env) is not wanted:
            raise ValueError("CPU import environment policy drift")
    for env, wanted in (({}, False), ({"JT_BACKEND": "acl"}, False),
                        ({"JITTOR_VLLM_PLATFORM": "acl"}, False),
                        ({"JITTOR_VLLM_PLATFORM": "acl", "JT_BACKEND": "acl"}, True)):
        if namespace["acl_variant_selected"](env) is not wanted:
            raise ValueError("version pair environment policy drift")


def validate(root=ROOT):
    matrix = json.loads((root / 'compatibility.json').read_text())
    config = tomllib.loads((root / 'pyproject.toml').read_text())['project']
    for field in ('name', 'version'):
        if matrix['package'][field] != config[field]:
            raise ValueError('package %s differs between matrix and pyproject' % field)
    for name, specifier in matrix['package']['requires'].items():
        if name + specifier not in config['dependencies']:
            raise ValueError('dependency drift: ' + name)
    if 'framework_source' in matrix:
        validate_framework_source(matrix, config)
    registered = set(config['entry-points']['jittor.module_patches'])
    referenced = {item['entry_point'] for item in matrix['adapters']}
    if registered != referenced:
        raise ValueError('entry-point matrix differs from package registration')
    for item in matrix['adapters']:
        for module in item['modules']:
            if not (root / module).exists():
                raise ValueError('missing adapter source: ' + module)
    validate_version_pairs(root, matrix["adapters"][0]["version_guard"])
    acl = matrix.get("acl_candidate", {})
    profile = acl.get("framework_profile", {})
    if (acl.get("api_device_type") != "cuda" or acl.get("physical_backend") != "acl"
            or profile.get("kind") != ("pinned_meta_backport" if matrix["framework_source"]["commit"] == "aa9d4c42625d0186d1e4a1197219721b94703f35" else "unmodified_official_pin")
            or profile.get("commit") != matrix["framework_source"]["commit"]
            or profile.get("source_override_allowed") is not False
            or profile.get("companion_required") is not False
            or profile.get("core_version") != matrix["framework_source"]["version"]
            or profile.get("compat_version") != matrix["framework_source"]["version"]
            or acl.get("models") != []):
        raise ValueError("ACL single-repository source/profile drift")
    count = 0
    for record in matrix['source_contracts']:
        path = root / record['module']
        tree = ast.parse(path.read_text(), filename=str(path))
        values = {}
        expected = dict(record["constants"])
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in record['constants']:
                        values[target.id] = constant(node.value)
                        if isinstance(node.value, ast.Call):
                            expected[target.id] = sorted(expected[target.id])
        if values != expected:
            raise ValueError('version/source guard drift: ' + record['module'])
        count += 1
    return len(matrix['adapters']), count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    adapters, contracts = validate()
    print('compatibility: %d integrations and %d source contracts checked' % (adapters, contracts))
