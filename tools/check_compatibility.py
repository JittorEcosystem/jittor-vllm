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
    if source.get('repository') != 'https://github.com/Jittor/jittor':
        raise ValueError('framework source must use the official Jittor repository')
    commit = source.get('commit')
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
            or parsed_version < Version('2.0.0')):
        raise ValueError('framework source version must be a stable release >= 2.0.0')
    prerequisites = matrix.get('framework_prerequisites')
    if prerequisites is not None and (
            prerequisites.get('source_commit') != commit
            or prerequisites.get('core_version') != version
            or prerequisites.get('frontend_version') != version):
        raise ValueError('framework prerequisite commit/version differs from source pin')
    runtime_contracts = [
        record.get('constants', {})
        for record in matrix.get('source_contracts', ())
        if record.get('module') == 'jittor_vllm/runtime.py'
    ]
    if parsed_version < Version('2.0.1') or runtime_contracts:
        if len(runtime_contracts) != 1:
            raise ValueError('framework source requires a single runtime.py source contract')
        constants = runtime_contracts[0]
        if constants.get('FRAMEWORK_VERSION') != version:
            raise ValueError('framework runtime contract version differs from source pin')
        if parsed_version < Version('2.0.1') or 'FRAMEWORK_COMMIT' in constants:
            if constants.get('FRAMEWORK_COMMIT') != commit:
                raise ValueError('framework runtime contract commit differs from source pin')
    archive = 'https://codeload.github.com/Jittor/jittor/tar.gz/' + commit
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
        cpu = item.get('version_guard', {}).get('private_cpu_wheel')
        if cpu is not None:
            cpu_contracts = [
                record.get('constants', {})
                for record in matrix.get('source_contracts', ())
                if record.get('module') == cpu.get('source_contract')
            ]
            if len(cpu_contracts) != 1:
                raise ValueError('private CPU wheel requires a single source contract')
            cpu_const = cpu_contracts[0]
            if (cpu_const.get('CPU_FRAMEWORK_COMMIT') != cpu.get('framework_commit')
                    or cpu_const.get('CPU_FRAMEWORK_VERSION') != cpu.get('framework_version')):
                raise ValueError('private CPU wheel framework contract differs from compatibility matrix')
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
