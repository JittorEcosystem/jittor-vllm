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
            or parsed_version < Version('2.0.1')):
        raise ValueError('framework source version must be a stable release >= 2.0.1')
    prerequisites = matrix.get('framework_prerequisites')
    if prerequisites is not None and (
            prerequisites.get('source_commit') != commit
            or prerequisites.get('core_version') != version
            or prerequisites.get('frontend_version') != version):
        raise ValueError('framework prerequisite commit/version differs from source pin')
    archive = 'https://codeload.github.com/Jittor/jittor/tar.gz/' + commit
    expected = {'jittor': archive, 'jittor-torch': archive + '#subdirectory=compat'}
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
    evidence = {item['id'] for item in matrix['historical_evidence']}
    if len(evidence) != len(matrix['historical_evidence']):
        raise ValueError('duplicate evidence IDs')
    registered = set(config['entry-points']['jittor.module_patches'])
    referenced = {item['entry_point'] for item in matrix['adapters']}
    if registered != referenced:
        raise ValueError('entry-point matrix differs from package registration')
    for item in matrix['adapters']:
        if not set(item['evidence_ids']).issubset(evidence):
            raise ValueError('missing evidence for ' + item['id'])
        for module in item['modules']:
            if not (root / module).exists():
                raise ValueError('missing adapter source: ' + module)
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
    provenance = json.loads((root / 'provenance/extraction.json').read_text())
    if matrix['extraction']['commit'] != provenance['source_commit'] or not re.fullmatch(r'[0-9a-f]{40}', provenance['source_commit']):
        raise ValueError('source baseline mismatch')
    return len(matrix['adapters']), count


def validate_profiles(root=ROOT, matrix=None):
    if matrix is None:
        matrix = json.loads((root / 'compatibility.json').read_text())
    evidence = {item['id']: item for item in matrix['historical_evidence']}
    adapters = {item['id']: item for item in matrix['adapters']}
    profiles = {}
    ids = set()
    for path in sorted((root / 'profiles').rglob('*.json')):
        profile = json.loads(path.read_text())
        if profile.get('schema_version') != 1 or profile.get('id') in ids:
            raise ValueError('invalid or duplicate profile: ' + str(path))
        ids.add(profile['id'])
        if profile.get('purpose') == 'runtime_recipe':
            adapter = adapters.get(profile.get('adapter_id'))
            if adapter is None or profile.get('library') != adapter['library']:
                raise ValueError('runtime recipe references an unknown integration')
            record_path = (root / profile['validation_record']).resolve()
            if root.resolve() not in record_path.parents:
                raise ValueError('validation record must stay inside the repository')
            recorded = json.loads(record_path.read_text())
            matches = [run for run in recorded['runs'] if run['id'] == profile['validation_id']]
            if len(matches) != 1 or matches[0]['status'] != 'verified':
                raise ValueError('runtime recipe has no matching recorded validation')
            for field in ('upstream', 'model', 'execution', 'framework'):
                if profile[field] != matches[0][field]:
                    raise ValueError('runtime recipe expands or changes recorded ' + field)
            if not matches[0]['evidence'] or any(
                    not re.fullmatch(r'[0-9a-f]{64}', item['sha256'])
                    for item in matches[0]['evidence']):
                raise ValueError('runtime validation lacks artifact identities')
            profiles[path.resolve()] = profile
            continue
        record = evidence.get(profile.get('evidence_id'))
        adapter = adapters.get(profile.get('adapter_id'))
        if record is None or adapter is None:
            raise ValueError('unknown evidence or adapter in profile: ' + str(path))
        if profile['evidence_id'] not in adapter['evidence_ids'] or not (
                profile.get('library') == adapter['library'] == record['library']):
            raise ValueError('profile refers to another integration')
        upstream = profile.get('upstream', {})
        if (upstream.get('version'), upstream.get('commit')) != (
                record['upstream_version'], record['upstream_commit']):
            raise ValueError('profile version/commit drift')
        if profile.get('purpose') != 'historical_component_evidence_reference':
            raise ValueError('only historical component references are implemented')
        if any(profile.get(key) is not False for key in (
                'ready_to_run', 'engine_accepted', 'serving_accepted')):
            raise ValueError('historical components cannot grant engine/serving acceptance')
        if profile.get('dependency_lock') is not None:
            raise ValueError('historical reference has no verified installation lock')
        if set(profile.get('devices_in_historical_evidence', [])) != set(record['devices']):
            raise ValueError('profile device scope differs from its evidence')
        profiles[path.resolve()] = profile
    return profiles


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, help='Inspect an indexed scenario profile')
    options = parser.parse_args()
    adapters, contracts = validate()
    profiles = validate_profiles()
    print('compatibility: %d scopes and %d source contracts match package metadata and code' % (adapters, contracts))
    print('profiles: %d source/evidence references checked' % len(profiles))
    if options.profile is not None:
        profile = profiles.get(options.profile.resolve())
        if profile is None:
            parser.error('profile must be an indexed file under profiles/')
        print(json.dumps(profile, ensure_ascii=False, indent=2))
