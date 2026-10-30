#!/usr/bin/env python3
"""Keep the published compatibility matrix aligned with source guards; no JIT."""
import ast
import json
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def constant(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'frozenset':
        if len(node.args) != 1 or node.keywords:
            raise ValueError('unsupported guard expression')
        return sorted(ast.literal_eval(node.args[0]))
    value = ast.literal_eval(node)
    return json.loads(json.dumps(value))


def validate(root=ROOT):
    matrix = json.loads((root / 'compatibility.json').read_text())
    config = tomllib.loads((root / 'pyproject.toml').read_text())['project']
    for field in ('name', 'version'):
        if matrix['package'][field] != config[field]:
            raise ValueError('package %s differs between matrix and pyproject' % field)
    for name, specifier in matrix['package']['requires'].items():
        if name + specifier not in config['dependencies']:
            raise ValueError('dependency drift: ' + name)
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


if __name__ == '__main__':
    adapters, contracts = validate()
    print('compatibility: %d scopes and %d source contracts match package metadata and code' % (adapters, contracts))
