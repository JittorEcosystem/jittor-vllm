#!/usr/bin/env python3
"""Refresh discoverable feature candidates without overwriting manual evidence."""
import argparse
import copy
import json
from pathlib import Path
import validation_report

ROOT = Path(__file__).resolve().parents[1]


def support_target(entry):
    return entry['kind'] == 'test_file' or (
        entry['kind'] == 'example' and entry.get('runnable') is True)


def refresh(scope, catalog, template):
    """Add concrete tests/examples; never delete or broaden existing evidence."""
    result = copy.deepcopy(scope)
    covered = {ref for case in result['cases'] for ref in case['catalog_refs']}
    known = {case['id'] for case in result['cases']}
    for entry in catalog['entries']:
        if not support_target(entry) or entry['id'] in covered:
            continue
        if entry['id'] in known:
            raise ValueError('generated ID collides with manually maintained case')
        case = copy.deepcopy(template)
        case.update(id=entry['id'], title=entry['source'],
                    catalog_refs=[entry['id']], upstream_commit=catalog['upstream_commit'])
        if entry['kind'] == 'test_file':
            case['test_nodes'] = [entry['source']]
        else:
            case['official_examples'] = [entry['source']]
        result['cases'].append(case)
        known.add(case['id'])
    return result



def summarize_tests(cases, backend):
    return validation_report.status(cases, backend)


def example_groups(cases, entries):
    """Group by task directory, below broad upstream navigation categories."""
    categories = {'applications', 'basic', 'disaggregated', 'features',
                  'observability', 'pooling', 'speech_to_text', 'generate', 'ray_serving'}
    groups = {}
    for case in cases:
        source = entries[case['catalog_refs'][0]]['source']
        parts = source.split('/')
        if parts[1] in categories and (len(parts) > 3 or parts[1] == 'features'):
            target = '/'.join(parts[:3])
        else:
            target = '/'.join(parts[:2])
        group = groups.setdefault(target, [])
        group.append(case)
    return sorted(groups.items())


def render(scope, catalog, english):
    entries = {e['id']: e for e in catalog['entries']}
    for case in scope['cases']:
        for ref in case['catalog_refs']:
            if ref not in entries:
                raise ValueError('stale catalog reference: ' + ref)
    lines = ['# ' + ('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '']

    labels = {'supported':'通过', 'partial':'部分', 'unverified':'未验证', 'unsupported':'未支持', 'blocked':'阻塞', 'not_applicable':'不适用'}
    test_cases = [c for c in scope['cases'] if c['catalog_refs']
                  and all(entries[r]['kind'] == 'test_file' for r in c['catalog_refs'])]
    examples = [c for c in scope['cases'] if c['catalog_refs']
                and all(entries[r]['kind'] == 'example' and support_target(entries[r])
                        for r in c['catalog_refs'])]
    lines.extend([
        ('Partially verified covers only recorded configurations; unverified means no sufficient evidence. Click a chip status for details. Select representative examples; running every script is not required.' if english else
         '部分验证仅覆盖已记录配置；未验证表示暂无充分证据。点击芯片状态查看详情。示例选取代表配置验证，不要求跑完所有脚本。'), '',
        ('[Validation records](validation.en.md) · [Acceptance criteria and reproduction](testing.en.md#acceptance-criteria)' if english else
         '[验证记录](validation.md) · [验收标准与复现方法](testing.md#acceptance-criteria)'), '',
        '| '+('Item' if english else '项目')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |',
        '|---|---|---|---|---|'])
    names = json.loads((ROOT / 'support/tasks.json').read_text()) if examples else {}
    tasks = validation_report.make_tasks(scope, catalog, names, example_groups)
    for task in tasks:
        if task['id'] == 'unit-tests':
            title = '[Unit tests](testing.en.md)' if english else '[单测](testing.md)'
        else:
            title = '[' + task['title']['en' if english else 'zh'] + '](' + task['url'] + ')'
        cells = [validation_report.cell(task, device, english) for device in validation_report.DEVICES]
        lines.append('| ' + title + ' | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines).rstrip() + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', action='store_true')
    args = parser.parse_args()
    scope_path = ROOT / 'support/scope.json'
    scope = json.loads(scope_path.read_text())
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
    template = json.loads((ROOT / 'support/case.template.json').read_text())
    updated = refresh(scope, catalog, template)
    if args.update:
        scope_path.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + '\n')
    elif updated != scope:
        raise ValueError('new upstream tests/examples need review rows; run --update')
    from upstream_inventory import check
    check()
    for english in (False, True):
        path = ROOT / ('docs/support' + ('.en' if english else '') + '.md')
        content = render(updated, catalog, english)
        if args.update:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError('support matrix is stale; run --update')
    tasks = validation_report.make_tasks(updated, catalog,
        json.loads((ROOT / 'support/tasks.json').read_text()), example_groups)
    results = json.loads((ROOT / 'support/results.json').read_text())
    for english in (False, True):
        path = ROOT / ('docs/validation' + ('.en' if english else '') + '.md')
        content = validation_report.render(tasks, results, english)
        if args.update:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError('validation document is stale; run --update')
    print('support matrix: %d review scenarios; no new execution evidence' % len(updated['cases']))


if __name__ == '__main__':
    main()
