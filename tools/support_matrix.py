#!/usr/bin/env python3
"""Refresh discoverable feature candidates without overwriting manual evidence."""
import argparse
import copy
import json
from pathlib import Path
import validation_report
import cuda_review

ROOT = Path(__file__).resolve().parents[1]

# Public deployment matrix; validation_report.DEVICES retains all evidence backends.
SUPPORT_DEVICES = ('cuda', 'rocm', 'ascend')


def support_target(entry):
    return entry['kind'] == 'test_file' or (
        entry['kind'] == 'example' and (entry.get('runnable') is True or entry.get('documented_workflow') is True))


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
    """Use reviewed semantic ownership, never an unchecked parent prefix."""
    from example_tasks import source_tasks
    owners = source_tasks()
    groups = {}
    for case in cases:
        sources = [entries[ref]['source'] for ref in case['catalog_refs']]
        unknown = set(sources) - set(owners)
        if unknown:
            raise ValueError('Unclassified official example: ' + ', '.join(sorted(unknown)))
        targets = {owners[source] for source in sources}
        if len(targets) != 1:
            raise ValueError('Example evidence spans independent tasks; review its scope')
        target = targets.pop()
        groups.setdefault(target, []).append(case)
    return sorted(groups.items())


def render(scope, catalog, english):
    entries = {e['id']: e for e in catalog['entries']}
    for case in scope['cases']:
        for ref in case['catalog_refs']:
            if ref not in entries:
                raise ValueError('stale catalog reference: ' + ref)
    lines = ['# ' + ('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '', validation_report.publication_note(english), '']

    labels = {'supported':'通过', 'partial':'部分', 'unverified':'未验证', 'unsupported':'未支持', 'blocked':'阻塞', 'not_applicable':'不适用'}
    test_cases = [c for c in scope['cases'] if c['catalog_refs']
                  and all(entries[r]['kind'] == 'test_file' for r in c['catalog_refs'])]
    examples = [c for c in scope['cases'] if c['catalog_refs']
                and all(entries[r]['kind'] == 'example' and support_target(entries[r])
                        for r in c['catalog_refs'])]
    lines.extend([
        ('Work from the top in recommended implementation priority; select a device status for configurations and results.' if english else
         '按建议实施优先级排序，优先完成上方任务；点击芯片状态查看配置与结果。'), '',
        ('[Validation records](validation.en.md) · [Acceptance criteria and reproduction](testing.en.md#acceptance-criteria)' if english else
         '[验证记录](validation.md) · [验收标准与复现方法](testing.md#acceptance-criteria)'), '',
        '| '+('Item' if english else '项目')+' | NVIDIA / CUDA | AMD / ROCm | Ascend |',
        '|---|---|---|---|'])
    names = json.loads((ROOT / 'support/tasks.json').read_text()) if examples else {}
    tasks = validation_report.make_tasks(scope, catalog, names, example_groups)
    for task in tasks:
        if task['id'] == 'unit-tests':
            title = '[Unit tests](testing.en.md)' if english else '[单测](testing.md)'
        else:
            title = '[' + task['title']['en' if english else 'zh'] + '](' + task['url'] + ')'
        cells = [validation_report.cell(task, device, english) for device in SUPPORT_DEVICES]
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
    if args.update and updated != scope:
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
    review = json.loads((ROOT / 'support/cuda-review.json').read_text())
    cuda_review.validate(review, tasks, catalog['upstream_commit'])
    for english in (False, True):
        path = ROOT / ('docs/cuda-review' + ('.en' if english else '') + '.md')
        content = cuda_review.render(review, tasks, english)
        if args.update:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError('CUDA review is stale; run --update')
    for english in (False, True):
        path = ROOT / ('docs/validation' + ('.en' if english else '') + '.md')
        content = validation_report.render(tasks, results, english)
        if args.update:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError('validation document is stale; run --update')
    print('support matrix: %d review scenarios' % len(updated['cases']))


if __name__ == '__main__':
    main()
