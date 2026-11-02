#!/usr/bin/env python3
"""Refresh discoverable feature candidates without overwriting manual evidence."""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def refresh(scope, catalog, template):
    result = copy.deepcopy(scope)
    covered = {ref for case in result['cases'] for ref in case['catalog_refs']}
    known = {case['id'] for case in result['cases']}
    for entry in catalog['entries']:
        if entry['kind'] != 'feature_document' or entry['id'] in covered:
            continue
        case = copy.deepcopy(template)
        case.update(id=entry['id'], title=entry['source'],
                    catalog_refs=[entry['id']], upstream_commit=catalog['upstream_commit'])
        if case['id'] in known:
            raise ValueError('generated ID collides with manually maintained case')
        result['cases'].append(case)
        known.add(case['id'])
    return result


def render(scope, catalog, english):
    entries = {e['id']: e for e in catalog['entries']}
    suffix = '.en' if english else ''
    lines = ['# ' + ('Feature support matrix' if english else '功能支持范围表'), '',
             '[中文](support-matrix.md) · [English](support-matrix.en.md)', '',
             ('Generated from support/scope.json; edit that file, then run `python tools/support_matrix.py --update`.' if english else
              '由 support/scope.json 生成；修改该文件后运行 `python tools/support_matrix.py --update` 更新本表。'), '',
             ('Rows are review scenarios, not a support percentage. Documents overlap; a model, device or precision needs separate scoped evidence. All unlisted capabilities remain unverified.' if english else
              '每行是待评审场景，不是支持率分母。文档之间有重叠；模型、设备、精度需要分别限定证据，所有未列出的能力仍是未验证。'), '',
             ('Existing bounded runtime results are retained in the [validation record](validation.en.md); this new review table does not expand or invalidate them.' if english else
              '已有有限运行结果保留在[验证记录](validation.md)中；本表是新的评审目录，不扩大也不撤销既有结论。'), '',
             '[Policy / 维护规则](support-scope'+suffix+'.md) · [Template / 模板](../support/case.template.json)', '',
             '| Scenario / 场景 | Status / 状态 | Upstream / 官方来源 | Evidence / 证据 |',
             '|---|---|---|---|']
    labels = {'unverified':'未验证', 'supported':'限定范围通过', 'partial':'部分通过',
              'unsupported':'未支持', 'blocked':'环境阻塞', 'not_applicable':'不适用'}
    def escape(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    for case in scope['cases']:
        links = []
        for ref in case['catalog_refs']:
            if ref not in entries:
                raise ValueError('stale catalog reference: ' + ref)
            e = entries[ref]
            links.append('[' + escape(Path(e['source']).name) + '](' + e['url'] + ')')
        status = case['status'] if english else labels[case['status']]
        lines.append('| ' + escape(case['title']) + ' | ' + status + ' | ' + '<br>'.join(links) +
                     ' | ' + escape(json.dumps(case['evidence'], ensure_ascii=False) if case['evidence'] else '—') + ' |')
    return '\n'.join(lines) + '\n'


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
        raise ValueError('new upstream feature documents need review rows; run --update')
    for english in (False, True):
        path = ROOT / ('docs/support-matrix' + ('.en' if english else '') + '.md')
        content = render(updated, catalog, english)
        if args.update:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError('support matrix is stale; run --update')
    print('support matrix: %d review scenarios; no new execution evidence' % len(updated['cases']))


if __name__ == '__main__':
    main()
