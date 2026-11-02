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
    lines = ['# ' + ('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '',
             ('Support is scoped by feature, chip, model, precision and version. A CUDA pass never grants ROCm, Ascend or Corex support.' if english else
              '支持范围按功能、芯片、模型、精度与版本共同限定。CUDA 通过不代表 ROCm、Ascend 或 Corex 通过。'), '',
             ('Accepted cells apply only to the hardware named in that cell, never an entire vendor family. Host contracts do not establish CPU model inference.' if english else
              '通过单元格只适用于其中列出的具体硬件，不代表整个厂商的芯片系列。host 契约通过不代表 CPU 模型推理已支持。'), '',
             ('Passed = only listed assertions on recorded hardware; partial = stated subset; unverified = no acceptance evidence; unsupported = confirmed missing capability. No whole-library percentage is inferred.' if english else
              '通过＝记录硬件上列出的断言通过；部分＝仅指定子集通过；未验证＝没有验收证据；未支持＝已确认缺少能力。不据此计算整库支持率。'), '',
             ('See [testing](testing.en.md) for current cases, versions and limitations. Use separate scenarios for model inference, multi-GPU and performance.' if english else
              '当前用例、版本与限制见[测试说明](testing.md)。模型推理、多卡和性能应各自建立验收场景。'), '',
             '## ' + ('Accepted scenarios' if english else '已验收场景'), '']
    labels = {'supported':'通过', 'partial':'部分', 'unverified':'未验证', 'unsupported':'未支持', 'blocked':'阻塞', 'not_applicable':'不适用'}
    def table(cases):
        lines.extend(['| '+('Scenario' if english else '场景')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | Corex |', '|---|---|---|---|---|---|'])
        for case in cases:
            refs = case['catalog_refs']
            for ref in refs:
                if ref not in entries:
                    raise ValueError('stale catalog reference: ' + ref)
            title = case['title']
            if title.startswith('docs/features/'):
                source = ROOT / 'upstream/vllm' / title
                title = next((line[2:].strip() for line in source.read_text().splitlines() if line.startswith('# ')), Path(title).stem)
            title = title.replace('|', '/').replace('\n', ' ')
            if refs:
                title = '[' + title + '](' + entries[refs[0]]['url'] + ')'
            cells = []
            for backend in ('cpu', 'cuda', 'rocm', 'ascend', 'corex'):
                status = case.get('backends', {}).get(backend, {}).get('status', 'unverified')
                label = status if english else labels[status]
                hardware = case.get('backends', {}).get(backend, {}).get('hardware', [])
                if status in ('supported', 'partial'):
                    label += '<br>' + ', '.join(hardware).replace('|', '/')
                cells.append(label)
            lines.append('| ' + title + ' | ' + ' | '.join(cells) + ' |')
    accepted = [c for c in scope['cases'] if any(v['status'] in ('supported', 'partial') for v in c.get('backends', {}).values())]
    table(accepted)
    lines.extend(['', '## ' + ('Capabilities pending acceptance' if english else '待验收功能'), '',
                  ('Discovered from upstream docs/examples; discovery does not imply implementation. Pages can overlap.' if english else '从官方文档和示例发现的候选能力，不表示已经实现；不同文档页可能重叠。'), ''])
    table([c for c in scope['cases'] if c not in accepted])
    lines.extend(['', '## '+('Updating support' if english else '如何更新'), '',
                 ('Edit support/scope.json using support/case.template.json, attach matching nodes and current results for each hardware backend, then run `python tools/support_matrix.py --update`. Existing evidence cannot be reused for another chip. Maintainers: [development guide](development.en.md).' if english else
                  '按 support/case.template.json 更新 support/scope.json，为每种硬件分别填写测试节点和当前结果，再运行 `python tools/support_matrix.py --update`。不能把已有证据复制为另一种芯片的支持声明。维护细则见[开发指南](development.md)。')])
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
        path = ROOT / ('docs/support' + ('.en' if english else '') + '.md')
        content = render(updated, catalog, english)
        if args.update:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError('support matrix is stale; run --update')
    print('support matrix: %d review scenarios; no new execution evidence' % len(updated['cases']))


if __name__ == '__main__':
    main()
