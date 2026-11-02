#!/usr/bin/env python3
"""Refresh discoverable feature candidates without overwriting manual evidence."""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


MODEL_GROUPS = {
    '_TEXT_GENERATION_MODELS': ('文本生成架构', 'Text generation architectures'),
    '_MULTIMODAL_MODELS': ('多模态架构', 'Multimodal architectures'),
    '_SPECULATIVE_DECODING_MODELS': ('推测解码架构', 'Speculative decoding architectures'),
    '_EMBEDDING_MODELS': ('Embedding 架构', 'Embedding architectures'),
    '_LATE_INTERACTION_MODELS': ('Late-interaction 架构', 'Late-interaction architectures'),
    '_SEQUENCE_CLASSIFICATION_MODELS': ('序列分类架构', 'Sequence classification architectures'),
    '_TOKEN_CLASSIFICATION_MODELS': ('Token 分类架构', 'Token classification architectures'),
    '_REWARD_MODELS': ('奖励模型架构', 'Reward model architectures'),
    '_TRANSFORMERS_SUPPORTED_MODELS': ('Transformers 接入声明', 'Transformers integration declarations'),
    '_TRANSFORMERS_BACKEND_MODELS': ('Transformers 后端声明', 'Transformers backend declarations'),
    '_OOT_SUPPORTED_MODELS': ('外部插件架构声明', 'Out-of-tree plugin declarations'),
}


def discover_areas(catalog):
    """Group original public task examples and interface tests, not kernel tests."""
    groups = {}
    for entry in catalog['entries']:
        source = entry.get('source', '')
        parts = source.split('/')
        if entry['kind'] == 'example' and source.startswith('examples/basic/'):
            key = 'example:' + '/'.join(parts[2:])
            title = '/'.join(parts[2:]).rsplit('.', 1)[0].replace('_', ' ')
        elif entry['kind'] == 'example' and source.startswith('examples/features/'):
            key = 'example-feature:' + parts[2]
            title = parts[2].rsplit('.', 1)[0].replace('_', ' ')
        elif entry['kind'] == 'test_file' and source.startswith('tests/entrypoints/') and len(parts) > 3:
            area = '/'.join(parts[2:-1][:2])
            key = 'interface:' + area
            title = area.replace('_', ' ')
        else:
            continue
        group = groups.setdefault(key, dict(id='official-area:'+key, title=title, catalog_refs=[]))
        group['catalog_refs'].append(entry['id'])
    return [dict(item, catalog_refs=sorted(item['catalog_refs'])) for _,item in sorted(groups.items())]


def refresh(scope, catalog, template):
    result = copy.deepcopy(scope)
    covered = {ref for case in result['cases'] for ref in case['catalog_refs']}
    known = {case['id'] for case in result['cases']}
    for entry in catalog['entries']:
        if entry['kind'] not in ('feature_document', 'model_declaration') or entry['id'] in covered:
            continue
        if entry.get('group') == '_PREVIOUSLY_SUPPORTED_MODELS':
            continue
        case = copy.deepcopy(template)
        case.update(id=entry['id'], title=entry['source'],
                    catalog_refs=[entry['id']], upstream_commit=catalog['upstream_commit'])
        if entry['kind'] == 'model_declaration':
            case.update(title=entry['name'], models=[entry['name']], discovery_group=entry['group'])
        if case['id'] in known:
            raise ValueError('generated ID collides with manually maintained case')
        result['cases'].append(case)
        known.add(case['id'])
    for area in discover_areas(catalog):
        if area['id'] in known:
            existing = next(c for c in result['cases'] if c['id'] == area['id'])
            if existing['catalog_refs'] != area['catalog_refs']:
                raise ValueError('generated area collides or changed sources; review evidence explicitly')
            continue
        if set(area['catalog_refs']) & covered:
            continue
        case = copy.deepcopy(template)
        case.update(area, upstream_commit=catalog['upstream_commit'], discovery_group='task-interfaces')
        result['cases'].append(case)
        known.add(case['id'])
    return result


def render(scope, catalog, english):
    entries = {e['id']: e for e in catalog['entries']}
    for case in scope['cases']:
        for ref in case['catalog_refs']:
            if ref not in entries:
                raise ValueError('stale catalog reference: ' + ref)
    lines = ['# ' + ('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '',
             ('Support is scoped by feature, chip, model, precision and version. A CUDA pass never grants ROCm or Ascend support.' if english else
              '支持范围按功能、芯片、模型、精度与版本共同限定。CUDA 通过不代表 ROCm 或 Ascend 通过。'), '',
             ('Accepted cells apply only to the hardware named in that cell, never an entire vendor family. Host contracts do not establish CPU model inference.' if english else
              '通过单元格只适用于其中列出的具体硬件，不代表整个厂商的芯片系列。host 契约通过不代表 CPU 模型推理已支持。'), '',
             ('Passed = only listed assertions on recorded hardware; partial = stated subset; unverified = no acceptance evidence; unsupported = confirmed missing capability. No whole-library percentage is inferred.' if english else
              '通过＝记录硬件上列出的断言通过；部分＝仅指定子集通过；未验证＝没有验收证据；未支持＝已确认缺少能力。不据此计算整库支持率。'), '',
             ('See [testing](testing.en.md) for current cases, versions and limitations. Use separate scenarios for model inference, multi-GPU and performance.' if english else
              '当前用例、版本与限制见[测试说明](testing.md)。模型推理、多卡和性能应各自建立验收场景。'), '',
             '## ' + ('Accepted scenarios' if english else '已验收场景'), '']
    labels = {'supported':'通过', 'partial':'部分', 'unverified':'未验证', 'unsupported':'未支持', 'blocked':'阻塞', 'not_applicable':'不适用'}
    def table(cases):
        lines.extend(['| '+('Scenario' if english else '场景')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|---|'])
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
            if case.get('limitations'):
                title += '<br>'+('Limits: ' if english else '限制：')+'; '.join(case['limitations']).replace('|','/').replace('\n',' ')
            cells = []
            for backend in ('cpu', 'cuda', 'rocm', 'ascend'):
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
                  ('Discovered from upstream docs, examples, interface tests and model registries; discovery does not imply implementation. Entries can overlap.' if english else '从官方文档、示例、接口测试和模型注册表发现的候选能力，不表示已经实现；不同条目可能重叠。'), ''])
    pending = [c for c in scope['cases'] if c not in accepted]
    models = [c for c in pending if any(entries[r]['kind'] == 'model_declaration' for r in c['catalog_refs'])]
    tasks = [c for c in pending if c.get('discovery_group') == 'task-interfaces']
    features = [c for c in pending if c not in models and c not in tasks]
    lines.extend(['### '+('Task examples and serving interfaces' if english else '任务示例与服务接口'), '',
                  ('These rows identify official examples and interface test areas. They are not whole-service acceptance; protocol variants and worker/device execution need separate cases.' if english else '这些行标记官方任务示例与接口测试区域，不是整个服务的验收结论；协议变体及 worker/设备执行需单独验收。'), ''])
    table(tasks)
    lines.extend(['', '### '+('Features, quantization and decoding' if english else '功能、量化与解码'), ''])
    table(features)
    historical = sum(e['kind'] == 'model_declaration' and e.get('group') == '_PREVIOUSLY_SUPPORTED_MODELS' for e in catalog['entries'])
    lines.extend(['', '### '+('Model architecture declarations' if english else '模型架构声明'), '',
                  (f'Static registry declarations are shown by group below. {historical} previously-supported declarations are excluded from current candidate rows. Names may overlap across groups; neither declaration counts nor test-file counts are a support rate.' if english else f'下列按组展示静态注册声明；另有 {historical} 条历史曾支持声明，不列作当前候选。跨组可能重名，声明数量和测试文件数都不是支持率。'), '',
                  ('An architecture declaration is not acceptance of any checkpoint, precision, quantization or hardware combination. External-plugin declarations also require the relevant plugin. Expand a group to inspect each pending row and its pinned source.' if english else '架构注册不代表任何具体 checkpoint、精度、量化或芯片组合已通过；外部插件声明还需要相应插件。展开分组可查看逐项状态和固定源码。'), ''])
    groups = sorted({entries[r].get('group','') for c in models for r in c['catalog_refs'] if entries[r]['kind'] == 'model_declaration'})
    for group in groups:
        rows = [c for c in models if any(entries[r].get('group') == group for r in c['catalog_refs'])]
        title = MODEL_GROUPS.get(group, (group, group))[int(english)]
        lines.extend(['<details>', '<summary>'+title+' ('+str(len(rows))+')</summary>', ''])
        table(rows)
        lines.extend(['', '</details>', ''])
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
        raise ValueError('new upstream capabilities need review rows; run --update')
    from upstream_inventory import check
    check()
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
