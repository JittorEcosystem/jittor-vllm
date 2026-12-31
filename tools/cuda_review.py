"""Render a separate CUDA candidate review without promoting published claims."""
from collections import Counter
import re


def validate(review, tasks, upstream):
    if (review['upstream_commit'] != upstream or review['candidate'] != 'RC1'
            or review['vllm'] != '0.29.0'):
        raise ValueError('wrong CUDA review baseline')
    entries = review['entries']
    used = set()
    if set(review['tasks']) - {t['id'] for t in tasks[1:]}:
        raise ValueError('unknown CUDA review task')
    units = review['unit_snapshot']
    if not 0 <= units['historical_cuda'] <= units['historical_all']:
        raise ValueError('inconsistent historical counts')
    hashes = [review['ledger_sha256'], review['manifest_sha256'], units['sha256']]
    development = review['development_scripts']
    hashes.append(development['snapshot_sha256'])
    legacy = {key for key, row in review['tasks'].items() if row.get('legacy_group')}
    if set(development['groups']) != legacy:
        raise ValueError('development coverage must include exactly the historical groups')
    sources = {}
    for scripts in development['groups'].values():
        if not scripts:
            raise ValueError('missing historical entry list')
        for path, proof in scripts.items():
            if (not re.fullmatch(r'examples/[a-zA-Z0-9_./-]+', path)
                    or '..' in path or '//' in path):
                raise ValueError('invalid upstream example path')
            if proof is None:
                continue
            if not isinstance(proof, dict) or set(proof) != {'source_sha256', 'review_sha256'}:
                raise ValueError('development entry requires source and review evidence')
            hashes.extend(proof.values())
            if sources.setdefault(path, proof['source_sha256']) != proof['source_sha256']:
                raise ValueError('shared script has conflicting sources')
    for note in review['notes']:
        if 'development_sha256' in note:
            hashes.append(note['development_sha256'])
        if set(note['tasks']) - review['tasks'].keys():
            raise ValueError('unknown CUDA note target')
    for row in review['tasks'].values():
        outstanding = row.get('outstanding')
        if bool(row.get('legacy_group') and not row.get('accepted')) != bool(outstanding):
            raise ValueError('outstanding historical scope must be explained')
        if outstanding and not all(outstanding.get(lang, '').strip() for lang in ('zh', 'en')):
            raise ValueError('missing translated review')
        if 'development_sha256' in row:
            hashes.append(row['development_sha256'])
        if row.get('failed_scope') and ('additional_review_sha256' not in row or 'accepted' in row):
            raise ValueError('inconsistent failure or missing review')
        for key in ('legacy_group', 'legacy_entry'):
            if key in row:
                if not row[key]:
                    raise ValueError('empty historical evidence')
                hashes.extend(row[key])
        if 'additional_review_sha256' in row:
            hashes.append(row['additional_review_sha256'])
        keys = row.get('entries', [])
        if len(keys) != len(set(keys)) or set(keys) - entries.keys():
            raise ValueError('invalid CUDA entry references')
        used.update(keys)
        if 'accepted' in row and row['accepted'] not in {entries[k]['kind'] for k in keys}:
            raise ValueError('group review requires corresponding entry evidence')
    if used != entries.keys():
        raise ValueError('orphan CUDA review')
    for key, entry in entries.items():
        hashes.extend([key, entry['review_sha256']])
        if entry['kind'] not in ('direct', 'inherited') or type(entry['eager']) is not bool:
            raise ValueError('invalid entry classification')
        for field in ('entry', 'model', 'dtype'):
            value = entry[field]
            if not re.fullmatch(r'[a-zA-Z0-9_. ()/+:-]+', value) or value.startswith('/') or '..' in value:
                raise ValueError('invalid public field')
    if any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h) for h in hashes):
        raise ValueError('invalid CUDA review digest')


def render(review, tasks, english):
    def tr(zh, en):
        return en if english else zh

    rows, entries = review['tasks'], review['entries']
    dev = review['development_scripts']['groups']
    coverage = {task: (sum(bool(v) for v in paths.values()), len(paths))
                for task, paths in dev.items()}
    complete = sum(done == total for done, total in coverage.values())
    checked = sum(done for done, _ in coverage.values())
    required = sum(total for _, total in coverage.values())
    unique = {name for paths in dev.values() for name, proof in paths.items() if proof}
    scripts = {name for paths in dev.values() for name in paths}
    units = review['unit_snapshot']
    groups = Counter(r.get('accepted', 'partial') for r in rows.values() if r.get('entries'))
    kinds = Counter(e['kind'] for e in entries.values())
    legacy = sum('legacy_group' in r for r in rows.values())
    full = groups['direct'] + groups['inherited']
    direct, inherited, partial = groups['direct'], groups['inherited'], groups['partial']
    lines = [
        '# ' + tr('CUDA 验收进度', 'CUDA review') + ' · RC1 · vLLM 0.29.0', '',
        '[中文](cuda-review.md) · [English](cuda-review.en.md) · ' +
        tr('[发布基线](support.md)', '[Published baseline](support.en.md)'), '',
        tr(f"截至 {review['as_of']}，**{full}/{len(tasks)} 项**在约定范围内通过，其中 {direct} 项直接实测、{inherited} 项经复核继承。另有 {partial} 项只完成了部分配置。",
           f"As of {review['as_of']}, **{full}/{len(tasks)} groups** met the agreed scope, including {direct} tested directly and {inherited} inherited after review. Another {partial} have partial coverage."), '',
        tr('RC1 使用独立的框架、适配器和 Core 构建。此页不改变 main 的安装版本或通过状态。历史列记录旧版已通过的范围。横线表示本次没有可引用的通过记录，可能尚未测试、待核或失败。',
           'RC1 used separate framework, adapter and Core builds. This review does not qualify the main installation. History covers earlier passes. A dash means no qualifying pass in this snapshot, including pending, untested and failed cases.'), '',
        tr(f"历史 {legacy} 项按原验收范围统计。入口按脚本和配置去重，实测 {kinds['direct']} 条、继承 {kinds['inherited']} 条。部分入口由多项共用。eager 表示显式关闭编译，不能据此推断默认编译、设备图或性能。",
           f"The historical {legacy} groups use their original scope. The review covers {kinds['direct']} direct and {kinds['inherited']} inherited entry configurations after deduplication. Some entries serve multiple groups. An eager run disables compilation and establishes no default graph or performance claim."), '',
        tr(f"**开发包历史入口覆盖**　同一个开发包已跑通 {checked}/{required} 个历史入口，覆盖 {complete}/{legacy} 组的全部历史脚本。共用脚本去重后为 {len(unique)}/{len(scripts)} 个。这里只统计已核对的功能范围，不计入 RC1，也不代表默认编译、全部模型或性能通过。",
           f"**Development coverage.** One build completed {checked}/{required} historical entries, covering all historical scripts in {complete}/{legacy} groups. Shared scripts count once in the {len(unique)}/{len(scripts)} distinct scripts. This measures reviewed functionality only. RC1, default compilation, broader model coverage and performance are evaluated separately."), '',
        tr('| 编号 | 官方任务 | 历史通过 | RC1 | RC1 已核配置数 | Dev 历史入口 |', '| No. | Official task | Historical passes | RC1 | RC1 configurations | Dev historical entries |'),
        '|---:|---|---|---|---:|---:|',
    ]
    labels = {'direct': tr('实测通过', 'Direct pass'), 'inherited': tr('继承通过', 'Inherited pass')}
    for i, task in enumerate(tasks, 1):
        title = task['title']['en' if english else 'zh']
        if i == 1:
            lines.append(f"| 1 | {title} | " + tr('部分节点', 'Selected nodes') + ' | ' +
                         tr('部分继承', 'Partial inheritance') + ' | — | — |')
            continue
        row = rows.get(task['id'], {})
        history = (tr('原范围通过', 'Original scope passed') if row.get('legacy_group') else
                   tr('部分入口', 'Selected entries') if row.get('legacy_entry') else '—')
        counts = coverage.get(task['id'])
        progress = f'{counts[0]}/{counts[1]}' if counts else '—'
        n = len(row.get('entries', []))
        state = labels.get(row.get('accepted'), tr('部分通过', 'Partial') if n else '—')
        if row.get('failed_scope'):
            state = (tr('部分通过，另有失败', 'Partial with failure') if n else tr('有失败记录', 'Failure recorded'))
        elif row.get('additional_review_sha256'):
            state += ' ' + tr('（见下）', '(see below)')
        lines.append(f"| {i} | [{title}]({task['url']}) | {history} | {state} | {n or '—'} | {progress} |")
    remaining = [(i, rows[t['id']]['outstanding']) for i, t in enumerate(tasks, 1)
                 if rows.get(t['id'], {}).get('outstanding')]
    lines += ['', '## ' + tr('历史通过但 RC1 尚未完整确认', 'Historical passes pending full RC1 review'),
              '', tr('| 编号 | 缺口与定向复验 |', '| No. | Gap and targeted checks |'), '|---:|---|']
    for i, note in remaining:
        lines.append(f"| {i} | {note['en' if english else 'zh']} |")
    lines += ['', '## ' + tr('范围与限制', 'Scope and limitations'), '',
        tr(f"- 单测按原始节点去重。历史多版本、多后端至少通过 {units['historical_all']:,} 个，其中 {units['historical_cuda']:,} 个有完整 CUDA 证据。RC1 已复核继承 {units['inherited']} 个节点，未将历史总数计入。",
           f"- Historical runs across builds and backends passed at least {units['historical_all']:,} unique unit nodes, including {units['historical_cuda']:,} with CUDA evidence. RC1 inherited {units['inherited']} reviewed nodes only."),
        *['- ' + note['en' if english else 'zh'] for note in review['notes']], '',
        '## ' + tr('已核入口', 'Reviewed entries'), '',
        tr('编号列列出共用同一配置的项目。下表记录配置声明，未记录的模式不推定为默认。摘要为复核文件 SHA-256 的前 12 位，完整摘要见[脱敏索引](../support/cuda-review.json)。',
           'Numbers identify groups sharing each configuration. Modes are declared settings. Missing settings do not imply defaults. The last column shows the first 12 characters of the review SHA-256. See the [redacted index](../support/cuda-review.json) for full digests.'), '',
        tr('| 编号 | 入口 | 模型 | 精度 | 模式 | 来源 | 摘要 |','| No. | Entry | Model | Precision | Mode | Origin | Digest |'),
        '|---|---|---|---|---|---|---|']
    seen = set()
    for task in tasks:
        for key in rows.get(task['id'], {}).get('entries', []):
            if key in seen:
                continue
            seen.add(key)
            e = entries[key]
            owners = ', '.join(str(i) for i, t in enumerate(tasks, 1)
                               if key in rows.get(t['id'], {}).get('entries', []))
            mode = 'eager' if e['eager'] else '—'
            name = e['entry'].split('/')[-1]
            if name == 'README.md':
                name = '/'.join(e['entry'].split('/')[-2:])
            lines.append(f"| {owners} | `{name}` | {e['model']} | {e['dtype']} | {mode} | "
                         f"{labels[e['kind']]} | `{e['review_sha256'][:12]}` |")
    return '\n'.join(lines) + '\n'
