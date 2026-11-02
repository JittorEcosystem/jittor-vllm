"""Fixed-format validation ledger; all statuses come from existing evidence."""
import json
import re

DEVICES = ('cpu', 'cuda', 'rocm', 'ascend')
DEVICE_LABELS = ('CPU', 'NVIDIA / CUDA', 'AMD / ROCm', 'Ascend')


def anchor(task_id):
    return re.sub(r'[^a-z0-9]+', '-', task_id.lower()).strip('-')


def make_tasks(scope, catalog, names, group_examples):
    entries = {row['id']: row for row in catalog['entries']}
    tests, examples = [], []
    for case in scope['cases']:
        kinds = {entries[ref]['kind'] for ref in case['catalog_refs']}
        if kinds == {'test_file'}:
            tests.append(case)
        elif kinds == {'example'}:
            examples.append(case)
    grouped = group_examples(examples, entries)
    if set(names) != {target for target, _ in grouped}:
        raise ValueError('task names must exactly match example task directories')
    tasks = [dict(id='unit-tests', title={'zh': '单测', 'en': 'Unit tests'},
                  url=None, cases=tests)]
    for target, cases in grouped:
        title = names[target]
        if set(title) != {'zh', 'en'} or any(not isinstance(v, str) or not v.strip() or len(v) > 80
                or any(c in v for c in '\n|[]<>') for v in title.values()):
            raise ValueError('task titles require concise plain Chinese and English names')
        first = entries[cases[0]['catalog_refs'][0]]
        prefix, revision_path = first['url'].split('/blob/', 1)
        kind = 'blob' if target == first['source'] else 'tree'
        url = prefix + '/' + kind + '/' + revision_path.split('/', 1)[0] + '/' + target
        tasks.append(dict(id=target, title=title, url=url, cases=cases))
    anchors = [anchor(t['id']) for t in tasks]
    if len(set(anchors)) != len(anchors):
        raise ValueError('validation anchors collide')
    return tasks


def status(cases, device):
    states = {c.get('backends', {}).get(device, {}).get('status', 'unverified') for c in cases}
    if states & {'supported', 'partial'}:
        return 'partial'
    if len(states) == 1 and next(iter(states)) in {'blocked', 'unsupported', 'not_applicable'}:
        return next(iter(states))
    return 'unverified'


def selected(cases, device):
    return [c for c in cases if c.get('backends', {}).get(device, {}).get('status')
            in ('supported', 'partial')]


def registered(cases, device):
    """A plan or failed run is a record too, but never a passing claim."""
    return [c for c in cases if c.get('backends', {}).get(device, {}).get('status', 'unverified') != 'unverified'
            or c.get('backends', {}).get(device, {}).get('selection')
            or c.get('backends', {}).get(device, {}).get('run_id')]


def validate_records(tasks, results):
    for task in tasks:
        for device in DEVICES:
            for case in registered(task['cases'], device):
                claim = case['backends'][device]
                plan = claim.get('selection')
                if plan is not None:
                    fields = {'reason', 'target_level', 'command', 'reference_command'}
                    if not isinstance(plan, dict) or set(plan) != fields:
                        raise ValueError('selection requires reason, target_level and both commands')
                    if any(not isinstance(v, str) or not v.strip() or len(v) > 1024 for v in plan.values()):
                        raise ValueError('selection fields must be concise nonempty strings')
                    if plan['target_level'] not in {'Host', 'L1', 'L2', 'L3', 'L4'}:
                        raise ValueError('unknown target acceptance level')
                if task['id'] != 'unit-tests' and claim['status'] in ('supported', 'partial'):
                    if not plan or not case.get('models') or not all(case.get('parameters', {}).get(k) for k in ('dtype', 'input')):
                        raise ValueError('example pass requires representative selection, model, dtype and input')
                run_id = claim.get('run_id')
                if claim['status'] in ('supported', 'partial') and not run_id:
                    raise ValueError('passing validation claim requires execution evidence')
                if run_id:
                    run = results['runs'].get(run_id)
                    if not run or run.get('backend') != 'jittor' or run.get('hardware_backend') != device:
                        raise ValueError('validation record has missing or mismatched execution evidence')
                if claim['status'] == 'not_applicable' and not (case.get('limitations') or claim.get('scope')):
                    raise ValueError('not applicable requires an explanation')


def status_label(state, english):
    return ({'partial': 'Partially verified', 'unverified': 'Unverified',
             'blocked': 'Blocked', 'unsupported': 'Unsupported', 'not_applicable': 'Not applicable'} if english else
            {'partial': '部分验证', 'unverified': '未验证', 'blocked': '阻塞', 'unsupported': '未支持', 'not_applicable': '不适用'})[state]


def cell(task, device, english):
    suffix = '.en' if english else ''
    text = '[' + status_label(status(task['cases'], device), english) + '](validation' + suffix + '.md#' + anchor(task['id']) + ')'
    chosen = selected(task['cases'], device)
    if chosen:
        nodes = {node for case in chosen for node in case['test_nodes']}
        if task['id'] == 'unit-tests':
            text += '<br>' + (f'{len(nodes)} selected nodes' if english else f'{len(nodes)} 个选定节点')
        else:
            text += '<br>' + (f'{len(chosen)} selected configurations' if english else f'{len(chosen)} 个选定配置')
    return text


def inline(value, empty):
    if not value:
        return empty
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value.replace('|', '/').replace('\n', ' ').replace('<', '&lt;')


def render(tasks, results, english):
    validate_records(tasks, results)
    suffix = '.en' if english else ''
    lines = ['# ' + ('Validation records' if english else '验证记录'), '',
             '[中文](validation.md) · [English](validation.en.md)', '',
             ('Generated with the support matrix from the same records. Each task has one stable heading. Select runnable representative configurations; there is no requirement to run every script. Unselected configurations remain unverified.' if english else
              '与支持表从同一份记录生成，每个任务固定一个标题。选择可运行的代表配置验证，不要求跑完所有脚本；未选配置保持未验证。'), '',
             ('Selection, execution and acceptance rules: [testing](testing.en.md). Update instructions and required fields: [maintenance contract](../support/README.en.md#validation-template). Never edit generated statuses or add dated reports.' if english else
              '选择、执行和验收规则见[测试说明](testing.md)；字段与更新规则见[维护约定](../support/README.md#validation-template)。不手改生成状态，不另建日期报告。'), '',
             ('Existing passes are bounded official assertions, not automatically L2 numerical or full-model acceptance. CPU/CUDA records below retain their original scope; the CUDA run mixes CPU structures and CUDA operations and does not prove every node runs on CUDA.' if english else
              '已有通过记录仅覆盖官方断言，不自动等于 L2 数值对拍或完整模型验收。下列 CPU/CUDA 记录保留原范围；CUDA 运行混合 CPU 结构检查与 CUDA 运算，不证明每个节点均在 CUDA 上执行。'), '']
    for task in tasks:
        lines += ['<a id="' + anchor(task['id']) + '"></a>', '', '## ' + task['title']['en' if english else 'zh'], '']
        if task['url']:
            lines += ['[' + ('Official examples' if english else '官方示例') + '](' + task['url'] + ')', '']
        lines += ['| ' + ('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围') + ' |', '|---|---|---|---|---|']
        for device, label in zip(DEVICES, DEVICE_LABELS):
            chosen = registered(task['cases'], device)
            if not chosen:
                lines.append('| ' + label + ' | ' + ('No configuration recorded' if english else '尚未登记配置') + ' | ' + status_label(status(task['cases'], device), english) + ' | — | ' + ('Unverified' if english else '未验证') + ' |')
                continue
            nodes = {n for c in chosen for n in c['test_nodes']}
            hardware = sorted({h for c in chosen for h in c['backends'][device].get('hardware', [])})
            ids = sorted({c['backends'][device]['run_id'] for c in chosen if c['backends'][device].get('run_id')})
            if any(run_id not in results['runs'] for run_id in ids):
                raise ValueError('validation claim has no execution evidence')
            count = (f'{len(nodes)} nodes' if english else f'{len(nodes)} 个节点') if task['id'] == 'unit-tests' else (f'{len(chosen)} configurations' if english else f'{len(chosen)} 个配置')
            evidence = '[`' + '`, `'.join(ids) + '`](../support/results.json)' if ids else '—'
            lines.append('| ' + label + ' | ' + count + '; ' + ', '.join(hardware) + ' | ' + status_label(status(task['cases'], device), english) + ' | ' + evidence + ' | ' + ('Other nodes, models and devices' if english else '其他节点、模型及芯片') + ' |')
        chosen_ids = {c['id'] for d in DEVICES for c in registered(task['cases'], d)}
        chosen_cases = [c for c in task['cases'] if c['id'] in chosen_ids]
        if chosen_cases:
            if task['id'] == 'unit-tests':
                lines += ['', '| ' + ('Test scope | Selected nodes | Device record' if english else '测试场景 | 选定节点数 | 设备记录') + ' |', '|---|---|---|']
                for case in chosen_cases:
                    parts = case['title'].split(' / ')
                    title = parts[0] if english else parts[-1]
                    devices = [label for d, label in zip(DEVICES, DEVICE_LABELS)
                               if case in registered([case], d)]
                    lines.append('| ' + title + ' | ' + str(len(set(case['test_nodes']))) + ' | ' + ', '.join(devices) + ' |')
            else:
                lines += ['', ('Selected configurations:' if english else '已选配置：'), '',
                          '| ' + ('Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits' if english else '配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制') + ' |', '|---|---|---|---|---|']
                for case in chosen_cases:
                    missing = 'Not recorded' if english else '未记录'
                    config = {k: case[k] for k in ('models', 'parameters') if case.get(k)}
                    baseline = ' / '.join(str(case.get(k) or missing)[:7] for k in ('upstream_commit', 'framework_commit', 'adapter_commit'))
                    lines.append('| `' + case['id'] + '` | ' + inline(config, missing) + ' | ' + inline(case.get('oracle'), missing) + '; ' + inline(case.get('tolerances'), missing) + ' | ' + baseline + ' | ' + inline(case.get('limitations'), missing) + ' |')
            detail_rows = [(case, device, case['backends'][device]) for case in chosen_cases for device in DEVICES
                           if case in registered([case], device) and (case['backends'][device].get('selection')
                           or case['backends'][device]['status'] not in ('supported', 'partial'))]
            if detail_rows:
                lines += ['', '| ' + ('Configuration / device | Selection and commands | State / limitation' if english else '配置 / 设备 | 选择依据与命令 | 状态 / 限制') + ' |', '|---|---|---|']
                for case, device, claim in detail_rows:
                    plan = claim.get('selection', {})
                    plan_text = '; '.join(key + ': ' + inline(value, '—') for key, value in plan.items()) or '—'
                    state = status_label('partial' if claim['status'] == 'supported' else claim['status'], english)
                    run = results['runs'].get(claim.get('run_id'), {})
                    if run.get('exit_code', 0) != 0:
                        state = 'Failed run' if english else '运行失败'
                    reason = inline(case.get('limitations') or claim.get('scope'), '—')
                    lines.append('| `' + case['id'] + '` / ' + device + ' | ' + plan_text + ' | ' + state + '; ' + reason + ' |')
            lines += ['', ('Exact nodes, original source baselines and reproduction: [testing](testing.en.md), [per-configuration records](../support/scope.json). Source baseline columns, where present: upstream / framework / integration.' if english else '具体节点、原始源码基线与复现方式：[测试说明](testing.md)、[逐配置记录](../support/scope.json)。配置表中的源码基线顺序为上游 / 框架 / 集成包。')]
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'
