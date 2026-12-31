"""Fixed-format validation ledger; all statuses come from existing evidence."""
from collections import Counter
import json
from pathlib import Path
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
    by_target = dict(grouped)
    for target in names:
        cases = by_target[target]
        title = names[target]
        if set(title) != {'zh', 'en'} or any(not isinstance(v, str) or not v.strip() or len(v) > 80
                or any(c in v for c in '\n|[]<>') for v in title.values()):
            raise ValueError('task titles require concise plain Chinese and English names')
        first = entries[cases[0]['catalog_refs'][0]]
        prefix, revision_path = first['url'].split('/blob/', 1)
        kind = 'blob' if any(entry['source'] == target for entry in entries.values()) else 'tree'
        url = prefix + '/' + kind + '/' + revision_path.split('/', 1)[0] + '/' + target
        tasks.append(dict(id=target, title=title, url=url, cases=cases))
    anchors = [anchor(t['id']) for t in tasks]
    if len(set(anchors)) != len(anchors):
        raise ValueError('validation anchors collide')
    return tasks


def status(cases, device):
    states = {c.get('backends', {}).get(device, {}).get('status', 'unverified') for c in cases}
    if (cases and states == {'supported'}
            and not all(c.get('id', '').startswith('official:tests/') for c in cases)
            and all(c.get('backends', {}).get(device, {}).get('coverage_complete') is True for c in cases)):
        return 'supported'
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
    return ({'supported': 'Verified', 'partial': 'Partially verified', 'unverified': 'Unverified',
             'blocked': 'Blocked', 'unsupported': 'Unsupported', 'not_applicable': 'Not applicable'} if english else
            {'supported': '通过', 'partial': '部分验证', 'unverified': '未验证', 'blocked': '阻塞', 'unsupported': '未支持', 'not_applicable': '不适用'})[state]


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


def run_title(run_id, run, english):
    runtime = 'Jittor' if run.get('backend') == 'jittor' else 'PyTorch'
    group = {
        'host': ('参数与数据结构', 'Parameters and data structures'),
        'outputs': ('输出契约与比较计数', 'Output contracts and comparison count'),
    }.get(run_id.rsplit('_', 1)[-1])
    name = group[int(english)] if group else run_id.replace('_', ' ')
    return runtime + (' — ' if english else '：') + name


def execution_sections(results, english):
    lines = ['<a id="execution-results"></a>', '', '## ' + ('Execution results' if english else '执行结果'), '']
    missing = 'Not recorded' if english else '未记录'
    env = results.get('environment', {})
    labels = [('python','Python','Python'), ('os','操作系统','OS'), ('gpu','显卡','GPU'),
              ('driver','驱动','Driver'), ('cuda_toolkit','CUDA 工具链','CUDA toolkit')]
    if env:
        lines += ['| '+('Environment' if english else '环境')+' | '+('Recorded value' if english else '实测记录')+' |', '|---|---|']
        for key, zh, en in labels:
            if key in env:lines.append('| '+(en if english else zh)+' | '+inline(env[key], missing)+' |')
        lines.append('')
    for key, zh, en, repo in (
        ('upstream_commit','vLLM','vLLM','vllm-project/vllm'),
        ('framework_source_commit','Jittor 核心与兼容层','Jittor core and compat','Jittor/jittor'),
        ('adapter_code_commit','vLLM 集成','vLLM integration','JittorEcosystem/jittor-vllm')):
        commit = results.get(key)
        if commit:lines.append('- '+(en if english else zh)+': [`'+commit[:7]+'`](https://github.com/'+repo+'/commit/'+commit+')')
    snapshots = results.get('baseline_transition', {}).get('previous_snapshots', {})
    if snapshots:
        lines += ['Previous dependency baselines:' if english else '上一个依赖版本的原始验收记录：', '']
        for label, snapshot in snapshots.items():
            page = 'validation.en.md' if english else 'validation.md'
            lines.append(f"- [{label} ({snapshot['commit'][:7]})]"
                         f"(https://github.com/JittorEcosystem/jittor-vllm/blob/{snapshot['commit']}/docs/{page})")
        lines.append('')
    ids = ['execution-'+anchor(run_id) for run_id in results['runs']]
    if len(ids) != len(set(ids)):raise ValueError('execution anchors collide')
    for run_id, run in results['runs'].items():
        lines += ['<a id="execution-'+anchor(run_id)+'"></a>', '', '### '+run_title(run_id, run, english), '',
                  '| '+('Passed | Failed | Skipped | Exit code' if english else '通过 | 失败 | 跳过 | 退出码')+' |', '|---|---|---|---|',
                  '| '+' | '.join(str(run.get(key, missing)) for key in ('passed','failed','skipped','exit_code'))+' |', '']
        if run_id in results.get('baseline_transition', {}).get('historical_run_ids', ()):
            lines += [('Historical execution at the recorded versions.' if english else
                       '历史执行，仅适用于记录的版本。'), '']
        hardware = ', '.join(run.get('hardware', [])) or missing
        backend = run.get('hardware_backend', missing)
        lines += [('Device record: ' if english else '设备记录：')+hardware+'; '+backend+'.', '',
                  ('Recorded versions: vLLM ' if english else '实测版本：vLLM ')+str(run.get('vllm_version') or missing)+', '+('torch API ' if run.get('backend')=='jittor' else 'PyTorch ')+str(run.get('torch_version') or missing)+'.', '']
        if run.get('placement_scope') and run['placement_scope'] != 'Probe and parent-process fallback counters only; inspect each test and workers separately.':
            lines += [inline(run['placement_scope'], missing), '']
        audit = run.get('l2_audit')
        if audit:
            lines += [('Descriptive L2 audit (no numerical PASS threshold)' if english else '描述性 L2 审计（未设数值 PASS 阈值）'), '',
                      inline(audit['scope'], missing), '',
                      '| ' + ('Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99' if english else '输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99') + ' |',
                      '|---|---:|---:|---:|---:|---:|']
            for name, output in audit['outputs'].items():
                rel = output.get('relative_error', {})
                lines.append('| ' + inline(name + ' (' + output['dtype'] + ')', missing) + ' | ' + ' | '.join(str(output[key]) for key in ('max_abs', 'mean_abs', 'p99_abs', 'rmse')) + ' | ' + str(rel.get('p99', missing)) + ' |')
            lines += ['', ('Discrete: ' if english else '离散输出：') + inline(audit['discrete'], missing),
                      ('Nonfinite: ' if english else '非有限值：') + inline(audit['nonfinite'], missing), '']
        if run_id in ('jittor_outputs', 'torch_outputs'):
            lines += [('Scope: CPU data structures and CUDA operations.' if english else '范围：CPU 数据结构与 CUDA 运算。'), '']
        files = Counter(node.split('::',1)[0] for node in set(run.get('collected', [])))
        if files:
            lines += ['| '+('Original test file | Selected nodes' if english else '官方测试文件 | 选定节点数')+' |', '|---|---|']
            for source, count in sorted(files.items()):
                commit = results.get('upstream_commit')
                label = '['+source+'](https://github.com/vllm-project/vllm/blob/'+commit+'/'+source+')' if commit else source
                lines.append('| '+label+' | '+str(count)+' |')
        lines.append('')
    lines += [('Reproduction commands and acceptance criteria: [testing](testing.en.md). Machine records, file digests and external raw-log locations are for maintainers: [record format](../support/README.en.md).' if english else '复现命令与验收要求见[测试说明](testing.md)。机器记录、文件摘要和仓外原始日志位置供维护者核查，见[记录格式](../support/README.md)。'), '']
    return lines


def publication_note(english):
    link = '../support/README.en.md' if english else '../support/README.md'
    qual_path = Path(__file__).resolve().parents[1] / 'support/source-qualification.json'
    status = 'pending'
    if qual_path.is_file():
        status = json.loads(qual_path.read_bytes()).get('status', 'pending')
    if status == 'qualified':
        if english:
            return ('> Current support and validation records track the pinned dependencies and repository sources '
                    '([record format](' + link + ')); earlier dependency baselines remain traceable through baseline transition records.')
        return ('> 本页支持与验证记录对应当前固定依赖及本仓库源码（见[记录格式](' + link + ')）；'
                '先前依赖基线的历史执行通过基线过渡记录追溯。')
    if english:
        return ('> Historical results for the [published sources](' + link + '). '
                'The current adapter and CPU wheel integration await independent qualification.')
    return ('> 本页保留[已发布源码](' + link + ')的历史结果。当前适配器及 CPU wheel 整合仍待独立验收。')


def render(tasks, results, english):
    validate_records(tasks, results)
    suffix = '.en' if english else ''
    lines = ['# ' + ('Validation records' if english else '验证记录'), '',
             '[中文](validation.md) · [English](validation.en.md)', '', publication_note(english), '',
             ('Ordered by recommended implementation priority, matching the support matrix.' if english else '按建议实施优先级排列，与支持表顺序一致。'), '',
             ('[Testing](testing.en.md) · [Maintenance](../support/README.en.md#validation-template)' if english else '[测试说明](testing.md) · [维护约定](../support/README.md#validation-template)'), '']
    for task in tasks:
        lines += ['<a id="' + anchor(task['id']) + '"></a>', '', '## ' + task['title']['en' if english else 'zh'], '']
        if task['url']:
            lines += ['[' + ('Official examples' if english else '官方示例') + '](' + task['url'] + ')', '']
        if task['id'] == 'examples/basic/offline_inference':
            experiment = results.get('maintenance_regressions', {}).get('qwen35_text_generation', {})
            pr = experiment.get('pending_framework_pr')
            if pr is not None:
                revision = experiment['benchmark']['source']['core_commit']
                if type(pr) is not int or pr <= 0 or not re.fullmatch(r'[0-9a-f]{40}', revision):
                    raise ValueError('Expected a Jittor pull request number and tested commit')
                link = f'[Jittor #{pr}](https://github.com/Jittor/jittor/pull/{pr})'
                lines += [(f'The [Qwen3.5-4B BF16 experiment](benchmarks.en.md) used `{revision[:9]}` '
                           f'from {link}, unmerged at validation time. It is disabled by default and '
                           'outside the declared pin’s coverage.' if english else
                           f'[Qwen3.5-4B BF16 实验](benchmarks.md)使用 {link} 的实测提交 `{revision[:9]}`。'
                           '验证时该 PR 尚未合入。实验路径默认关闭，不计入当前依赖的验收范围。'), '']
        lines += ['| ' + ('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围') + ' |', '|---|---|---|---|---|']
        for device, label in zip(DEVICES, DEVICE_LABELS):
            chosen = registered(task['cases'], device)
            if device == 'cpu' and not chosen:
                continue
            if not chosen:
                lines.append('| ' + label + ' | ' + ('No configuration recorded' if english else '尚未登记配置') + ' | ' + status_label(status(task['cases'], device), english) + ' | — | ' + ('Unverified' if english else '未验证') + ' |')
                continue
            nodes = {n for c in chosen for n in c['test_nodes']}
            hardware = sorted({h for c in chosen for h in c['backends'][device].get('hardware', [])})
            ids = sorted({c['backends'][device]['run_id'] for c in chosen if c['backends'][device].get('run_id')})
            if any(run_id not in results['runs'] for run_id in ids):
                raise ValueError('validation claim has no execution evidence')
            count = (f'{len(nodes)} nodes' if english else f'{len(nodes)} 个节点') if task['id'] == 'unit-tests' else (f'{len(chosen)} configurations' if english else f'{len(chosen)} 个配置')
            evidence = '<br>'.join('['+run_title(run_id, results['runs'][run_id], english)+'](#execution-'+anchor(run_id)+')' for run_id in ids) if ids else '—'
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
                    plan = claim.get('selection') or {}
                    plan_text = '; '.join(key + ': ' + inline(value, '—') for key, value in plan.items()) or '—'
                    state = status_label(claim['status'], english)
                    previous = claim.get('previous_baseline')
                    if previous:
                        prior = status_label(previous['claim']['status'], english)
                        state += (' (previous baseline: ' if english else '（旧基线：') + prior + (')' if english else '）')
                    run = results['runs'].get(claim.get('run_id'), {})
                    if run.get('exit_code', 0) != 0 and claim['status'] != 'blocked' and not previous:
                        state = 'Failed run' if english else '运行失败'
                    reasons = [inline(case.get('limitations'), ''), inline(claim.get('scope'), '')]
                    reason = '; '.join(dict.fromkeys(r for r in reasons if r)) or '—'
                    lines.append('| `' + case['id'] + '` / ' + device + ' | ' + plan_text + ' | ' + state + '; ' + reason + ' |')
            lines += ['', ('Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).' if english else '测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。')]
        lines.append('')
    lines.extend(execution_sections(results, english))
    return '\n'.join(lines).rstrip() + '\n'
