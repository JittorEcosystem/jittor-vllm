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



def acceptance_sections(results, english):
    """Keep executed tests first; acceptance depth never follows from a count."""
    if english:
        lines = [
            '## Unit tests and current acceptance', '',
            'Start with executed tests and their scope. Adapter host tests check registration, versions and tooling: run `python tools/run_host_tests.py`; they do not establish CPU inference. Official records below remain bound to their recorded source baseline, not every later installation. Commands, node IDs and baseline commits: [testing](testing.en.md).', '',
            '| Official test group | Jittor passed / failed / skipped | Native PyTorch passed / failed / skipped | Scope |',
            '|---|---|---|---|',
        ]
    else:
        lines = [
            '## 单测与当前验收', '',
            '先看实际执行的测试及其范围。Adapter host 单测检查注册、版本与工具，可运行 `python tools/run_host_tests.py`；它们不证明 CPU 模型推理。下列官方记录只绑定原记录的源码基线，不代表之后每次安装均已重验。执行命令、节点和基线提交见[测试与验证](testing.md)。', '',
            '| 官方测试分组 | Jittor 通过 / 失败 / 跳过 | 原生 PyTorch 通过 / 失败 / 跳过 | 验证范围 |',
            '|---|---|---|---|',
        ]
    for suffix, zh, en, boundary_zh, boundary_en in (
        ('host', '参数与数据结构', 'Parameters and data structures', 'host 契约，不是模型前向', 'Host contracts, not model forward'),
        ('outputs', '输出契约与比较计数', 'Output contracts and comparison count', '混合 CPU 结构与 RTX 4090 CUDA 运算；并非每个节点都是 CUDA 数值测试', 'Mixed CPU structures and RTX 4090 CUDA operations; not every node is a CUDA numerical test'),
    ):
        cells=[]
        for backend in ('jittor', 'torch'):
            run=results['runs'][backend+'_'+suffix]
            cells.append(' / '.join(str(run[key]) for key in ('passed','failed','skipped')))
        lines.append('| '+(en if english else zh)+' | '+' | '.join(cells)+' | '+(boundary_en if english else boundary_zh)+' |')
    if english:
        lines.extend(['',
            'These are the same selected nodes in two runtimes, not twice as many capabilities. Matching official assertions is not a complete intermediate-tensor comparison. Collected files, skips, xfails and discovery entries are not passes. [Original evidence](../support/results.json) is preserved; no new device execution is claimed here.', '',
            '## What counts as verified?', '',
            'Unverified means no matching evidence for the requested feature, version, model/input, dtype, chip and acceptance depth. It can mean never run, only host-tested, insufficient numerical coverage, or evidence that needs revalidation. It does not mean unsupported. A run without errors establishes only L1.', '',
            '| Depth | Required evidence |', '|---|---|',
            '| Host contracts | Tooling, registration and controlled fixtures pass. No model/device acceptance. |',
            '| L1: runnable | The real official API executes the declared workload on the actual device with output/shape/dtype checks. Import or collection alone is insufficient. |',
            '| L2: numerical parity | Independent native PyTorch oracle, same upstream version, checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss and, when differentiable/training is claimed, all relevant input and parameter gradients. |',
            '| L3: training | L2 plus multiple optimizer steps: compare loss, parameter and optimizer-state trajectories. Verify checkpoint save/resume if claimed. A decreasing loss alone is insufficient. |',
            '| L4: performance | Correctness first; realistic shapes and batches, identical configuration, synchronized warmed-up latency/throughput and peak memory against a named baseline. Declare the target threshold; recording a duration alone is not a performance pass. |', '',
            'Numerical equality means a declared dtype/workload-specific atol and rtol, error statistics, and checks for missing gradients (None versus zero), NaN/Inf patterns and finite values. Bitwise equality is not the default. Discrete outputs, masks and shapes need their own exact assertions. Inference-only or non-differentiable features may mark backward not applicable with a reason; they must not claim backward support. For vLLM, test logits/logprobs and cache/state transitions as relevant; matching generated text alone is insufficient.', '',
            'Actual device placement and zero silent fallback are required at every level, not an optional final badge. Compare CPU with native CPU, and each accelerator with its own native backend on the same hardware; a parent probe does not prove worker/test-node placement. CUDA, ROCm and Ascend require separate evidence, including explicit multi-GPU topology when claimed.', '',
            'Before a new claim, specify the target level, exact nodes, input/model dimensions, dtype, tolerances, hardware, version/source identity and limitations. Numerical inference claims normally need L2; training claims need L3; performance claims also need L4. These are acceptance requirements, not newly implemented or executed harnesses.', '',
            '| Displayed state | Meaning |', '|---|---|',
            '| Passed / supported / bounded_pass | Only the recorded assertions and hardware passed. Existing rows are not automatically L2, L3 or whole-model support; consult their evidence and limitations. |',
            '| Partial | Only the explicitly stated subset passed; list the remaining gaps. |',
            '| Unverified | Evidence for the required combination/depth is absent or incomplete. |',
            '| Unsupported | A confirmed missing capability, with a reason/reproducer. |',
            '| Blocked / failed run | Record the prerequisite or failing assertion separately; neither counts as a pass. |',
            '| Not applicable | This check does not apply to the declared feature; explain why. It is not a passed check. |', '',
        ])
    else:
        lines.extend(['',
            '两侧执行的是同一组选定节点，不能相加为两倍能力数。相同官方断言通过，不等于完整中间张量对拍；收集文件数、skip、xfail 和发现条目都不是通过数。[原始证据](../support/results.json)保留，本页调整不新增设备执行结论。', '',
            '## 什么才算验证通过？', '',
            '“未验证”表示缺少与功能、版本、模型/输入、dtype、芯片及所需验收深度匹配的证据：可能未运行、仅有 host 测试、数值覆盖不足，或旧证据需要重验。它不等于“未支持”。运行不报错最多证明 L1。', '',
            '| 深度 | 通过标准 |', '|---|---|',
            '| Host 契约 | 工具、注册和受控 fixture 的断言通过，不授予模型或设备支持。 |',
            '| L1：可运行 | 真实官方 API 在实际设备完成指定工作负载，并检查输出、shape、dtype；仅导入或收集不足。 |',
            '| L2：数值一致 | 与独立原生 PyTorch 对拍：相同上游版本、checkpoint、全部参数/buffer、输入、seed、dtype 和设备。比较前向输出/logits/loss；声明可微或训练能力时，还需比较所有相关输入梯度与参数梯度。 |',
            '| L3：可训练 | 在 L2 上增加多步优化，比较 loss、参数和优化器状态轨迹；声称支持保存/恢复时还需检查 checkpoint。仅 loss 下降不够。 |',
            '| L4：性能验收 | 先满足正确性；在真实尺寸、batch 和相同配置下，对指定基线比较同步、预热后的延迟/吞吐及峰值显存，事先声明达标阈值。仅记录耗时不算性能达标。 |', '',
            '数值“一致”使用事先声明的 dtype/工作负载对应 atol、rtol 和误差统计，同时检查缺失梯度（None 与零梯度）、NaN/Inf 分布及有限值；默认不要求逐位相同。离散输出、mask、shape 等另作精确断言。纯推理或不可微功能可说明原因后将反向标为不适用，不能因此声称反向已支持。vLLM 按场景比较 logits/logprobs、缓存和状态转换；只看生成文本相同不够。', '',
            '每一级都必须确认真实设备执行、无静默 fallback，不把设备验证放到最后才做。CPU 对原生 CPU；每种加速卡对同一硬件上的原生后端。父进程探针不能证明 worker 或每个测试节点的放置；CUDA、ROCm、Ascend 独立验收，声称多卡时还需注明拓扑。', '',
            '新增支持前，应明确目标等级、测试节点、模型/输入尺寸、dtype、容差、硬件、版本/源码身份和限制。数值推理通常需 L2，训练需 L3，性能声明另需 L4。这是验收要求，不表示相应 harness 已实现或已执行。', '',
            '| 页面状态 | 含义 |', '|---|---|',
            '| 通过 / supported / bounded_pass | 仅记录的断言在记录硬件上通过。旧行不自动升级为 L2、L3 或完整模型支持，需查看原证据与限制。 |',
            '| 部分 | 仅明确列出的子集通过，需列出剩余缺口。 |',
            '| 未验证 | 缺少所需组合或深度的充分证据。 |',
            '| 未支持 | 已确认缺少能力，需有原因或复现。 |',
            '| 阻塞 / 运行失败 | 单独记录环境前置或失败断言，均不能计为通过。 |',
            '| 不适用 | 该检查不适用于所声明功能，需解释原因；不算通过。 |', '',
        ])
    return lines


def render(scope, catalog, english):
    entries = {e['id']: e for e in catalog['entries']}
    for case in scope['cases']:
        for ref in case['catalog_refs']:
            if ref not in entries:
                raise ValueError('stale catalog reference: ' + ref)
    lines = ['# ' + ('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '']
    lines.extend(acceptance_sections(json.loads((ROOT / 'support/results.json').read_text()), english))
    lines.extend(['## ' + ('Accepted test scenarios (listed assertions only)' if english else '已验收测试场景（仅列出断言）'), ''])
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
