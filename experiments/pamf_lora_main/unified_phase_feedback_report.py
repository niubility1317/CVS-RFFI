"""Summarize the r02 frozen scores, training records and B1 measurements."""

import argparse
import csv
import json
from pathlib import Path

from experiments.pamf_lora_main.shared_jointfailure_report import (
    COUNTS, GROUPS, MODES, SUBSETS, VIEWS, accuracy, rows_for,
)


ARMS = ('terminal', 'feedback')
SUFFIX = 's2026113057-r02'
PREFIX = '20261130-phase1-unified-phase-'
RUN_ID = f'{PREFIX}group-{SUFFIX}'
CODE_COMMIT = '9dbd07c77307aca80428409f0a0b492e63a6002a'
ACCEPTANCE_VIEWS = ('six_scene', 'practical_low_urban', 'clean')
WIDTHS = {'lora': 8192, 'wisig': 256}
TRANSMITTERS = {
    'lora': tuple(range(31, 41)),
    'wisig': ('14-10', '14-7', '20-15', '20-19', '6-15', '8-20'),
}


def run_id(arm, phase):
    return f'{PREFIX}{arm}-{phase}-{SUFFIX}'


def require(record, **identity):
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError(f'Unexpected r02 evidence identity: {identity}')


def strongest(overall, controls, view):
    best = max(accuracy(overall['readouts'][mode], view) for mode in controls)
    return [mode for mode in controls if accuracy(overall['readouts'][mode], view) == best]


def paired_rows(lines, summary, candidate, controls_by_view):
    overall = summary['overall']
    lines.extend([
        f"{overall['count']:,} 个物理包。", '',
        '| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for view, controls in controls_by_view.items():
        for control in controls:
            pair = overall['paired'][control][view]
            low, high = overall['paired_ci95_pp'][control][view]
            candidate_acc = accuracy(overall['readouts'][candidate], view)
            control_acc = accuracy(overall['readouts'][control], view)
            lines.append(f"| {view} | {candidate_acc:.4f}% | {control} | {control_acc:.4f}% | "
                         f"{pair['repaired']} | {pair['harmed']} | {pair['net']:+d} | "
                         f"{pair['difference_pp']:+.4f} [{low:+.4f}, {high:+.4f}] |")
    lines.append('')


def acceptance(summary, controls):
    overall = summary['overall']
    strongest_controls = {view: strongest(overall, controls, view) for view in ACCEPTANCE_VIEWS}
    reaches = all(overall['paired'][control][view]['difference_pp'] >= 0
                  for view, references in strongest_controls.items() for control in references)
    drops = []
    for dimension in ('by_receiver', 'by_transmitter'):
        for group, row in summary[dimension].items():
            for view, references in strongest_controls.items():
                for control in references:
                    pair = row['paired'][control][view]
                    if pair['difference_pp'] < -1:
                        drops.append((dimension, group, view, control, row['count'], pair))
    return reaches, drops


def add_acceptance(lines, summary, dataset):
    reaches, drops = acceptance(summary, MODES[dataset][:-1])
    lines.extend([f"六景均值、低城区和 clean 均达到各自最强对照：{'是' if reaches else '否'}。", ''])
    if not drops:
        lines.extend(['RX／TX 三项指标均无超过 1 个百分点的退化。', ''])
        return reaches
    lines.extend([
        '| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for dimension, group, view, control, count, pair in drops:
        if dimension == 'by_transmitter':
            label = f'{TRANSMITTERS[dataset][int(group)]}（索引 {group}）'
        else:
            label = group
        lines.append(f"| {dimension} | {label} | {view} | {control} | {count} | "
                     f"{pair['repaired']} | {pair['harmed']} | {pair['difference_pp']:+.4f} |")
    lines.append('')
    return False


def add_direct(pair, dataset, scores, lines, tables):
    require(pair, status='ANALYZED', dataset=dataset, truth_last=True, modes=list(ARMS),
            comparison='feedback minus terminal', target_feedback_to_weights=False,
            matched_fixed_controls=list(MODES[dataset][:-1]),
            arms={arm: {'candidate': run_id(arm, 'train'), 'formal_run': run_id(arm, 'formal')}
                  for arm in ARMS})
    lines.extend([pair['prior_exposure'], ''])
    for subset in SUBSETS:
        summary = pair['results'][subset]
        total = summary['overall']
        count = total['count']
        expected = COUNTS[dataset]
        if (subset == 'all_registered' and count != expected) or not 0 < count <= expected:
            raise ValueError(f'Unexpected {dataset} paired sample coverage')
        for arm in ARMS:
            score = scores.get(arm, {}).get(dataset)
            if score is not None:
                independent = score['results'][subset]['overall']
                if count != independent['count'] or total['readouts'][arm] != independent['readouts']['fusion']:
                    raise ValueError(f'Direct {dataset} {arm} score disagrees with its independently scored row')
        lines.extend([f'#### {subset}', ''])
        paired_rows(lines, summary, 'feedback', {view: ('terminal',) for view in VIEWS})
        for view in VIEWS:
            for arm in ARMS:
                tables['overall'].append(['feedback_vs_terminal', dataset, subset, view, arm, count,
                                          accuracy(total['readouts'][arm], view)])
            values = total['paired']['terminal'][view]
            tables['paired'].append(['feedback_vs_terminal', dataset, subset, view, 'terminal', count,
                                     values['repaired'], values['harmed'], values['net'], values['difference_pp'],
                                     *total['paired_ci95_pp']['terminal'][view]])
        for dimension in GROUPS:
            for group, row in summary[dimension].items():
                for view in VIEWS:
                    values = row['paired']['terminal'][view]
                    tables['groups'].append(['feedback_vs_terminal', dataset, subset, dimension, group, view,
                                             'terminal', row['count'], accuracy(row['readouts']['feedback'], view),
                                             accuracy(row['readouts']['terminal'], view), values['repaired'],
                                             values['harmed'], values['net'], values['difference_pp']])


def add_costs(lines, fits, latency):
    lines.extend([
        '## 训练与单包成本', '',
        '两数据集使用同一 `UnifiedPhaseFeedback` 核心，各自训练独立权重。LoRa 保留 8192 点，WiSig 保留 256 点。'
        '两臂都按锚点、物理分支、联合训练各 3000 步，LoRa／WiSig 批量分别为 2／16。', '',
        '| 臂 | 数据集 | 步数 | 训练秒数 | 峰值 CUDA 分配（字节） | 恢复器参数 | 源 U 包数／曝光次数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for arm in ARMS:
        for dataset in MODES:
            value = fits.get(arm, {}).get(dataset)
            if value is None:
                lines.append(f'| {arm} | {dataset} | 待冻结 | — | — | — | — |')
                continue
            require(value, status='SOURCE_FROZEN', run_id=run_id(arm, 'train'), code_commit=CODE_COMMIT,
                    dataset=dataset, steps=9000, architecture='UnifiedPhaseFeedback', feedback=arm == 'feedback',
                    F_reads=0, TX_reads=0, V_reads=0, target_reads=0, pseudo_labels=False)
            lines.append(f"| {arm} | {dataset} | {value['steps']} | {value['seconds']:.2f} | "
                         f"{value['peak_cuda_bytes']} | {value['parameters']} | "
                         f"{value['source_u_count']}／{value['source_u_exposures']} |")
    lines.extend([
        '', '单包测速使用同一合法源 U 包，每条路径预热 10 次、同步测量 100 次。'
        '测量包含输入转换和传输，不含文件读取、权重装载或信号生成。', '',
        '| 数据集 | 臂 | GPU | G 中位数／P95 | G＋F 中位数／P95 |',
        '| --- | --- | --- | ---: | ---: |',
    ])
    for dataset in MODES:
        value = latency.get(dataset)
        if value is None:
            lines.append(f'| {dataset} | 两臂 | 待实测 | — | — |')
            continue
        require(value, status='COMPLETE', dataset=dataset, iq_points=WIDTHS[dataset], batch=1, samples=100,
                warmup=10, source_only=True, truth_read=False, target_reads=0,
                training_code_commit=CODE_COMMIT, benchmark_code_commit=CODE_COMMIT)
        for arm in ARMS:
            result = value['variants'][arm]
            require(result, candidate=run_id(arm, 'train'))
            times = [f"{result['paths'][mode]['ms_median']:.3f}／{result['paths'][mode]['ms_p95']:.3f} ms"
                     for mode in ('G', 'G+F')]
            lines.append(f"| {dataset} | {arm} | {value['gpu']} | " + ' | '.join(times) + ' |')
    lines.append('')


def render(inputs, output):
    require(inputs, run_id=RUN_ID, code_commit=CODE_COMMIT)
    scores, pair = inputs.get('scores', {}), inputs.get('pair', {})
    tables = {'overall': [], 'paired': [], 'groups': []}
    headers = {
        'overall': 'arm dataset subset view mode physical_packets accuracy_percent',
        'paired': 'arm dataset subset view control physical_packets repaired harmed net difference_pp ci95_low_pp ci95_high_pp',
        'groups': 'arm dataset subset dimension group view control physical_packets candidate_accuracy_percent '
                  'control_accuracy_percent repaired harmed net difference_pp',
    }
    sections = []
    decisions = {}
    for arm in ARMS:
        available = {dataset: value for dataset in MODES
                     if (value := scores.get(arm, {}).get(dataset)) is not None}
        for table, rows in zip(tables.values(), rows_for(available, run_id(arm, 'train')), strict=True):
            table.extend([arm, *row] for row in rows)
        decisions[arm] = {}
        sections.extend([f'### {arm}', '', f'训练 `{run_id(arm, "train")}`，预测 `{run_id(arm, "formal")}`。', ''])
        for dataset in MODES:
            sections.extend([f'#### {dataset}', ''])
            score = available.get(dataset)
            if score is None:
                decisions[arm][dataset] = None
                sections.extend(['待独立评分。', ''])
                continue
            other = scores.get('feedback' if arm == 'terminal' else 'terminal', {}).get(dataset)
            controls = MODES[dataset][:-1]
            sections.extend([score['prior_exposure'], *score['limitations'], ''])
            for subset in SUBSETS:
                summary = score['results'][subset]
                overall = summary['overall']
                if other is not None:
                    corresponding = other['results'][subset]['overall']
                    if any(overall['readouts'][mode] != corresponding['readouts'][mode] for mode in controls):
                        raise ValueError(f'Matched frozen {dataset} controls disagree between arms')
                sections.extend([f'**{subset}**', ''])
                paired_rows(sections, summary, 'fusion', {view: strongest(overall, controls, view) for view in VIEWS})
                meets = add_acceptance(sections, summary, dataset)
                if subset == 'all_registered':
                    decisions[arm][dataset] = meets
    sections.extend(['## 阶段内反馈与末端融合的直接配对', ''])
    for dataset in MODES:
        sections.extend([f'### {dataset}', ''])
        if pair.get(dataset) is None:
            sections.extend(['待两臂冻结后的独立配对评分。', ''])
        else:
            add_direct(pair[dataset], dataset, scores, sections, tables)

    lines = [
        '# LoRa 与 WiSig 统一恢复 r02 评估', '', f'运行 `{RUN_ID}`，发布提交 `{CODE_COMMIT}`。', '',
        '## 双数据集性能验收', '',
        '验收使用全部登记物理包。同一臂须在两侧各自的六景等权均值、低城区和 clean 均达到最强冻结对照，'
        '且上述指标对各自的最强对照无超过 1 个百分点的 RX／TX 退化。并列最强的对照均纳入分组检查。', '',
        '| 臂 | LoRa | WiSig | 同一臂双侧 |', '| --- | --- | --- | --- |',
    ]
    status = {True: '达标', False: '未达标', None: '待评分'}
    for arm, decision in decisions.items():
        outcomes = list(decision.values())
        both = False if False in outcomes else (None if None in outcomes else True)
        lines.append(f"| {arm} | {status[decision['lora']]} | {status[decision['wisig']]} | {status[both]} |")
    lines.extend([
        '', '历史 Full、Main 和研发面板存在曝光。本次结果按开发性评估解释，排除已知研发样本的结果用于敏感性分析。'
        '六景配对计数按包与场景的组合累计，95% 区间来自按接收机分层的配对重采样。'
        '评分产物对分组提供点估计和样本数，区间只覆盖总体。', '',
        'LoRa 无日期元数据，`date_unavailable` 表示日期缺失。分组 CSV 中 TX 保留原标签索引。'
        'LoRa 的索引 0 至 9 对应发射机 31 至 40。WiSig 的索引 0 至 5 依次对应 '
        '14-10、14-7、20-15、20-19、6-15、8-20。', '',
        '[完整逐景准确率](overall.csv) · [全部总体配对](paired.csv) · [完整 RX／TX／day 分组](groups.csv)', '',
    ])
    add_costs(lines, inputs.get('fits', {}), inputs.get('latency', {}))
    lines.extend(['## 各臂与匹配对照', '', *sections])

    output.mkdir(parents=True, exist_ok=False)
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for name, rows in tables.items():
        with (output / f'{name}.csv').open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(headers[name].split())
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(json.loads(args.input.read_text(encoding='utf-8-sig')), args.output)
