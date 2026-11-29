"""Render already-scored formal results; this module never opens IQ or truth."""
import argparse
import csv
import json
from pathlib import Path

VIEWS = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
         'practical_high_urban', 'practical_mid_urban', 'practical_low_urban', 'six_scene')
SUBSETS = ('all_registered', 'development_excluded')
GROUPS = ('by_receiver', 'by_transmitter', 'by_day')
MODES = {'lora': ('direct', 'r17', 'real_gain', 'lora_r69_adapt', 'fusion'),
         'wisig': ('direct', 'r17', 'real_gain', 'dura_v1', 'fusion')}
PARENT = '20261129-phase1-shared-jointfailure-gain-s2026112957-r01'
COUNTS = {'lora': 30000, 'wisig': 168000}


def accuracy(readout, view):
    return (readout['six_scene_accuracy_percent'] if view == 'six_scene'
            else readout[view]['accuracy_percent'])


def check_score(value, dataset):
    if (value.get('status') != 'ANALYZED' or value.get('truth_last') is not True or
            value.get('dataset') != dataset or tuple(value.get('modes', ())) != MODES[dataset] or
            set(value.get('results', {})) != set(SUBSETS) or value.get('target_feedback_to_weights') is not False or
            value.get('candidate') != PARENT):
        raise ValueError(f'Expected completed independent {dataset} formal score')
    counts = [value['results'][subset]['overall']['count'] for subset in SUBSETS]
    if counts[0] != COUNTS[dataset] or not 0 < counts[1] <= counts[0]:
        raise ValueError(f'Unexpected registered {dataset} sample coverage')


def rows_for(scores):
    overall, paired, grouped = [], [], []
    for dataset, score in scores.items():
        check_score(score, dataset)
        modes = MODES[dataset]
        for subset in SUBSETS:
            part = score['results'][subset]
            total = part['overall']
            for view in VIEWS:
                for mode in modes:
                    readout = total['readouts'][mode]
                    overall.append([dataset, subset, view, mode, total['count'], accuracy(readout, view)])
                for mode in modes[:-1]:
                    pair = total['paired'][mode][view]
                    ci = total['paired_ci95_pp'][mode][view]
                    paired.append([dataset, subset, view, mode, total['count'], pair['repaired'],
                                   pair['harmed'], pair['net'], pair['difference_pp'], ci[0], ci[1]])
            for dimension in GROUPS:
                for group, data in part[dimension].items():
                    for view in VIEWS:
                        for mode in modes[:-1]:
                            pair = data['paired'][mode][view]
                            grouped.append([dataset, subset, dimension, group, view, mode, data['count'],
                                accuracy(data['readouts'][modes[-1]], view), accuracy(data['readouts'][mode], view),
                                pair['repaired'], pair['harmed'], pair['net'], pair['difference_pp']])
    return overall, paired, grouped


def render(scores, output):
    if set(scores) != set(MODES):
        raise ValueError('Both independently scored datasets are required')
    overall, paired, grouped = rows_for(scores)
    output.mkdir(parents=True, exist_ok=False)
    tables = (
        ('overall.csv', ['dataset','subset','view','mode','physical_packets','accuracy_percent'], overall),
        ('paired.csv', ['dataset','subset','view','control','physical_packets','repaired','harmed','net',
                        'difference_pp','ci95_low_pp','ci95_high_pp'], paired),
        ('groups.csv', ['dataset','subset','dimension','group','view','control','physical_packets',
                        'candidate_accuracy_percent','control_accuracy_percent','repaired','harmed','net',
                        'difference_pp'], grouped),
    )
    for filename, header, rows in tables:
        with (output/filename).open('x', encoding='utf-8-sig', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
    lines = ['# 双数据集正式测试结果', '',
             '独立评分后的已冻结预测；百分比差及置信区间单位为百分点。',
             '六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。',
             '配对区间按接收机分层重采样物理包，并在各视图中共享抽样。', '',
             '[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · '
             '[逐接收机、发射机和日期结果](groups.csv)', '']
    for dataset, score in scores.items():
        lines.extend([f'## {dataset}', '', f"数据曝光：{score['prior_exposure']}", ''])
        for limit in score['limitations']:
            lines.extend([f'范围说明：{limit}', ''])
        for subset in SUBSETS:
            part = score['results'][subset]
            total = part['overall']
            lines.extend([f'### {subset}（{total["count"]} 个物理包）', '',
                          '| 视图 | ' + ' | '.join(MODES[dataset]) + ' |',
                          '| --- |' + ' ---: |'*len(MODES[dataset])])
            for view in VIEWS:
                values = [accuracy(total['readouts'][mode], view) for mode in MODES[dataset]]
                lines.append('| ' + view + ' | ' + ' | '.join(f'{v:.4f}%' for v in values) + ' |')
            lines.extend(['', '| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |',
                          '| --- | ---: | ---: | ---: | --- |'])
            for metric, item in part['acceptance']['metrics'].items():
                lines.append(f"| {metric} | {item['candidate']:.4f}% | {item['highest_available_control']:.4f}% | "
                             f"{item['difference_pp']:+.4f} | {'是' if item['meets'] else '否'} |")
            lines.extend(['', '| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |',
                          '| --- | --- | ---: | ---: | ---: | --- |'])
            for row in paired:
                ds, scope, view, mode, _, fixed, broken, net, delta, low, high = row
                if (ds, scope) == (dataset, subset):
                    lines.append(f'| {mode} | {view} | {fixed} | {broken} | {net:+d} | '
                                 f'{delta:+.4f} [{low:+.4f}, {high:+.4f}] |')
            lines.extend(['', '各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。', '',
                          '| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |',
                          '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |'])
            for dimension in GROUPS:
                for mode in MODES[dataset][:-1]:
                    eligible = [row for row in grouped if (row[0], row[1], row[2], row[5]) ==
                                (dataset, subset, dimension, mode)]
                    worst = min(eligible, key=lambda row: row[-1])
                    _, _, _, group, view, _, count, _, _, fixed, broken, _, delta = worst
                    lines.append(f'| {dimension} | {mode} | {group} | {view} | {count} | '
                                 f'{fixed} | {broken} | {delta:+.4f} |')
            lines.extend(['', '完整分组结果见 groups.csv；分组差异按物理包样本数解释。', ''])
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lora', type=Path, required=True)
    parser.add_argument('--wisig', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    scores = {dataset: json.loads(path.read_text(encoding='utf-8'))
              for dataset, path in (('lora', args.lora), ('wisig', args.wisig))}
    render(scores, args.output)
