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


def check_score(value, dataset, candidate=PARENT):
    if (value.get('status') != 'ANALYZED' or value.get('truth_last') is not True or
            value.get('dataset') != dataset or tuple(value.get('modes', ())) != MODES[dataset] or
            set(value.get('results', {})) != set(SUBSETS) or value.get('target_feedback_to_weights') is not False or
            value.get('candidate') != candidate):
        raise ValueError(f'Expected completed independent {dataset} formal score')
    counts = [value['results'][subset]['overall']['count'] for subset in SUBSETS]
    if counts[0] != COUNTS[dataset] or not 0 < counts[1] <= counts[0]:
        raise ValueError(f'Unexpected registered {dataset} sample coverage')


def rows_for(scores, candidate=PARENT):
    overall, paired, grouped = [], [], []
    for dataset, score in scores.items():
        check_score(score, dataset, candidate)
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


def render(scores, output, *, candidate=PARENT, method_lines=None, allow_lora_only=False):
    if set(scores) != set(MODES) and not (allow_lora_only and set(scores) == {'lora'}):
        raise ValueError('Both independently scored datasets are required')
    overall, paired, grouped = rows_for(scores, candidate)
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
    title = '# LoRa 单数据集正式测试结果' if set(scores) == {'lora'} else '# 双数据集正式测试结果'
    lines = [title, '',
             '独立评分后的已冻结预测；百分比差及置信区间单位为百分点。',
             '六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。',
             '配对区间按接收机分层重采样物理包，并在各视图中共享抽样。', '',
             '分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；'
             'WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。'
             'TX 与同名接收机是不同分组。', '',
             '[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · '
             '[逐接收机、发射机和日期结果](groups.csv)', '',
             '## 方法、训练和成本', '',
             '两数据集共享 R17 粗恢复、信道作用估计、三个可训练先验、原 R17 参考约束、'
             '逐频实增益和物理求解的共同结构；LoRa 使用 8192 点输入，WiSig 使用 256 点输入，'
             '分别按合法数据契约训练权重。LoRa 实增益分支接收原包幅度，WiSig 分支接收归一化包。'
             'LoRa 实增益锚点由用户指定，历史实、复增益行均已完成 Full；'
             'WiSig R17 锚点按源 V 选定。历史目标测试已有曝光。', '',
             '训练使用各自源 U 的 4096 个 clean／模拟受扰配对；LoRa 与 WiSig 的批量分别为 2 和 16，'
             '固定 1000 步末权重。冻结教师分别为 LoRa W24 默认头和 WiSig Tri-SIG-TIME SSL F0 默认头，'
             'U 的真实 TX 标签隐藏。clean 教师置信度至少 0.95 时，额外强调两个原专家均偏离伪标签的样本；'
             '损失还包含教师一致性、伪标签交叉熵、波形和 clean 保持、信道作用一致性及原专家间隔约束。', '',
             '共同困难样本项权重 0.5；基础伪标签交叉熵权重 0.2，错误预测加权 5；'
             'clean 教师一致性权重 1、信道作用配对一致性权重 0.1、专家间隔权重 1。'
             '新增训练使用 AdamW，融合模块初始学习率 3e-4，先验／信道估计和实增益模块为 1e-5。'
             '伪标签可能出错，教师本身的历史训练成本与本次增量训练分开。', '',
             '| 数据集 | 新增训练秒数 | 峰值 CUDA 分配字节 | 教师样本前向次数（含 smoke） | '
             '恢复路径加载参数 | 默认头识别器参数 | B1 平均时延 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
             '| LoRa | 2103.32 | 2135209472 | 20020 | 14334492 | 507589 | 230.772 ms |',
             '| WiSig | 1240.20 | 578212352 | 160160 | 9661483 | 232993 | 171.194 ms |', '',
             '新增训练时间包含源配对池生成和 smoke，不包含教师及父模型历史训练成本。'
             '时延为共享 RTX 3090 上各 10 次预热、100 次同步单包测量，包含输入转换、恢复、默认头和输出回传；'
             '不包含权重加载和信道生成。恢复参数是当前捕获模块的去重加载规模，'
             'LoRa 包含实增益分支中已加载但未执行的部分 prior。', '',
             f'两数据集分别使用 `{PARENT}/lora` 与 `{PARENT}/wisig` 的 `gain.pt`、'
             '`prior_all.pt`、`action.pt` 和 `real_expert.pt`；'
             '初始化、数据与权重完整来源见该训练 run 的登记。', '',
             '正式测试前的小筛查均未通过原晋级门槛；用户随后要求本版按预先固定矩阵进行完整测试。'
             '本次训练未读取 U 真 TX、源 V 或目标信号、标签及统计；历史锚点选择背景如上。', '']
    if method_lines is not None:
        section = lines.index('## 方法、训练和成本')
        lines = lines[:section] + ['## 方法、训练和成本', ''] + list(method_lines) + ['']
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
