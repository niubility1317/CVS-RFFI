"""Independently score intermediate restoration outputs on the exposed panels."""

import argparse
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_jointfailure_target as original
from experiments.pamf_lora_main import shared_trajectory_pilot_predict as prediction


ANCHORS = {'lora': 'real_gain', 'wisig': 'r17'}
EXPECTED_COUNT = {'lora': 200, 'wisig': 259}
HALF_MARGIN = {'lora': 1, 'wisig': 2}
SEED = 2026112852


def paired(candidate, anchor, draws, halves):
    delta = candidate.astype(np.int8) - anchor.astype(np.int8)
    return dict(repaired=int((candidate & ~anchor).sum()), harmed=int((~candidate & anchor).sum()),
                net=int(delta.sum()), half_nets=[int(delta[half].sum()) for half in halves],
                ci95_packets=np.quantile(delta[draws].sum(1), (.025, .975)).tolist())


def summarize(dataset, matrices, labels, days):
    count = len(labels)
    if count != EXPECTED_COUNT[dataset] or len(days) != count:
        raise ValueError('Unexpected receiver coverage in the previously scored panel')
    modes = prediction.modes_for(dataset)
    modes_to_test = ('direct', *prediction.EXIT_MODES)
    anchors = (*modes[:4], 'final')
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, count, (2000, count))
    halves = np.array_split(rng.permutation(count), 2)
    result = {}
    for view in prediction.VIEWS:
        hits = dict(zip(modes, matrices[view] == labels, strict=True))
        possible = np.logical_or.reduce([hits[mode] for mode in modes_to_test])
        all_hits = {**hits, 'any_internal_exit': possible}
        comparisons = {mode: {anchor: paired(all_hits[mode], hits[anchor], draws, halves)
                              for anchor in anchors if anchor != mode}
                       for mode in (*modes_to_test, 'any_internal_exit')}
        result[view] = dict(correct={key: int(ok.sum()) for key, ok in all_hits.items()},
                            pairs=comparisons, groups={
            name: {str(group): dict(count=int((groups == group).sum()),
                                   correct={key: int(ok[groups == group].sum()) for key, ok in all_hits.items()})
                   for group in np.unique(groups)}
            for name, groups in (('tx', labels), ('day', days))})
    anchor = ANCHORS[dataset]
    clean = result['clean']['pairs']['any_internal_exit'][anchor]
    hard = result['practical_low_urban']['pairs']['any_internal_exit'][anchor]
    upper_bound_above_screen_floor = (clean['net'] >= -2 and
                                      all(value >= HALF_MARGIN[dataset] for value in hard['half_nets']))
    return dict(status='ANALYZED', dataset=dataset, truth_last=True, packets=count, modes=list(modes),
                primary_reference=anchor, views=result, exploratory_oracle_only=True,
                upper_bound_above_screen_floor=upper_bound_above_screen_floor,
                bootstrap=dict(draws=len(draws), seed=SEED, unit='same physical packet', interval='percentile 95%'),
                target_feedback_to_weights=False)


def output_report(output, result):
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', result)
    anchor = result['primary_reference']
    lines = [f'# {result["dataset"]} 展开阶段的同包诊断', '',
             '两景均沿用已曝光开发面板。各出口由同一冻结识别器默认头评分。',
             '“任一内部出口”按真值计算事后上限，用于衡量内部轨迹的互补空间。',
             f'固定配对参照为 `{anchor}`，样本量为 {result["packets"]} 个物理包。', '']
    for view, data in result['views'].items():
        lines += [f'## {view}', '',
                  '| 读出 | 正确包 | 改对 | 改错 | 净值及 95% 配对区间（包） |',
                  '|---|---:|---:|---:|---:|',
                  f'| {anchor} | {data["correct"][anchor]} | 0 | 0 | 0 |']
        for mode, pairs in data['pairs'].items():
            if anchor not in pairs:
                continue
            pair = pairs[anchor]
            lo, hi = pair['ci95_packets']
            name = '任一内部出口（事后上限）' if mode == 'any_internal_exit' else mode
            lines.append(f'| {name} | {data["correct"][mode]} | {pair["repaired"]} | {pair["harmed"]} | '
                         f'{pair["net"]:+d} [{lo:+.2f}, {hi:+.2f}] |')
        lines.append('')
    if 'final_screen' in result:
        final_screen = result['final_screen']
        lines += ['## 最终输出晋级检查', '',
                  '| 匹配对照 | Clean 净值（包） | 低城区两半净值（包） | 通过 |',
                  '|---|---:|---:|---|']
        for control, check in final_screen['controls'].items():
            first, second = check['low_urban_half_nets']
            passed = '是' if check['pass'] else '否'
            lines.append(f'| {control} | {check["clean_net"]:+d} | {first:+d}、{second:+d} | {passed} |')
        lines.append('')
    lines += ['其他匹配对照、逐发射机和日期数据见 [scores.json](scores.json)。']
    with (output/'report.md').open('x', encoding='utf-8') as file:
        file.write('\n'.join(lines)+'\n')
    print('TRAJECTORY_PILOT_SCORE_COMPLETE', result['dataset'], output, flush=True)


def score_lora(root, dataset, controls_root, output):
    from experiments.pamf_lora_main.data import label_ids, packet_indices, recording

    ids, matrices = prediction.frozen_pair(root, controls_root)['lora']
    print('TRAJECTORY_PILOT_PREDICTIONS_VERIFIED lora', flush=True)
    with tempfile.TemporaryDirectory(prefix='trajectory_lora_score_') as scratch:
        with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
            with recording(archive, 'b200_2_test.h5', Path(scratch)) as capture:
                labels = label_ids(capture, 2000)[packet_indices(2000, 0)][ids]
    output_report(output, summarize('lora', matrices, labels, np.full(len(ids), 'date_unavailable')))


def score_wisig(root, project, output):
    runs = project/'runs'
    ids, matrices = prediction.frozen_pair(root, runs/original.RUN)['wisig']
    config = read(runs/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
                  'score__main_split-repl-shuffled_time-3view-s2026092701.json')
    print('TRAJECTORY_PILOT_PREDICTIONS_VERIFIED wisig', flush=True)
    truth = read(Path(config['tests']['cross_rx']['truth']))
    rows = [truth[str(key)] for key in ids]
    receiver = np.asarray([str(row['receiver']) == '1-1' for row in rows])
    labels = np.asarray([row['label'] for row in rows], dtype=np.int64)[receiver]
    days = np.asarray([str(row['day']) for row in rows])[receiver]
    output_report(output, summarize('wisig', {v: x[:, receiver] for v, x in matrices.items()}, labels, days))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name, data_args in (('lora', ('dataset', 'controls-root')), ('wisig', ('project',))):
        command = actions.add_parser(name)
        for field in ('root', *data_args, 'output'):
            command.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1'):
        parser.error('Independent CPU scoring required')
    if args['output'].exists():
        parser.error('Output root must be unused')
    (score_lora if action == 'lora' else score_wisig)(**args)


if __name__ == '__main__':
    main()
