"""Compare the independently scored Extended and Innovation predictions."""

import argparse
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_fresh_score_barrier as barrier
from experiments.pamf_lora_main import shared_jointfailure_formal_score as scoring
from experiments.pamf_lora_main.data import label_ids, packet_indices, recording
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.shared_lora_posthoc_pair import validate_frozen
from experiments.pamf_lora_main.w24_native_full import TARGET

formal = scoring.formal
fresh = barrier.fresh
MODES = ('innovation', 'extended')
VIEWS = formal.VIEWS


def read_score(root, dataset, variant):
    status = 'LORA_SCORED' if dataset == 'lora' else 'WISIG_SCORED_LORA_LOCAL_PENDING'
    state = read(root/'state.json')
    if state.get('status') != status or state.get('truth_last') is not True:
        raise ValueError(f'Independent {variant} {dataset} scoring is incomplete')
    proof = read(root/dataset/'scores.json')
    if (proof.get('status') != 'ANALYZED' or proof.get('truth_last') is not True or
            proof.get('dataset') != dataset or proof.get('candidate') != fresh.run_id(variant, 'train') or
            proof.get('modes') != list(formal.modes_for(dataset)) or
            proof.get('target_feedback_to_weights') is not False):
        raise ValueError(f'Independent {variant} {dataset} score identity differs')
    return proof


def paired_rows(roots, dataset, partition):
    rows = []
    for view in VIEWS:
        innovation, extended = (np.load(root/dataset/partition/(view+'.npy'), allow_pickle=False)
                                for root in roots)
        if not np.array_equal(innovation[:-1], extended[:-1]):
            raise ValueError(f'Matched control predictions differ for {dataset}/{partition}/{view}')
        rows.append(np.stack((innovation[-1], extended[-1])))
    return np.stack(rows)


def verify_totals(overall, scores, subset):
    for mode, proof in zip(MODES, scores, strict=True):
        prior = proof['results'][subset]['overall']['readouts']['fusion']
        current = overall['readouts'][mode]
        for view in VIEWS:
            if any(prior[view][key] != current[view][key] for key in ('correct', 'count')):
                raise ValueError(f'Independent score counts differ for {mode}/{subset}/{view}')


def save_report(dataset, paired, labels, receivers, days, holdout, scores, output):
    if not holdout.any():
        raise ValueError('Empty development-excluded subset')
    results = {}
    lines = [f'# {dataset} 两套融合方案的同包比较', '',
             '按 Extended 减 Innovation 计算差值。两套预测均已完全冻结并独立评分。'
             '历史测试数据已有曝光。两套方案的结果同时反映结构和训练预算差异。', '',
             '配对区间在各接收机内重采样物理包，同一抽样用于七景。'
             '逐接收机、发射机和可用日期结果见 scores.json。', '']
    for subset, mask in (('all_registered', np.ones(len(labels), dtype=bool)),
                         ('development_excluded', holdout)):
        result = summarize(paired[:, :, mask], labels[mask], receivers[mask], days[mask], MODES)
        overall = result['overall']
        verify_totals(overall, scores, subset)
        results[subset] = result
        lines += [f'## {subset}（{overall["count"]} 个物理包）', '',
                  '| 场景 | Innovation | Extended | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
        for view in (*VIEWS, 'six_scene'):
            pair = overall['paired']['innovation'][view]
            low, high = overall['paired_ci95_pp']['innovation'][view]
            rates = [overall['readouts'][mode] for mode in MODES]
            if view == 'six_scene':
                innovation, extended = (rate['six_scene_accuracy_percent'] for rate in rates)
            else:
                innovation, extended = (rate[view]['accuracy_percent'] for rate in rates)
            lines.append(f'| {view} | {innovation:.4f}% | {extended:.4f}% | {pair["repaired"]} | '
                         f'{pair["harmed"]} | {pair["net"]:+d} | {pair["difference_pp"]:+.4f} '
                         f'[{low:+.4f}, {high:+.4f}] |')
        lines.append('')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', dict(status='ANALYZED', dataset=dataset, truth_last=True, posthoc=True,
          candidate_runs={mode: fresh.run_id(mode, 'train') for mode in MODES},
          prediction_runs={mode: fresh.run_id(mode, 'formal') for mode in MODES},
          reference=MODES[0], candidate=MODES[1], prior_exposure=scores[0]['prior_exposure'],
          target_feedback_to_weights=False, results=results))
    with (output/'report.md').open('x', encoding='utf-8') as report:
        report.write('\n'.join(lines)+'\n')
    print('FRESH_PAIR_REPORT_COMPLETE', dataset, flush=True)


def compare_lora(dataset, exposure_file, output, innovation_score_root, extended_score_root):
    score_roots = (innovation_score_root, extended_score_root)
    scores = tuple(read_score(root, 'lora', mode) for root, mode in zip(score_roots, MODES, strict=True))
    roots = tuple(root/'predictions' for root in score_roots)
    for root, mode in zip(roots, MODES, strict=True):
        validate_frozen(root, fresh.run_id(mode, 'train'))
    if read(exposure_file)['lora'] != dict(receiver='b200_2', positions_start=0, positions_end_exclusive=1200):
        raise ValueError('Unexpected LoRa development exclusion')
    paired = np.concatenate([paired_rows(roots, 'lora', rx) for rx in TARGET], axis=2)
    labels = []
    print('FRESH_PAIR_FROZEN_SCORES_VERIFIED', 'lora', flush=True)
    with tempfile.TemporaryDirectory(prefix='fresh_pair_lora_truth_') as scratch:
        with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
            for index, rx in enumerate(TARGET):
                with recording(archive, f'{rx}_test.h5', Path(scratch)) as capture:
                    labels.append(label_ids(capture, formal.LORA_N)[packet_indices(formal.LORA_N, index)])
    receivers = np.repeat(TARGET, formal.LORA_N)
    positions = np.tile(np.arange(formal.LORA_N), len(TARGET))
    holdout = ~((receivers == 'b200_2') & (positions < 1200))
    save_report('lora', paired, np.concatenate(labels), receivers,
                np.full(len(receivers), 'date_unavailable'), holdout, scores, output)


def compare_wisig(project, exposure_file, output):
    runs = project/'runs'
    scores = tuple(read_score(runs/barrier.score_run(mode), 'wisig', mode) for mode in MODES)
    roots = tuple(runs/fresh.run_id(mode, 'formal') for mode in MODES)
    previous = formal.PARENT
    try:
        for root, mode in zip(roots, MODES, strict=True):
            scoring.require_all_frozen(root)
            formal.PARENT = fresh.run_id(mode, 'train')
            formal.verify_complete(root, project)
    finally:
        formal.PARENT = previous
    ids_by_split = {}
    for split in formal.SPLITS:
        left, right = (np.load(root/'wisig'/split/'ids.npy', allow_pickle=False) for root in roots)
        if not np.array_equal(left, right):
            raise ValueError(f'WiSig physical ID order differs for {split}')
        ids_by_split[split] = left
    paired = np.concatenate([paired_rows(roots, 'wisig', split) for split in formal.SPLITS], axis=2)
    exposed = set(read(exposure_file)['wisig_cross_rx_ids'])
    config = read(runs/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
                  'score__main_split-repl-shuffled_time-3view-s2026092701.json')
    labels, receivers, days, holdout = [], [], [], []
    print('FRESH_PAIR_FROZEN_SCORES_VERIFIED', 'wisig', flush=True)
    for split, ids in ids_by_split.items():
        truth = read(Path(config['tests'][split]['truth']))
        rows = [truth[str(item)] for item in ids]
        labels.extend(row['label'] for row in rows)
        receivers.extend(str(row['receiver']) for row in rows)
        days.extend(str(row['day']) for row in rows)
        holdout.append(formal.exposure_mask(ids, exposed) if split == 'cross_rx' else np.ones(len(ids), bool))
    save_report('wisig', paired, np.asarray(labels, dtype=np.int64), np.asarray(receivers),
                np.asarray(days), np.concatenate(holdout), scores, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    for action, fields in (('lora', ('dataset', 'innovation-score-root', 'extended-score-root')),
                           ('wisig', ('project',))):
        child = actions.add_parser(action)
        for field in (*fields, 'exposure-file', 'output'):
            child.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1'):
        parser.error('Independent post-hoc truth-side analysis must be CPU-only')
    if action == 'dispatch':
        runtime = read(args['runtime'])
        args = dict(project=Path(runtime['project']), exposure_file=Path(runtime['exposure_file']),
                    output=Path(runtime['run_root']))
    if args['output'].exists():
        parser.error('Post-hoc output root already exists')
    (compare_lora if action == 'lora' else compare_wisig)(**args)


if __name__ == '__main__':
    main()
