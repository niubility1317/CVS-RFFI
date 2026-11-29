"""Compare two already scored LoRa candidates on their fixed physical packets."""
import argparse
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_jointfailure_formal_score as scoring
from experiments.pamf_lora_main.data import label_ids, packet_indices, recording
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.w24_native_full import TARGET


SCRATCH = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
DISTILL = '20261129-phase1-shared-distill-relaxed-s2026112979-r01'
MODES = ('scratch', 'distill')
VIEWS = scoring.formal.VIEWS


def validate_frozen(root, candidate):
    old = scoring.formal.PARENT
    try:
        scoring.formal.PARENT = candidate
        scoring.validate_local(root)
    finally:
        scoring.formal.PARENT = old


def compare(scratch, distill, dataset, exposure_file, scratch_scores, distill_scores, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1'):
        raise ValueError('Independent post-hoc truth-side analysis must be CPU-only')
    if output.exists():
        raise FileExistsError('Post-hoc output root already exists')
    validate_frozen(scratch, SCRATCH)
    validate_frozen(distill, DISTILL)
    exposure = read(exposure_file)
    if exposure['lora'] != dict(receiver='b200_2', positions_start=0, positions_end_exclusive=1200):
        raise ValueError('Unexpected development exclusion')
    expected = (read(scratch_scores), read(distill_scores))
    if any(s.get('status') != 'ANALYZED' or s.get('truth_last') is not True or
           s.get('candidate') != candidate for s, candidate in zip(expected, (SCRATCH, DISTILL), strict=True)):
        raise ValueError('Previously completed independent score identity mismatch')

    predictions, labels, receivers, keep = [], [], [], []
    with tempfile.TemporaryDirectory(prefix='posthoc_lora_truth_') as temp:
        with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
            for index, rx in enumerate(TARGET):
                with recording(archive, f'{rx}_test.h5', Path(temp)) as capture:
                    labels.append(label_ids(capture, scoring.formal.LORA_N)[packet_indices(scoring.formal.LORA_N, index)])
                pairs = []
                for view in VIEWS:
                    a = np.load(scratch/'lora'/rx/(view+'.npy'), allow_pickle=False)
                    b = np.load(distill/'lora'/rx/(view+'.npy'), allow_pickle=False)
                    if not np.array_equal(a[:-1], b[:-1]):
                        raise ValueError(f'Matched control predictions differ for {rx}/{view}')
                    pairs.append(np.stack((a[-1], b[-1])))
                predictions.append(np.stack(pairs))
                receivers.extend([rx]*scoring.formal.LORA_N)
                keep.extend([not (rx == 'b200_2' and j < 1200) for j in range(scoring.formal.LORA_N)])

    labels = np.concatenate(labels)
    predictions = np.concatenate(predictions, axis=2)
    receivers, keep = np.asarray(receivers), np.asarray(keep)
    results = {}
    for subset, mask in (('all_registered', np.ones(len(labels), dtype=bool)), ('development_excluded', keep)):
        result = summarize(predictions[:, :, mask], labels[mask], receivers[mask],
                           np.full(int(mask.sum()), 'date_unavailable'), MODES)
        for original, mode in zip(expected, MODES, strict=True):
            previous = original['results'][subset]['overall']['readouts']['fusion']
            current = result['overall']['readouts'][mode]
            for view in VIEWS:
                if previous[view]['correct'] != current[view]['correct']:
                    raise ValueError(f'Previously scored counts differ: {subset}/{mode}/{view}')
        results[subset] = result

    lines = ['# LoRa 两个已评分版本的事后同包对照', '',
             '两个模型及七景预测在读取真值前均已固定。此比较在历史结果曝光后开展，'
             '按接收机分层重采样物理包，七景共用同一抽样；训练种子和目标函数不同，'
             '差异不能单独归因于教师损失，也不作为权重选择或确认性盲测。', '']
    for subset, result in results.items():
        overall = result['overall']
        lines += [f'## {subset}（{overall["count"]} 个物理包）', '',
                  '| 场景 | 从头版 | 蒸馏版 | 改对 | 改错 | 差（百分点）及 95% 配对区间 |',
                  '| --- | ---: | ---: | ---: | ---: | --- |']
        for view in (*VIEWS, 'six_scene'):
            pair = overall['paired']['scratch'][view]
            ci = overall['paired_ci95_pp']['scratch'][view]
            key = 'six_scene_accuracy_percent' if view == 'six_scene' else view
            a, b = (overall['readouts'][mode][key] for mode in MODES)
            if view != 'six_scene':
                a, b = a['accuracy_percent'], b['accuracy_percent']
            lines.append(f'| {view} | {a:.4f}% | {b:.4f}% | {pair["repaired"]} | {pair["harmed"]} | '
                         f'{pair["difference_pp"]:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |')
        lines.append('')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', dict(status='ANALYZED', truth_last=True, posthoc=True,
                                    candidate_runs=dict(scratch=SCRATCH, distill=DISTILL),
                                    prior_exposure='Historical Full and prior development panels were exposed',
                                    target_feedback_to_weights=False, results=results))
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scratch', 'distill', 'dataset', 'exposure-file', 'scratch-scores', 'distill-scores', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    compare(**vars(parser.parse_args()))
