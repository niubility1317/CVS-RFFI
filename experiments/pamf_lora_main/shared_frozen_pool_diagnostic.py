"""Independent truth-side coverage of previously frozen restoration predictions."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_extended_parallel_score as routing


RUN = '20261130-phase1-shared-frozen-pool-diagnostic-s2026113019-r01'
MODULE = 'experiments.pamf_lora_main.shared_frozen_pool_diagnostic'
pair = routing.pair
BASE_POOL = ('direct', 'r17', 'real_gain')
SEED_MODELS = ('innovation', 'extended')


def aligned_rows(roots, dataset, partition):
    joined = []
    for view in pair.VIEWS:
        left, right = (np.load(root/dataset/partition/(view+'.npy'), allow_pickle=False)
                       for root in roots)
        if left.ndim != 2 or left.shape[0] != 5 or right.shape != left.shape:
            raise ValueError(f'Wrong registered prediction shape for {dataset}/{partition}/{view}')
        if left.dtype.kind not in 'iu' or right.dtype.kind not in 'iu' or not np.array_equal(left[:-1], right[:-1]):
            raise ValueError(f'Invalid or mismatched frozen controls for {dataset}/{partition}/{view}')
        joined.append(np.concatenate((left, right[-1:]), axis=0))
    return np.stack(joined)


def coverage(hits, anchor_index, strongest_index):
    anchor, strongest = hits[anchor_index], hits[strongest_index]
    base = np.logical_or.reduce(hits[:3])
    learned = np.logical_or.reduce(hits[4:])
    pool = base | learned
    return dict(packets=len(anchor), lawful_anchor=int(anchor.sum()), strongest_control=int(strongest.sum()),
                original_pool=int(base.sum()), expanded_pool=int(pool.sum()),
                additional_original=int((base & ~anchor).sum()),
                additional_learned=int((learned & ~base).sum()),
                uncovered_strongest=int((strongest & ~pool).sum()),
                pool_right_strongest_wrong=int((pool & ~strongest).sum()),
                no_candidate_correct=int((~pool).sum()))


def cover_group(hits, anchor, strongest):
    views = {v: coverage(hits[i], anchor, strongest) for i, v in enumerate(pair.VIEWS)}
    views['six_scene'] = {k: sum(views[v][k] for v in pair.VIEWS if v != 'clean')
                          for k in views['clean']}
    return views


def write_diagnostic(dataset, predictions, labels, receivers, days, holdout, scores, output):
    if not holdout.any():
        raise ValueError('Expected the registered nonempty development-excluded subset')
    control = pair.formal.modes_for(dataset)[3]
    modes = (*BASE_POOL, control, *SEED_MODELS)
    anchor = modes.index('real_gain' if dataset == 'lora' else 'r17')
    strongest = modes.index('real_gain' if dataset == 'lora' else 'dura_v1')
    result = {}
    lines = [f'# {dataset} 冻结分支的同包纠错上限', '',
             '已曝光正式样本的独立评分后诊断。任一路正确由真值确定，表示该固定组合的事后上限。'
             'WiSig DURA v1 在此为比较参照。输入、R17、实增益构成原有分支，新增池加入两套从头训练融合预测。', '']
    for subset, mask in (('all_registered', np.ones(len(labels), dtype=bool)),
                         ('development_excluded', holdout)):
        hits = predictions[:, :, mask] == labels[mask]
        for candidate, proof in zip(SEED_MODELS, scores, strict=True):
            readouts = proof['results'][subset]['overall']['readouts']
            for mode in (*modes[:4], candidate):
                row = readouts['fusion' if mode == candidate else mode]
                for i, view in enumerate(pair.VIEWS):
                    if row[view]['count'] != int(mask.sum()) or row[view]['correct'] != int(hits[i, modes.index(mode)].sum()):
                        raise ValueError(f'Independent score mismatch for {dataset}/{subset}/{mode}/{view}')
        overall = cover_group(hits, anchor, strongest)
        by = {}
        for key, values in (('receiver', receivers), ('transmitter', labels), ('day', days)):
            group = values[mask]
            by[key] = {str(value): cover_group(hits[:, :, group == value], anchor, strongest)
                       for value in np.unique(group)}
        result[subset] = dict(overall=overall, by=by)
        lines += [f'## {subset}', '',
                  '| 场景 | 包或包景数 | 合规锚点正确 | 较强对照正确 | 原有分支任一正确 | 含融合任一正确 | 融合独有纠错 | 较强对照正确而池外 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for view, row in overall.items():
            lines.append('| '+view+' | '+' | '.join(str(row[k]) for k in
                         ('packets','lawful_anchor','strongest_control','original_pool','expanded_pool',
                          'additional_learned','uncovered_strongest'))+' |')
        lines.append('')
    lines.append('逐接收机、发射机及日期见 [诊断数据](scores.json)。')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', dict(status='ANALYZED', dataset=dataset, truth_last=True, posthoc=True,
          lawful_anchor=modes[anchor], strongest_control=modes[strongest], base_pool=list(BASE_POOL),
          expanded_pool=[*BASE_POOL, *SEED_MODELS], target_feedback_to_weights=False,
          prior_exposure=scores[0]['prior_exposure'], results=result))
    with (output/'report.md').open('x', encoding='utf-8') as f:
        f.write('\n'.join(lines)+'\n')
    print('FROZEN_POOL_DIAGNOSTIC_COMPLETE', dataset, flush=True)


@contextmanager
def diagnostic_scope():
    original = pair.paired_rows, pair.save_report
    try:
        pair.paired_rows, pair.save_report = aligned_rows, write_diagnostic
        yield
    finally:
        pair.paired_rows, pair.save_report = original


def dispatch(runtime):
    rt = read(runtime)
    output = routing.require_run(rt, RUN)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    with diagnostic_scope():
        routing.compare('pair-wisig', output, project=Path(rt['project']), exposure_file=Path(rt['exposure_file']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    local = actions.add_parser('lora')
    for name in ('dataset','exposure-file','output','innovation-score-root','extended-score-root'):
        local.add_argument('--'+name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(**args)
    else:
        with diagnostic_scope():
            routing.compare('pair-lora', **args)
