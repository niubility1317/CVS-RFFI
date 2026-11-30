"""Independently join labels after both solver-only target prediction sets are fixed."""

import argparse
import os
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_lora, score_wisig
from experiments.pamf_lora_main.dura_real_gain_pcg_run import COUNT, RX, SEEDS, VIEWS


def frozen(root, dataset):
    marker = read(root/'screen-frozen.json')
    panel = read(root/'panel.json')
    requirements = dict(status='PREDICTIONS_FROZEN', dataset=dataset, receiver=RX[dataset],
                        count=COUNT, views=list(VIEWS), target_truth_read=False, target_fitting=False)
    if any(marker.get(k) != value for k, value in requirements.items()):
        raise ValueError('Both views must be fixed before accessing truth')
    panel_fields = dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                        count=COUNT, seed=SEEDS[dataset]+2, historic_exposure=True)
    if any(panel.get(k) != value for k, value in panel_fields.items()):
        raise ValueError('Unexpected preregistered panel')
    with np.load(root/'screen.npz', allow_pickle=False) as archive:
        candidate = {view: archive[view].copy() for view in VIEWS}
        unit = {view: archive['unit_'+view].copy() for view in VIEWS}
    classes = 10 if dataset == 'lora' else 6
    for x in (*candidate.values(), *unit.values()):
        if x.shape != (COUNT,) or x.dtype != np.int16 or ((x < 0)|(x >= classes)).any():
            raise ValueError('Malformed fixed candidate or mechanism-control array')
    return panel, candidate, unit


def score(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Require an independent CPU-only truth-side process')
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, candidate, unit = frozen(args.screen, args.dataset)
    frozen(args.other_screen, 'wisig' if args.dataset == 'lora' else 'lora')
    compare = score_lora if args.dataset == 'lora' else score_wisig
    result = compare(args, panel, candidate, unit=unit)
    write(args.output, result)
    print('TARGET_SCREEN_SCORED', args.dataset, args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(RX), required=True)
    for name in ('screen', 'other-screen', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('control-root', 'historical-root', 'dataset-root', 'project'):
        parser.add_argument('--'+name, type=Path)
    score(parser.parse_args())
