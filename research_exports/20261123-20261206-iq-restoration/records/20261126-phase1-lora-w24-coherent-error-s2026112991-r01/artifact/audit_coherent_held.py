"""Recompute both fixed models on the same unlabeled U_s holdout."""

import importlib
import json
from pathlib import Path

import torch

from experiments import pamf_lora_main
from experiments.cric_dura_comparison.io import read, tensor


def main():
    project = Path.cwd().parent.parent
    run = '20261126-phase1-lora-w24-coherent-error-s2026112991-r01'
    release = project / 'releases' / f'{run}-release'
    rt = read(release / 'runtime.json')
    root = Path(rt['run_root'])
    state = read(root / 'state.json')['status']
    if rt['third_prior'] != 'coherent-error' or state not in (
        'SOURCE_SCORED', 'FORMAL_PREDICTING', 'PREDICTIONS_FROZEN'
    ):
        raise ValueError('Expected a frozen and scored source-only candidate')
    pamf_lora_main.__path__.append(str(release / 'experiments' / 'pamf_lora_main'))
    from experiments.pamf_lora_main.runner import activate
    from experiments.pamf_lora_main.w24_first_direction import objective_for
    from experiments.pamf_lora_main.w24_third_prior import load_candidate, source_recipe
    from experiments.pamf_lora_main.w24_wide_transfer import load_restorer, training_runtime

    activate(rt)
    source = Path(rt['source_root'])
    contract = read(source / 'contract.json')
    _, tracker, _, _ = load_restorer(*training_runtime(rt), contract, 'cpu')
    training = importlib.import_module('lora_wide_dura_archive.dura_w24_train')
    model_code = importlib.import_module('lora_wide_dura_archive.dura_w24_model')
    archive = importlib.import_module('lora_wide_dura_archive.channel_blind_source')
    iq, rx, _, _ = training.source_role(source, contract, 'U_s')
    _, _, held_idx = archive.partition(rx, fit=4000)
    held = tensor(iq[held_idx].view('float32'), 'cpu').view(torch.complex64)
    if len(held) != 500:
        raise ValueError('Unexpected U_s holdout size')
    values = {}
    for arm in ('coherent_control', 'coherent_error'):
        model, checkpoint = load_candidate(root, contract, 'cpu', arm)
        with torch.no_grad():
            costs = archive.held_waveform(model, tracker, held, objective_for(model_code, output_bias=True),
                                          source_recipe(training, arm), checkpoint['steps'], receiver_batches=True)
        values[arm] = dict(half_waveform=costs[3], coherent_error=costs[-1])
    print(json.dumps(dict(held_u=len(held), held_seed=archive.SEED + 5, target_reads=0,
                          label_reads=0, F_reads=0, metrics=values)))


if __name__ == '__main__':
    main()
