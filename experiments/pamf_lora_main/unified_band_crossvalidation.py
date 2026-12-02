"""Validate a frozen native MAP correction against held-out packet blocks."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import subprocess
from time import sleep

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_gain_subspace_score as blind
from experiments.pamf_lora_main import shared_jointfailure_formal as formal
from experiments.pamf_lora_main import shared_learned_physical_gain as launch
from experiments.pamf_lora_main import unified_classwise_distillation as development
from experiments.pamf_lora_main import unified_classwise_formal as previous
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main.unified_guarded_map import saved_state
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-band-crossvalidation-s2026120201-r01'
MODULE = 'experiments.pamf_lora_main.unified_band_crossvalidation'
FIT_COMMIT = 'ead0ae5f7c5e8c4f644a9fe5ca3e85c455edab06'
UNRESTRICTED = 'unrestricted_classwise_4800'
PANEL = replace(development.PANEL, run_id=RUN, method='band_crossvalidated_map',
                comparisons=(UNRESTRICTED,))
BLOCKS, BANDS, MIN_SUPPORT = 4, 16, 3


def in_bands(iq):
    """B x time blocks x frequency bands x bins per band."""
    return torch.fft.fft(iq.unflatten(-1, (BLOCKS, -1)), norm='ortho').unflatten(-1, (BANDS, -1))


def crossvalidated_gain(cross, energy, variance):
    # Fit a real, nonnegative dose with one block omitted at a time.
    cross_sum = cross.sum(dim=1, keepdim=True)
    energy_sum = energy.sum(dim=1, keepdim=True)
    ridge = variance[:, None, None].clamp_min(1e-8)
    training_energy = (energy_sum-energy).clamp_min(0.)+ridge
    doses = ((cross_sum-cross)/training_energy).clamp(0., 1.)
    # Each dose is judged only on the block omitted from its fit.
    saved_energy = doses*(2.*cross-doses*energy)
    agree = (saved_energy>0.).sum(dim=1, keepdim=True)>=MIN_SUPPORT
    enough = saved_energy.sum(dim=1, keepdim=True)>ridge
    pooled = (cross_sum/(energy_sum+ridge)).clamp(0., 1.)
    return torch.where(agree & enough, pooled, 0.)


def supported_correction(anchor, proposal, observed, scale, phase, variance, action):
    """Check support in received coordinates and apply it in the underlying IQ."""
    base_iq = anchor*phase.conj()/scale
    delta = (proposal-anchor)*phase.conj()/scale
    residual = observed-action(base_iq)
    edit = action(delta)
    r, step = in_bands(residual), in_bands(edit)
    cross = (r.conj()*step).real.sum(dim=-1)
    energy = step.abs().square().sum(dim=-1)
    gains = crossvalidated_gain(cross, energy, variance)
    supported = in_bands(delta)*gains[..., None]
    filtered = torch.fft.ifft(supported.flatten(-2), norm='ortho').flatten(-2)

    # Recheck the actual edit because the FIR and image term mix these bands.
    predicted = action(filtered)
    improvement = (2.*(residual.conj()*predicted).real-predicted.abs().square()).sum(-1)
    if not bool((torch.isfinite(improvement) & torch.isfinite(variance) & (variance>0.)).all()):
        raise FloatingPointError('Invalid DURA variance or predicted observation improvement')
    use = gains.squeeze(1).gt(0.).any(-1) & (improvement>0.)
    return torch.where(use[:, None], anchor+scale*phase*filtered, anchor)


class CrossvalidatedMAP(nn.Module):
    def __init__(self, corrective):
        super().__init__()
        self.corrective = corrective

    def complex_readout(self, raw):
        encoded = self.corrective.prepare(raw)
        anchor, observed, scale, _, _, phase, _, _, variance, action = encoded
        return supported_correction(anchor, self.corrective.recover(*encoded), observed, scale,
                                    phase, variance, action)

    def forward(self, received):
        restored = self.complex_readout(wave.native_complex(received))
        return pair(restored) if received.ndim==3 else restored


def archived_classwise(project, dataset):
    root = project/'runs'/previous.RUN
    expected = dict(run_id=previous.RUN, status='ALL_FORMAL_PREDICTIONS_FROZEN',
                    source_steps=previous.STEPS, target_truth_read=False)
    wave.check_fields(read(root/'state.json'), expected, 'Expected the fixed full classwise predictions')

    ids, old, _ = blind.frozen_pair(project/'runs'/development.RUN, development.PANEL)[dataset]
    row = read(root/dataset/'complete.json')
    wave.check_fields(row, dict(status='PREDICTIONS_FROZEN', candidate=previous.RUN, truth_read=False,
        views=list(formal.VIEWS), modes=list(formal.modes_for(dataset))),
        'Expected same-contract frozen readouts')
    if dataset=='lora':
        folder = root/dataset/PANEL.lora_rx
        count, indices = formal.LORA_N, ids
    else:
        folder = root/dataset/PANEL.wisig_split
        count = formal.SPLITS[PANEL.wisig_split]
        ids_full = np.load(folder/'ids.npy', allow_pickle=False)
        if ids_full.shape!=(count,) or len(np.unique(ids_full))!=count:
            raise ValueError('Invalid full blind ID coverage')
        order = ids_full.argsort()
        sorted_indices = np.searchsorted(ids_full, ids, sorter=order)
        if (sorted_indices==count).any() or not np.array_equal(ids, ids_full[order[sorted_indices]]):
            raise ValueError('Development blind IDs differ from formal IDs')
        indices = order[sorted_indices]

    readouts = {}
    for view in base.VIEWS:
        values = np.load(folder/(view+'.npy'), allow_pickle=False)
        if values.shape!=(5, count) or values.dtype!=np.int16 or not np.array_equal(values[:4, indices],old[view][:4]):
            raise ValueError('Formal readouts do not use the exact development controls')
        readouts[view] = values[-1, indices]
    return previous.RUN, ids, {UNRESTRICTED:readouts}


@torch.no_grad()
def worker(runtime, dataset, phase):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if (rt['run_id']!=RUN or root!=project/'runs'/RUN or phase!='predict'
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(read(root/f'{dataset}-worker.json')['gpu'])):
        raise ValueError('Expected a registered prediction-only worker')
    numerical_policy()
    fit = project/'runs'/previous.RUN/'source'/dataset
    weights, proof = saved_state(fit, 'gain', 'fit.json', previous.training_proof(dataset, commit=FIT_COMMIT))
    packets, ids, reader, _, corrective, _ = wave.bind(rt, dataset)
    corrective.load_state_dict(weights, strict=True)
    model = CrossvalidatedMAP(corrective).eval().requires_grad_(False)
    paired = dataset=='wisig'

    def restore(iq):
        result = model(pair(iq) if paired else iq)
        return complex_iq(result) if paired else result

    sample = packets[np.asarray(ids[:2])]
    wave.measure(reader, lambda iq:(restore(iq),), sample, root/f'{dataset}-b1.json')
    print('CROSSVALIDATED_MAP_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' else None
    base.predict_on_panel(rt, dataset, PANEL, restore, reader, sample, 0, lora_code=lora_code,
                          archived_comparisons=archived_classwise(project, dataset))
    write(root/f'{dataset}-lineage.json', dict(candidate=RUN, classwise_run=previous.RUN,
          parent_commit=FIT_COMMIT, parent_training_steps=proof['steps'],
          native_length=proof['native_length'], inherited_params=proof['restore_parameters'],
          added_params=0, added_training_steps=0, added_pseudo_labels=0, target_truth_read=False))


def dispatch(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id']!=RUN or root!=project/'runs'/RUN or rt['gpu']!=previous.GPU_ORDER[0]:
        raise ValueError('Expected a new registered dual-dataset run')
    root.mkdir(exist_ok=False)
    marker = dict(run_id=RUN, target_truth_read=False)
    pending, active, gpus, failures = list(base.ROWS), {}, {}, {}
    try:
        while pending or active:
            for dataset, worker in list(active.items()):
                code = worker.poll()
                if code is not None:
                    del active[dataset]
                    if code:
                        failures[dataset] = code
            if failures and not active:
                raise RuntimeError(f'Prediction failed: {failures}')
            if pending and not failures:
                free = previous.eligible_gpus({gpus[dataset] for dataset in active})
                for dataset, gpu in zip(tuple(pending), free):
                    pending.remove(dataset)
                    gpus[dataset] = gpu
                    write(root/f'{dataset}-worker.json', dict(gpu=gpu))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
                    with (root/f'predict-{dataset}.log').open('x', encoding='utf-8') as log:
                        command = [rt['python'], '-u', '-m', MODULE, 'worker', str(runtime), dataset, 'predict']
                        active[dataset] = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                                           stdout=log, stderr=subprocess.STDOUT)
            if pending or active:
                workers = {name:dict(pid=process.pid, gpu=gpus[name]) for name,process in active.items()}
                status = 'PREDICTING' if active else 'WAIT_ELIGIBLE_GPU'
                previous.replace_state(root/'state.json', dict(marker, status=status, pending=pending,
                                       workers=workers, gpu_by_dataset=gpus))
                sleep(12)
        for dataset in base.ROWS:
            wave.check_fields(read(root/dataset/'frozen.json'),
                dict(status='PREDICTIONS_FROZEN', dataset=dataset, target_truth_read=False,
                     modes=list(base.modes(dataset, PANEL)), views=list(base.VIEWS)),
                'Expected both registered prediction workers to freeze their results')
        previous.replace_state(root/'state.json', dict(marker, status=base.COMPLETE,
                    datasets=list(base.ROWS), views=list(base.VIEWS), gpu_by_dataset=gpus))
    except Exception as error:
        previous.replace_state(root/'state.json', dict(marker, status='FAILED', error=str(error)))
        raise


def publish(repo, output, context, ssh_config):
    parents = (wave.PARENT, wave.ANCHOR, previous.RUN, development.RUN, *PANEL.exclude_wisig_runs)
    launch.publish_pipeline(repo, output, context, ssh_config, previous.GPU_ORDER[0], RUN, MODULE,
                            parents, fast_lora=True)


def score(root, dataset, reference, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Run independent score in a CPU process')
    ids, matrices, marker = blind.frozen_pair(root, PANEL)[dataset]
    evaluator = blind.score_lora if dataset=='lora' else blind.score_wisig
    result = evaluator(ids, matrices, reference, PANEL)
    result.update(prediction_cost=marker, data_scope='fixed previously exposed same-packet development panel')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', result)
    print('CROSSVALIDATED_MAP_INDEPENDENT_SCORE_COMPLETE', dataset, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    entry = commands.add_parser('worker')
    entry.add_argument('runtime', type=Path)
    entry.add_argument('dataset', choices=tuple(base.ROWS))
    entry.add_argument('phase', choices=('predict',))
    submission = commands.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        submission.add_argument('--'+option, type=Path, required=True)
    evaluation = commands.add_parser('score')
    evaluation.add_argument('--dataset', choices=tuple(base.ROWS), required=True)
    for option in ('root', 'reference', 'output'):
        evaluation.add_argument('--'+option, type=Path, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'publish':publish, 'score':score}[args.pop('command')](**args)


if __name__=='__main__':
    main()
