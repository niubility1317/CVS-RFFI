"""Add a measurement-derived complementary direction to the terminal MAP prior."""

import argparse
import copy
from dataclasses import replace
from functools import partial
import math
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
from experiments.pamf_lora_main import shared_learned_physical_gain as launch
from experiments.pamf_lora_main import shared_terminal_prior_gain as terminal
from experiments.pamf_lora_main import unified_classwise_distillation as teacher_loss
from experiments.pamf_lora_main import unified_classwise_formal as scheduler
from experiments.pamf_lora_main import unified_compound_views as development
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_first_prior_realgain import band_power, spectrum, transport
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


RUN = '20261202-phase1-unified-terminal-innovation-s2026120201-r01'
MODULE = 'experiments.pamf_lora_main.unified_terminal_innovation'
STEPS, BANDS = 2400, 16
PANEL = replace(development.PANEL, run_id=RUN, method='terminal_measurement_innovation',
                comparisons=('without_innovation',))


def complementary_spectrum(measured, existing):
    """Remove the shared real direction across the bins and blocks of each band."""
    frame = measured.unflatten(-1, (BANDS, -1))
    basis = existing.unflatten(-1, (BANDS, -1))
    dot = (frame*basis.conj()).real.sum(dim=(1, 3), keepdim=True)
    energy = basis.abs().square().sum(dim=(1, 3), keepdim=True)
    coefficient = torch.where(energy>1.e-12, dot/energy.clamp_min(1.e-12), 0.)
    return (frame-coefficient*basis).flatten(-2)


def bounded_direction(innovation, observed_scale):
    power = innovation.abs().square().mean(dim=(1, 2), keepdim=True)
    limit = .5*observed_scale[:, :, None]
    return innovation*(limit/power.clamp_min(1.e-12).sqrt()).clamp_max(1.)


class TerminalInnovationGain(nn.Module):
    def __init__(self, reference_prior):
        super().__init__()
        self.prior = copy.deepcopy(reference_prior).requires_grad_(True)
        self.gain = nn.Sequential(
            nn.Conv1d(6, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(16, 2, 1)),
        )

    def forward(self, anchor, observed, scale, coarse, middle, original, phase, features, variance,
                real_difference, complementary, action, *, include_diagnostic=False):
        native = terminal.r17.prior(self.prior, observed, coarse, middle, variance, action)
        coefficient = self.gain(features).tanh().repeat_interleave(real_difference.shape[-1]//BANDS, dim=-1)
        native_update = torch.expm1(math.log(1.5)*coefficient[:, :1])*real_difference
        physical_update = .5*coefficient[:, 1:]*complementary

        def finish(edit):
            proposal = native+torch.fft.ifft(edit, norm='ortho').flatten(-2)
            solved = terminal.r17.solve(observed, middle, proposal, variance, action)
            return transport(anchor, phase*(solved-original), scale)

        result = finish(native_update+physical_update)
        if include_diagnostic:
            return finish(native_update), result
        return result


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, scale, coarse, middle, original_prior, original, real, variance, action = (
        prepare(received, include_terminal_prior=True))
    phase, real_reference, context = terminal.inline.anchor_features(
        anchor, observed, scale, coarse, original, real, variance)
    width = min(observed.shape[-1], 1024)
    difference = spectrum(real_reference-original_prior, width)
    innovation = action.adjoint(observed-action(original_prior))
    observed_scale = packet_scale(observed)
    complementary = bounded_direction(complementary_spectrum(spectrum(innovation, width), difference),
                                      observed_scale)
    packet_power = observed_scale.square()
    features = torch.cat((context, band_power(difference, packet_power)[:, None],
                          band_power(complementary, packet_power)[:, None]), dim=1)
    return (anchor, observed, scale, coarse, middle, original, phase, features, variance,
            difference, complementary, action)


class NativeTerminalInnovation(nn.Module):
    def __init__(self, prepare, update):
        super().__init__()
        self.prepare = prepare
        self.update = update

    def forward(self, received, *, include_diagnostic=False):
        raw = wave.native_complex(received)
        restored = self.update(*encode(raw, self.prepare), include_diagnostic=include_diagnostic)
        if received.ndim==2:
            return restored
        if include_diagnostic:
            return tuple(pair(iq) for iq in restored)
        return pair(restored)


def bind(rt, dataset):
    packets, ids = terminal.source_data(rt, dataset)
    reader = terminal.source_teacher(rt, dataset)
    cores, prepare, _ = terminal.r17.load_backbone(Path(rt['project']), dataset)
    update = TerminalInnovationGain(cores[-1]).to(terminal.DEVICE)
    return packets, ids, reader, prepare, update, update


def decision_objective(logits, clean_teacher, anchors, labels, accepted, baseline, quiet):
    # A high-confidence clean source packet also supplies a repair label when its anchor is wrong.
    return teacher_loss.source_decision_loss(logits, clean_teacher, anchors, labels, accepted, baseline,
                                             torch.zeros_like(quiet))


def fixed_proof(dataset, *, commit):
    return dict(terminal.fixed_proof(dataset), run_id=RUN, steps=STEPS, code_commit=commit,
                target_panel_seed=PANEL.seed, architecture='NativeTerminalInnovation',
                spectral_direction='terminal prior-to-real gain difference and orthogonal adjoint residual',
                frequency_bands=BANDS, maximum_adjoint_direction_rms_ratio=.5,
                clean_error_teacher=True, decision_weight=teacher_loss.WEIGHT,
                decision_temperature=teacher_loss.TEMPERATURE,
                decision_group_temperature=teacher_loss.GROUP_TEMPERATURE)


@torch.no_grad()
def predict(rt, dataset, proof_factory):
    root = Path(rt['run_root'])
    for other in base.ROWS:
        wave.check_fields(read(root/'source'/other/'fit.json'), proof_factory(other),
                          'Both fixed source-trained rows must freeze before target prediction')
    folder = root/'source'/dataset
    proof = read(folder/'fit.json')
    saved = torch.load(folder/'gain.pt', map_location='cpu', weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Mismatched terminal innovation checkpoint')
    packets, ids, reader, prepare, update, _ = bind(rt, dataset)
    update.load_state_dict(saved['weights'], strict=True)
    model = NativeTerminalInnovation(prepare, update).eval().requires_grad_(False)

    def restore(raw, *, diagnostic=True):
        input_iq = pair(raw) if dataset=='wisig' else raw
        result = model(input_iq, include_diagnostic=diagnostic)
        readouts = result if diagnostic else (result,)
        return tuple(complex_iq(iq) for iq in readouts) if dataset=='wisig' else readouts

    sample = packets[np.asarray(ids[:2])]
    wave.measure(reader, lambda iq:restore(iq, diagnostic=False), sample, folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt, dataset, PANEL, restore, reader, sample, proof['params'], lora_code=lora_code)


def runtime_for(path):
    rt = read(path)
    if (rt['run_id']!=RUN or Path(rt['run_root'])!=Path(rt['project'])/'runs'/RUN
            or not rt.get('code_commit')):
        raise ValueError('Expected the registered terminal innovation run')
    return rt


def worker(runtime, dataset, phase):
    rt = runtime_for(runtime)
    root = Path(rt['run_root'])
    gpu = read(root/f'{phase}-{dataset}-worker.json')['gpu']
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu):
        raise ValueError('Wrong CUDA assignment for the registered worker')
    numerical_policy()
    proof = partial(fixed_proof, commit=rt['code_commit'])
    if phase=='fit':
        terminal.dualview.fit(rt, dataset, binder=bind, encoder=encode, proof_factory=proof,
                              pair_policy=wave.correctable.pair_policy,
                              decision_objective=decision_objective, steps=STEPS)
    else:
        predict(rt, dataset, proof)


def run_stage(runtime, rt, root, phase, *, run_id=RUN, module=MODULE):
    pending, active, gpu_map, failed = list(base.ROWS), {}, {}, {}
    while pending or active:
        for dataset, process in list(active.items()):
            status = process.poll()
            if status is not None:
                del active[dataset]
                if status:
                    failed[dataset] = status
        if failed and not active:
            raise RuntimeError(f'{phase} worker failure: {failed}')
        if pending and not failed:
            available = scheduler.eligible_gpus({gpu_map[key] for key in active})
            for dataset, gpu in zip(tuple(pending), available):
                pending.remove(dataset)
                gpu_map[dataset] = gpu
                write(root/f'{phase}-{dataset}-worker.json', dict(gpu=gpu))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
                command = [rt['python'], '-u', '-m', module, 'worker', str(runtime), dataset, phase]
                with (root/f'{phase}-{dataset}.log').open('x', encoding='utf-8') as stream:
                    active[dataset] = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                                       stdout=stream, stderr=subprocess.STDOUT)
        if pending or active:
            state = dict(run_id=run_id, target_truth_read=False, phase=phase,
                         status='RUNNING' if active else 'WAIT_ELIGIBLE_GPU',
                         pending=pending, gpu_by_dataset=gpu_map,
                         workers={key:dict(pid=proc.pid, gpu=gpu_map[key]) for key,proc in active.items()})
            scheduler.replace_state(root/'state.json', state)
            sleep(12)


def dispatch(runtime):
    rt = runtime_for(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    flags = dict(run_id=RUN, target_truth_read=False)
    try:
        run_stage(runtime, rt, root, 'fit')
        for dataset in base.ROWS:
            proof = read(root/'source'/dataset/'fit.json')
            wave.check_fields(proof, fixed_proof(dataset, commit=rt['code_commit']),
                              'Incomplete registered source fit')
        run_stage(runtime, rt, root, 'predict')
        for dataset in base.ROWS:
            wave.check_fields(read(root/dataset/'frozen.json'), dict(status='PREDICTIONS_FROZEN',
                dataset=dataset, modes=list(base.modes(dataset, PANEL)), target_truth_read=False),
                'Incomplete registered predictions')
        scheduler.replace_state(root/'state.json', dict(flags,status=base.COMPLETE,
                                                         datasets=list(base.ROWS), views=list(base.VIEWS)))
    except Exception as error:
        scheduler.replace_state(root/'state.json', dict(flags,status='FAILED',error=str(error)))
        raise


def publish(repo, output, context, ssh_config):
    launch.publish_pipeline(repo, output, context, ssh_config, scheduler.GPU_ORDER[0], RUN, MODULE,
                            PANEL.exclude_wisig_runs, fast_lora=True)


def score(root, dataset, reference, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Use an independent CPU score process')
    ids, matrices, marker = blind.frozen_pair(root, PANEL)[dataset]
    scorer = blind.score_lora if dataset=='lora' else blind.score_wisig
    result = scorer(ids, matrices, reference, PANEL)
    result.update(prediction_cost=marker, data_scope='fixed previously exposed two-view development panel')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', result)
    print('TERMINAL_INNOVATION_INDEPENDENT_SCORE_COMPLETE', dataset, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    entry = commands.add_parser('worker')
    entry.add_argument('runtime', type=Path)
    entry.add_argument('dataset', choices=tuple(base.ROWS))
    entry.add_argument('phase', choices=('fit', 'predict'))
    submit = commands.add_parser('publish')
    for option in ('repo','output','context','ssh-config'):
        submit.add_argument('--'+option,type=Path,required=True)
    evaluate = commands.add_parser('score')
    for option in ('root','reference','output'):
        evaluate.add_argument('--'+option,type=Path,required=True)
    evaluate.add_argument('--dataset', choices=tuple(base.ROWS), required=True)
    args = vars(cli.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish,'score':score}[args.pop('action')](**args)


if __name__=='__main__':
    main()
