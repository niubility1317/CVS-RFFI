"""Fit a packet-dependent calibration of the R07 action separately from recovery."""

import argparse
import copy
from dataclasses import replace
from functools import partial
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_gain_subspace_score as blind
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as launch
from experiments.pamf_lora_main import unified_action_refinement as development
from experiments.pamf_lora_main import unified_classwise_formal as scheduler
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main import unified_terminal_innovation as previous
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_first_prior_realgain import spectrum, transport
from experiments.pamf_restoration.models import zero_output


RUN = '20261202-phase1-unified-source-action-calibration-s2026120201-r01'
MODULE = 'experiments.pamf_lora_main.unified_source_action_calibration'
STEPS, BANDS, PAD = 2400, 16, 8
AMPLITUDE_MAX, DELAY_MAX, PHASE_MAX, CURVATURE_MAX = 1.5, 2., math.pi/4, math.pi/6
PRIOR_LR, QUIET_LIMIT, QUIET_WEIGHT, ACTION_WEIGHT = 2e-5, 1.e-8, .5, 1.
PANEL = replace(development.PANEL, run_id=RUN, method='source_calibrated_r07',
                comparisons=('original_raw_protection', 'same_weights_nominal_r07'))


class PrecalibratedAction:
    """A0 composed with the reflected, cropped Fourier residual of the current packet."""
    def __init__(self, nominal, delta):
        self.nominal = nominal
        self.delta = delta

    def __call__(self, signal):
        reflected = torch.cat((signal[:, 1:PAD+1].flip(-1), signal, signal[:, -PAD-1:-1].flip(-1)), dim=-1)
        edit = torch.fft.ifft(self.delta*torch.fft.fft(reflected, norm='ortho'), norm='ortho')
        return self.nominal(signal+edit[:, PAD:-PAD])

    def adjoint(self, observed):
        prior = self.nominal.adjoint(observed)
        padded = F.pad(prior, (PAD, PAD))
        edit = torch.fft.ifft(self.delta.conj()*torch.fft.fft(padded, norm='ortho'), norm='ortho')
        far = prior.shape[-1]-PAD-1
        left = F.pad(edit[:, :PAD].flip(-1), (1, far))
        right = F.pad(edit[:, -PAD:].flip(-1), (far, 1))
        return prior+edit[:, PAD:-PAD]+left+right


def band_coherence(observed_spectrum, estimate):
    width = observed_spectrum.shape[-2]*observed_spectrum.shape[-1]
    predicted = spectrum(estimate, width).unflatten(-1, (BANDS, -1))
    joint = (observed_spectrum*predicted.conj()).mean(dim=(1, 3))
    norm = (observed_spectrum.abs().square().mean((1,3))*
            predicted.abs().square().mean((1,3))).clamp_min(1.e-12).sqrt()
    return joint/norm


class SourceActionCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(8,24,3,padding=1,padding_mode='circular'), nn.SiLU(),
                                     nn.Conv1d(24,16,3,padding=1,padding_mode='circular'), nn.SiLU())
        self.amplitude = zero_output(nn.Conv1d(16,1,1))
        self.phase = zero_output(nn.Linear(16,3))

    def forward(self, observed, coarse, real_reference, context, nominal):
        width = min(1024, observed.shape[-1])
        bands = spectrum(observed,width).unflatten(-1,(BANDS,-1))
        a = band_coherence(bands, nominal(coarse))
        b = band_coherence(bands, nominal(real_reference))
        features = torch.cat((context, torch.stack((a.real, a.imag, b.real, b.imag), dim=1)), dim=1)
        encoded = self.encoder(features)

        length = observed.shape[-1]+2*PAD
        log_amplitude = math.log(AMPLITUDE_MAX)*self.amplitude(encoded).tanh()
        amplitude = F.interpolate(log_amplitude, size=length, mode='linear', align_corners=False)[:, 0].exp()
        offset, delay, curvature = self.phase(encoded.mean(-1)).tanh().unbind(-1)
        freq = torch.fft.fftfreq(length, device=observed.device, dtype=observed.real.dtype)
        phase = (PHASE_MAX*offset[:, None] - 2*math.pi*DELAY_MAX*delay[:, None]*freq
                 + CURVATURE_MAX*curvature[:, None]*(2*freq).square())
        return torch.polar(amplitude, phase)-1.


def source_action_loss(action, delta, observed, clean, scale):
    normalized_clean = clean/scale
    power = packet_scale(observed).square()[:, 0]
    residual = (observed-action(normalized_clean)).abs().square().mean(-1)/power
    quiet = (observed-normalized_clean).abs().square().mean(-1)/power <= QUIET_LIMIT
    change = delta.abs().square().mean(-1)
    quiet_cost = (quiet*change).sum()/quiet.sum().clamp_min(1)
    return ACTION_WEIGHT*residual.log1p().mean()+QUIET_WEIGHT*quiet_cost+.01*change.mean()


class CalibratedMAPUpdate(nn.Module):
    def __init__(self, reference_prior):
        super().__init__()
        self.prior = copy.deepcopy(reference_prior).requires_grad_(True)
        self.gain = nn.ModuleDict(dict(calibration=SourceActionCalibration(), real=inline.spectral_gain_head()))

    def forward(self, frozen_tail, anchor, observed, scale, coarse, original, phase, local_reference,
                bands, variance, action, *, include_diagnostic=False, source_clean=None):
        delta = self.gain['calibration'](observed, coarse, local_reference, bands, action)
        # Keep identification of the action tied to the independently paired observation loss.
        solve_action = PrecalibratedAction(action,delta.detach() if source_clean is not None else delta)

        def finish(channel):
            first = wave.r17.prior(self.prior, observed, coarse, coarse, variance, channel)
            innovation = spectrum(first-local_reference,min(1024,observed.shape[-1]))
            first = first+inline.gain_edit(self.gain['real'],bands,innovation,observed)
            current = wave.r17.solve(observed, coarse, first, variance, channel)
            for prior in frozen_tail:
                current = wave.r17.stage(prior, observed, coarse, current, variance, channel)
            return transport(anchor, phase*(current-original), scale)

        result = finish(solve_action)
        if source_clean is not None:
            loss = source_action_loss(PrecalibratedAction(action,delta),delta,observed,source_clean,scale)
            return result, loss
        if include_diagnostic:
            return finish(action), result
        return result


def bind(rt, dataset):
    return wave.bind(rt,dataset,update_factory=CalibratedMAPUpdate)


def source_forward(model, clean, *encoded):
    return model.update(model.inherited.physical.priors[1:], *encoded, source_clean=clean)


def fixed_proof(dataset, *, commit):
    return dict(wave.fixed_proof(dataset),run_id=RUN,steps=STEPS,code_commit=commit,target_panel_seed=PANEL.seed,
                architecture='UnifiedCorrectiveMAP with source-only physical action calibration',
                action='R07 after reflected pre-action with sixteen real amplitude bands, phase, delay and dispersion',
                action_training='only paired source IQ loss, detached in the restoration/teacher path',
                action_amplitude_max=AMPLITUDE_MAX, action_delay_max_samples=DELAY_MAX,
                action_curvature_bound=CURVATURE_MAX, action_global_phase_bound=PHASE_MAX,
                action_quiet_weight=QUIET_WEIGHT, action_quiet_threshold=QUIET_LIMIT,
                clean_error_teacher=True, prior_lr=PRIOR_LR)


def runtime_for(path):
    rt = read(path)
    if rt['run_id']!=RUN or Path(rt['run_root'])!=Path(rt['project'])/'runs'/RUN or not rt.get('code_commit'):
        raise ValueError('Expected the registered source-calibration runtime')
    return rt


def worker(runtime, dataset, phase):
    rt = runtime_for(runtime)
    gpu = read(Path(rt['run_root'])/f'{phase}-{dataset}-worker.json')['gpu']
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu):
        raise ValueError('Wrong CUDA device for the registered worker')
    numerical_policy()
    proof = partial(fixed_proof, commit=rt['code_commit'])
    if phase=='fit':
        wave.dualview.fit(rt,dataset,binder=bind,encoder=wave.encode,proof_factory=proof,
                          pair_policy=wave.correctable.pair_policy, source_forward=source_forward,
                          decision_objective=previous.decision_objective,prior_lr=PRIOR_LR,steps=STEPS)
    else:
        wave.predict(rt,dataset,panel=PANEL,binder=bind,proof_factory=proof)


def dispatch(runtime):
    rt = runtime_for(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    flags = dict(run_id=RUN,target_truth_read=False)
    try:
        previous.run_stage(runtime,rt,root,'fit',run_id=RUN,module=MODULE)
        for dataset in base.ROWS:
            wave.check_fields(read(root/'source'/dataset/'fit.json'),fixed_proof(dataset,commit=rt['code_commit']),
                              'Expected both frozen source fits')
        previous.run_stage(runtime,rt,root,'predict',run_id=RUN,module=MODULE)
        for dataset in base.ROWS:
            wave.check_fields(read(root/dataset/'frozen.json'),dict(status='PREDICTIONS_FROZEN',dataset=dataset,
                target_truth_read=False,modes=list(base.modes(dataset,PANEL)),views=list(base.VIEWS)),
                'Expected both frozen blind matrices')
        scheduler.replace_state(root/'state.json',dict(flags,status=base.COMPLETE,datasets=list(base.ROWS),
                                                       views=list(base.VIEWS)))
    except Exception as error:
        scheduler.replace_state(root/'state.json',dict(flags,status='FAILED',error=str(error)))
        raise


def publish(repo,output,context,ssh_config):
    parents = (wave.PARENT,wave.ANCHOR,*PANEL.exclude_wisig_runs)
    launch.publish_pipeline(repo,output,context,ssh_config,scheduler.GPU_ORDER[0],RUN,MODULE,parents,fast_lora=True)


def score(root,dataset,reference,output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Use independent CPU truth-side scoring')
    ids, mats, marker = blind.frozen_pair(root,PANEL)[dataset]
    scorer = blind.score_lora if dataset=='lora' else blind.score_wisig
    result = scorer(ids,mats,reference,PANEL)
    result.update(prediction_cost=marker,data_scope='fixed previously exposed two-view development panel')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'scores.json',result)
    print('SOURCE_ACTION_CALIBRATION_INDEPENDENT_SCORE_COMPLETE',dataset,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action',required=True)
    sub.add_parser('dispatch').add_argument('runtime',type=Path)
    entry = sub.add_parser('worker')
    entry.add_argument('runtime',type=Path)
    entry.add_argument('dataset',choices=tuple(base.ROWS))
    entry.add_argument('phase',choices=('fit','predict'))
    upload = sub.add_parser('publish')
    for option in ('repo','output','context','ssh-config'):
        upload.add_argument('--'+option,type=Path,required=True)
    evaluate = sub.add_parser('score')
    evaluate.add_argument('--dataset',choices=tuple(base.ROWS),required=True)
    for option in ('root','reference','output'):
        evaluate.add_argument('--'+option,type=Path,required=True)
    args = vars(cli.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish,'score':score}[args.pop('action')](**args)


if __name__=='__main__':
    main()
