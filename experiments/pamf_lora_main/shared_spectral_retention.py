"""Train one bounded IQ update around each lawful frozen recovery anchor."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
from time import monotonic, sleep

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_trajectory_pilot_predict as pilot
from experiments.pamf_lora_main import shared_trajectory_pilot_score as scoring
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, LORA_ACTION, LORA_GAIN, WISIG_CACHE, WISIG_PACKET, WISIG_PARENT,
    as_complex, lora_models, wisig_models, wisig_real_prior,
)
from experiments.pamf_lora_main.dura_real_gain_screen import load_gain, packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher, teacher_kl
from experiments.pamf_lora_main.shared_protected_anchor_pilot import final_screen
from experiments.pamf_lora_main.w24_native_dura import source_pair


RUN = '20261130-phase1-shared-spectral-retention-train-s2026113031-r01'
SCREEN = '20261130-phase1-shared-spectral-retention-pilot-s2026113031-r01'
MODULE = 'experiments.pamf_lora_main.shared_spectral_retention'
REAL_GAIN_RUN = '20261128-phase1-dura-realgain-crossdata-s2026112845-r02'
SEED, SIM_SEED, DATA_SEED = 2026113031, 2026113032, 2026113033
STEPS, BATCH = 1200, {'lora': 4, 'wisig': 16}
WIDTH = {8192: 1024, 256: 256}
RADIUS, GAIN_LIMIT = .125, .25
MIN_CONFIDENCE, REPAIR_MARGIN, RETAIN_MARGIN = .95, .10, .02
EXITS = ('anchor', 'proposal', 'final')
ANCHOR = {'lora': 'real_gain', 'wisig': 'r17'}
PROPOSAL = {'lora': 'r17', 'wisig': 'real_gain'}


class SpectralRetention(nn.Module):
    """Use real radial and tangential gains along the observed restoration difference."""

    def __init__(self, *, measured_direction=False):
        super().__init__()
        self.gain = nn.Sequential(nn.Conv1d(6, 24, 5, padding=2), nn.SiLU(),
                                  nn.Conv1d(24, 24, 3, padding=1), nn.SiLU(),
                                  nn.Conv1d(24, 2, 3, padding=1))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)
        self.measured_gain = None
        if measured_direction:
            self.measured_gain = nn.Sequential(nn.Conv1d(8, 24, 5, padding=2), nn.SiLU(),
                                               nn.Conv1d(24, 24, 3, padding=1), nn.SiLU(),
                                               nn.Conv1d(24, 2, 3, padding=1))
            nn.init.zeros_(self.measured_gain[-1].weight)
            nn.init.zeros_(self.measured_gain[-1].bias)

    def measured_update(self, received, anchor, y, a, p, axis, scale, features):
        overlap = (anchor.conj() * received).sum(-1, keepdim=True)
        amplitude = overlap.abs()
        phase = torch.where(amplitude > 1e-8, overlap.conj() / amplitude.clamp_min(1e-8),
                            torch.ones_like(overlap)).unsqueeze(-1)
        proposal = p - a
        received_residual = y * phase - a
        projection = (proposal.conj() * received_residual).sum(-1, keepdim=True)
        energy = proposal.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
        extra = (received_residual - proposal * (projection / energy)) * axis.conj()
        extra_features = torch.stack((extra.real / scale, extra.imag / scale), dim=-2).clamp(-8, 8)
        inputs = torch.cat((features, extra_features), dim=-2).flatten(0, 1)
        gains = GAIN_LIMIT * self.measured_gain(inputs).tanh()
        radial, tangent = gains.reshape(*a.shape[:-1], 2, a.shape[-1]).unbind(-2)
        return torch.complex(radial * extra.real, tangent * extra.imag) * axis

    def forward(self, received, anchor, proposal):
        width = WIDTH[anchor.shape[-1]]
        overlap = (anchor.conj() * proposal).sum(-1, keepdim=True)
        amplitude = overlap.abs()
        align = torch.where(amplitude > 1e-8, overlap.conj() / amplitude.clamp_min(1e-8),
                            torch.ones_like(overlap))
        y, a, p = (torch.fft.fft(wave.unflatten(-1, (-1, width)), norm='ortho')
                   for wave in (received, anchor, proposal * align))
        axis = a / a.abs().clamp_min(1e-8)
        innovation = (p - a) * axis.conj()
        scale = packet_scale(anchor).unsqueeze(-1)
        reference = (y * axis.conj()).real / scale
        features = torch.stack((torch.log1p(y.abs() / scale), torch.log1p(a.abs() / scale),
                                torch.log1p(p.abs() / scale), innovation.real / scale,
                                innovation.imag / scale, reference), dim=-2).clamp(-8, 8)
        gains = GAIN_LIMIT * self.gain(features.flatten(0, 1)).tanh()
        radial, tangent = gains.reshape(*a.shape[:-1], 2, width).unbind(-2)
        correction = torch.complex(radial * innovation.real, tangent * innovation.imag) * axis
        if self.measured_gain is not None:
            correction = correction + self.measured_update(received, anchor, y, a, p, axis, scale, features)
        correction = torch.fft.ifft(correction, norm='ortho').flatten(-2)
        limit = (RADIUS * packet_scale(anchor) / packet_scale(correction)).clamp_max(1)
        return anchor + correction * limit


def experts(rt, dataset):
    project = Path(rt['project'])
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint
        from experiments.pamf_lora_main import w24_native_training as native

        _, _, real = lora_models(project, waveform_only=True)
        fit = read(project/'runs'/LORA_GAIN/'frequency_inphase_native'/'fit-inputs.json')
        contract = joint.source_contract(Path(fit['source_root']))
        physical = native.dura_model(project/'runs'/LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)
        return lambda y: (real(y), physical(y))
    if dataset != 'wisig':
        raise ValueError('Expected the registered recovery dataset')
    _, _, physical = wisig_models(project, rt['frozen_sources'])
    prior = wisig_real_prior(project)
    real = load_gain(project/'runs'/REAL_GAIN_RUN, dataset, real=True)

    def restore(y):
        rms = packet_scale(y)
        incoming, estimate, scale = prior(y / rms)
        proposal = ((estimate + real(incoming, estimate)) * scale).flatten(-2) * rms
        return physical(y)[0], proposal

    return restore


def margin(logits, label):
    selected = F.one_hot(label, num_classes=logits.shape[-1]).bool()
    return logits.gather(1, label[:, None]).squeeze(1) - logits.masked_fill(selected, -torch.inf).amax(1)


def objective(model, branches, teacher, clean, first, second, *, identity_check=False,
              clean_references=None, waveform_teacher=None):
    batch = len(clean)
    received = torch.cat((first, second, clean))
    with torch.no_grad():
        anchor, proposal = branches(received)
        clean_logits = teacher(clean)
        confidence, label = clean_logits.softmax(-1).max(-1)
        eligible = confidence.ge(MIN_CONFIDENCE).repeat(2)
        labels = label.repeat(2)
        anchor_logits = teacher(anchor)
        retained = eligible & anchor_logits[:2*batch].argmax(1).eq(labels)
        repairable = eligible & ~retained
        base_margin = margin(anchor_logits[:2*batch], labels)

    outcome = model(received, anchor, proposal)
    if identity_check and not torch.equal(outcome, anchor):
        raise ValueError('The newly initialized gain must preserve the frozen anchor exactly')
    logits = teacher(outcome)
    candidate_margin = margin(logits[:2*batch], labels)
    retention = (F.relu(base_margin + RETAIN_MARGIN - candidate_margin) * retained).reshape(2, batch)
    # Penalize the worse of the two independent views of each source packet.
    retention = retention.amax(0).sum() / retained.reshape(2, batch).any(0).sum().clamp_min(1)
    repair = (F.relu(REPAIR_MARGIN - candidate_margin) * repairable).sum() / repairable.sum().clamp_min(1)
    clean_energy = ((outcome[-batch:] - anchor[-batch:]) / packet_scale(anchor[-batch:])).abs().square().mean()
    clean_keep = teacher_kl(anchor_logits[-batch:], logits[-batch:]) + clean_energy
    coverage = torch.stack((eligible.sum(), retained.sum(), repairable.sum()))
    loss = 2 * retention + repair + clean_keep
    if waveform_teacher is not None:
        guidance, accepted = waveform_teacher(teacher, torch.cat(clean_references), anchor[:2*batch],
                                               outcome[:2*batch], labels, repairable, base_margin)
        loss = loss + guidance
        coverage = torch.cat((coverage, accepted.reshape(1)))
    return loss, coverage


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, steps=STEPS, batch=BATCH[dataset],
                seed=SEED, simulation_seed=SIM_SEED, data_seed=DATA_SEED, source_role='U_s',
                source_views='two independent generic received and one normalized clean per packet',
                pseudo_confidence=MIN_CONFIDENCE, classifier='W24 E104' if dataset == 'lora' else 'Tri-SIG-TIME SSL F0',
                anchor=ANCHOR[dataset], proposal=PROPOSAL[dataset], radius=RADIUS, gain_limit=GAIN_LIMIT,
                architecture=SpectralRetention.__name__, retention_margin=RETAIN_MARGIN, repair_margin=REPAIR_MARGIN,
                retain_weight=2., repair_weight=1., clean_weight=1., update_selection='fixed final step',
                TX_reads=0, V_reads=0, target_reads=0)


def fit(runtime, dataset):
    rt = read(runtime)
    if (rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') not in
            {str(gpu) for gpu in rt['allowed_gpus']}):
        raise ValueError('Expected registered source run and GPU')
    packets, ids = source.source_data(rt, dataset)
    branches, teacher = experts(rt, dataset), source_teacher(rt, dataset)
    torch.manual_seed(SEED)
    generator = torch.Generator(device=DEVICE).manual_seed(SIM_SEED)
    shuffle = np.random.default_rng(DATA_SEED)
    model = SpectralRetention().to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    counts = None
    seen = set()
    start = monotonic()
    for step in range(1, STEPS + 1):
        sample = shuffle.choice(ids, BATCH[dataset], replace=False)
        seen.update(sample.tolist())
        raw = as_complex(packets[sample])
        clean = raw / packet_scale(raw)
        (ref_first, first, *_), (ref_second, second, *_) = (source_pair(raw, generator) for _ in range(2))
        optimizer.zero_grad(set_to_none=True)
        loss, coverage = objective(model, branches, teacher, clean, first, second, identity_check=step == 1,
                                   clean_references=(ref_first, ref_second))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step == 1 and not bool(norm > 0)):
            raise FloatingPointError('Source training smoke requires a finite loss and nonzero update gradient')
        if step == 1:
            print('SPECTRAL_RETENTION_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        counts = coverage if counts is None else counts + coverage
        if step == 1 or step % 50 == 0:
            print('SPECTRAL_RETENTION_TRAIN', dataset, step, float(loss.detach()), *counts.tolist(), flush=True)
    torch.cuda.synchronize()
    pseudo_views, retained_views, repair_views, *guidance_counts = counts.tolist()
    proof = dict(fixed_proof(dataset), source_u_pool=len(ids), source_u_unique=len(seen),
                 source_u_exposures=STEPS*BATCH[dataset], pseudo_views=pseudo_views,
                 retained_reference_views=retained_views, repair_reference_views=repair_views,
                 parameters=sum(p.numel() for p in model.parameters()), seconds=monotonic()-start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if guidance_counts:
        proof['accepted_waveform_teacher_views'] = guidance_counts[0]
    folder = Path(rt['run_root'])/dataset
    with (folder/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(folder/'fit.json', proof)


def load_frozen(rt, project, dataset):
    root = project/'runs'/RUN
    if read(root/'state.json')['status'] != 'SOURCE_FROZEN':
        raise ValueError('The source run must freeze before opening observations')
    folder = root/dataset
    record = read(folder/'fit.json')
    state = torch.load(folder/'model.pt', map_location=DEVICE, weights_only=True)
    if state['proof'] != record or any(record.get(k) != v for k, v in fixed_proof(dataset).items()):
        raise ValueError('Wrong spectral retention source checkpoint')
    model = SpectralRetention().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True)
    branches = experts(rt, dataset)

    def restore(received, *, return_trajectory=False):
        anchor, proposal = branches(received)
        final = model(received, anchor, proposal)
        return dict(raw=received, anchor=anchor, proposal=proposal, final=final) if return_trajectory else final

    return restore


@contextmanager
def screening_scope(rt=None):
    settings = dict(RUN=SCREEN, MODULE=MODULE, EXIT_MODES=EXITS, CANDIDATE_SEED=SEED,
                    CANDIDATE_RUNS=dict.fromkeys(BATCH, RUN),
                    load_candidate=lambda project, dataset: load_frozen(rt, project, dataset))
    previous = {key: getattr(pilot, key) for key in settings}
    summarize = scoring.summarize

    def summary(dataset, *args):
        result = summarize(dataset, *args)
        result['final_screen'] = final_screen(result, dataset)
        return result

    try:
        for key, value in settings.items():
            setattr(pilot, key, value)
        scoring.summarize = summary
        yield
    finally:
        scoring.summarize = summarize
        for key, value in previous.items():
            setattr(pilot, key, value)


def dispatch(runtime):
    rt = read(runtime)
    if Path(rt['run_root']) != Path(rt['project'])/'runs'/rt['run_id']:
        raise ValueError('Expected the registered immutable run root')
    if rt['run_id'] == RUN:
        if len(rt['allowed_gpus']) != 2 or len(set(rt['allowed_gpus'])) != 2:
            raise ValueError('Expected one independently registered GPU per dataset')
        return source.dispatch(runtime, worker_module=MODULE, success_status='SOURCE_FROZEN')
    if rt['run_id'] != SCREEN:
        raise ValueError('Unknown spectral retention stage')
    source_state = Path(rt['project'])/'runs'/RUN/'state.json'
    deadline = monotonic() + 12*3600
    print('WAIT_SPECTRAL_RETENTION_SOURCE_FROZEN', flush=True)
    while monotonic() < deadline:
        try:
            status = read(source_state)['status']
        except (FileNotFoundError, json.JSONDecodeError):
            status = None
        if status == 'FAILED':
            raise RuntimeError('The registered source run failed')
        if status == 'SOURCE_FROZEN':
            with screening_scope(rt):
                return pilot.dispatch(runtime)
        sleep(30)
    raise TimeoutError('The registered source run did not freeze')


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] == RUN:
        return fit(runtime, dataset)
    with screening_scope(rt):
        return pilot.worker(runtime, dataset)


def publish(repo, output, context, ssh_config, stage, gpus):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run = RUN if stage == 'train' else SCREEN
    if len(gpus) != (2 if stage == 'train' else 1) or min(gpus) < 0 or len(gpus) != len(set(gpus)):
        raise ValueError('Use two distinct training GPUs or one screening GPU')
    parents = [str(runs/name) for name in (LORA_GAIN, LORA_ACTION, WISIG_CACHE, WISIG_PARENT,
                                            WISIG_PACKET, REAL_GAIN_RUN)]
    parents.append(str(releases/source.REFERENCE))
    if stage == 'pilot':
        parents.extend((str(runs/pilot.archived.RUN), str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01'),
                        str(releases/'20261122-phase1-lora-full-aligned-data-r01-release')))
        rt['gpu'] = gpus[0]
    else:
        rt['allowed_gpus'] = gpus
    rt.update(run_id=run, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run), external_releases=parents)
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        command = actions.add_parser(action)
        command.add_argument('runtime', type=Path)
        if action == 'worker':
            command.add_argument('dataset', choices=tuple(BATCH))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--stage', choices=('train', 'pilot'), required=True)
    pub.add_argument('--gpus', type=int, nargs='+', required=True)
    for action, data_args in (('score-lora', ('dataset', 'controls-root')), ('score-wisig', ('project',))):
        command = actions.add_parser(action)
        for field in ('root', *data_args, 'output'):
            command.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action.startswith('score'):
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1') or args['output'].exists():
            parser.error('Independent CPU scoring requires an unused output root')
        with screening_scope():
            (scoring.score_lora if action == 'score-lora' else scoring.score_wisig)(**args)
    else:
        {'publish': publish, 'dispatch': dispatch, 'worker': worker}[action](**args)


if __name__ == '__main__':
    main()
