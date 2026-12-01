"""Tune the last two lawful R17 priors with packet-wise real spectral gain."""

import argparse
import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
from time import monotonic, sleep

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_two_stage_gain_prior as previous
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, LORA_ACTION, LORA_GAIN, WISIG_PARENT, activate_wisig_archive, as_complex, lora_models,
    wisig_real_prior,
)
from experiments.pamf_lora_main.dura_real_gain_screen import load_gain, packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin
from experiments.pamf_restoration.data import SCENES
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


SEED = 2026113131
RUN = f'20261130-phase1-shared-warm-prior-gain-s{SEED}-r01'
RETRY = f'20261130-phase1-shared-warm-prior-gain-s{SEED}-r02'
MODULE = 'experiments.pamf_lora_main.shared_warm_prior_gain'
PANEL = base.ScreenPanel(RUN, 'warm_prior_gain', SEED+2, 'n210_2', 1000,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RUN), wisig_rx='8-8', wisig_blind=7200)
RETRY_PANEL = replace(PANEL, run_id=RETRY)
POOL = {'lora': 3200, 'wisig': 15000}
BATCH = {'lora': 4, 'wisig': 32}
STEPS, CAP, HARD_MARGIN = 900, .25, .2


def observation_features(observed, coarse, current, variance, action):
    innovation = pair(action.adjoint(observed-action(current)))
    innovation = innovation / (innovation.square().mean((1, 2), keepdim=True)+1e-6).sqrt()
    logvar = variance.log().clamp(-16, 4)[:, None, None].expand(-1, 1, observed.shape[-1])/8
    return torch.cat((pair(observed), pair(coarse), pair(current), innovation, logvar), 1)


def prior(core, observed, coarse, current, variance, action):
    return complex_iq(pair(coarse)+SCALE*core(observation_features(observed, coarse, current, variance, action)))


def solve(observed, current, proposal, variance, action):
    return weighted_map(action, observed, proposal, variance, steps=2, initial=current)


def stage(core, observed, coarse, current, variance, action):
    proposal = prior(core, observed, coarse, current, variance, action)
    return solve(observed, current, proposal, variance, action)


class WarmPriorGain(nn.Module):
    def __init__(self, cores):
        super().__init__()
        self.cores = copy.deepcopy(nn.ModuleList(list(cores))).requires_grad_(True)
        self.gain = nn.Sequential(nn.Conv1d(5, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                  nn.Conv1d(24, 1, 3, padding=1, padding_mode='circular'))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, anchor, observed, scale, coarse, warm, original, real_gain, variance, action):
        width = min(1024, observed.shape[-1])
        aligned = real_gain*learned.phase_to(real_gain, coarse)
        physical_scale = packet_scale(observed).square()

        def spectrum(wave):
            return torch.fft.fft(wave.unflatten(-1, (-1, width)), norm='ortho')

        def band_power(spec):
            power = spec.abs().square().unflatten(-1, (base.BANDS, width//base.BANDS)).mean((1, 3))
            return (power/physical_scale).log1p().clamp_max(8)

        known = (band_power(spectrum(observed)), band_power(spectrum(aligned)))
        noise = variance.log().clamp(-16, 4)[:, None].expand(-1, base.BANDS)/8
        current = warm
        for core in self.cores:
            proposal = prior(core, observed, coarse, current, variance, action)
            spectrum_delta = spectrum(proposal-aligned)
            features = torch.stack((*known, band_power(spectrum(proposal)), band_power(spectrum_delta), noise), 1)
            gain = F.interpolate(self.gain(features).tanh(), size=width, mode='linear', align_corners=False)[:, 0]
            # The positive scale lies in [0.8, 1.25] and starts at exactly one.
            edit = torch.expm1(math.log(1.25)*gain) * torch.arange(width, device=gain.device).ne(0)
            scaled = torch.fft.ifft(spectrum_delta*edit[:, None], norm='ortho').flatten(-2)
            current = solve(observed, current, proposal+scaled, variance, action)
        correction = (current-original)*scale
        bound = (CAP*packet_scale(anchor)/packet_scale(correction)).clamp_max(1)
        return anchor+bound*correction


def load_backbone(project, dataset):
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint
        from experiments.pamf_lora_main import w24_native_training as native

        _, _, real = lora_models(project, waveform_only=True)
        fit = read(project/'runs'/LORA_GAIN/'frequency_inphase_native'/'fit-inputs.json')
        contract = joint.source_contract(Path(fit['source_root']))
        physical = native.dura_model(project/'runs'/LORA_ACTION, contract, DEVICE)
        cores = physical.priors
    else:
        activate_wisig_archive(project/'releases'/'20261125-phase1-wisig-native-fir-source-m4-r01-release')
        from experiments.pamf_unrolled_restore.runtime import load_checkpoint

        path = project/'runs'/WISIG_PARENT/'unroll_unshared'/'native_map_prior'/'final.pt'
        physical, proof = load_checkpoint(path, DEVICE)
        if (proof['candidate'], proof['epoch'], proof['updates']) != ('unroll_unshared', 20, 4940):
            raise ValueError('Expected the legal original source-selected R17')
        cores = physical.prior
        real_prior = wisig_real_prior(project)
        real_gain = load_gain(project/'runs'/base.REAL_GAIN_RUN, dataset, real=True)

        def real(packet):
            scale = packet_scale(packet)
            incoming, estimate, group_scale = real_prior(packet/scale)
            return ((estimate+real_gain(incoming, estimate))*group_scale).flatten(-2)*scale

    if len(cores) != 3:
        raise ValueError('Expected three original R17 priors')
    physical.eval().requires_grad_(False)

    @torch.no_grad()
    def prepare(received, *, include_terminal_prior=False):
        scale = packet_scale(received) if dataset == 'lora' else torch.ones_like(received.real[:, :1])
        observed = received/scale
        coarse_iq, action, variance = (physical if dataset == 'lora' else physical.frozen).estimate(pair(observed))
        coarse = complex_iq(coarse_iq)
        warm = stage(cores[0], observed, coarse, coarse, variance, action)
        mid = stage(cores[1], observed, coarse, warm, variance, action)
        final_prior = prior(cores[2], observed, coarse, mid, variance, action)
        original = solve(observed, mid, final_prior, variance, action)
        real_wave = real(received)
        anchor = real_wave if dataset == 'lora' else original
        if include_terminal_prior:
            return anchor, observed, scale, coarse, mid, final_prior, original, real_wave/scale, variance, action
        return anchor, observed, scale, coarse, warm, original, real_wave/scale, variance, action

    return cores, prepare, physical


def load_paths(project, dataset):
    cores, prepare, physical = load_backbone(project, dataset)
    return WarmPriorGain(cores[1:]).to(DEVICE), prepare, physical


def fixed_proof(dataset, run_id=RUN):
    return dict(status='SOURCE_FROZEN', run_id=run_id, architecture='WarmPriorGain', dataset=dataset,
                seed=SEED, simulation_seed=SEED+1, steps=STEPS, pool=POOL[dataset], batch=BATCH[dataset],
                TX_reads=0, V_reads=0, target_reads=0, source='U_s', selection='fixed final update',
                initialization='own source R17 prior 2 and 3, newly initialized positive spectral gain',
                teacher='W24 E104 default head' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                pseudo_threshold=learned.PSEUDO_MIN, hard_margin=HARD_MARGIN)


@torch.no_grad()
def make_replay(packets, ids, dataset, prepare, reader, lora_code):
    clean, observed, scenes, positions = learned.source_views(packets, ids, dataset, count=POOL[dataset],
                                                             simulation_seed=SEED+1, lora_code=lora_code)
    print('WARM_PRIOR_SOURCE_READY', dataset, len(positions), flush=True)
    batch = base.ROWS[dataset][2]
    bank = None
    for start in range(0, len(positions), batch):
        selected = slice(start, start+batch)
        *waves, action = prepare(as_complex(observed[selected]))
        reference = as_complex(clean[selected])
        confidence, label = reader(reference).softmax(-1).max(-1)
        accepted = confidence >= learned.PSEUDO_MIN
        previous_margin = margin(reader(waves[0]), label)
        is_clean = torch.tensor((scenes[selected]=='clean').tolist(), dtype=torch.bool, device=DEVICE)
        parts = (*waves, action.kernel, action.main, action.image, reference, label, accepted, previous_margin, is_clean)
        if bank is None:
            bank = [value.new_empty((len(positions), *value.shape[1:])) for value in parts]
        for full, value in zip(bank, parts, strict=True):
            full[selected].copy_(value)
    if not all(torch.isfinite(value).all() for value in bank):
        raise FloatingPointError('Nonfinite warm-start replay')
    accepted, prior_margin, is_clean = bank[-3:]
    hard = prior_margin <= HARD_MARGIN
    groups = [(m.nonzero().flatten()) for m in (accepted & ~is_clean & hard, accepted & ~is_clean & ~hard, is_clean)]
    if any(len(values)==0 for values in groups):
        raise ValueError('Expected challenging, stable and clean source U pools')
    return bank, groups, positions, scenes


def fit(rt, dataset):
    root, project = Path(rt['run_root']), Path(rt['project'])
    torch.manual_seed(SEED)
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    model, prepare, physical = load_paths(project, dataset)
    started = monotonic()
    with torch.no_grad():
        received = as_complex(packets[np.asarray(ids[:2])])
        smoke = prepare(received)
        original = physical(received) if dataset == 'lora' else complex_iq(physical(pair(received)))
        torch.testing.assert_close(smoke[5]*smoke[2], original, atol=5e-6, rtol=5e-6)
        torch.testing.assert_close(model(*smoke), smoke[0], atol=5e-6, rtol=5e-6)
        if not torch.isfinite(reader(smoke[0])).all():
            raise FloatingPointError('Nonfinite frozen source default head')
    print('WARM_PRIOR_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    bank, groups, positions, scenes = make_replay(packets, ids, dataset, prepare, reader, lora_code)
    replay_seconds = monotonic()-started
    print('WARM_PRIOR_REPLAY_READY', dataset, [len(group) for group in groups], flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    optimizer = torch.optim.AdamW([dict(params=model.cores.parameters(), lr=3e-5),
                                   dict(params=model.gain.parameters(), lr=3e-4)], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: .1+.9*(1+math.cos(math.pi*step/STEPS))/2)
    per_step = (BATCH[dataset]//2, BATCH[dataset]//4, BATCH[dataset]//4)
    for step in range(1, STEPS+1):
        draw = torch.cat([group[torch.randint(len(group), (n,), device=DEVICE, generator=generator)]
                          for group, n in zip(groups, per_step, strict=True)])
        (*waves, kernel, main, image, reference, label, accepted, prior_margin, is_clean) = (value[draw] for value in bank)
        anchor = waves[0]
        estimate = model(*waves, Action(kernel, main, image))
        fidelity = learned.fidelity_loss(reader, estimate, anchor, reference, label, accepted, prior_margin,
                                        torch.zeros_like(is_clean))
        clean_iq = (estimate-reference).abs().square().mean(-1)/packet_scale(reference).square().flatten()
        loss = fidelity+.6*(clean_iq*is_clean).sum()/is_clean.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(norm > 0)):
            raise FloatingPointError('Expected finite nonzero initial warm-start prior update')
        optimizer.step()
        scheduler.step()
        if step == 1 or step%100 == 0:
            print('WARM_PRIOR_TRAIN', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    names = ('challenging_impaired', 'stable_impaired', 'clean')
    proof = dict(fixed_proof(dataset, rt['run_id']), params=sum(p.numel() for p in model.parameters()),
                 gain_parameters=sum(p.numel() for p in model.gain.parameters()),
                 source_scenes={s: int((scenes==s).sum()) for s in ('clean', *SCENES)},
                 pseudo_accepted=int(bank[-3].sum()), source_groups=dict(zip(names, map(len, groups), strict=True)),
                 sample_exposures={name: n*STEPS for name, n in zip(names, per_step, strict=True)},
                 seconds=monotonic()-started, replay_seconds=replay_seconds, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    dest = root/'source'/dataset
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/'gain.pt').open('xb') as stream:
        torch.save(dict(weights=model.state_dict(), proof=proof), stream)
    with (dest/'u_positions.npy').open('xb') as stream:
        np.save(stream, positions, allow_pickle=False)
    write(dest/'fit.json', proof)


def reuse_wisig_fit(rt):
    """Preserve the healthy source worker from the original LoRa-only failure."""
    root = Path(rt['project'])/'runs'/RUN
    print('WARM_PRIOR_WAIT_ORIGINAL_WISIG_FIT', flush=True)
    deadline = monotonic()+1200
    while monotonic() < deadline:
        try:
            state = read(root/'state.json')
        except json.JSONDecodeError:
            sleep(5)
            continue
        if state.get('status') != 'RUNNING':
            break
        sleep(5)
    else:
        raise TimeoutError('The original WiSig fit did not reach terminal state')
    if (state.get('run_id') != RUN or state.get('status') != 'FAILED'
            or state.get('error') != 'fit worker failed for lora' or state.get('target_truth_read') is not False):
        raise ValueError('Expected an original LoRa-only fit failure with no target use')
    original = root/'source'/'wisig'
    proof = read(original/'fit.json')
    if any(proof.get(key) != value for key, value in fixed_proof('wisig').items()):
        raise ValueError('Expected identical fully trained original WiSig source settings')
    payload = torch.load(original/'gain.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Original WiSig checkpoint does not match its source proof')
    with (original/'u_positions.npy').open('rb') as stream:
        positions = np.load(stream, allow_pickle=False)
    if positions.shape != (POOL['wisig'],) or len(np.unique(positions)) != POOL['wisig']:
        raise ValueError('Incomplete original WiSig source cohort')
    dest = Path(rt['run_root'])/'source'/'wisig'
    dest.mkdir(parents=True, exist_ok=False)
    for name in ('gain.pt', 'u_positions.npy'):
        with (original/name).open('rb') as incoming, (dest/name).open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing)
    write(dest/'fit.json', proof)
    print('WARM_PRIOR_REUSED_ORIGINAL_WISIG_FIT', flush=True)


def predict(rt, dataset):
    project, root = Path(rt['project']), Path(rt['run_root'])
    run_id = rt['run_id']
    proofs = {ds: read(root/'source'/ds/'fit.json') for ds in base.ROWS}
    for ds, row in proofs.items():
        expected_run = RUN if ds == 'wisig' else run_id
        if any(row.get(key) != value for key, value in fixed_proof(ds, expected_run).items()):
            raise ValueError('Both lawful independently trained priors must be frozen')
    proof = proofs[dataset]
    payload = torch.load(root/'source'/dataset/'gain.pt', map_location=DEVICE, weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Mismatched warm-start prior')
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    model, prepare, _ = load_paths(project, dataset)
    model.load_state_dict(payload['weights'], strict=True)
    model.eval().requires_grad_(False)

    def restore(received):
        return model(*prepare(received))

    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    panel = RETRY_PANEL if run_id==RETRY else PANEL
    base.predict_on_panel(rt, dataset, panel, restore, reader, packets[np.asarray(ids[:2])], proof['params'],
                          lora_code=lora_code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id'] not in (RUN, RETRY) or os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected registered GPU and run')
    numerical_policy()
    if rt['run_id'] == RETRY and phase == 'fit' and dataset == 'wisig':
        reuse_wisig_fit(rt)
    else:
        (fit if phase=='fit' else predict)(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN, RETRY), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu, retry=False):
    run_id = RETRY if retry else RUN
    parents = (*PANEL.exclude_wisig_runs, RUN) if retry else PANEL.exclude_wisig_runs
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, run_id, MODULE, parents,
                             wisig_gpu=wisig_gpu, fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    entry = commands.add_parser('worker')
    entry.add_argument('runtime', type=Path)
    entry.add_argument('dataset', choices=tuple(base.ROWS))
    entry.add_argument('phase', choices=('fit', 'predict'))
    launch = commands.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+option, type=Path, required=True)
    for option in ('gpu', 'wisig-gpu'):
        launch.add_argument('--'+option, type=int, required=True)
    launch.add_argument('--retry', action='store_true')
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[args.pop('command')](**args)


if __name__ == '__main__':
    main()
