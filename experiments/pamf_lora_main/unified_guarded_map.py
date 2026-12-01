"""Protect a native MAP correction with source-calibrated per-packet dose selection."""

import argparse
import os
from pathlib import Path
from shutil import copyfileobj
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_spectral_precision as native
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_restoration.models import complex_iq, pair


FAILED_RUN = f'20261201-phase1-unified-guarded-map-s{wave.SEED}-r01'
RUN = f'20261201-phase1-unified-guarded-map-s{wave.SEED}-r02'
MODULE = 'experiments.pamf_lora_main.unified_guarded_map'
PANEL = base.ScreenPanel(RUN, 'unified_guarded_map', 2026120341, 'rtl_6', 200,
    exclude_wisig_runs=(wave.previous.RUN, wave.RUN), wisig_rx='8-8',
    wisig_blind=5200, wisig_split='cross_both',
    comparisons=('original_raw_protection', 'frozen_anchor', 'unrestricted_corrective_map'))
SIM_SEED, FIT_SEED = 2026120342, 2026120343
POOL = {'lora': (2048, 1024), 'wisig': (4096, 2048)}
DOSES = (.5, 1.)
THRESHOLDS = (0., .01, .02, .04, .08, .12, .20, .30)
STEPS, BATCH, FEATURES, PSEUDO_MIN = 350, 128, 16, .95


def power(signal):
    return signal.abs().square().mean(-1)


def interpolate(anchor, full, dose):
    mixed = anchor + dose[..., None]*(full-anchor)
    return torch.where(dose[..., None]==1, full, mixed)


def packet_evidence(encoded, full):
    anchor, observed, scale, _, _, phase, _, bands, _, action = encoded
    reference = phase.conj()*anchor/scale
    edit = phase.conj()*(full-anchor)/scale
    residual = observed-action(reference)
    response = action(edit)
    observed_power = power(observed).clamp_min(1e-12)
    residual_power = power(residual)
    response_power = power(response)
    overlap = (residual.conj()*response).real.mean(-1)
    residual_norm = residual_power.clamp_min(1e-12)
    edit_relative = power(edit)/power(reference).clamp_min(1e-12)
    signal_phase = (reference.conj()*edit).mean(-1)
    edit_norm = (power(reference)*power(edit)).clamp_min(1e-24).sqrt()
    summary = torch.stack((
        (residual_power/observed_power).clamp_min(1e-12).log(),
        (response_power/observed_power).clamp_min(1e-12).log(),
        overlap/(residual_power*response_power).clamp_min(1e-24).sqrt(),
        (overlap-.25*response_power)/residual_norm,
        (2*overlap-response_power)/residual_norm,
        edit_relative.clamp_min(1e-12).log(),
        signal_phase.real/edit_norm,
        signal_phase.imag/edit_norm,
    ), dim=-1).clamp(-28, 28)
    return torch.cat((bands.mean(-1), bands.std(-1, unbiased=False), summary), dim=-1)


def guard_loss(logits, delta):
    change = delta!=0
    move, repair = logits.unbind(-1)
    move_loss = F.binary_cross_entropy_with_logits(move, change.float())
    repair_loss = F.binary_cross_entropy_with_logits(repair, (delta>0).float(), reduction='none')
    return move_loss+(repair_loss*change).sum()/change.sum().clamp_min(1)


def expected_gain(logits):
    move, repair = logits.sigmoid().unbind(-1)
    return move*(2*repair-1)


def choose(gain, threshold):
    best, index = gain.max(-1)
    return torch.where(best>threshold, index+1, 0)


class DoseGuard(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, 4))
        self.register_buffer('center', torch.zeros(FEATURES))
        self.register_buffer('spread', torch.ones(FEATURES))
        self.register_buffer('threshold', torch.tensor(1.))

    def forward(self, features):
        features = ((features-self.center)/self.spread).clamp(-8, 8)
        return self.head(features).reshape(-1, len(DOSES), 2)

    def apply_dose(self, features, anchor, full):
        index = choose(expected_gain(self(features)), self.threshold)
        dose = index.to(anchor.real.dtype)*.5
        return torch.where(index[:, None]==0, anchor, interpolate(anchor, full, dose))


class UnifiedGuardedMAP(nn.Module):
    def __init__(self, corrective, guard):
        super().__init__()
        self.corrective = corrective
        self.guard = guard

    def forward(self, received, *, include_diagnostic=False):
        raw = wave.native_complex(received)
        if include_diagnostic:
            encoded, original = self.corrective.prepare(raw, include_reference=True)
        else:
            encoded = self.corrective.prepare(raw)
        full = self.corrective.recover(*encoded)
        anchor = encoded[0]
        guarded = self.guard.apply_dose(packet_evidence(encoded, full), anchor, full)
        if include_diagnostic:
            values = (original, anchor, full, guarded)
            return tuple(pair(value) for value in values) if received.ndim==3 else values
        return pair(guarded) if received.ndim==3 else guarded


def calibrate(gain, delta, quiet):
    if not bool(quiet.any() and (~quiet).any()):
        raise ValueError('Dose calibration requires accepted clean and impaired source packets')
    alternatives = torch.cat((torch.zeros_like(delta[:, :1]), delta), dim=-1)
    threshold, utility, records = 1., 0., []
    for cutoff in reversed(THRESHOLDS):
        index = choose(gain, cutoff)
        change = alternatives.gather(1, index[:, None]).squeeze(1)
        impaired = change[~quiet].float()
        net = impaired.sum()
        error = (impaired.square().sum() - net.square()/len(impaired)).clamp_min(0).sqrt()
        lower = float(net-error)
        clean_net = int(change[quiet].sum())
        records.append(dict(threshold=cutoff, impaired_net=int(net),
            impaired_repairs=int((impaired>0).sum()), impaired_harms=int((impaired<0).sum()),
            impaired_net_minus_one_se=lower, clean_net=clean_net,
            dose_counts=torch.bincount(index, minlength=3).tolist()))
        if clean_net>=0 and lower>utility:
            threshold, utility = cutoff, lower
    return threshold, records


def wave_proof(dataset):
    wave_run = FAILED_RUN if dataset=='lora' else RUN
    return dict(wave.fixed_proof(dataset), run_id=wave_run, target_panel_seed=PANEL.seed)


def guard_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, architecture='UnifiedGuardedMAP',
                fit_pool=POOL[dataset][0], calibration_pool=POOL[dataset][1], steps=STEPS, batch=BATCH,
                simulation_seed=SIM_SEED, model_and_draw_seed=FIT_SEED, pseudo_threshold=PSEUDO_MIN,
                doses=[0., *DOSES], thresholds=list(THRESHOLDS), source_role='U_s',
                source_wave_run=wave_proof(dataset)['run_id'],
                teacher='W24 E104' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                source_tx_reads=0, source_v_reads=0, target_reads=0)


def saved_state(folder, stem, proof_path, expected):
    proof = read(folder/proof_path)
    wave.check_fields(proof, expected, 'Expected new source-only weights frozen under the current run')
    saved = torch.load(folder/(stem+'.pt'), map_location='cpu', weights_only=True)
    if saved['proof']!=proof:
        raise ValueError(f'{stem} does not match its frozen source record')
    return saved['weights'], proof


def load_corrective(rt, dataset, folder):
    project = Path(rt['project'])
    weights, proof = saved_state(folder, 'gain', 'fit.json', wave_proof(dataset))
    corrective = wave.UnifiedCorrectiveMAP(wave.frozen_parent(project, dataset), wave.source_anchor(project, dataset))
    corrective.load_state_dict(weights, strict=True)
    return corrective.to(DEVICE).eval().requires_grad_(False), proof


def reuse_completed_lora_wave(rt):
    previous = Path(rt['project'])/'runs'/FAILED_RUN
    wave.check_fields(read(previous/'state.json'), dict(run_id=FAILED_RUN, status='FAILED',
        error='fit worker failed for lora', target_truth_read=False),
        'Expected the original source-only fit failure before any target prediction')
    source = previous/'source'/'lora'
    if (any((previous/name).exists() for name in base.ROWS) or (source/'guard-fit.json').exists()
            or 'Could not infer dtype of numpy.bool' not in
            (previous/'fit-lora.log').read_text(encoding='utf-8', errors='replace')):
        raise ValueError('Expected only a completed waveform and the recorded gate-replay interface failure')
    _, proof = saved_state(source, 'gain', 'fit.json', wave_proof('lora'))
    count = wave.dualview.inline.previous.POOL['lora']
    positions = np.load(source/'source_positions.npy', allow_pickle=False)
    if positions.shape!=(count,) or len(np.unique(positions))!=count:
        raise ValueError('Incomplete frozen LoRa source waveform training positions')
    destination = Path(rt['run_root'])/'source'/'lora'
    destination.mkdir(parents=True, exist_ok=False)
    for name in ('gain.pt', 'source_positions.npy'):
        with (source/name).open('rb') as incoming, (destination/name).open('xb') as outgoing:
            copyfileobj(incoming, outgoing)
    write(destination/'fit.json', proof)
    print('UNIFIED_GUARD_REUSED_COMPLETED_SOURCE_WAVE lora', proof['run_id'], flush=True)


@torch.no_grad()
def replay(corrective, reader, clean, received, quiet, dataset):
    quiet = torch.tensor(quiet.tolist(), dtype=torch.bool, device=DEVICE)
    features, changes, confidence = [], [], []
    batch = base.ROWS[dataset][2]
    for start in range(0, len(clean), batch):
        rows = slice(start, start+batch)
        encoded = corrective.prepare(as_complex(received[rows]))
        anchor, full = encoded[0], corrective.recover(*encoded)
        half = interpolate(anchor, full, anchor.real.new_full((len(anchor),), .5))
        probability, label = reader(as_complex(clean[rows])).softmax(-1).max(-1)
        anchored = reader(anchor).argmax(-1)==label
        correct = torch.stack((reader(half).argmax(-1)==label, reader(full).argmax(-1)==label), dim=-1)
        features.append(packet_evidence(encoded, full))
        changes.append(correct.long()-anchored[:, None].long())
        confidence.append(probability)
    evidence, delta, probability = map(torch.cat, (features, changes, confidence))
    if not bool(torch.isfinite(evidence).all() and torch.isfinite(probability).all()):
        raise FloatingPointError('Nonfinite source wave or default-head dose evidence')
    return evidence, delta, probability>=PSEUDO_MIN, quiet


def fit_guard(rt, dataset):
    started = monotonic()
    torch.cuda.reset_peak_memory_stats()
    folder = Path(rt['run_root'])/'source'/dataset
    corrective, _ = load_corrective(rt, dataset, folder)
    packets, ids = wave.source_data(rt, dataset)
    reader = wave.source_teacher(rt, dataset)
    prior_positions = np.load(folder/'source_positions.npy', allow_pickle=False)
    remaining = np.setdiff1d(ids, prior_positions)
    fit_count, calibration_count = POOL[dataset]
    clean, received, quiet, positions = native.source_views(
        packets, remaining, dataset, count=fit_count+calibration_count, seed=SIM_SEED)
    if (len(np.unique(positions))!=fit_count+calibration_count or
            np.intersect1d(positions, prior_positions).size):
        raise ValueError('Dose source pools must be disjoint from each other and MAP waveform fitting')
    features, delta, accepted, quiet = replay(corrective, reader, clean, received, quiet, dataset)
    del clean, received
    fit = accepted[:fit_count]
    calibration = accepted[fit_count:]
    fit_x, fit_delta = features[:fit_count][fit], delta[:fit_count][fit]
    if not len(fit_x):
        raise ValueError('No source pseudo-labels support dose training')
    torch.manual_seed(FIT_SEED)
    guard = DoseGuard().to(DEVICE)
    guard.center.copy_(fit_x.mean(0))
    guard.spread.copy_(fit_x.std(0, unbiased=False).clamp_min(.01))
    optimizer = torch.optim.AdamW(guard.parameters(), lr=.001, weight_decay=1e-4)
    generator = torch.Generator(device=DEVICE).manual_seed(FIT_SEED)
    draws = torch.randint(len(fit_x), (STEPS, BATCH), device=DEVICE, generator=generator)
    for rows in draws:
        optimizer.zero_grad(set_to_none=True)
        loss = guard_loss(guard(fit_x[rows]), fit_delta[rows])
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite source dose-guard training loss')
    with torch.no_grad():
        cal_x, cal_delta = features[fit_count:][calibration], delta[fit_count:][calibration]
        cal_quiet = quiet[fit_count:][calibration]
        threshold, records = calibrate(expected_gain(guard(cal_x)), cal_delta, cal_quiet)
        guard.threshold.fill_(threshold)
    proof = dict(guard_proof(dataset), threshold=threshold, calibration=records,
                 fit_accepted=len(fit_x), calibration_accepted=len(cal_x),
                 calibration_clean=int(cal_quiet.sum()), fit_repairs=(fit_delta>0).sum(0).tolist(),
                 fit_harms=(fit_delta<0).sum(0).tolist(),
                 params=sum(parameter.numel() for parameter in guard.parameters()),
                 teacher_forward_samples=4*len(positions), seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (folder/'guard_source_positions.npy').open('xb') as handle:
        np.save(handle, positions, allow_pickle=False)
    with (folder/'guard.pt').open('xb') as handle:
        torch.save(dict(proof=proof, weights=guard.state_dict()), handle)
    write(folder/'guard-fit.json', proof)
    print('UNIFIED_DOSE_GUARD_SOURCE_FROZEN', dataset, len(fit_x), len(cal_x), threshold, flush=True)


def predict(rt, dataset):
    root = Path(rt['run_root'])
    for other in base.ROWS:
        source = root/'source'/other
        wave.check_fields(read(source/'fit.json'), wave_proof(other), 'Both new MAP source weights must freeze')
        wave.check_fields(read(source/'guard-fit.json'), guard_proof(other), 'Both new dose guards must freeze')
    folder = root/'source'/dataset
    corrective, proof = load_corrective(rt, dataset, folder)
    state, guard_record = saved_state(folder, 'guard', 'guard-fit.json', guard_proof(dataset))
    guard = DoseGuard().to(DEVICE)
    guard.load_state_dict(state, strict=True)
    model = UnifiedGuardedMAP(corrective, guard).eval().requires_grad_(False)
    packets, ids = wave.source_data(rt, dataset)
    reader = wave.source_teacher(rt, dataset)
    paired = dataset=='wisig'

    def restore(raw, *, diagnostic=True):
        out = model(pair(raw) if paired else raw, include_diagnostic=diagnostic)
        values = out if diagnostic else (out,)
        return tuple(complex_iq(value) for value in values) if paired else values

    sample = packets[np.asarray(ids[:2])]
    wave.measure(reader, lambda iq: restore(iq, diagnostic=False), sample, folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt, dataset, PANEL, restore, reader, sample,
                          proof['params']+guard_record['params'], lora_code=lora_code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered native dose-guard worker')
    numerical_policy()
    if phase=='fit':
        if dataset=='lora':
            reuse_completed_lora_wave(rt)
        else:
            wave.dualview.fit(rt, dataset, binder=wave.bind, encoder=wave.encode, proof_factory=wave_proof,
                              pair_policy=wave.correctable.pair_policy)
        fit_guard(rt, dataset)
    else:
        predict(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    parents = (wave.PARENT, wave.ANCHOR, *PANEL.exclude_wisig_runs, FAILED_RUN)
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, parents,
                             wisig_gpu=wisig_gpu, fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    row = sub.add_parser('worker')
    row.add_argument('runtime', type=Path)
    row.add_argument('dataset', choices=tuple(base.ROWS))
    row.add_argument('phase', choices=('fit', 'predict'))
    launch = sub.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+option, type=Path, required=True)
    for option in ('gpu', 'wisig-gpu'):
        launch.add_argument('--'+option, type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
