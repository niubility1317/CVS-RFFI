"""Train the same two-stage IQ and real-gain prior inside LoRa and WiSig MAP solves."""

import argparse
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action, soft_map
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_observation_action_gain as action_gain
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.data import SCENES
from experiments.pamf_restoration.models import complex_iq, pair


SEED = 2026113119
RUN = f'20261130-phase1-shared-two-stage-gain-prior-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_two_stage_gain_prior'
PANEL = base.ScreenPanel(RUN, 'two_stage_gain_prior', SEED+2, 'n210_1', 1000,
    exclude_wisig_runs=(*action_gain.PANEL.exclude_wisig_runs, action_gain.RUN),
    held_wisig_panels=learned.PHASE_PANEL.held_wisig_panels, wisig_rx='14-7', wisig_blind=7200)
POOL = {'lora': 4800, 'wisig': 7200}
BATCH = {'lora': 8, 'wisig': 32}
STEPS, CORRECTION_CAP = 1200, .35


class TwoStageGainPrior(nn.Module):
    """One shared complex prior and real spectral gain evaluated at each stage."""

    def __init__(self):
        super().__init__()
        self.iq = Core(incoming=11, outgoing=2, widths=(24, 40, 56, 72))
        self.spectral = nn.Sequential(nn.Conv1d(4, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                      nn.Conv1d(24, 1, 3, padding=1, padding_mode='circular'))
        nn.init.zeros_(self.spectral[-1].weight)
        nn.init.zeros_(self.spectral[-1].bias)

    def prior(self, current, observed, anchor, other, back, logvar):
        rms = packet_scale(observed)
        inputs = [pair(wave/rms) for wave in (current, observed, anchor, other, back)]
        temporal = complex_iq(self.iq(torch.cat((*inputs, logvar), 1))) * (SCALE*rms)
        width = min(1024, current.shape[-1])
        spectra = [torch.fft.fft(wave.unflatten(-1, (-1, width)), norm='ortho')
                   for wave in (current, observed, other, back)]
        powers = [spec.abs().square().unflatten(-1, (base.BANDS, width//base.BANDS)).mean((1, 3))
                  for spec in spectra]
        features = torch.stack([(power/rms.square()).log1p() for power in powers], 1).clamp_max(8)
        gain = F.interpolate(self.spectral(features).tanh(), size=width, mode='linear', align_corners=False)[:, 0]
        multiplier = torch.expm1(math.log(1.5)*gain) * torch.arange(width, device=gain.device).ne(0)
        filtered = torch.fft.ifft(spectra[0]*multiplier[:, None], norm='ortho').flatten(-2)
        return current+temporal+filtered

    def forward(self, anchor, observed, scale, other, control, variance, action):
        reference = anchor/scale
        current = reference
        logvar = (variance.log().clamp(-16, 4)/8)[:, None, None].expand(-1, 1, observed.shape[-1])
        stages = []
        for _ in range(2):
            innovation = action.adjoint(observed-action(current))
            prior = self.prior(current, observed, reference, other, innovation, logvar)
            restored = soft_map(action, observed, prior, variance, SCALE**2, steps=2)
            delta = restored-control
            cap = (CORRECTION_CAP*packet_scale(reference)/packet_scale(delta)).clamp_max(1)
            current = reference + cap*delta
            stages.append(anchor+scale*(current-reference))
        return stages[0], stages[1]


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, other, action, variance, scale = prepare(received)
    if scale is None:
        scale = torch.ones_like(anchor.real[:, :1])
    variance = variance.reshape(len(received), -1).mean(-1)
    control = soft_map(action, observed, anchor/scale, variance, SCALE**2, steps=2)
    return anchor, observed, scale, other, control, variance, action


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, architecture='TwoStageGainPrior', seed=SEED,
                simulation_seed=SEED+1, steps=STEPS, pool=POOL[dataset], batch=BATCH[dataset],
                target_reads=0, V_reads=0, TX_reads=0,
                teacher='W24 E104 default head' if dataset == 'lora' else 'Tri-SIG-TIME SSL F0 default head',
                initialization='zero shared IQ prior and unit spectral gain; exact lawful anchor', source='U_s',
                selection='fixed final update', pseudo_threshold=learned.PSEUDO_MIN)


def build_replay(packets, ids, dataset, prepare, reader, *, lora_code=None):
    clean, observed, scenes, positions = learned.source_views(packets, ids, dataset, count=POOL[dataset],
                                                             simulation_seed=SEED+1, lora_code=lora_code)
    print('TWO_STAGE_SOURCE_VIEWS_READY', dataset, len(positions), flush=True)
    cache_batch = base.ROWS[dataset][2]
    replay = None
    with torch.no_grad():
        for offset in range(0, len(positions), cache_batch):
            sl = slice(offset, offset+cache_batch)
            *physics, action = encode(as_complex(observed[sl]), prepare)
            anchor = physics[0]
            reference = as_complex(clean[sl])
            confidence, label = reader(reference).softmax(-1).max(-1)
            good = confidence >= learned.PSEUDO_MIN
            anchor_margin = margin(reader(anchor), label)
            clean_view = torch.tensor((scenes[sl] == 'clean').tolist(), dtype=torch.bool, device=DEVICE)
            parts = (*physics, action.kernel, action.main, action.image, reference, label, good, anchor_margin, clean_view)
            if replay is None:
                replay = tuple(value.new_empty((len(positions), *value.shape[1:])) for value in parts)
            for bank, value in zip(replay, parts, strict=True):
                bank[sl].copy_(value)
    if not all(torch.isfinite(bank).all() for bank in replay):
        raise FloatingPointError('Nonfinite two-stage source replay')
    _, good, baseline, clean_view = replay[-4:]
    groups = (good & (baseline <= 0) & ~clean_view, good & (baseline > 0) & ~clean_view, clean_view)
    strata = [mask.nonzero().flatten() for mask in groups]
    if any(not len(values) for values in strata):
        raise ValueError('Requires source anchor errors, correct impaired packets and clean packets')
    return replay, strata, positions, scenes


def fit(rt, dataset):
    root, project = Path(rt['run_root']), Path(rt['project'])
    torch.manual_seed(SEED)
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(project, dataset)
    model = TwoStageGainPrior().to(DEVICE)
    started = monotonic()
    with torch.no_grad():
        smoke = encode(as_complex(packets[np.asarray(ids[:2])]), prepare)
        for result in model(*smoke):
            torch.testing.assert_close(result, smoke[0], atol=2e-6, rtol=2e-6)
        action = smoke[-1]
        replayed = Action(action.kernel, action.main, action.image)
        torch.testing.assert_close(replayed(smoke[1]), action(smoke[1]), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(replayed.adjoint(smoke[1]), action.adjoint(smoke[1]), atol=2e-6, rtol=2e-6)
        if not torch.isfinite(reader(smoke[0])).all():
            raise FloatingPointError('Nonfinite real-checkpoint source logits')
    print('TWO_STAGE_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    lora_code = Path(rt['release_root'])/'code' if dataset == 'lora' and rt.get('fast_lora') else None
    replay, groups, positions, scenes = build_replay(packets, ids, dataset, prepare, reader, lora_code=lora_code)
    replay_seconds = monotonic()-started
    print('TWO_STAGE_REPLAY_READY', dataset, [len(group) for group in groups], flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    per_step = (BATCH[dataset]//2, BATCH[dataset]//4, BATCH[dataset]//4)
    for step in range(1, STEPS+1):
        draw = torch.cat([g[torch.randint(len(g), (count,), device=DEVICE, generator=generator)]
                          for g, count in zip(groups, per_step, strict=True)])
        (anchor, observed, scale, other, control, variance, kernel, main, image, ref, label,
         accepted, anchor_margin, clean_view) = (v[draw] for v in replay)
        first, final = model(anchor, observed, scale, other, control, variance, Action(kernel, main, image))
        preserve = learned.fidelity_loss(reader, final, anchor, ref, label, accepted, anchor_margin, clean_view)
        aligned = ref*learned.phase_to(ref, anchor)
        first_iq_error = ((first-aligned).abs().square().mean(-1)/packet_scale(anchor).square().flatten()).mean()
        loss = preserve+.25*first_iq_error
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(norm > 0)):
            raise ValueError('Expected a finite, nonzero first two-stage gain update')
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print('TWO_STAGE_TRAIN', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    names = ('anchor_error_impaired', 'anchor_correct_impaired', 'clean')
    proof = dict(fixed_proof(dataset), params=sum(p.numel() for p in model.parameters()),
                 source_scenes={k: int((scenes == k).sum()) for k in ('clean', *SCENES)},
                 pseudo_accepted=int(replay[-3].sum()), source_groups=dict(zip(names, map(len, groups), strict=True)),
                 sample_exposures={k: n*STEPS for k, n in zip(names, per_step, strict=True)},
                 seconds=monotonic()-started, replay_seconds=replay_seconds, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    dest = root/'source'/dataset
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/'gain.pt').open('xb') as f:
        torch.save(dict(weights=model.state_dict(), proof=proof), f)
    with (dest/'u_positions.npy').open('xb') as f:
        np.save(f, positions, allow_pickle=False)
    write(dest/'fit.json', proof)


def predict(rt, dataset):
    project, root = Path(rt['project']), Path(rt['run_root'])
    proofs = {ds: read(root/'source'/ds/'fit.json') for ds in base.ROWS}
    if any(any(proofs[ds].get(k)!=v for k,v in fixed_proof(ds).items()) for ds in base.ROWS):
        raise ValueError('Both independently trained source priors must be frozen')
    proof = proofs[dataset]
    payload = torch.load(root/'source'/dataset/'gain.pt', map_location=DEVICE, weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Wrong two-stage prior training ancestry')
    model = TwoStageGainPrior().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(payload['weights'], strict=True)
    packets, ids = source.source_data(rt, dataset)
    prepare = base.load_physics(project, dataset)
    reader = source_teacher(rt, dataset)

    def restore(received):
        return model(*encode(received, prepare))[1]

    lora_code = Path(rt['release_root'])/'code' if dataset == 'lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt, dataset, PANEL, restore, reader, packets[np.asarray(ids[:2])], proof['params'],
                          lora_code=lora_code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    gpu = rt['gpu_by_dataset'][dataset] if 'gpu_by_dataset' in rt else rt['gpu']
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected registered two-stage gain prior worker')
    numerical_policy()
    (fit if phase=='fit' else predict)(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu=None, fast_lora=False):
    parents = (learned.RUN, learned.PHASE_RUN, action_gain.RUN, *PANEL.held_wisig_panels)
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, parents,
                             wisig_gpu=wisig_gpu, fast_lora=fast_lora)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    run = sub.add_parser('worker')
    run.add_argument('runtime', type=Path)
    run.add_argument('dataset', choices=tuple(base.ROWS))
    run.add_argument('phase', choices=('fit', 'predict'))
    launch = sub.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):
        launch.add_argument('--'+field, type=Path, required=True)
    launch.add_argument('--gpu', type=int, required=True)
    launch.add_argument('--wisig-gpu', type=int)
    launch.add_argument('--fast-lora', action='store_true')
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
