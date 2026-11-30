"""Learn positive real gains inside the frozen DURA observation action."""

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
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin
from experiments.pamf_restoration.data import SCENES


SEED = 2026113107
RUN = f'20261130-phase1-shared-observation-action-gain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_observation_action_gain'
PANEL = base.ScreenPanel(RUN, 'observation_action_gain', SEED, 'pluto_2', 1000,
    exclude_wisig_runs=(base.RUN, learned.RUN, learned.PHASE_RUN),
    held_wisig_panels=learned.PHASE_PANEL.held_wisig_panels, wisig_rx='14-7', wisig_blind=7200)
BATCH = {'lora': 8, 'wisig': 32}
STEPS, CG_STEPS, CORRECTION_CAP = 700, 2, .20


class SpectralAction:
    """Observation action with a fixed spectrum multiplier during the current solve."""

    def __init__(self, action, gain):
        self.action = action
        self.increment = gain[:, None]-1
        self.width = gain.shape[-1]

    def filter(self, waveform):
        blocks = waveform.unflatten(-1, (-1, self.width))
        frequency = torch.fft.fft(blocks, norm='ortho')
        delta = torch.fft.ifft(self.increment*frequency, norm='ortho')
        return waveform+delta.flatten(-2)

    def __call__(self, waveform):
        return self.filter(self.action(waveform))

    def adjoint(self, observation):
        return self.action.adjoint(self.filter(observation))


class ActionGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(8, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                 nn.Conv1d(24, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                 nn.Conv1d(16, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, width):
        grouped = self.net(features).tanh()
        expanded = F.interpolate(grouped, size=width, mode='linear', align_corners=False)[:, 0]
        return (math.log(2)*expanded).exp()


def action_features(observed, anchor_observation, other_observation, variance):
    residual = observed-anchor_observation
    difference = other_observation-anchor_observation
    width = min(1024, observed.shape[-1])

    def bands(waveform):
        blocks = waveform.unflatten(-1, (-1, width))
        return torch.fft.fft(blocks, norm='ortho').unflatten(-1, (base.BANDS, width//base.BANDS))

    observed_bands, baseline_bands, residual_bands, difference_bands = (
        bands(w) for w in (observed, anchor_observation, residual, difference))
    power = tuple(value.abs().square().mean((1, 3)) for value in
                  (observed_bands, baseline_bands, residual_bands, difference_bands))
    normalizer = packet_scale(observed).square()
    relative = tuple((p/normalizer).log1p() for p in power)
    align = (residual_bands.conj()*difference_bands).mean((1, 3))/(power[2]*power[3]).clamp_min(1e-16).sqrt()
    cos = (observed_bands.conj()*baseline_bands).real.mean((1, 3))/(power[0]*power[1]).clamp_min(1e-16).sqrt()
    noise = (variance[:, None]/normalizer).log1p().expand_as(power[0])
    return torch.stack((*relative, align.real, align.imag, cos, noise), 1).clamp(-8, 8)


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, other, action, variance, scale = prepare(received)
    if scale is None:
        scale = torch.ones_like(anchor.real[:, :1])
    variance = variance.reshape(len(received), -1).mean(-1)
    prior = anchor/scale
    predicted = action(prior)
    features = action_features(observed, predicted, action(other), variance)
    original = soft_map(action, observed, prior, variance, SCALE**2, steps=CG_STEPS)
    return anchor, observed, scale, prior, original, variance, features, action


def reconstruct(model, anchor, observed, scale, prior, baseline, variance, features, action):
    gain = model(features, min(1024, observed.shape[-1]))
    adjusted = SpectralAction(action, gain)
    restored = soft_map(adjusted, observed, prior, variance, SCALE**2, steps=CG_STEPS)
    correction = (restored-baseline)*scale
    cap = (CORRECTION_CAP*packet_scale(anchor)/packet_scale(correction)).clamp_max(1)
    return anchor+correction*cap, adjusted


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, architecture='ActionGain', seed=SEED,
                steps=STEPS, pool=learned.POOL[dataset], batch=BATCH[dataset], target_reads=0, V_reads=0, TX_reads=0,
                teacher='W24 E104 default head' if dataset == 'lora' else 'Tri-SIG-TIME SSL F0 default head',
                initialization='unit real action gain with identical two-step MAP difference', selection='fixed final update',
                source='U_s', simulation='independent Full post-sync/noeq source practical simulation',
                pseudo_threshold=learned.PSEUDO_MIN)


def fit(rt, dataset):
    project, root = Path(rt['project']), Path(rt['run_root'])
    torch.manual_seed(SEED)
    packets, indices = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(project, dataset)
    model = ActionGain().to(DEVICE)
    started = monotonic()
    smoke = encode(as_complex(packets[np.asarray(indices[:2])]), prepare)
    original_action = smoke[-1]
    replay_action = Action(original_action.kernel, original_action.main, original_action.image)
    torch.testing.assert_close(replay_action(smoke[3]), original_action(smoke[3]), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(replay_action.adjoint(smoke[1]), original_action.adjoint(smoke[1]), atol=2e-6, rtol=2e-6)
    reconstructed, _ = reconstruct(model, *smoke)
    torch.testing.assert_close(reconstructed, smoke[0], atol=2e-6, rtol=2e-6)
    if not torch.isfinite(reader(reconstructed)).all():
        raise FloatingPointError('Source action gain smoke did not produce finite logits')
    print('ACTION_GAIN_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)

    clean, observed, scenes, positions = learned.source_views(packets, indices, dataset)
    print('ACTION_GAIN_SOURCE_VIEWS_READY', dataset, len(positions), flush=True)
    storage = []
    batch = base.ROWS[dataset][2]
    with torch.no_grad():
        for start in range(0, len(positions), batch):
            sl = slice(start, start+batch)
            anchor, y, scale, prior, old, variance, features, action = encode(as_complex(observed[sl]), prepare)
            clean_iq = as_complex(clean[sl])
            confidence, label = reader(clean_iq).softmax(-1).max(-1)
            accept = confidence >= learned.PSEUDO_MIN
            anchor_margin = margin(reader(anchor), label)
            clean_view = torch.tensor((scenes[sl]=='clean').tolist(), dtype=torch.bool, device=DEVICE)
            known_input = clean_iq*learned.phase_to(clean_iq, anchor)/scale
            forward_reference = action(known_input)
            tensors = (anchor, y, scale, prior, old, variance, features, action.kernel, action.main, action.image,
                       forward_reference, clean_iq, label, accept, anchor_margin, clean_view)
            storage.append(tensors)
        replay = tuple(torch.cat(values) for values in zip(*storage, strict=True))
    del storage
    if not all(torch.isfinite(values).all() for values in replay):
        raise FloatingPointError('Nonfinite frozen source action replay')
    encoding_seconds = monotonic()-started
    print('ACTION_GAIN_SOURCE_REPLAY_READY', dataset, len(positions), flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    for step in range(1, STEPS+1):
        selection = torch.randperm(len(positions), generator=generator, device=DEVICE)[:BATCH[dataset]]
        (anchor, y, scale, prior, old, variance, features, kernel, main, image, forward_reference,
         ref, label, accept, anchor_margin, clean_view) = (value[selection] for value in replay)
        estimate, adjusted = reconstruct(model, anchor, y, scale, prior, old, variance, features, Action(kernel, main, image))
        fidelity = learned.fidelity_loss(reader, estimate, anchor, ref, label, accept, anchor_margin, clean_view)
        observed_error = ((adjusted.filter(forward_reference)-y).abs().square().mean(-1)
                          /packet_scale(y).square().flatten()).mean()
        loss = fidelity+.15*observed_error
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step == 1 and not bool(grad > 0)):
            raise ValueError('Source action gain requires finite nonzero first update')
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print('ACTION_GAIN_TRAIN', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    fit = dict(fixed_proof(dataset), params=sum(p.numel() for p in model.parameters()),
               source_scenes={k: int((scenes==k).sum()) for k in ('clean', *SCENES)},
               pseudo_accepted=int(replay[-3].sum()), source_exposures=STEPS*BATCH[dataset],
               seconds=monotonic()-started, replay_seconds=encoding_seconds,
               peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = root/'source'/dataset
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/'gain.pt').open('xb') as file:
        torch.save(dict(weights=model.state_dict(), proof=fit), file)
    with (folder/'u_positions.npy').open('xb') as file:
        np.save(file, positions, allow_pickle=False)
    write(folder/'fit.json', fit)


def predict(rt, dataset):
    project, root = Path(rt['project']), Path(rt['run_root'])
    proofs = {key: read(root/'source'/key/'fit.json') for key in base.ROWS}
    if any(any(proofs[key].get(k) != v for k, v in fixed_proof(key).items()) for key in base.ROWS):
        raise ValueError('Both legal source action checkpoints must be frozen')
    proof = proofs[dataset]
    payload = torch.load(root/'source'/dataset/'gain.pt', map_location=DEVICE, weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Action gain deployment weight and source record differ')
    model = ActionGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(payload['weights'], strict=True)
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(project, dataset)

    def restore(received):
        return reconstruct(model, *encode(received, prepare))[0]

    base.predict_on_panel(rt, dataset, PANEL, restore, reader, packets[np.asarray(ids[:2])], proof['params'])


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu']):
        raise ValueError('Expected registered action gain worker')
    numerical_policy()
    (fit if phase=='fit' else predict)(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu):
    parents = (learned.RUN, learned.PHASE_RUN, *PANEL.held_wisig_panels)
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, parents)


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
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
