"""Learn positive directional spectral precision inside DURA's data-consistency solve."""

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
from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_paired_regret as previous
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import lora_cpu_iq, source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin


SEED = 2026120127
RUN = f'20261201-phase1-shared-spectral-precision-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_spectral_precision'
PANEL = base.ScreenPanel(RUN, 'spectral_precision', SEED+2, 'rtl_3', 1000,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RUN), wisig_rx='8-8', wisig_blind=7200)
POOL = {'lora': 1536, 'wisig': 4096}
BATCH = {'lora': 4, 'wisig': 16}
NATIVE_LENGTH = {'lora': 8192, 'wisig': 256}
STEPS, BANDS, CG_STEPS, CAP = 400, 16, 2, .15


def spectrum(wave, width):
    return torch.fft.fft(wave.unflatten(-1, (-1, width)), norm='ortho')


def apply_precision(wave, axis, gains):
    """Apply F* U diag(g_radial, g_tangent) U* F in the real IQ inner product."""
    coordinates = spectrum(wave, axis.shape[-1])*axis.conj()
    adjustment = torch.complex((gains[:, :1]-1)*coordinates.real,
                               (gains[:, 1:]-1)*coordinates.imag)
    return wave+torch.fft.ifft(adjustment*axis, norm='ortho').flatten(-2)


def correction(action, rhs, regularization, axis=None, gains=None):
    result = torch.zeros_like(rhs)
    residual, direction = rhs, rhs
    squared = real_dot(residual, residual)
    for _ in range(CG_STEPS):
        penalty = direction if axis is None else apply_precision(direction, axis, gains)
        normal = action.adjoint(action(direction))+regularization*penalty
        step = squared/real_dot(direction, normal).clamp_min(1e-20)
        result = result+step[:, None]*direction
        residual = residual-step[:, None]*normal
        following = real_dot(residual, residual)
        direction = residual+(following/squared.clamp_min(1e-20))[:, None]*direction
        squared = following
    return result


class SpectralPrecision(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(8, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(16, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def precision(self, features, width):
        logits = F.interpolate(self.net(features).tanh(), size=width, mode='linear', align_corners=False)
        return (math.log(8)*logits).exp()

    def forward(self, anchor, scale, rhs, regularization, axis, features, isotropic, action):
        weights = self.precision(features, axis.shape[-1])
        change = scale*(correction(action, rhs, regularization, axis, weights)-isotropic)
        limit = (CAP*packet_scale(anchor)/packet_scale(change)).clamp_max(1)
        return anchor+limit*change


def spectral_coordinates(reference, observed, rhs, alternative, variance):
    width = min(1024, reference.shape[-1])
    ref, obs, back, difference = (spectrum(w, width) for w in (reference, observed, rhs, alternative-reference))
    amplitude = ref.abs()
    axis = torch.where(amplitude>1e-8, ref/amplitude.clamp_min(1e-8), torch.ones_like(ref))
    aligned_back, aligned_difference = back*axis.conj(), difference*axis.conj()
    power = packet_scale(reference).square()

    def bands(x):
        return x.abs().square().unflatten(-1, (BANDS, width//BANDS)).mean((1, 3))

    channels = (ref, obs, aligned_back.real, aligned_back.imag,
                aligned_difference.real, aligned_difference.imag, difference)
    pooled = [(bands(item)/power).log1p() for item in channels]
    noise = (variance[:, None]/power).log1p().expand_as(pooled[0])
    return axis, torch.stack((*pooled, noise), 1).clamp(0, 12)


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, other, action, variance, scale = prepare(received)
    if scale is None:
        scale = torch.ones_like(anchor.real[:, :1])
    reference = anchor/scale
    alternative = other*learned.phase_to(other, reference)
    variance = variance.reshape(len(anchor), -1).mean(-1)
    regularization = variance[:, None]/SCALE**2
    rhs = action.adjoint(observed-action(reference))
    axis, features = spectral_coordinates(reference, observed, rhs, alternative, variance)
    isotropic = correction(action, rhs, regularization)
    return anchor, scale, rhs, regularization, axis, features, isotropic, action


def source_views(packets, ids, dataset, *, count=None, seed=SEED+1):
    count = POOL[dataset] if count is None else count
    if dataset == 'wisig':
        clean, received, scenes, positions = learned.source_views(
            packets, ids, dataset, count=count, simulation_seed=seed)
        return clean, received, scenes=='clean', positions

    from experiments.pamf_lora_main.w24_native_dura import source_pair

    positions = np.random.default_rng(seed).choice(ids, count, replace=False)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    clean = np.empty((len(positions), NATIVE_LENGTH[dataset]), dtype=np.complex64)
    received = np.empty_like(clean)
    for start in range(0, len(positions), 32):
        part = slice(start, start+32)
        reference, observed, _, _ = source_pair(as_complex(packets[positions[part]]), generator)
        clean[part], received[part] = lora_cpu_iq(reference), lora_cpu_iq(observed)
    return clean, received, np.all(clean==received, axis=1), positions


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, seed=SEED, steps=STEPS,
                batch=BATCH[dataset], source_pool=POOL[dataset], source_simulation_seed=SEED+1,
                native_length=NATIVE_LENGTH[dataset], source='U_s', target_reads=0, V_reads=0, TX_reads=0,
                initialization='new unit precision; exact lawful anchor',
                anchor='original LoRa native real gain' if dataset=='lora' else 'original source-selected R17',
                simulation='generic lawful LoRa pairs' if dataset=='lora' else 'lawful WiSig Full practical source',
                teacher='W24 E104' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                selection='fixed final update', pseudo_threshold=learned.PSEUDO_MIN)


@torch.no_grad()
def build_replay(observed, clean, clean_mask, prepare, reader, dataset):
    replay = None
    batch = base.ROWS[dataset][2]
    for start in range(0, len(clean), batch):
        part = slice(start, start+batch)
        *terms, action = encode(as_complex(observed[part]), prepare)
        target = as_complex(clean[part])
        confidence, label = reader(target).softmax(-1).max(-1)
        clean_view = torch.tensor(clean_mask[part].tolist(), dtype=torch.bool, device=DEVICE)
        data = (*terms, action.kernel, action.main, action.image, target, label,
                confidence>=learned.PSEUDO_MIN, margin(reader(terms[0]), label), clean_view)
        if replay is None:
            replay = tuple(v.new_empty((len(clean), *v.shape[1:])) for v in data)
        for bank, value in zip(replay, data, strict=True):
            bank[part].copy_(value)
    if not all(torch.isfinite(bank).all() for bank in replay):
        raise FloatingPointError('Nonfinite source precision replay')
    accepted, anchor_margin, clean_view = replay[-3:]
    masks = (accepted & (anchor_margin<=0) & ~clean_view, accepted & (anchor_margin>0) & ~clean_view, clean_view)
    strata = tuple(mask.nonzero().flatten() for mask in masks)
    if any(not len(values) for values in strata):
        raise ValueError('Expected source anchor errors, correct impaired packets, and clean packets')
    return replay, strata


def fit(rt, dataset):
    started = monotonic()
    root, project = Path(rt['run_root']), Path(rt['project'])
    torch.manual_seed(SEED)
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(project, dataset)
    model = SpectralPrecision().to(DEVICE)
    with torch.no_grad():
        probe = as_complex(packets[np.asarray(ids[:2])])
        terms = encode(probe, prepare)
        restored = model(*terms)
        if restored.shape!=(2, NATIVE_LENGTH[dataset]) or not torch.equal(restored, terms[0]):
            raise ValueError('Expected exact anchor identity on real native source IQ')
        action = terms[-1]
        replay_action = Action(action.kernel, action.main, action.image)
        signal = terms[2]
        torch.testing.assert_close(replay_action(signal), action(signal), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(replay_action.adjoint(signal), action.adjoint(signal), atol=2e-6, rtol=2e-6)
        if not torch.isfinite(reader(restored)).all():
            raise FloatingPointError('Nonfinite frozen default-head source smoke')
    print('SPECTRAL_PRECISION_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    clean, observed, clean_mask, positions = source_views(packets, ids, dataset)
    replay, strata = build_replay(observed, clean, clean_mask, prepare, reader, dataset)
    print('SPECTRAL_PRECISION_SOURCE_REPLAY', dataset, [len(group) for group in strata], flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    batch = BATCH[dataset]
    per_step = (batch//2, batch//4, batch//4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    for step in range(1, STEPS+1):
        chosen = torch.cat([group[torch.randint(len(group), (n,), device=DEVICE, generator=generator)]
                            for group, n in zip(strata, per_step, strict=True)])
        *terms, kernel, main, image, ref, label, accepted, anchor_margin, clean_view = (v[chosen] for v in replay)
        estimate = model(*terms, Action(kernel, main, image))
        loss = learned.fidelity_loss(reader, estimate, terms[0], ref, label, accepted, anchor_margin, clean_view)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step == 1 and not bool(norm > 0)):
            raise FloatingPointError('Expected finite nonzero first precision update')
        optimizer.step()
        scheduler.step()
        if step==1 or step%50==0:
            print('SPECTRAL_PRECISION_TRAIN', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    proof = fixed_proof(dataset)
    proof.update(params=sum(p.numel() for p in model.parameters()), seconds=monotonic()-started,
                 source_stratum_counts=[len(group) for group in strata],
                 source_pseudo_label_count=int(replay[-3].sum()), source_clean_count=int(clean_mask.sum()),
                 teacher_forward_samples=2*len(positions)+STEPS*batch+2,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    out = root/'source'/dataset
    out.mkdir(parents=True, exist_ok=False)
    with (out/'source_positions.npy').open('xb') as stream:
        np.save(stream, positions, allow_pickle=False)
    torch.save(dict(proof=proof, weights=model.state_dict()), out/'gain.pt')
    write(out/'fit.json', proof)


def predict(rt, dataset):
    root, project = Path(rt['run_root']), Path(rt['project'])
    proofs = {name:read(root/'source'/name/'fit.json') for name in base.ROWS}
    for name, proof in proofs.items():
        if any(proof.get(key)!=value for key,value in fixed_proof(name).items()):
            raise ValueError('Expected both fixed eligible source rows before target prediction')
    proof = proofs[dataset]
    state = torch.load(root/'source'/dataset/'gain.pt', map_location=DEVICE, weights_only=True)
    if state['proof']!=proof:
        raise ValueError('Wrong frozen spectral precision checkpoint')
    model = SpectralPrecision().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(state['weights'], strict=True)
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(project, dataset)

    @torch.no_grad()
    def restore(received):
        return model(*encode(received, prepare))

    probe = packets[np.asarray(ids[:2])]
    previous.measure(reader, lambda x:(restore(x),), probe, root/'source'/dataset/'b1.json')
    code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt, dataset, PANEL, restore, reader, probe, proof['params'], lora_code=code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the registered precision run and GPU')
    numerical_policy()
    (fit if phase=='fit' else predict)(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, PANEL.exclude_wisig_runs,
                             wisig_gpu=wisig_gpu, fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    work = sub.add_parser('worker')
    work.add_argument('runtime', type=Path)
    work.add_argument('dataset', choices=tuple(base.ROWS))
    work.add_argument('phase', choices=('fit', 'predict'))
    launch = sub.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+option, type=Path, required=True)
    for option in ('gpu', 'wisig-gpu'):
        launch.add_argument('--'+option, type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
