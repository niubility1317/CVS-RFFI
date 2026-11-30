"""Learn signed real frequency gains on frozen DURA correction directions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import complex_packet, source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin
from experiments.pamf_restoration.data import SCENES


SEED = 2026113083
RUN = f'20261130-phase1-shared-learned-physical-gain-s{SEED}-r02'
MODULE = 'experiments.pamf_lora_main.shared_learned_physical_gain'
PANEL = base.ScreenPanel(RUN, 'learned_physical_gain', SEED, 'b200_mini_2', 1000, base.RUN)
POOL = {'lora': 2400, 'wisig': 3600}
BATCH = {'lora': 12, 'wisig': 48}
STEPS = 700
PSEUDO_MIN = .95
MAX_GAIN = .5


def phase_to(wave, anchor):
    dot = (anchor*wave.conj()).sum(-1, keepdim=True)
    magnitude = dot.abs()
    return torch.where(magnitude > 1e-8, dot/magnitude.clamp_min(1e-8), torch.ones_like(dot))


@torch.no_grad()
def encode(received, prepare):
    """Build two native spectral directions and a shared 16-band feature map."""
    anchor, observed, other, action, variance, scale = prepare(received)
    reference = anchor if scale is None else anchor/scale
    back = action.adjoint(observed-action(reference))
    difference = other*phase_to(other, reference)-reference
    if scale is not None:
        back, difference = back*scale, difference*scale
    width = min(1024, received.shape[-1])

    def bands(wave):
        values = torch.fft.fft(wave.unflatten(-1, (-1, width)), norm='ortho')
        return values.unflatten(-1, (base.BANDS, width//base.BANDS))

    y, a, d, r = (bands(wave) for wave in (received, anchor, difference, back))
    power = tuple(value.abs().square().mean((1, 3)) for value in (y, a, d, r))
    reference_power = packet_scale(anchor).square()
    relative_power = tuple((value/reference_power).log1p() for value in power)
    overlap = (d.conj()*r).mean((1, 3))/(power[2]*power[3]).clamp_min(1e-16).sqrt()
    anchor_overlap = (a.conj()*r).mean((1, 3))/(power[1]*power[3]).clamp_min(1e-16).sqrt()
    noise = variance.reshape(len(received), -1).mean(-1, keepdim=True).log1p().expand_as(power[0])
    axes = torch.stack((d, r), dim=1)
    keep_dc = torch.arange(width, device=axes.device).ne(0).reshape(base.BANDS, width//base.BANDS)
    features = torch.stack((*relative_power, overlap.real, overlap.imag,
                            anchor_overlap.real, anchor_overlap.imag, noise), 1)
    return anchor, axes*keep_dc, features.clamp(-8, 8)


class BandGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Sequential(nn.Conv1d(9, 32, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                  nn.Conv1d(32, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                  nn.Conv1d(24, 2, 1))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, anchor, axes, features):
        gain = MAX_GAIN*self.gain(features).tanh()
        spectrum = (axes*gain[:, :, None, :, None]).sum(1).flatten(-2)
        edit = torch.fft.ifft(spectrum, norm='ortho').flatten(-2)
        apply = (base.MAX_RELATIVE_CHANGE*packet_scale(anchor)/packet_scale(edit)).clamp_max(1)
        return anchor + apply*edit


def source_scene(i):
    rendering = i % 10
    if rendering == 0:
        return 'clean'
    if rendering <= 5:
        return SCENES[-1]
    return SCENES[(i//10*4+rendering-6) % 5]


def source_views(packets, ids, dataset):
    """Use the registered Full simulator family with independent source identities."""
    from leo_practical.channel import Config, normalize_input

    rng = np.random.default_rng(SEED)
    positions = rng.choice(ids, POOL[dataset], replace=False)
    length = 8192 if dataset == 'lora' else 256
    clean = np.stack([normalize_input(complex_packet(packets[int(index)], length))[0] for index in positions])
    scenes = np.asarray([source_scene(i) for i in range(len(positions))])
    if dataset == 'lora':
        from experiments.pamf_lora_main.w24_native_full import native_full_view

        def lo_view(i):
            return native_full_view(clean[i], str(scenes[i]), f'synthetic-source-{int(i)%5}',
                                    int(positions[i]), f'shared-source-full-{SEED}')

        with ThreadPoolExecutor(max_workers=4) as pool:
            observed = np.stack(list(pool.map(lo_view, range(len(positions)))))
    else:
        from leo_practical.batch import apply_leo_practical_channel_batch

        observed = clean.copy()
        for scene in SCENES:
            ix = np.flatnonzero(scenes == scene)
            values = np.stack((clean[ix].real, clean[ix].imag), 1).astype(np.float32)
            cfg = Config(fs_hz=25e6, fc_hz=2462e6, scenario=scene, processing_route='full',
                         mode='post_sync', equalization_enabled=False, reference_snr_db=30., boundary='reflect')
            changed, _, _ = apply_leo_practical_channel_batch(
                values, cfg, seed=SEED, sample_ids=[f'source-u-{n}' for n in positions[ix]],
                session_ids=[f'synthetic-source-{i%5}' for i in ix], receiver_seed=SEED+2,
                realization_namespace=f'shared-source-full-{SEED}', normalize_input_rms=False, return_meta=False)
            observed[ix] = changed[:, 0]+1j*changed[:, 1]
    if clean.dtype != np.complex64:
        clean = clean.astype(np.complex64)
    return clean, observed.astype(np.complex64, copy=False), scenes, positions


def objective(model, reader, anchor, axes, features, clean, label, accepted, anchor_margin, clean_view):
    estimate = model(anchor, axes, features)
    candidate_margin = margin(reader(estimate), label)
    protected = accepted & (anchor_margin > 0)
    repair = accepted & ~protected
    base_power = packet_scale(anchor).flatten().square()
    edit_energy = (estimate-anchor).abs().square().mean(-1)/base_power
    target = clean*phase_to(clean, anchor)
    waveform = (estimate-target).abs().square().mean(-1)/base_power
    retain_cost = F.relu(anchor_margin.clamp_max(.25)-candidate_margin)
    repair_cost = F.relu(.15-candidate_margin)

    def masked_mean(values, mask):
        return (values*mask).sum()/mask.sum().clamp_min(1)

    return (3*masked_mean(retain_cost, protected)+masked_mean(repair_cost, repair)
            +.2*waveform.mean()+4*masked_mean(edit_energy, clean_view)+.1*edit_energy.mean())


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, architecture='BandGain', seed=SEED,
                steps=STEPS, pool=POOL[dataset], batch=BATCH[dataset], target_reads=0, V_reads=0, TX_reads=0,
                initialization='zero final real gain; exact frozen lawful anchor', source='U_s',
                teacher='W24 E104 default head' if dataset == 'lora' else 'Tri-SIG-TIME SSL F0 default head',
                pseudo_threshold=PSEUDO_MIN, selection='fixed final update')


def fit(rt, dataset):
    project, root = Path(rt['project']), Path(rt['run_root'])
    torch.manual_seed(SEED)
    source_iq, source_ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(project, dataset)
    model = BandGain().to(DEVICE)
    start = monotonic()
    smoke = as_complex(source_iq[np.asarray(source_ids[:2])])
    anchor, axes, features = encode(smoke, prepare)
    initial = model(anchor, axes, features)
    if not torch.equal(initial, anchor) or not torch.isfinite(reader(initial)).all():
        raise ValueError('Real checkpoint source smoke or identity initialization failed')
    print('LEARNED_GAIN_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    clean, observed, scenes, indices = source_views(source_iq, source_ids, dataset)
    print('LEARNED_GAIN_SOURCE_VIEWS_READY', dataset, len(indices), flush=True)
    memory = []
    cache_batch = base.ROWS[dataset][2]
    with torch.no_grad():
        for i in range(0, len(indices), cache_batch):
            sl = slice(i, i+cache_batch)
            reference = as_complex(clean[sl])
            anchor, axes, features = encode(as_complex(observed[sl]), prepare)
            clean_logits = reader(reference)
            score, label = clean_logits.softmax(-1).max(-1)
            keep = torch.tensor((scenes[sl] == 'clean').tolist(), dtype=torch.bool, device=DEVICE)
            memory.append((anchor, axes, features, reference, label, score >= PSEUDO_MIN,
                           margin(reader(anchor), label), keep))
        replay = tuple(torch.cat(values) for values in zip(*memory, strict=True))
    del memory
    if not all(torch.isfinite(values).all() for values in replay):
        raise FloatingPointError('Nonfinite frozen source replay')
    encode_seconds = monotonic()-start
    print('LEARNED_GAIN_REPLAY_READY', dataset, len(indices), flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    for step in range(1, STEPS+1):
        draw = torch.randperm(len(indices), generator=generator, device=DEVICE)[:BATCH[dataset]]
        loss = objective(model, reader, *(value[draw] for value in replay))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step == 1 and not bool(norm > 0)):
            raise ValueError('Expected a finite and nonzero first learned gain update')
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print('LEARNED_GAIN_TRAIN', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    _, _, _, _, _, eligible, baseline_margin, _ = replay
    proof = dict(fixed_proof(dataset), params=sum(p.numel() for p in model.parameters()),
                 simulation='independent Full post-sync/noeq source practical simulation', source_scenes={
                     k: int((scenes == k).sum()) for k in ('clean', *SCENES)},
                 pseudo_accepted=int(eligible.sum()), source_repair_eligible=int((eligible & (baseline_margin <= 0)).sum()),
                 source_exposures=STEPS*BATCH[dataset], seconds=monotonic()-start, replay_seconds=encode_seconds,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    dest = root/'source'/dataset
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/'gain.pt').open('xb') as file:
        torch.save(dict(weights=model.state_dict(), proof=proof), file)
    write(dest/'fit.json', proof)
    with (dest/'u_positions.npy').open('xb') as file:
        np.save(file, indices, allow_pickle=False)


def predict(rt, dataset):
    project, root = Path(rt['project']), Path(rt['run_root'])
    proofs = {key: read(root/'source'/key/'fit.json') for key in base.ROWS}
    if any(any(proofs[key].get(k) != v for k, v in fixed_proof(key).items()) for key in base.ROWS):
        raise ValueError('Both fixed source checkpoints are required before prediction')
    proof = proofs[dataset]
    payload = torch.load(root/'source'/dataset/'gain.pt', map_location=DEVICE, weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Wrong source gain checkpoint')
    model = BandGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(payload['weights'], strict=True)
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(project, dataset)

    def restore(received):
        return model(*encode(received, prepare))

    base.predict_on_panel(rt, dataset, PANEL, restore, reader, packets[np.asarray(ids[:2])], proof['params'])


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu']):
        raise ValueError('Expected the registered learned gain experiment worker')
    numerical_policy()
    (fit if phase == 'fit' else predict)(rt, dataset)


def dispatch(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    gpu = rt['gpu']
    if rt['run_id'] != RUN or root != project/'runs'/RUN or gpu not in free_gpus():
        raise ValueError('Expected the registered unused output and available GPU')
    root.mkdir(exist_ok=False)
    state = dict(run_id=RUN, gpu=gpu, target_truth_read=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    try:
        for phase in ('fit', 'predict'):
            for dataset in base.ROWS:
                with (root/f'{phase}-{dataset}.log').open('x', encoding='utf-8') as log:
                    cmd = [rt['python'], '-u', '-m', MODULE, 'worker', str(runtime), dataset, phase]
                    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    write(root/'state.json', dict(state, status='RUNNING', dataset=dataset, phase=phase, worker=proc.pid), exclusive=False)
                    if proc.wait():
                        raise RuntimeError(f'{dataset} {phase} worker failed')
        write(root/'state.json', dict(state, status=base.COMPLETE, datasets=list(base.ROWS), views=list(base.VIEWS)), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(state, status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, gpu):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    parents = (base.LORA_GAIN, base.LORA_ACTION, base.WISIG_PARENT, base.WISIG_CACHE, base.WISIG_PACKET,
               base.REAL_GAIN_RUN, base.CONTROL, base.TARGET_WISIG, base.RUN)
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), gpu=gpu,
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              external_releases=[str(runs/name) for name in parents] + [str(releases/source.REFERENCE),
                  str(releases/base.TARGET_LORA), str(project/'local_artifacts'/base.EXPOSURE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    entry = commands.add_parser('worker')
    entry.add_argument('runtime', type=Path)
    entry.add_argument('dataset', choices=tuple(base.ROWS))
    entry.add_argument('phase', choices=('fit', 'predict'))
    launch = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+field, type=Path, required=True)
    launch.add_argument('--gpu', type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[args.pop('command')](**args)


if __name__ == '__main__':
    main()
