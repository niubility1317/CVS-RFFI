"""Train both scratch fusion restorers on their registered source roles only."""
import argparse
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_restoration.models import complex_iq, pair

RUNS = {'lora': '20261129-phase1-lora-scratchfusion-s2026114761-r01',
        'wisig': '20261129-phase1-wisig-scratchfusion-s2026114777-r01'}
SEEDS = {'lora': 2026114761, 'wisig': 2026114777}
STEPS = {'lora': 3000, 'wisig': 3000}
GPUS = {'lora': 1, 'wisig': 7}
MIN_FREE_MIB = {'lora': 12288, 'wisig': 6144}


def source_loss(output, clean, teacher):
    """Source clean and fixed same-contract teacher, never target observations."""
    power = clean.abs().square().mean(-1).clamp_min(1e-8)
    wave = (output - clean).abs().square().mean(-1) / power
    imitation = (output - teacher).abs().square().mean(-1) / power
    return wave.mean() + .5 * imitation.mean()


def verify_first_step(parts):
    """The real-source launch smoke must exercise every new recovery component."""
    for name, module in parts.items():
        gradients = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        if (not gradients or any(not bool(torch.isfinite(g).all()) for g in gradients)
                or not any(bool(g.abs().sum() > 0) for g in gradients)):
            raise ValueError(f'No finite nonzero source gradient for {name}')


def lora_fit(rt):
    from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
    from experiments.pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation
    joint, native, old, contract, reader, tracker, teacher, old_r17 = boot(rt)
    del old_r17
    source = Path(old['source_root'])
    labeled, _, _, _ = joint.source_role(source, contract, 'L_s')
    unlabeled, _, _, _ = joint.source_role(source, contract, 'U_s')
    labels = joint.training_labels(source, contract)
    if len(labels) != len(labeled):
        raise ValueError('Source L labels and packets differ')
    seed, steps = SEEDS['lora'], STEPS['lora']
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed + 1)
    anchor = native.task_model(None, DEVICE)
    anchor.core.innovation = SpectralInnovation(phase_aware=True).to(DEVICE)
    model = LoRaScratchFusion(anchor).to(DEVICE).train()
    model.anchor.tracker.requires_grad_(False).eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-6)
    accepted = 0
    started = monotonic()
    for step in range(1, steps + 1):
        li = rng.choice(len(labeled), 2, replace=False)
        ui = rng.choice(len(unlabeled), 2, replace=False)
        raw = as_complex(np.concatenate((labeled[li], unlabeled[ui])))
        # Generic independent source perturbations; simulated action/noise are not consumed.
        clean, observed = native.source_pair(raw, generator)[:2]
        with torch.no_grad():
            clean_ap, _ = joint.normalize_aperture(tracker.aperture(clean))
            confidence, pseudo = reader(clean_ap)[0][2:].softmax(-1).max(-1)
            baseline = teacher(observed)[0]
        output = model(observed)
        clean_output = model(clean)
        aperture, _ = joint.normalize_aperture(tracker.aperture(output))
        logits = reader(aperture)[0]
        targets = torch.cat((torch.as_tensor(labels[li], device=DEVICE, dtype=torch.long), pseudo))
        active = torch.cat((torch.ones(2, dtype=torch.bool, device=DEVICE), confidence >= .95))
        ce = (F.cross_entropy(logits, targets, reduction='none') * active).sum() / active.sum()
        loss = ce + .3 * source_loss(output, clean, baseline) + 2. * (clean_output-clean).abs().square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            verify_first_step(dict(anchor=model.anchor.core, coarse=model.r17.coarse,
                                   action=model.r17.estimator, priors=model.r17.priors, gain=model.gain))
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite LoRa source loss')
        optimizer.step()
        scheduler.step()
        accepted += int(active[2:].sum())
        if step == 1 or step % 50 == 0:
            print('LORA_SCRATCH_FIT', step, float(loss.detach()), float(grad), flush=True)
    return model, dict(dataset='lora', seed=seed, updates=steps, source_L_pool=len(labeled),
        source_U_pool=len(unlabeled), L_exposures=steps*2, U_exposures=steps*2,
        accepted_pseudolabels=accepted, pseudo_threshold=.95, F_frozen=True, U_truth_reads=0,
        V_reads=0, target_reads=0, exact_action_reads=0, training_channel='generic independent perturbation',
        source_teacher='same-contract frozen native real gain; training only',
        initialization='fresh packet anchor, in-phase gain, R02, R07, R17 and fusion gain',
        seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())


def wisig_fit(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    from experiments.pamf_lora_main.dura_real_gain_fit import wisig_models
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura
    from experiments.pamf_lora_main.dura_real_gain_wisig_matched_carrier_train import source_residual_views
    numerical_policy()
    project = Path(rt['project'])
    # Activate the frozen DURA release before other historical package paths.
    teacher = load_dura(project)
    from experiments.pamf_lora_main.dura_real_gain_scratch import WiSigScratchFusion
    source, allowed, unused_old_r17 = wisig_models(project, rt['frozen_sources'])
    del unused_old_r17
    cache = project / 'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache'
    receivers = np.load(cache / 'train/rx.npy', mmap_mode='r', allow_pickle=False)
    days = np.load(cache / 'train/day.npy', mmap_mode='r', allow_pickle=False)
    if receivers.shape != (len(source),) or days.shape != (len(source),):
        raise ValueError('Source receiver/date metadata differ')
    seed, steps = SEEDS['wisig'], STEPS['wisig']
    domains = tuple((rx, day) for rx in (1, 3, 4, 6, 8) for day in (1, 2, 3))
    rng = np.random.default_rng(seed + 4)
    indices = np.sort(np.concatenate([rng.choice(allowed[(receivers[allowed] == rx) & (days[allowed] == day)],
                                                 300, replace=False) for rx, day in domains]))
    if len(indices) != 4500 or len(np.unique(indices)) != 4500:
        raise ValueError('Expected 4500 distinct authorized source U packets')
    pools = {(rx, day): np.flatnonzero((receivers[indices] == rx) & (days[indices] == day)) for rx, day in domains}
    prep = monotonic()
    views = source_residual_views(project, source, indices)
    prep_seconds = monotonic() - prep
    with (Path(rt['run_root']) / 'train-source-indices.npy').open('xb') as stream:
        np.save(stream, indices, allow_pickle=False)
    torch.manual_seed(seed)
    model = WiSigScratchFusion().to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-6)
    rng = np.random.default_rng(seed)
    started = monotonic()
    for step in range(1, steps + 1):
        selected = np.asarray([rng.choice(pools[domain]) for domain in domains])
        observed = as_complex(views[step % 2][selected])
        clean = as_complex(source[indices[selected]])
        with torch.no_grad():
            baseline = complex_iq(teacher(pair(observed))[0].clone())
        output = model(observed)
        clean_output = model(clean)
        loss = source_loss(output, clean, baseline) + 2. * (clean_output-clean).abs().square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            verify_first_step(dict(dura_coarse=model.dura.frozen.coarse,
                                   dura_action=model.dura.frozen.estimator, dura_prior=model.dura.prior,
                                   r17_coarse=model.r17.frozen.coarse, r17_action=model.r17.frozen.estimator,
                                   r17_prior=model.r17.prior, gain=model.gain))
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite WiSig source loss')
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 50 == 0:
            print('WISIG_SCRATCH_FIT', step, float(loss.detach()), float(grad), flush=True)
    return model, dict(dataset='wisig', seed=seed, updates=steps, U_pool=len(indices),
        U_exposures=steps*len(domains), source_views=2, F_reads=0, TX_reads=0, pseudo_labels=0,
        V_reads=0, target_reads=0, preparation_seconds=prep_seconds,
        source_teacher='same-contract fixed DURA v1; training only',
        initialization='fresh DURA, R17 and real frequency mix', seconds=monotonic()-started,
        peak_cuda_bytes=torch.cuda.max_memory_allocated())


def fit(rt):
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected registered scratch run')
    model, proof = (lora_fit if dataset == 'lora' else wisig_fit)(rt)
    torch.cuda.synchronize()
    proof.update(status='SOURCE_FROZEN', parameters=sum(p.numel() for p in model.parameters()))
    root = Path(rt['run_root'])
    with (root / 'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root / 'fit.json', proof)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected registered scratch run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = GPUS[dataset]
        lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                         '--format=csv,noheader,nounits'], text=True).splitlines()
        free = dict(tuple(int(v.strip()) for v in line.split(',')) for line in lines)
        if free[gpu] < MIN_FREE_MIB[dataset]:
            raise RuntimeError('Preregistered GPU lacks the required free memory')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root / 'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'fit', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root / 'state.json', dict(status='FIT', pid=proc.pid, gpu=gpu), exclusive=False)
            if proc.wait():
                raise RuntimeError('Source training failed; partial artifacts retained')
        write(root / 'state.json', dict(status='SOURCE_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, LORA_GAIN, WISIG_PARENT
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import R69_RUN, R69_RELEASE
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project, run = PurePosixPath(rt['project']), RUNS[dataset]
    runs, releases = project / 'runs', project / 'releases'
    external = ([runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release'] if dataset == 'lora' else
                [runs/R69_RUN, runs/WISIG_PARENT, releases/R69_RELEASE,
                 runs/'20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache',
                 releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release'])
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              external_releases=[str(path) for path in external])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'fit'):
        commands.add_parser(action).add_argument('runtime', type=Path)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        fit(read(args['runtime']))
