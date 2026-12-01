"""Fresh fusion with persistent source-teacher branch constraints."""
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
from experiments.pamf_lora_main.dura_real_gain_scratch_train import verify_first_step
from experiments.pamf_restoration.models import complex_iq, pair

RUNS = {'lora': '20261130-phase1-lora-multiview-s2026114913-r01',
        'wisig': '20261130-phase1-wisig-source-r17-mv-s2026114961-r01'}
SEEDS = {'lora': 2026114913, 'wisig': 2026114961}
GPUS = {'lora': 1, 'wisig': 5}
MIN_FREE_MIB = {'lora': 10240, 'wisig': 4096}
PHASE_STEPS = 6000
STEPS = 3*PHASE_STEPS
SOURCE_SCENES = ('practical_high', 'practical_mid', 'practical_low_suburban',
                 'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')


def phase_of(step):
    if not 1 <= step <= STEPS:
        raise ValueError('Step outside fixed source schedule')
    return ('anchor', 'physical', 'joint')[(step-1)//PHASE_STEPS]


def teacher_loss(output, clean, teacher):
    power = clean.abs().square().mean(-1).clamp_min(1e-8)
    imitation = (output-teacher).abs().square().mean(-1)/power
    reconstruction = (output-clean).abs().square().mean(-1)/power
    return 2.*imitation.mean() + .1*reconstruction.mean()


def branch_retention(anchor, physical, clean, teacher_anchor, teacher_physical):
    return .5 * (teacher_loss(anchor, clean, teacher_anchor.detach()) +
                 teacher_loss(physical, clean, teacher_physical.detach()))


@torch.no_grad()
def wisig_teacher_target(source_r17, observed):
    return source_r17(observed)[0].detach()


def _source_observation_groups(project, source, groups, namespace, *, normalize_rms=False):
    from concurrent.futures import ThreadPoolExecutor
    from leo_practical.channel import Config
    from leo_practical.batch import apply_leo_practical_channel_batch

    reference = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache/train'
    ids = np.load(reference/'physical_ids.npy', mmap_mode='r', allow_pickle=False)
    rx = np.load(reference/'rx.npy', mmap_mode='r', allow_pickle=False)
    day = np.load(reference/'day.npy', mmap_mode='r', allow_pickle=False)
    if any(len(x) != len(source) for x in (ids, rx, day)):
        raise ValueError('Source metadata differs from source U order')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for scene, indices in groups:
            cfg = Config(fs_hz=25e6, fc_hz=2450e6, scenario=scene,
                         processing_route='residual', mode='post_sync', equalization_enabled=False,
                         reference_snr_db=30., boundary='reflect')

            def generate(index):
                record=np.asarray(source[index],dtype=np.float64 if normalize_rms else None)
                received, _, _ = apply_leo_practical_channel_batch(
                    record[None], cfg, seed=2026101901,
                    sample_ids=[str(ids[index])], session_ids=[f'rx{rx[index]}:day{day[index]}:eq1'],
                    realization_namespace=f'{namespace}/{scene}',
                    receiver_seed=2026101902, normalize_input_rms=normalize_rms, return_meta=True)
                return received[0]

            view = np.stack(list(pool.map(generate, map(int, indices))))
            if view.shape != (len(indices), *source.shape[1:]) or not np.isfinite(view).all():
                raise ValueError('Invalid source-only residual observations')
            print('WISIG_SOURCE_VIEW', scene, len(indices), flush=True)
            yield view


def source_six_views(project, source, indices, *, namespace='wisig-multiview-source'):
    groups = ((scene,indices) for scene in SOURCE_SCENES)
    return list(_source_observation_groups(project,source,groups,namespace))


def _render_source_chunk(archive_code, scene, namespace, records, sample_ids, sessions, normalize_rms):
    if archive_code not in sys.path:
        sys.path.insert(0, archive_code)
    from leo_practical.channel import Config
    from leo_practical.batch import apply_leo_practical_channel_batch

    config = Config(fs_hz=25e6, fc_hz=2450e6, scenario=scene, processing_route='residual',
                    mode='post_sync', equalization_enabled=False, reference_snr_db=30., boundary='reflect')
    if normalize_rms:
        records=np.asarray(records,dtype=np.float64)
    observed, _, _ = apply_leo_practical_channel_batch(
        records, config, seed=2026101901, sample_ids=sample_ids, session_ids=sessions,
        realization_namespace=f'{namespace}/{scene}', receiver_seed=2026101902,
        normalize_input_rms=normalize_rms, return_meta=False)
    return observed


def _parallel_routed_source(project, source, indices, groups, namespace, archive_code, normalize_rms):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    meta = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache/train'
    physical, rx, day = (np.load(meta/(name+'.npy'), mmap_mode='r', allow_pickle=False)
                         for name in ('physical_ids', 'rx', 'day'))
    if any(len(field) != len(source) for field in (physical, rx, day)):
        raise ValueError('Source metadata differs from source U order')
    observed = np.empty((len(indices), *source.shape[1:]), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context('spawn')) as pool:
        pending = []
        for scene, selected in groups:
            for start in range(0, len(selected), 96):
                positions = selected[start:start+96]
                rows = indices[positions]
                future = pool.submit(_render_source_chunk, archive_code, scene, namespace, source[rows],
                                     physical[rows].tolist(), [f'rx{rx[i]}:day{day[i]}:eq1' for i in rows],normalize_rms)
                pending.append((positions, future))
        for positions, future in pending:
            chunk = future.result()
            if chunk.shape != (len(positions), *source.shape[1:]) or not np.isfinite(chunk).all():
                raise ValueError('Invalid source-only residual observations')
            observed[positions] = chunk
    return observed


def source_routed_view(project,source,indices,routes,*,namespace,archive_code=None,normalize_rms=False):
    """Generate exactly the assigned same-contract residual view of each source row."""
    if routes.shape != indices.shape or ((routes<0)|(routes>=len(SOURCE_SCENES))).any():
        raise ValueError('One valid scenario assignment per source row required')
    positions = [np.flatnonzero(routes==i) for i in range(len(SOURCE_SCENES))]
    groups = [(scene,p) for scene,p in zip(SOURCE_SCENES,positions,strict=True) if len(p)]
    if archive_code is not None:
        return _parallel_routed_source(project, source, indices, groups, namespace, str(archive_code), normalize_rms)
    observations = np.empty((len(indices),*source.shape[1:]),dtype=np.float32)
    views = _source_observation_groups(project,source,((s,indices[p]) for s,p in groups),namespace,
                                       normalize_rms=normalize_rms)
    for (_, selected), view in zip(groups,views,strict=True):
        observations[selected] = view
    return observations


def optimizer_for(model):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, PHASE_STEPS, eta_min=1e-6)
    return optimizer, schedule


def lora_fit(rt):
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
    from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion
    from experiments.pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation
    joint, native, old, contract, reader, tracker, teacher, physical_teacher = boot(rt)
    source = Path(old['source_root'])
    labeled, _, _, _ = joint.source_role(source, contract, 'L_s')
    unlabeled, _, _, _ = joint.source_role(source, contract, 'U_s')
    labels = joint.training_labels(source, contract)
    if len(labels) != len(labeled):
        raise ValueError('Source L labels and packets differ')
    seed = SEEDS['lora']
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed+1)
    anchor = native.task_model(None, DEVICE)
    anchor.core.innovation = SpectralInnovation(phase_aware=True).to(DEVICE)
    model = LoRaScratchFusion(anchor).to(DEVICE).train()
    model.anchor.tracker.requires_grad_(False).eval()
    accepted, started, phase_times = 0, monotonic(), {}
    optimizer = schedule = None
    for step in range(1, STEPS+1):
        phase = phase_of(step)
        if (step-1) % PHASE_STEPS == 0:
            optimizer, schedule = optimizer_for(model)
            phase_start = monotonic()
        li = rng.choice(len(labeled), 2, replace=False)
        ui = rng.choice(len(unlabeled), 2, replace=False)
        raw = as_complex(np.concatenate((labeled[li], unlabeled[ui])))
        # Use only clean and observed; exact simulated action/noise never enter a loss.
        clean, observed = native.source_pair(raw, generator)[:2]
        with torch.no_grad():
            target = physical_teacher(observed) if phase == 'physical' else teacher(observed)[0]
            physical_target = physical_teacher(observed) if phase == 'joint' else None
            if phase != 'physical':
                clean_ap, _ = joint.normalize_aperture(tracker.aperture(clean))
                confidence, pseudo = reader(clean_ap)[0][2:].softmax(-1).max(-1)
        branch = model.anchor if phase == 'anchor' else model.r17 if phase == 'physical' else model
        output, clean_output = branch(observed), branch(clean)
        loss = teacher_loss(output, clean, target) + 2.*(clean_output-clean).abs().square().mean()
        if phase == 'joint':
            loss = loss + branch_retention(model.anchor(observed), model.r17(observed), clean,
                                           target, physical_target)
        if phase != 'physical':
            aperture, _ = joint.normalize_aperture(tracker.aperture(output))
            logits = reader(aperture)[0]
            targets = torch.cat((torch.as_tensor(labels[li], device=DEVICE, dtype=torch.long), pseudo))
            active = torch.cat((torch.ones(2, dtype=torch.bool, device=DEVICE), confidence >= .95))
            loss = loss + (F.cross_entropy(logits, targets, reduction='none')*active).sum()/active.sum()
            accepted += int(active[2:].sum())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if (step-1) % PHASE_STEPS == 0:
            parts = (dict(anchor=model.anchor.core, inphase=model.anchor.core.innovation) if phase == 'anchor' else
                     dict(coarse=model.r17.coarse, action=model.r17.estimator, priors=model.r17.priors) if phase == 'physical' else
                     dict(anchor=model.anchor.core, coarse=model.r17.coarse, action=model.r17.estimator,
                          priors=model.r17.priors, gain=model.gain))
            verify_first_step(parts)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite LoRa source loss')
        optimizer.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('LORA_STAGED_FIT', step, phase, float(loss.detach()), float(grad), flush=True)
        if step % PHASE_STEPS == 0:
            phase_times[phase] = monotonic()-phase_start
    return model, dict(dataset='lora', seed=seed, updates=STEPS, phase_steps=PHASE_STEPS,
        phase_times=phase_times, source_L_pool=len(labeled), source_U_pool=len(unlabeled),
        L_exposures=2*STEPS, U_exposures=2*STEPS, E104_exposures_each_role=4*PHASE_STEPS,
        accepted_pseudolabels=accepted, pseudo_threshold=.95, F_frozen=True, U_truth_reads=0,
        joint_branch_teacher_weight=.5,
        V_reads=0, target_reads=0, exact_action_reads=0, training_channel='generic independent perturbation',
        source_teachers='same-contract original native realgain and R17, training only',
        initialization='fresh packet anchor, in-phase gain, R02, R07, R17 and fusion gain',
        seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())


def wisig_fit(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    from experiments.pamf_lora_main.dura_real_gain_fit import wisig_models
    numerical_policy()
    project = Path(rt['project'])
    source, allowed, physical_teacher = wisig_models(project, rt['frozen_sources'])
    from experiments.pamf_lora_main.dura_real_gain_scratch import WiSigScratchFusion, _trainable_r17
    cache = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache'
    receivers = np.load(cache/'train/rx.npy', mmap_mode='r', allow_pickle=False)
    days = np.load(cache/'train/day.npy', mmap_mode='r', allow_pickle=False)
    if receivers.shape != (len(source),) or days.shape != (len(source),):
        raise ValueError('Source receiver/date metadata differ')
    seed = SEEDS['wisig']
    domains = tuple((rx, day) for rx in (1, 3, 4, 6, 8) for day in (1, 2, 3))
    rng = np.random.default_rng(seed+4)
    indices = np.sort(np.concatenate([rng.choice(allowed[(receivers[allowed] == rx) & (days[allowed] == day)],
                                                 300, replace=False) for rx, day in domains]))
    if len(indices) != 4500 or len(np.unique(indices)) != 4500:
        raise ValueError('Expected 4500 distinct authorized source U packets')
    pools = {(rx, day): np.flatnonzero((receivers[indices] == rx) & (days[indices] == day)) for rx, day in domains}
    preparation = monotonic()
    views = source_six_views(project, source, indices)
    preparation_seconds = monotonic()-preparation
    with (Path(rt['run_root'])/'train-source-indices.npy').open('xb') as stream:
        np.save(stream, indices, allow_pickle=False)
    torch.manual_seed(seed)
    model = WiSigScratchFusion().to(DEVICE).train()
    rng = np.random.default_rng(seed)
    started, phase_times = monotonic(), {}
    optimizer = schedule = None
    for step in range(1, STEPS+1):
        phase = phase_of(step)
        if (step-1) % PHASE_STEPS == 0:
            optimizer, schedule = optimizer_for(model)
            phase_start = monotonic()
        selected = np.asarray([rng.choice(pools[domain]) for domain in domains])
        observed = as_complex(views[(step-1) % len(SOURCE_SCENES)][selected])
        clean = as_complex(source[indices[selected]])
        target = wisig_teacher_target(physical_teacher, observed)
        physical_target = target if phase == 'joint' else None
        if phase == 'anchor':
            output = complex_iq(model.dura(pair(observed)))
            clean_output = complex_iq(model.dura(pair(clean)))
        elif phase == 'physical':
            output, clean_output = _trainable_r17(model.r17, observed), _trainable_r17(model.r17, clean)
        else:
            output, clean_output = model(observed), model(clean)
        loss = teacher_loss(output, clean, target) + 2.*(clean_output-clean).abs().square().mean()
        if phase == 'joint':
            anchor_output = complex_iq(model.dura(pair(observed)))
            physical_output = _trainable_r17(model.r17, observed)
            loss = loss + branch_retention(anchor_output, physical_output, clean, target, physical_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if (step-1) % PHASE_STEPS == 0:
            a = dict(dura_coarse=model.dura.frozen.coarse, dura_action=model.dura.frozen.estimator, dura_prior=model.dura.prior)
            b = dict(r17_coarse=model.r17.frozen.coarse, r17_action=model.r17.frozen.estimator, r17_prior=model.r17.prior)
            verify_first_step(a if phase == 'anchor' else b if phase == 'physical' else dict(**a, **b, gain=model.gain))
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite WiSig source loss')
        optimizer.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('WISIG_STAGED_FIT', step, phase, float(loss.detach()), float(grad), flush=True)
        if step % PHASE_STEPS == 0:
            phase_times[phase] = monotonic()-phase_start
    return model, dict(dataset='wisig', seed=seed, updates=STEPS, phase_steps=PHASE_STEPS,
        phase_times=phase_times, U_pool=len(indices), U_exposures=STEPS*len(domains), source_views=list(SOURCE_SCENES),
        F_reads=0, TX_reads=0, pseudo_labels=0, V_reads=0, target_reads=0,
        joint_branch_teacher_weight=.5, teacher_policy='source_preselected_r17',
        preparation_seconds=preparation_seconds, source_teachers='original R17 selected on source before target access, training only',
        initialization='fresh DURA, R17 and real frequency mix', seconds=monotonic()-started,
        peak_cuda_bytes=torch.cuda.max_memory_allocated())


def fit(rt):
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected staged scratch run')
    model, proof = (lora_fit if dataset == 'lora' else wisig_fit)(rt)
    torch.cuda.synchronize()
    proof.update(status='SOURCE_FROZEN', parameters=sum(p.numel() for p in model.parameters()))
    root = Path(rt['run_root'])
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected staged scratch run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = GPUS[dataset]
        lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                         '--format=csv,noheader,nounits'], text=True).splitlines()
        free = dict(tuple(int(v.strip()) for v in line.split(',')) for line in lines)
        if free[gpu] < MIN_FREE_MIB[dataset]:
            raise RuntimeError('Registered GPU lacks required free memory')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root/'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'fit', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root/'state.json', dict(status='FIT', pid=proc.pid, gpu=gpu), exclusive=False)
            if proc.wait():
                raise RuntimeError('Source training failed; partial artifacts retained')
        write(root/'state.json', dict(status='SOURCE_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, LORA_GAIN, WISIG_PARENT
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project, run = PurePosixPath(rt['project']), RUNS[dataset]
    runs, releases = project/'runs', project/'releases'
    external = ([runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release'] if dataset == 'lora' else
                [runs/WISIG_PARENT,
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
