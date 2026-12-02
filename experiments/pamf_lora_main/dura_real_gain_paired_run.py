"""Retrain the DURA channel estimator and priors on contract-matched paired clean IQ."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_inherited_screen as inherited
from experiments.pamf_lora_main import dura_real_gain_split_action_run as previous
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, WISIG_CACHE, as_complex
from experiments.pamf_lora_main.dura_real_gain_paired import (
    PhysicalResidualGain, channel_reprojection_loss, local_shape_objective, paired_objective,
)

RUNS = {'lora': '20261130-phase1-lora-paired-physical-s2026115169-r01',
        'wisig': '20261130-phase1-wisig-paired-physical-s2026115177-r01'}
SEEDS = {'lora': 2026115169, 'wisig': 2026115177}
RX = {'lora': 'b210_2', 'wisig': '1-1'}
COUNT = {'lora': 700, 'wisig': 1000}
GPU = {'lora': 5, 'wisig': 3}
STEPS = 2400
SHAPE_RUNS = {'lora': '20261130-phase1-lora-local-shape-s2026115185-r01',
              'wisig': '20261130-phase1-wisig-local-shape-s2026115193-r02'}
SHAPE_SEEDS = {'lora': 2026115185, 'wisig': 2026115193}
SHAPE_RX = {'lora': 'pluto_2', 'wisig': '1-1'}
SHAPE_COUNTS = {'lora': 1000, 'wisig': 700}
SHAPE_STEPS = 1200
SHAPE_LIMIT = .125
OLD_PLUTO_PANEL = '20261128-phase1-lora-balanced-guided-replicate-s2026113857-r01'
APERTURE_RUN = '20261130-phase1-lora-w24-aperture-s2026115201-r02'
APERTURE_PANEL = '20261128-phase1-lora-clean-listwise-replicate-s2026114105-r01'
APERTURE_RX, APERTURE_COUNT, APERTURE_SEED = 'n210_2', 1000, 2026115201
APERTURE_OBJECTIVE = 'w24_aperture_shape'
CHANNEL_RUNS = {'lora':'20261130-phase1-lora-paired-channel-s2026115281-r01',
                'wisig':'20261130-phase1-wisig-paired-channel-s2026115289-r01'}
CHANNEL_RX = {'lora':'rtl_8','wisig':'14-7'}
CHANNEL_COUNTS = dict.fromkeys(CHANNEL_RUNS,1200)
CHANNEL_SEEDS = {'lora':2026115281,'wisig':2026115289}
CHANNEL_PRIOR_PANELS = (*(name for name,_ in screen.WISIG_PANELS), previous.WISIG_RESERVE)
REPROJECTION_WEIGHT = .25


def uses_channel_reprojection(rt):
    return rt.get('run_id') == CHANNEL_RUNS[rt['dataset']]


def uses_local_shape(rt):
    dataset = rt['dataset']
    if dataset == 'lora' and rt['run_id'] == APERTURE_RUN:
        return True
    if rt['run_id'] == SHAPE_RUNS[dataset] or uses_channel_reprojection(rt):
        return True
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected paired physical recovery run')
    return False


def screen_spec(rt):
    dataset = rt['dataset']
    shape = uses_local_shape(rt)
    if uses_channel_reprojection(rt):
        return CHANNEL_RX[dataset], CHANNEL_COUNTS[dataset], CHANNEL_SEEDS[dataset]
    if rt['run_id'] == APERTURE_RUN:
        return APERTURE_RX, APERTURE_COUNT, APERTURE_SEED
    if shape:
        return SHAPE_RX[dataset], SHAPE_COUNTS[dataset], SHAPE_SEEDS[dataset]
    return RX[dataset], COUNT[dataset], SEEDS[dataset]


def select_panel(rt):
    dataset = rt['dataset']
    runs = Path(rt['project'])/'runs'
    shape = uses_local_shape(rt)
    receiver, count, seed = screen_spec(rt)
    if uses_channel_reprojection(rt):
        rng = np.random.default_rng(seed)
        if dataset=='lora':
            rows = dict(blind_order_indices=rng.choice(2000,count,replace=False).tolist())
        else:
            from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

            ids = np.load(runs/screen.REFERENCE/'physical_ids.npy',allow_pickle=False)
            eligible = receiver_indices(ids,2)
            old = [read(runs/name/'panel.json') for name in CHANNEL_PRIOR_PANELS]
            seen = {key for row in old for key in row['physical_ids']}
            remaining = eligible[~np.isin(ids[eligible],tuple(seen))]
            if any(row['receiver'] != receiver for row in old) or len(seen) != 2400 or len(remaining) != 21600:
                raise ValueError('Expected the previously exposed RX14-7 panel and its physical complement')
            selected = rng.choice(remaining,count,replace=False)
            rows = dict(physical_ids=ids[selected].tolist(),reference_indices=selected.tolist(),
                        excluded_panels=list(CHANNEL_PRIOR_PANELS))
        return dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,receiver=receiver,count=count,
                    seed=seed,historic_exposure=True,**rows)
    if dataset == 'lora':
        if shape:
            prior_panel = APERTURE_PANEL if rt['run_id'] == APERTURE_RUN else OLD_PLUTO_PANEL
            old = read(runs/prior_panel/'panel.json')
            before = set(old['blind_order_indices'])
            full = set(range(2000))
            if old['receiver'] != receiver or len(before) != 300 or not before <= full:
                raise ValueError('Expected the registered 300-packet LoRa panel')
            indices = np.random.default_rng(seed).choice(sorted(full-before), count, replace=False).tolist()
            return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=receiver, count=count, seed=seed,
                        historic_exposure=True, blind_order_indices=indices, excluded_panels=[prior_panel])
        excluded_names = (previous.LORA_PREVIOUS_PANEL, previous.RUNS['lora'])
        old, latest = [read(runs/x/'panel.json') for x in excluded_names]
        before, after = set(old['blind_order_indices']), set(latest['blind_order_indices'])
        pool = sorted(set(range(2000))-before-after)
        if (old['receiver'] != RX[dataset] or latest['receiver'] != RX[dataset] or
                len(before) != 300 or len(after) != 1000 or before.intersection(after) or len(pool) != COUNT[dataset]):
            raise ValueError('Expected complement of the two prior b210_2 panels')
        rows = dict(blind_order_indices=pool, excluded_panels=list(excluded_names))
    else:
        old = read(runs/inherited.RUNS['wisig']/'panel.json')
        used = set(old['physical_ids'])
        pool = set()
        expected = (600,300,300,300,300,300,300,300)
        for name, historical_count in zip(inherited.WISIG_PANELS, expected, strict=True):
            panel = read(runs/name/'panel.json')
            if panel['receiver'] != RX[dataset] or len(set(panel['physical_ids'])) != historical_count:
                raise ValueError('Unexpected historical receiver-only WiSig IDs')
            pool.update(panel['physical_ids'])
        if old['receiver'] != RX[dataset] or len(used) != 1000 or len(pool) != 2700 or not used <= pool:
            raise ValueError('Expected the registered 1-1 panel and its complement')
        if shape:
            latest = read(runs/RUNS['wisig']/'panel.json')
            seen = set(latest['physical_ids'])
            if latest['receiver'] != receiver or len(seen) != 1000 or not seen <= pool-used:
                raise ValueError('Expected the prior disjoint 1-1 paired panel')
            used.update(seen)
            if len(pool-used) != count:
                raise ValueError('Expected exactly 700 remaining 1-1 packet IDs')
        ids = np.random.default_rng(seed).choice(sorted(pool-used), count, replace=False).tolist()
        ordered = np.load(runs/screen.REFERENCE/'physical_ids.npy', allow_pickle=False)
        lookup = {str(value): i for i, value in enumerate(ordered)}
        rows = dict(physical_ids=ids, reference_indices=[lookup[value] for value in ids], excluded_panel=inherited.RUNS['wisig'])
        if shape:
            rows['excluded_panels'] = [inherited.RUNS['wisig'], RUNS['wisig']]
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=receiver,
                count=count, seed=seed, historic_exposure=True, **rows)


def models(rt, *, load_reader=False):
    if rt['dataset'] == 'lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_paths

        joint, _, source, allowed, anchor, physical, reader = lora_paths(rt, load_reader=load_reader)
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source, allowed, anchor, physical, reader = wisig_paths(rt, load_reader=load_reader,
                                                                uncompressed_anchor=uses_channel_reprojection(rt))
        joint = None
    if (reader is None) == load_reader:
        raise ValueError('Reader may be loaded only for evaluation')
    return joint, source, allowed, anchor, physical, reader


def source_views(rt, source, allowed, seed, *, smoke, wisig_per_domain=80):
    if rt['dataset'] == 'lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_full_source import lora_source_views

        return lora_source_views(rt, seed, smoke=smoke)

    from experiments.pamf_lora_main.dura_real_gain_multiview_source import source_six_views

    project = Path(rt['project'])
    cache = project/'runs'/WISIG_CACHE/'cache/train'
    rx = np.load(cache/'rx.npy', mmap_mode='r', allow_pickle=False)
    day = np.load(cache/'day.npy', mmap_mode='r', allow_pickle=False)
    if rx.shape != (len(source),) or day.shape != (len(source),):
        raise ValueError('WiSig source receiver/date metadata differs')
    rng = np.random.default_rng(seed)
    domains = [(a,b) for a in (1,3,4,6,8) for b in (1,2,3)]
    count = 1 if smoke else wisig_per_domain
    ids = np.concatenate([rng.choice(allowed[(rx[allowed]==a)&(day[allowed]==b)], count, replace=False) for a,b in domains])
    views = source_six_views(project, source, ids, namespace='wisig-paired-clean-source-v1')
    return source[ids], views, np.repeat(np.arange(len(domains)), count)


def physical_and_channel_projection(physical, raw, clean, dataset):
    if dataset == 'wisig':
        proposal, action = physical.solve(raw)
        return proposal, action(clean)

    from experiments.pamf_lora_main.w24_native_dura import capture_scale
    from experiments.pamf_restoration.models import complex_iq, pair

    scale = capture_scale(raw)
    observed = pair(raw / scale)
    coarse, action, variance = physical.estimate(observed)
    proposal = physical.unroll(observed,coarse,action,variance)
    return complex_iq(proposal) * scale, action(clean / scale) * scale


def train_step(gain, physical, anchor, clean, received, *, verify=False, batch_physical=False,
               objective=paired_objective, channel_dataset=None):
    ground_anchor, distorted_anchor = anchor(clean), anchor(received)

    def physical_pass(raw, reference):
        if channel_dataset is None:
            return physical(raw), None
        return physical_and_channel_projection(physical,raw,reference,channel_dataset)

    if batch_physical:
        reference = torch.cat((clean,clean),dim=0) if channel_dataset else None
        proposals, projected = physical_pass(torch.cat((clean,received),dim=0),reference)
        ground_proposal, distorted_proposal = proposals.split((len(clean), len(received)), dim=0)
        if projected is not None:
            ground_map, distorted_map = projected.split((len(clean), len(received)), dim=0)
    else:
        ground_proposal, ground_map = physical_pass(clean,clean)
        distorted_proposal, distorted_map = physical_pass(received,clean)
    ground, _ = gain(ground_anchor, clean, ground_proposal)
    recovered, _ = gain(distorted_anchor, received, distorted_proposal)
    if verify:
        torch.testing.assert_close(ground, ground_anchor, rtol=0, atol=0)
        torch.testing.assert_close(recovered, distorted_anchor, rtol=0, atol=0)
    loss = objective(clean, recovered, distorted_proposal, ground, ground_proposal, ground_anchor)
    if channel_dataset is not None:
        loss = loss + REPROJECTION_WEIGHT * (channel_reprojection_loss(distorted_map,received) +
                                              .5 * channel_reprojection_loss(ground_map,clean))
    return loss


def fit(rt, *, smoke=False):
    numerical_policy()
    dataset = rt['dataset']
    shape = uses_local_shape(rt)
    channel = uses_channel_reprojection(rt)
    aperture = dataset=='lora' and (rt['run_id'] == APERTURE_RUN or channel)
    seed = (SHAPE_SEEDS if shape else SEEDS)[dataset]
    steps = SHAPE_STEPS if shape else STEPS
    objective = local_shape_objective if shape else paired_objective
    torch.manual_seed(seed)
    joint, source, allowed, anchor, physical, _ = models(rt)
    gain = PhysicalResidualGain(relative_limit=SHAPE_LIMIT if shape else None).to(DEVICE)
    if aperture:
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import aperture_transform

        project = aperture_transform(rt, joint)

        def objective(*waves):
            return local_shape_objective(*(project(wave) for wave in waves))

    params = [p for p in physical.parameters() if p.requires_grad]
    groups = [{'params': params, 'lr': 2e-5}, {'params': gain.parameters(), 'lr': 2e-4}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    start = monotonic()
    source_seed = SEEDS[dataset]
    clean, views, domains = source_views(rt, source, allowed, source_seed, smoke=smoke)
    pools = [np.flatnonzero(domains==g) for g in np.unique(domains)]
    rng = np.random.default_rng(seed+1)
    prepare_time = monotonic()-start
    batch_physical = dataset == 'lora'
    gain_gradient_step = 2 if channel and dataset=='wisig' else 1
    for step in range(1, (gain_gradient_step if smoke else steps)+1):
        rows = np.asarray([rng.choice(pool) for pool in pools], dtype=np.int64)
        target = as_complex(clean[rows])
        received = as_complex(views[(step-1)%len(views)][rows])
        if aperture and smoke and step==1:
            with torch.no_grad():
                samples = torch.cat((target, received), dim=0)
                raw = np.asarray(samples.cpu().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
                expected = joint.received_aperture(raw, DEVICE)
                expected = torch.complex(expected[:, :, 0], expected[:, :, 1]).flatten(1)
                torch.testing.assert_close(project(samples), expected, rtol=1e-5, atol=2e-6)
                print('W24_APERTURE_SOURCE_PARITY_PASS', expected.shape, flush=True)
        if channel and smoke and step==1:
            with torch.no_grad():
                proposal, projected = physical_and_channel_projection(physical,received,target,dataset)
                torch.testing.assert_close(proposal,physical(received),rtol=1e-6,atol=1e-7)
                if dataset=='wisig':
                    torch.testing.assert_close(proposal,anchor(received),rtol=0,atol=0)
                if projected.shape != received.shape or not bool(projected.isfinite().all()):
                    raise ValueError('Expected finite matched source channel projection')
        loss = train_step(gain, physical, anchor, target, received, verify=step==1, batch_physical=batch_physical,
                          objective=objective, channel_dataset=dataset if channel else None)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite paired recovery loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            if any(p.grad is not None for p in physical.parameters() if not p.requires_grad):
                raise ValueError('Frozen coarse stage acquired gradients')
            estimator = [p for name,p in physical.named_parameters() if 'estimator' in name]
            priors = [p for name,p in physical.named_parameters() if 'prior' in name]
            for group in (estimator, priors):
                if not any(p.grad is not None and bool((p.grad!=0).any()) for p in group):
                    raise ValueError('Expected estimator and prior gradients from paired source IQ')
        if step==gain_gradient_step and not any(p.grad is not None and bool((p.grad!=0).any()) for p in gain.parameters()):
            raise ValueError('Expected real-gain gradients from paired source IQ')
        norm = torch.nn.utils.clip_grad_norm_([*params, *gain.parameters()], 1., error_if_nonfinite=True)
        optimizer.step()
        if step==1 or step%80==0:
            print('PAIRED_SOURCE_STEP', dataset, step, float(loss.detach()), float(norm), flush=True)
    if smoke:
        print('SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return
    torch.cuda.synchronize()
    root = Path(rt['run_root'])
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=seed, steps=steps, source_U_count=len(clean), domains=len(pools),
                 target_reads=0, training_F_reads=0, training_TX_reads=0, source_V_reads=0, pseudo_labels=0,
                 batched_physical_pairs=batch_physical,
                 training_param_count=sum(p.numel() for p in params)+sum(p.numel() for p in gain.parameters()),
                 gain_param_count=sum(p.numel() for p in gain.parameters()),
                 physical_param_count=sum(p.numel() for p in physical.parameters()),
                 seconds=monotonic()-start, preparation_seconds=prepare_time, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if shape:
        proof.update(objective=APERTURE_OBJECTIVE if aperture else local_shape_objective.__name__,
                     source_selection_seed=source_seed, packet_rms_limit=SHAPE_LIMIT)
    if channel:
        proof.update(channel_reprojection_weight=REPROJECTION_WEIGHT,
                     anchor_identity='uncompressed_R17' if dataset=='wisig' else 'native_real_gain')
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(physical=physical.state_dict(), gain=gain.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def fitted_checkpoint(rt):
    dataset = rt['dataset']
    shape = uses_local_shape(rt)
    channel = uses_channel_reprojection(rt)
    aperture = dataset=='lora' and (rt['run_id'] == APERTURE_RUN or channel)
    root = Path(rt['run_root'])
    proof = read(root/'fit.json')
    cp = torch.load(root/'model.pt', weights_only=True, map_location=DEVICE)
    expected = dict(status='SOURCE_FROZEN', dataset=dataset, steps=SHAPE_STEPS if shape else STEPS,
                    seed=(SHAPE_SEEDS if shape else SEEDS)[dataset], target_reads=0,
                    training_F_reads=0, training_TX_reads=0, source_V_reads=0)
    if shape:
        expected.update(objective=APERTURE_OBJECTIVE if aperture else local_shape_objective.__name__,
                        source_selection_seed=SEEDS[dataset],
                        packet_rms_limit=SHAPE_LIMIT)
    if channel:
        expected.update(channel_reprojection_weight=REPROJECTION_WEIGHT,
                        anchor_identity='uncompressed_R17' if dataset=='wisig' else 'native_real_gain')
    if cp['proof'] != proof or any(proof.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected final source-only frozen checkpoint')
    return cp


def load_fitted_branch(checkpoint, physical):
    limit = checkpoint['proof'].get('packet_rms_limit')
    gain = PhysicalResidualGain(relative_limit=limit).to(DEVICE).eval().requires_grad_(False)
    physical.eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['gain'], strict=True)
    physical.load_state_dict(checkpoint['physical'], strict=True)
    return gain, physical


@torch.no_grad()
def predict(rt):
    dataset = rt['dataset']
    root = Path(rt['run_root'])
    checkpoint = fitted_checkpoint(rt)
    joint, source, allowed, anchor, physical, reader = models(rt, load_reader=True)
    gain, physical = load_fitted_branch(checkpoint, physical)

    def recover(received):
        return anchor(received), physical(received), None

    def transform(base, received, direction, action, *, block):
        return gain(base, received, direction)

    paths = (joint, source, allowed, reader, recover) if dataset=='lora' else (source, allowed, reader, recover)
    values = screen.predict_views(rt, read(root/'panel.json'), transform=transform, paths=paths)
    receiver, count, _ = screen_spec(rt)
    screen.write_predictions(root, dataset, receiver, count, values)


def dispatch(runtime):
    rt = read(runtime)
    uses_local_shape(rt)
    run_stages(runtime,rt,__spec__.name,select_panel)


def run_stages(runtime,rt,runner,select,*,gpu_index=None,minimum_free_mib=8192,stages=('smoke','fit','predict')):
    dataset = rt['dataset']
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free = {int(index):int(mib) for index,mib in (line.split(',') for line in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'], text=True).splitlines())}
        gpu = GPU[dataset] if gpu_index is None else gpu_index
        if isinstance(gpu, tuple):
            gpu = max(gpu, key=free.__getitem__)
        if free[gpu] < minimum_free_mib:
            raise RuntimeError('Insufficient GPU memory for paired training')
        write(root/'panel.json', select(rt))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        for stage in stages:
            with (root/(stage+'.log')).open('x', encoding='utf8') as log:
                worker = subprocess.Popen([sys.executable,'-u','-m',runner,stage,str(runtime)],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(status=stage.upper(), pid=worker.pid, gpu=gpu), exclusive=False)
                if worker.wait():
                    raise RuntimeError(f'{stage} failed. Preserve partial artifacts.')
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset, local_shape=False, w24_aperture=False, paired_channel=False):
    from experiments.pamf_lora_main.publish import release, release_commit

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run = APERTURE_RUN if w24_aperture else (SHAPE_RUNS if local_shape else RUNS)[dataset]
    if paired_channel:
        run = CHANNEL_RUNS[dataset]
    full_release = releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset == 'lora':
        panels = [OLD_PLUTO_PANEL] if local_shape else [previous.LORA_PREVIOUS_PANEL, previous.RUNS['lora']]
        if w24_aperture or paired_channel:
            from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

            panels = [APERTURE_PANEL] if w24_aperture else []
        external = [full_release, runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release',
                    *(runs/name for name in panels)]
        if w24_aperture or paired_channel:
            external.append(releases/f'{TRAIN_RUN}-release')
        extras = ()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        if paired_channel:
            external = source_paths(project)[1:] + [runs/screen.REFERENCE, *(runs/p for p in CHANNEL_PRIOR_PANELS)]
        else:
            external = source_paths(project) + [runs/screen.REFERENCE, runs/inherited.RUNS['wisig'],
                                                *(runs/p for p in inherited.WISIG_PANELS)]
            if local_shape:
                external.append(runs/RUNS['wisig'])
        extras = ('tools/r17_activation_factorization.py',)
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              native_target_root=str(full_release/'data/target'), external_releases=list(map(str,external)))
    release(repo, output, rt, ssh_config, archive_extras=extras)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    for name in ('screen','output'):
        truth.add_argument('--'+name, type=Path, required=True)
    truth.add_argument('--other-screen', type=Path)
    for name in ('control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name, type=Path)
    for command in (pub,truth):
        command.add_argument('--dataset', choices=tuple(RUNS), required=True)
        variants = command.add_mutually_exclusive_group()
        variants.add_argument('--local-shape', action='store_true')
        variants.add_argument('--w24-aperture', action='store_true')
        variants.add_argument('--paired-channel', action='store_true')
    args = parser.parse_args()
    if getattr(args, 'w24_aperture', False) and args.dataset != 'lora':
        parser.error('--w24-aperture requires LoRa')
    if args.action == 'publish':
        fields = vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action == 'score':
        if args.paired_channel:
            screen.score(args,receivers=CHANNEL_RX,counts=CHANNEL_COUNTS,seeds=CHANNEL_SEEDS)
        elif args.w24_aperture:
            screen.score(args, receivers={'lora': APERTURE_RX}, counts={'lora': APERTURE_COUNT},
                         seeds={'lora': APERTURE_SEED}, require_other=False)
        elif args.local_shape:
            screen.score(args, receivers=SHAPE_RX, counts=SHAPE_COUNTS, seeds=SHAPE_SEEDS)
        else:
            screen.score(args, receivers=RX, counts=COUNT, seeds=SEEDS)
    elif args.action == 'dispatch':
        dispatch(args.runtime)
    elif args.action == 'predict':
        predict(read(args.runtime))
    else:
        fit(read(args.runtime), smoke=args.action=='smoke')
