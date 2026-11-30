"""Fit phase-preserving gains from disjoint physical channel estimates."""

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
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN
from experiments.pamf_lora_main.dura_real_gain_pcg_run import source_batches
from experiments.pamf_lora_main.dura_real_gain_split_action import SplitActionGain

RUNS = {'lora': '20261130-phase1-lora-split-action-s2026115153-r01',
        'wisig': '20261130-phase1-wisig-split-action-s2026115161-r01'}
SEEDS = {'lora': 2026115153, 'wisig': 2026115161}
RX = {'lora': 'b210_2', 'wisig': '14-7'}
COUNT = {'lora': 1000, 'wisig': 600}
GPU = {'lora': 5, 'wisig': 3}
BLOCK = {'lora': 1024, 'wisig': 32}
STEPS = 640
LORA_PREVIOUS_PANEL = '20261128-phase1-lora-global-frequency-replicate-s2026113785-r01'
WISIG_RESERVE = '20261128-phase1-wisig-pair-rank-replicate-s2026114625-r01'


def select_panel(rt):
    dataset = rt['dataset']
    runs = Path(rt['project'])/'runs'
    if dataset == 'lora':
        old = read(runs/LORA_PREVIOUS_PANEL/'panel.json')
        excluded = set(old['blind_order_indices'])
        pool = sorted(set(range(2000))-excluded)
        if old['receiver'] != RX[dataset] or len(excluded) != 300 or len(pool) != 1700:
            raise ValueError('Expected the existing b210_2 300-packet panel')
        draw = np.random.default_rng(SEEDS[dataset]).choice(pool, COUNT[dataset], replace=False)
        selected = dict(blind_order_indices=np.sort(draw).tolist(), excluded_panel=LORA_PREVIOUS_PANEL)
    else:
        old_panels = (screen.PREDICTION_RETRIES['wisig'], screen.WISIG_RETRY)
        old = [read(runs/name/'panel.json') for name in old_panels]
        reserve = read(runs/WISIG_RESERVE/'panel.json')
        ids = sorted(reserve['physical_ids'])
        previous = set().union(*(set(x['physical_ids']) for x in old))
        if (any(p['receiver'] != RX[dataset] for p in [reserve, *old]) or len(previous)!=1800 or
                len(ids)!=COUNT[dataset] or len(set(ids))!=COUNT[dataset] or previous.intersection(ids)):
            raise ValueError('Expected the disjoint 600-packet WiSig reserve')
        order = np.load(runs/screen.REFERENCE/'physical_ids.npy', allow_pickle=False)
        lookup = {str(value): i for i, value in enumerate(order)}
        selected = dict(physical_ids=ids, reference_indices=[lookup[value] for value in ids],
                        excluded_panels=list(old_panels), source_panel=WISIG_RESERVE)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                count=COUNT[dataset], seed=SEEDS[dataset], historic_exposure=True, **selected)


def source_only(rt):
    if rt['dataset'] == 'lora':
        from experiments.pamf_lora_main import w24_native_dura as native

        joint, source, ids, reader, recover = screen.lora_paths(rt, load_reader=False)
        extras = (joint, native)
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_wisig import wisig_paths

        source, ids, reader, recover = wisig_paths(rt, load_reader=False)
        extras = None
    if reader is not None:
        raise ValueError('Recognition network must be absent during training')
    return source, ids, extras, recover


def objective(recovered, clean, clean_recovered, clean_anchor):
    power = clean.abs().square().mean(-1).clamp_min(1e-8)
    error = (recovered-clean).abs().square().mean(-1)/power
    clean_retention = (clean_recovered-clean_anchor).abs().square().mean(-1)/power
    return error.mean() + 3*clean_retention.mean()


def fit(rt, *, smoke=False):
    numerical_policy()
    dataset = rt['dataset']
    seed = SEEDS[dataset]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed+1)
    source, ids, extras, recover = source_only(rt)
    model = SplitActionGain().to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=5e-5)
    used = set()
    start = monotonic()
    batches = source_batches(rt, source, ids, extras, rng, generator, smoke=smoke, steps=STEPS)
    for step, (clean, observed, chosen) in enumerate(batches, 1):
        with torch.no_grad():
            anchor, proposal, _ = recover(observed)
            clean_anchor, clean_proposal, _ = recover(clean)
        restored, dose = model(anchor, observed, proposal, block=BLOCK[dataset])
        kept, clean_dose = model(clean_anchor, clean, clean_proposal, block=BLOCK[dataset])
        loss = objective(restored, clean, kept, clean_anchor)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite phase-preserving source objective')
        if step == 1:
            torch.testing.assert_close(restored, anchor, rtol=0, atol=0)
            torch.testing.assert_close(kept, clean_anchor, rtol=0, atol=0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step == 1 and not bool(grad>0):
            raise ValueError('Real source IQ must update the identity-initialized gain head')
        optimizer.step()
        schedule.step()
        used.update(map(int, chosen))
        if step == 1 or step % 40 == 0:
            print('SOURCE_SPLIT_ACTION_STEP', dataset, step, float(loss.detach()), float(grad),
                  float(dose.detach().mean()), float(clean_dose.detach().mean()), flush=True)
    if smoke:
        print('SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return
    torch.cuda.synchronize()
    root = Path(rt['run_root'])
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=seed, steps=STEPS, source_pool=len(ids),
                 distinct_source_U=len(used), source_V_reads=0, target_reads=0, training_F_reads=0,
                 training_TX_reads=0, pseudo_labels=0, parameters=sum(p.numel() for p in model.parameters()),
                 seconds=monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'model.pt').open('xb') as output:
        torch.save(dict(model=model.state_dict(), proof=proof), output)
    write(root/'fit.json', proof)


def predict(rt):
    root = Path(rt['run_root'])
    dataset = rt['dataset']
    proof = read(root/'fit.json')
    cp = torch.load(root/'model.pt', weights_only=True, map_location=DEVICE)
    expected = ('SOURCE_FROZEN', dataset, SEEDS[dataset], STEPS, 0, 0, 0, 0)
    values = ('status', 'dataset', 'seed', 'steps', 'target_reads', 'training_F_reads', 'training_TX_reads', 'source_V_reads')
    if cp['proof'] != proof or tuple(proof[k] for k in values) != expected:
        raise ValueError('Expected the terminal preregistered source-only model')
    model = SplitActionGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(cp['model'], strict=True)

    def transform(anchor, observed, proposal, action, *, block):
        return model(anchor, observed, proposal, block=block)

    output = screen.predict_views(rt, read(root/'panel.json'), transform=transform)
    screen.write_predictions(root, dataset, RX[dataset], COUNT[dataset], output)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected split action run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free = {int(i): int(m) for i,m in (line.split(',') for line in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True).splitlines())}
        gpu = GPU[dataset]
        if free[gpu] < screen.MIN_FREE_MIB[dataset]:
            raise RuntimeError('Insufficient registered GPU memory')
        write(root/'panel.json', select_panel(rt))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        for stage in ('smoke', 'fit', 'predict'):
            with (root/(stage+'.log')).open('x', encoding='utf8') as log:
                child = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, stage, str(runtime)],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(status=stage.upper(), pid=child.pid, gpu=gpu), exclusive=False)
                if child.wait():
                    raise RuntimeError(f'{stage} failed. Preserve partial artifacts.')
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit

    config = read(context)
    rt = {key: config[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run = RUNS[dataset]
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    if dataset == 'lora':
        sources = [runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release', runs/LORA_PREVIOUS_PANEL, target]
        extras = ()
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_wisig import source_paths

        sources = source_paths(project) + [runs/screen.REFERENCE, runs/WISIG_RESERVE,
                     runs/screen.PREDICTION_RETRIES['wisig'], runs/screen.WISIG_RETRY]
        extras = ('tools/r17_activation_factorization.py',)
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              native_target_root=str(target), external_releases=list(map(str, sources)))
    release(repo, output, rt, ssh_config, archive_extras=extras)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, score = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    for name in ('screen', 'other-screen', 'output'):
        score.add_argument('--'+name, type=Path, required=True)
    for name in ('control-root', 'historical-root', 'dataset-root', 'project'):
        score.add_argument('--'+name, type=Path)
    for command in (pub, score):
        command.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        fields = vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action == 'score':
        screen.score(args, receivers=RX, counts=COUNT, seeds=SEEDS)
    elif args.action == 'dispatch':
        dispatch(args.runtime)
    elif args.action == 'predict':
        predict(read(args.runtime))
    else:
        fit(read(args.runtime), smoke=args.action == 'smoke')
