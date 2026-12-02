"""Screen an observed-block-validated real-gain correction with frozen weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_crossfit import crossfit
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
from experiments.pamf_lora_main.dura_real_gain_pcg_run import WISIG_PANELS, PREDICTION_RETRIES
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_restoration.models import complex_iq, pair

RUNS = {'lora': '20261130-phase1-lora-crossfit-blocks-s2026115137-r01',
        'wisig': '20261130-phase1-wisig-crossfit-blocks-s2026115145-r01'}
WISIG_RETRY = RUNS['wisig'].removesuffix('r01')+'r02'
SEEDS = {'lora': 2026115137, 'wisig': 2026115145}
RX = {'lora': 'rtl_6', 'wisig': '14-7'}
COUNT = {'lora': 1000, 'wisig': 800}
GPU = {'lora': 5, 'wisig': 3}
MIN_FREE_MIB = {'lora': 8192, 'wisig': 4096}
VIEWS = ('clean', 'practical_low_urban')
LORA_PREVIOUS_PANEL = '20261128-phase1-lora-dual-mix-replicate-s2026114617-r01'


def select_panel(rt):
    dataset = rt['dataset']
    runs = Path(rt['project'])/'runs'
    if dataset == 'lora':
        previous = read(runs/LORA_PREVIOUS_PANEL/'panel.json')
        old = set(previous['blind_order_indices'])
        pool = sorted(set(range(2000)).difference(old))
        if previous['receiver'] != RX[dataset] or len(old) != 600 or len(pool) != 1400:
            raise ValueError('Unexpected previous LoRa panel')
        ordinals = np.sort(np.random.default_rng(SEEDS[dataset]).choice(pool, COUNT[dataset], replace=False))
        chosen = dict(blind_order_indices=ordinals.tolist(), excluded_panel=LORA_PREVIOUS_PANEL)
    else:
        previous = read(runs/PREDICTION_RETRIES['wisig']/'panel.json')
        if previous['receiver'] != RX[dataset] or len(set(previous['physical_ids'])) != 1000:
            raise ValueError('Unexpected previous WiSig panel')
        pool = set()
        for run, count in WISIG_PANELS:
            panel = read(runs/run/'panel.json')
            if panel['receiver'] != RX[dataset] or len(panel['physical_ids']) != count:
                raise ValueError('Unexpected WiSig receiver-only historical IDs')
            pool.update(panel['physical_ids'])
        remaining = sorted(pool.difference(previous['physical_ids']))
        if len(pool) != 1800 or len(remaining) != COUNT[dataset]:
            raise ValueError('Unexpected complementary WiSig panel size')
        ordered = np.load(runs/REFERENCE/'physical_ids.npy', allow_pickle=False)
        lookup = {str(x): i for i, x in enumerate(ordered)}
        chosen = dict(physical_ids=remaining, reference_indices=[lookup[x] for x in remaining],
                      excluded_panel=PREDICTION_RETRIES['wisig'])
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                count=COUNT[dataset], seed=SEEDS[dataset], historic_exposure=True, **chosen)


def lora_paths(rt, *, load_reader=True):
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

    joint, _, old, contract, reader, _, prior, r17 = boot(rt, load_reader=load_reader)
    source = joint.source_role(Path(old['source_root']), contract, 'U_s')[0]

    def recover(y):
        scale = packet_scale(y)
        incoming = pair(y/scale)
        coarse, action, variance = r17.estimate(incoming)
        anchor = prior.model(y)
        proposal = complex_iq(r17.unroll(incoming, coarse, action, variance))*scale
        return anchor, proposal, action

    def classify(z):
        iq = np.asarray(z.resolve_conj().contiguous().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
        return np.asarray(joint.classify_aperture(reader, joint.received_aperture(iq, DEVICE)), dtype=np.int16)

    return joint, source, np.arange(len(source)), classify if load_reader else None, recover


def decisions(raw, reader, recover, block, transform=crossfit):
    observed = as_complex(raw)
    anchor, proposal, action = recover(observed)
    candidate, dose = transform(anchor, observed, proposal, action, block=block)
    return reader(candidate), reader(anchor), np.asarray(dose.tolist(), dtype=np.float32).reshape(-1)


def store_view(output, view, batches, classify, *, auxiliary=()):
    result = [classify(signals) for signals in batches]
    keys = (view,'anchor_'+view,'dose_'+view,*(prefix+view for prefix in auxiliary))
    for key, parts in zip(keys, zip(*result, strict=True), strict=True):
        output[key] = np.concatenate(parts)
    print('CROSSFIT_VIEW_PREDICTED', view, len(output[view]), flush=True)


def _select_channel_code(code_root):
    sys.path.insert(0, str(code_root))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parent != code_root.resolve()/'leo_practical':
        raise RuntimeError('LoRa fast renderer did not import the current channel')


def lora_observations(rt, panel, joint, *, batch_size=None, fast=True, views=VIEWS):
    if fast:
        from experiments.pamf_lora_main.w24_native_full_channel import channel_job
    else:
        from experiments.pamf_lora_main.w24_native_full import channel_job

    target = Path(rt['native_target_root'])
    joint.target_contract(target)
    receiver = panel['receiver']
    raw = joint.native(target, receiver, 2000)
    indices = np.asarray(panel['blind_order_indices'], dtype=np.int64)
    sys.path.insert(0, str(Path(rt['release_root']).resolve()))
    options = (dict(initializer=_select_channel_code, initargs=(Path(rt['release_root'])/'code',)) if fast else {})
    render = partial(channel_job, fast=True) if fast else channel_job
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'), **options) as pool:
        for view in views:
            make_view = None if view == 'clean' else partial(render, view, receiver)
            if batch_size is None:
                signals = raw[indices] if make_view is None else np.stack(list(pool.map(
                    make_view, ((int(i), raw[i]) for i in indices), chunksize=16)))
                yield view, signals
            else:
                yield view, packet_batches(pool, raw, indices, batch_size, make_view)


def wisig_observations(rt, panel, *, views=VIEWS):
    ref = Path(rt['project'])/'runs'/REFERENCE
    ids = np.load(ref/'physical_ids.npy', allow_pickle=False)
    indices = np.asarray(panel['reference_indices'], dtype=np.int64)
    if ids[indices].tolist() != panel['physical_ids']:
        raise ValueError('Frozen WiSig panel ordering differs')
    for view in views:
        observations = np.load(ref/(view+'.npy'), mmap_mode='r', allow_pickle=False)
        if observations.shape != (168000, 2, 256):
            raise ValueError('Invalid WiSig reference shape')
        yield view, observations[indices]


@torch.no_grad()
def predict_views(rt, panel, *, transform=crossfit, paths=None, batch_size=None):
    numerical_policy()
    dataset = rt['dataset']
    output = {}
    if dataset == 'lora':
        joint, source, allowed, reader, recover = lora_paths(rt) if paths is None else paths
        classify = partial(decisions, reader=reader, recover=recover, block=1024, transform=transform)
        if classify(source[allowed[:2]])[0].shape != (2,):
            raise ValueError('LoRa source no-query smoke failed')
        print('SOURCE_NO_QUERY_SMOKE_PASS lora', flush=True)
        for view, batches in lora_observations(rt,panel,joint,batch_size=8 if batch_size is None else batch_size):
            store_view(output,view,batches,classify)
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_wisig import wisig_paths

        source, allowed, reader, recover = wisig_paths(rt) if paths is None else paths
        classify = partial(decisions, reader=reader, recover=recover, block=32, transform=transform)
        if classify(source[allowed[:2]])[0].shape != (2,):
            raise ValueError('WiSig source no-query smoke failed')
        print('SOURCE_NO_QUERY_SMOKE_PASS wisig', flush=True)
        batch = 64 if batch_size is None else batch_size
        for view, signals in wisig_observations(rt, panel):
            store_view(output,view,(signals[i:i+batch] for i in range(0,len(signals),batch)),classify)
    return output


def predict(rt):
    dataset = rt['dataset']
    root = Path(rt['run_root'])
    panel = read(root/'panel.json')
    output = predict_views(rt, panel)
    write_predictions(root, dataset, RX[dataset], COUNT[dataset], output)


def write_predictions(root, dataset, receiver, count, output, *, views=VIEWS):
    validate_output(output, dataset, count=count, views=views)
    with (root/'screen.npz').open('xb') as stream:
        np.savez(stream, **output)
    write(root/'screen-frozen.json', dict(status='PREDICTIONS_FROZEN', dataset=dataset,
        receiver=receiver, count=count, views=list(views), target_truth_read=False, target_fitting=False))


def validate_output(output, dataset, *, count=None, views=VIEWS):
    count = COUNT[dataset] if count is None else count
    classes = 10 if dataset == 'lora' else 6
    for view in views:
        for name in (view, 'anchor_'+view):
            value = output[name]
            if value.shape != (count,) or value.dtype != np.int16 or ((value<0)|(value>=classes)).any():
                raise ValueError('Invalid classification predictions')
        dose = output['dose_'+view]
        if dose.shape != (count,) or not np.isfinite(dose).all() or ((dose<0)|(dose>1)).any():
            raise ValueError('Invalid candidate correction dose')
        if not np.array_equal(output[view][dose==0], output['anchor_'+view][dose==0]):
            raise ValueError('A rejected update must retain the anchor decision')


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    retry = dataset == 'wisig' and rt['run_id'] == WISIG_RETRY
    if rt['run_id'] != RUNS[dataset] and not retry:
        raise ValueError('Unexpected crossfit screen run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free = {int(index): int(mib) for index, mib in (row.split(',') for row in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True).splitlines())}
        gpu = GPU[dataset]
        if free[gpu] < MIN_FREE_MIB[dataset]:
            raise RuntimeError('Insufficient free memory on the registered GPU')
        panel = select_panel(rt)
        if retry:
            previous = Path(rt['project'])/'runs'/RUNS[dataset]
            if read(previous/'state.json')['status'] != 'FAILED' or read(previous/'panel.json') != panel:
                raise ValueError('Retry must preserve the original failed screen and exactly matching panel')
        write(root/'panel.json', panel)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root/'predict.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime)],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root/'state.json', dict(status='PREDICT', pid=proc.pid, gpu=gpu), exclusive=False)
            if proc.wait():
                raise RuntimeError('Screen prediction failed. Retain partial evidence.')
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset, retry=False):
    from experiments.pamf_lora_main.publish import release, release_commit

    config = read(context)
    rt = {key: config[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    if retry and dataset != 'wisig':
        raise ValueError('Only the WiSig dependency recovery is registered')
    run = WISIG_RETRY if retry else RUNS[dataset]
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    if dataset == 'lora':
        external = [runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release', target, runs/LORA_PREVIOUS_PANEL]
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_wisig import source_paths

        external = list(source_paths(project))
        external.extend([runs/REFERENCE, runs/PREDICTION_RETRIES['wisig'], *(runs/x for x, _ in WISIG_PANELS)])
        if retry:
            external.append(runs/RUNS[dataset])
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              native_target_root=str(target), external_releases=list(map(str, external)))
    extras = ('tools/r17_activation_factorization.py',) if dataset == 'wisig' else ()
    release(repo, output, rt, ssh_config, archive_extras=extras)


def frozen(root, dataset, *, receivers=RX, counts=COUNT, seeds=SEEDS, views=VIEWS):
    marker, panel = read(root/'screen-frozen.json'), read(root/'panel.json')
    scope = dict(dataset=dataset, receiver=receivers[dataset], count=counts[dataset])
    expected_marker = dict(**scope, status='PREDICTIONS_FROZEN', views=list(views), target_truth_read=False, target_fitting=False)
    expected_panel = dict(**scope, status='FIXED_BEFORE_PREDICTION', seed=seeds[dataset], historic_exposure=True)
    for actual, expected in ((marker, expected_marker), (panel, expected_panel)):
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError('Expected pre-fixed panel and both views before accessing truth')
    with np.load(root/'screen.npz', allow_pickle=False) as archive:
        output = {key: archive[key].copy() for key in archive.files}
    validate_output(output, dataset, count=counts[dataset], views=views)
    return panel, output


def score(args, *, receivers=RX, counts=COUNT, seeds=SEEDS, require_other=True):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_lora, score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU-only scoring with an unused output required')
    dataset = args.dataset
    policy = dict(receivers=receivers, counts=counts, seeds=seeds)
    panel, output = frozen(args.screen, dataset, **policy)
    if require_other:
        if args.other_screen is None:
            raise ValueError('Both registered datasets must freeze before scoring')
        frozen(args.other_screen, 'wisig' if dataset == 'lora' else 'lora', **policy)
    candidate = {view: output[view] for view in VIEWS}
    anchor = {view: output['anchor_'+view] for view in VIEWS}
    compare = score_lora if dataset == 'lora' else score_wisig
    result = compare(args, panel, candidate, additional={'frozen_anchor': anchor})
    result['dose'] = {view: dict(applied=int(np.count_nonzero(output['dose_'+view])),
                               mean=float(output['dose_'+view].mean()),
                               label_changes=int((candidate[view]!=anchor[view]).sum())) for view in VIEWS}
    write(args.output, result)
    print('CROSSFIT_TRUTH_LAST_SCORED', dataset, args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    for name in ('screen', 'other-screen', 'output'):
        truth.add_argument('--'+name, type=Path, required=True)
    for name in ('control-root', 'historical-root', 'dataset-root', 'project'):
        truth.add_argument('--'+name, type=Path)
    for command in (pub, truth):
        command.add_argument('--dataset', choices=tuple(RUNS), required=True)
    pub.add_argument('--retry', action='store_true')
    args = parser.parse_args()
    if args.action == 'publish':
        fields = vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action == 'dispatch':
        dispatch(args.runtime)
    elif args.action == 'predict':
        predict(read(args.runtime))
    else:
        score(args)
