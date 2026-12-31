"""Isolated PGT2 descriptive diagnostic on Phase1 V. Never used for model selection."""
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import frozen_packet, fresh_gallery as panel, membership, pgt2, synthetic
from .source import SEED, SOURCE_RUN, require, read, write, ground_context, simulate, source_rows
from .worker import array, tensor, SCENES
from .new_population import output
from .metrics import threshold

EXPORT = '20261231-phase1-pamf-frozen-batches-wisig-m3-r69'
RAW = '20261231-phase1-pamf-fresh-gallery-wisig-m3-r62'
GUARD = '20261231-phase1-pamf-fresh-protected-wisig-m3-r66'
MODELS = frozen_packet.MODELS
PANELS = panel.PANELS[1:]
SEEDS = {f'front_s{sd}': sd for sd in range(SEED, SEED + 3)}
ROWS = list(SEEDS)
STATUS = 'PROTOCOL_INVALID_FOR_CLEAN_GENERALIZATION'


def validate(c):
    require(c['source_run'] == SOURCE_RUN and c['role'] == 'V' and c['seeds'] == SEEDS
            and c['rows'] == ROWS and c['methods'] == list(MODELS)
            and c['panels'] == list(PANELS) and c['populations'] == panel.POPULATIONS
            and c['export'] == EXPORT and c['front'] == pgt2.DEPLOY and c['raw'] == [RAW, GUARD]
            and c['diagnostic_only'] is True and c['selection_allowed'] is False
            and c['claim'] == STATUS and c['window'] == 'phase1_original'
            and c['epochs'] == c['steps'] == 0, 'Frozen V diagnostic only')


def recover(front, x):
    return np.concatenate([array(pgt2.recover(front, tensor(x[i:i+64]))) for i in range(0, len(x), 64)])


def embed(net, x):
    with torch.jit.optimized_execution(False):
        return np.concatenate([array(net(tensor(x[i:i+128]))[1]) for i in range(0, len(x), 128)])


def recover_analytic(front, pop):
    # Keep the exact five clean registration records and recover only the six
    # practical probes, for every simulated device irrespective of its role.
    z = synthetic.synthesize(pop, 'blend', True)
    z[:, :, 5:] = recover(front, z[:, :, 5:].reshape(-1, 2, 256)).reshape(6, 36, 6, 2, 256)
    return z.reshape(-1, 2, 256)


@torch.no_grad()
def predict(row):
    start = perf_counter()
    seed = SEEDS[row]
    runs = Path.cwd().parents[1] / 'runs'
    out = output(row)
    out.mkdir()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, c, files = ground_context(runs.parent)
    bundle = runs / EXPORT / f'reader_s{seed}'
    meta = read(bundle / 'freeze.json')
    ready = read(bundle / 'complete.json')
    require(meta['seed'] == seed and list(meta['models']) == list(MODELS)
            and ready['verified'] and meta['target_reads'] == meta['updates'] == 0,
            'Need matched frozen R69 readers')
    nets = {}
    x, order, _, _ = source_rows(files, c, 'L_s')
    for m in MODELS:
        expected = runs / panel.parent(m, seed) if m != 'E50' else (
            runs / SOURCE_RUN / 'F' / f'main_split-repl-shuffled_time-3view-s{seed}' / 'source')
        require(meta['models'][m]['source'] == str(expected), 'Wrong frozen source')
        net = torch.jit.load(str(bundle / (m + '.cuda.pt')), map_location='cuda:0').eval()
        z = embed(net, x[order.ravel()])
        require(abs(threshold(z.reshape(15, 6, 70, 160)) - meta['models'][m]['tau']) < 1.e-5,
                'Frozen L discrepancy')
        nets[m] = net
    print('CHECKPOINT_SMOKE_PASS', row, os.getpid(), flush=True)
    front = pgt2.load_front(runs.parent)
    write(out / 'freeze.json', dict(row=row, seed=seed, models=meta['models'], updates=0,
                                     target_reads=0, U_reads=0, diagnostic_only=True, claim=STATUS,
                                     selection_allowed=False, export=EXPORT, front=pgt2.DEPLOY))
    source = source_rows(files, c, 'V')
    v, order, rx, day = source
    ids = c['role_ids']['V']
    pos = order[:, :, :20].ravel()
    real = {sc: recover(front, simulate(v, pos, rx, day, ids, sc)) for sc in SCENES[1:]}
    proxies = {name: recover(front, iq[8100:]) for name, iq in panel.fresh(source, ids)}
    simulated = [recover_analytic(front, sd) for sd in panel.POPULATIONS]
    for m, net in nets.items():
        folder = out / m
        folder.mkdir()
        prior = runs / panel.parent(m, seed)
        field = 'native' if m == 'E50' else 'open'
        with np.load(prior / 'clean.npz', allow_pickle=False) as raw:
            require(np.array_equal(raw['ids'], np.asarray(ids)[order.ravel()]), 'Unpaired clean V')
            with (folder / 'clean.npz').open('xb') as f:
                np.savez(f, ids=raw['ids'], open=raw[field])
        for sc, iq in real.items():
            with (folder / (sc + '.npz')).open('xb') as f:
                np.savez(f, ids=np.asarray(ids)[pos], open=embed(net, iq))
        ref_run = GUARD if m == 'pOwn54' else RAW
        prior_panel = runs / ref_run / f'panel_s{seed}'
        require(read(prior_panel / 'freeze.json')['models'][m]['folder'] == panel.parent(m, seed),
                'Unmatched clean supports')
        for name, iq in proxies.items():
            old = np.load(prior_panel / (m + '_' + name + '.npy'), mmap_mode='r', allow_pickle=False)
            z = np.concatenate((old[:1], embed(net, iq).reshape(6, 15, 15, 6, 6, 160)))
            with (folder / (name + '.npy')).open('xb') as f:
                np.save(f, z)
        with (folder / 'analytic.npy').open('xb') as f:
            np.save(f, np.stack([embed(net, iq).reshape(6, 36, 11, 160) for iq in simulated]))
        print('FROZEN_PREDICTION', row, m, round(perf_counter() - start, 1), flush=True)
    write(out / 'predicted.json', dict(row=row, models=list(nets), panels=list(proxies),
                                       populations=panel.POPULATIONS, seconds=perf_counter() - start))


def score(row):
    from tools.pamf_family_toggle import measure
    out = output(row)
    meta = read(out / 'freeze.json')
    pred = read(out / 'predicted.json')
    require(meta['row'] == pred['row'] == row and meta['claim'] == STATUS and not meta['selection_allowed']
            and pred['models'] == list(MODELS) and pred['panels'] == list(PANELS)
            and pred['populations'] == panel.POPULATIONS, 'Missing frozen predictions')
    _, c, files = ground_context(Path.cwd().parents[1])
    _, order, _, _ = source_rows(files, c, 'V')
    physical = np.asarray(c['role_ids']['V'])[order[:, :, :20]]
    results, switches, simulation = [], [], []
    for m in MODELS:
        folder = out / m
        tau = meta['models'][m]['tau']
        for name in PANELS:
            scores = membership.score(m, folder, physical, tau, path=folder / (name + '.npy'))
            results.extend(dict(panel=name, **v) for v in scores['results'])
            switches.extend(dict(panel=name, **v) for v in scores['switches'])
        cube = np.load(folder / 'analytic.npy', allow_pickle=False)
        require(cube.shape == (12, 6, 36, 11, 160), 'Missing synthetic responses')
        for pop, z in zip(panel.POPULATIONS, cube):
            simulation.append(dict(model=m, population=pop, phase='practical', **measure(z, pop, tau)))
        print('AUDITED', row, m, flush=True)
    write(out / 'complete.json', dict(row=row, claim=STATUS, selection_allowed=False,
                                       results=results, switches=switches, simulation=simulation))
    print('SCORED', row, len(results), len(switches), len(simulation), flush=True)


if __name__ == '__main__':
    (score if sys.argv[2:] == ['score'] else predict)(sys.argv[1])
