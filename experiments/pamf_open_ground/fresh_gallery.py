"""Frozen source-only evaluation over new hardware, donor slots and family populations."""
from pathlib import Path
from time import perf_counter
import os
import sys

import numpy as np
import torch

from . import gallery_audit as ga, membership, channel_order, outsiders, synthetic, virtual
from . import reference_open, new_population, original
from .source import SEED, SOURCE_RUN, require, read, write, simulate, source_rows, frozen, ground_context
from .metrics import threshold
from .worker import array, SCENES
from .reinforce import native_features
from .new_population import output, inspect, load_tail

R28 = '20261229-phase1-pamf-original-e50-wisig-m8-r28'
R58 = '20261231-phase1-pamf-channel-order-wisig-m3-r58'
R59 = '20261231-phase1-pamf-prechannel-membership-wisig-m8-r59'
R60 = '20261231-phase1-pamf-membership-repeats-wisig-m8-r60'
R61 = '20261231-phase1-pamf-same-scene-guard-wisig-m8-r61'
R63 = '20261231-phase1-pamf-protected-repeats-wisig-m12-r63'
PROTECTED = ('pOwn54', 'pBoth54', 'pBoth162', 'bOwn54', 'bBoth54', 'bBoth162')
SEEDS = {f'panel_s{sd}': sd for sd in range(SEED, SEED + 3)}
ROWS = list(SEEDS)
MODELS = ('E50', 'repl', 'hard54', 'post0', 'pre0', 'pre18', 'bound18')
PANELS = ('development', 'fresh', 'half', 'alternate')
HARDWARE = 2026126062
POPULATIONS = list(range(2026126200, 2026126212))


def parent(m, seed):
    if m in PROTECTED:
        return R61 + '/' + m + '_e75' if seed == SEED else R63 + f'/{m}_s{seed}_e75'
    if m == 'E50':
        return original.REUSE if seed == SEED else R28 + '/original_' + str(seed)
    if m == 'repl':
        return '/'.join(new_population.resolve(m, seed))
    if m == 'hard54':
        return channel_order.parent(m, seed)
    return R59 + '/' + m + '_e75' if seed == SEED else R60 + f'/{m}_s{seed}_e75'


def validate(cfg, methods=MODELS):
    require(cfg['role'] == 'V' and cfg['source_run'] == SOURCE_RUN and cfg['seeds'] == SEEDS
            and cfg['methods'] == list(methods) and cfg['rows'] == ROWS and cfg['panels'] == list(PANELS)
            and cfg['hardware'] == HARDWARE and cfg['populations'] == POPULATIONS
            and cfg['epochs'] == cfg['steps'] == 0 and cfg['positions'] == [110, 200]
            and cfg['parents'] == {r: {m: parent(m, sd) for m in methods} for r, sd in SEEDS.items()},
            'Expected fixed E50/E75, new V positions and analytic families')


def alternate():
    # Different frequency-response family with higher order and longer memory.
    k, keep, short, long = virtual.reference()
    def pa(n):
        return (virtual.nonlinear(short, n)[keep] / short[keep] -
                virtual.nonlinear(long, n)[keep] / long[keep])
    delay = np.exp(-2j * np.pi * k[keep] / 80)
    axes = np.stack([pa(5), pa(3) * delay**2, pa(5) * delay**3])
    axes -= axes.mean(1, keepdims=True)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    w = np.random.default_rng(HARDWARE).standard_normal((90, 3, 2))
    d = (w[:, :, 0] + 1j * w[:, :, 1]) @ axes
    return k[keep], d / np.linalg.norm(d, axis=1, keepdims=True)


def fresh(source, ids):
    from .channel_order import as_iq, make_base
    x, order, rx, day = source
    require(len(x) == len(ids) == 27000 and order.shape == (15, 6, 300), 'V only')
    ix = order[:, :, 110:200]
    batch = torch.utils.dlpack.from_dlpack(np.ascontiguousarray(x[ix])).cuda()
    who, _, base, _ = make_base(batch, ix)
    require(np.array_equal(np.sort(who), np.sort(ix.ravel())), 'Unexpected residual donors')
    d = ga.displacement(batch, response=outsiders.profiles(90, HARDWARE))
    alt = ga.displacement(batch, response=alternate())
    for name, shift in [('fresh', d), ('half', d * .5), ('alternate', alt)]:
        clean = as_iq(virtual.normalize(base + shift[:, :, None]))
        values = [clean]
        for sc in SCENES[1:]:
            iq = simulate(clean, range(len(who)), rx[who], day[who], [ids[i] for i in who], sc)
            t = torch.utils.dlpack.from_dlpack(iq).cuda().reshape(15, 90, 6, 2, 256)
            values.append(as_iq(virtual.normalize(torch.complex(t[..., 0, :], t[..., 1, :]))))
        print('V_PANEL', name, flush=True)
        yield name, np.concatenate(values)


@torch.no_grad()
def predict(row, methods=MODELS):
    begin = perf_counter()
    src = Path.cwd().parents[1]
    run = src / 'runs'
    out = output(row)
    out.mkdir()
    sd = SEEDS[row]
    rt, c, files = ground_context(src)
    p = run / SOURCE_RUN / 'F' / f'main_split-repl-shuffled_time-3view-s{sd}' / 'source'
    rt['PAMF_sources'] = {str(sd): str(p)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = frozen(rt, c, 'cuda:0', seed=sd, training_runtime=True)
    x, order, _, _ = source_rows(files, c, 'L_s')
    z, _ = native_features(reader, x[order.ravel()])
    tau = threshold(array(z).reshape(15, 6, 70, 160))
    print('CHECKPOINT_SMOKE_PASS', row, os.getpid(), tau, flush=True)
    models = {}
    for m in methods:
        folder = run / parent(m, sd)
        field = 'native' if m in ('E50', 'repl') else 'open'
        if m == 'E50':
            info = read(run / R28 / f'original_{sd}' / 'freeze.json')
            require(info['seed'] == sd and info['updates'] == 11100 and info['target_reads'] == 0
                    and abs(info['thresholds']['native'] - tau) < 1.e-6, 'Original metadata mismatch')
        else:
            info = inspect(folder, p, sd, c)
            require(abs(info['initial_tau'] - tau) < 1.e-6, 'E50 mismatch')
        models[m] = dict(folder=parent(m, sd), field=field, tau=info['thresholds'][field])
    write(out / 'freeze.json', dict(row=row, seed=sd, models=models, target_reads=0, updates=0))
    source = source_rows(files, c, 'V')
    ids = c['role_ids']['V']
    views = {}
    if 'E50' in methods or 'repl' in methods:
        views['development'] = membership.validation(source, ids)
    views.update(fresh(source, ids))
    simulated = {}
    for pop in POPULATIONS:
        noisy, clean = synthetic.synthesize(pop, 'blend', True, return_clean=True)
        simulated[pop] = np.stack([clean, noisy]).reshape(-1, 2, 256)
    for m, meta in models.items():
        if m != 'E50':
            load_tail(reader, run / meta['folder'], p)
        def features(iq):
            if meta['field'] == 'native':
                z, _ = native_features(reader, iq)
            else:
                _, z, _ = reference_open.extract(reader, iq, 'p60b')
            return array(z)
        for panel, iq in views.items():
            if panel == 'development' and m not in ('E50', 'repl'):
                continue
            with (out / f'{m}_{panel}.npy').open('xb') as f:
                np.save(f, features(iq).reshape(7, 15, 15, 6, 6, 160))
        with (out / f'{m}_analytic.npy').open('xb') as f:
            np.save(f, np.stack([features(iq).reshape(2, 6, 36, 11, 160) for iq in simulated.values()]))
        print('FROZEN_PREDICTION', row, m, round(perf_counter() - begin, 1), flush=True)
    write(out / 'predicted.json', dict(row=row, models=list(models), panels=PANELS,
                                      populations=POPULATIONS, seconds=perf_counter() - begin))


def score(row, methods=MODELS):
    from tools.pamf_family_toggle import measure
    src = Path.cwd().parents[1]
    out = output(row)
    meta = read(out / 'freeze.json')
    pred = read(out / 'predicted.json')
    require(pred['row'] == meta['row'] == row and pred['models'] == list(meta['models']) == list(methods)
            and pred['panels'] == list(PANELS) and pred['populations'] == POPULATIONS, 'Predictions missing')
    _, c, files = ground_context(src)
    _, order, _, _ = source_rows(files, c, 'V')
    physical = np.asarray(c['role_ids']['V'])[order[:, :, :20]]
    results, switches, simulation = [], [], []
    for m, fields in meta['models'].items():
        folder = src / 'runs' / fields['folder']
        for panel in PANELS:
            path = out / f'{m}_{panel}.npy'
            if panel == 'development' and m not in ('E50', 'repl'):
                path = (src / 'runs' / R58 / f"order_s{meta['seed']}" / 'hard54_before.npy'
                        if m == 'hard54' else folder / 'member_proxy.npy')
            scores = membership.score(m, folder, physical, fields['tau'], field=fields['field'], path=path)
            results.extend(dict(panel=panel, **x) for x in scores['results'])
            switches.extend(dict(panel=panel, **x) for x in scores['switches'])
        cube = np.load(out / f'{m}_analytic.npy', allow_pickle=False)
        require(cube.shape == (len(POPULATIONS), 2, 6, 36, 11, 160), 'Incomplete analytic panel')
        for pop, cases in zip(POPULATIONS, cube):
            for ph, z in zip(('clean', 'practical'), cases):
                simulation.append(dict(model=m, population=pop, phase=ph, **measure(z, pop, fields['tau'])))
        print('AUDITED', row, m, flush=True)
    write(out / 'complete.json', dict(row=row, results=results, switches=switches, simulation=simulation))
    print('SCORED', row, len(results), len(switches), len(simulation), flush=True)


if __name__ == '__main__':
    (score if sys.argv[2:] == ['score'] else predict)(sys.argv[1])
