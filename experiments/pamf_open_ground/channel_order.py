"""V-only paired channel-order test. No changes to the Phase1 received window."""
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import gallery_audit as ga, reference_open, virtual
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .metrics import threshold
from .new_population import output, inspect, load_tail
from .reinforce import native_features
from .worker import array, SCENES

SEEDS = {f'order_s{s}': s for s in range(SEED, SEED + 3)}
ROWS = list(SEEDS)
MODELS = ('mix0', 'track54', 'hard54', 'turnT')
ARMS = ('before', 'after', 'lag24', 'zero')
R52 = '20261230-phase1-pamf-real-gallery-audit-m3-r52'
R55 = '20261230-phase1-pamf-tracked-threshold-wisig-m8-r55'
R56 = '20261230-phase1-pamf-negative-repeats-wisig-m8-r56'


def parent(m, seed):
    if seed != SEED:
        return R56 + '/' + f'{m}_s{seed}_e75'
    return (ga.R50 if m == 'mix0' else R55) + '/' + m + '_e75'


def validate(c):
    require(c['rows'] == ROWS and c['seeds'] == SEEDS and c['source_run'] == SOURCE_RUN
            and c['methods'] == list(MODELS) and c['arms'] == list(ARMS)
            and c['role'] == 'V' and c['epochs'] == c['steps'] == 0
            and c['controls'] == [ga.PROFILE, ga.DONOR, ga.REGISTER]
            and c['parents'] == {row: {m: parent(m, sd) for m in MODELS}
                                 for row, sd in SEEDS.items()},
            'Expected three paired V-only order audits')


def make_base(batch, ix):
    # Same clean offsets and six-packet donor assignment as ga.radios.
    require(ix.shape == (15, 6, 90) and batch.shape == (15, 6, 90, 2, 256),
            'Expected held V positions 20:110')
    rng = np.random.default_rng(ga.DONOR)
    permutation = np.stack([rng.permutation(540) for _ in range(15)])
    chosen = np.take_along_axis(ix.reshape(15, 540), permutation, axis=1).ravel()
    device = batch.device
    donors = torch.tensor(permutation.tolist(), device=device)
    x = virtual.normalize(torch.complex(batch[..., 0, :], batch[..., 1, :]))
    cell = x.mean(2)
    center = cell.mean(1, keepdim=True)
    noise = (x - cell[:, :, None]).flatten(1, 2)
    noise = noise[torch.arange(15, device=device)[:, None], donors].reshape(15, 90, 6, 256)
    family = torch.arange(90, device=device) % 6
    mean = center + .75 * (cell[:, family] - center)
    delta = ga.displacement(batch)[:, :, None]
    without = mean[:, :, None] + noise
    full = (mean[:, :, None] + delta) + noise
    return chosen, full, without, delta


def as_iq(z):
    return array(torch.stack((z.real, z.imag), dim=-2)).reshape(-1, 2, 256)


def versions(full, base, delta):
    # Only delay the injected displacement in lag24, never shift a received packet.
    z = virtual.normalize(base)
    shifted = F.pad(delta[..., :-24], (24, 0))
    return dict(before=virtual.normalize(full), after=virtual.normalize(z + delta),
                lag24=virtual.normalize(z + shifted), zero=z)


def radios(x, order, rx, day, ids):
    require(order.shape == (15, 6, 300) and len(x) == len(ids) == 27000, 'Expected V only')
    ix = order[:, :, 20:110]
    clean = torch.utils.dlpack.from_dlpack(np.ascontiguousarray(x[ix])).cuda()
    who, full, base, delta = make_base(clean, ix)
    require(len(np.unique(who)) == 8100, 'V donor reuse')
    probes = [as_iq(virtual.normalize(v)) for v in (full, base)]
    # Every arm has exactly the same clean references except the zero control.
    packets = {k: [probes[int(k == 'zero')]] for k in ARMS}
    for sc in SCENES[1:]:
        def channel(iq):
            y = simulate(iq, range(len(who)), rx[who], day[who], [ids[i] for i in who], sc)
            t = torch.utils.dlpack.from_dlpack(y).cuda().reshape(15, 90, 6, 2, 256)
            return torch.complex(t[..., 0, :], t[..., 1, :])
        arms = versions(channel(probes[0]), channel(probes[1]), delta)
        for k in ARMS:
            packets[k].append(as_iq(arms[k]))
        print('PAIRED_CHANNEL', sc, flush=True)
    return {k: np.concatenate(v) for k, v in packets.items()}


@torch.no_grad()
def predict(row):
    begin = perf_counter()
    root = Path.cwd().parents[1]
    out = output(row)
    out.mkdir()
    seed = SEEDS[row]
    rt, c, files = ground_context(root)
    source = root / 'runs' / SOURCE_RUN / 'F' / f'main_split-repl-shuffled_time-3view-s{seed}' / 'source'
    rt['PAMF_sources'] = {str(seed): str(source)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = frozen(rt, c, 'cuda:0', seed=seed, training_runtime=True)
    x, order, _, _ = source_rows(files, c, 'L_s')
    z, _ = native_features(reader, x[order.ravel()])
    tau = threshold(array(z).reshape(15, 6, 70, 160))
    print('CHECKPOINT_SMOKE_PASS', row, os.getpid(), tau, flush=True)
    models = {}
    for m in MODELS:
        folder = root / 'runs' / parent(m, seed)
        info = inspect(folder, source, seed, c)
        require(abs(info['initial_tau'] - tau) < 1.e-6, 'E50 mismatch')
        models[m] = dict(folder=parent(m, seed), tau=info['thresholds']['open'])
    write(out / 'freeze.json', dict(row=row, seed=seed, models=models, target_reads=0, updates=0))
    data = radios(*source_rows(files, c, 'V'), c['role_ids']['V'])
    for m, meta in models.items():
        load_tail(reader, root / 'runs' / meta['folder'], source)
        for arm in ARMS:
            _, features, _ = reference_open.extract(reader, data[arm], 'p60b')
            with (out / f'{m}_{arm}.npy').open('xb') as f:
                np.save(f, array(features).reshape(7, 15, 15, 6, 6, 160))
            print('FROZEN_PREDICTION', row, m, arm, round(perf_counter() - begin, 1), flush=True)
    write(out / 'predicted.json', dict(row=row, models=list(models), arms=ARMS,
                                      seconds=perf_counter() - begin))


def score(row):
    from tools.pamf_registration_toggle import panel, unit
    out = output(row)
    f = read(out / 'freeze.json')
    pred = read(out / 'predicted.json')
    require(f['row'] == pred['row'] == row and list(f['models']) == pred['models'] == list(MODELS)
            and pred['arms'] == list(ARMS), 'Incomplete matrix')
    root = Path.cwd().parents[1]
    _, c, files = ground_context(root)
    _, order, _, _ = source_rows(files, c, 'V')
    physical = np.asarray(c['role_ids']['V'])[order[:, :, :20]]
    results = []
    switches = []
    for m, meta in f['models'].items():
        folder = root / 'runs' / meta['folder']
        real = []
        for i, sc in enumerate(SCENES):
            n = 300 if i == 0 else 20
            with np.load(folder / (sc + '.npz'), allow_pickle=False) as z:
                require(np.array_equal(physical, z['ids'].reshape(15, 6, n)[:, :, :20]), 'V pairing')
                real.append(unit(z['open'].reshape(15, 6, n, 160)[:, :, :20]))
        legacy = (root / 'runs' / R52 / 'gallery_reference/mix0_e75.npy'
                  if f['seed'] == SEED and m == 'mix0' else folder / 'gallery_proxy.npy')
        for arm in ('legacy', *ARMS):
            path = legacy if arm == 'legacy' else out / f'{m}_{arm}.npy'
            z = np.load(path, allow_pickle=False)
            require(z.shape == (7, 15, 15, 6, 6, 160) and np.isfinite(z).all(), 'Incomplete features')
            v = unit(z)
            for i, sc in enumerate(SCENES):
                for ref in (['same'] if not i else ['clean', 'same']):
                    j = 0 if ref == 'clean' else i
                    info = dict(seed=f['seed'], model=m, arm=arm, scene=sc, reference=ref)
                    r1, v1 = real[i].copy(), v[i].copy()
                    r1[:, :, :5] = real[j][:, :, :5]
                    v1[:, :, :, :5] = v[j][:, :, :, :5]
                    for task, values in ga.gallery(r1, v1, meta['tau']).items():
                        results.append(dict(**info, task=task, **{k: 100 * val for k, val in values.items()}))
                    for role, other, values in panel(real[i], v[i], real[j], v[j], meta['tau']):
                        if other == 'mixed':
                            switches.append(dict(**info, query=role, **values))
        print('AUDITED', row, m, flush=True)
    write(out / 'complete.json', dict(row=row, results=results, switches=switches))
    print('SCORED', row, len(results), len(switches), flush=True)


if __name__ == '__main__':
    (score if sys.argv[2:] == ['score'] else predict)(sys.argv[1])
