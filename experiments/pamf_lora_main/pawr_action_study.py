"""Train and source-validate PAWR-Net amplitude-action compression."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import packet_same_domain_dual as dual
from . import pawr_compression as compact
from . import pawr_action_students as model


SEED = 2026121193
FRESH_SEED = 2026121203
DIRECTION_STEPS, DOSE_STEPS = 960, 640
WINDOWS = ('panel0', 'panel1', 'fresh')


def rows(project, side):
    bank, fit, cal = compact.source(project, side)
    g = bank['source_group_rows']
    g = np.asarray(g.tolist() if torch.is_tensor(g) else g)
    taken = np.concatenate((fit, cal))
    rng = np.random.default_rng(SEED)
    extra = [rng.choice(np.setdiff1d(np.flatnonzero(g == k), taken), len(fit)//len(np.unique(g)), replace=False)
             for k in np.unique(g)]
    expanded = np.concatenate((fit, *extra))
    if len(expanded) != 1440 or len(np.unique(expanded)) != 1440 or np.intersect1d(expanded, cal).size:
        raise ValueError('Source U fit, expansion or threshold split changed')
    return bank, expanded, cal


@torch.no_grad()
def cache(ref, bank, ids, batch):
    fields = []
    y, x, n = compact.training_signals(bank, ids)
    for chunk in y.split(batch):
        raw = chunk.cuda()
        mid, base, coord = ref.primary(raw)
        _, t, _ = ref.correction(raw, mid, base, coord, False)
        _, p, a = ref.correction(raw, mid, base, coord, True)
        fields.append(tuple(z.cpu() for z in (mid, base, t, p, a)))
    return (y, x, n, *tuple(torch.cat(z) for z in zip(*fields, strict=True)))


def sample(data, ids, mode):
    y, x, n, mid, base, teacher, prior, old = data
    yi, mi, b, t, p, a = (z[ids].cuda() for z in (y, mid, base, teacher, prior, old))
    xi = x[[i % n for i in ids]].cuda()
    clean = torch.tensor(ids, device='cuda:0') < n
    if mode != 'aux_refine':
        p = torch.zeros_like(p)
    return yi, xi, clean, model.block(b), model.inputs(yi, mi, model.block(b)), t, p, a


def optimize_direction(net, data, batch, side):
    net.evidence.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.00025, weight_decay=.001)
    for step in range(1, DIRECTION_STEPS + 1):
        ids = torch.randint(len(data[0]), (batch,)).tolist()
        y, x, clean, base, features, teacher, prior, _ = sample(data, ids, net.mode)
        direction, _, _ = net.direction(features, prior, y, base)
        loss = model.action_loss(net.mode, direction, teacher, base, y, x, clean)
        n = dual.step_update(loss, opt, params)
        opt.step()
        if step in (1, 320, 640, DIRECTION_STEPS):
            print('PAWR_ACTION_FIT', side, net.mode, 'direction', step, float(loss.detach()), float(n), flush=True)


@torch.no_grad()
def dose_data(net, data, ids):
    y, x, clean, base, features, _, prior, old = sample(data, ids, net.mode)
    d, valid, latent = net.direction(features, prior, y, base)
    want, safe = model.shape_score(base, d, x, y, clean)
    b = dual.ladder.tiled_evidence(d[:, None], base, y)[:, 0].mean(-1)
    slope = (d * base.conj()).real.mean((-2,-1)) / dual.energy(y).clamp_min(1e-8)
    evidence = torch.cat((latent.mean((1, 3)), latent.amax((1, 3)), b, slope[:, None]), 1)
    return evidence, want, safe & valid[:, None], clean, old


def optimize_dose(net, data, batch, side):
    net.requires_grad_(False)
    net.evidence.requires_grad_(True)
    params = list(net.evidence.parameters())
    opt = torch.optim.AdamW(params, lr=.0003, weight_decay=.001)
    # The direction is frozen. Cache its exact paired marginal utilities once.
    packed = []
    for start in range(0, len(data[0]), batch):
        ids = list(range(start, min(start + batch, len(data[0]))))
        packed.append(dose_data(net, data, ids))
    feats, actual, valid, _, _ = (torch.cat(z) for z in zip(*packed, strict=True))
    for step in range(1, DOSE_STEPS + 1):
        ids = torch.randint(len(feats), (batch,), device='cuda:0')
        error = (.20 * net.evidence(feats[ids]) - actual[ids].clamp(-1.5, 1.5)) / .10
        per = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none') + .20 * error.relu()
        mask = valid[ids]
        loss = (per * mask).sum() / mask.sum().clamp_min(1)
        n = dual.step_update(loss, opt, params)
        opt.step()
        if step in (1, 320, DOSE_STEPS):
            print('PAWR_ACTION_FIT', side, net.mode, 'dose', step, float(loss.detach()), float(n), flush=True)


@torch.no_grad()
def calibrate(net, data, batch):
    packed = [dose_data(net, data, list(range(i, min(i + batch, len(data[0])))))
              for i in range(0, len(data[0]), batch)]
    features, actual, valid, clean, old = (torch.cat(z) for z in zip(*packed, strict=True))
    score = .20 * net.evidence(features)
    floors = score.new_tensor((.008, .01, .015, .02, .025))
    # Select on a source IQ counterfactual and retain comparable opportunity for
    # correction to the previous compact model. Deployment has no clean label.
    prev_rate = (old[~clean] > 0).float().mean()
    grid, intervals = dual.ladder.ladder_tensors(score)
    curve = torch.cat((actual.new_zeros(len(actual), 1), (actual * intervals).cumsum(1)), 1)
    best = None
    for offset in torch.linspace(-.04, .14, 31, device=score.device):
        threshold = (floors + offset).clamp_min(.002)
        amount, index = dual.ladder.dose_selection(score, valid, threshold)
        realized = curve.gather(1, (index + 1)[:, None]).squeeze(1)
        rate = (amount[~clean] > 0).float().mean()
        risk = (realized - 2 * (-realized).relu()).mean()
        coverage = (rate - prev_rate).abs()
        clean_edits = (amount[clean] > 0).float().mean()
        value = float(risk - .0008 * coverage - .0004 * clean_edits)
        if best is None or value > best[0]:
            best = (value, threshold, torch.bincount(index + 1, minlength=6).tolist())
    return best[1], best[2]


def fit(project, side, out, batch):
    torch.manual_seed(SEED)
    ref = model.References(project, side)
    students = {k: model.Polisher(k).cuda() for k in model.MODES}
    with torch.no_grad():
        y = torch.randn(2, 256 if side == 'wisig' else 8192, dtype=torch.complex64, device='cuda:0')
        mid, base, coord = ref.primary(y)
        for state in (False, True):
            z, prior, index = ref.correction(y, mid, base, coord, state)
            if not bool(z.isfinite().all()):
                raise ValueError('Native true-weight no-query smoke failed')
        for k, m in students.items():
            b = model.block(base)
            p = prior if k == 'aux_refine' else torch.zeros_like(prior)
            z, _, _ = model.dose(m, model.inputs(y, mid, b), p, y, b, y.real.new_zeros(5))
            if not bool(z.isfinite().all()):
                raise ValueError('Student no-query smoke failed')
    print('PAWR_ACTION_SMOKE', side, flush=True)
    bank, train, cal = rows(project, side)
    t = cache(ref, bank, train, batch)
    c = cache(ref, bank, cal, batch)
    print('PAWR_ACTION_CACHE', side, len(train), len(cal), flush=True)
    for k, m in students.items():
        optimize_direction(m, t, batch, side)
        optimize_dose(m, t, batch, side)
        threshold, usage = calibrate(m, c, batch)
        compact.save(out/'models'/f'{k}.pt', dict(mode=k, side=side, state=m.state_dict(),
                     cutoff=threshold.cpu().tolist(), steps=[DIRECTION_STEPS, DOSE_STEPS]))
        print('PAWR_ACTION_FROZEN', side, k, ref.parameters_for(k, m), usage, flush=True)


def freeze(project, side):
    parent = project / 'runs' / model.PARENT / side
    manifest = [dual.retained_panel(project, side, i)[1] for i in (0, 1)]
    # Exclude all available earlier directional panels from this fresh draw.
    for profile in dual.previous.SEEDS:
        manifest.append(dual.previous.panel(project, side, profile)[0])
    for i in (0, 1):
        manifest.append(dual.packet.panel(project, side, i)[0])
    historical = project/'runs'/dual.previous.STACK/side/'held'/'predictions.npz'
    manifest.append(dual.bench.load_npz(historical)['ids'])
    if side == 'lora':
        old_dura = project/'runs'/dual.previous.R69/'held'/'prediction.npz'
        manifest.append(dual.bench.load_npz(old_dura)['ids'])
    ids, rx, day = dual.previous.old.panel(project, side, seed=FRESH_SEED, exclude=np.concatenate(manifest))
    if np.isin(ids, np.concatenate(manifest)).any():
        raise ValueError('Fresh source V overlap')
    return ids, rx, day


def prepare(project, side, out):
    ids, rx, day = freeze(project, side)
    dest = out/'fresh'
    dual.previous.old.prepare(project, side, dest, selection=(ids, rx, day))
    dual.bench.save_npz(dest/'manifest.npz', ids=ids, rx=rx, day=day, side=side)


def load_models(out, side):
    for k in model.MODES:
        state = compact.weights(out/'models'/f'{k}.pt', side, 'mode', k)
        m = model.Polisher(k).cuda().eval().requires_grad_(False)
        m.load_state_dict(state['state'], strict=True)
        t = torch.tensor(state['cutoff'], device='cuda:0')
        if t.shape != (5,) or not bool(t.isfinite().all()):
            raise ValueError('Invalid fixed student threshold')
        yield k, m, t


def panel(project, side, out, mode):
    if mode == 'fresh':
        saved = dual.bench.load_npz(out/'fresh'/'manifest.npz')
        chosen = freeze(project, side)
        if (str(saved['side']) != side or
                any(not np.array_equal(saved[k], v) for k, v in zip(('ids','rx','day'), chosen, strict=True))):
            raise ValueError('Fresh source panel differs from preregistered sample')
        return out/'fresh', *chosen, None
    i = int(mode[-1])
    root, ids, rx, day, refs = compact.original_panel(project, side, i)
    old = dual.bench.load_npz(project/'runs'/model.PARENT/side/f'panel{i}.npz')
    old_mode = 'gain32' if side == 'wisig' else 'dura_student'
    z = old['predictions'][:, tuple(old['modes']).index(old_mode)]
    if any(not np.array_equal(old[k], v) for k, v in zip(('ids','rx','day'), (ids,rx,day), strict=True)):
        raise ValueError('Earlier compact control cohort differs')
    return root, ids, rx, day, np.concatenate((refs, z[:, None]), 1)


def same_window(teacher, candidate, base, y):
    minimum = (1e-6 * model.rms(y)[:, None]).square()
    active = (dual.energy(teacher) > minimum) & (dual.energy(candidate) > minimum)
    ref, a = model.unit(teacher * active[...,None], y)
    new, b = model.unit(candidate * active[...,None], y)
    common = (dual.ladder.safe_grid(torch.stack((ref, new), 1), base)[..., 1].all(1) & a & b)
    scale = .003 * common[:, None, None]
    return (base + ref*scale).flatten(-2), (base + new*scale).flatten(-2), common


@torch.no_grad()
def predict(project, side, out, batch, which):
    ref = model.References(project, side)
    students = tuple(load_models(out, side))
    reader = dual.identity.reader(project, side)
    root, ids, rx, day, archived = panel(project, side, out, which)
    records, matches, counts, matched_masks = [], [], [], []
    for i, scene in enumerate(dual.bench.SCENES):
        raw = dual.bench.load_npz(root/f'{scene}.npz')
        if (str(raw['side']) != side or str(raw['scene']) != scene or
                any(not np.array_equal(raw[k], v) for k, v in zip(('ids','rx','day'), (ids,rx,day), strict=True))):
            raise ValueError('Prediction source panel changed')
        pred, paired, levels, masks = [], [], [], []
        for start in range(0, len(ids), batch):
            y = dual.io.arr_tensor(raw['raw'][start:start + batch], 'cuda:0')
            mid, native, coord = ref.primary(y)
            base = model.block(native)
            features = model.inputs(y, mid, base)
            v, t, amount = ref.correction(y, mid, native, coord, False)
            w, p, prev_amount = ref.correction(y, mid, native, coord, True)
            a, b, c = [], [], []
            edit = [amount, prev_amount]
            for mode, policy, guard in students:
                prior = p if mode == 'aux_refine' else torch.zeros_like(p)
                z, d, dose_index = model.dose(policy, features, prior, y, base, guard)
                pair0, pair1, keep = same_window(t, d, base, y)
                a.append(z)
                b.append((pair0, pair1))
                c.append(keep)
                edit.append(dose_index)
            def labels(x):
                logits = reader(x)
                if logits.shape != (len(y), dual.identity.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
                    raise ValueError('Frozen reader returned invalid logits')
                return np.asarray(logits.argmax(1).tolist(), dtype=np.int16)
            pred.append(np.stack([labels(x) for x in (native, v, w, *a)]))
            paired.append(np.stack([[labels(x) for x in z] for z in b]))
            levels.append(np.asarray([q.tolist() for q in edit], dtype=np.int8))
            masks.append(np.asarray([q.tolist() for q in c], dtype=bool))
        pred = np.concatenate(pred, axis=-1)
        if archived is not None and not np.array_equal(pred[:3], archived[i]):
            difference = (~np.equal(pred[:3], archived[i])).sum(1)
            raise ValueError(f'Reference replay changed in {side}/{which}/{scene}: {difference}')
        records.append(pred)
        matches.append(np.concatenate(paired, axis=-1))
        counts.append(np.concatenate(levels, axis=-1))
        matched_masks.append(np.concatenate(masks, axis=-1))
        print('PAWR_ACTION_PREDICTED', side, which, scene, len(ids), flush=True)
    dual.bench.save_npz(out/f'{which}-predictions.npz', side=side, panel=which,
        ids=ids, rx=rx, day=day, views=dual.bench.SCENES, modes=model.NAMES,
        predictions=np.stack(records), same_dose=np.stack(matches), dose=np.stack(counts),
        eligibility=np.stack(matched_masks))
    print('PAWR_ACTION_PREDICTIONS_FROZEN', side, which, flush=True)


@torch.no_grad()
def timing(project, side, out):
    ref = model.References(project, side)
    students = dict((k, (p, cut)) for k, p, cut in load_models(out, side))
    bank, _, cal = rows(project, side)
    probes = bank['left'][cal[:8].tolist()].cuda().split(1)
    variants = model.NAMES[1:]

    def evaluate(name, y):
        mid, b, coord = ref.primary(y)
        if name in model.NAMES[1:3]:
            return ref.correction(y, mid, b, coord, name == 'previous_compact')[0]
        policy, cut = students[name]
        base = model.block(b)
        aux = ref.prior_direction(y, mid, b, coord) if name == 'aux_refine' else torch.zeros_like(base)
        return model.dose(policy, model.inputs(y, mid, base), aux, y, base, cut)[0]

    times = {k: [] for k in variants}
    for i in range(64):
        j = i % len(variants)
        y = probes[i % len(probes)]
        for k in variants[j:] + variants[:j]:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            evaluate(k, y)
            torch.cuda.synchronize()
            if i >= 16:
                times[k].append((time.perf_counter_ns()-start)/1e6)
    dual.bench.write_json(out/'timing.json', dict(device=torch.cuda.get_device_name(0),
         definition='Paired FP32 batch 1 synchronized recovery only',
         rows={k: dict(parameters=ref.parameters_for(k, students.get(k, (None,))[0]),
                       p50_ms=float(np.median(times[k])), p95_ms=float(np.percentile(times[k],95)))
               for k in variants}))
    print('PAWR_ACTION_TIMING_DONE', side, flush=True)


def aggregate(rows):
    actual = np.concatenate([p[0] for p in rows], axis=-1)
    fixed = np.concatenate([p[1] for p in rows], axis=-1)
    eligible = np.concatenate([p[2] for p in rows], axis=-1)
    dose_ids = np.concatenate([p[3] for p in rows], axis=-1)
    rx = np.concatenate([p[4] for p in rows])
    all_marks = np.ones_like(actual[1:, 0])
    cmp = dual.packet.pair_summary
    results = {}
    for i, k in enumerate(model.NAMES):
        after = actual[1:, i]
        row = dict(correct=actual[:, i].sum(-1).tolist(), native=cmp(after, actual[1:, 0], all_marks, rx),
                   pawr=cmp(after, actual[1:, 1], all_marks, rx),
                   previous=cmp(after, actual[1:, 2], all_marks, rx))
        if i > 0:
            row['practical_doses'] = np.bincount(dose_ids[1:, i-1].ravel(), minlength=6).tolist()
            row['clean_doses'] = np.bincount(dose_ids[0, i-1], minlength=6).tolist()
        if i >= 3:
            a = i - 3
            row['same_dose'] = cmp(fixed[1:, a, 1], fixed[1:, a, 0], eligible[1:, a], rx)
        results[k] = row
    return results


def score(project, side, out):
    rows = []
    known = []
    for which in WINDOWS:
        _, ids, rx, day, archived = panel(project, side, out, which)
        saved = dual.bench.load_npz(out/f'{which}-predictions.npz')
        p, equal, q, keep = (saved[k] for k in ('predictions','same_dose','dose','eligibility'))
        if (str(saved['side']) != side or str(saved['panel']) != which or tuple(saved['modes']) != model.NAMES or
                tuple(saved['views']) != dual.bench.SCENES or p.shape != (7, len(model.NAMES), len(ids)) or
                equal.shape != (7, 3, 2, len(ids)) or q.shape != (7, len(model.NAMES)-1, len(ids)) or
                keep.shape != (7, 3, len(ids)) or q.min() < 0 or q.max() > 5 or
                min(p.min(), equal.min()) < 0 or max(p.max(),equal.max()) >= dual.identity.CLASSES_PER_SIDE[side] or
                (archived is not None and not np.array_equal(p[:,:3], archived)) or
                any(not np.array_equal(saved[k], v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('All clean and practical predictions must be frozen before scoring')
        if any(np.intersect1d(ids, prior).size for prior in known):
            raise ValueError('Physical source validation panels overlap')
        known.append(ids)
        rows.append((ids, p, equal, q, keep, rx))
    usable = []
    for ids, p, equal, q, keep, rx in rows:
        true = dual.identity.source_truth(project, side, ids, rx)
        usable.append((p == true[None,None], equal == true[None,None,None], keep, q, rx))
    dual.bench.write_json(out/'combined.json', dict(side=side, views=dual.bench.SCENES,
        prior1200=aggregate(usable[:2]), fresh600=aggregate(usable[2:]), results=aggregate(usable),
        panels=[aggregate([r]) for r in usable]))
    print('PAWR_ACTION_CPU_SOURCE_TRUTH_LAST', side, 1800, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('fit', 'prepare', 'predict', 'timing', 'score'))
    cli.add_argument('side', choices=('wisig','lora'))
    cli.add_argument('project', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--panel', choices=WINDOWS)
    cli.add_argument('--batch', type=int, default=32)
    a = cli.parse_args()
    args = (a.project, a.side, a.out)
    if a.stage == 'fit':
        fit(*args, a.batch)
    elif a.stage == 'predict':
        predict(*args, a.batch, a.panel)
    else:
        globals()[a.stage](*args)


if __name__ == '__main__':
    main()
