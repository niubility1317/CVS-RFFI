"""Train signed arm decisions and joint damage costs under exact same-dose interventions."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_branch_bending as b


v, h, p, d, q, u, r = b.v, b.h, b.p, b.d, b.q, b.u, b.r
PARENT = b.PARENT
TAG = "PAWR_FACTORIAL_RISK"
SEED = 2026122343
VARIANTS = ("expanded", "independent", "factorial", "guarded")
PRIMARY = "guarded"
DOSE = b.DOSE


def choices(arms):
    # [D/G, V11+/V11-/residual+/residual-, window, sample]
    return torch.stack((arms, -arms), 3).flatten(2, 3)*DOSE


def probes(ref, arms):
    options = choices(arms)
    total = options[:, 0, :, None]+options[:, 1, None]
    combined = total*(DOSE*r.rms(h.window(ref))[:, None, None]/r.rms(total))
    return torch.cat((ref[:, None], ref[:, None]+options.flatten(-2).flatten(1, 2),
                      ref[:, None]+combined.flatten(-2).flatten(1, 2)), 1)


def pair_cues(arms, features):
    """Both bases are visible to the interaction head but never to isolated arm decisions."""
    fields = arms/r.rms(arms)
    cross = (fields[:, 0, :, None].conj()*fields[:, 1, None]).mean(-1)
    coords = torch.cat((cross.real, cross.imag), 1)
    coupling = torch.cat((coords.mean(-1), coords.std(-1), coords.abs().amax(-1)), 1)
    return torch.cat((features.flatten(1), coupling.flatten(1)), 1)


def effects(hit, margin):
    # Ordinary gain, risk-adjusted gain; one target per actual signed action.
    score = .88*margin/(2.+margin.abs())+.12*hit.float()
    delta = score[..., 1:]-score[..., :1]
    solo = delta[..., :8].unflatten(-1, (2, 4))
    table = delta[..., 8:].unflatten(-1, (4, 4))
    best = torch.maximum(solo[..., 0, :, None], solo[..., 1, None, :])
    solo_risk = solo-.8*(-solo).relu()
    joint_risk = table-.8*(-table).relu()-.5*(best-table).relu()
    return torch.cat((solo, solo_risk), -1), torch.cat((table.flatten(-2), joint_risk.flatten(-2)), -1)


@torch.no_grad()
def measure(project, side, bank, rows, stack, gate, frame, parent, reader, net, batch):
    folds = d.old.p.s.fit_groups(bank, rows)
    valid = folds >= 0
    if int(valid.sum()) != 960:
        raise ValueError("The decision training role changed")
    clean = bank["clean"][rows[valid.tolist()].tolist()]
    truth = torch.full_like(folds, -1, dtype=torch.long)
    truth[valid] = torch.cat([reader(t.cuda()).argmax(1).cpu() for t in clean.split(batch)])
    samples = []
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    for draw, source in enumerate((q.prior.prev.source_views, d.f.replicate)):
        for env, signals in enumerate(source(project, side, bank, rows)):
            if not env:
                continue
            for off in range(0, len(rows), batch):
                group = folds[off:off+batch]
                keep = group >= 0
                if not keep.any():
                    continue
                y = signals[off:off+batch][keep].cuda()
                pseudo = truth[off:off+batch][keep].cuda()
                data = d.r.grid(y, stack, gate, parent, frame)
                sides = []
                for k in (0, 1):
                    arms, features, _ = v.arm_data(data, k, net)
                    wave = probes(data["pair"][:, k], arms)
                    logits = q.study.classified(reader, wave, batch, classes)
                    hit, margin = h.weak.labels(logits, pseudo)
                    sides.append((features, pair_cues(arms, features), hit, margin, data["allow"][:, k]))
                samples.append((*[torch.stack(t, 1).cpu() for t in zip(*sides, strict=True)], group[keep]))
            print(TAG+"_PROBES", side, draw, env, flush=True)
    values = tuple(torch.cat(k) for k in zip(*samples, strict=True))
    if any(len(z) != 3840 or not torch.isfinite(z).all() for z in values):
        raise ValueError("Missing or invalid directional responses")
    return values


def fit(values):
    x, z, hit, margin, allow, folds = values
    if (hit.shape != (3840, 2, 25) or hit.shape != margin.shape
            or x.shape[:4] != (3840, 2, 2, 2) or allow.shape != (3840, 2)
            or not torch.equal(folds[:960].repeat(4), folds)
            or not torch.equal(torch.bincount(folds[:960]), torch.full((4,), 240, dtype=torch.long))):
        raise ValueError("Wrong grouped decision probe set")
    solo, joint = effects(hit, margin)
    banks = []
    held = torch.full_like(joint, float("nan"))
    for k in (0, 1):
        heads = []
        for j in range(3):
            f = z[:, k] if j == 2 else x[:, k, j].flatten(1)
            y = joint[:, k] if j == 2 else solo[:, k, j]
            group = []
            for fold in range(4):
                valid = (folds[:1920] != fold) & allow[:, k].reshape(2, 1920).all(0)
                model = d.r.paired_ridge(f.unflatten(0, (2, 1920))[:, valid],
                                         y.unflatten(0, (2, 1920))[:, valid], 2., False)
                group.append(model)
                if j == 2:
                    test = folds == fold
                    held[test, k] = d.r.estimate([model], f[test], False).squeeze(-1)
            heads.append(group)
        banks.append(heads)
    if not torch.isfinite(held).all():
        raise ValueError("Incomplete out-of-fold table")
    group = hit[..., 9:]
    single = hit[..., 1:9].unflatten(-1, (2, 4))
    possible = (~hit[..., 0, None] & single.any(-1)).sum(0)
    selected = held.unflatten(-1, (2, 16)).argmax(-1)
    kept = group.gather(-1, selected)
    stats = dict(possible=possible.tolist(), paired=((~hit[..., 0]) & group.any(-1)).sum(0).tolist(),
                 joint_only=(~hit[..., 0] & group.any(-1) & ~single.any(-1).any(-1)).sum(0).tolist(),
                 reference=hit[..., 0].sum(0).tolist(), unguarded_oof=kept.sum(0).tolist(),
                 harm=(~kept & hit[..., :1]).sum(0).tolist(),
                 rescue=(kept & ~hit[..., :1]).sum(0).tolist())
    if not possible.any(0).all():
        raise ValueError("Missing branch opportunities during training")
    return banks, stats


def prefer(score, valid, old):
    """Switch only on a positive advantage larger than its across-fit spread."""
    base = score.gather(-2, old[..., None, None].expand(*old.shape, 1, score.shape[-1]))
    gain = score-base
    lower = gain.mean(-1)-gain.std(-1, unbiased=False)
    pick = lower.masked_fill(~valid, -torch.inf).argmax(-1)
    return torch.where(lower.gather(-1, pick[..., None]).squeeze(-1) > 0., pick, old)


def actions(individual, table, available, old):
    usable = torch.stack((torch.ones_like(available), available), -1).repeat_interleave(2, -1)
    valid = (usable[:, 0, :, None] & usable[:, 1, None]).flatten(1)
    alone = individual[:, :, :4].mean(-1).masked_fill(~usable, -torch.inf).argmax(-1)
    best = table[:, :16].mean(-1).masked_fill(~valid, -torch.inf).argmax(-1)
    anchor = old[:, 0]*4+old[:, 1]
    protected = prefer(table[:, 16:], valid, anchor)
    protect_solo = prefer(individual[:, :, 4:], usable, old)
    def decode(ids):
        return torch.stack((ids//4, ids % 4), -1)
    return torch.stack((alone, decode(best), decode(protected)), 1), torch.stack((alone, alone, protect_solo), 1)


def role(data, k, parent, params):
    control, solo, initial, _ = v.role_updates(data, k, *parent)
    old = initial[:, 1]
    fields, x, usable = v.arm_data(data, k, parent[0])
    score = torch.stack([d.r.estimate(params[j], x[:, j].flatten(1), False) for j in (0, 1)], 1)
    table = d.r.estimate(params[2], pair_cues(fields, x), False)
    pick, alone = actions(score, table, usable, old)
    options = choices(fields)
    rows = torch.arange(len(x), device=x.device)
    def select(indices):
        return torch.stack([options[rows[:, None], j, indices[..., j]] for j in (0, 1)], 2)
    selected = select(pick)
    target = DOSE*r.rms(h.window(data["pair"][:, k]))[:, None]
    scaled = selected*(target/r.rms(selected.sum(2)))[:, :, None]
    new = torch.cat((torch.zeros_like(scaled), scaled), 2).transpose(2, 3)
    return (torch.cat((control[:, 1:2], new), 1),
            torch.cat((solo[:, 1:2], select(alone).flip(2)), 1),
            torch.cat((old[:, None], pick), 1), torch.cat((old[:, None], alone), 1))


def predict(data, choice, models, recorder=None):
    parent, params = models
    both = [role(data, k, parent, params[k]) for k in (0, 1)]
    parts, solo, pick, alone = [d.select_role(tuple(z), choice) for z in zip(*both, strict=True)]
    pair = data["pair"]
    ref = u.at(pair, choice)
    axis = h.window(u.at(data["menu"][:, :, 2], choice)-ref)
    active = u.at(data["allow"], choice)
    target = DOSE*r.rms(h.window(ref))*active[:, None, None]
    check = torch.cat((parts.sum(3).unsqueeze(2), solo), 2)
    error = (r.rms(check)-target[:, None, None]).abs().amax((2, 3, 4))
    if error.amax() > 1.e-6:
        raise ValueError("Unequal action dose")
    result = []
    for j in range(len(VARIANTS)):
        endpoints = pair+torch.stack((both[0][1][:, j, 1], both[1][1][:, j, 0]), 1).flatten(-2)
        result.append(h.readouts(parts[:, j], solo[:, j], ref, axis, endpoints))
    if recorder is not None:
        recorder.append(tuple(z.cpu() for z in (active, error, pick, alone)))
    return tuple(torch.stack(t, 1) for t in zip(*result, strict=True))


def audit(records):
    active, err, pick, alone = [torch.cat(z).unflatten(0, (13, 450)) for z in zip(*records, strict=True)]
    if not torch.isfinite(err).all() or not torch.equal(pick[:, :, 1], alone[:, :, 1]):
        raise ValueError("Invalid solo or joint action")
    result = {}
    for name, block in (("clean", slice(1)), ("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        ok = active[block]
        result[name] = {}
        for j, key in enumerate(VARIANTS):
            x, y = pick[block, :, j][ok], alone[block, :, j][ok]
            change = (x != pick[block, :, 0][ok]).int().sum(-1)
            result[name][key] = dict(active=len(x), dose_error=float(err[block, :, j].amax()),
                                     changes=torch.bincount(change, minlength=3).tolist(),
                                     differ_solo=(x != y).sum(0).tolist(),
                                     table=torch.bincount(4*x[:, 0]+x[:, 1], minlength=16).reshape(4, 4).tolist())
    return result


def run(project, side, out):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 16
    with torch.no_grad():
        u.smoke(side, stack, gate)
        frame = d.old.p.s.parent_models(project, side)
        parent = b.frozen(project, side)
        old = d.f.load_parent(project, side)
        reader = q.dual.identity.reader(project, side)
        y = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        data = d.r.grid(y, stack, gate, old, frame)
        for k in (0, 1):
            arms, x, _ = v.arm_data(data, k, parent[0])
            signals = probes(data["pair"][:, k], arms)
            if not all(torch.isfinite(z).all() for z in (signals, pair_cues(arms, x), reader(signals[:, 0].contiguous()))):
                raise ValueError("Invalid same-domain no-query smoke")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    _, _, bank, rows, _ = h.weak.roles(project, side)
    values = measure(project, side, bank, rows, stack, gate, frame, old, reader, parent[0], batch)
    params, stats = fit(values)
    q.compact.save(out/"decisions.pt", dict(side=side, parent=PARENT, seed=SEED, fit=960,
                                           params=params, variants=VARIANTS))
    count = sum(head[2].numel()+head[3].numel() for arm in params for group in arm for head in group)
    elapsed = time.perf_counter()-start
    print(TAG+"_FROZEN", side, elapsed, count, flush=True)
    learned = [v.c.deploy([bank], "cuda")[0] for bank in params]
    records = []
    def record(data, choice, models):
        return predict(data, choice, models, records)
    panels = h.evaluate(project, side, out, stack, gate, frame, batch, (parent, learned),
                        predictor=record, order=VARIANTS, start_draw=21, tag=TAG, group_limit=1)
    if len(panels) != 1 or panels[0]["results"]["redraw"]["rows"] != 2700:
        raise ValueError("Missing joint control panel")
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, parent=PARENT, seed=SEED, train=960, steps=0, methods=VARIANTS,
        primary=PRIMARY, params=count, training=stats, dose=DOSE, archive_seed=h.a.SEED,
        additional_draws=[21, 22, 23], hold=[450], panels=panels, direction=audit(records),
        training_seconds=elapsed, elapsed_seconds=time.perf_counter()-start,
        peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("scan",))
    ap.add_argument("side", choices=("wisig", "lora"))
    ap.add_argument("project", type=Path)
    ap.add_argument("run", type=Path)
    cfg = ap.parse_args()
    destination = cfg.run/cfg.side
    if any(destination.glob("*.pt")) or any(destination.glob("*.json")):
        raise FileExistsError("Existing output")
    run(cfg.project, cfg.side, destination)
    print(TAG+"_U_COMPLETE", cfg.side, flush=True)
