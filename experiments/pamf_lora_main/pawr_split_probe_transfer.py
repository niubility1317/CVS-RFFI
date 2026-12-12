"""Source-decision-only, packet-fold test of sign transfer from wide probes to small updates."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_signed_response as r


d, h, q, u = r.d, r.h, r.q, r.u
SEED = 2026122273
TAG = "PAWR_PROBE_TRANSFER"
SCALES = (1, 4, 8)
# Four singles and their four combinations at each scale. Index 0 is always unchanged.
UNITS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
PROBES = ((0, 0),) + tuple((a*k, b*k) for k in SCALES for a, b in UNITS)
VERSIONS = ("nominal", "four", "eight", "pooled")
PRIMARY = "pooled"
FRACTIONS = (20, 50, 100)


@torch.no_grad()
def measure(project, side, bank, rows, stack, gate, frame, parent, reader, control, net, batch):
    groups = d.old.p.s.fit_groups(bank, rows)
    good = groups >= 0
    if int(good.sum()) != 960:
        raise ValueError("Unexpected decision training packets")
    clean = bank["clean"][rows[good.tolist()].tolist()]
    labels = torch.full((len(rows),), -1, dtype=torch.long)
    labels[good] = torch.cat([reader(k.cuda()).argmax(1).cpu() for k in clean.split(batch)])
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    blocks = []
    for draw, source in enumerate((q.prior.prev.source_views, d.f.replicate)):
        for sector, y in enumerate(source(project, side, bank, rows)):
            if sector == 0:
                continue
            for offset in range(0, len(rows), batch):
                folds = groups[offset:offset+batch]
                valid = folds >= 0
                if not valid.any():
                    continue
                signal = y[offset:offset+batch][valid].cuda()
                teacher = labels[offset:offset+batch][valid].cuda()
                data = d.r.grid(signal, stack, gate, parent, frame)
                reference = q.compact.forward(*control, signal)
                fixed = q.study.classified(reader, torch.cat((data["raw"], reference[:, None]), 1),
                                           batch, classes).argmax(2)
                tie = u.choose(data["pair"], signal.real.new_zeros(len(signal)))
                both = []
                for role in (0, 1):
                    fields, evidence = r.arm_data(data, role, net)
                    # Hold the common component at zero to isolate signed D and G changes.
                    dg = fields[:, 2:].flatten(-2)
                    delta = torch.tensor(PROBES, device=signal.device, dtype=signal.dtype) @ dg
                    score = q.study.classified(reader, data["pair"][:, role, None]+delta, batch, classes)
                    hit, margin = h.weak.labels(score, teacher)
                    merit = .12*hit.float()+.88*margin/(2.+margin.abs())
                    energy = d.magnitude(dg)/d.rms(data["pair"][:, role, None]).clamp_min(1e-8)
                    both.append((evidence[2], evidence[3], merit, hit, energy))
                extras = (data["route_features"], fixed == teacher[:, None], tie, folds[valid].cuda())
                blocks.append(tuple(x.cpu() for x in (*[torch.stack(v, 1) for v in zip(*both, strict=True)], *extras)))
            print(TAG+"_PROBES", side, draw, sector, flush=True)
    values = tuple(torch.cat(v) for v in zip(*blocks, strict=True))
    if any(v.shape[0] != 3840 or not torch.isfinite(v).all() for v in values):
        raise ValueError("Missing finite decision evidence")
    return values


def targets(merit):
    unit = merit[..., 1:].unflatten(-1, (3, 8))
    singles = (unit[..., :4]-merit[..., :1, None]).unflatten(-1, (2, 2))
    scaled = singles / merit.new_tensor(SCALES)[:, None, None]
    # Four separate fits at identical inputs, including a balanced estimate over all three scales.
    return torch.cat((scaled, scaled.mean(-3, keepdim=True)), -3).transpose(-3, -2)


def fit_predict(values):
    dx, gx, merit, _, _, route, _, tie, groups = values
    if (tuple(merit.shape) != (3840, 2, 25) or not torch.equal(groups, groups[:960].repeat(4))
            or not torch.equal(torch.bincount(groups[:960]), torch.full((4,), 240, dtype=torch.long))):
        raise ValueError("Expected four disjoint repeated 240-packet folds")
    y = targets(merit)
    quality = merit[..., 0].unflatten(0, (2, 1920)).amin(0)
    gap = (quality[:, 0]-quality[:, 1])[None].expand(2, -1)
    role = torch.full_like(groups, -1)
    response = torch.full_like(y, float("nan"))
    states = []
    for fold in range(4):
        fit = groups[:1920] != fold
        test = groups == fold
        route_model = d.r.paired_ridge(route.unflatten(0, (2, 1920))[:, fit], gap[:, fit], 4., False)
        score = d.r.estimate([route_model], route[test], False).squeeze(-1)
        role[test] = torch.where(score == 0., tie[test], (score < 0.).long())
        models = []
        for b, x in enumerate((dx, gx)):
            feature = x.unflatten(0, (2, 1920))[:, fit].flatten(1, 2)
            label = y[:, :, b].unflatten(0, (2, 1920))[:, fit].flatten(1, 2).flatten(-2)
            model = d.r.paired_ridge(feature, label, 4., False)
            expectation = d.r.estimate([model], x[test].flatten(0, 1), False)
            response[test, :, b] = expectation.view(-1, 2, 4, 2)
            models.append(model)
        states.append((route_model, models))
    if not torch.isfinite(response).all() or (role < 0).any():
        raise ValueError("Incomplete held-fold predictions")
    return role, response, states


def change(value, ref):
    gain = value & ~ref
    harm = ~value & ref
    by_view = (value.int()-ref.int()).view(4, 960).sum(1)
    return dict(gain=int(gain.sum()), loss=int(harm.sum()), delta=int(gain.sum()-harm.sum()),
                first=int(by_view[:2].sum()), second=int(by_view[2:].sum()))


def signal_counts(hit):
    signs = hit[:, 1:].unflatten(-1, (3, 8))
    out = []
    for arm in range(2):
        pair = signs[:, :, 2*arm:2*arm+2]
        diff = pair[..., 0].int()-pair[..., 1].int()
        base = hit[:, 0]
        rows = []
        for i in range(3):
            informative = diff[:, i] != 0
            common = informative & (diff[:, 0] != 0)
            changes = pair[:, i] != base[:, None]
            rows.append(dict(changed=int(changes.any(1).sum()), decisive=int(informative.sum()),
                             same=int((common & (diff[:, i] == diff[:, 0])).sum()),
                             opposite=int((common & (diff[:, i] != diff[:, 0])).sum()),
                             gained=int((~base & pair[:, i].any(1)).sum()),
                             lost=int((base & ~pair[:, i].all(1)).sum())))
        out.append(rows)
    return out


def summarize(values, role, prediction, side):
    _, _, _, hit, doses, _, fixed, _, groups = values
    slot = torch.arange(len(hit))
    actual = hit[slot, role]
    energy = doses[slot, role]
    predicted = prediction[slot, role]
    eligible = energy.amin(1) > 1e-7
    ref = actual[:, 0]
    native = fixed[:, 0 if side == "wisig" else 1]
    pawr = fixed[:, 2]
    counts = {name: int(x.sum()) for name, x in (("native", native), ("pawr", pawr), ("reference", ref))}
    # OOF assessment uses only the nominal waveforms; wide waves are training probes only.
    nominal = actual[:, 1:9]
    result = dict(counts=counts, selected_anchors=torch.bincount(role, minlength=2).tolist(),
                  active=int(eligible.sum()), dose=energy[eligible].double().mean(0).tolist(),
                  evidence=signal_counts(actual), by_role=[signal_counts(hit[:, j]) for j in range(2)],
                  oracle=dict(single_or_pair=int(torch.cat((nominal, ref[:, None]), 1).any(1).sum()),
                              both=int(nominal[:, 4:].any(1).sum()),
                              choices=int((nominal[:, 4:].any(1) & ~nominal[:, 4:].all(1)).sum())),
                  versions={})
    for m, label in enumerate(VERSIONS):
        merit, sign = predicted[:, :, m].max(-1)
        first = actual[slot, 1+sign[:, 0]]
        second = actual[slot, 3+sign[:, 1]]
        full = actual[slot, 5+2*sign[:, 0]+sign[:, 1]]
        score = merit.amin(-1)
        individual = []
        for arm, selected in enumerate((first, second)):
            informative = nominal[:, 2*arm] != nominal[:, 2*arm+1]
            individual.append(dict(n=int(informative.sum()), right=int((informative & selected).sum()),
                                   positive=int((eligible & (sign[:, arm] == 0)).sum())))
        masks = {}
        for fraction in FRACTIONS:
            chosen = torch.zeros_like(eligible)
            # Ranking is offline at matched coverage, using only the held predictions within each fold.
            for fold in range(4):
                eligible_ids = torch.where((groups == fold) & eligible)[0]
                take = round(fraction*len(eligible_ids)/100)
                chosen[eligible_ids[score[eligible_ids].topk(take).indices]] = True
            masks[str(fraction)] = chosen
        masks["veto"] = eligible & (score > 0)
        rows = {}
        for name, chosen in masks.items():
            value = torch.where(chosen, full, ref)
            solo = [torch.where(chosen, term, ref) for term in (first, second)]
            rows[name] = dict(active=int(chosen.sum()), count=int(value.sum()), native=change(value, native),
                              pawr=change(value, pawr), reference=change(value, ref),
                              natural=[change(value, solo[1]), change(value, solo[0])],
                              exclusive=int((value & ~ref & ~solo[0] & ~solo[1]).sum()),
                              exclusive_lost=int((~value & ref & solo[0] & solo[1]).sum()),
                              folds=[int((value[k].int()-ref[k].int()).sum()) for k in
                                     [groups == f for f in range(4)]])
        result["versions"][label] = dict(arms=individual, rows=rows)
    return result


def run(project, side, out):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    frame = d.old.p.s.parent_models(project, side)
    parent = d.f.load_parent(project, side)
    model = r.frozen(project, side)
    reader = q.dual.identity.reader(project, side)
    control = q.compact.teacher(project, side)
    with torch.no_grad():
        u.smoke(side, stack, gate)
        y = torch.randn(4, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        trial = d.r.grid(y, stack, gate, parent, frame)
        for k in (0, 1):
            fields, features = r.arm_data(trial, k, model)
            if not all(torch.isfinite(x).all() for x in (fields, *features)):
                raise ValueError("Nonfinite no-query probe")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    _, _, bank, rows, _ = h.weak.roles(project, side)
    values = measure(project, side, bank, rows, stack, gate, frame, parent, reader, control, model,
                     48 if side == "wisig" else 20)
    roles, fitted, states = fit_predict(values)
    q.compact.save(out/"oof.pt", dict(side=side, parent=r.PARENT, seed=SEED, states=states,
                                      role=roles, predicted=fitted, folds=values[-1], probes=PROBES,
                                      versions=VERSIONS, hit=values[3], fixed=values[6], energy=values[4]))
    print(TAG+"_PREDICTIONS_FIXED", side, flush=True)
    report = summarize(values, roles, fitted, side)
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, seed=SEED, parent=r.PARENT, primary=PRIMARY, scales=SCALES, physical=960,
        fold_train=720, hold_per_fold=240, rows=len(roles), elapsed_seconds=time.perf_counter()-start,
        peak_bytes=torch.cuda.max_memory_allocated(), report=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("scan",))
    parser.add_argument("side", choices=("wisig", "lora"))
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing source decision diagnostic")
    run(args.project, args.side, out)
    print(TAG+"_U_COMPLETE", args.side, flush=True)
