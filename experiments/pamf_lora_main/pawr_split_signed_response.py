"""Calibrate signed intervention choices on separate source-U decisions, keeping the IQ operators frozen."""
import argparse
from itertools import combinations, product
from pathlib import Path
import time

import torch

from . import pawr_split_orthogonal_shape as h


q, d, u, a = h.q, h.d, h.u, h.a
window, rms, dot = h.window, h.rms, h.dot
SEED = 2026122263
TAG = "PAWR_SIGNED_RESPONSE"
PARENT = "20261213-phase1-pawr-orthogonal-shape-lora-wisig-s2026122253-r01"
COMMIT = "fa77c7e8395ac937077fb4936ed8d8a4e3a83f74"
VARIANTS = ("separate", "interaction", "robust")
PRIMARY = "robust"
PAIRS = tuple(combinations(range(4), 2))
# The reference, each signed intervention separately, then the sixteen joint sign patterns.
SINGLES = tuple(tuple(sign if j == axis else 0 for j in range(4))
                for axis in range(4) for sign in (1, -1))
JOINT = tuple(product((-1, 1), repeat=4))
PROBES = ((0, 0, 0, 0), *SINGLES, *JOINT)
PLANS = tuple(product((-1, 0, 1), repeat=4))


def frozen(project, side):
    root = project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip() != COMMIT:
        raise ValueError("Incorrect shape training code")
    saved = torch.load(root/side/"marginal.pt", weights_only=True, map_location="cpu")
    if (saved["mode"], saved["side"], saved["train"], saved["seed"], saved["steps"]) != (
            "marginal", side, 1800, h.SEED, h.STEPS):
        raise ValueError("Wrong source role, branch variant or domain")
    net = h.Recovery(saved["widths"])
    net.load_state_dict(saved["state"], strict=True)
    return net.eval().requires_grad_(False).cuda()


def arm_data(data, role, net):
    ref = data["pair"][:, role]
    axis = window(data["menu"][:, role, 2]-ref)
    atoms, size, inputs = h.basis(data["t"], ref, axis)
    raw = net(inputs)
    # No common saturation factor here: changing one predictor must not scale the others.
    components = raw[..., None]*atoms*(size*h.RADIUS)[..., None, None]
    parts = torch.stack((components[:, :, 0], components[:, :, 1],
                         components[:, :, 2:7].sum(2), components[:, :, 7:].sum(2)), 1)
    level = rms(ref).clamp_min(1e-7)
    energy = d.magnitude(parts.flatten(-2))/level[:, None]
    step = parts * (.003 / torch.sqrt(energy.square()+.001**2))[..., None, None]
    step = step * data["allow"][:, role, None, None, None]
    x = window(ref)/size[..., None]
    src = window(data["t"][:, 0])/size[..., None]
    evidence = []
    for j, values in enumerate((inputs[0], inputs[0], inputs[1], inputs[2])):
        v = parts[:, j]
        unit = d.norm(v)
        y = rms(v)/size
        features = torch.cat((values, torch.stack((y.clamp_min(1e-7).log(),
            dot(unit, x), dot(unit, 1j*x), dot(unit, src-x), dot(unit, d.norm(axis)),
            dot(unit, h.z.derivative(x)), unit.abs().amax(-1)), -1)), -1)
        evidence.append(torch.cat((features.mean(1), features.std(1), energy[:, j:j+1]*1000.), -1))
    return step, evidence


def gate_targets(merit):
    """Main terms by signed differences. Mixed terms use orthogonal products on all corners."""
    if merit.shape[-1] != len(PROBES):
        raise ValueError("Expected 25 measured sign probes")
    s = merit.new_tensor(JOINT)
    mixed = torch.stack([s[:, i]*s[:, j] for i, j in PAIRS], 1)
    delta = merit-merit[..., :1]
    indiv = delta[..., 1:9].unflatten(-1, (4, 2))
    main = torch.stack(((indiv[..., 0]-indiv[..., 1])*.5, indiv.mean(-1)), -1)
    return main, delta[..., 9:] @ mixed / len(JOINT)


@torch.no_grad()
def measure(project, side, bank, rows, stack, gate, frame, parent, reader, model, batch):
    groups = d.old.p.s.fit_groups(bank, rows)
    good = groups >= 0
    if int(good.sum()) != 960:
        raise ValueError("Expected the 960 source-only decision packets")
    clean = bank["clean"][rows[good.tolist()].tolist()]
    pseudo = torch.full((len(groups),), -1, dtype=torch.long)
    pseudo[good] = torch.cat([reader(t.cuda()).argmax(1).cpu() for t in clean.split(batch)])
    blocks = []
    for draw, source in enumerate((q.prior.prev.source_views, d.f.replicate)):
        for scene, y in enumerate(source(project, side, bank, rows)):
            if not scene:
                continue
            for off in range(0, len(rows), batch):
                fold = groups[off:off+batch]
                select = fold >= 0
                if not select.any():
                    continue
                signal = y[off:off+batch][select].cuda()
                teacher = pseudo[off:off+batch][select].cuda()
                data = d.r.grid(signal, stack, gate, parent, frame)
                both = []
                for role in range(2):
                    step, x = arm_data(data, role, model)
                    ref = data["pair"][:, role]
                    probes = torch.tensor(PROBES, device=ref.device, dtype=ref.dtype)
                    waves = ref[:, None] + probes @ step.flatten(-2)
                    logits = q.study.classified(reader, waves, batch, q.dual.identity.CLASSES_PER_SIDE[side])
                    hit, margin = h.weak.labels(logits, teacher)
                    merit = .12*hit.float()+.88*margin/(2.+margin.abs())
                    # Gate-only supervision. Neither features nor deployed inference use reader outputs.
                    both.append((*x, merit, hit, data["allow"][:, role]))
                blocks.append((*[torch.stack(v, 1).cpu() for v in zip(*both, strict=True)], fold[select]))
            print(TAG+"_PROBES", side, draw, scene, flush=True)
    values = tuple(torch.cat(part) for part in zip(*blocks, strict=True))
    if any(v.shape[0] != 3840 or not torch.isfinite(v).all() for v in values):
        raise ValueError("Incomplete intervention evidence")
    return values


def constructs(features):
    return [*features, *[torch.cat((features[i], features[j]), -1) for i, j in PAIRS]]


def fit(values):
    *features, merit, hit, valid, groups = values
    if (tuple(merit.shape) != (3840, 2, 25) or tuple(hit.shape) != tuple(merit.shape)
            or not torch.equal(groups, groups[:960].repeat(4))
            or not torch.equal(torch.bincount(groups[:960]), torch.full((4,), 240, dtype=torch.long))):
        raise ValueError("Physical draws, gates or folds are not aligned")
    # Fit on both possible reference roles, never on calibration, replay or target packets.
    raw = merit.unflatten(0, (2, 1920))
    delta = raw-raw[..., :1]
    robust = .60*delta + .40*delta.amin(0, keepdim=True)
    a0, b0 = gate_targets(raw)
    a1, b1 = gate_targets(robust)
    labels = [torch.cat((a0[..., i, :], a1[..., i, :]), -1) for i in range(4)]
    labels.extend(torch.stack((b0[..., j], b1[..., j]), -1) for j in range(len(PAIRS)))
    bank = []
    # Keep both orientations of a packet in its fold and pair each draw with the same sector.
    for x, y in zip(constructs(features), labels, strict=True):
        models = []
        for fold in range(4):
            use = groups[:1920] != fold
            paired_x = x.unflatten(0, (2, 1920))[:, use].flatten(1, 2)
            paired_y = y[:, use].flatten(1, 2)
            models.append(d.r.paired_ridge(paired_x, paired_y, 4., False))
        bank.append(models)
    summary = dict(valid=valid.sum(0).tolist(), baseline=hit[..., 0].sum(0).tolist(),
                   opportunities=((~hit[..., :1]) & hit).sum(0).tolist(),
                   risks=(hit[..., :1] & ~hit).sum(0).tolist())
    if not all(torch.isfinite(v).all() for arm in bank for m in arm for v in m):
        raise ValueError("Invalid gate estimates")
    return bank, summary


def materialize(params, device):
    return [[tuple(v.to(device) for v in head) for head in arm] for arm in params]


def estimate(params, features):
    return [d.r.estimate(m, x, False) for m, x in zip(params, constructs(features), strict=True)]


def scores(y, plans, robust=False):
    # Each score has four members trained with different physical folds excluded.
    main = torch.stack([w[:, 2:4] if robust else w[:, :2] for w in y[:4]], 1)
    mixed = torch.stack([w[:, int(robust)] for w in y[4:]], 1)
    linear = torch.cat((plans, plans.square()), 1)
    cross = torch.stack([plans[:, i]*plans[:, j] for i, j in PAIRS], 1)
    simple = linear @ torch.cat((main[:, :, 0], main[:, :, 1]), 1)
    return simple, simple+.50*(cross @ mixed)


def coefficients(y, drop=None):
    plans = y[0].new_tensor(PLANS)
    if drop is not None:
        plans = plans[plans[:, drop] == 0]
    simple, mixed = scores(y, plans)
    _, robust = scores(y, plans, True)
    predictions = torch.stack((simple.mean(-1), mixed.mean(-1),
                               robust.mean(-1)-.35*robust.std(-1, unbiased=False)), 1)
    # Soft posterior over signed choices, with an absolute floor for near-zero merit.
    temperature = .55*predictions.std(-1, keepdim=True, unbiased=False) + 2.5e-5
    return (predictions/temperature).softmax(-1) @ plans


def role_steps(data, role, model, params):
    fields, features = arm_data(data, role, model)
    y = estimate(params, features)
    coefs = coefficients(y)
    parts = fields[:, None]*coefs[..., None, None]
    independent = []
    for branch in (2, 3):
        # Restrict the admissible sign set before computing its new temperature and posterior.
        # All mixed terms involving the removed arm then have exactly zero contribution.
        k = coefficients(y, drop=branch)
        independent.append((fields[:, None]*k[..., None, None]).sum(2))
    return parts.transpose(2, 3), torch.stack(independent, 2)


def predict(data, choice, models):
    model, gates = models
    left = role_steps(data, 0, model, gates)
    right = role_steps(data, 1, model, gates)
    parts, rem = [d.select_role((u0, u1), choice) for u0, u1 in zip(left, right, strict=True)]
    pair = data["pair"]
    z = u.at(pair, choice)
    axis = window(u.at(data["menu"][:, :, 2], choice)-z)
    result = []
    for j in range(len(VARIANTS)):
        # Without G (3) on the D endpoint and without D (2) on the G endpoint.
        endpoints = pair+torch.stack((left[1][:, j, 1], right[1][:, j, 0]), 1).flatten(-2)
        result.append(h.readouts(parts[:, j], rem[:, j], z, axis, endpoints))
    return tuple(torch.stack(v, 1) for v in zip(*result, strict=True))


def run(project, side, out):
    start = time.perf_counter()
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 20
    with torch.no_grad():
        torch.manual_seed(SEED)
        u.smoke(side, stack, gate)
        model = frozen(project, side)
        frame = d.old.p.s.parent_models(project, side)
        parent = d.f.load_parent(project, side)
        reader = q.dual.identity.reader(project, side)
        y = torch.randn(4, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        data = d.r.grid(y, stack, gate, parent, frame)
        for role in range(2):
            fields, x = arm_data(data, role, model)
            if not all(torch.isfinite(v).all() for v in (*x, fields)):
                raise ValueError("Invalid frozen field")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    _, _, bank, ids, _ = h.weak.roles(project, side)
    values = measure(project, side, bank, ids, stack, gate, frame, parent, reader, model, batch)
    params, training = fit(values)
    q.compact.save(out/"decisions.pt", dict(side=side, parent=PARENT, seed=SEED, fit=960,
                                           params=params, variants=VARIANTS))
    del values
    learned = materialize(params, "cuda")
    count = sum(m[2].numel()+m[3].numel() for arm in params for m in arm)
    elapsed = time.perf_counter()-start
    print(TAG+"_FROZEN", side, elapsed, count, flush=True)
    panels = h.evaluate(project, side, out, stack, gate, frame, batch, (model, learned),
                        predictor=predict, order=VARIANTS, start_draw=9, tag=TAG)
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, parent=PARENT, train=960, steps=0, seed=SEED, primary=PRIMARY,
        methods=VARIANTS, training=training, params=count, archive_seed=a.SEED, additional_draws=[9, 10, 11],
        hold=[450]*len(panels), panels=panels, training_seconds=elapsed, elapsed_seconds=time.perf_counter()-start,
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
