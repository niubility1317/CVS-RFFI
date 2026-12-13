"""Learn the useful dose of two paired waveform directions inside each same-domain arm."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_coded_segments as c


p, d, h, q, u = c.p, c.d, c.h, c.q, c.u
SEED = 2026122323
PARENT = c.PARENT
TAG = "PAWR_PRIVATE_DIRECTIONS"
VARIANTS = ("single", "expanded", "marginal")
PRIMARY = "marginal"
DOSES = (.003, .006, .012)


def frozen(project, side):
    local = c.frozen(project, side)
    state = torch.load(project/"runs"/PARENT/side/"decorrelated.pt", weights_only=True, map_location="cpu")
    if (state["mode"], state["side"], state["seed"], state["steps"], state["train"]) != (
            "decorrelated", side, p.SEED, p.STEPS, 1800):
        raise ValueError("Unexpected source or V11 waveform checkpoint")
    base = c.r.Recovery()
    base.load_state_dict(state["state"], strict=True)
    return base.eval().requires_grad_(False).cuda(), local


def separate(first, second):
    """Remove the real projection along this arm's own first update, per window."""
    a, b = h.window(first), h.window(second)
    energy = a.abs().square().mean(-1, True)
    residual = b-a*(a.conj()*b).real.mean(-1, True)/energy.clamp_min(1.e-18)
    raw = torch.stack((a, residual), 2)
    # When the new coordinate vanishes there is only one identifiable action.
    power = raw.abs().square().mean(-1, True)
    good = power[..., 1, :, :].sum(-2).squeeze(-1) > 1.e-6*b.abs().square().mean(-1).sum(-1)
    unit = raw/power.clamp_min(1.e-22).sqrt()
    return unit, good


def arm_data(data, role, models):
    state, ref = data["t"], data["pair"][:, role]
    a, b = (p.estimate(net, state, ref)[:, 1:] for net in models)
    unit, available = separate(a, b)
    level = c.r.rms(h.window(ref))[:, None, None]
    waves = unit*level*data["allow"][:, role, None, None, None, None]
    x, z = c.sections(state[:, 0]), c.sections(ref)
    features = []
    for j in (0, 1):
        mid, end = (c.sections(state[:, k]) for k in (2*j+1, 2*j+2))
        fields = []
        for axis in (0, 1):
            direction = c.sections(waves[:, j, axis].flatten(-2))
            info = c.cues(x, z, mid, end, direction)
            fields.append(torch.cat((info.mean(1), info.std(1)), -1))
        features.append(torch.stack(fields, 1))
    return waves, torch.stack(features, 1), available


def probes(ref, waves):
    # One reference then [branch, axis, sign (+ then -), dose] in that order.
    positive = ref.real.new_tensor(DOSES)
    levels = torch.stack((positive, -positive)).flatten()
    controls = (waves.flatten(-2).unsqueeze(-2)*levels[:, None]).flatten(1, 3)
    return torch.cat((ref[:, None], ref[:, None]+controls), 1)


def targets(hit, margin):
    utility = .88*margin/(2.+margin.abs())+.12*hit.float()
    return (utility[..., 1:]-utility[..., :1]).unflatten(-1, (2, 2, 2, 3))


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
                    arms, features, _ = arm_data(data, k, net)
                    wave = probes(data["pair"][:, k], arms)
                    logits = q.study.classified(reader, wave, batch, classes)
                    hit, margin = h.weak.labels(logits, pseudo)
                    sides.append((features, targets(hit, margin), hit, data["allow"][:, k]))
                samples.append((*[torch.stack(t, 1).cpu() for t in zip(*sides, strict=True)], group[keep]))
            print(TAG+"_PROBES", side, draw, env, flush=True)
    values = tuple(torch.cat(k) for k in zip(*samples, strict=True))
    if any(len(z) != 3840 or not torch.isfinite(z).all() for z in values):
        raise ValueError("Missing or invalid directional responses")
    return values


def fit(values):
    features, awards, hit, valid, folds = values
    if (tuple(awards.shape) != (3840, 2, 2, 2, 2, 3) or hit.shape != (3840, 2, 25)
            or features.shape[:4] != (3840, 2, 2, 2) or valid.shape != (3840, 2)
            or not torch.equal(folds[:960].repeat(4), folds)
            or not torch.equal(torch.bincount(folds[:960]), torch.full((4,), 240, dtype=torch.long))):
        raise ValueError("Wrong paired physical folds or probe order")
    params = []
    held = torch.full_like(awards, float("nan"))
    for role in (0, 1):
        bank = []
        for j in (0, 1):
            for axis in (0, 1):
                x = features[:, role, j, axis]
                y = awards[:, role, j, axis].flatten(1)
                members = []
                for fold in range(4):
                    use = (folds[:1920] != fold) & valid[:, role].reshape(2, 1920).all(0)
                    model = d.r.paired_ridge(x.unflatten(0, (2, 1920))[:, use],
                                             y.unflatten(0, (2, 1920))[:, use], 2., False)
                    members.append(model)
                    mask = folds == fold
                    held[mask, role, j, axis] = d.r.estimate([model], x[mask], False).reshape(-1, 2, 3)
                bank.append(members)
        params.append(bank)
    if not torch.isfinite(held).all():
        raise ValueError("Nonfinite cross-fitted decision scores")
    flags = hit[..., 1:].unflatten(-1, (2, 2, 2, 3))
    different = flags[..., 0, :] != flags[..., 1, :]
    positive = held[..., 0, :] >= held[..., 1, :]
    correct = torch.where(positive, flags[..., 0, :], flags[..., 1, :])
    stats = dict(informative=different.sum(0).tolist(), right=(different & correct).sum(0).tolist(),
                 possible=((~hit[..., 0, None, None]) & flags.flatten(-2).any(-1)).sum(0).tolist(),
                 damage=(hit[..., 0, None, None] & ~flags.flatten(-2).all(-1)).sum(0).tolist())
    return params, stats


def actions(prediction, usable):
    # B x branch x axis x sign x dose x leave-fold-out estimator.
    # Rank by average benefit per unit over the measured scale range.
    normalized = prediction/prediction.new_tensor([1., 2., 4.])[:, None]
    scores = normalized.mean((-2, -1)).flatten(2, 3)
    scores[..., 2:] = scores[..., 2:].masked_fill(~usable[..., None], -torch.inf)
    single = scores[..., :2].argmax(-1)
    expanded = scores.argmax(-1)
    chosen = torch.stack((single, expanded, expanded), 1)
    curves = prediction.flatten(2, 3).gather(2, expanded[:, :, None, None, None].expand(-1, -1, 1, 3, 4))
    return chosen, curves.squeeze(2)


def select_dose(curves):
    """Promote doses sequentially from 0.3% only if the predicted marginal effect is positive."""
    delta = curves[..., 1:, :]-curves[..., :-1, :]
    safe = delta.mean(-1) > .5*delta.std(-1, unbiased=False)
    return curves.new_tensor(DOSES)[safe.long().cumprod(-1).sum(-1)]


def role_updates(data, role, nets, params):
    fields, x, available = arm_data(data, role, nets)
    responses = torch.stack([d.r.estimate(members, x[:, k//2, k%2], False)
                             for k, members in enumerate(params[role])], 1)
    pick, curves = actions(responses.reshape(len(fields), 2, 2, 2, 3, 4), available)
    row = torch.arange(len(fields), device=x.device)
    selected = torch.stack([fields[row[:, None], j, pick[..., j]//2] for j in (0, 1)], 2)
    selected = selected*(1-2*(pick % 2))[..., None, None]
    scale = fields.real.new_full((len(fields), 3), DOSES[0])
    scale[:, 2] = select_dose(curves.mean(1))
    solo_scale = scale[:, :, None].expand(-1, -1, 2).clone()
    solo_scale[:, 2] = select_dose(curves)
    joint = selected.sum(2)
    target = scale[..., None, None]*c.r.rms(h.window(data["pair"][:, role]))[:, None]
    ratio = target/c.r.rms(joint)
    kept = selected*ratio[:, :, None]
    parts = torch.cat((torch.zeros_like(kept), kept), 2).transpose(2, 3)
    rem = (selected*solo_scale[..., None, None]).flip(2)
    return parts, rem, pick, scale


def predict(data, choice, models, recorder=None):
    both = [role_updates(data, k, *models) for k in (0, 1)]
    parts, rem, picks, scale = [d.select_role(tuple(v), choice) for v in zip(*both, strict=True)]
    pair = data["pair"]
    ref = u.at(pair, choice)
    axis = h.window(u.at(data["menu"][:, :, 2], choice)-ref)
    active = u.at(data["allow"], choice)
    expected = scale[..., None]*c.r.rms(h.window(ref))[:, None, :, 0]*active[:, None, None]
    error = (h.rms(parts.sum(3))-expected).abs().amax(-1)
    if error.amax() > 1.e-6:
        raise ValueError("Window energy mismatch")
    result, diagnostic = [], []
    for j in range(3):
        endpoints = pair+torch.stack((both[0][1][:, j, 1], both[1][1][:, j, 0]), 1).flatten(-2)
        result.append(h.readouts(parts[:, j], rem[:, j], ref, axis, endpoints))
        diagnostic.append(p.evidence(parts[:, j], ref))
    if recorder is not None:
        recorder.append(tuple(z.cpu() for z in (picks, scale, error, active, torch.stack(diagnostic, 1))))
    return tuple(torch.stack(v, 1) for v in zip(*result, strict=True))


def audit(records):
    picks, doses, error, allow, evidence = [torch.cat(v).unflatten(0, (13, 450)) for v in zip(*records, strict=True)]
    if not torch.isfinite(evidence).all() or not torch.equal(picks[:, :, 1], picks[:, :, 2]):
        raise ValueError("Changed selected direction or missing evidence")
    output = {}
    for scope, region in (("clean", slice(1)), ("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        output[scope] = {}
        for j, name in enumerate(VARIANTS):
            ok = allow[region]
            x = evidence[region, :, j][ok]
            count = (x[:, 1:3] > 1.e-6).all(1)
            labels = picks[region, :, j][ok]
            grid = doses[region, :, j][ok]
            output[scope][name] = dict(active=int(ok.sum()), comparable=int(count.sum()),
                choices=[torch.bincount(labels[:, a], minlength=4).tolist() for a in range(2)],
                doses=[int((grid == v).sum()) for v in DOSES],
                opposed=int((count & (x[:, 0] < -.5)).sum()), aligned=int((count & (x[:, 0] > .9)).sum()),
                dose_error=float(error[region, :, j].amax()))
    return output


def run(project, side, out):
    begin = time.perf_counter()
    torch.manual_seed(SEED)
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 16
    with torch.no_grad():
        u.smoke(side, stack, gate)
        net = frozen(project, side)
        frame = d.old.p.s.parent_models(project, side)
        parent = d.f.load_parent(project, side)
        reader = q.dual.identity.reader(project, side)
        y = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        data = d.r.grid(y, stack, gate, parent, frame)
        for role in (0, 1):
            parts, x, _ = arm_data(data, role, net)
            y_test = probes(data["pair"][:, role], parts)
            if not all(torch.isfinite(v).all() for v in (parts, x, y_test, reader(y_test[:, 0].contiguous()))):
                raise ValueError("No-query coded observations failed")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    _, _, bank, rows, _ = h.weak.roles(project, side)
    values = measure(project, side, bank, rows, stack, gate, frame, parent, reader, net, batch)
    flags = values[2]
    possible = ~flags[..., :1] & flags[..., 1:].unflatten(-1, (2, 12)).any(-1)
    print(TAG+"_TRAINING_OPPORTUNITIES", side, possible.sum(0).tolist(), flush=True)
    if not possible.any(0).any(0).all():
        raise ValueError("An entire branch has no signed training opportunity")
    params, training = fit(values)
    q.compact.save(out/"decisions.pt", dict(side=side, parent=PARENT, seed=SEED, fit=960,
                                           params=params, variants=VARIANTS))
    count = sum(head[2].numel()+head[3].numel() for arm in params for group in arm for head in group)
    elapsed = time.perf_counter()-begin
    print(TAG+"_FROZEN", side, elapsed, count, flush=True)
    learned = [c.deploy([bank], "cuda")[0] for bank in params]
    records = []
    def record(data, choice, models):
        return predict(data, choice, models, records)
    panels = h.evaluate(project, side, out, stack, gate, frame, batch, (net, learned),
                        predictor=record, order=VARIANTS, start_draw=18, tag=TAG, group_limit=1)
    if len(panels) != 1 or panels[0]["results"]["redraw"]["rows"] != 2700:
        raise ValueError("Missing matched group")
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, parent=PARENT, seed=SEED, train=960, steps=0, methods=VARIANTS, primary=PRIMARY,
        training=training, params=count, archive_seed=h.a.SEED, additional_draws=[18, 19, 20],
        hold=[450], panels=panels, doses=DOSES, direction=audit(records),
        training_seconds=elapsed, elapsed_seconds=time.perf_counter()-begin,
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
