"""Learn local signs from complementary coded tests at frozen single-domain endpoints."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_packet_projection as p

h, r, q, u = p.h, p.r, p.q, p.u
d = h.d
SEED = 2026122303
PARENT = "20261213-phase1-pawr-packet-projection-lora-wisig-s2026122293-r01"
COMMIT = "519e826776500d207df8d7c7f6ba044a16be8144"
TAG = "PAWR_CODED_SEGMENTS"
VARIANTS = ("pooled", "section", "context")
PRIMARY = "section"
DOSE = .003
AMPLIFY = 8.
SECTIONS = 8


def frozen(project, side):
    root = project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip() != COMMIT:
        raise ValueError("Wrong projected waveform parent")
    state = torch.load(root/side/"local.pt", map_location="cpu", weights_only=True)
    if (state["side"], state["mode"], state["seed"], state["steps"], state["train"]) != (
            side, p.PRIMARY, p.SEED, p.STEPS, 1800):
        raise ValueError("Incorrect endpoint, training roles or frozen waveform")
    net = r.Recovery()
    net.load_state_dict(state["state"], strict=True)
    return net.eval().requires_grad_(False).cuda()


def walsh(x):
    basis = x.real.new_ones((1, 1))
    for _ in range(3):
        upper = torch.cat((basis, basis), 1)
        lower = torch.cat((basis, -basis), 1)
        basis = torch.cat((upper, lower), 0)
    return basis


def sections(x):
    return x.unflatten(-1, (SECTIONS, -1))


def coherence(z):
    votes = []
    for offset in (0, 1):
        t = z[..., offset::2]
        unit = t/r.rms(t)
        votes.append((unit@unit.mH)/unit.shape[-1])
    a = (votes[0]*votes[1].conj()).real.clamp(0., 1.)
    k = torch.arange(SECTIONS, device=z.device)
    permitted = (k[:, None]-k[None]).abs() > 1
    match = a*permitted
    weights = match.pow(3)
    return weights/weights.sum(-1, True).clamp_min(1.e-7)*match.amax(-1, True)


def cues(x, z, mid, end, update):
    # Identical relative coordinates on both native lengths. No dataset ID or other arm's stages.
    def amp(v):
        return h.rms(v).clamp_min(1.e-7)
    def edge(v):
        side = v.shape[-1]//32
        rim = torch.cat((v[..., :side], v[..., -side:]), -1)
        return (amp(rim)/amp(v)).log()
    loc = torch.linspace(-1, 1, SECTIONS, device=z.device).expand(len(z), -1)
    terms = [h.s.relative(left, right) for left, right in (
        (x, z), (z, z), (end, mid), (mid, z), (end, z), (update, z), (update, x-z),
        (update, end-mid), (x, x), (update, update))]
    terms.append(torch.stack((edge(z), edge(update), edge(x), edge(end-mid),
        (amp(z)/amp(z.flatten(1))[:, None]).log(), z.abs().amax(-1)/amp(z),
        update.abs().amax(-1)/amp(update), loc, loc.square()), -1))
    return torch.cat(terms, -1)


def arm_data(data, role, model):
    state = data["t"]
    ref = data["pair"][:, role]
    raw = p.estimate(model, state, ref)[:, 1:]
    z = sections(ref)
    x = sections(state[:, 0])
    context = coherence(z)
    features = []
    for j in range(2):
        v = cues(x, z, sections(state[:, 2*j+1]), sections(state[:, 2*j+2]), sections(raw[:, j]))
        features.append(torch.cat((v, context @ v), -1))
    # Keep exactly the same window support and energy across versions.
    source = h.window(raw)
    level = DOSE*r.rms(h.window(ref))
    fields = source/r.rms(source)*level[:, None]
    fields = fields*data["allow"][:, role, None, None, None]
    return fields, torch.stack(features, 1)


def probes(ref, fields):
    """One unmodified reference and 8 paired opposite perturbations per arm."""
    codes = walsh(ref)
    masks = torch.cat((codes, -codes), 0)
    packets = sections(fields.flatten(-2))
    updates = (packets[:, :, None]*masks[None, None, :, :, None]).flatten(-2).flatten(1, 2)
    return torch.cat((ref[:, None], ref[:, None]+AMPLIFY*updates), 1)


def decode(utility):
    """Exact main contrast for a linear response, an odd signed contrast in general."""
    if utility.shape[-1] != 33:
        raise ValueError("All complementary tests are required")
    y = utility[..., 1:].unflatten(-1, (2, 2, SECTIONS))
    return ((y[..., 0, :]-y[..., 1, :]) @ walsh(utility))/(2*SECTIONS)


def targets(hit, margin):
    capped = margin/(2.+margin.abs())
    standard = .88*capped+.12*hit.float()
    saved = hit & ~hit[..., :1]
    hurt = ~hit & hit[..., :1]
    novel = .80*capped+.20*(saved.float()-1.4*hurt.float())
    return torch.stack((decode(standard), decode(novel)), -1)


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
                    arms, features = arm_data(data, k, net)
                    wave = probes(data["pair"][:, k], arms)
                    logits = q.study.classified(reader, wave, batch, classes)
                    hit, margin = h.weak.labels(logits, pseudo)
                    sides.append((features, targets(hit, margin), hit, data["allow"][:, k]))
                samples.append((*[torch.stack(t, 1).cpu() for t in zip(*sides, strict=True)], group[keep]))
            print(TAG+"_PROBES", side, draw, env, flush=True)
    values = tuple(torch.cat(k) for k in zip(*samples, strict=True))
    if any(len(z) != 3840 or not torch.isfinite(z).all() for z in values):
        raise ValueError("Missing or invalid coded responses")
    return values


def fit(values):
    features, awards, hit, valid, groups = values
    if (features.shape[:4] != (3840, 2, 2, SECTIONS) or tuple(awards.shape) != (3840, 2, 2, 8, 2)
            or hit.shape != (3840, 2, 33) or valid.shape != (3840, 2)
            or not torch.equal(groups, groups[:960].repeat(4))
            or not torch.equal(torch.bincount(groups[:960]), torch.full((4,), 240, dtype=torch.long))):
        raise ValueError("Coded effect and packet folds are not aligned")
    stats = dict(valid=valid.sum(0).tolist(), baseline=hit[..., 0].sum(0).tolist(), arms=[])
    params = []
    for j in (0, 1):
        x = features[:, :, j].unflatten(0, (2, 1920))
        y = awards[:, :, j].unflatten(0, (2, 1920))
        arms, validation = [], []
        for k, width in enumerate((x.shape[-1]//2, x.shape[-1])):
            members = []
            prediction = torch.full_like(awards[:, :, j, :, 0], float("nan"))
            for fold in range(4):
                mask = groups[:1920] != fold
                use = mask[:, None] & valid.unflatten(0, (2, 1920)).all(0)
                xx = x[..., :width][:, use].flatten(1, 2)
                yy = y[..., k:k+1][:, use].flatten(1, 2)
                head = d.r.paired_ridge(xx, yy, 2., False)
                members.append(head)
                test = groups == fold
                prediction[test] = d.r.estimate([head], features[test, :, j, :, :width], False)[..., 0, 0]
            if not torch.isfinite(prediction).all():
                raise ValueError("Incomplete held-fold scores")
            arms.append(members)
            validation.append(prediction)
        params.append(arms)
        positive, negative = hit[..., 1:].unflatten(-1, (2, 2, 8))[:, :, j].unbind(2)
        informative = (positive != negative) & valid[..., None]
        scores = []
        for estimate in validation:
            contrast = estimate @ walsh(estimate).T
            selected = torch.where(contrast >= 0, positive, negative)
            scores.append(((selected & informative).sum((0, 2))).tolist())
        outcomes = hit[..., 1+16*j:17+16*j]
        ref = hit[..., 0]
        stats["arms"].append(dict(informative=informative.sum((0, 2)).tolist(), right=scores,
            gained=(~ref & outcomes.any(-1)).sum(0).tolist(), lost=(ref & ~outcomes.all(-1)).sum(0).tolist()))
    return params, stats


def deploy(params, device):
    return [[[tuple(w.to(device) for w in model) for model in members] for members in arm] for arm in params]


def signs(params, features):
    decisions = []
    for j, models in enumerate(params):
        x = features[:, j]
        short = d.r.estimate(models[0], x[..., :x.shape[-1]//2], False).mean(-1).squeeze(-1)
        long = d.r.estimate(models[1], x, False).mean(-1).squeeze(-1)
        scores = torch.stack((short.mean(-1, True).expand_as(short), short, long), 1)
        decisions.append(torch.where(scores >= 0., 1., -1.))
    return torch.stack(decisions, 2)


def role_updates(data, role, net, params):
    ref = data["pair"][:, role]
    fields, inputs = arm_data(data, role, net)
    chosen = signs(params, inputs)
    repeat = fields.shape[-2]//SECTIONS
    orientation = chosen.repeat_interleave(repeat, -1)
    signed = fields[:, None]*orientation[..., None]
    joint = signed.sum(2)
    norm = DOSE*r.rms(h.window(ref))[:, None]
    factor = norm/r.rms(joint)
    kept = signed*factor[:, :, None]
    # No common edit in this experiment. Whole-endpoint and isolated predictions
    # are rebuilt at the same window dose after removal of the other term.
    zeros = torch.zeros_like(kept)
    parts = torch.cat((zeros, kept), 2).transpose(2, 3)
    return parts, signed.flip(2), chosen


def predict(data, choice, models, recorder=None):
    net, params = models
    left = role_updates(data, 0, net, params)
    right = role_updates(data, 1, net, params)
    parts, rem, decisions = [d.select_role((a, b), choice) for a, b in zip(left, right, strict=True)]
    pair = data["pair"]
    ref = u.at(pair, choice)
    axis = h.window(u.at(data["menu"][:, :, 2], choice)-ref)
    on = u.at(data["allow"], choice)
    target = DOSE*r.rms(h.window(ref))[:, None, :, 0]*on[:, None, None]
    actual = h.rms(parts.sum(3))
    mismatch = (actual-target).abs().amax(-1)
    if mismatch.amax() > 1.e-6:
        raise ValueError("Cannot compare local signs at the same RMS")
    result, diagnostics = [], []
    for j in range(len(VARIANTS)):
        endpoints = pair+torch.stack((left[1][:, j, 1], right[1][:, j, 0]), 1).flatten(-2)
        result.append(h.readouts(parts[:, j], rem[:, j], ref, axis, endpoints))
        diagnostics.append(p.evidence(parts[:, j], ref))
    if recorder is not None:
        recorder.append((torch.stack(diagnostics, 1).cpu(), decisions.cpu(), mismatch.cpu()))
    return tuple(torch.stack(v, 1) for v in zip(*result, strict=True))


def audit(records):
    direction, choices, mismatch = [torch.cat(v).unflatten(0, (13, 450)) for v in zip(*records, strict=True)]
    if not torch.isfinite(direction).all():
        raise ValueError("Missing signed dose evidence")
    results = {}
    for key, region in (("clean", slice(1)), ("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        results[key] = {}
        for j, name in enumerate(VARIANTS):
            x = direction[region, :, j].flatten(0, 1)
            z = choices[region, :, j].flatten(0, 1)
            active = (x[:, 1:3] > 1e-6).all(1)
            mix = (z != z[..., :1]).any(-1)
            results[key][name] = dict(active=int(active.sum()), mixed=mix[active].sum(0).tolist(),
                negative=(z[active] < 0).sum((0, 2)).tolist(),
                opposed=int((active & (x[:, 0] < -.5)).sum()),
                aligned=int((active & (x[:, 0] > .9)).sum()),
                dose_error=float(mismatch[region, :, j].amax()))
    return results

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
            parts, x = arm_data(data, role, net)
            y_test = probes(data["pair"][:, role], parts)
            if not all(torch.isfinite(v).all() for v in (parts, x, y_test, reader(y_test[:, 0].contiguous()))):
                raise ValueError("No-query coded observations failed")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    _, _, bank, rows, _ = h.weak.roles(project, side)
    values = measure(project, side, bank, rows, stack, gate, frame, parent, reader, net, batch)
    flags = values[2]
    possible = ~flags[..., :1] & flags[..., 1:].unflatten(-1, (2, 16)).any(-1)
    print(TAG+"_TRAINING_OPPORTUNITIES", side, possible.sum(0).tolist(), flush=True)
    if not possible.any(0).any(0).all():
        raise ValueError("An entire branch has no signed training opportunity")
    params, training = fit(values)
    q.compact.save(out/"decisions.pt", dict(side=side, parent=PARENT, seed=SEED, fit=960,
                                           params=params, variants=VARIANTS))
    count = sum(head[2].numel()+head[3].numel() for arm in params for group in arm for head in group)
    elapsed = time.perf_counter()-begin
    print(TAG+"_FROZEN", side, elapsed, count, flush=True)
    learned = deploy(params, "cuda")
    records = []
    def record(data, choice, models):
        return predict(data, choice, models, records)
    panels = h.evaluate(project, side, out, stack, gate, frame, batch, (net, learned),
                        predictor=record, order=VARIANTS, start_draw=15, tag=TAG, group_limit=1)
    if len(panels) != 1 or panels[0]["results"]["redraw"]["rows"] != 2700:
        raise ValueError("Missing matched group")
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, parent=PARENT, seed=SEED, train=960, steps=0, methods=VARIANTS, primary=PRIMARY,
        training=training, params=count, archive_seed=h.a.SEED, additional_draws=[15, 16, 17],
        hold=[450], panels=panels, measured_dose=DOSE*AMPLIFY, dose=DOSE, direction=audit(records),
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
