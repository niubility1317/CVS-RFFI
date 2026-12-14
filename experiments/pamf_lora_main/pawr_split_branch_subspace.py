"""Learn branch-specific waveform filters, then independently learn their signed mixing gates."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_carrier_frames as base
from .pawr_split_adapter_swap import classify_matches, contrast


b, v, p, h, q, u, d, r = base.b, base.v, base.p, base.h, base.q, base.u, base.d, base.r
PARENT = b.PARENT
SEED, STEPS = 2026122413, 2600
TAG = "PAWR_BRANCH_SUBSPACE"
MODES = ("response", "detail")
VARIANTS = (*MODES, "projection", "extended")
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "endpoint_d", "endpoint_g")
DOSE, PROBE = .003, .006


class Equalizer(nn.Module):
    """Local complex FIR conditioned on the DURA stages and current packet."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(10, 32, 5, padding=2), nn.SiLU(),
                                  nn.Conv1d(32, 32, 5, padding=8, dilation=4), nn.SiLU(),
                                  nn.Conv1d(32, 32, 5, padding=32, dilation=16), nn.SiLU())
        self.read = nn.Conv1d(64, 18, 1)

    def forward(self, inputs, ref):
        x = torch.cat((inputs, ref[:, None], ref[:, None]-inputs[:, 2:3]), 1)
        z = x*(ref.conj()/(ref.abs()+.04))[:, None]
        a = self.body(torch.cat((z.real.asinh(), z.imag.asinh()), 1))
        taps = self.read(torch.cat((a, a.mean(-1, True).expand_as(a)), 1))
        re, im = taps.transpose(1, 2).chunk(2, -1)
        block = F.pad(ref[:, None], (4, 4), mode="reflect")[:, 0].unfold(-1, 9, 1)
        return (.05*torch.complex(re, im)*block).sum(-1)


class Envelope(nn.Module):
    """Real spectral shape in overlapped frames, conditioned only on the gain path."""
    def __init__(self):
        super().__init__()
        self.head = base.Field()

    def forward(self, inputs, ref):
        size = min(256, ref.shape[-1]//4)
        half = size//2
        win = torch.sin((torch.arange(size, device=ref.device)+.5)*torch.pi/size)
        values = torch.cat((inputs, ref[:, None]), 1)
        frame = F.pad(values, (half, half), mode="reflect").unfold(-1, size, half)
        spec = torch.fft.fft(frame*win, norm="ortho")
        key = spec[:, 3]
        # Average distant evidence across the entire packet; local bins still retain their own phase.
        mask = self.head(spec[:, :3], key, None)
        mask = .75*mask+.25*mask.mean(1, True)
        steps = torch.fft.ifft(key*mask.tanh(), norm="ortho")*win
        return (steps[:, 1:, :half]+steps[:, :-1, half:]).flatten(1)


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.equalizer = Equalizer()
        self.envelope = Envelope()

    def forward(self, states, ref):
        scale = r.rms(ref)
        z, t = ref/scale, states/scale[:, None]
        a = self.equalizer(t[:, :3], z)
        g = self.envelope(t[:, [0, 3, 4]], z)
        return p.projector(torch.stack((a, g), 1)*scale[:, None], ref)


def objective(pred, ref, error, mode):
    if mode not in MODES:
        raise ValueError("Unknown filter objective")
    level = r.rms(h.window(ref))+.05*r.rms(ref)[:, None]
    target = h.window(error)/level
    steps = h.window(pred)/level[:, None]
    if mode == "detail":
        # Paired phase registration and spectral whitening are loss coordinates only.
        key = torch.fft.fft(h.window(ref)/level, norm="ortho")
        w = (.04+key.abs().square()).rsqrt()
        w = w/r.rms(w)
        steps = torch.fft.fft(steps, norm="ortho")*w[:, None]
        target = torch.fft.fft(target, norm="ortho")*w
    joint = steps.sum(1, keepdim=True)
    outputs = torch.cat((steps, joint), 1)
    before = target.abs().square().mean(-1)
    costs = (outputs-target[:, None]).abs().square().mean(-1)/(.01+before[:, None])
    # Both arms must support a standalone estimate. Do not improve by degrading the better solo.
    regret = F.relu(costs[:, 2]-costs[:, :2].detach().amin(1))
    return costs[:, 2].mean()+.5*costs[:, :2].mean()+.5*regret.mean()


def fit(values, mode, count):
    torch.manual_seed(SEED)
    net = Pair().cuda()
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=2.e-5)
    history = []
    for step in range(1, STEPS+1):
        x, ref, terms = p.sample(values, rng, count)
        if mode == "detail":
            target = p.targets(terms, ref, "local")
        else:
            target = p.targets(terms, ref, "tangent")
        ref = ref.flatten(0, 2)
        pred = net(x.flatten(0, 2), ref)
        loss = objective(pred, ref, target.sum(-2).flatten(0, 2), mode)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step in (1, 650, 1300, 1950, STEPS):
            history.append((step, float(loss.detach())))
            print(TAG+"_FIT", mode, *history[-1], flush=True)
    return net.eval().requires_grad_(False), history


def normalized(x):
    return x/r.rms(x)


def arm_bank(data, role, parent, nets):
    ref, t = data["pair"][:, role], data["t"]
    old, single, _, _ = v.role_updates(data, role, *parent)
    original = old[:, 1].sum(2).flatten(-2)
    # B, branch, candidate, window, sample. No teacher signal during recovery.
    fields = [h.window(net(t, ref)) for net in nets]
    fields.append(single[:, 1].flip(1))
    raw = torch.stack(fields, 2)
    axes = normalized(raw)
    cues = []
    section = v.c.sections
    z, signal = section(ref), section(t[:, 0])
    for j in (0, 1):
        feats = []
        mid, end = (section(t[:, k]) for k in (1+2*j, 2+2*j))
        for k in range(3):
            field = v.c.cues(signal, z, mid, end, section(axes[:, j, k].flatten(-2)))
            feats.extend((field.mean(1), field.std(1)))
        cues.append(torch.cat(feats, -1))
    return axes, torch.stack(cues, 1), original


def probe_waves(ref, axes):
    step = PROBE*r.rms(h.window(ref))[:, None, None]*axes
    change = step.flatten(-2).flatten(1, 2)
    return torch.cat((ref[:, None], ref[:, None]+change, ref[:, None]-change), 1)


def slope(logits, pseudo):
    hit, margin = h.weak.labels(logits, pseudo)
    merit = .88*margin/(2.+margin.abs())+.12*hit.float()
    plus, minus = merit[:, 1:].chunk(2, 1)
    return ((plus-minus)*.5).unflatten(-1, (2, 3)), hit


@torch.no_grad()
def measure(project, side, bank, rows, stack, gate, prior, frame, parent, nets, reader, batch):
    folds = d.old.p.s.fit_groups(bank, rows)
    valid = folds >= 0
    if int(valid.sum()) != 960:
        raise ValueError("Decision role mismatch")
    truth = torch.full_like(folds, -1, dtype=torch.long)
    clean = bank["clean"][rows[valid.tolist()].tolist()]
    truth[valid] = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
    records = []
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    for draw, source in enumerate((q.prior.prev.source_views, d.f.replicate)):
        for env, signals in enumerate(source(project, side, bank, rows)):
            if env == 0:
                continue
            for off in range(0, len(rows), batch):
                group = folds[off:off+batch]
                use = group >= 0
                if not use.any():
                    continue
                y = signals[off:off+batch][use].cuda()
                pseudo = truth[off:off+batch][use].cuda()
                data = d.r.grid(y, stack, gate, prior, frame)
                entries = []
                for k in (0, 1):
                    axes, feats, _ = arm_bank(data, k, parent, nets)
                    trials = probe_waves(data["pair"][:, k], axes)
                    value, hit = slope(q.study.classified(reader, trials, batch, classes), pseudo)
                    entries.append((feats, value, hit, data["allow"][:, k]))
                records.append((*[torch.stack(z, 1).cpu() for z in zip(*entries, strict=True)], group[use]))
            print(TAG+"_PROBES", side, draw, env, flush=True)
    return tuple(torch.cat(xs) for xs in zip(*records, strict=True))


def fit_gate(values):
    feat, scores, hits, allowed, groups = values
    if (scores.shape != (3840, 2, 2, 3) or hits.shape != (3840, 2, 13)
            or not torch.equal(groups[:960].repeat(4), groups)
            or not torch.equal(torch.bincount(groups[:960]), torch.full((4,), 240, dtype=torch.long))
            or not torch.isfinite(feat).all() or not torch.isfinite(scores).all()):
        raise ValueError("Malformed paired probes")
    params = []
    held = torch.zeros_like(scores)
    for k in (0, 1):
        arms = []
        for j in (0, 1):
            x, y = feat[:, k, j], scores[:, k, j]
            heads = []
            for fold in range(4):
                valid = (groups[:1920] != fold) & allowed[:, k].reshape(2, 1920).all(0)
                if not valid.any():
                    raise ValueError("Missing paired gate training group")
                model = d.r.paired_ridge(x.reshape(2, 1920, -1)[:, valid], y.reshape(2, 1920, 3)[:, valid], 4., False)
                heads.append(model)
                rows = groups == fold
                held[rows, k, j] = d.r.estimate([model], x[rows], False).squeeze(-1)
            arms.append(heads)
        params.append(arms)
    if not torch.isfinite(held).all():
        raise ValueError("Invalid direction gate")
    pos, neg = hits[:, :, 1:].unflatten(2, (2, 2, 3)).unbind(2)
    useful = (pos != neg) & allowed[..., None, None]
    right = torch.where(held >= 0, pos, neg) & useful
    return params, dict(informative=useful.sum(0).tolist(), correct=right.sum(0).tolist(),
                        eligible=allowed.sum(0).tolist())


def solve_axes(axes, scores):
    # Project measured branch utilities through the actual Gram matrix of each window.
    # The ridge limits amplification of nearly parallel directions.
    gram = (axes @ axes.mH).real/axes.shape[-1]
    eye = torch.eye(axes.shape[-2], device=axes.device, dtype=gram.dtype)
    coef = torch.linalg.solve(gram+.25*eye, scores[..., None]).squeeze(-1)
    return (axes*coef[..., None]).sum(-2)


def mix(axes, scores):
    # Global signed effect per axis. The local Gram matrix handles redundancy.
    x = axes.transpose(2, 3)
    y = scores[:, :, None, :].expand(*x.shape[:-1])
    items = [x[..., j, :]*torch.where(y[..., j:j+1] >= 0, 1., -1.) for j in (0, 1)]
    for width in (2, 3):
        direction = solve_axes(x[..., :width, :], y[..., :width])
        items.append(torch.where(r.rms(direction) > 1.e-7, direction, items[0]))
    return normalized(torch.stack(items, 1))


def render(units, ref, allowed):
    level = DOSE*r.rms(h.window(ref))*allowed[:, None, None]
    parts = units*(level[:, None, None]/r.rms(units.sum(2))[:, :, None])
    solo = units*level[:, None, None]
    a, b0 = parts.unbind(2)
    return torch.stack((a+b0, b0, a, solo[:, :, 1], solo[:, :, 0]), 2), solo


def infer(data, choice, parent, nets, gates):
    entries = []
    for k in (0, 1):
        axes, feats, control = arm_bank(data, k, parent, nets)
        scores = torch.stack([d.r.estimate(gates[k][j], feats[:, j], False).mean(-1) for j in (0, 1)], 1)
        ref = data["pair"][:, k]
        entries.append((*render(mix(axes, scores), ref, data["allow"][:, k]), control, scores))
    steps, alone, old, scores = [d.select_role(tuple(z), choice) for z in zip(*entries, strict=True)]
    ref = u.at(data["pair"], choice)
    on = u.at(data["allow"], choice)
    budget = DOSE*r.rms(h.window(ref))*on[:, None, None]
    measured = r.rms(steps[:, :, (0, 3, 4)])
    error = (measured-budget[:, None, None]).abs().amax((1, 2, 3, 4))
    if error.amax() > 1.e-6:
        raise ValueError("Unmatched full or solo dose")
    both = data["pair"][:, None]+torch.stack((entries[0][1][:, :, 0], entries[1][1][:, :, 1]), 2).flatten(-2)
    output = torch.cat((ref[:, None, None]+steps.flatten(-2), both), 2)
    if not torch.isfinite(output).all():
        raise ValueError("Invalid recovered wave")
    return output, ref+old, on, error, scores


def compare(fixed, hits, side):
    names = ("dura", "gain", "pawr", "reference", "v17", "raw")
    controls = dict(zip(names, fixed.unbind(-1), strict=True))
    controls["native"] = controls["dura" if side == "wisig" else "gain"]
    x, z = controls["native"], controls["pawr"]
    out = dict(rows=x.numel(), controls={k: int(v.sum()) for k, v in controls.items()}, methods={})
    for j, key in enumerate(VARIANTS):
        wave = hits[..., j, :]
        full = wave[..., 0]
        row = dict(count=int(full.sum()), **{k: contrast(full, v) for k, v in controls.items()})
        for k, indices in (("natural", (1, 2)), ("matched", (3, 4)), ("whole", (6, 5))):
            row[k] = [contrast(full, wave[..., i]) for i in indices]
        row["new"] = int((full & ~x & ~z).sum())
        row["hurt"] = int((~full & x & z).sum())
        row["individual"] = {k: int(hit.sum()) for k, hit in zip(ACTIONS, wave.unbind(-1), strict=True)}
        out["methods"][key] = row
    return out


def views(project, side, bank, rows):
    prior = h.a.draw_views(project, side, bank, rows, 0, start_draw=18)
    fresh = h.a.draw_views(project, side, bank, rows, 0, start_draw=36)
    clean = next(prior)
    if not torch.equal(next(fresh), clean):
        raise ValueError("Different physical packets")
    yield clean
    yield from prior
    yield from fresh


@torch.no_grad()
def run(project, side, out):
    begin = time.perf_counter()
    torch.manual_seed(SEED)
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 16
    u.smoke(side, stack, gate)
    parent = b.frozen(project, side)
    frame = d.old.p.s.parent_models(project, side)
    prior = d.f.load_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    fake = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
    data = d.r.grid(fake, stack, gate, prior, frame)
    if not torch.equal(data["t"][:, (2, 4)], data["pair"]):
        raise ValueError("Changed branch order")
    axes, feat, _ = arm_bank(data, 0, parent, [Pair().cuda() for _ in MODES])
    trial = probe_waves(data["pair"][:, 0], axes)
    trial_scores = slope(reader(trial.flatten(0, 1)).unflatten(0, (3, 13)),
                         torch.zeros(3, device=fake.device, dtype=torch.long))[0]
    if not all(torch.isfinite(t).all() for t in (feat, trial, trial_scores, mix(axes, trial_scores))):
        raise ValueError("Nonfinite no-query example")
    print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, fit_bank, rows, _ = h.weak.roles(project, side)
    values, stats = r.prepare(project, side, bank, ids, stack, batch)
    nets, history = [], {}
    with torch.enable_grad():
        for kind in MODES:
            model, history[kind] = fit(values, kind, 24 if side == "wisig" else 5)
            nets.append(model)
            q.compact.save(out/f"{kind}.pt", dict(side=side, mode=kind, seed=SEED, train=len(ids),
                                                 steps=STEPS, state=model.state_dict()))
    del values
    measured = measure(project, side, fit_bank, rows, stack, gate, prior, frame, parent, nets, reader, batch)
    params, training = fit_gate(measured)
    del measured
    q.compact.save(out/"gate.pt", dict(side=side, parent=PARENT, seed=SEED, fit=960, params=params,
                                       variants=VARIANTS, probe=PROBE, dose=DOSE))
    learned = v.c.deploy(params, "cuda")
    sizes = dict(per_pair=sum(t.numel() for t in nets[0].parameters()),
                 gate=sum(t.numel() for role in params for arm in role for member in arm for t in member[2:]))
    elapsed = time.perf_counter()-begin
    print(TAG+"_FROZEN", side, elapsed, sizes, flush=True)
    risk = h.z.frozen_risk(project, side)
    route = d.old.p.comparator(project, side)
    gate2 = d.pc.load_gate(project, side)
    control = q.compact.teacher(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]

    def block(y):
        data = d.r.grid(y, stack, gate, prior, frame)
        predicted = d.old.routes(data, route, risk)[:, d.old.ROUTES.index(d.old.PRIMARY)]
        choice = d.pc.shifted_reference(data, predicted, gate2)
        ref = u.at(data["pair"], choice)
        tests, v17, active, error, scores = infer(data, choice, parent, nets, learned)
        base_output = q.compact.forward(*control, y)
        fixed = torch.cat((data["raw"], base_output[:, None], ref[:, None], v17[:, None], y[:, None]), 1)
        fixed = q.study.classified(reader, fixed, batch, classes).argmax(2)
        enabled = data["eligible"]
        fixed[:, 3:5] = torch.where(enabled[:, None], fixed[:, 3:5], fixed[:, 5:6])
        guesses = fixed[:, 5:6].expand(-1, len(VARIANTS)*len(ACTIONS)).clone()
        if enabled.any():
            guesses[enabled] = q.study.classified(reader, tests[enabled].flatten(1, 2), batch, classes).argmax(2)
        return fixed, guesses, choice, enabled, active, error, scores

    bank, rows = next(iter(h.a.panels(project, side)))
    record = []
    for i, wave in enumerate(views(project, side, bank, rows)):
        if i == 0:
            original = torch.cat([reader(w.cuda()).argmax(1).cpu() for w in wave.split(batch)])
        chunks = [tuple(t.cpu() for t in block(w.cuda())) for w in wave.split(batch)]
        result = [torch.cat(vs) for vs in zip(*chunks, strict=True)]
        result[0] = classify_matches(result[0], original)
        result[1] = classify_matches(result[1], original)
        record.append(tuple(result))
        print(TAG+"_VIEW", side, i, len(wave), flush=True)
    fixed, hits, choices, enabled, active, error, scores = [torch.stack(z) for z in zip(*record, strict=True)]
    if hits.shape != (13, 450, 28) or (active & ~enabled).any():
        raise ValueError("Missing actions or invalid activation")
    hits = hits.unflatten(-1, (len(VARIANTS), len(ACTIONS)))
    q.compact.save(out/"interventions.pt", dict(side=side, seed=SEED, parent=PARENT,
                   names=VARIANTS, actions=ACTIONS, fixed=fixed, hits=hits, choice=choices,
                   enabled=enabled, active=active, scores=scores))
    results = {}
    for label, region in (("clean", slice(1)), ("prior", slice(1, 7)), ("redraw", slice(7, 13))):
        result = compare(fixed[region], hits[region], side)
        result.update(active=int(active[region].sum()), eligible=int(enabled[region].sum()),
                      references=torch.bincount(choices[region].flatten(), minlength=2).tolist(),
                      dose_error=float(error[region].amax()))
        results[label] = result
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, seed=SEED, parent=PARENT, train=len(ids),
        hold=[450], primary=VARIANTS[-1], archive_seed=h.a.SEED, additional_draws=[36, 37, 38],
        prior_draws=[18, 19, 20], methods=VARIANTS, results=results, fit=960, gate_training=training,
        elapsed_seconds=time.perf_counter()-begin, history=history, training_views=stats, params=sizes,
        steps=STEPS, training_seconds=elapsed, dose=DOSE, probe=PROBE,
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
