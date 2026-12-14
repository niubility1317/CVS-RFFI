"""Local waveform transport and complementary perturbation gates within both PAWR arms."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_branch_subspace as m
from .pawr_split_adapter_swap import classify_matches, contrast


b, v, p, h, q, u, d, r = m.b, m.v, m.p, m.h, m.q, m.u, m.d, m.r
PARENT = "20261214-phase1-pawr-branch-subspace-lora-wisig-s2026122413-r01"
COMMIT = "e6a15adcea10b0535432ce11b7fa7bb68ed7a150"
SEED, STEPS = 2026122423, 3000
TAG = "PAWR_LOCAL_TANGENTS"
VARIANTS = ("transport", "innovation", "joint", "stable")
ACTIONS, DOSE, PROBE = m.ACTIONS, m.DOSE, .006
SECT = 4


def prior_models(project, side):
    root = project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip() != COMMIT:
        raise ValueError("Unexpected parent")
    filters = []
    for mode in m.MODES:
        z = torch.load(root/side/(mode+".pt"), weights_only=True, map_location="cpu")
        if (z["side"], z["mode"], z["seed"], z["steps"], z["train"]) != (side, mode, m.SEED, m.STEPS, 1800):
            raise ValueError("Inconsistent waveform parent")
        net = m.Pair()
        net.load_state_dict(z["state"], strict=True)
        filters.append(net.eval().requires_grad_(False).cuda())
    g = torch.load(root/side/"gate.pt", weights_only=True, map_location="cpu")
    if (g["side"], g["seed"], g["parent"], g["fit"], tuple(g["variants"])) != (
            side, m.SEED, m.PARENT, 960, m.VARIANTS):
        raise ValueError("Inconsistent subspace gate")
    return filters, v.c.deploy(g["params"], "cuda")


def transport(x, ref):
    """Register the complex gain of every own stage in each window using parity agreement."""
    a, z = h.window(x), h.window(ref)[:, None]
    votes = []
    for i in (0, 1):
        w, y = m.normalized(a[..., i::2]), m.normalized(z[..., i::2])
        votes.append((w.conj()*y).mean(-1, True))
    conf = (votes[0]*votes[1].conj()).real.clamp(0., 1.)
    phase = votes[0]+votes[1]
    registered = m.normalized(a)*r.rms(z)*phase/phase.abs().clamp_min(1.e-6)
    return (z+conf*(registered-z)).flatten(-2)


class Innovation(nn.Module):
    """Dynamic time shifts in D; signed high- and low-resolution real gain in G."""
    def __init__(self):
        super().__init__()
        self.time = m.Equalizer()
        self.delta = r.CorrectionPath(5)
        self.long = m.Envelope()
        self.short = m.Envelope()

    def forward(self, states, ref):
        scale = r.rms(ref)
        t, z = states/scale[:, None], ref/scale
        td = transport(t[:, :3], z)
        tg = transport(t[:, [0, 3, 4]], z)
        clock = .5*(torch.cat((z[:, 1:], z[:, -1:]), 1)-torch.cat((z[:, :1], z[:, :-1]), 1))
        context = torch.cat((td, clock[:, None], (td[:, 2]-td[:, 1])[:, None]), 1)
        a = self.time(td, z) + self.delta(context, z/z.abs().clamp_min(.01))
        # 4 equal chunks for the short aperture. m.Envelope caps long windows at 256.
        width = 64 if z.shape[1] == 256 else 256
        chunks = tg.unflatten(-1, (-1, width)).transpose(1, 2).flatten(0, 1)
        short = self.short(chunks, z.reshape(-1, width)).reshape_as(z)
        g = .5*(self.long(tg, z)+short)
        return p.projector(torch.stack((a, g), 1)*scale[:, None], ref)


def angular_loss(paths, ref, err):
    units = m.normalized(h.window(paths))
    y = h.window(err)
    # Scale the angular target by local reliability, leaving near-zero clean errors at low weight.
    weight = r.rms(y)/(r.rms(y)+.08*r.rms(h.window(ref)))
    targets = m.normalized(y)
    combined = m.normalized(units.sum(1, keepdim=True))
    bank = torch.cat((units, combined), 1)
    scores = (bank.conj()*targets[:, None]).real.mean(-1, True)
    regret = (scores[:, :2].detach().amax(1)-scores[:, 2]).relu()
    return ((-scores[:, 2]-.5*scores[:, :2].mean(1)+.5*regret)*weight).mean()


def fit(values, count):
    torch.manual_seed(SEED)
    net = Innovation().cuda()
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=2.e-5)
    history = []
    for step in range(1, STEPS+1):
        x, ref, terms = p.sample(values, rng, count)
        target = p.targets(terms, ref, "local").sum(-2).flatten(0, 2)
        ref = ref.flatten(0, 2)
        prediction = net(x.flatten(0, 2), ref)
        loss = m.objective(prediction, ref, target, "detail")+.12*angular_loss(prediction, ref, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step in (1, 750, 1500, 2250, STEPS):
            history.append((step, float(loss.detach())))
            print(TAG+"_FIT", *history[-1], flush=True)
    return net.eval().requires_grad_(False), history


def orthogonal(value, main):
    diff = value-main*(main.conj()*value).real.mean(-1, True)
    return m.normalized(diff)*(r.rms(diff)>.001)


def split_cues(t, ref, anchor, tangents):
    def split(y):
        return y.unflatten(-1, (SECT, -1))
    def project(x, y):
        a, z = m.normalized(x), m.normalized(y)
        c = (a.conj()*z).mean(-1)
        return c.real, c.imag, (a.abs()-z.abs()).abs().mean(-1)
    z, raw = split(ref), split(t[:, 0])
    location = torch.linspace(-1, 1, SECT, device=ref.device).expand(len(ref), -1)
    result = []
    for arm in (0, 1):
        middle, end = [split(t[:, i]) for i in (2*arm+1, 2*arm+2)]
        origin = split(anchor[:, arm].flatten(-2))
        items = [location, location.square(), z.abs().amax(-1)/r.rms(z).squeeze(-1),
                 (r.rms(z)/r.rms(ref)[:, None]).squeeze(-1)]
        for x, y in ((raw, z), (middle, z), (end, z), (middle, end), (origin, z), (origin, end-middle)):
            items.extend(project(x, y))
        for k in (0, 1):
            change = split(tangents[:, arm, k].flatten(-2))
            for y in (raw-z, end-z, end-middle, z, origin, z.roll(1, -1)-z):
                items.extend(project(change, y))
        fields = torch.stack(items, -1)
        # Distinguish onset, highly reliable repetitive regions and local deviations from this packet.
        avg = fields.mean(1, True)
        result.append(torch.cat((fields, fields-avg, fields*avg), -1))
    return torch.stack(result, 1)


def basis(data, k, parent, previous, net):
    filters, gates = previous
    axes, features, original = m.arm_bank(data, k, parent, filters)
    scores = torch.stack([d.r.estimate(gates[k][j], features[:, j], False).mean(-1) for j in (0, 1)], 1)
    v40 = m.mix(axes, scores)[:, 3]
    ref, anchor = data["pair"][:, k], axes[:, :, 2]
    learned = m.normalized(h.window(net(data["t"], ref)))
    first = orthogonal(v40, anchor)
    second = orthogonal(learned, anchor)
    tangents = torch.stack((first, second), 2)
    features = split_cues(data["t"], ref, anchor, tangents)
    old40 = m.render(v40[:, None], ref, data["allow"][:, k])[0][:, 0, 0].flatten(-2)
    return anchor, tangents, features, ref+original, ref+old40


def walsh(device):
    a = torch.ones(1, 1, device=device)
    for _ in range(4):
        a = torch.cat((torch.cat((a, a), 1), torch.cat((a, -a), 1)), 0)
    return a


def probe_waveform(ref, center, tangents):
    # Four sections, two branches and two private tangents. All contrasts surround joint V17.
    masks = walsh(ref.device).reshape(16, 2, 2, SECT)
    scaled = tangents*r.rms(h.window(ref))[:, None, None]
    local = scaled.flatten(-2).unflatten(-1, (SECT, -1))
    change = torch.einsum("bdksn,tdks->btsn", local, masks.to(local.dtype)).flatten(-2)*(PROBE*.5)
    return torch.cat((center[:, None], center[:, None]+change, center[:, None]-change), 1)


def decode(values):
    if values.shape[-1] != 33:
        raise ValueError("Expected both signs for every trial")
    plus, minus = values[..., 1:].chunk(2, -1)
    slope = (plus-minus) @ walsh(values.device)/32.
    return slope.unflatten(-1, (2, 2, SECT)).transpose(-1, -2)


def learned_choice(data, router):
    route, risk, gate2 = router
    predicted = d.old.routes(data, route, risk)[:, d.old.ROUTES.index(d.old.PRIMARY)]
    return d.pc.shifted_reference(data, predicted, gate2)


@torch.no_grad()
def measure(project, side, bank, rows, stack, gate, prior, frame, parent, previous, net, router, reader, batch):
    folds = d.old.p.s.fit_groups(bank, rows)
    valid = folds >= 0
    if int(valid.sum()) != 960:
        raise ValueError("Changed pseudo-decision role")
    pseudo = torch.full_like(folds, -1, dtype=torch.long)
    clean = bank["clean"][rows[valid.tolist()].tolist()]
    pseudo[valid] = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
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
                data = d.r.grid(signals[off:off+batch][use].cuda(), stack, gate, prior, frame)
                choice = learned_choice(data, router)
                a = [basis(data, k, parent, previous, net) for k in (0, 1)]
                _, fields, x, center, _ = [d.select_role(tuple(z), choice) for z in zip(*a, strict=True)]
                ref = u.at(data["pair"], choice)
                active = u.at(data["allow"], choice)
                trial = probe_waveform(ref, center, fields)
                logits = q.study.classified(reader, trial, batch, classes)
                hit, margin = h.weak.labels(logits, pseudo[off:off+batch][use].cuda())
                merit = .88*margin/(2.+margin.abs())+.12*hit.float()
                records.append((x.cpu(), decode(merit).cpu(), active.cpu(), group[use], choice.cpu()))
            print(TAG+"_PROBES", side, draw, env, flush=True)
    return tuple(torch.cat(z) for z in zip(*records, strict=True))


def fit_gate(values):
    x, y, valid, groups, choices = values
    if (y.shape != (3840, 2, SECT, 2) or x.shape[:3] != (3840, 2, SECT)
            or not torch.equal(groups[:960].repeat(4), groups)
            or not torch.equal(torch.bincount(groups[:960]), torch.full((4,), 240, dtype=torch.long))
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
        raise ValueError("Invalid gate folds or measurements")
    stats, heads = [], []
    for arm in (0, 1):
        bank = []
        pred = torch.zeros_like(y[:, arm])
        for i in range(4):
            good = valid.reshape(2, 1920).all(0) & (groups[:1920] != i)
            if not good.any():
                raise ValueError("No matched source pairs")
            def inputs(z):
                return z[:, arm].unflatten(0, (2, 1920))[:, good].flatten(1, 2)
            model = d.r.paired_ridge(inputs(x), inputs(y), 4., False)
            mask = groups == i
            pred[mask] = d.r.estimate([model], x[mask, arm], False).squeeze(-1)
            bank.append(model)
        heads.append(bank)
        yy, pp = y[valid, arm], pred[valid]
        num = (yy*pp).sum((0, 1))
        denom = (yy.square().sum((0, 1))*pp.square().sum((0, 1))).sqrt().clamp_min(1.e-14)
        stats.append((num/denom).tolist())
    return heads, dict(association=stats, valid=int(valid.sum()), refs=torch.bincount(choices[valid], minlength=2).tolist())


def steer(anchor, tangents, scores):
    # B x arm x section x axis x fold. Only the last version discounts fold uncertainty.
    mean = scores.mean(-1)
    dev = scores.std(-1, unbiased=False)
    scale = mean.square().mean((-1, -2), keepdim=True).sqrt().clamp_min(1.e-9)
    unit = mean/scale
    stable = mean/(scale+2.*dev)
    masks = mean.new_tensor([[1., 0.], [0., 1.]])
    coeff = torch.stack((unit*masks[0], unit*masks[1], unit, stable), 1)
    coeff = coeff.repeat_interleave(anchor.shape[-2]//SECT, -2)
    proposed = torch.einsum("bvarc,bacrn->bvarn", coeff.to(tangents.dtype), tangents)
    # Smoothly limit turns, retaining the V17 update as a shared starting point for both arms.
    turn = .9*proposed/(1.+proposed.abs().square().mean(-1, True)).sqrt()
    return m.normalized(anchor[:, None]+turn)


def infer(data, choice, parent, previous, net, heads):
    entries = []
    for k in (0, 1):
        anchor, fields, feat, v17, v40 = basis(data, k, parent, previous, net)
        scores = torch.stack([d.r.estimate(heads[j], feat[:, j], False) for j in (0, 1)], 1)
        units = steer(anchor, fields, scores)
        steps, solos = m.render(units, data["pair"][:, k], data["allow"][:, k])
        entries.append((steps, solos, v17, v40, scores))
    steps, _, old, old40, scores = [d.select_role(tuple(z), choice) for z in zip(*entries, strict=True)]
    ref = u.at(data["pair"], choice)
    active = u.at(data["allow"], choice)
    budget = DOSE*r.rms(h.window(ref))*active[:, None, None]
    measured = r.rms(steps[:, :, (0, 3, 4)])
    error = (measured-budget[:, None, None]).abs().amax((1, 2, 3, 4))
    if error.amax() > 1.e-6:
        raise ValueError("Matched dose mismatch")
    endpoints = data["pair"][:, None]+torch.stack((entries[0][1][:, :, 0], entries[1][1][:, :, 1]), 2).flatten(-2)
    waves = torch.cat((ref[:, None, None]+steps.flatten(-2), endpoints), 2)
    if not torch.isfinite(waves).all():
        raise ValueError("Invalid waveform")
    return waves, old, old40, active, error, scores


def compare(fixed, hits, side):
    names = ("dura", "gain", "pawr", "reference", "v17", "raw", "v40")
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
    fresh = h.a.draw_views(project, side, bank, rows, 0, start_draw=39)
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
    previous = prior_models(project, side)
    router = (d.old.p.comparator(project, side), h.z.frozen_risk(project, side), d.pc.load_gate(project, side))
    origin, fields, features, old, old40 = basis(data, 0, parent, previous, Innovation().cuda())
    trial = probe_waveform(data["pair"][:, 0], old, fields)
    logits = q.study.classified(reader, trial, batch, q.dual.identity.CLASSES_PER_SIDE[side])
    scores = decode(logits[..., 0])
    if not all(torch.isfinite(t).all() for t in (features, old40, trial, scores, steer(origin, fields, scores[..., None]))):
        raise ValueError("Invalid no-query smoke")
    print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, fit_bank, rows, _ = h.weak.roles(project, side)
    values, stats = r.prepare(project, side, bank, ids, stack, batch)
    with torch.enable_grad():
        net, history = fit(values, 24 if side == "wisig" else 5)
    del values
    q.compact.save(out/"innovation.pt", dict(side=side, steps=STEPS, seed=SEED, train=len(ids),
                                            state=net.state_dict()))
    measured = measure(project, side, fit_bank, rows, stack, gate, prior, frame, parent, previous, net,
                       router, reader, batch)
    params, training = fit_gate(measured)
    del measured
    q.compact.save(out/"gate.pt", dict(side=side, parent=PARENT, seed=SEED, fit=960, params=params,
                                       variants=VARIANTS, probe=PROBE, dose=DOSE))
    learned = v.c.deploy([params], "cuda")[0]
    sizes = dict(innovation=sum(t.numel() for t in net.parameters()),
                 gate=sum(t.numel() for arm in params for member in arm for t in member[2:]))
    elapsed = time.perf_counter()-begin
    print(TAG+"_FROZEN", side, elapsed, sizes, flush=True)
    control = q.compact.teacher(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]

    def block(y):
        data = d.r.grid(y, stack, gate, prior, frame)
        choice = learned_choice(data, router)
        ref = u.at(data["pair"], choice)
        tests, v17, v40, active, error, scores = infer(data, choice, parent, previous, net, learned)
        base_output = q.compact.forward(*control, y)
        fixed = torch.cat((data["raw"], base_output[:, None], ref[:, None], v17[:, None],
                           y[:, None], v40[:, None]), 1)
        fixed = q.study.classified(reader, fixed, batch, classes).argmax(2)
        enabled = data["eligible"]
        fixed[:, 3:5] = torch.where(enabled[:, None], fixed[:, 3:5], fixed[:, 5:6])
        fixed[:, 6] = torch.where(enabled, fixed[:, 6], fixed[:, 5])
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
        hold=[450], primary=VARIANTS[-1], archive_seed=h.a.SEED, additional_draws=[39, 40, 41],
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
