"""Shared measurement span, branch-specific innovations, shape and marginal-risk training."""
import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_base_withdrawal as prior

d, a, q, u = prior.d, prior.a, prior.q, prior.u
s, c, z, weak = d.s, d.c, d.z, d.weak
window, rms, dot, norm = d.window, d.rms, d.dot, d.norm
SEED = 2026122253
TAG = "PAWR_ORTHOGONAL_SHAPE"
STEPS = 2400
VARIANTS = ("common", "shape", "marginal")
PRIMARY = "marginal"
SIZES = (2, 5, 5)
# Max RMS of a local step relative to the window RMS. Not a mandatory dose.
RADIUS = .008
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "refit_d", "refit_g",
           "endpoint_d", "endpoint_g", "shared", "no_shared", "only_d", "only_g", "reference",
           "no_base", "no_phase", "half", "equal_old")


def real_gram(x):
    return (x @ x.mH).real / x.shape[-1]


def project_off(v, unit):
    return v - dot(v, unit)[..., None]*unit


def moments(x):
    """Local normalized complex autocorrelation and log energy in four smooth bands."""
    lag = torch.stack([(x[..., k:]*x[..., :-k].conj()).sum(-1)/x.shape[-1] for k in (1, 2, 4)], -1)
    bins = torch.fft.fft(x, norm="ortho").abs().square()
    spectrum = (bins @ c.bands(x).to(x.real).T) / x.shape[-1]
    return torch.cat((lag.real, lag.imag, (spectrum+.025).log()), -1)


def basis(states, ref, axis):
    """Use stage information only in its own arm; remove the common span in the real IQ metric."""
    block = window(ref)
    size = rms(block).clamp_min(.10*rms(ref)[:, None]).clamp_min(1e-7)
    x = block/size[..., None]
    received = window(states[:, 0])/size[..., None]
    p = 1j*norm(x)
    raw = norm(axis)
    v = project_off(raw, p)
    b = norm(v)*(rms(v) > 1e-4)[..., None]
    common = torch.stack((b, p), 2)
    dx = z.derivative(x)
    context = torch.cat((s.relative(received, x), s.relative(x, x), s.relative(received, received),
                         s.relative(x, torch.cat((x[:, :1], x[:, :-1]), 1)),
                         moments(norm(x)), moments(norm(received))-moments(norm(x)),
                         torch.stack((dot(raw, p), dot(raw, x), dot(dx, p), rms(dx),
                                      (size/rms(ref)[:, None].clamp_min(1e-7)).log(),
                                      rms(axis)/size, x.abs().amax(-1)), -1)), -1)
    atom = [common]
    inputs = [context]
    band = c.bands(x)
    bank = torch.fft.ifft(torch.fft.fft(x, norm="ortho")[:, :, None]*band, norm="ortho")
    for k in range(2):
        mid, end = [window(states[:, j])/size[..., None] for j in (2*k+1, 2*k+2)]
        rotation = d.f.phase(end, x)
        step = (end-mid)*rotation
        gap = (end-received)*rotation
        if k == 0:
            tilt = torch.linspace(-1., 1., x.shape[-1], device=x.device)
            source = torch.stack((dx, z.derivative(dx), p*tilt, step-z.radial(step, x),
                                  gap-z.radial(gap, x)), 2)
        else:
            # Three orthogonal signed contrasts of four overlapping frequency responses.
            edge, high, midband, low = bank.unbind(2)
            source = torch.stack((edge-midband, high-low, edge+midband-high-low,
                                  x*(x.abs()-dot(x*x.abs(), x)[..., None]), z.radial(step, x)), 2)
        unit = project_off(project_off(norm(source), p[:, :, None]), b[:, :, None])
        # Keep weak innovations weak. Do not inflate nearly collinear vectors.
        unique = unit / torch.sqrt(rms(unit).square()+.025)[..., None]
        unique = unique * (rms(source) / (rms(source)+.003))[..., None]
        atom.append(unique)
        details = torch.cat((s.relative(mid, x), s.relative(end, x), s.relative(end, mid),
                             moments(norm(end))-moments(norm(mid)), rms(source).clamp_min(1e-7).log(),
                             dot(unique, (received-x)[:, :, None]), dot(unique, step[:, :, None]),
                             dot(unique, gap[:, :, None]), rms(unique)), -1)
        inputs.append(torch.cat((context, details), -1))
    atoms = torch.cat(atom, 2)
    return atoms, size, (*inputs, s.distant_support(ref))


def local_shape(x, atoms=None):
    """Local shape features, with the analytic derivative in real-IQ directions if requested."""
    n = x.shape[-1]
    length = rms(x).clamp_min(1e-7)
    h = x/length[..., None]
    # Log envelope, complex first phase increments, lags 1/2/4 and subband energies.
    power = h.abs().square()
    depth = (power+.10).sqrt()
    phasor = h/depth
    inc = phasor[..., 1:]*phasor[..., :-1].conj()
    features = moments(h)
    feature = torch.cat((.5*(power+.10).log()/n**.5, .5*inc.real/n**.5, .5*inc.imag/n**.5,
                         features[..., :6]/6**.5, .25*features[..., 6:]), -1)
    if atoms is None:
        return feature
    dh = project_off(atoms, h[:, :, None])/length[:, :, None, None]
    hh = h[:, :, None]
    radial = (dh*hh.conj()).real
    depth = depth[:, :, None]
    de = radial/depth.square()
    du = dh/depth - de*phasor[:, :, None]
    phasor = phasor[:, :, None]
    dp = du[..., 1:]*phasor[..., :-1].conj()+phasor[..., 1:]*du[..., :-1].conj()
    lag = torch.stack([((dh[..., k:]*hh[..., :-k].conj())+
                        (hh[..., k:]*dh[..., :-k].conj())).sum(-1)/n for k in (1, 2, 4)], -1)
    hz = torch.fft.fft(hh, norm="ortho")
    dz = torch.fft.fft(dh, norm="ortho")
    band = c.bands(h).to(h.real)
    ds = (2*(dz*hz.conj()).real @ band.T) / (hz.abs().square() @ band.T + .025*n)
    jacobian = torch.cat((de/n**.5, .5*dp.real/n**.5, .5*dp.imag/n**.5,
                          lag.real/6**.5, lag.imag/6**.5, .25*ds), -1)
    return feature, jacobian


def training_example(states, ref, axis, clean):
    atoms, size, features = basis(states, ref, axis)
    x = window(ref)/size[..., None]
    target = window(s.global_pair(clean, ref))/size[..., None]
    err = target-x
    iq = real_gram(atoms)
    slope = dot(atoms, err[:, :, None]) / (rms(err).square()+.045**2).sqrt()[..., None]
    h, jac = local_shape(x, atoms)
    diff = local_shape(target)-h
    shape = jac @ jac.transpose(-1, -2)
    response = (jac @ diff[..., None]).squeeze(-1) / (diff.square().sum(-1)+.045**2).sqrt()[..., None]
    # Normalize the local feature metric to avoid amplifying a small input near a spectral null.
    div = shape.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(.25)
    weight = (size/rms(ref)[:, None].clamp_min(1e-7)).square().clamp_max(4.)
    return (*features, iq, slope, shape/div[..., None, None], response/div.sqrt()[..., None], weight)


@torch.no_grad()
def prepare(project, side, bank, rows, stack, frame, batch):
    clean = bank["clean"][rows.tolist()]
    if len(clean) != 1800:
        raise ValueError("Expected only the 1800 own-side waveform training records")
    first = q.prior.prev.source_views(project, side, bank, rows)
    second = d.f.replicate(project, side, bank, rows)
    blocks = []
    for scene, (left, right) in enumerate(zip(first, second, strict=True)):
        if not scene:
            torch.testing.assert_close(left, clean)
            torch.testing.assert_close(right, clean)
        elif torch.equal(left, right):
            raise ValueError("Two separate disturbances required")
        for draw, signal in enumerate((left, right) if scene else (left,)):
            for start in range(0, len(clean), batch):
                states = weak.stages(*stack[:2], signal[start:start+batch].cuda())[2]
                y = clean[start:start+batch].cuda()
                starts = z.p_shapes(states, frame)[0][:, :, 1]
                examples = []
                for k in range(2):
                    ref = states[:, 2+2*k]
                    examples.append(training_example(states, ref, window(starts[:, k]-ref), y))
                blocks.append(tuple(torch.stack(t, 1).cpu() for t in zip(*examples, strict=True)))
            print(TAG+"_PAIRS", side, scene, draw, len(clean), flush=True)
    data = d.t.n.j.pack(blocks)
    if any(v.shape[:2] != (9000, 2) or not torch.isfinite(v).all() for v in data):
        raise ValueError("Incorrect paired training dimensions")
    return data


class Branch(nn.Module):
    """One arm has no access to the other arm's early or late waveform."""
    def __init__(self, width, outputs):
        super().__init__()
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.front = nn.Sequential(nn.Linear(width, 80), nn.LayerNorm(80), nn.SiLU())
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(80, 80, 3, padding=k, dilation=k, groups=8), nn.SiLU(), nn.Conv1d(80, 80, 1))
            for k in (1, 2, 4))
        self.context = nn.Linear(80, 80, bias=False)
        self.match = nn.Linear(80, 32)
        self.out = nn.Sequential(nn.LayerNorm(80), nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, outputs))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, support):
        h = self.front(((x-self.mu)/self.scale).clamp(-6., 6.)).transpose(1, 2)
        for layer in self.blocks:
            h = h + layer(h)
        h = h.transpose(1, 2)
        query, key = self.match(h).chunk(2, -1)
        score = (query @ key.transpose(-1, -2)) * .25
        trusted = support * score.clamp(-4., 4.).exp()
        alpha = trusted/trusted.sum(-1, True).clamp_min(1e-6) * support.sum(-1, True)
        return torch.tanh(self.out(h + alpha @ self.context(h)))


class Recovery(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.arms = nn.ModuleList(Branch(w, n) for w, n in zip(widths, SIZES, strict=True))

    def forward(self, inputs, drop=None):
        result = []
        for k, module in enumerate(self.arms):
            if drop == k:
                result.append(inputs[0].new_zeros((*inputs[0].shape[:2], SIZES[k])))
            else:
                result.append(module(inputs[k], inputs[3]))
        return torch.cat(result, -1)


def bound(h, gram):
    sq = (h * (gram @ h[..., None]).squeeze(-1)).sum(-1).clamp_min(0.)
    return h * (1.+sq).rsqrt()[..., None]


def objective(pred, terms, mode, count):
    gram, slope, shape, target, weight = terms
    if mode == "common":
        matrix, rhs = gram, slope
    elif mode in ("shape", "marginal"):
        matrix, rhs = .30*gram+.70*shape, .30*slope+.70*target
    else:
        raise ValueError("Unknown waveform objective")
    h = bound(pred, gram)
    parts = h.split(SIZES, -1)
    shared, first, second = parts
    z0, z1, z2 = [torch.zeros_like(v) for v in parts]
    def cost(v):
        energy = (v*(matrix @ v[..., None]).squeeze(-1)).sum(-1)
        value = energy + .10*v.square().sum(-1) - 2*(v*rhs).sum(-1)
        return (value*weight).sum(-1)/weight.sum(-1).clamp_min(.01)
    primary = cost(h)
    # Each draw contains count physical packets in both reference roles.
    n = 2*count
    clean = h[2*n:].square().sum(-1).mean()
    loss = primary.mean()+.25*torch.maximum(primary[:n], primary[n:2*n]).mean() + .8*clean
    if mode == "marginal":
        without_d = cost(torch.cat((shared, z1, second), -1))
        without_g = cost(torch.cat((shared, first, z2), -1))
        solo_d = cost(torch.cat((z0, first, z2), -1))
        solo_g = cost(torch.cat((z0, z1, second), -1))
        # Counterfactual scores are detached so a deliberate degradation cannot lower the hinge.
        negative = F.relu(primary-without_d.detach())+F.relu(primary-without_g.detach())
        loss = loss + .8*negative.mean() + .20*(solo_d+solo_g).mean()
    return loss


def fit(values, mode, steps=STEPS, count=40, seed=SEED):
    size = len(values[0])//5
    if len(values) != 9 or size*5 != len(values[0]) or count < 4:
        raise ValueError("Expected two pairs of repeated observations and clean")
    torch.manual_seed(seed)
    net = Recovery([v.shape[-1] for v in values[:3]]).to(values[0].device)
    with torch.no_grad():
        for module, v in zip(net.arms, values[:3], strict=True):
            sd, mu = torch.std_mean(v, dim=(0, 1, 2))
            module.mu.copy_(mu)
            module.scale.copy_(sd.clamp_min(.003))
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=.0012, weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    history = []
    for step in range(1, steps+1):
        ids = torch.randint(size, (count,), generator=gen)
        left = ids + (1+2*torch.randint(2, (count,), generator=gen))*size
        ix = torch.cat((left, left+size, ids[:count//4])).to(values[0].device)
        batch = [v.index_select(0, ix).flatten(0, 1) for v in values]
        opt.zero_grad(set_to_none=True)
        loss = objective(net(batch[:4]), batch[4:], mode, count)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step in (1, steps//2, steps):
            history.append((step, float(loss.detach())))
            print(TAG+"_FIT", mode, *history[-1], flush=True)
    return net.eval().requires_grad_(False), history


def components(estimate, gram, atom, size):
    coeff = bound(estimate, gram)*RADIUS*size[..., None]
    raw = coeff[..., None]*atom
    return torch.stack((raw[:, :, 0], raw[:, :, 1], raw[:, :, 2:7].sum(2), raw[:, :, 7:].sum(2)), 2)


def corrections(net, prepared, allow):
    atoms, size, features = prepared
    gram = real_gram(atoms)
    parts = components(net(features), gram, atoms, size)
    # Re-run the survivor independently including the saturation calculation.
    refits = [components(net(features, k), gram, atoms, size).sum(2) for k in (1, 2)]
    return parts*allow[:, None, None, None], torch.stack(refits, 1)*allow[:, None, None, None]


def readouts(parts, refits, ref, axis, endpoints):
    base, phase, first, second = parts.unbind(2)
    shared = base+phase
    full = parts.sum(2)
    nd, ng = shared+second, shared+first
    md, miss_d = d.matched(nd, full)
    mg, miss_g = d.matched(ng, full)
    mdose, miss_axis = d.matched(full, axis)
    before = torch.stack((full, nd, ng, md, mg, refits[:, 0], refits[:, 1]), 1)
    extra = torch.stack((shared, first+second, first, second, torch.zeros_like(full), full-base,
                         full-phase, .5*full, mdose), 1)
    waves = torch.cat((ref[:, None]+before.flatten(-2), endpoints, ref[:, None]+extra.flatten(-2)), 1)
    energy = d.magnitude(torch.stack((full, first, second, shared), 1).flatten(-2))/rms(ref)[:, None].clamp_min(1e-8)
    overlap = (dot(shared, first).abs()+dot(shared, second).abs())
    overlap = overlap / (rms(full).square()+rms(shared).square()+rms(first).square()+rms(second).square()+1e-12)
    return waves, torch.stack((miss_d, miss_g, miss_axis), 1), energy, overlap.mean(-1)


def predict(data, choice, models):
    pair = data["pair"]
    idx = torch.arange(len(pair), device=pair.device)
    axes = window(data["menu"][:, :, 2]-pair)
    role_values = []
    for k in (0, 1):
        prep = basis(data["t"], pair[:, k], axes[:, k])
        role_values.append([corrections(net, prep, data["allow"][:, k]) for net in models])
    result = []
    for left, right in zip(*role_values, strict=True):
        parts, others = [d.select_role((a0, a1), choice) for a0, a1 in zip(left, right, strict=True)]
        endpoints = pair+torch.stack((left[1][:, 1], right[1][:, 0]), 1).flatten(-2)
        result.append(readouts(parts, others, pair[idx, choice], axes[idx, choice], endpoints))
    return tuple(torch.stack(v, 1) for v in zip(*result, strict=True))


def geometry(clean, ref, waves):
    # Actual nonlinear local features here, not the differential used in the training criterion.
    target = s.global_pair(clean, ref)
    answer = local_shape(window(target))
    def evaluate(value):
        iq = (rms(value-target) / rms(ref).clamp_min(1e-7)).square()
        shape = (local_shape(window(value))-answer).square().sum(-1).mean(-1)
        return torch.stack((iq, shape), -1)
    start = evaluate(ref)
    return torch.stack([torch.cat((start, start-evaluate(w)), -1) for w in waves.unbind(1)], 1)


def summary(panes, side, variants_order=VARIANTS):
    base, variants, idx, eligible, active, missing, energy, overlap, geo = [
        torch.stack(t) for t in zip(*panes, strict=True)]
    refs = dict(native=base[..., 0 if side == "wisig" else 1], pawr=base[..., 2], center=base[..., 3])
    result = dict(rows=idx.numel(), physical=idx.shape[1], active=int(active.sum()), low=int((~eligible).sum()),
                  usage=torch.bincount(idx.flatten(), minlength=2).tolist(),
                  controls={k: int(v.sum()) for k, v in refs.items()}, methods={})
    for j, kind in enumerate(variants_order):
        choices = dict(zip(ACTIONS, variants[:, :, j].unbind(-1), strict=True))
        full = choices["full"]
        table = {k: dict(count=int(v.sum()), **{name: a.compare(v, h) for name, h in refs.items()})
                 for k, v in choices.items()}
        arms = {}
        for key, names in (("natural", ("natural_d", "natural_g")), ("matched", ("matched_d", "matched_g")),
                           ("recompute", ("refit_d", "refit_g")), ("whole", ("endpoint_g", "endpoint_d"))):
            arms[key] = [a.compare(full, choices[k]) for k in names]
        e = energy[:, :, j][active]
        stats = geo[:, :, j]
        reference = choices["reference"]
        if not torch.isfinite(e).all() or not torch.isfinite(stats).all():
            raise ValueError("Nonfinite geometry")
        diagnostic = {}
        for i, key in enumerate(("iq", "shape")):
            improved = (stats[..., i+2] > 0) & active
            diagnostic[key] = dict(original=float(stats[..., i][active].double().sum()),
                                   reduction=float(stats[..., i+2][active].double().sum()),
                                   improved=int(improved.sum()), rescued=int((improved & ~reference & full).sum()),
                                   damaged=int((improved & reference & ~full).sum()))
        result["methods"][kind] = dict(
            variants=table, **arms, dose=e.double().sum(0).tolist(), used=(e > 1e-7).sum(0).tolist(),
            missing=missing[:, :, j][active].sum(0).tolist(), leakage=float(overlap[:, :, j][active].double().sum()),
            new=int((full & ~refs["native"] & ~refs["pawr"]).sum()),
            exclusive=int((full & ~choices["shared"] & ~choices["natural_d"] & ~choices["natural_g"]).sum()),
            exclusive_lost=int((~full & choices["shared"] & choices["natural_d"] & choices["natural_g"]).sum()),
            both_ends_wrong=int((full & ~choices["endpoint_d"] & ~choices["endpoint_g"]).sum()),
            both_ends_right=int((~full & choices["endpoint_d"] & choices["endpoint_g"]).sum()),
            phase=a.compare(full, choices["no_phase"]), base=a.compare(full, choices["no_base"]),
            public=a.compare(full, choices["no_shared"]), additions=a.compare(full, choices["shared"]),
            geometry=diagnostic)
    return result


def views(project, side, bank, rows, i, start_draw=6):
    # Reuse the same exact archival panel as 2243. The caller fixes a new draw block.
    location = project/"runs"/prior.PARENTS["time_conditional"][0]/side/f"views-{i}.pt"
    stored = torch.load(location, map_location="cpu", weights_only=True)
    ids = torch.as_tensor(bank["physical_u_rows"][rows].tolist())
    if (stored["side"], stored["group"], stored["seed"]) != (side, i, a.SEED) or not torch.equal(stored["ids"], ids):
        raise ValueError("Nonmatching physical rows or side in archival replay")
    x = stored["signals"]
    if x.shape[:2] != (7, len(rows)) or not torch.equal(x[0], bank["clean"][rows.tolist()]):
        raise ValueError("Archived signal mismatch")
    yield from x
    fresh = a.draw_views(project, side, bank, rows, i, start_draw=start_draw)
    if not torch.equal(next(fresh), x[0]):
        raise ValueError("Changed clean reference")
    for j, signal in enumerate(fresh):
        if torch.equal(signal, x[j+1]):
            raise ValueError("Unexpected duplicate disturbance")
        yield signal


@torch.no_grad()
def evaluate(project, side, out, stack, gate, frame, batch, nets, *, predictor=predict,
             order=VARIANTS, start_draw=6, tag=TAG, group_limit=None):
    risk = z.frozen_risk(project, side)
    gate2 = d.pc.load_gate(project, side)
    parent = d.f.load_parent(project, side)
    models = d.old.p.comparator(project, side)
    reader = q.dual.identity.reader(project, side)
    control = q.compact.teacher(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]

    def block(y, clean):
        data = d.r.grid(y, stack, gate, parent, frame)
        idx = d.old.routes(data, models, risk)[:, d.old.ROUTES.index(d.old.PRIMARY)]
        alt = d.pc.shifted_reference(data, idx, gate2)
        waves, missing, energy, overlap = predictor(data, alt, nets)
        base = q.compact.forward(*control, y)
        fixed = q.study.classified(reader, torch.cat((data["raw"], base[:, None]), 1), batch, classes).argmax(2)
        center = u.at(data["menu"][:, :, 2], alt)
        ref = u.at(data["pair"], alt)
        enabled = data["eligible"]
        active = u.at(data["allow"], alt)
        extra = torch.cat((center[:, None], waves.flatten(1, 2)), 1)
        preds = torch.empty(extra.shape[:2], dtype=fixed.dtype, device=y.device)
        if enabled.any():
            preds[enabled] = q.study.classified(reader, extra[enabled], batch, classes).argmax(2)
        if (~enabled).any():
            preds[~enabled] = reader(y[~enabled]).argmax(1)[:, None]
        choices = preds[:, 1:].unflatten(1, (len(order), len(ACTIONS)))
        geo = geometry(clean, ref, waves[:, :, 0])
        return (torch.cat((fixed, preds[:, :1]), 1), choices, alt, enabled, active, missing, energy, overlap, geo)

    panels = []
    for i, (bank, rows) in enumerate(a.panels(project, side)):
        if i == group_limit:
            break
        panes = []
        for v, signals in enumerate(views(project, side, bank, rows, i, start_draw)):
            if v == 0:
                clean = signals
                original = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
            chunks = []
            for x, goal in zip(signals.split(batch), clean.split(batch), strict=True):
                chunks.append(tuple(t.cpu() for t in block(x.cuda(), goal.cuda())))
            joined = [torch.cat(col) for col in zip(*chunks, strict=True)]
            joined[0] = joined[0] == original[:, None]
            joined[1] = joined[1] == original[:, None, None]
            panes.append(tuple(joined))
            print(tag+"_VIEW", side, i, v, len(rows), flush=True)
        if len(panes) != 13:
            raise ValueError("Incomplete repeated signals")
        cuts = {"clean": panes[:1]}
        for key, start in (("archive", 1), ("redraw", 7)):
            cuts[key] = panes[start:start+6]
            for j in range(3):
                cuts[f"{key}_{j+1}"] = panes[start+2*j:start+2*j+2]
            for j, sector in enumerate(("suburban", "urban")):
                cuts[f"{key}_{sector}"] = panes[start+j:start+6:2]
        record = dict(group=i, results={k: summary(parts, side, order) for k, parts in cuts.items()})
        q.compact.save(out/f"effects-{i}.pt", dict(side=side, group=i, panels=panes,
                                                   actions=ACTIONS, methods=order))
        q.dual.bench.write_json(out/f"group-{i}.json", record)
        panels.append(record)
    return panels


def run(project, side, out):
    start = time.perf_counter()
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    torch.manual_seed(SEED)
    batch = 48 if side == "wisig" else 20
    with torch.no_grad():
        u.smoke(side, stack, gate)
        frame = d.old.p.s.parent_models(project, side)
        y = torch.randn(4, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        states = weak.stages(*stack[:2], y)[2]
        example = training_example(states, states[:, 2], .003*window(states[:, 2]), y)
        if not all(torch.isfinite(v).all() for v in example):
            raise ValueError("Invalid no-query local projection")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, _, _, _ = weak.roles(project, side)
    data = prepare(project, side, bank, ids, stack, frame, batch)
    values = [t.cuda() for t in data]
    del data
    nets, history, parameters = [], {}, {}
    for key in VARIANTS:
        model, log = fit(values, key)
        history[key] = log
        parameters[key] = sum(v.numel() for v in model.parameters())
        q.compact.save(out/f"{key}.pt", dict(seed=SEED, side=side, steps=STEPS, train=len(ids), widths=[
            v.shape[-1] for v in values[:3]], mode=key, state=model.state_dict()))
        nets.append(model)
    del values
    elapsed = time.perf_counter()-start
    print(TAG+"_FROZEN", side, elapsed, parameters, flush=True)
    panels = evaluate(project, side, out, stack, gate, frame, batch, nets)
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, train=len(ids), steps=STEPS, seed=SEED, primary=PRIMARY, methods=VARIANTS,
        history=history, params=parameters, radius=RADIUS, archive_seed=a.SEED,
        additional_draws=[6, 7, 8], hold=[450]*len(panels), panels=panels,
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
