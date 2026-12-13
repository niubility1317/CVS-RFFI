"""Separate gain and quadrature restoration in native or tracked local Fourier frames."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_branch_bending as b
from .pawr_split_adapter_swap import classify_matches, contrast

v, h, p, r, d, q, u = b.v, b.h, b.p, b.r, b.d, b.q, b.u
PARENT = b.PARENT
SEED, STEPS = 2026122363, 2400
TAG = "PAWR_CARRIER_FRAMES"
VARIANTS = ("expanded", "stationary", "tracked", "remote")
PRIMARY = "remote"
DOSE = b.DOSE
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "endpoint_d", "endpoint_g",
           "invert_d", "invert_g", "invert_both", "four_full", "four_d", "four_g", "four_both")
MENU = (0, 7, 8, 9)


def carrier(z):
    """Estimate frequency and chirp locally, suppressing estimates with weak phase agreement."""
    n = z.shape[-1]
    prod = z[..., 1:]*z[..., :-1].conj()
    split = n//2-1
    left, right = prod[..., :split].mean(-1, True), prod[..., -split:].mean(-1, True)
    scale = prod.abs().mean(-1, True).clamp_min(1.e-9)
    confidence = ((left.abs()*right.abs()).sqrt()/scale).clamp(max=1.)
    drift = torch.angle(right*left.conj())/(n-split-1)
    t = torch.arange(n, device=z.device, dtype=z.real.dtype)-(n-1)*.5
    freq = torch.angle((prod*torch.exp(-1j*drift*(t[:-1]+.5))).sum(-1, True))
    phase = confidence.square()*(freq*t+.5*drift*t.square())
    return torch.polar(torch.ones_like(phase), -phase)


def remote_weights(x):
    """Require agreement of odd and even samples with the same distant complex rotation."""
    a, b0 = x[..., ::2], x[..., 1::2]
    a, b0 = a/r.rms(a), b0/r.rms(b0)
    ca, cb = [z @ z.mH / z.shape[-1] for z in (a, b0)]
    strength = (ca*cb.conj()).real.clamp(0., 1.)
    loc = torch.arange(x.shape[-2], device=x.device)
    valid = (loc[:, None]-loc[None, :]).abs() >= 2
    prob = (9.*strength).masked_fill(~valid, -torch.inf).softmax(-1)
    return prob*strength.square()


def basis(states, ref, mode):
    scale = r.rms(ref)
    z = h.window(ref/scale)
    angle = carrier(z) if mode != "stationary" else torch.ones_like(z)
    obs = h.window(states/scale[:, None])*angle[:, None]
    spec = torch.fft.fft(obs, norm="ortho")
    key = torch.fft.fft(z*angle, norm="ortho")
    weights = remote_weights(z*angle) if mode == "remote" else None
    return spec, key, angle, weights


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv1d(11, 24, 5, padding=2, padding_mode="circular"), nn.SiLU(),
                                    nn.Conv1d(24, 16, 5, padding=4, dilation=2, padding_mode="circular"), nn.SiLU())
        self.read = nn.Sequential(nn.Conv1d(32, 16, 3, padding=1, padding_mode="circular"), nn.SiLU(),
                                  nn.Conv1d(16, 1, 1))
        nn.init.zeros_(self.read[-1].bias)
        nn.init.normal_(self.read[-1].weight, std=.03)

    def forward(self, spec, key, weights):
        # Three input spectra: observed, own intermediate, own endpoint.
        n, w, length = key.shape
        unit = key/(key.abs().square()+.0025).sqrt()
        delta = spec-key[:, None]
        native = delta*unit[:, None].conj()
        feat = torch.cat((native.real.asinh(), native.imag.asinh(), spec.abs().log1p(),
                          key.abs().log1p()[:, None], r.rms(key).expand_as(key.real)[:, None]), 1)
        local = self.encode(feat.transpose(1, 2).reshape(n*w, 11, length))
        other = torch.zeros_like(local) if weights is None else (
            weights @ local.reshape(n, w, -1)).reshape_as(local)
        return self.read(torch.cat((local, other), 1)).reshape(n, w, length)*.08


class SpectralPair(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in VARIANTS[1:]:
            raise ValueError("Unknown correction frame")
        self.mode = mode
        self.paths = nn.ModuleList((Field(), Field()))

    def directions(self, states, ref):
        return 1j, 1.

    def forward(self, states, ref):
        spec, key, angle, weights = basis(states, ref, self.mode)
        # Real coefficients along i*Z and Z give orthogonal updates under the real IQ inner product.
        axis = key/(key.abs().square()+.0025).sqrt()
        values = []
        directions = self.directions(states, ref)
        for j, head in enumerate(self.paths):
            coeff = head(spec[:, [0, 1+2*j, 2+2*j]], key, weights)
            value = axis*coeff
            # Drop the scalar packet gain/rotation while retaining window-dependent corrections.
            proj = (key.conj()*value).real.mean((-2, -1), keepdim=True)
            value = value-key*(proj/key.abs().square().mean((-2, -1), keepdim=True).clamp_min(1.e-10))
            values.append(value*directions[j])
        updates = torch.fft.ifft(torch.stack(values, 1), norm="ortho")*angle[:, None].conj()
        return updates*r.rms(ref)[:, None, :, None], weights


def objective(pred, ref, err):
    # Error reduction in the current and reversed-noise views. Keep the native packet scale.
    target = h.window(err)
    level = r.rms(h.window(ref)).clamp_min(1.e-6)
    combined = pred.sum(1)
    loss = (combined-target).abs().square().mean(-1, True)
    cost = (loss/(level.square()+r.rms(target).square()+.02*r.rms(ref).square()[:, None])).mean()
    step = b.combine(pred, ref)
    solo = pred*(DOSE*level[:, None]/r.rms(pred))
    waves = torch.cat((solo, step.sum(1, keepdim=True)), 1)
    gain = b.advantage(waves, target[:, None], ref)
    penalty = (-gain).relu().mean()
    return cost+.015*(penalty-gain.mean())


def fit(values, mode, count, network=SpectralPair, tag=TAG):
    torch.manual_seed(SEED)
    net = network(mode).cuda()
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=2.e-5)
    history = []
    for step in range(1, STEPS+1):
        x, ref, terms = p.sample(values, rng, count)
        err = p.projector(terms, ref).sum(-2).flatten(0, 2)
        ref = ref.flatten(0, 2)
        pred, _ = net(x.flatten(0, 2), ref)
        loss = objective(pred, ref, err)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1, 600, 1200, 1800, STEPS):
            history.append([step, float(loss.detach())])
            print(tag+"_FIT", mode, *history[-1], flush=True)
    return net.eval().requires_grad_(False), history


def role(data, k, models):
    parent, nets = models
    base, rem, _, _ = v.role_updates(data, k, *parent)
    ref = data["pair"][:, k]
    allowed = data["allow"][:, k, None, None, None]
    parts = [base[:, 1, :, 2:].transpose(1, 2)]
    alone = [rem[:, 1].flip(1)]
    attention = ref.real.new_zeros(len(ref), 2)
    for net in nets:
        raw, weights = net(data["t"], ref)
        parts.append(b.combine(raw, ref)*allowed)
        alone.append(raw*(DOSE*r.rms(h.window(ref))[:, None]/r.rms(raw))*allowed)
        if weights is not None:
            mass = weights.sum(-1)
            attention = torch.stack((mass.mean(-1), (mass > .1).float().mean(-1)), 1)
    return torch.stack(parts, 1), torch.stack(alone, 1), attention


def predict(data, choice, models):
    both = [role(data, k, models) for k in (0, 1)]
    parts, solo, attention = [d.select_role(tuple(x), choice) for x in zip(*both, strict=True)]
    pair = data["pair"]
    ref = u.at(pair, choice)
    active = u.at(data["allow"], choice)
    level = DOSE*r.rms(h.window(ref))*active[:, None, None]
    first, second = parts.unbind(2)
    full = first+second
    opposing = second-first
    opposing = opposing*(level[:, None]/r.rms(opposing))
    signs = torch.stack((full, opposing, -opposing, -full), 2)
    check = torch.cat((signs, solo), 2)
    error = (r.rms(check)-level[:, None, None]).abs().amax((1, 2, 3, 4))
    if error.amax() > 1.e-6:
        raise ValueError("Different signed or solo dose")
    # Each frequency frame is unitary in its window. Assess realized rather than requested energies.
    energies = (r.rms(parts)/r.rms(h.window(ref))[:, None, None]).mean((-2, -1))
    cosine = b.product(first, second)/(r.rms(first)*r.rms(second))
    if cosine[:, 1:].abs().amax() > 1.e-3:
        raise ValueError("Spectral paths overlap")
    endpoints = pair[:, None]+torch.stack((both[0][1][:, :, 0], both[1][1][:, :, 1]), 2).flatten(-2)
    steps = torch.stack((full, second, first, solo[:, :, 1], solo[:, :, 0]), 2)
    alt = torch.cat((signs[:, :, 1:], 4.*signs), 2)
    waves = torch.cat((ref[:, None, None]+steps.flatten(-2), endpoints,
                       ref[:, None, None]+alt.flatten(-2)), 2)
    return waves, error, attention, energies


def compare(fixed, hits, side, variants=VARIANTS):
    native, pawr, ref = fixed[..., 0 if side == "wisig" else 1], fixed[..., 2], fixed[..., 3]
    controls = dict(native=native, pawr=pawr, reference=ref, v17=hits[..., 0, 0])
    result = dict(rows=ref.numel(), controls={k: int(x.sum()) for k, x in controls.items()}, methods={})
    for j, key in enumerate(variants):
        wave = hits[..., j, :]
        full = wave[..., 0]
        table = dict(count=int(full.sum()), **{k: contrast(full, x) for k, x in controls.items()})
        for kind, indices in (("natural", (1, 2)), ("matched", (3, 4)), ("whole", (6, 5))):
            table[kind] = [contrast(full, wave[..., i]) for i in indices]
        for name, cols in (("nominal", MENU), ("large", (10, 11, 12, 13))):
            possible = wave[..., list(cols)].any(-1)
            parent = hits[..., 0, list(cols)].any(-1)
            row = dict(upper=int(possible.sum()), added=int((possible & ~parent).sum()),
                       missed=int((~possible & parent).sum()),
                       new_both=int((possible & ~parent & ~native & ~pawr).sum()),
                       both_harmed=int((~possible & parent & native & pawr).sum()))
            table[name] = row
        result["methods"][key] = table
    return result


def views(project, side, bank, rows):
    prior = h.a.draw_views(project, side, bank, rows, 0, start_draw=18)
    fresh = h.a.draw_views(project, side, bank, rows, 0, start_draw=27)
    clean = next(prior)
    if not torch.equal(next(fresh), clean):
        raise ValueError("Different physical packets")
    yield clean
    yield from prior
    yield from fresh


@torch.no_grad()
def run(project, side, out, *, network=SpectralPair, variants=VARIANTS, tag=TAG, measure_angle=False):
    begin = time.perf_counter()
    torch.manual_seed(SEED)
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 16
    u.smoke(side, stack, gate)
    parent = b.frozen(project, side)
    frame = d.old.p.s.parent_models(project, side)
    prior = d.f.load_parent(project, side)
    fake = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
    data = d.r.grid(fake, stack, gate, prior, frame)
    if not torch.equal(data["t"][:, (2, 4)], data["pair"]):
        raise ValueError("Changed branch order")
    trial = predict(data, torch.tensor([0, 1, 0], device=fake.device),
                    (parent, [network(k).cuda() for k in variants[1:]]))
    if trial[0].shape[1:3] != (4, 14) or not all(torch.isfinite(z).all() for z in trial):
        raise ValueError("Invalid spectral replay")
    print(tag+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, _, _, _ = h.weak.roles(project, side)
    values, stats = r.prepare(project, side, bank, ids, stack, batch)
    nets, history = [], {}
    with torch.enable_grad():
        for kind in variants[1:]:
            model, log = fit(values, kind, 24 if side == "wisig" else 6, network, tag)
            nets.append(model)
            history[kind] = log
            q.compact.save(out/f"{kind}.pt", dict(side=side, mode=kind, seed=SEED, train=len(ids),
                                                 steps=STEPS, state=model.state_dict()))
    del values
    models = parent, nets
    elapsed = time.perf_counter()-begin
    sizes = {key: sum(x.numel() for x in net.parameters()) for key, net in zip(variants[1:], nets, strict=True)}
    params = sizes if measure_angle else sizes[variants[1]]
    print(tag+"_FROZEN", side, elapsed, params, flush=True)
    risk = h.z.frozen_risk(project, side)
    route = d.old.p.comparator(project, side)
    gate2 = d.pc.load_gate(project, side)
    control = q.compact.teacher(project, side)
    reader = q.dual.identity.reader(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]

    def block(y):
        data = d.r.grid(y, stack, gate, prior, frame)
        predicted = d.old.routes(data, route, risk)[:, d.old.ROUTES.index(d.old.PRIMARY)]
        choice = d.pc.shifted_reference(data, predicted, gate2)
        ref = u.at(data["pair"], choice)
        enabled, active = data["eligible"], u.at(data["allow"], choice)
        tests, error, attention, energy = predict(data, choice, models)
        if measure_angle:
            attention = nets[-1].angle(data["t"], ref).reshape(-1).rad2deg()
        base = q.compact.forward(*control, y)
        fixed = torch.cat((data["raw"], base[:, None]), 1)
        fixed = q.study.classified(reader, fixed, batch, classes).argmax(2)
        probes = torch.cat((ref[:, None], tests.flatten(1, 2)), 1)
        guesses = torch.empty(probes.shape[:2], device=y.device, dtype=torch.long)
        if enabled.any():
            guesses[enabled] = q.study.classified(reader, probes[enabled], batch, classes).argmax(2)
        if (~enabled).any():
            guesses[~enabled] = reader(y[~enabled]).argmax(1)[:, None]
        outcomes = guesses[:, 1:]
        return torch.cat((fixed, guesses[:, :1]), 1), outcomes, choice, enabled, active, error, attention, energy

    bank, rows = next(iter(h.a.panels(project, side)))
    record = []
    for i, wave in enumerate(views(project, side, bank, rows)):
        if not i:
            original = torch.cat([reader(w.cuda()).argmax(1).cpu() for w in wave.split(batch)])
        chunks = [tuple(t.cpu() for t in block(w.cuda())) for w in wave.split(batch)]
        result = [torch.cat(v) for v in zip(*chunks, strict=True)]
        result[0] = classify_matches(result[0], original)
        result[1] = classify_matches(result[1], original)
        record.append(tuple(result))
        print(tag+"_VIEW", side, i, len(wave), flush=True)
    fixed, hits, choices, enabled, active, error, attention, energy = [
        torch.stack(vs) for vs in zip(*record, strict=True)]
    if hits.shape != (13, 450, len(variants)*len(ACTIONS)):
        raise ValueError("Missing matched actions")
    hits = hits.unflatten(-1, (len(variants), len(ACTIONS)))
    q.compact.save(out/"interventions.pt", dict(side=side, seed=SEED, parent=PARENT,
                   names=variants, actions=ACTIONS, fixed=fixed, hits=hits, choice=choices,
                   enabled=enabled, active=active, energy=energy,
                   **{("angle" if measure_angle else "attention"): attention}))
    results = {}
    for label, region in (("clean", slice(1)), ("prior", slice(1, 7)), ("redraw", slice(7, 13))):
        results[label] = compare(fixed[region], hits[region], side, variants)
        valid = active[region]
        results[label].update(active=int(valid.sum()), dose_error=float(error[region].amax()),
                              references=torch.bincount(choices[region].flatten(), minlength=2).tolist(),
                              energies=energy[region][valid].mean(0).tolist() if valid.any() else None)
        obs = attention[region][valid]
        if measure_angle:
            results[label]["degrees"] = torch.quantile(obs, torch.tensor([.1, .5, .9])).tolist() if len(obs) else None
        else:
            results[label]["remote_weight"] = obs.mean(0).tolist() if len(obs) else None
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, seed=SEED, parent=PARENT, train=len(ids),
        hold=[450], primary=variants[-1], archive_seed=h.a.SEED, additional_draws=[27, 28, 29], prior_draws=[18, 19, 20],
        methods=variants, results=results, elapsed_seconds=time.perf_counter()-begin, history=history,
        training_views=stats, params=params, steps=STEPS, training_seconds=elapsed, dose=DOSE,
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
