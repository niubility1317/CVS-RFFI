"""Same-packet symmetry responses of both complete estimators, plus learned joint repair."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_local_tangents as t
from .pawr_split_adapter_swap import classify_matches, contrast

m, b, v, p, h, q, u, d, r = t.m, t.b, t.v, t.p, t.h, t.q, t.u, t.d, t.r
PARENT = b.PARENT
SEED, STEPS = 2026122433, 3200
TAG = "PAWR_SYMMETRY"
VARIANTS = ("delay", "carrier", "field", "protected")
ACTIONS = (*m.ACTIONS, "invert_d", "invert_g", "invert_both", "fourfold")
DOSE = .003
PROBES = (.003, .012)
TURNS = (.5, -.5)


class FixedLag:
    def __init__(self, delay):
        self.delay = delay

    def predict(self, y):
        if len(y) != len(self.delay):
            raise ValueError("Clock and observation batches differ")
        return self.delay


def shift(x, amount):
    # Reflect at observed boundaries to keep opposite ends of the packet apart.
    n = x.shape[-1]
    extended = F.pad(x.reshape(-1, 1, n), (64, 64), mode="reflect")
    f = torch.fft.fftfreq(extended.shape[-1], device=x.device, dtype=x.real.dtype)
    z = torch.fft.ifft(torch.fft.fft(extended)*torch.exp(-2j*torch.pi*amount*f))
    return z[..., 64:64+n].reshape_as(x)


def carrier(x, lag):
    n = x.shape[-1]
    time_axis = (torch.arange(n, device=x.device)[None]+lag[:, None]-(n-1)*.5)/n
    return torch.exp(1j*torch.pi*(.35+.5*time_axis))


def register(value, reference):
    corr = (value.conj()*reference).mean(-1, True)
    phase = corr/corr.abs().clamp_min(1.e-10)
    return value*phase*(r.rms(reference)/r.rms(value))


@torch.no_grad()
def orbit(y, states, stack):
    """Every response uses the same observed clock. No cross-packet reference or classifier."""
    lag = stack[1].predict(y)
    lock = FixedLag(lag)
    initial = states[:, (2, 4)]
    waves = []
    for amount in TURNS:
        alt = shift(y, amount)
        _, _, result, _ = h.weak.stages(stack[0], lock, alt)
        undo = shift(result[:, (2, 4)], -amount)
        waves.append(register(undo, initial)-initial)
    input_phase = carrier(y, torch.zeros_like(lag))
    output_phase = carrier(y, lag)[:, None]
    for angle, undo in ((input_phase, output_phase.conj()), (input_phase.conj(), output_phase)):
        _, _, result, _ = h.weak.stages(stack[0], lock, y*angle)
        waves.append(register(result[:, (2, 4)]*undo, initial)-initial)
    a, b0, c, e = waves
    return .5*torch.stack((a+b0, c+e, a-b0, c-e), 2)


class Mixer(nn.Module):
    """Estimate a real-valued mixture over the even and odd branch responses."""
    def __init__(self, spectral):
        super().__init__()
        self.spectral = spectral
        pad = "circular" if spectral else "replicate"
        self.encoder = nn.Sequential(nn.Conv1d(22, 32, 5, padding=2, padding_mode=pad), nn.SiLU(),
                                     nn.Conv1d(32, 32, 5, padding=6, dilation=3, padding_mode=pad), nn.SiLU())
        self.output = nn.Sequential(nn.Conv1d(64, 24, 1), nn.SiLU(), nn.Conv1d(24, 4, 1))

    def forward(self, values):
        if self.spectral:
            values = torch.fft.fft(h.window(values), norm="ortho").transpose(1, 2)
        else:
            values = values[:, None]
        n, count, channels, length = values.shape
        z = values.reshape(n*count, channels, length)
        ref = z[:, :1]
        ratio = z[:, 1:]*ref.conj()/(.02+ref.abs().square()).sqrt()
        cues = torch.cat((z.abs().log1p(), ratio.real.asinh(), ratio.imag.asinh()), 1)
        local = self.encoder(cues)
        if self.spectral:
            group = local.reshape(n, count, 32, length).mean(1, True)
            remote = group.expand(-1, count, -1, -1).reshape_as(local)
        else:
            remote = local.mean(-1, True).expand_as(local)
        weight = self.output(torch.cat((local, remote), 1)).tanh()
        change = (z[:, 4:]*weight).sum(1).reshape(n, count, length)
        if self.spectral:
            change = torch.fft.ifft(change, norm="ortho")
        return change.flatten(1)


class ResponseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.arms = nn.ModuleList((Mixer(False), Mixer(True)))

    def forward(self, states, ref, responses):
        scale = r.rms(ref)
        channels = []
        for arm, net in enumerate(self.arms):
            own = states[:, 1+2*arm:3+2*arm]
            delta = responses[:, arm]
            # Normalize responses softly to avoid amplifying nearly equivariant or silent regions.
            unit = delta/(r.rms(delta)+.008*scale[:, None])
            obs = torch.cat((ref[:, None], states[:, :1], own), 1)/scale[:, None]
            channels.append(net(torch.cat((obs, unit), 1)))
        return p.projector(torch.stack(channels, 1)*.04*scale[:, None], ref)


@torch.no_grad()
def prepare(project, side, bank, ids, stack, batch):
    data, stats = [], []
    for i, (observations, _, clean) in enumerate(r.trace.trace_views(project, side, bank, ids)):
        energies = []
        for x, target in zip(observations.split(batch), clean.split(batch), strict=True):
            y = x.cuda()
            _, _, state, _ = h.weak.stages(*stack[:2], y)
            response = orbit(y, state, stack)
            pair = state[:, (2, 4)]
            aligned = register(target.cuda()[:, None].expand_as(pair), pair)
            desired = p.local_turn(aligned, pair)-pair
            desired = p.projector(desired.unsqueeze(2), pair).squeeze(2)
            if not torch.isfinite(response).all() or not torch.isfinite(desired).all():
                raise ValueError("Unusable symmetry observations")
            energies.append((r.rms(response)/r.rms(pair)[:, :, None]).squeeze(-1).cpu())
            data.append((state.cpu(), response.cpu(), desired.cpu()))
        if len(clean) != 1800:
            raise ValueError("Waveform training group changed")
        stats.append(dict(total=len(clean), relative_rms=torch.cat(energies).mean(0).tolist()))
        print(TAG+"_VIEWS", side, i, len(clean), flush=True)
    if len(stats) != 3:
        raise ValueError("Missing paired observations")
    return tuple(torch.cat(z) for z in zip(*data, strict=True)), stats


def sample(values, count, rng, device="cuda"):
    take = torch.randint(len(values[0]), (count,), generator=rng)
    state, response, target = (x.index_select(0, take).to(device) for x in values)
    ref = state[:, (2, 4)]
    duplicate = lambda x: x[:, None].expand(-1, 2, *x.shape[1:]).flatten(0, 1)
    return duplicate(state), ref.flatten(0, 1), duplicate(response), target.flatten(0, 1)


def fit(values, count):
    torch.manual_seed(SEED)
    net = ResponseNet().cuda()
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=2.e-5)
    history = []
    for step in range(1, STEPS+1):
        x, ref, responses, target = sample(values, count, rng)
        pred = net(x, ref, responses)
        loss = .5*(m.objective(pred, ref, target, "response")+m.objective(pred, ref, target, "detail"))
        loss = loss+.12*t.angular_loss(pred, ref, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step in (1, 800, 1600, 2400, STEPS):
            history.append((step, float(loss.detach())))
            print(TAG+"_FIT", *history[-1], flush=True)
    return net.eval().requires_grad_(False), history


def candidates(data, k, parent, net, responses):
    state, ref = data["t"], data["pair"][:, k]
    previous, single, _, _ = v.role_updates(data, k, *parent)
    control = ref+previous[:, 1].sum(2).flatten(-2)
    legacy = m.normalized(single[:, 1].flip(1))
    aligned = p.projector(responses[:, :, :2].flatten(1, 2), ref).unflatten(1, (2, 2))
    innovations = net(state, ref, responses)
    raw = h.window(torch.cat((aligned, innovations[:, :, None]), 2))
    radius = r.rms(h.window(ref))[:, None, None]
    reliable = r.rms(raw) > .0001*radius
    axes = torch.where(reliable, m.normalized(raw), legacy[:, :, None])
    # Include V17 as an independently scored fourth candidate, not a fixed base direction.
    axes = torch.cat((axes, legacy[:, :, None]), 2)
    features = []
    sections = v.c.sections
    z, obs = sections(ref), sections(state[:, 0])
    for j in (0, 1):
        mid, end = [sections(state[:, key]) for key in (1+2*j, 2+2*j)]
        cues = []
        for i in range(4):
            field = v.c.cues(obs, z, mid, end, sections(axes[:, j, i].flatten(-2)))
            cues.extend((field.mean(1), field.std(1)))
        spectrum = r.rms(h.window(responses[:, j]))/r.rms(h.window(ref))[:, None]
        cues.extend((spectrum.squeeze(-1).mean(-1), spectrum.squeeze(-1).std(-1)))
        features.append(torch.cat(cues, -1))
    return axes, torch.stack(features, 1), control, reliable.squeeze(-1)


def probes(ref, fields):
    # Probe each branch at the full deployment dose and an amplified dose, with opposite signs.
    levels = ref.real.new_tensor([PROBES[0], -PROBES[0], PROBES[1], -PROBES[1]])
    steps = fields*r.rms(h.window(ref))[:, None, None]
    probe = steps.flatten(-2).unsqueeze(-2)*levels[:, None]
    return torch.cat((ref[:, None], ref[:, None]+probe.flatten(1, 3)), 1)


def rewards(logits, pseudo):
    hit, margin = h.weak.labels(logits, pseudo)
    change = (.88*margin/(2.+margin.abs())+.12*hit.float())
    baseline = change[:, :1]
    value = (change[:, 1:]-baseline).unflatten(-1, (2, 4, 2, 2))
    gained = (~hit[:, :1] & hit[:, 1:]).unflatten(-1, (2, 4, 2, 2))
    harmed = (hit[:, :1] & ~hit[:, 1:]).unflatten(-1, (2, 4, 2, 2))
    # Keep gain and harm as separate regressands rather than folding flips into a single label.
    return torch.stack((value, gained.float(), harmed.float()), -1)


@torch.no_grad()
def measure(project, side, bank, rows, stack, gate, prior, frame, parent, net, router, reader, batch):
    folds = d.old.p.s.fit_groups(bank, rows)
    valid = folds >= 0
    if int(valid.sum()) != 960:
        raise ValueError("Unexpected decision role")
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
                choice = t.learned_choice(data, router)
                responses = orbit(y, data["t"], stack)
                pair = [candidates(data, k, parent, net, responses) for k in (0, 1)]
                axes, cues, _, _ = [d.select_role(tuple(z), choice) for z in zip(*pair, strict=True)]
                ref = u.at(data["pair"], choice)
                logits = q.study.classified(reader, probes(ref, axes), batch, classes)
                records.append((cues.cpu(), rewards(logits, pseudo).cpu(),
                                u.at(data["allow"], choice).cpu(), group[use], choice.cpu()))
            print(TAG+"_PROBES", side, draw, env, flush=True)
    return tuple(torch.cat(k) for k in zip(*records, strict=True))


def utilities(value):
    # Last axes: dose, sign, statistic. Average expected benefit per unit RMS.
    score = value[..., 0]+.24*value[..., 1]-.42*value[..., 2]
    return .5*(score[..., 0, :]+score[..., 1, :]*.25)


def fit_gate(values):
    x, y, valid, groups, choices = values
    if (y.shape != (3840, 2, 4, 2, 2, 3) or x.shape[:2] != (3840, 2)
            or not torch.equal(groups[:960].repeat(4), groups)
            or not torch.equal(torch.bincount(groups[:960]), torch.full((4,), 240, dtype=torch.long))
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
        raise ValueError("Invalid decision fold")
    bank = []
    held = torch.empty_like(y)
    for j in (0, 1):
        heads = []
        for fold in range(4):
            use = valid.reshape(2, 1920).all(0) & (groups[:1920] != fold)
            if not use.any():
                raise ValueError("Empty paired decision set")
            def inputs(vv):
                return vv[:, j].reshape(2, 1920, -1)[:, use]
            model = d.r.paired_ridge(inputs(x), inputs(y), 4., False)
            mask = groups == fold
            held[mask, j] = d.r.estimate([model], x[mask, j], False).squeeze(-1).reshape_as(held[mask, j])
            heads.append(model)
        bank.append(heads)
    pred, actual = [utilities(z[valid]) for z in (held, y)]
    p0, q0 = [z[..., 0]-z[..., 1] for z in (pred, actual)]
    corr = (p0*q0).sum(0)/(p0.square().sum(0)*q0.square().sum(0)).sqrt().clamp_min(1.e-12)
    return bank, dict(association=corr.tolist(), valid=int(valid.sum()),
                      refs=torch.bincount(choices[valid], minlength=2).tolist(),
                      gain=y[valid, ..., 1].sum(0).tolist(), harm=y[valid, ..., 2].sum(0).tolist())


def choose(fields, forecasts):
    # B, branch, direction, fold, dose, sign, score target.
    scores = utilities(forecasts)
    mean, sd = scores.mean(3), scores.std(3, unbiased=False)
    safe = mean-.7*sd
    rows = torch.arange(len(fields), device=fields.device)[:, None]
    arms = torch.arange(2, device=fields.device)[None]
    single = fields[:, :, :3]*(1-2*mean[:, :, :3].argmax(-1))[..., None, None]
    best = safe.flatten(-2).argmax(-1)
    selected = fields[rows, arms, best//2]*(1-2*(best%2))[..., None, None]
    return torch.cat((single, selected[:, :, None]), 2).transpose(1, 2), best


def infer(data, choice, parent, net, heads, responses):
    entries = []
    for k in (0, 1):
        axes, cues, old, support = candidates(data, k, parent, net, responses)
        forecasts = torch.stack([d.r.estimate(heads[j], cues[:, j], False) for j in (0, 1)], 1)
        forecasts = forecasts.transpose(-1, -2).reshape(len(choice), 2, 4, 4, 2, 2, 3).transpose(2, 3)
        units, picks = choose(axes, forecasts)
        steps, solos = m.render(units, data["pair"][:, k], data["allow"][:, k])
        entries.append((steps, solos, old, picks, support))
    steps, _, old, picks, support = [d.select_role(tuple(z), choice) for z in zip(*entries, strict=True)]
    ref = u.at(data["pair"], choice)
    active = u.at(data["allow"], choice)
    budget = DOSE*r.rms(h.window(ref))*active[:, None, None]
    measured = r.rms(steps[:, :, (0, 3, 4)])
    error = (measured-budget[:, None, None]).abs().amax((1, 2, 3, 4))
    if error.amax() > 1.e-6:
        raise ValueError("Mismatched control dose")
    endpoints = data["pair"][:, None]+torch.stack((entries[0][1][:, :, 0], entries[1][1][:, :, 1]), 2).flatten(-2)
    waves = torch.cat((ref[:, None, None]+steps.flatten(-2), endpoints), 2)
    if not torch.isfinite(waves).all():
        raise ValueError("Invalid waveforms")
    # Paired diagnostics never feed the decision. Reverse either arm while keeping joint window RMS.
    opposite = steps[:, :, 1]-steps[:, :, 2]
    other = m.normalized(opposite)*budget[:, None]
    full = steps[:, :, 0]
    extra = torch.stack((other, -other, -full, 4.*full), 2)
    if (r.rms(other)-budget[:, None]).abs().amax() > 1.e-6:
        raise ValueError("Opposing signed pair lost its dose")
    waves = torch.cat((waves, ref[:, None, None]+extra.flatten(-2)), 2)
    return waves, old, active, error, picks, support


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
    fresh = h.a.draw_views(project, side, bank, rows, 0, start_draw=42)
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
    router = (d.old.p.comparator(project, side), h.z.frozen_risk(project, side), d.pc.load_gate(project, side))
    test_net = ResponseNet().cuda()
    resp = orbit(fake, data["t"], stack)
    fields, feat, _, _ = candidates(data, 0, parent, test_net, resp)
    trial = probes(data["pair"][:, 0], fields)
    logits = q.study.classified(reader, trial, batch, q.dual.identity.CLASSES_PER_SIDE[side])
    test_y = rewards(logits, torch.zeros(3, device=fake.device, dtype=torch.long))
    if not all(torch.isfinite(z).all() for z in (fields, feat, resp, test_y)):
        raise ValueError("Invalid real checkpoint smoke")
    print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, fit_bank, rows, _ = h.weak.roles(project, side)
    values, stats = prepare(project, side, bank, ids, stack, batch)
    with torch.enable_grad():
        net, history = fit(values, 32 if side == "wisig" else 8)
    del values
    q.compact.save(out/"response.pt", dict(side=side, seed=SEED, train=len(ids), steps=STEPS,
                                           state=net.state_dict()))
    measured = measure(project, side, fit_bank, rows, stack, gate, prior, frame, parent, net, router, reader, batch)
    params, training = fit_gate(measured)
    del measured
    q.compact.save(out/"gate.pt", dict(side=side, parent=PARENT, seed=SEED, fit=960, params=params,
                                       variants=VARIANTS, probe=PROBES, dose=DOSE))
    learned = v.c.deploy([params], "cuda")[0]
    sizes = dict(response=sum(t.numel() for t in net.parameters()),
                 gate=sum(t.numel() for arm in params for member in arm for t in member[2:]))
    elapsed = time.perf_counter()-begin
    print(TAG+"_FROZEN", side, elapsed, sizes, flush=True)
    control = q.compact.teacher(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]

    def block(y):
        data = d.r.grid(y, stack, gate, prior, frame)
        choice = t.learned_choice(data, router)
        ref = u.at(data["pair"], choice)
        response = orbit(y, data["t"], stack)
        tests, v17, active, error, picks, support = infer(data, choice, parent, net, learned, response)
        base_output = q.compact.forward(*control, y)
        fixed = torch.cat((data["raw"], base_output[:, None], ref[:, None], v17[:, None], y[:, None]), 1)
        fixed = q.study.classified(reader, fixed, batch, classes).argmax(2)
        enabled = data["eligible"]
        fixed[:, 3:5] = torch.where(enabled[:, None], fixed[:, 3:5], fixed[:, 5:6])
        guesses = fixed[:, 5:6].expand(-1, len(VARIANTS)*len(ACTIONS)).clone()
        if enabled.any():
            guesses[enabled] = q.study.classified(reader, tests[enabled].flatten(1, 2), batch, classes).argmax(2)
        return fixed, guesses, choice, enabled, active, error, picks, support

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
    fixed, hits, choices, enabled, active, error, picks, support = [torch.stack(z) for z in zip(*record, strict=True)]
    if hits.shape != (13, 450, len(VARIANTS)*len(ACTIONS)) or (active & ~enabled).any():
        raise ValueError("Missing actions or invalid activation")
    hits = hits.unflatten(-1, (len(VARIANTS), len(ACTIONS)))
    q.compact.save(out/"interventions.pt", dict(side=side, seed=SEED, parent=PARENT,
                   names=VARIANTS, actions=ACTIONS, fixed=fixed, hits=hits, choice=choices,
                   enabled=enabled, active=active, picks=picks, support=support))
    results = {}
    for label, region in (("clean", slice(1)), ("prior", slice(1, 7)), ("redraw", slice(7, 13))):
        result = compare(fixed[region], hits[region], side)
        result.update(active=int(active[region].sum()), eligible=int(enabled[region].sum()),
                      references=torch.bincount(choices[region].flatten(), minlength=2).tolist(),
                      dose_error=float(error[region].amax()))
        results[label] = result
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, seed=SEED, parent=PARENT, train=len(ids),
        hold=[450], primary=VARIANTS[-1], archive_seed=h.a.SEED, additional_draws=[42, 43, 44],
        prior_draws=[18, 19, 20], methods=VARIANTS, results=results, fit=960, gate_training=training,
        elapsed_seconds=time.perf_counter()-begin, history=history, training_views=stats, params=sizes,
        steps=STEPS, training_seconds=elapsed, dose=DOSE, probe=PROBES,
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
