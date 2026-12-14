"""Train a new synchronizer and two independent raw-IQ restoration paths, without an endpoint."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_carrier_frames as c
from .pawr_split_adapter_swap import classify_matches, contrast

h, q, d, u, r = c.h, c.q, c.d, c.u, c.r
sync = h.weak.sync
TAG = "PAWR_DIRECT_INVERSE"
SEED = 2026122393
STEPS, SYNC_STEPS = 5200, 2600
VARIANTS = ("joint", "separated", "coupled")
ACTIONS = ("full", "channel", "noise", "natural_channel", "equal_channel", "equal_noise")
CONTROLS = ("raw", "native", "pawr", "v17", "sync")
TAPS = 13


def shifted(y, lag):
    return sync.shift(y, lag, complete=True)


def aligned(clean, signal):
    dot = (clean.conj()*signal).mean(-1, True)
    return clean*(dot/dot.abs().clamp_min(1.e-10))*(r.rms(signal)/r.rms(clean))


class Acquisition(nn.Module):
    """Predict one packet delay and a clean bypass from observed IQ alone."""
    def __init__(self):
        super().__init__()
        self.net = sync.Timing()
        self.net.out[-1] = nn.Linear(160, 2*sync.SPAN+2)

    def forward(self, y):
        values = self.net(y)
        return values[:, :-1], values[:, -1]

    def apply_to(self, y):
        lag, score = self(y)
        active = score >= 0.
        delay = (lag.argmax(1)-sync.SPAN)*active.long()
        return shifted(y, delay), delay, active


def adjacent(x, lag):
    return torch.cat((x[:, :1].expand(-1, lag), x[:, :-lag]), -1)


class ChannelPath(nn.Module):
    """Identify time-varying FIR coefficients from phase-invariant temporal features."""
    def __init__(self):
        super().__init__()
        self.encoder = sync.base.stack(14, 48, (1, 2, 4, 8))
        self.decoder = nn.Sequential(nn.Conv1d(96, 64, 3, padding=1), nn.SiLU(),
                                     nn.Conv1d(64, TAPS*2, 1))
        nn.init.zeros_(self.decoder[-1].bias)
        nn.init.normal_(self.decoder[-1].weight, std=.012)

    def forward(self, y):
        z = y/r.rms(y)
        features = [z.abs(), (z-adjacent(z, 1)).abs()]
        for k in (1, 2, 4, 8, 16, 32):
            corr = z*adjacent(z, k).conj()
            features.extend((corr.real.asinh(), corr.imag.asinh()))
        x = self.encoder(torch.stack(features, 1))
        # Local coefficients respond more slowly than the observed samples.
        local = F.avg_pool1d(x, 16, stride=16)
        global_state = local.mean(-1, True).expand_as(local)
        taps = self.decoder(torch.cat((local, global_state), 1))
        re, im = F.interpolate(taps, size=y.shape[-1], mode="linear", align_corners=False).chunk(2, 1)
        return .25*torch.complex(re, im).transpose(1, 2)

    @staticmethod
    def correction(value, taps):
        span = TAPS//2
        values = F.pad(value[:, None], (span, span), mode="reflect")[:, 0].unfold(-1, TAPS, 1)
        return (values*taps).sum(-1)


def analysis(z):
    length = min(256, z.shape[-1]//4)
    hop = length//2
    weights = torch.sin(torch.pi*(torch.arange(length, device=z.device)+.5)/length)
    x = F.pad(z[:, None], (hop, hop), mode="reflect")[:, 0].unfold(-1, length, hop)
    return torch.fft.fft(x*weights, norm="ortho"), weights


def synthesis(spectrum, weights):
    z = torch.fft.ifft(spectrum, norm="ortho")*weights
    half = weights.numel()//2
    return (z[:, :-1, half:]+z[:, 1:, :half]).flatten(1)


class NoisePath(nn.Module):
    """Estimate an additive correction with overlapping real spectral gains."""
    def __init__(self):
        super().__init__()
        self.encoder = sync.base.stack(7, 40, (1, 2, 4), periodic=True)
        self.out = nn.Sequential(nn.Conv1d(80, 32, 1), nn.SiLU(), nn.Conv1d(32, 1, 1))
        nn.init.zeros_(self.out[-1].bias)
        nn.init.normal_(self.out[-1].weight, std=.012)

    def forward(self, y):
        scale = r.rms(y)
        spec, weights = analysis(y/scale)
        n, windows, width = spec.shape
        amp = spec.abs()
        level = amp.log1p()
        previous = torch.cat((spec[:, :1], spec[:, :-1]), 1)
        phase = spec*previous.conj()/(.01+amp*previous.abs())
        fields = torch.stack((level, (amp+.01).log(), level-level.mean(-1, True),
                              level-level.mean(1, True), phase.real, phase.imag,
                              r.rms(spec).expand_as(amp)), 2)
        z = self.encoder(fields.flatten(0, 1)).view(n, windows, 40, width)
        features = torch.cat((z, z.mean(1, True).expand_as(z)), 2).flatten(0, 1)
        mask = self.out(features).view(n, windows, width).tanh()
        return synthesis(spec*mask, weights)*scale


def at_dose(value, amount):
    scale = value.abs().square().mean(-1, True).sqrt()
    return value*(amount/scale.clamp_min(1.e-9))


class DirectInverse(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in VARIANTS:
            raise ValueError("Unknown inverse")
        self.mode = mode
        self.channel = ChannelPath()
        self.noise = NoisePath()

    def forward(self, y):
        # Both analyses run on y. The coupled model applies the predicted filter to y + n.
        taps = self.channel(y)
        n = self.noise(y)
        a = self.channel.correction(y+n if self.mode == "coupled" else y, taps)
        return a, n, taps

    def interventions(self, y, active):
        a, n, taps = self(y)
        single = self.channel.correction(y, taps)
        amount = (a+n).abs().square().mean(-1, True).sqrt()
        changes = torch.stack((a+n, single, n, a, at_dose(single, amount), at_dose(n, amount)), 1)
        updates = changes*active[:, None, None]
        return y[:, None]+updates, updates


def loss(model, y, signal, target):
    a, n, _ = model(y)
    return paired_objective(a, n, y, signal, target, model.mode != "joint")


def paired_objective(a, n, y, signal, target, separate):
    scale = r.rms(y)
    def energy(err):
        return (err/scale).abs().square().mean()
    wave = y+n+a
    # Preserve local power and lagged complex correlation while fitting the full packet.
    z, x = [h.window(t/scale) for t in (wave, target)]
    shape = (r.rms(z)-r.rms(x)).square().mean()
    for delay in (1, 4):
        def corr(w):
            return (w[..., delay:]*w[..., :-delay].conj()).mean(-1)
        shape = shape+.25*(corr(z)-corr(x)).abs().square().mean()
    joint = energy(wave-target)+.15*shape
    attribution = energy(n-(signal-y))+energy(a-(target-signal))
    return joint+(.6 if separate else 0.)*attribution


def training_views(project, side, bank, ids):
    # Independent second channel realization. Only the existing waveform training role is read.
    yield from r.trace.trace_views(project, side, bank, ids)
    api = q.prior.prev.replay
    clean = bank["clean"][ids.tolist()]
    order = np.random.default_rng(SEED).permutation(np.resize(np.arange(3), len(ids)))
    sim = (api.archive_channel(project/"releases"/api.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py")
           if side == "wisig" else None)
    for offset in (1, 4):
        obs, base = [], []
        for j, i in enumerate(ids.tolist()):
            iq = np.asarray(clean[j].tolist(), dtype=np.complex64)
            session = "source-u-"+str(int(bank["source_group_rows"][i]))
            name = q.dual.bench.SCENES[order[j]+offset]
            if side == "wisig":
                source = int(bank["physical_u_rows"][i])
                y, s = api.replay_wisig(iq, session, "fit", f"inverse-{SEED}-{source}", name, sim)
            else:
                y, s = api.replay_lora(iq, session, 310000000+i, name)
            obs.append(np.asarray(y, dtype=np.complex64))
            base.append(np.asarray(s, dtype=np.complex64))
        yield q.dual.io.arr_tensor(np.stack(obs), "cpu"), q.dual.io.arr_tensor(np.stack(base), "cpu"), clean


def collect(project, side):
    bank, ids, _, _, _ = h.weak.roles(project, side)
    views, bases, labels, stats = [], [], [], []
    for i, (y, s, x) in enumerate(training_views(project, side, bank, ids)):
        if i == 0:
            clean = x
        if not torch.equal(x, clean) or not (y.shape == x.shape == s.shape) or len(y) != 1800:
            raise ValueError("Changed physical pairs")
        # Use the known noiseless counterpart for timing labels during training only.
        lag = torch.cat([sync.peak_lag(a.cuda(), b.cuda())[0].cpu()
                         for a, b in zip(s.split(48), x.split(48), strict=True)])
        views.append(y)
        bases.append(s)
        labels.append(lag)
        stats.append(dict(view=i, zero=int((lag == 0).sum()), mode=int(lag.mode().values), pairs=len(x)))
        print(TAG+"_PAIRS", side, i, stats[-1], flush=True)
    if len(views) != 5 or stats[0]["zero"] != 1800:
        raise ValueError("Missing clean or second channel draw")
    return clean, torch.cat(views), torch.cat(bases), torch.cat(labels), stats


def train_timer(data):
    _, y, _, lag, _ = data
    torch.manual_seed(SEED)
    timer = Acquisition().cuda()
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(timer.parameters(), lr=.0008, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, SYNC_STEPS, eta_min=1.e-5)
    for step in range(1, SYNC_STEPS+1):
        idx = torch.randint(len(y), (48,), generator=rng)
        z = y[idx].cuda()
        labels = lag[idx].cuda()
        active = (idx >= 1800).cuda()
        if step % 5 == 0:
            extra = torch.randint(-8, 9, (len(z),), generator=rng).cuda()*active
            extra = (labels+extra).clamp(-sync.SPAN, sync.SPAN)-labels
            z = sync.shift(z, -extra, complete=False)
            labels = labels+extra
        logits, score = timer(z)
        value = F.cross_entropy(logits, labels+sync.SPAN, label_smoothing=.005)
        value = value+.5*F.binary_cross_entropy_with_logits(score, active.float())
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(timer.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 650 == 0:
            print(TAG+"_SYNC", step, float(value.detach()), flush=True)
    return timer.eval().requires_grad_(False)


@torch.no_grad()
def cache(data, timer):
    clean, y, signals, labels, _ = data
    blocks = []
    for off in range(0, len(y), 32):
        raw = y[off:off+32].cuda()
        corrected, delay, active = timer.apply_to(raw)
        signal = shifted(signals[off:off+32].cuda(), delay)
        target = aligned(clean[torch.arange(off, off+len(raw)) % len(clean)].cuda(), signal)
        blocks.append(tuple(x.cpu() for x in (corrected, signal, target, delay, active)))
    x, s, t, lag, enabled = [torch.cat(k) for k in zip(*blocks, strict=True)]
    return (x, s, t), dict(lag_correct=int((lag == labels).sum()), clean_active=int(enabled[:1800].sum()),
                           disturbed_active=int(enabled[1800:].sum()))


def fit(values, mode, count, network=DirectInverse, criterion=loss, tag=TAG):
    torch.manual_seed(SEED)
    net = network(mode).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1.e-5)
    rng = torch.Generator().manual_seed(SEED)
    history = []
    for step in range(1, STEPS+1):
        idx = torch.randint(len(values[0]), (count,), generator=rng)
        y, s, t = [x.index_select(0, idx).cuda() for x in values]
        # Rotate the known noise residual without changing the signal or the target.
        phase = torch.rand((count, 1), generator=rng)*2*torch.pi
        y = s+(y-s)*torch.polar(torch.ones_like(phase), phase).to(y.device)
        value = criterion(net, y, s, t)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (1, 1300, 2600, 3900, STEPS):
            history.append((step, float(value.detach())))
            print(tag+"_FIT", mode, *history[-1], flush=True)
    return net.eval().requires_grad_(False), history


def eval_pairs(project, side, bank, rows):
    """Same seed and severity schedule as draw_views, retaining s only for post-output errors."""
    api = q.prior.prev.replay
    clean = bank["clean"][rows.tolist()]
    yield clean, clean
    sim = (api.archive_channel(project/"releases"/api.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py")
           if side == "wisig" else None)
    order = np.random.default_rng(h.a.SEED).permutation(np.tile(np.arange(3), len(rows)//3))
    for draw in (18, 19, 20, 33, 34, 35):
        for offset in (1, 4):
            samples, base = [], []
            for i, row in enumerate(rows.tolist()):
                x = np.asarray(clean[i].tolist(), dtype=np.complex64)
                group = "source-u-"+str(int(bank["source_group_rows"][row]))
                identity = int(bank["physical_u_rows"][row])
                env = q.dual.bench.SCENES[offset+order[i]]
                if side == "wisig":
                    y, z = api.replay_wisig(x, group, "fit", f"tilt-{h.a.SEED}-{draw}-{identity}", env, sim)
                else:
                    y, z = api.replay_lora(x, group, 210300000+1000000*draw+identity, env)
                samples.append(np.asarray(y, dtype=np.complex64))
                base.append(np.asarray(z, dtype=np.complex64))
            yield q.dual.io.arr_tensor(np.stack(samples), "cpu"), q.dual.io.arr_tensor(np.stack(base), "cpu")


def recover(y, timer, nets):
    z, lag, active = timer.apply_to(y)
    wave, updates = zip(*(model.interventions(z, active) for model in nets), strict=True)
    return z, lag, active, torch.stack(wave, 1), torch.stack(updates, 1)


def diagnostic(z, lag, updates, ideal_signal, clean):
    # These arrays are downstream of predictions. They never enter the recovery network.
    s = shifted(ideal_signal, lag)
    t = aligned(clean, s)
    target_a, target_n = (t-s)[:, None], (s-z)[:, None]
    def energy(x):
        return ((x/r.rms(z)[:, None]).abs().square()).mean(-1)
    a, n, correction = updates[:, :, 3], updates[:, :, 2], updates[:, :, 0]
    values = []
    for target, update in ((target_a, a), (target_n, n), (target_a+target_n, correction)):
        values.extend((energy(target).expand(-1, updates.shape[1]), energy(target-update), energy(update)))
    return torch.stack(values, -1)


def compare(fixed, hits, geometry, enabled, lag, variants=VARIANTS):
    controls = dict(zip(CONTROLS, fixed.unbind(-1), strict=True))
    result = dict(rows=enabled.numel(), active=int(enabled.sum()), shifted=int((lag != 0).sum()),
                  controls={k: int(x.sum()) for k, x in controls.items()}, methods={})
    for j, name in enumerate(variants):
        values = dict(zip(ACTIONS, hits[..., j, :].unbind(-1), strict=True))
        full = values["full"]
        x = dict(count=int(full.sum()), **{k: contrast(full, ref) for k, ref in controls.items()})
        for label, fields in (("natural", ("noise", "natural_channel")),
                              ("matched", ("equal_noise", "equal_channel")),
                              ("recompute", ("noise", "channel"))):
            x[label] = [contrast(full, values[k]) for k in fields]
        x["individual"] = {k: int(z.sum()) for k, z in values.items()}
        x["new"] = int((full & ~controls["native"] & ~controls["pawr"]).sum())
        x["hurt"] = int((~full & controls["native"] & controls["pawr"]).sum())
        x["geometry"] = geometry[..., j, :].double().sum((0, 1)).tolist()
        result["methods"][name] = x
    return result


@torch.no_grad()
def evaluation(project, side, out, timer, nets, variants=VARIANTS, tag=TAG):
    # All previous checkpoints are read only by the external benchmark.
    stack, gates = u.study.load(project, side)
    parent = c.b.frozen(project, side)
    frame = d.old.p.s.parent_models(project, side)
    prior = d.f.load_parent(project, side)
    risk = h.z.frozen_risk(project, side)
    route = d.old.p.comparator(project, side)
    gate2 = d.pc.load_gate(project, side)
    control = q.compact.teacher(project, side)
    reader = q.dual.identity.reader(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    batch = 48 if side == "wisig" else 16

    def block(y, noiseless, truth):
        z, lag, active, wave, updates = recover(y, timer, nets)
        data = d.r.grid(y, stack, gates[2], prior, frame)
        predicted = d.old.routes(data, route, risk)[:, d.old.ROUTES.index(d.old.PRIMARY)]
        choice = d.pc.shifted_reference(data, predicted, gate2)
        ref = u.at(data["pair"], choice)
        paths = [c.v.role_updates(data, k, *parent)[0][:, 1] for k in (0, 1)]
        v17 = ref + d.select_role(tuple(paths), choice).sum(2).flatten(-2)
        v17 = torch.where(data["eligible"][:, None], v17, y)
        raw = q.compact.forward(*control, y)
        base = torch.cat((data["raw"], raw[:, None]), 1)
        base_ids = q.study.classified(reader, base, batch, classes).argmax(2)
        comparisons = torch.stack((y, v17, z), 1)
        bundle = torch.cat((comparisons, wave.flatten(1, 2)), 1)
        ids = q.study.classified(reader, bundle, batch, classes).argmax(2)
        fixed = torch.stack((ids[:, 0], base_ids[:, 0 if side == "wisig" else 1], base_ids[:, 2],
                             ids[:, 1], ids[:, 2]), 1)
        geo = diagnostic(z, lag, updates, noiseless, truth)
        if not torch.isfinite(geo).all():
            raise ValueError("Invalid restoration measurements")
        return fixed, ids[:, 3:], geo, active, lag

    bank, rows = next(iter(h.a.panels(project, side)))
    record = []
    for i, (y, s) in enumerate(eval_pairs(project, side, bank, rows)):
        if i == 0:
            clean = y
            original = torch.cat([reader(w.cuda()).argmax(1).cpu() for w in clean.split(batch)])
        chunks = [tuple(z.cpu() for z in block(x.cuda(), noiseless.cuda(), target.cuda()))
                  for x, noiseless, target in zip(y.split(batch), s.split(batch), clean.split(batch), strict=True)]
        result = [torch.cat(t) for t in zip(*chunks, strict=True)]
        result[0] = classify_matches(result[0], original)
        result[1] = classify_matches(result[1], original).unflatten(1, (len(variants), len(ACTIONS)))
        record.append(tuple(result))
        print(tag+"_VIEW", side, i, len(y), flush=True)
    fields = [torch.stack(z) for z in zip(*record, strict=True)]
    fixed, hits, geo, active, lag = fields
    if hits.shape != (13, 450, len(variants), len(ACTIONS)):
        raise ValueError("Missing intervention outputs")
    q.compact.save(out/"interventions.pt", dict(side=side, seed=SEED, names=variants, actions=ACTIONS,
                   controls=CONTROLS, fixed=fixed, hits=hits, geometry=geo, active=active, lag=lag))
    return {name: compare(*(t[section] for t in fields), variants=variants) for name, section in
            (("clean", slice(1)), ("prior", slice(1, 7)), ("redraw", slice(7, 13)))}


def run(project, side, out, *, variants=VARIANTS, network=DirectInverse, criterion=loss, tag=TAG):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    with torch.no_grad():
        # Real checkpoints only for non-query environment check and later comparisons.
        stack, gates = u.study.load(project, side)
        u.smoke(side, stack, gates[2])
        del stack, gates
        y = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        trial = recover(y, Acquisition().cuda(), [network(k).cuda() for k in variants])
        if not all(torch.isfinite(z).all() for z in trial):
            raise ValueError("Nonfinite raw-IQ trial")
        print(tag+"_NO_QUERY_PASS", side, flush=True)
    data = collect(project, side)
    stats = data[-1]
    timer = train_timer(data)
    q.compact.save(out/"acquisition.pt", dict(side=side, seed=SEED, steps=SYNC_STEPS,
                                             train=1800, state=timer.state_dict()))
    values, fit_summary = cache(data, timer)
    del data
    nets, history = [], {}
    for key in variants:
        net, trace = fit(values, key, 32 if side == "wisig" else 8, network, criterion, tag)
        history[key] = trace
        nets.append(net)
        q.compact.save(out/f"{key}.pt", dict(side=side, seed=SEED, steps=STEPS,
                                             train=1800, mode=key, state=net.state_dict()))
    del values
    elapsed = time.perf_counter()-start
    params = {k: sum(x.numel() for x in net.parameters()) for k, net in
              (("sync", timer), ("channel", nets[0].channel), ("noise", nets[0].noise))}
    if network is not DirectInverse:
        params["total"] = {key: params["sync"]+sum(z.numel() for z in net.parameters())
                           for key, net in zip(variants, nets, strict=True)}
    print(tag+"_FROZEN", side, elapsed, params, flush=True)
    results = evaluation(project, side, out, timer, nets, variants, tag)
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, seed=SEED, train=1800, steps=STEPS, sync_steps=SYNC_STEPS, methods=variants,
        primary=variants[-1], hold=[450], archive_seed=h.a.SEED, prior_draws=[18, 19, 20],
        additional_draws=[33, 34, 35], results=results, training_views=stats, params=params,
        sync_fit=fit_summary, history=history, training_seconds=elapsed,
        elapsed_seconds=time.perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))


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
