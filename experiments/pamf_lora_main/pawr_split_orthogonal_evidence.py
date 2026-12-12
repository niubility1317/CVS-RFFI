"""Train symmetric conditional innovations, then audit equal input and output power."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_upstream_repeat as repeat


study, parent, q = repeat.study, repeat.parent, repeat.q
previous, power, rms, unit = study.previous, study.power, study.rms, study.unit
SEED = 2026121913
BRANCH_STEPS, BLEND_STEPS = 1350, 1450
PARENT = repeat.PARENT
TAG = "PAWR_ORTHOGONAL_EVIDENCE"
METHODS = ("reliability", "orthogonal_frame", "orthogonal_band", "positive_band")
DOSES = (.25, .50)
LEVELS = ("refit", "matched")
TRACE = ("dura", "gain", *METHODS)
DIAGNOSTIC = ("input_dose", "output_dose", "noise_reduction", "noise_orthogonal", "native_margin", "margin_change")


def split_spectrum(x, whole):
    width = x.shape[-1] if whole else min(32, x.shape[-1]//8)
    return x.unflatten(-1, (-1, width))


def mean_product(x, y):
    return (x*y.conj()).mean(-1)


def unique(x, given):
    """Remove only the signed parallel component in the real IQ inner product."""
    coefficient = mean_product(x, given).real / power(given).clamp_min(1e-15)
    return x - coefficient[..., None]*given


def features(y, z):
    relative = mean_product(unit(z), unit(y))
    other = parent.cross.other_mean(z, 1)
    left = z.roll(1, 2)
    a = mean_product(unit(z), unit(other))
    b = mean_product(unit(z), unit(left))
    p, s = rms(z), rms(y)
    return torch.stack(((p*50).log1p(), (p/s.clamp_min(.01)).log1p(), s.log1p(),
                        relative.real, relative.imag, a.real, a.imag, b.real, b.imag,
                        (z.abs().amax(-1)/p.clamp_min(1e-7)).log1p(),
                        previous.corr(y, parent.cross.other_mean(y, 1)),
                        (rms(other)*50).log1p()), -1).clamp(-10., 10.)


class Context(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(n, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(96, 40), nn.SiLU(), nn.Linear(40, 2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x):
        h = self.local(x)
        peers = parent.cross.other_mean(h, 1)
        spectrum = h.mean(2, keepdim=True).expand_as(h)
        return self.out(torch.cat((h, peers, spectrum), -1))


class Calibrate(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = Context(12)

    def forward(self, y, estimate):
        x, b = (split_spectrum(v, False) for v in (y, estimate))
        a, phase = self.context(features(x, b)).tanh().unbind(-1)
        gain = torch.complex(1.+1.20*a, .35*phase)
        return (gain[..., None]*b).flatten(-2)


class ConditionalInnovation(nn.Module):
    """The same function scores both ordered pairs. No branch or domain identifier."""
    def __init__(self, whole):
        super().__init__()
        self.whole = whole
        self.net = Context(28)

    def forward(self, y, bd, bg):
        y, d, g = (split_spectrum(v, self.whole) for v in (y, bd, bg))
        u, v = unique(d, g), unique(g, d)
        fd, fg = features(y, d), features(y, g)
        affinity = mean_product(unit(d), unit(g))
        cross = torch.stack((affinity.real, affinity.imag, (rms(u)*50).log1p(), (rms(v)*50).log1p()), -1)
        reverse = torch.stack((affinity.real, -affinity.imag, cross[..., 3], cross[..., 2]), -1)
        first = torch.cat((fd, fg, cross), -1)
        second = torch.cat((fg, fd, reverse), -1)
        (sd, a), (sg, b) = (z.unbind(-1) for z in self.net(torch.cat((first, second), 0)).chunk(2, 0))
        # Weight each base estimate separately from the other estimate's signed incremental value.
        logit = sd-sg
        share = logit.sigmoid()[..., None]
        a, b = (1.25*z.tanh()[..., None] for z in (a, b))
        plain = share*d + (1.-share)*g
        plus_d, plus_g = a*u, b*v
        full = plain + share*plus_g + (1.-share)*plus_d
        positive = plain + share*b.relu()*v + (1.-share)*a.relu()*u
        return plain.flatten(-2), full.flatten(-2), positive.flatten(-2), (d, g, plus_d, plus_g, logit)


def normalize_loss(error, target):
    scale = power(target).clamp_min(.0006)
    change = (power(error-target)-power(target)) / scale
    return (change + .55*change.relu()).mean()


def objective(net, y, d, g, target):
    plain, full, _, details = net(y, d, g)
    bd, bg, plus_d, plus_g, score = details
    n = split_spectrum(target, net.whole)
    scale = power(target).clamp_min(.0006)[..., None]
    improvement = (power(bg-n)-power(bd-n))/scale
    rank = F.binary_cross_entropy_with_logits(score, torch.sigmoid(4.*improvement))
    marginal = 0.
    for extra, base in ((plus_d, bg), (plus_g, bd)):
        diff = (power(extra)-2.*mean_product(extra, n-base).real)/scale
        marginal = marginal + (diff+.65*diff.relu()).mean()
    return normalize_loss(full, target) + .25*normalize_loss(plain, target) + .36*marginal + .10*rank


def refined(models, y, d, g):
    y, d, g = (torch.fft.fft(v, norm="ortho") for v in (y, d, g))
    return y, models.dura(y, d), models.gain(y, g)


def fit(models, label, data, side):
    branch = label in ("dura", "gain")
    net = models[label]
    steps = BRANCH_STEPS if branch else BLEND_STEPS
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.01)
    gen = torch.Generator().manual_seed(SEED+int(branch))
    trace = []
    for step in range(1, steps+1):
        rows = torch.randint(len(data[0]), (18,), generator=gen)
        y, d, g, target = (v[rows].cuda() for v in data[:4])
        n = torch.fft.fft(target, norm="ortho")
        if branch:
            received, z = (torch.fft.fft(v, norm="ortho") for v in (y, d if label == "dura" else g))
            out = net(received, z)
            relative = (power(out-n)-power(z-n))/power(n).clamp_min(.0006)
            loss = normalize_loss(out, n) + .30*relative.relu().mean()
        else:
            with torch.no_grad():
                received, bd, bg = refined(models, y, d, g)
            loss = objective(net, received, bd, bg, n)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if step in (1, 500, 1000, steps):
            if not bool(loss.isfinite()):
                raise ValueError("Nonfinite innovation loss")
            trace.append(float(loss.detach()))
            print(f"{TAG}_FIT", side, label, step, trace[-1], flush=True)
    net.eval().requires_grad_(False)
    return trace


def models_new():
    return nn.ModuleDict(dict(dura=Calibrate(), gain=Calibrate(), frame=ConditionalInnovation(True),
                              band=ConditionalInnovation(False)))


def directions(models, y, d, g):
    received, bd, bg = refined(models, y, d, g)
    frame = models.frame(received, bd, bg)
    band = models.band(received, bd, bg)
    fields = torch.stack((bd, bg, band[0], frame[1], band[1], band[2]), 1)
    return torch.fft.ifft(fields, norm="ortho"), band[3][-1].sigmoid().mean((1, 2))


def same_input(fields, fraction):
    # A single reference norm per frame, even when comparing different fusion algorithms.
    strengths = power(fields).sqrt()
    ok = (strengths>1e-8).all(1)
    common = ((strengths[:, 0]*strengths[:, 1]).sqrt()*fraction).clamp_max(.12)*ok
    adjusted = unit(fields)*common[:, None, :, None]
    if not bool(adjusted.isfinite().all()) or (power(adjusted).sqrt()-common[:, None]).abs().amax()>2e-6:
        raise ValueError("Different receiver-frame powers")
    return adjusted


def matched_output(ref, restored, support):
    width = ref.shape[-1]//support.shape[1]
    cap = q.eq.AMP_CAP*ref.unflatten(-1, (-1, width)).abs()+1e-8
    edits = (restored-ref[:, None]).unflatten(-1, (-1, width))
    norms = power(edits).sqrt()
    mask = support & (norms>1e-8).all(1)
    limit = (cap[:, None]/unit(edits).abs().clamp_min(1e-12)).amin((1, 3))
    # All four algorithms and both single paths receive exactly the same local power.
    common = torch.minimum(limit, (norms[:, 0]*norms[:, 1]).sqrt()) * mask
    result = unit(edits) * common[:, None, :, None]
    if ((power(result).sqrt()-common[:, None]).abs().amax()>2e-6 or
            (result.abs()-cap[:, None]).amax()>2e-6 or not bool(result.isfinite().all())):
        raise ValueError("Invalid matched endpoint output")
    return ref[:, None]+result.flatten(-2)


def load_parent(project, side, threshold, cut):
    saved = torch.load(project/"runs"/PARENT/side/"upstream-consensus.pt", map_location="cpu", weights_only=True)
    if (saved["side"]!=side or saved["parent"]!=study.PARENT or tuple(saved["modes"])!=study.MODES
            or not torch.equal(saved["threshold"], threshold) or not torch.equal(saved["clean_cut"], cut)):
        raise ValueError("Expected own-domain 1893 consensus checkpoint and original decisions")
    net = nn.ModuleDict(dict(dura=parent.ConditionalMeasurement(), gain=parent.ConditionalMeasurement(),
                             gate=study.Consensus()))
    net.load_state_dict(saved["state"], strict=True)
    return net.eval().requires_grad_(False).cuda()


@torch.no_grad()
def observe(y, state, old, models):
    paths, selector = state[:2]
    refs, _, _, _, support, a, clean = q.observe(y, *state)
    ref = refs[:, 1]
    obs, d, g, rotation, scale = study.observations(paths, y)
    bd, bg = old.dura(obs, d)[0], old.gain(obs, g)[0]
    fields, share = directions(models, obs, bd, bg)
    def original(z):
        return (z*rotation*scale).flatten(-2)
    old_est, _ = old.gate(obs, bd, bg)
    legacy = study.select(y-.5*original(old_est), paths, selector)[0]
    outputs, single, corrected, picks = [], [], [], []
    for fraction in DOSES:
        aligned = same_input(fields, fraction)
        actual = (aligned*rotation[:, None]*scale[:, None]).flatten(-2)
        corrected.append(actual)
        all_iq = y[:, None]-actual
        selected, indices, _ = zip(*(study.select(t, paths, selector) for t in all_iq.unbind(1)), strict=True)
        refit = torch.stack(selected, 1)
        matched = matched_output(ref, refit, support)
        outputs.append(torch.stack((refit, matched), 1))
        picks.append(torch.stack(indices, 1))
        # Single estimator plus its own recovery at its own amplitude. Neither the joint
        # strength nor the other estimator's response is supplied to this control.
        single.append(torch.stack([paths(y-fraction*original(fields[:, j]))[0][:, j] for j in (0, 1)], 1))
    raw = (torch.cat((torch.stack((bd, bg), 1), fields), 1)*rotation[:,None]*scale[:,None]).flatten(-2)
    return (refs, torch.stack(outputs, 1), torch.stack(single, 1), legacy, support.any(1),
            a[:, 1], clean, torch.stack(corrected, 1), torch.stack(picks, 1), raw, share)


def class_margin(logits, labels):
    code = F.one_hot(labels, num_classes=logits.shape[-1]).bool()[:, None]
    selected = logits.gather(2, labels[:, None, None].expand(-1, logits.shape[1], 1)).squeeze(-1)
    rival = logits.masked_fill(code, -torch.inf).amax(-1)
    return selected-rival


def detail(rows, mask):
    values = rows[mask]
    return dict(count=int(mask.sum()), sums=values.double().sum(0).tolist(),
                noise_improved=int((values[:, 2]>0).sum()), noise_half=int((values[:, 2]>.5).sum()))


def summarize(hit, margin, common, score, clean, choices, diagnostic, raw_noise, share, doses, threshold, cut):
    shape = (len(DOSES), len(LEVELS), len(TRACE))
    n = shape[0]*shape[1]*shape[2]
    pred = hit[:, :n].unflatten(1, shape)
    pure = hit[:, n:-5].unflatten(1, (len(DOSES), 2))
    old, raw, ref, native, pawr = hit[:, -5:].T
    margins = margin[:, :n].unflatten(1, shape)
    start = margin[:, -2]
    fallback = torch.where(clean >= cut, raw, ref)
    every = torch.ones_like(common)
    cmp = q.ratio.residual.fixed.robust.compare
    stats = dict(rows=len(hit), native=int(native.sum()), pawr=int(pawr.sum()), ref=int(ref.sum()),
                 support=int(common.sum()), mean_dura_share=float(share.mean()),
                 raw_noise=raw_noise.double().sum(0).tolist(), coverage={})
    policies = {"all":every}
    for i, rate in enumerate(parent.targets.RATES):
        policies["fixed_"+str(rate)] = common & (score>threshold[i])
        policies["matched_"+str(rate)] = q.stage.ranked_write(common, score, rate)
    for key, write in policies.items():
        legacy = torch.where(write, old, fallback)
        table = stats["coverage"][key] = dict(writes=int(write.sum()), options={},
                     legacy_native=cmp(legacy, native, every), legacy_pawr=cmp(legacy, pawr, every))
        for f, fraction in enumerate(DOSES):
            for l, level in enumerate(LEVELS):
                keep = pred[:, f, l]
                for j, method in enumerate(METHODS, start=2):
                    out = keep[:, j]
                    actual = torch.where(write, out, fallback)
                    metrics = dict(vs_native=cmp(actual, native, every), vs_pawr=cmp(actual, pawr, every),
                        vs_ref=cmp(out, ref, write), vs_old=cmp(out, old, write),
                        vs_reliable=cmp(out, keep[:, 2], write),
                        vs_gain=cmp(out, keep[:, 1], write), vs_dura=cmp(out, keep[:, 0], write),
                        vs_full_gain=cmp(out, pure[:, f, 1], write), vs_full_dura=cmp(out, pure[:, f, 0], write),
                        gain_after=int(choices[write, f, j].sum()),
                        joint_only=int((write & out & ~ref & ~keep[:, 0] & ~keep[:, 1]).sum()),
                        active=int((write & (doses[:, f, l, j]>1e-6)).sum()))
                    trace = diagnostic[:, f, j]
                    values = torch.stack((trace[:, 0], doses[:, f, l, j], trace[:, 1], trace[:, 2],
                                          start, margins[:, f, l, j]-start), 1)
                    metrics.update(repaired=detail(values, write & ~native & out),
                                   harmed=detail(values, write & native & ~out),
                                   written=detail(values, write))
                    table["options"][f"{fraction}_{level}_{method}"] = metrics
    return stats


@torch.no_grad()
def evaluate(project, side, bank, rows, state, old, models, reader, batch, threshold, cut):
    label = torch.cat([reader(x.cuda()).argmax(1) for x in bank["clean"][rows.tolist()].split(batch)])
    comp, amp, dose, cap = q.compact.teacher(project, side)
    panels = []
    for view, (received, noiseless, _) in enumerate(parent.component.trace_views(project, side, bank, rows)):
        pieces = []
        for i in range(0, len(rows), batch):
            y = received[i:i+batch].cuda()
            refs, wave, pure, legacy, support, score, clean, actual, picks, raw, share = observe(y, state, old, models)
            baseline = refs[:, 2 if side=="wisig" else 3]
            fixed = q.compact.forward(comp, amp, dose, cap, y)
            iq = torch.cat((wave.flatten(1, 3), pure.flatten(1, 2),
                            torch.stack((legacy, y, refs[:, 1], baseline, fixed), 1)), 1)
            logits = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side])
            labels = label[i:i+len(y)]
            hit = logits.argmax(2)==labels[:, None]
            margins = class_margin(logits, labels)
            # Only frozen IQ and decisions precede this point. Replay truth measures the
            # actual applied noise estimate on the very events flipping the clean class.
            noise = y-noiseless[i:i+len(y)].cuda()
            raw_error = torch.stack([parent.measure_noise(y, noise, z) for z in raw.unbind(1)], 1)
            trace = torch.stack([parent.measure_noise(y, noise, z)[:, [5, 4, 3]]
                                 for z in actual.flatten(1, 2).unbind(1)], 1).unflatten(1, actual.shape[1:3])
            doses = power(wave-refs[:, 1, None, None, None]).sqrt()/rms(y)[:, None, None, None]
            if not all(bool(z.isfinite().all()) for z in (trace, raw_error, doses, margins)):
                raise ValueError("Nonfinite prediction evidence")
            pieces.append(tuple(z.cpu() for z in (hit, margins, support, score, clean, picks, trace, raw_error, share, doses)))
        panels.append(summarize(*parent.pack_cache(pieces), threshold, cut))
        print(f"{TAG}_HELD", side, view, len(rows), flush=True)
    return panels


@torch.no_grad()
def verify_symmetry(models, x, d, g):
    for net in (models.frame, models.band):
        normal = net(x, d, g)
        reverse = net(x, g, d)
        for a, b in zip(normal[:3], reverse[:3], strict=True):
            torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(normal[3][-1], -reverse[3][-1], rtol=3e-5, atol=3e-6)


def roles(project, side):
    prior = (parent.marginal.SEED, parent.patch.SEED, parent.axis.SEED, parent.cross.SEED,
             parent.targets.SEED, parent.previous.SEED, parent.SEED, previous.SEED, study.SEED, *repeat.SEEDS)
    excluded = tuple(((450, 450), p) for p in prior)
    bank, train, _, _, _, held, panels = parent.marginal.source_roles(project, side, seed=SEED, extra_exclusions=excluded)
    return bank, train, held, panels


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    _, _, threshold, cut = parent.route.parent_models(project, side)
    old = load_parent(project, side, threshold, cut)
    torch.manual_seed(SEED)
    models = models_new().cuda()
    with torch.no_grad():
        y = torch.randn(2, 256 if side=="wisig" else 8192, dtype=torch.complex64, device="cuda")
        refs, _, _, _, _, _, _, _, _, _, _ = observe(y, state, old, models)
        torch.testing.assert_close(refs[:, 1], parent.endpoint.common_reference(y, paths, selector),
                                   rtol=3e-5, atol=3e-6)
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    bank, train, held, panels = roles(project, side)
    data = study.cache(paths, bank, train, side, batch, SEED, estimates=old)
    trace = {k:fit(models, k, data, side) for k in ("dura", "gain")}
    del data
    paired = study.cache(paths, bank, train, side, batch, SEED+600_001, estimates=old)
    trace.update({k:fit(models, k, paired, side) for k in ("frame","band")})
    with torch.no_grad():
        verify_symmetry(models, *refined(models, *(v[-16:].cuda() for v in paired[:3])))
    del paired
    print(f"{TAG}_SWAP_PASS", side, flush=True)
    q.compact.save(out/"orthogonal-evidence.pt", dict(side=side, parent=PARENT, state=models.state_dict(),
        threshold=threshold, clean_cut=cut, methods=METHODS, doses=DOSES))
    results = [evaluate(project, side, held, rows, state, old, models, reader, batch, threshold, cut) for rows in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, parent=PARENT, train=len(train), panels=results,
        hold=[len(r) for r in panels], methods=METHODS, levels=LEVELS, doses=DOSES, fit_trace=trace,
        raw_paths=("old_dura","old_gain",*TRACE), noise_keys=("active","cosine","along","orthogonal_power","relative_mse_reduction","rms"),
        diagnostic=DIAGNOSTIC, parameters={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()},
        elapsed_seconds=time.perf_counter()-start, claim="Source-U clean pseudo classes. Controlled training noise only, held trace after prediction."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig","lora"))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    out = args.run/args.side
    if any((out/f).exists() for f in ("orthogonal-evidence.pt","source-u.json")):
        raise FileExistsError("Output already exists")
    run(args.project, args.side, out, 48 if args.side=="wisig" else 16)
