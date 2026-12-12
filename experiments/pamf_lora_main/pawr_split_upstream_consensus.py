"""Fuse two independent additive-noise estimates before re-estimating either channel."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_physical_response as previous


parent, q, native = previous.parent, previous.q, previous.native
power, rms, unit = previous.power, previous.rms, previous.unit
SEED, ESTIMATE_STEPS, GATE_STEPS = 2026121893, 1500, 850
PARENT = previous.PARENT
TAG = "PAWR_UPSTREAM_CONSENSUS"
MODES = ("quarter", "full", "adaptive", "adaptive_half")
READOUTS = ("subtract", "refit", "matched_output")
ARMS = ("both", "only_dura_estimate", "only_gain_estimate")


def local_statistics(y, b):
    coef = (unit(b)*unit(y).conj()).mean(-1)
    peer = parent.cross.other_mean(y, 1)
    return torch.stack(((50*rms(b)).log1p(), coef.real, coef.imag, previous.corr(b, peer),
                        previous.corr(b[..., 1:], b[..., :-1]), previous.corr(y[..., 1:], y[..., :-1]),
                        previous.corr(y, peer), y.abs().amax(-1).log1p()), -1)


class Consensus(nn.Module):
    """Shared scoring of two unordered hypotheses and a zero correction."""
    def __init__(self):
        super().__init__()
        self.score = previous.LocalCoefficients(18, 1)

    def forward(self, y, d, g):
        a, b = local_statistics(y, d), local_statistics(y, g)
        shared = torch.stack((previous.corr(d, g), (50*rms(d-g)).log1p()), -1)
        logits = [self.score(torch.cat((x, z, shared), -1)) for x, z in ((a, b), (b, a))]
        weights = torch.cat((*logits, torch.zeros_like(logits[0])), -1).softmax(-1)
        return weights[..., :1]*d + weights[..., 1:2]*g, weights


def synthesized(x, seed, view):
    if view == 0:
        return x, torch.zeros_like(x)
    # Generate new, known noise fields, including weak additions not covered by the previous twins.
    common, fields = parent.synthetic_pair(x, seed, view)
    rng = torch.Generator(device=x.device).manual_seed(seed+123_007)
    u = torch.rand((len(x), 1), device=x.device, generator=rng)
    std = .006*torch.exp(3.6*u) if view == 1 else .035*torch.exp(2.75*u)
    n = fields[0]*(std*rms(common)[:, None]/rms(fields[0])[:, None])
    return common+n, n


@torch.no_grad()
def observations(paths, y):
    obs, mid, rot, scale, innovation = native.gain_input(paths, y)
    _, g = native.gain_branch(obs, mid, innovation)
    tiles = y if y.shape[-1] == 256 else obs.reshape(-1, 256)
    coarse, action, variance = native.dura_input(paths.dura, tiles)
    _, d = native.dura_branch(paths.dura, tiles, coarse, action, variance)
    # Reproject DURA into receiver coordinates where the additive noise actually lives.
    observed_d = action(d).reshape_as(obs)
    if y.shape[-1] == 256:
        observed_d = observed_d * rot.conj()/scale
    return obs, observed_d, g, rot, scale


@torch.no_grad()
def cache(paths, bank, rows, side, batch, seed, *, estimates=None):
    packets = bank["clean"][rows.tolist()]
    pieces = []
    for view in range(3):
        for i in range(0, len(rows), batch):
            y, noise = synthesized(packets[i:i+batch].cuda(), seed+100_003*view+i, view)
            obs, d, g, rot, scale = observations(paths, y)
            if estimates is not None:
                d = estimates.dura(obs, d)[0]
                g = estimates.gain(obs, g)[0]
            label = noise.reshape_as(obs)*rot.conj()/scale
            flags = torch.full((len(y),), view==0, device=y.device, dtype=torch.bool)
            pieces.append(tuple(z.cpu() for z in (obs, d, g, label, flags)))
        print(f"{TAG}_CACHE", side, "gate" if estimates is not None else "branches", view, len(rows), flush=True)
    return parent.pack_cache(pieces)


def train(name, net, data, side):
    gate = name == "gate"
    steps = GATE_STEPS if gate else ESTIMATE_STEPS
    lr = .0007 if gate else (.00015 if name == "gain" else .0005)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01)
    rng = torch.Generator().manual_seed(SEED+int(gate))
    log = []
    for step in range(1, steps+1):
        ix = torch.randint(len(data[0]), (18,), generator=rng)
        y, d, g, target, clean = (v[ix].cuda() for v in data)
        if gate:
            out, _ = net(y, d, g)
            baseline = power(target)
            diff = (power(out-target)-baseline)/baseline.clamp_min(.0004)
            loss = (diff+1.25*diff.relu()).mean()
        else:
            out, logw = net(y, d if name == "dura" else g)
            loss = parent.noise_loss(out, logw, target, clean)
            extra = power(out-target)/power(target).clamp_min(.0004)
            loss = loss + .35*extra.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if step in (1, 500, steps):
            if not bool(loss.isfinite()):
                raise ValueError("Invalid receiver-domain supervision")
            log.append(float(loss.detach()))
            print(f"{TAG}_FIT", side, name, step, log[-1], flush=True)
    net.eval().requires_grad_(False)
    return log


def input_menu(d, g, predicted):
    centered = .5*(d+g)
    main = torch.stack((.25*centered, centered, predicted, .5*predicted), 1)
    supported = (power(d)>1e-16) & (power(g)>1e-16)
    main = main*supported[:, None, :, None]
    scale = power(main).sqrt()[..., None]
    out = torch.stack((main, unit(d)[:, None]*scale, unit(g)[:, None]*scale), 2)
    if not bool(out.isfinite().all()) or (power(out).sqrt()-scale.transpose(-1, -2)).abs().amax()>2e-6:
        raise ValueError("The three pre-subtraction paths must have equal local energy")
    return out


def paired_outputs(ref, outputs, support):
    width = ref.shape[-1]//support.shape[-1]
    anchor = ref.unflatten(-1, (-1, width))
    delta = (outputs-ref[:, None]).unflatten(-1, (-1, width))
    valid = (power(delta)>1e-16).all(1) & support
    delta = delta*valid[:, None, :, None]
    cap = q.eq.AMP_CAP*anchor.abs()+1e-8
    main, others = previous.match_controls(previous.limit(delta[:, 0], cap), delta[:, 1:], cap)
    diff = torch.cat((main[:, None], others), 1)
    size = power(diff).sqrt()
    if not bool(diff.isfinite().all()) or (size-size[:, :1]).abs().amax()>3e-6 or (diff.abs()>cap[:, None]+2e-6).any():
        raise ValueError("Output direction control does not match the joint window dose")
    return ref[:, None] + diff.flatten(-2)


def select(y, paths, selector):
    end, mid = paths(y)
    ix = q.study.parent_index(y, end, mid, selector)
    return end[torch.arange(len(y), device=y.device), ix], ix, end


@torch.no_grad()
def observe(y, state, models):
    paths, selector = state[:2]
    refs, _, _, _, support, a, clean = q.observe(y, *state)
    ref = refs[:, 1]
    obs, d, g, rot, scale = observations(paths, y)
    bd = models.dura(obs, d)[0]
    bg = models.gain(obs, g)[0]
    predicted, weights = models.gate(obs, bd, bg)
    delta = input_menu(bd, bg, predicted)
    noise = (delta*rot[:, None, None]*scale[:, None, None]).flatten(-2)
    before = y[:, None, None]-noise
    outputs, endpoints, changed, pure = [], [], [], []
    for alternative in before.unbind(1):
        after, index, full = zip(*(select(value, paths, selector) for value in alternative.unbind(1)), strict=True)
        new = torch.stack(after, 1)
        outputs.append(new)
        endpoints.append(index[0])
        pure.append(torch.stack((full[1][:, 0], full[2][:, 1]), 1))
        changed.append(paired_outputs(ref, new, support))
    refit = torch.stack(outputs, 1)
    matched = torch.stack(changed, 1)
    all_readouts = torch.stack((before, refit, matched), 2)
    initial = power(ref[:, None]-refs[:, 2:]).argmin(1)
    choices = torch.cat((initial[:, None], torch.stack(endpoints, 1)), 1)
    estimates = (torch.stack((bd, bg, predicted), 1)*rot[:, None]*scale[:, None]).flatten(-2)
    dose = power(all_readouts[:, :, :, 0] - torch.stack((y, ref, ref), 1)[:, None]).sqrt()/rms(y)[:, None, None]
    return refs, all_readouts, torch.stack(pure, 1), support.any(1), a[:, 1], clean, weights.mean(1), choices, estimates, dose


def summarize(hit, common, score, clean, weights, choices, diagnostic, dose, threshold, cut):
    n = len(MODES)*len(READOUTS)*len(ARMS)
    pred = hit[:, :n].unflatten(1, (len(MODES),len(READOUTS),len(ARMS)))
    pure = hit[:, n:-4].unflatten(1, (len(MODES),2))
    raw, ref, baseline, pawr = hit[:, -4:].T
    fallback = torch.where(clean >= cut, raw, ref)
    everyone = torch.ones_like(common)
    cmp = q.ratio.residual.fixed.robust.compare
    stats = dict(rows=len(hit), native=int(baseline.sum()), pawr=int(pawr.sum()), ref=int(ref.sum()),
                 raw=int(raw.sum()), weights=weights.mean(0).tolist(), initial_gain=int(choices[:, 0].sum()),
                 noise_sum=diagnostic.double().sum(0).tolist(), coverage={})
    policies = {"all":everyone}
    for i, rate in enumerate(parent.targets.RATES):
        policies["fixed_"+str(rate)] = common & (score > threshold[i])
        policies["matched_"+str(rate)] = q.stage.ranked_write(common, score, rate)
    for policy, write in policies.items():
        page = stats["coverage"][policy] = dict(writes=int(write.sum()), options={})
        for i, mode in enumerate(MODES):
            selected = choices[:, i+1]
            row = page["options"][mode] = dict(gain_after=int(selected[write].sum()),
                switch=int(((selected!=choices[:, 0]) & write).sum()), readouts={})
            for j, name in enumerate(READOUTS):
                joint, d, g = pred[:, i, j].T
                actual = torch.where(write, joint, fallback)
                row["readouts"][name] = dict(
                    vs_native=cmp(actual, baseline, everyone), vs_pawr=cmp(actual, pawr, everyone),
                    vs_ref=cmp(joint, ref, write), vs_gain=cmp(joint, g, write), vs_dura=cmp(joint, d, write),
                    vs_full_dura=cmp(joint, pure[:, i, 0], write), vs_full_gain=cmp(joint, pure[:, i, 1], write),
                    joint_only=int((write & joint & ~ref & ~d & ~g).sum()),
                    active=int((write & (dose[:, i, j] > 1e-6)).sum()), rms_sum=float(dose[write, i, j].double().sum()))
    return stats


@torch.no_grad()
def evaluate(project, side, bank, rows, state, models, reader, batch, threshold, cut):
    labels = torch.cat([reader(x.cuda()).argmax(1) for x in bank["clean"][rows.tolist()].split(batch)])
    comp, amp, dose, cap = q.compact.teacher(project, side)
    results = []
    for view, (received, noiseless, _) in enumerate(parent.component.trace_views(project, side, bank, rows)):
        chunks = []
        for i in range(0, len(rows), batch):
            y = received[i:i+batch].cuda()
            refs, waves, pure, shared, a, cl, weight, choices, estimates, size = observe(y, state, models)
            native_iq = refs[:, 2 if side=="wisig" else 3]
            fixed = q.compact.forward(comp, amp, dose, cap, y)
            iq = torch.cat((waves.flatten(1, 3), pure.flatten(1, 2), torch.stack((y, refs[:, 1], native_iq, fixed), 1)), 1)
            logits = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side])
            hit = logits.argmax(2) == labels[i:i+len(y), None]
            noise = y-noiseless[i:i+len(y)].cuda()
            diagnostics = torch.stack([parent.measure_noise(y, noise, z) for z in estimates.unbind(1)], 1)
            if not bool(logits.isfinite().all() and size.isfinite().all() and diagnostics.isfinite().all()):
                raise ValueError("Invalid source prediction or additive noise trace")
            chunks.append(tuple(z.cpu() for z in (hit, shared, a, cl, weight, choices, diagnostics, size)))
        results.append(summarize(*(torch.cat(v) for v in zip(*chunks, strict=True)), threshold, cut))
        print(f"{TAG}_HELD", side, view, len(rows), flush=True)
    return results


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    _, _, threshold, cut = parent.route.parent_models(project, side)
    gain, _ = previous.load_equation(project, side, threshold, cut)
    torch.manual_seed(SEED)
    models = nn.ModuleDict(dict(dura=parent.ConditionalMeasurement().cuda(),
                               gain=gain.train().requires_grad_(True), gate=Consensus().cuda()))
    with torch.no_grad():
        y = torch.randn(2, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        obs, d, g, _, _ = observations(paths, y)
        z, weights = models.gate(obs, d, g)
        swapped, reverse = models.gate(obs, g, d)
        torch.testing.assert_close(z, swapped)
        torch.testing.assert_close(weights, reverse[..., (1, 0, 2)])
        probes = input_menu(d, g, z)
        if probes.abs().amax() <= 0:
            raise ValueError("Missing controlled pre-subtraction field")
        refs, waves, _, _, _, _, _, _, _, _ = observe(y, state, models)
        torch.testing.assert_close(refs[:, 1], parent.endpoint.common_reference(y, paths, selector), rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(waves[:, :, 1, 0], refs[:, 1:2].expand(-1, len(MODES), -1), rtol=4e-5, atol=7e-6)
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    excluded = tuple(((450, 450), p) for p in (parent.marginal.SEED, parent.patch.SEED, parent.axis.SEED,
                     parent.cross.SEED, parent.targets.SEED, parent.previous.SEED, parent.SEED, previous.SEED))
    bank, train_rows, _, _, _, held, panels = parent.marginal.source_roles(project, side, seed=SEED, extra_exclusions=excluded)
    data = cache(paths, bank, train_rows, side, batch, SEED)
    logs = {k:train(k, models[k], data, side) for k in ("dura", "gain")}
    del data
    gate_data = cache(paths, bank, train_rows, side, batch, SEED+600_001, estimates=models)
    logs["gate"] = train("gate", models.gate, gate_data, side)
    with torch.no_grad():
        y, d, g = (t[:12].cuda() for t in gate_data[:3])
        normal, _ = models.gate(y, d, g)
        reverse, _ = models.gate(y, g, d)
        torch.testing.assert_close(normal, reverse, atol=1e-6, rtol=1e-5)
    del gate_data
    q.compact.save(out/"upstream-consensus.pt", dict(side=side, parent=PARENT, modes=MODES, state=models.state_dict(),
                   threshold=threshold, clean_cut=cut))
    results = [evaluate(project, side, held, rows, state, models, reader, batch, threshold, cut) for rows in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, parent=PARENT, branch_fit=len(train_rows),
        hold=[len(r) for r in panels], modes=MODES, arms=ARMS, readouts=READOUTS, panels=results, training=logs,
        noise_paths=("dura", "gain", "adaptive"), noise_keys=("active","cosine","along","orthogonal_power","relative_mse_reduction","rms"),
        parameters={k:sum(p.numel() for p in m.parameters()) for k, m in models.items()}, elapsed_seconds=time.perf_counter()-start,
        claim="Within-domain additive estimates before joint channel refit. Trace diagnostics only after inference."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    out = args.run/args.side
    if any((out/f).exists() for f in ("upstream-consensus.pt", "source-u.json")):
        raise FileExistsError("Upstream consensus output already exists")
    run(args.project, args.side, out, 48 if args.side == "wisig" else 16)
