"""Learn time and frequency updates under the actual two-direction composition."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_separate_utilities as u

SEED = 2026122013
STEPS = 1800
PARENT = "20261212-phase1-pawr-separate-utilities-lora-wisig-s2026122003-r02"
PARENT_COMMIT = "d25c6054dd8d8bb119bb102b60140136479e58f8"
TAG = "PAWR_JOINT_WAVEFORM"
VARIANTS = ("joint", "marginal", "coherent")
PRIMARY = "marginal"
q, weak, rms, unit, window = u.q, u.weak, u.rms, u.unit, u.window
pack = u.base.parent.pack_cache


def inner(z):
    return (z @ z.mH).real / z.shape[-1]


def trajectory_target(x, ref):
    """One packet phase and phase slope, with unreliable slopes shrunk toward zero."""
    clean, obs = window(x), window(ref)
    fit = (obs * clean.conj()).mean(-1)
    adjacent = fit[:, 1:] * fit[:, :-1].conj()
    phasor = adjacent.sum(1, keepdim=True)
    confidence = phasor.abs() / adjacent.abs().sum(1, keepdim=True).clamp_min(1e-9)
    slope = phasor.angle() * confidence.square()
    phase = slope * torch.arange(fit.shape[1], device=x.device)[None]
    offset = (fit * torch.exp(-1j * phase)).sum(1, keepdim=True).angle()
    rotation = torch.exp(1j * (phase + offset))
    scale = rms(ref) / rms(x).clamp_min(1e-7)
    return clean * (rotation * scale[:, None])[..., None]


def make_statistics(x, y, ref, t, h, clean):
    (d, fd), (g, fg) = (u.make_atoms(j, t, h, ref) for j in range(2))
    atoms = torch.cat((d, g), 2)
    matrix, target, weight, pristine = u.sufficient(atoms, ref, x, y, clean)
    gram = inner(atoms)
    # The two targets have identical envelopes. Only the complex linear term changes.
    local = window(x) * weak.local_reference(x, ref)
    gap = (trajectory_target(x, ref) - local) / rms(window(y)).clamp_min(.01)[..., None]
    trajectory = (atoms * gap[:, :, None].conj()).real.mean(-1)
    level = rms(.5 * (d[:, :, 0] + g[:, :, 0]))
    valid = (level > .15) & (gram[..., 0, 0] > .99) & (gram[..., 6, 6] > .99)
    dose = .003 / level.clamp_min(.15)
    return fd, fg, gram, matrix, target, trajectory, weight * valid, pristine, dose


@torch.no_grad()
def cache_fit(project, side, bank, rows, stack, batch):
    paths, timer, _, models = stack
    clean = bank["clean"][rows.tolist()]
    data = []
    for v, signals in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        for i in range(0, len(rows), batch):
            x = clean[i:i+batch].cuda()
            y = signals[i:i+batch].cuda()
            t = weak.stages(paths, timer, y)[2]
            h = weak.from_stages(models, t)[0]
            for ref in (t[:, 2], t[:, 4]):
                stats = make_statistics(x, y, ref, t, h, v == 0)
                data.append(tuple(z.cpu() for z in stats))
        print(TAG+"_CACHE", side, v, len(rows), flush=True)
    return pack(data)


def coefficient(net, f):
    # Bound the rotation in each branch's own coordinates, preserving its identity at init.
    raw = (.14 / .016) * net(f)
    ident = torch.zeros_like(raw)
    ident[..., 0] = 1.
    return raw + ident


def norm_in(c, gram):
    return ((c @ gram) * c).sum(-1, keepdim=True).clamp_min(1e-9).sqrt()


def compose(d, g, gram):
    """Return unit joint, two natural and two matched withdrawals, two one-module reversions."""
    zero = torch.zeros_like(d)
    ident = torch.zeros_like(d)
    ident[..., 0] = 1.
    arms = torch.stack((torch.cat((d, zero), -1), torch.cat((zero, g), -1),
                        torch.cat((ident, zero), -1), torch.cat((zero, ident), -1)), 2)
    nd, ng, d0, g0 = (arms / norm_in(arms, gram)).unbind(2)
    sums = torch.stack((nd+ng, nd+g0, d0+ng, d0+g0), 2)
    sizes = norm_in(sums, gram)
    joint, time_only, freq_only, prior = (sums / sizes).unbind(2)
    return torch.stack((joint, nd/sizes[:, :, 0], ng/sizes[:, :, 0], nd, ng,
                        time_only, freq_only, prior), 2), sizes[..., 0].amin(2) > .30


def risk_loss(nets, cache, mode):
    fd, fg, gram, matrix, target, trajectory, w, clean, dose = cache
    d, g = coefficient(nets["dura"], fd), coefficient(nets["gain"], fg)
    c, valid = compose(d, g, gram)
    if mode == "coherent":
        target = target + .5 * trajectory
    # Risk divided by the common positive dose. Interaction terms include D/G cross-Gram.
    energy = ((c @ matrix) * c).sum(-1) * dose[..., None]
    risk = energy - 2. * (c * target[:, :, None]).sum(-1)
    joint, dpart, gpart, dm, gm, only_d, only_g, prior = risk.unbind(2)
    loss = joint + .5 * (joint-prior).relu() + .15 * (dm + gm)
    if mode != "joint":
        # Withhold gradients of every control: making a control worse is never rewarded.
        controls = torch.stack((dpart, gpart, dm, gm, only_d, only_g), 2).detach()
        deficits = (joint[..., None] - controls).relu()
        loss = loss + deficits.mean(-1) + .6 * deficits.amax(-1)
    # Invalid near-cancellation is penalized. No learned branch dropout.
    rough = sum((z[:, 1:]-z[:, :-1]).square().mean() for z in (d, g))
    cost = torch.where(clean, 3., .05) * energy[..., 0] + 1.2 * joint.relu()
    fallback = ((d[..., 0]-1.).square() + d[..., 1:].square().sum(-1)
                + (g[..., 0]-1.).square() + g[..., 1:].square().sum(-1))
    return (w * torch.where(valid, loss+cost, fallback)).mean() + .2 * rough


def fit(side, cache, mode):
    torch.manual_seed(SEED)
    nets = nn.ModuleDict({k:u.LocalUpdate() for k in u.BRANCHES}).cuda()
    opt = torch.optim.AdamW(nets.parameters(), lr=.0012, weight_decay=.012)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-5)
    generator = torch.Generator().manual_seed(SEED)
    logs = []
    for step in range(1, STEPS+1):
        ids = torch.randint(len(cache[0]), (64,), generator=generator)
        loss = risk_loss(nets, [a[ids].cuda() for a in cache], mode)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(nets.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 450 == 0 or step == STEPS:
            logs.append([step, float(loss.detach()), float(norm)])
            print(TAG+"_FIT", side, mode, *logs[-1], flush=True)
    return nets.eval().requires_grad_(False), logs


def load_reference(project, side):
    root = project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip() != PARENT_COMMIT:
        raise ValueError("Wrong 2003 decision source")
    saved = torch.load(root/side/"risk.pt", map_location="cpu", weights_only=True)
    if (saved["side"], saved["seed"], saved["fit"], saved["calibration"]) != (side, u.SEED, 960, 240):
        raise ValueError("Wrong source roles for the fixed comparison")
    return tuple(a.cuda() for a in saved["params"]["timed_smooth"])


def lifted(atoms, c):
    return c.to(atoms.dtype) @ atoms


def standalone(nets, j, t, h, pair):
    atoms, f = u.make_atoms(j, t, h, pair[:, j])
    weights = coefficient(nets[u.BRANCHES[j]], f)
    return unit((atoms * weights[..., None]).sum(2))


@torch.no_grad()
def render(y, stack, gate, route, previous, versions):
    raw, pair, _, _, _, take, t, h, amount, _, features = u.native_views(y, stack, gate)
    logits = u.regression(route, features)
    choice = u.choose(pair, logits)
    ref = u.at(pair, choice)
    d, g = (u.direction(previous[k], j, t, h, ref) for j,k in enumerate(u.BRANCHES))
    old, support, _ = u.actions(ref, d, g, amount)
    prior_support = support.all(1) & (amount > 1e-8)
    scheduled = take & prior_support.any(1)
    (ad, fd), (ag, fg) = (u.make_atoms(j, t, h, ref) for j in range(2))
    atoms = torch.cat((ad, ag), 2)
    gram = inner(atoms)
    shared = prior_support.clone()
    coeffs = {}
    for mode, nets in versions.items():
        c, valid = compose(coefficient(nets["dura"], fd), coefficient(nets["gain"], fg), gram)
        coeffs[mode] = c
        shared &= valid
    strength = amount * shared
    adopt = scheduled & shared.any(1)
    # Reproduce the old 2003 joint with its own support, plus the same control on shared support.
    control = torch.where(shared[..., None], window(old[:, 3, 0]), window(ref)).flatten(1)
    plain = torch.where(shared[..., None], window(old[:, 0, 0]), window(ref)).flatten(1)
    outputs = [plain[:, None], control[:, None]]
    for mode, nets in versions.items():
        c = coeffs[mode]
        directions = lifted(atoms, c).transpose(1, 2)
        edits = (directions * strength[:, None, :, None]).flatten(-2)
        err = (rms(window(edits[:, (0,3,4,5,6,7)])) - strength[:, None]).abs()
        if err.amax() > 6e-6:
            raise ValueError("Changes do not have matched RMS")
        waves = ref[:, None] + edits
        torch.testing.assert_close(waves[:, 7], plain, atol=6e-6, rtol=2e-5)
        # The held branch removals also drop that endpoint. Keep all joint decisions fixed.
        solo = torch.stack([standalone(nets,j,t,h,pair) for j in range(2)], 1)
        solo = pair + (solo * strength[:, None, :, None]).flatten(-2)
        outputs.extend((waves[:, :7], solo))
    detail = torch.cat(outputs, 1)
    if not bool(detail.isfinite().all() and logits.isfinite().all()):
        raise ValueError("Nonfinite paired waveform")
    return raw, pair, ref, choice, scheduled, old[:, 3, 0], adopt, detail, prior_support.sum(1), shared.sum(1)


def summarize(panes, side):
    scores, judged, choice, schedule, active, before, after = (
        torch.stack(part) for part in zip(*panes, strict=True))
    d, g, timed, pawr, original = scores.unbind(2)
    native = d if side == "wisig" else g
    ref = torch.where(choice == 0, d, timed)
    old = torch.where(schedule, original, ref)
    def action(h):
        return torch.where(active, h, ref)
    prior, independent = (action(z) for z in judged[:, :, :2].unbind(2))
    compare = u.repeat.paired_counts
    def row(z):
        return dict(count=int(z.sum()), native=compare(z,native), pawr=compare(z,pawr),
                    reference=compare(z,ref), original=compare(z,old), peer=compare(z,prior),
                    independent=compare(z,independent))
    result = dict(rows=native.numel(), native=int(native.sum()), pawr=int(pawr.sum()),
                  reference=row(ref), original=row(old), prior=row(prior), independent=row(independent),
                  usage=torch.bincount(choice.flatten(), minlength=2).tolist(),
                  available=int(schedule.sum()), writes=int(active.sum()), before=int((before*schedule).sum()),
                  after=int((after*active).sum()), variants={})
    for mode, block in zip(VARIANTS, judged[:, :, 2:].split(9, dim=2), strict=True):
        z, dp, gp, dm, gm, t, f, ds, gs = block.unbind(2)
        joint = action(z)
        def full(value, base):
            return torch.where(active, value, base)
        controls = (action(gp), action(dp), action(gm), action(dm),
                    full(gs,timed), full(ds,d), action(f), action(t))
        tests = [compare(joint, other) for other in controls]
        result["variants"][mode] = dict(**row(joint), natural=tests[:2], matched=tests[2:4],
            whole=tests[4:6], upgrade=tests[6:], time_only=int(action(t).sum()),
            spectrum_only=int(action(f).sum()), exclusive=int((active&z&~dm&~gm&~ref).sum()),
            missed=int((active&~z&(dm|gm|ref)).sum()))
    return result


@torch.no_grad()
def evaluate(project, side, bank, rows, stack, gate, route, previous, versions, control, reader, batch, j):
    x = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(v.cuda()).argmax(1) for v in x.split(batch)])
    panes = []
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    for i, signals in enumerate(u.repeat.fresh_views(project, side, bank, rows, j)):
        blocks = []
        for a in range(0, len(rows), batch):
            y = signals[a:a+batch].cuda()
            raw, pair, ref, choice, schedule, old, active, waves, before, after = render(
                y, stack, gate, route, previous, versions)
            fixed = q.compact.forward(*control, y)
            observed = torch.cat((raw, pair[:, 1:], fixed[:, None], old[:, None]), 1)
            scores = q.study.classified(reader, observed, batch, classes).argmax(2)
            judged = u.at(scores[:, (0,2)], choice)[:, None].expand(-1, waves.shape[1]).clone()
            if bool(active.any()):
                judged[active] = q.study.classified(reader, waves[active], batch, classes).argmax(2)
            teacher = labels[a:a+len(y), None]
            blocks.append(tuple(t.cpu() for t in (scores==teacher, judged==teacher, choice,
                                                   schedule, active, before, after)))
        panes.append(pack(blocks))
        print(TAG+"_HELD", side, j, i, len(rows), flush=True)
    return {k:summarize(v, side) for k,v in (("clean",panes[:1]), ("suburban",panes[1:2]),
                                               ("urban",panes[2:]), ("disturbed",panes[1:]))}


def run(project, side, out):
    start = time.perf_counter()
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    torch.manual_seed(SEED)
    u.smoke(side, stack, gate)
    bank, rows, _, _, _ = weak.roles(project, side)
    groups = u.held_groups(project, side)
    batch = 48 if side == "wisig" else 24
    data = cache_fit(project, side, bank, rows, stack, batch)
    versions, logs = {}, {}
    for mode in VARIANTS:
        nets, trajectory = fit(side, data, mode)
        q.compact.save(out/(mode+".pt"), dict(side=side, mode=mode, seed=SEED, steps=STEPS, state=nets.state_dict()))
        versions[mode], logs[mode] = nets, trajectory
    del data
    print(TAG+"_FROZEN", side, flush=True)
    route = load_reference(project, side)
    previous = u.load_frozen(project, side)[0]
    control, reader = q.compact.teacher(project, side), q.dual.identity.reader(project, side)
    panels = []
    for cohort, partition in zip(("1963", "1993"), groups, strict=True):
        for j, (h, selected, seed) in enumerate(partition):
            result = evaluate(project, side, h, selected, stack, gate, route, previous, versions,
                              control, reader, batch, j)
            panels.append(dict(cohort=cohort, origin=seed, results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{j}.json", panels[-1])
    params = {k:sum(p.numel() for p in net.parameters()) for k,net in versions[PRIMARY].items()}
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, train=len(rows), steps=STEPS, seed=SEED,
        parent=PARENT, primary=PRIMARY, training=logs, hold=[450]*len(panels), panels=panels,
        parameters=params, elapsed_seconds=time.perf_counter()-start,
        claim="Exposed disjoint source U with fixed 2003 endpoint utility and 1973 adoption. IQ-only waveform fitting."))
    print(TAG+"_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("scan",))
    parser.add_argument("side", choices=("wisig","lora"))
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing joint waveform outputs")
    run(args.project, args.side, out)
