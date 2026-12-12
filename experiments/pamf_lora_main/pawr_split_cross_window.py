"""Cross-window native refinements and independent packet adoption."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn
from . import pawr_split_axis_repeat as axis


endpoint, component, q, native = axis.endpoint, axis.component, axis.q, axis.native
marginal, patch, mix, route = axis.marginal, axis.patch, axis.mix, axis.route
DOSE, RATES = axis.DOSE, axis.RATES
SEED, BRANCH_STEPS, RANK_STEPS, ADOPT_STEPS = 2026121843, 800, 2150, 650
POLAR_PARENT = "20261212-phase1-pawr-axis-repeat-lora-wisig-s2026121833-r01"
TAG = "PAWR_CROSS_WINDOW"
OPTIONS = ("direct_a", "paired", "prior_first", "prior_last", "prior_soft", "cross_full",
           "cross_soft", "cross_first", "cross_last", "cross_peer")
UPGRADES = OPTIONS[5:]
POLICIES = ("ordinary", "marginal", "repeat", "marginal_quarter", "repeat_quarter",
            "relative_adopt", "learned_adopt", "learned_quarter")


def other_mean(x, dim):
    return (x.sum(dim, keepdim=True) - x) / (x.shape[dim] - 1)


def normalize(x):
    return x / x.square().mean((1, 2), keepdim=True).clamp_min(.000625).sqrt()


def velocity(x):
    ext = F.pad(x, (1, 1), mode="replicate")
    return .5 * (ext[..., 2:] - ext[..., :-2])


def window_cosine(a, b, width):
    x, y = (v.unflatten(-1, (-1, width)) for v in (a, b))
    xy = (x * y).sum((1, 3))
    square = x.square().sum((1, 3)) * y.square().sum((1, 3))
    return (xy / square.clamp_min(1e-8).sqrt()).clamp(-1., 1.)


class CrossDelay(nn.Module):
    """Use held-out time blocks to bound the CG prior and precision updates."""

    def __init__(self, parent, late):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.late = late
        self.in_project = nn.Conv1d(16, 28, 1)
        self.context = nn.Conv1d(28, 28, 7, groups=28, dilation=2, padding=6)
        self.out = nn.Conv1d(56, 4 if late else 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        signal = normalize(x[:, 4:6])
        first = normalize(velocity(signal))
        second = normalize(velocity(first))
        phase = torch.stack((-signal[:, 1], signal[:, 0]), 1)
        delay, curvature, rotation = (window_cosine(axis, x[:, 6:8], 32) for axis in (first, second, phase))
        # Alternating blocks separate the local evidence from the estimate supporting it.
        peer = delay.unflatten(-1, (-1, 2)).mean(-2).flip(-1).repeat(1, delay.shape[-1] // 2)
        agree = (delay * peer).clamp_min(0.).sqrt()
        trust = .15 + .85 * (2.5 * agree).clamp_max(1.)
        extra = torch.stack((delay, peer, curvature, rotation, trust), 1).repeat_interleave(32, 2)
        stem = F.silu(self.in_project(torch.cat((x, extra), 1)))
        trend = F.silu(self.context(stem))
        coeff = self.out(torch.cat((stem, trend), 1)).tanh()
        mask = extra[:, 4:5]
        update = (mask * (first * coeff[:, :1] + .48 * second * coeff[:, 1:2])
                  + .35 * phase * coeff[:, 2:3]).clamp(-1., 1.)
        if self.late:
            update = torch.cat((update, (2. * mask - 1.) * coeff[:, 3:4]), 1)
        return self.parent(x) + .25 * update


def smooth_band(x):
    shaped = x.flatten(0, 1).unsqueeze(1)
    blurred = F.avg_pool1d(F.pad(shaped, (3, 3), mode="circular"), kernel_size=7, stride=1)
    return blurred.reshape_as(x)


class CrossGain(nn.Module):
    """Filter spectral updates by their signed support in the other frames."""

    uses_packet_frames = True

    def __init__(self, parent, late):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.late = late
        self.in_project = nn.Conv1d(14, 28, 1)
        self.context = nn.Conv1d(28, 28, 5, groups=28, dilation=2, padding=4, padding_mode="circular")
        self.out = nn.Conv1d(56, 2 if late else 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        gap = smooth_band(x[:, :, 0] - x[:, :, 1])
        common = other_mean(gap, 1)
        dispersion = (other_mean(gap.square(), 1) - common.square()).clamp_min(0.)
        phase = smooth_band(x[:, :, 6])
        other_phase = other_mean(phase, 1)
        confidence = ((gap * common).clamp_min(0.) / (.012 + dispersion)).tanh()
        concordance = (14. * (phase * other_phase).clamp_min(0.)).tanh()
        extra = torch.stack((gap, common, dispersion.sqrt(), confidence, other_phase, concordance), 2)
        stem = F.silu(self.in_project(torch.cat((x, extra), 2).flatten(0, 1)))
        trend = F.silu(self.context(stem))
        raw = self.out(torch.cat((stem, trend), 1)).unflatten(0, x.shape[:2]).tanh()
        real = raw[:, :, :1] * (.20 + .80 * confidence[:, :, None])
        if self.late:
            phase_update = raw[:, :, 1:2] * (.15 + .85 * concordance[:, :, None])
            update = torch.cat((real, phase_update), 2)
        else:
            update = real
        return self.parent(x.flatten(0, 1)).unflatten(0, x.shape[:2]) + .25 * update


def models_for(old):
    return nn.ModuleDict({key: model(deepcopy(old[key]), key.endswith("late"))
                          for model, branch in ((CrossDelay, "dura"), (CrossGain, "gain"))
                          for key in (f"{branch}_early", f"{branch}_late")}).cuda()


def load_polar(project, side, parent, threshold, clean_cut):
    state = torch.load(project/"runs"/POLAR_PARENT/side/"axis-repeat.pt", map_location="cpu", weights_only=True)
    if (state["side"] != side or state["parent"] != endpoint.PARENT or state["dose"] != DOSE
            or tuple(state["options"]) != axis.OPTIONS or not torch.equal(state["threshold"], threshold)
            or not torch.equal(state["clean_cut"], clean_cut)):
        raise ValueError("Previous polar network differs from the registered side or scope")
    model = axis.models_for(parent)
    model.load_state_dict(state["adapter"], strict=True)
    return model.eval().requires_grad_(False)


def alignment(a, b):
    x, y = q.eq.unit_direction(a), q.eq.unit_direction(b)
    return mix.correlations(x, y).clamp(-1., 1.)


def peer_region(old_d, old_g, new_d, new_g, support, zones):
    ds = (1. - alignment(old_d, new_d)).clamp_min(0.)
    gs = (1. - alignment(old_g, new_g)).clamp_min(0.)
    stability = .5 + .5 * alignment(new_d, new_g)
    local = (ds * gs).sqrt() * stability
    peer = other_mean(local, 1)
    support = support[:, None] & zones[None, :]
    evidence = .65 * local + .35 * torch.minimum(local, peer)
    score = (evidence[:, None] * support).sum(-1) / support.sum(-1).clamp_min(1)
    return zones[score.masked_fill(~support.any(-1), -1.).argmax(1)]


@torch.no_grad()
def observe(y, modules, state, paired, threshold):
    reference, old, new, local, polar = native.trace_variants(state[0], y, modules)
    end, mid = reference
    refs, _, _, _, support, a, cl = q.observe(y, lambda _: (end[:, 0], mid[:, 0]), *state[1:])
    ref = refs[:, 1]
    width = ref.shape[-1] // support.shape[1]
    block = ref.unflatten(-1, (-1, width))
    d, g = axis.stage_pair(old, width)
    dd, gg = axis.stage_pair(new, width)
    old_d, old_g = axis.stage_pair(local, width)
    pd, pg = axis.stage_pair(polar, width)
    pd, pg = axis.branch_axis(pd, pg, axis.unit_phase(block), False)
    weight = marginal.weighted
    direct, history = weight(d, g), weight(old_d, old_g)
    prior_soft = weight(turn.turn(d, pd, .30), turn.turn(g, pg, .30))
    (orig, _), (stage, valid) = mix.stage_basis(y, ref, end, mid, width)
    f, fg, h, grad, _ = mix.features(y, ref, stage, valid)
    paired_menu, _ = mix.branch_proposals(orig, stage, (f, fg, h, grad), paired)
    regions = patch.quarters(support.shape[1], y.device)
    first, last = patch.replace_local(direct, history, regions[[0, 3]]).unbind(1)
    local_region = peer_region(d, g, dd, gg, support, regions)
    proposed = ((dd, gg), (turn.turn(d, dd, .30), turn.turn(g, gg, .30)))
    proposed += tuple((torch.where(mask[..., None], dd, d), torch.where(mask[..., None], gg, g))
                      for mask in (regions[0], regions[3], local_region))
    candidates = (direct, paired_menu[:, (3, 4, 5)], first, last, prior_soft,
                  *(weight(de, ge) for de, ge in proposed))
    alternates = tuple(edit for de, ge in proposed for edit in (weight(d, ge)[:, 0], weight(de, g)[:, 0]))
    stacked = torch.cat((torch.stack(candidates, 1).flatten(1, 2), torch.stack(alternates, 1)), 1)
    wave, support, _ = component.render(y, ref, stacked[:, None], support)
    wave = wave[:, 0]
    count = 3 * len(OPTIONS)
    main = wave[:, :count].unflatten(1, (len(OPTIONS), 3))
    f, context = marginal.iq_features(y, ref, main, support, a[:, 1], cl, threshold, width)
    j, d_only, g_only = (z.unflatten(-1, (-1, width)) - block[:, None] for z in main.unbind(2))
    shape = torch.stack((alignment(j, d_only), alignment(j, g_only), alignment(d_only, g_only)), -1)
    return refs, main, wave[:, count:], torch.cat((f, shape.half()), -1), context, support, a[:, 1], cl


def adoption_data(models, pane, batch):
    _, marginal_score, repeat_score = axis.predict(models, pane, batch)
    f, ctx, support, a, cl, hit, margin = pane
    value, selected = repeat_score[:, 1:].max(1)
    chosen = selected + 1
    ix = torch.arange(len(chosen))
    gap = repeat_score[:, 1:].topk(2).values.diff().neg().squeeze(1)
    score = torch.stack((value, marginal_score[ix, chosen], gap, a, cl, support.float().mean(1)), 1)
    difference = f[ix, chosen].float() - f[:, 0].float()
    pooled = (difference * support[..., None]).sum(1) / support.sum(1, keepdim=True).clamp_min(1)
    feature = torch.cat((score, ctx, pooled), 1)
    count = 3 * len(OPTIONS)
    actual, dense = marginal.effects(hit[:, :count], margin, len(OPTIONS))
    return feature, value, chosen, actual[ix, chosen, 0], dense[ix, chosen, 0]


def train_adoption(panes, models, side, batch):
    features, _, _, outcome, margin = (torch.cat(v) for v in zip(
        *(adoption_data(models, pane, batch) for pane in panes), strict=True))
    valid = torch.cat([pane[2].any(1) for pane in panes])
    features, outcome, margin = (x[valid].cuda() for x in (features, outcome, margin))
    center = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(.02)
    x = ((features - center) / scale).clamp(-8., 8.)
    labels = torch.stack((outcome > 0, outcome < 0), 1).float()
    net = nn.Sequential(nn.Linear(x.shape[1], 24), nn.SiLU(), nn.Linear(24, 3)).cuda()
    rng = torch.Generator().manual_seed(SEED + 93)
    event = (outcome != 0).cpu().nonzero().flatten()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.03)
    for _ in range(ADOPT_STEPS):
        standard = torch.randint(len(x), (96,), generator=rng)
        rare = event[torch.randint(len(event), (32,), generator=rng)] if len(event) else event
        out = net(x[torch.cat((standard, rare))])
        classification = F.binary_cross_entropy_with_logits(out[:len(standard), :2], labels[standard],
                                                             pos_weight=out.new_tensor((4., 6.)))
        scale_loss = F.smooth_l1_loss(out[:, 2], margin[torch.cat((standard, rare))], beta=.18)
        loss = classification + .40 * scale_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not bool(loss.isfinite()):
        raise ValueError("Nonfinite independent adoption fit")
    print(f"{TAG}_ADOPTION", side, len(x), int((outcome > 0).sum()), int((outcome < 0).sum()), flush=True)
    return net.eval().requires_grad_(False), center, scale


@torch.no_grad()
def risk_value(models, adopter, pane, batch):
    net, center, scale = adopter
    feature, raw, action, actual, _ = adoption_data(models, pane, batch)
    z = net(((feature.cuda() - center) / scale).clamp(-8., 8.))
    win, loss = (z[:, :2] - z.new_tensor((4., 6.)).log()).sigmoid().T
    return raw, (win - 1.65 * loss + .04 * z[:, 2]).cpu(), action, actual


def threshold_for(value, effect):
    if not len(value) or not bool(value.isfinite().all()):
        raise ValueError("Invalid independent calibration scores")
    cuts = torch.cat((value.quantile(value.new_tensor((.20, .40, .60, .75, .85, .93, .98))),
                      value.new_tensor((float(value.max()) + .0001,)))).unique(sorted=True)
    best = None
    for level in cuts:
        use = value > level
        good, harm = (int((use & predicate).sum()) for predicate in (effect > 0, effect < 0))
        rank = good - 1.65 * harm, -harm, -int(use.sum())
        if best is None or rank > best[0]:
            best = rank, dict(cut=float(level), repairs=good, harms=harm, switches=int(use.sum()), eligible=len(use))
    return best[1]


def calibrate(models, adopter, panes, threshold, batch):
    values, learned, events = [], [], []
    for pane in panes[1:]:
        raw, risk, _, effect = risk_value(models, adopter, pane, batch)
        valid = pane[2].any(1) & (pane[3] > threshold[-1])
        values.append(raw[valid])
        learned.append(risk[valid])
        events.append(effect[valid])
    event = torch.cat(events)
    return dict(relative=threshold_for(torch.cat(values), event), learned=threshold_for(torch.cat(learned), event))


def force_count(value, action, write):
    ids = write.nonzero().flatten()
    picked = ids[value[ids].argsort(descending=True, stable=True)[:len(ids)//4]]
    out = torch.zeros_like(action)
    out[picked] = action[picked]
    return out


def summarize(pane, scores, adoption, calibration, threshold, cutoff):
    _, _, support, value, clean, hit, _ = pane
    count = 3 * len(OPTIONS)
    joint, dura, gain = hit[:, :count].unflatten(1, (len(OPTIONS), 3)).unbind(2)
    raw, ref, baseline, pawr = hit[:, count:count+4].T
    controls = hit[:, count+4:]
    available = support.any(1)
    fallback = torch.where(clean >= cutoff, raw, ref)
    cmp = q.ratio.residual.fixed.robust.compare
    valid = torch.ones_like(available)
    ids = torch.arange(len(available))
    ordinary, marginal_score, repeated = scores
    score, risk, action, _ = adoption
    candidate = torch.where(score > calibration["relative"]["cut"], action, 0)
    learned = torch.where(risk > calibration["learned"]["cut"], action, 0)
    novel = ~joint[:, :5].any(1) & joint[:, 5:].any(1) & ~ref
    result = dict(rows=len(ids), native=int(baseline.sum()), pawr=int(pawr.sum()), ref=int(ref.sum()),
                  support=int(available.sum()), windows=int(support.sum()), coverage={})
    for i, rate in enumerate(RATES):
        result["coverage"][str(rate)] = rate_result = {}
        for mode, write in (("fixed", available & (value > threshold[i])), ("matched", q.stage.ranked_write(available, value, rate))):
            can_fix = ~joint[:, 0] & joint.any(1) & write
            page = rate_result[mode] = dict(writes=int(write.sum()), possible=int(can_fix.sum()),
                                           novel=int((novel & write).sum()), options={}, replacements={})
            indices = tuple(torch.full_like(ids, j) for j in range(len(OPTIONS))) + (
                ordinary.argmax(1), marginal_score.argmax(1), repeated.argmax(1), marginal.quarter(marginal_score, write),
                marginal.quarter(repeated, write), candidate, learned, force_count(risk, action, write))
            for name, selected in zip((*OPTIONS, *POLICIES), indices, strict=True):
                current = joint[ids, selected]
                out = torch.where(write, current, fallback)
                both_needed = write & current & ~dura[ids, selected] & ~gain[ids, selected]
                page["options"][name] = dict(vs_native=cmp(out, baseline, valid), vs_pawr=cmp(out, pawr, valid),
                    vs_direct=cmp(current, joint[:, 0], write), vs_gain=cmp(current, gain[ids, selected], write),
                    vs_dura=cmp(current, dura[ids, selected], write), missed=int((can_fix & ~current).sum()),
                    selected=torch.bincount(selected[write], minlength=len(OPTIONS)).tolist(),
                    joint_only=int(both_needed.sum()),
                    joint_only_repairs=int((both_needed & ~joint[:, 0]).sum()))
            for j, name in enumerate(UPGRADES):
                out = joint[:, 5+j]
                page["replacements"][name] = dict(both=cmp(out, joint[:, 0], write),
                    dura=cmp(out, controls[:, 2*j], write), gain=cmp(out, controls[:, 2*j+1], write))
    return result


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    reference, paired, threshold, clean_cut = route.parent_models(project, side)
    old = endpoint.load_parent(project, side, threshold, clean_cut)
    local = axis.load_patch(project, side, old, threshold, clean_cut)
    polar = load_polar(project, side, old, threshold, clean_cut)
    torch.manual_seed(SEED)
    new = models_for(old)
    modules = reference, old, new, local, polar
    choose_ref = partial(endpoint.common_reference, paths=paths, selector=selector)
    collection = partial(axis.collect, observer=observe, option_count=len(OPTIONS), tag=TAG)
    with torch.no_grad():
        y = torch.randn(2, 256 if side == "wisig" else 8192, device="cuda", dtype=torch.complex64)
        refs, wave, controls, f, context, support, *_ = observe(y, modules, state, paired, threshold)
        torch.testing.assert_close(choose_ref(y), refs[:, 1], rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(wave[:, 0], wave[:, 5], rtol=3e-5, atol=3e-6)
        test = marginal.MarginalHead(f.shape[-1]).cuda()(f.float(), context, support)
        if controls.shape != (2, 2*len(UPGRADES), y.shape[-1]) or not bool(test.isfinite().all()):
            raise ValueError("Invalid real checkpoint cross-window matched candidate smoke")
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    excluded = tuple(((450, 450), prior) for prior in (marginal.SEED, patch.SEED, axis.SEED))
    bank, branch, joined, fit, tune, held, panels = marginal.source_roles(project, side, seed=SEED, extra_exclusions=excluded)
    cache = native.fit_cache(project, side, paths, bank, branch, batch, reference=choose_ref)
    trace = native.train(paths, new, cache, side, objective=axis.polar_loss, steps=BRANCH_STEPS,
                         seed=SEED, lr=.00024, uses_reference=True)
    new.eval().requires_grad_(False)
    del cache
    data = collection(project, side, modules, state, paired, reader, joined, fit, batch, threshold, "fit")
    slices = torch.randperm(len(fit), generator=torch.Generator().manual_seed(SEED + 17)).split((1200, 300))
    rank_fit, adopt_fit = ([tuple(x[part] for x in pane) for pane in data] for part in slices)
    del data
    models = marginal.fit_head(rank_fit, side, threshold, option_count=len(OPTIONS), seed=SEED, steps=RANK_STEPS)
    models["repeat"] = axis.fit_repeat(rank_fit, side, threshold, option_count=len(OPTIONS), seed=SEED, steps=RANK_STEPS, tag=TAG)
    del rank_fit
    adopter = train_adoption(adopt_fit, models, side, batch)
    del adopt_fit
    cal = calibrate(models, adopter, collection(project, side, modules, state, paired, reader, bank, tune,
                                                batch, threshold, "cal"), threshold, batch)
    gate, center, scale = adopter
    q.compact.save(out/"cross-window.pt", dict(side=side, parent=endpoint.PARENT, dose=DOSE, options=OPTIONS,
        adapter=new.state_dict(), ranking=models.state_dict(), adoption=gate.state_dict(), center=center, scale=scale,
        calibration=cal, threshold=threshold, clean_cut=clean_cut))
    results = []
    for rows in panels:
        panes = collection(project, side, modules, state, paired, reader, held, rows, batch, threshold, "hold")
        results.append([summarize(p, axis.predict(models, p, batch), risk_value(models, adopter, p, batch), cal, threshold, clean_cut)
                        for p in panes])
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, dose=DOSE, branch_fit=len(branch), gate_fit=len(fit),
        rank_fit=1200, adopt_fit=300, tune=len(tune), hold=[len(rows) for rows in panels], fit_scenes=axis.SCENES,
        options=OPTIONS, readouts=(*OPTIONS, *POLICIES), traces=trace, calibration=cal, panels=results,
        elapsed_seconds=time.perf_counter() - start,
        claim="Independent single-side source-U stages, fixed observations, and separately trained acceptance."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    output = args.run/args.side
    if (output/"cross-window.pt").exists() or (output/"source-u.json").exists():
        raise FileExistsError("Cross-window run output already exists")
    run(args.project, args.side, output, 24 if args.side == "wisig" else 8)
