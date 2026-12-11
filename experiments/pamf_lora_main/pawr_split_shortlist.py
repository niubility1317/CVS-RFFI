"""Learn when a runner-up waveform improves on the consistency winner."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_opportunity as op


main_study, audit, policy, model = op.main_study, op.audit, op.policy, op.model
study, dual, prior, previous, compact = op.study, op.dual, op.prior, op.previous, op.compact
SCENES, PANELS, BASE, RATES = op.SCENES, op.PANELS, op.BASE, op.RATES
OP_RUN = "20261211-phase1-pawr-opportunity-adoption-lora-wisig-s2026121369-r01"
MODES = ("top1", "relative3", "protected5")
NAMES = tuple(f"{mode}_{rate:.2f}" for mode in MODES for rate in RATES)
SEED, PANEL_SEED = 2026121381, 2026121383
RANK_STEPS, ADOPTION_STEPS = 1600, 1200
K = 5


def shortlist(score, waves):
    cost = -score
    columns = []
    for _ in range(K):
        best = prior.prev.route.minimum(cost, waves)
        columns.append(best)
        cost = cost.scatter(1, best[:, None], torch.inf)
    return torch.stack(columns, 1)


def observe(y, paths, parent, legacy):
    waves, windows, x, p, _, ref = model.observe(y, paths, parent)
    value = model.merit(legacy(x, p), ref)
    top = shortlist(value, waves)
    idx = torch.arange(len(y), device=y.device)
    context = torch.stack([policy.feature(value, x, p, j, ref) for j in top.T], 1)
    reference = torch.cat((x[idx, ref], p[idx, ref]), 1)
    blocks = windows[idx[:, None], top, 12:].unflatten(-1, (8, -1)).mean(-1).transpose(-1, -2)
    merit_gap = value.gather(1, top[:, :1]) - value.gather(1, top[:, 1:])
    return waves, ref, top, context, reference, blocks, merit_gap


class RelativeRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.window = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 16))
        self.rank = nn.Sequential(nn.LayerNorm(269), nn.Linear(269, 80), nn.SiLU(),
                                  nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, context, blocks, gap):
        first = context[:, :1].expand_as(context[:, 1:])
        first_block = blocks[:, :1].expand_as(blocks[:, 1:])
        local = self.window(torch.cat((first_block, blocks[:, 1:]-first_block), -1))
        pair = torch.cat((first, context[:, 1:]-first, local.mean(-2), local.amax(-2), gap[..., None]), -1)
        return self.rank(pair)


def relative_loss(logits, delta, margin, weight):
    event = F.cross_entropy(logits[..., :3].transpose(1, 2), delta+1,
                            weight=logits.new_tensor((3., 1., 5.)), reduction="none")
    soft = F.smooth_l1_loss(logits[..., 3].tanh(), margin, reduction="none")
    return ((event+.35*soft).mean(1)*weight).sum()/weight.sum()


def choose(logits):
    p = (logits[..., :3]-logits.new_tensor((3., 1., 5.)).log()).softmax(-1)
    down, _, up = p.unbind(-1)
    def select(utility):
        v, i = utility.max(1)
        return torch.where(v > 0., i+1, 0)
    first = torch.zeros(len(logits), dtype=torch.long, device=logits.device)
    return torch.stack((first, select((up-down)[:, :2]), select(up-2.5*down)), 1)


@torch.no_grad()
def cache(project, side, paths, parent, teacher, legacy, bank, rows, batch):
    classes = dual.identity.CLASSES_PER_SIDE[side]
    clean = torch.cat([teacher(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)])
    result = []
    for view, received in enumerate(prior.prev.source_views(project, side, bank, rows)):
        for i in range(0, len(rows), batch):
            y = received[i:i+batch].cuda()
            waves, ref, top, info, r, blocks, gap = observe(y, paths, parent, legacy)
            idx = torch.arange(len(y), device=y.device)[:, None]
            cols = torch.cat((ref[:, None], top), 1)
            candidates = waves[idx, cols]
            changed = (candidates[:, 1:] != candidates[:, :1]).any(-1)
            pred = study.classified(teacher, candidates, batch, classes)
            hits, _, margin, weight = policy.targets(clean[i:i+batch], pred, torch.zeros_like(ref))
            result.append(tuple(x.cpu() for x in (info, r, blocks, gap, hits, margin, weight,
                                                   torch.full_like(ref, view == 0, dtype=torch.bool), changed)))
        print("PAWR_SHORTLIST_U_CACHE", side, view, len(rows), flush=True)
    data = tuple(torch.cat(v) for v in zip(*result, strict=True))
    if not all(bool(t.isfinite().all()) for t in data):
        raise ValueError("Nonfinite local waveform evidence or teacher supervision")
    return data


def fit_rank(net, data, side):
    f, _, blocks, gap, hit, margin, weight, _, _ = data
    delta = hit[:, 2:].long()-hit[:, 1:2].long()
    change = (margin[:, 2:]-margin[:, 1:2])*.5
    rng = torch.Generator().manual_seed(SEED)
    optim = torch.optim.AdamW(net.parameters(), lr=.0004, weight_decay=.002)
    rare = torch.where((delta > 0).any(1))[0]
    for step in range(1, RANK_STEPS+1):
        ix = torch.randint(len(f), (48 if len(rare) else 64,), generator=rng)
        if len(rare):
            ix = torch.cat((ix, rare[torch.randint(len(rare), (16,), generator=rng)]))
            probability = .75+.25*len(f)*(delta[ix] > 0).any(1)/len(rare)
            weight_i = weight[ix]/probability
        else:
            weight_i = weight[ix]
        loss = relative_loss(net(f[ix].cuda(), blocks[ix].cuda(), gap[ix].cuda()),
                             delta[ix].cuda(), change[ix].cuda(), weight_i.cuda())
        dual.step_update(loss, optim, list(net.parameters()))
        optim.step()
        if step in (1, 800, RANK_STEPS):
            print("PAWR_SHORTLIST_RANK", side, step, float(loss.detach()), flush=True)
    net.eval().requires_grad_(False)
    return dict(upgrades=int((delta > 0).sum()), downgrades=int((delta < 0).sum()))


@torch.no_grad()
def proposals(net, data, batch):
    context, reference, blocks, gap, hit, _, weight, clean, changed = data
    actions = torch.cat([choose(net(f.cuda(), b.cuda(), g.cuda())).cpu()
                         for f, b, g in zip(context.split(batch), blocks.split(batch), gap.split(batch), strict=True)])
    idx = torch.arange(len(context))[:, None]
    return [(context[idx[:, 0], j], reference, hit[idx, torch.stack((torch.zeros_like(j), j+1), 1)],
             clean, weight, changed[idx[:, 0], j]) for j in actions.T]


def fit_gate(net, data, side, mode):
    f, ref, hit, clean, weight, _ = data
    before, after = hit.unbind(1)
    repairs = torch.where(after & ~before)[0]
    rng = torch.Generator().manual_seed(SEED)
    optim = torch.optim.AdamW(net.parameters(), lr=.0004, weight_decay=.002)
    for step in range(1, ADOPTION_STEPS+1):
        ix = torch.randint(len(f), (48 if len(repairs) else 64,), generator=rng)
        if len(repairs):
            ix = torch.cat((ix, repairs[torch.randint(len(repairs), (16,), generator=rng)]))
            probability = .75+.25*len(f)*(after[ix] & ~before[ix])/len(repairs)
            weight_i = weight[ix]/probability
        else:
            weight_i = weight[ix]
        loss = op.fit_loss(net(f[ix].cuda(), ref[ix].cuda()), before[ix].cuda(),
                           after[ix].cuda(), clean[ix].cuda(), weight_i.cuda())
        dual.step_update(loss, optim, list(net.parameters()))
        optim.step()
        if step in (1, 600, ADOPTION_STEPS):
            print("PAWR_SHORTLIST_ADOPTION", side, mode, step, float(loss.detach()), flush=True)
    net.eval().requires_grad_(False)


@torch.no_grad()
def threshold(net, data, n):
    f, r, h, _, _, editable = data
    before, after = h.unbind(1)
    utility, clean = op.risk(net(f.cuda(), r.cuda()).cpu())
    eligible = editable[n:]
    if not bool(eligible.any()):
        raise ValueError("Calibration has no editable disturbed waveforms")
    best = None
    for penalty in op.CLEAN_COST:
        value = utility-penalty*clean
        ordered = value[n:][eligible].sort(descending=True).values
        cuts = []
        profile = {}
        for rate in RATES:
            k = min(len(ordered), max(1, int(rate*len(eligible))))
            cutoff = torch.nextafter(ordered[k-1], ordered.new_tensor(-torch.inf))
            use = (value > cutoff) & editable
            a, b = before[n:], after[n:]
            gain = int((use[n:]&b&~a).sum())
            harm = int((use[n:]&a&~b).sum())
            clean_harm = int((use[:n]&before[:n]&~after[:n]).sum())
            profile[f"{rate:.2f}"] = dict(edits=int(use[n:].sum()), gain=gain, harm=harm,
                clean_edits=int(use[:n].sum()), clean_harm=clean_harm, clean_cost=penalty)
            cuts.append(cutoff)
        key = (sum(z["gain"]-1.5*z["harm"]-2*z["clean_harm"]-.025*z["clean_edits"]
                   for z in profile.values()), -penalty)
        if best is None or key > best[0]:
            best = key, torch.stack(cuts), penalty, profile
    return best[1:]


def source_models(project, side):
    paths, parent = prior.source_parent(project, side)
    legacy = main_study.load(project/"runs"/op.PARENT/side, side)[0][0]
    return paths, parent, legacy


def fit(project, side, out, batch):
    start = time.perf_counter()
    paths, parent, legacy = source_models(project, side)
    teacher = dual.identity.reader(project, side)
    study.smoke(paths, parent, teacher, side)
    bank, rank_rows, historical_hold = compact.source(project, side)
    adopt_rows, cal_rows = op.input_split(bank, rank_rows, historical_hold)
    if len(np.unique(np.concatenate((rank_rows, adopt_rows, cal_rows)))) != 1800:
        raise ValueError("Ranking, adoption and calibration packet IDs must be disjoint")
    torch.manual_seed(SEED)
    ranker = RelativeRank().cuda()
    profile_rank = fit_rank(ranker, cache(project, side, paths, parent, teacher, legacy, bank, rank_rows, batch), side)
    gates = [op.Opportunity().cuda() for _ in MODES]
    frozen = torch.load(project/"runs"/OP_RUN/side/"opportunity.pt", map_location="cpu", weights_only=True)
    if frozen["side"] != side or frozen["parent"] != op.PARENT:
        raise ValueError("Scope mismatch in the frozen single-domain adoption control")
    gates[0].load_state_dict(frozen["state"], strict=True)
    gates[0].eval().requires_grad_(False)
    adopt = cache(project, side, paths, parent, teacher, legacy, bank, adopt_rows, batch)
    for net, data, name in zip(gates[1:], proposals(ranker, adopt, batch)[1:], MODES[1:], strict=True):
        fit_gate(net, data, side, name)
    del adopt
    cal = cache(project, side, paths, parent, teacher, legacy, bank, cal_rows, batch)
    results = [(frozen["cuts"][3], float(frozen["penalty"]), "frozen")]
    results.extend(threshold(g, d, len(cal_rows)) for g, d in
                   zip(gates[1:], proposals(ranker, cal, batch)[1:], strict=True))
    cut, penalty, profile = zip(*results, strict=True)
    compact.save(out/"shortlist.pt", dict(side=side, parent=OP_RUN, modes=MODES, ranker=ranker.state_dict(),
                 gates=[g.state_dict() for g in gates], cut=torch.stack(cut), penalty=penalty))
    dual.bench.write_json(out/"fit.json", dict(side=side, rank_packets=len(rank_rows),
        adopt_packets=len(adopt_rows), cal_packets=len(cal_rows), rank=profile_rank,
        calibration=dict(zip(MODES, profile, strict=True)), seconds=time.perf_counter()-start))
    print("PAWR_SHORTLIST_POLICY_FROZEN", side, flush=True)


def prepare(project, side, out):
    root = project/"runs"
    used = (root/previous.old.ORACLE_RUN/side/"fresh",
            *[root/run/side/p for run in (previous.previous, audit.CONTINUATION, audit.FOCUSED,
                                         op.PARENT, OP_RUN) for p in PANELS])
    study.prepare_panel(project, side, out/"hold0", PANEL_SEED, used)
    study.prepare_panel(project, side, out/"hold1", PANEL_SEED+2, (*used, out/"hold0"))
    print("PAWR_SPLIT_HELD_READY", side, flush=True)


class Recovery(nn.Module):
    """Select a waveform from both recovery branches using IQ alone."""
    def __init__(self, paths, parent, legacy, ranker, gates, cut, penalty, mode, rate):
        super().__init__()
        self.paths, self.parent, self.legacy = paths, parent, legacy
        self.ranker, self.gates = ranker, nn.ModuleList(gates)
        self.mode, self.rate = MODES.index(mode), RATES.index(rate)
        self.register_buffer("cut", torch.as_tensor(cut))
        self.register_buffer("penalty", torch.as_tensor(penalty))

    def actions(self, y):
        waves, ref, top, f, x, blocks, gap = observe(y, self.paths, self.parent, self.legacy)
        choice = choose(self.ranker(f, blocks, gap))
        idx = torch.arange(len(y), device=y.device)
        value = []
        for k, gate in enumerate(self.gates):
            utility, clean = op.risk(gate(f[idx, choice[:, k]], x))
            value.append(utility-self.penalty[k]*clean)
        scores = torch.stack(value, 1)
        wave_idx = top.gather(1, choice)
        changed = (waves[idx[:, None], wave_idx] != waves[idx, ref][:, None]).any(-1)
        use = (scores[:, :, None] > self.cut) & changed[:, :, None]
        return waves, ref, top, wave_idx, scores, use, changed

    def forward(self, y):
        waves, ref, _, selected, _, use, _ = self.actions(y)
        return model.branch.selected_iq(waves, torch.where(use[:, self.mode, self.rate], selected[:, self.mode], ref))


@torch.no_grad()
def predict(project, side, out, panel, batch):
    paths, parent, legacy = source_models(project, side)
    reader = dual.identity.reader(project, side)
    saved = torch.load(out/"shortlist.pt", map_location="cpu", weights_only=True)
    if (saved["side"] != side or saved["parent"] != OP_RUN or tuple(saved["modes"]) != MODES
            or saved["cut"].shape != (len(MODES), len(RATES)) or not bool(saved["cut"].isfinite().all())):
        raise ValueError("Expected the frozen same-domain shortlist policy")
    ranker = RelativeRank().cuda()
    ranker.load_state_dict(saved["ranker"], strict=True)
    gates = [op.Opportunity().cuda() for _ in MODES]
    for g, state in zip(gates, saved["gates"], strict=True):
        g.load_state_dict(state, strict=True)
    policy_net = Recovery(paths, parent, legacy, ranker, gates, saved["cut"], saved["penalty"],
                          MODES[0], RATES[0]).cuda().eval()
    native, amp, dose, cap = compact.teacher(project, side)
    folder, ids, rx, day, _ = study.panel(project, side, out, panel)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    parts = []
    for view in SCENES:
        data = audit.wave_view(folder, side, view, ids, rx, day)
        rows = []
        for i in range(0, len(ids), batch):
            y = dual.io.arr_tensor(data[i:i+batch], "cuda:0")
            waves, ref, top, picks, score, use, changed = policy_net.actions(y)
            idx = torch.arange(len(y), device=y.device)[:, None]
            cols = torch.cat((torch.zeros_like(ref[:, None]), torch.ones_like(ref[:, None]),
                              ref[:, None], top, picks), 1)
            tx = study.classified(reader, waves[idx, cols], batch, classes).argmax(2)
            fixed = reader(compact.forward(native, amp, dose, cap, y).contiguous()).argmax(1)
            baseline = torch.stack((tx[:, 0 if side == "wisig" else 1], fixed, tx[:, 2]), 1)
            preds = torch.cat((baseline, tx[:, :2], tx[:, 3:]), 1)
            rows.append(tuple(np.asarray(v.T.tolist(), dtype=d) for v, d in
                              ((preds, np.int16), (score, np.float32), (use.flatten(1), bool),
                               (picks, np.int8), (top, np.int8), (changed, bool))))
        parts.append(tuple(np.concatenate(v, axis=-1) for v in zip(*rows, strict=True)))
        print("PAWR_SHORTLIST_PREDICTED", side, panel, view, flush=True)
    pred, value, use, picked, top, changed = (np.stack(v) for v in zip(*parts, strict=True))
    dual.bench.save_npz(out/f"{panel}-policy.npz", side=side, panel=panel, ids=ids, rx=rx, day=day,
        views=SCENES, modes=MODES, names=NAMES, pred=pred, value=value, use=use, picked=picked, top=top, changed=changed)
    print("PAWR_SHORTLIST_PREDICTIONS_FROZEN", side, panel, flush=True)


def effect(q, ref, use):
    return dict(edits=int(use.sum()), gain=int((use&q&~ref).sum()), harm=int((use&~q&ref).sum()))


def matched_edits(score, q, ref, support, rx):
    eligible = np.flatnonzero(support)
    order = eligible[np.argsort(-score.ravel()[eligible], kind="stable")]
    all_rows = np.ones_like(ref)
    result = {}
    for rate in previous.audit.RATES:
        n = max(1, int(rate*ref.size))
        if n > len(order):
            result[str(rate)] = dict(eligible=len(order), requested=n, sufficient=False)
            continue
        use = np.zeros_like(ref)
        use.ravel()[order[:n]] = True
        result[str(rate)] = dict(dual.packet.pair_summary(np.where(use, q, ref), ref, all_rows, rx),
                                 edited=n, sufficient=True)
    return dict(eligible=len(order), curve=result)


def summary(c, value, use, picked, top, changed, rx):
    base = dict(zip(BASE, c[:, :3].sum(2).T.tolist(), strict=True))
    reference, endpoints = c[:, 2], c[:, 3:5]
    options, proposals_ = c[:, 5:5+K], c[:, 5+K:]
    mask = np.ones_like(reference[1:])
    ranking = {}
    coverage = {}
    deployment = {}
    for i, mode in enumerate(MODES):
        q = proposals_[:, i]
        winner = options[:, 0]
        n = (1, 3, K)[i]
        possible = options[1:, :n].any(1)
        k = picked[:, i]
        swapped = k != top[:, 0]
        ranking[mode] = dict(
            rank_switch=effect(q[1:], winner[1:], swapped[1:]),
            repair_available=int((possible&~reference[1:]).sum()),
            correct_first=int((q[1:]&~reference[1:]).sum()),
            wrong_first=int((~q[1:]&reference[1:]).sum()),
            censored_noops=int((~changed[1:, i]).sum()))
        coverage[mode] = matched_edits(value[1:, i], q[1:], reference[1:], changed[1:, i], rx)
        for j, rate in enumerate(RATES):
            chosen = use[:, i*len(RATES)+j]
            final = np.where(chosen, q, reference)
            row = dict(correct=final.sum(1).tolist(), clean_edits=int(chosen[0].sum()),
                       **effect(q[1:], reference[1:], chosen[1:]))
            for e, label in enumerate(BASE):
                row[label] = dual.packet.pair_summary(final[1:], c[1:, e], mask, rx)
            both_wrong = ~endpoints[1:].any(1)
            row["both_endpoints_wrong_repaired"] = int((chosen[1:]&q[1:]&both_wrong).sum())
            supports = ((k == 0), (k == 1), ((k >= 2)&(k % 2 == 0)), ((k >= 2)&(k % 2 == 1)))
            row["paths"] = {name:effect(q[1:], reference[1:], (chosen&z)[1:])
                            for name, z in zip(("dura", "gain", "local_from_dura", "local_from_gain"),
                                               supports, strict=True)}
            deployment[f"{mode}_{rate:.2f}"] = row
    return dict(baselines=base, endpoints=endpoints.sum(2).T.tolist(), ranking=ranking,
                coverage=coverage, policies=deployment)


def score(project, side, out):
    ready = []
    for panel in PANELS:
        _, ids, rx, day, _ = study.panel(project, side, out, panel)
        path = out/f"{panel}-policy.npz"
        d = dual.bench.load_npz(path)
        pred, v, use, k, top, changed = (d[x] for x in ("pred", "value", "use", "picked", "top", "changed"))
        dims = (7, len(MODES), len(ids))
        if (str(d["side"]) != side or str(d["panel"]) != panel or tuple(d["views"]) != SCENES
                or tuple(d["modes"]) != MODES or tuple(d["names"]) != NAMES
                or pred.shape != (7, 5+K+len(MODES), len(ids))
                or v.shape != dims or k.shape != dims or changed.shape != dims
                or use.shape != (7, len(NAMES), len(ids)) or top.shape != (7, K, len(ids))
                or not np.isfinite(v).all() or min(k.min(), top.min()) < 0
                or max(k.max(), top.max()) >= len(audit.CANDIDATES)
                or np.any(use.reshape(7, len(MODES), len(RATES), -1)&~changed[:, :, None])
                or pred.min() < 0 or pred.max() >= dual.identity.CLASSES_PER_SIDE[side]
                or any(not np.array_equal(d[q], x) for q, x in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))
                or (ready and np.intersect1d(ready[0][0], ids).size)):
            raise ValueError("Valid non-overlapping predictions required before source truth")
        ready.append((ids, rx, pred, v, use, k, top, changed))
    rows = []
    for ids, rx, pred, v, use, k, top, changed in ready:
        truth = dual.identity.source_truth(project, side, ids, rx)
        rows.append((pred == truth[None, None, :], v, use, k, top, changed, rx))
    panels = {p:summary(*r) for p, r in zip(PANELS, rows, strict=True)}
    total = summary(*(np.concatenate(a, axis=-1) for a in zip(*rows, strict=True)))
    formal = {}
    for name, r in total["policies"].items():
        formal[name] = all(r[baseline]["ci95_pp"][0] > 0 and
            all(s["policies"][name][baseline]["net"] > 0 and s["policies"][name]["edits"] > 0 and
                s["policies"][name]["correct"][0] >= s["baselines"][baseline][0] for s in panels.values())
            for baseline in BASE[:2])
    dual.bench.write_json(out/"scores.json", dict(side=side, combined=total, panels=panels, formal=formal))
    print("PAWR_SHORTLIST_TRUTH_LAST", side, formal, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "prepare", "predict", "score"))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--panel", choices=PANELS)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    out = a.root/a.side
    if a.stage == "fit":
        fit(a.project, a.side, out, a.batch)
    elif a.stage == "prepare":
        prepare(a.project, a.side, out)
    elif a.stage == "score":
        score(a.project, a.side, out)
    elif a.panel:
        predict(a.project, a.side, out, a.panel, a.batch)
    else:
        p.error("predict requires a panel")


if __name__ == "__main__":
    main()
