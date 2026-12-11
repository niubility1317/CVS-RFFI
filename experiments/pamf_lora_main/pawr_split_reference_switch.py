"""Learn the paired utility of switching the IQ-selected PAWR reference."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_crossfit_reference as cross


adoption, fixed, study, prior, compact, dual, eq, stage = cross.adoption, cross.fixed, cross.study, cross.prior, cross.compact, cross.dual, cross.eq, cross.stage
SEED, STEPS = 2026121547, 3000
RATES = (.005, .01, .02, .05)
MODES = ("absolute", "paired", "protect")
COSTS = (1., 1., 2.5)


def observe(y, end):
    width = 32 if y.shape[-1] == 256 else 128
    level = eq.power(y).sqrt().clamp_min(1e-7)
    reference = end / level[:, None, None]
    observed = y / level[:, None]
    alt = reference.flip(1)
    wave = torch.stack((observed[:, None].expand_as(reference), reference, alt,
                        observed[:, None] - reference, alt - reference), 2)
    phase = (reference / reference.abs().clamp_min(.04)).conj()
    canonical = wave * phase[:, :, None]
    samples = torch.cat((canonical.real, canonical.imag, canonical.abs()), 2).clamp(-12., 12.)
    samples = samples.unflatten(-1, (-1, width)).transpose(2, 3)
    meta = []
    for k in (0, 1):
        a = end[:, k]
        h, r, disagreement = cross.crossfit(y, a, width)
        error = eq.power(r) / level.square()
        disagreement = disagreement[:, None].clamp(0., 12.)
        evidence = adoption.phase_evidence(y, a, width)
        meta.append(torch.cat((error[:, None].clamp(0., 12.), disagreement, evidence,
                               (eq.power(y-a).sqrt() / level)[:, None].clamp(0., 12.),
                               h.abs().mean((1, 2))[:, None].clamp(0., 12.)), 1))
    return samples, torch.stack(meta, 1)


class Switch(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv1d(15, 24, 7, stride=2, padding=3), nn.GroupNorm(4, 24), nn.SiLU(),
                                  nn.Conv1d(24, 40, 5, stride=2, padding=2), nn.GroupNorm(5, 40), nn.SiLU(),
                                  nn.AdaptiveAvgPool1d(2))
        self.window = nn.Linear(80, 80)
        self.attn = nn.MultiheadAttention(80, 4, batch_first=True)
        self.context = nn.Sequential(nn.LayerNorm(168), nn.Linear(168, 96), nn.SiLU())
        self.quality = nn.Linear(96, 2)
        self.transition = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 4))

    def forward(self, raw, meta, anchor):
        n, a, w, c, l = raw.shape
        x = self.fine(raw.reshape(n*a*w, c, l)).reshape(n*a, w, 80)
        x = self.window(x).unflatten(1, (4, -1)).mean(2)
        x = x + self.attn(x, x, x, need_weights=False)[0]
        evidence = torch.cat((x.mean(1), x.amax(1)), 1).reshape(n, a, -1)
        context = self.context(torch.cat((evidence, meta), 2))
        row = torch.arange(n, device=raw.device)
        own, other = context[row, anchor], context[row, 1-anchor]
        transition = self.transition(torch.cat((own, other - own), 1))
        return self.quality(context), transition


@torch.no_grad()
def cache(project, side, paths, parent, direction, teacher, bank, rows, kind, batch):
    if kind != "cal":
        label = torch.cat([teacher(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if kind == "held":
        rank = adoption.load_rank(project, side)
        model, amp, dose, cap = compact.teacher(project, side)
        threshold = cross.previous.cutoff(project, side)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    panes = []
    for v, packets in enumerate(prior.prev.source_views(project, side, bank, rows)):
        parts = []
        for i in range(0, len(packets), batch):
            y = packets[i:i+batch].cuda()
            end, mid = paths(y)
            anchor = study.parent_index(y, end, mid, parent)
            waves = end
            x, meta = observe(y, end)
            if kind == "held":
                _, ref, choice, _, s, _, ctrl, _, _ = adoption.observe(y, paths, parent, direction, rank, gate_features=False)
                edited = (ctrl[:, 1] > threshold) & s.any(1)
                prior_out = torch.where(edited[:, None], choice, ref)
                waves = torch.cat((end, torch.stack((compact.forward(model, amp, dose, cap, y), prior_out), 1)), 1)
            if kind == "cal":
                hit = torch.empty((len(y), 0), dtype=torch.bool, device=y.device)
                margin = torch.empty((len(y), 0), device=y.device)
            else:
                logits = study.classified(teacher, waves, batch, classes)
                truth = label[i:i+len(y)]
                hit = logits.argmax(2) == truth[:, None]
                margin = stage.target_margin(logits[:, :2], truth)
            parts.append(tuple(t.cpu() for t in (x.half(), meta, anchor, hit, margin)))
        panes.append(tuple(torch.cat(z) for z in zip(*parts, strict=True)))
        if not all(bool(t.isfinite().all()) for t in panes[-1]):
            raise ValueError("Nonfinite endpoint switch evidence")
        print("PAWR_REFERENCE_SWITCH_CACHE", side, kind, v, len(rows), flush=True)
    return panes


def fit(data, side):
    x, meta, anchor, hit, margin = (torch.cat(z) for z in zip(*data, strict=True))
    row = torch.arange(len(x))
    delta = hit[row, 1-anchor].long() - hit[row, anchor].long()
    moves = torch.where(delta != 0)[0]
    if not len(moves):
        raise ValueError("No source-U reference disagreement for paired supervision")
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Switch().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00035, weight_decay=.006)
    for step in range(1, STEPS+1):
        j = torch.cat((torch.randint(len(x), (18,), generator=rng), moves[torch.randint(len(moves), (6,), generator=rng)]))
        point, swap = model(x[j].float().cuda(), meta[j].cuda(), anchor[j].cuda())
        hits, m = hit[j].float().cuda(), margin[j].cuda()
        own, other = margin[j, anchor[j]], margin[j, 1-anchor[j]]
        event = delta[j].cuda()
        importance = (.75 + .25 * (len(x)/len(moves)) * (event != 0)).reciprocal()
        local = F.binary_cross_entropy_with_logits(point[..., 0], hits, reduction="none")
        local = local + .45 * F.smooth_l1_loss(point[..., 1], (m/2.).asinh(), reduction="none")
        cat = F.cross_entropy(swap[:, :3], event+1, weight=swap.new_tensor((3., 1., 3.)), reduction="none")
        paired = F.smooth_l1_loss(swap[:, 3], ((other-own).cuda()/1.5).asinh(), reduction="none")
        objective = ((local.mean(1) + cat + .55 * paired) * importance).sum() / importance.sum()
        dual.step_update(objective, opt, list(model.parameters()))
        opt.step()
        if step in (1,800,1800,STEPS):
            print("PAWR_REFERENCE_SWITCH_FIT", side, step, float(objective.detach()), flush=True)
    return model.eval().requires_grad_(False), torch.bincount(delta+1, minlength=3).tolist()


@torch.no_grad()
def utility(model, data, batch):
    raw, meta, anchor, _, _ = data
    outputs = []
    for x, m, a in zip(raw.split(batch), meta.split(batch), anchor.split(batch), strict=True):
        a = a.cuda()
        q, t = model(x.cuda().float(), m.cuda(), a)
        s = q[..., 0] + .25 * q[..., 1]
        col = torch.arange(len(a), device=a.device)
        delta = s[col, 1-a] - s[col, a]
        harm, _, gain = (t[:, :3] - t.new_tensor((3., 1., 3.)).log()).softmax(1).unbind(1)
        value = torch.stack((delta, gain - COSTS[1] * harm + .08 * t[:, 3], gain - COSTS[2] * harm + .08 * t[:, 3]), 1)
        outputs.append(value.cpu())
    return torch.cat(outputs)


def calibration(model, panels, batch):
    val = torch.cat([utility(model, p, batch) for p in panels[1:]])
    return torch.quantile(val, torch.tensor([1-r for r in RATES]), dim=0)


def evaluate(model, data, cut, batch, side):
    _, _, a, hit, _ = data
    score = utility(model, data, batch)
    p, prior_out = hit[:,2:].T
    native = hit[:,0 if side == "wisig" else 1]
    i = torch.arange(len(a))
    ref, alt = hit[i,a], hit[i,1-a]
    every = torch.ones_like(ref)
    compare = fixed.robust.compare
    result = {}
    for j, mode in enumerate(MODES):
        order = score[:,j].argsort(descending=True, stable=True)
        info = result[mode] = {}
        for k, rate in enumerate(RATES):
            paired = torch.zeros_like(every)
            paired[order[:round(rate*len(a))]] = True
            choices = info[str(rate)] = {}
            for name, use in (("matched",paired),("calibrated",score[:,j] > cut[k,j])):
                final = torch.where(use,alt,ref)
                entire = torch.where(use,alt,prior_out)
                choices[name] = dict(switches=int(use.sum()), vs_ref=compare(alt,ref,use), vs_native=compare(final,native,every),
                    vs_pawr=compare(final,p,every), combined_vs_native=compare(entire,native,every), combined_vs_pawr=compare(entire,p,every),
                    combined_vs_previous=compare(entire,prior_out,every), missed=int((~use & ~ref & alt).sum()))
    return dict(rows=len(a), native=int(native.sum()), pawr=int(p.sum()), reference=int(ref.sum()), previous=int(prior_out.sum()),
                oracle=int((~ref&alt).sum()), both_correct=int((ref&alt).sum()), modes=result)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, parent = prior.source_parent(project, side)
    teacher = dual.identity.reader(project, side)
    study.smoke(paths, parent, teacher, side)
    direction = fixed.robust.frozen_raw(project, side)
    bank, (fit_rows, cal, *hold) = adoption.source(project, side, sizes=cross.SIZES, seed=cross.SEED, exclude_adoption=True)
    data = cache(project, side, paths, parent, direction, teacher, bank, fit_rows, "fit", batch)
    model, events = fit(data, side)
    del data
    cuts = calibration(model, cache(project, side, paths, parent, direction, teacher, bank, cal, "cal", batch), batch)
    compact.save(out / "reference-switch.pt", dict(side=side, model=model.state_dict(), modes=MODES, cuts=cuts))
    parts = [[evaluate(model,v,cuts,batch,side) for v in cache(project,side,paths,parent,direction,teacher,bank,r,"held",batch)] for r in hold]
    dual.bench.write_json(out / "source-u.json", dict(side=side, train=len(fit_rows), calibration=len(cal), holds=[len(v) for v in hold],
        counts_train=events, panels=parts, elapsed_seconds=time.perf_counter()-start,
        claim="Fresh source U pseudo-class only. Reference switches and unchanged legacy edits have separate accounting."))
    print("PAWR_REFERENCE_SWITCH_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    run(args.project,args.side,args.root/args.side,args.batch)
