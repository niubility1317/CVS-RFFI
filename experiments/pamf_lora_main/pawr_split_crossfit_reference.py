"""Compare symmetric PAWR references and held-window channel corrections."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_frozen_adoption_v as previous


adoption, fixed, study, prior, compact, dual = previous.adoption, previous.fixed, previous.study, previous.prior, previous.compact, previous.dual
group, raw, oracle, eq, stage = fixed.group, fixed.raw, fixed.oracle, fixed.eq, fixed.stage
SEED, STEPS = 2026121531, 2400
SIZES = (1200, 360, 450, 450)
RATES = (.05, .20, .50)
NAMES = ("reference", "response_receive", "response_donor", "response_joint", "physical_donor", "physical_joint")
MODES = ("iq_evidence", "crossfit_evidence")
DOSE = fixed.DOSE
FEATURES, PHYSICAL = 10, 4


def delays(x):
    left = F.pad(x[..., :-1], (1, 0))
    right = F.pad(x[..., 1:], (0, 1))
    time = torch.linspace(-1., 1., x.shape[-1], device=x.device)
    return torch.stack((left, x, right, time * x), -1)


def crossfit(y, reference, width):
    """Fit a short, slowly varying complex response on the opposite window grid."""
    columns = delays(reference)
    fold = ((torch.arange(y.shape[-1], device=y.device) // width) % 2).bool()
    conditions = torch.stack((fold, ~fold))
    x = columns[:, None] * conditions[None, :, :, None]
    xt = x.conj().transpose(-1, -2)
    gram = xt @ x
    ridge = .035 * gram.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-6)
    penalty = torch.diag(y.real.new_tensor((1., .25, 1., 4.)))
    h, flag = torch.linalg.solve_ex(gram + ridge[..., None, None] * penalty, xt @ y[:, None, :, None])
    if bool(flag.any()) or not bool(h.isfinite().all()):
        raise ValueError("Cross-fitted receive operator did not solve")
    h = h.squeeze(-1)
    # A window uses the operator fitted on the complementary grid.
    sample_h = torch.where(fold[None, :, None], h[:, 1:2], h[:, 0:1])
    residual = y - (columns * sample_h).sum(-1)
    return sample_h, residual, (h[:, 0] - h[:, 1]).abs().mean(-1)


def adjoint(residual, h):
    back = residual[..., None] * h.conj()
    time = torch.linspace(-1., 1., residual.shape[-1], device=residual.device)
    return F.pad(back[:, 1:, 0], (0, 1)) + back[:, :, 1] + F.pad(back[:, :-1, 2], (1, 0)) + time * back[:, :, 3]


def crossfit_gradient(residual, h, pool, norm, support):
    matched = adjoint(residual, h).unflatten(1, (-1, pool.shape[-1]))
    local = (matched[:, :, None] * pool.conj()).real.mean(-1) * norm[..., None] * support[..., None]
    return local.unflatten(1, (oracle.GROUPS, -1)).mean(2)


def anchor_directions(y, endpoints, middle, branch, direction):
    choice = torch.full((len(y),), branch, device=y.device, dtype=torch.long)
    a, pool, support, norm = oracle.clean.basis_pool(y, endpoints, middle, choice)
    info = group.features(y, endpoints, middle, choice, a, pool, support, norm)
    signal = eq.power(y).sqrt().clamp_min(1e-7)
    fine = raw.observation(y, endpoints, middle, choice, a, pool, support, norm, info)[-1]
    response = group.estimate(direction, fine)
    h, residual, disagreement = crossfit(y, a, pool.shape[-1])
    physical = crossfit_gradient(residual, h, pool, norm, support)
    r, d = (0, 4), (1, 2, 3, 5)

    def solve(p, g):
        return oracle.gram_direction(p, norm, signal, support, g)

    directions = torch.stack((solve(pool[:, :, r], response[:, :, r]), solve(pool[:, :, d], response[:, :, d]),
        solve(pool, response), solve(pool[:, :, d], physical[:, :, d]), solve(pool, physical)), 1)
    out = DOSE * eq.unit_direction(directions) * norm[:, None, :, None]
    ref = a.unflatten(1, (-1, pool.shape[-1]))
    cap = (out.abs() <= eq.AMP_CAP * ref[:, None].abs() + 1e-8).all(-1).all(1)
    available = support & cap & (eq.power(directions) > 1e-14).all(1)
    return a, out, available, h, residual, disagreement, info


def describe(y, wave, ref, other, h, residual, disagreement, width):
    scale = eq.power(y).sqrt().clamp_min(1e-7)
    q = wave.unflatten(-1, (-1, width)) / scale[:, None, None, None]
    a = ref.unflatten(-1, (-1, width))[:, None] / scale[:, None, None, None]
    b = other.unflatten(-1, (-1, width))[:, None] / scale[:, None, None, None]
    obs = y.unflatten(-1, (-1, width))[:, None] / scale[:, None, None, None]
    gain = q - a
    rho = (q * obs.conj()).mean(-1) / (eq.power(q) * eq.power(obs)).clamp_min(1e-10).sqrt()
    lag = (q[..., 1:] * q[..., :-1].conj()).mean(-1) / eq.power(q).clamp_min(1e-7)
    iq = torch.stack((eq.power(q).sqrt(), eq.power(q-obs).sqrt(), eq.power(q-b).sqrt(),
        eq.power(gain).sqrt(), rho.real, rho.imag, lag.real, lag.imag, q.abs().std(-1, correction=0),
        (gain * a.conj()).mean(-1).real / eq.power(a).clamp_min(1e-7).sqrt()), -1)
    changed_residual = (y[:, None] - (delays(wave) * h[:, None]).sum(-1)).unflatten(-1, (-1, width))
    old = eq.power(residual.unflatten(-1, (-1, width)))[:, None] / scale.square()[:, None, None]
    new = eq.power(changed_residual) / scale.square()[:, None, None]
    physical = torch.stack((old.expand_as(new), new, (old - new) / DOSE,
                            disagreement[:, None, None].expand_as(new)), -1)
    return torch.cat((iq, physical), -1).clamp(-32., 32.)


@torch.no_grad()
def observe(y, paths, parent, direction):
    end, mid = paths(y)
    anchor = study.parent_index(y, end, mid, parent)
    entries = [anchor_directions(y, end, mid, k, direction) for k in (0, 1)]
    common = entries[0][2] & entries[1][2]
    waves, evidence, contexts = [], [], []
    for k, (a, delta, _, h, residual, disagreement, info) in enumerate(entries):
        width = delta.shape[-1]
        ref = a.unflatten(1, (-1, width))
        update = delta * common[:, None, :, None]
        changes = ref[:, None] + update
        dose = DOSE * eq.power(y.unflatten(1, (-1, width))).sqrt() * common
        rms = eq.power(changes - ref[:, None]).sqrt()
        if ((rms - dose[:, None]).abs() / eq.power(y).sqrt().clamp_min(1e-7)[:, None, None]).amax() > 1e-6:
            raise ValueError("Opposite-anchor candidate changed the common dose")
        w = torch.cat((a[:, None], changes.flatten(-2)), 1)
        waves.append(w)
        evidence.append(describe(y, w, a, end[:, 1-k], h, residual, disagreement, width))
        contexts.append(info.mean(1))
    return end, anchor, torch.stack(waves, 1), torch.stack(evidence, 1), torch.stack(contexts, 1), common


class Rank(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.window = nn.Sequential(nn.LayerNorm(FEATURES + PHYSICAL), nn.Linear(FEATURES + PHYSICAL, 56), nn.SiLU(),
                                    nn.Linear(56, 56), nn.SiLU())
        self.context = nn.Sequential(nn.LayerNorm(group.FEATURES), nn.Linear(group.FEATURES, 80), nn.SiLU())
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 4))

    def forward(self, x, context):
        if self.mode == "iq_evidence":
            x = torch.cat((x[..., :FEATURES], torch.zeros_like(x[..., FEATURES:])), -1)
        stats = self.window(x)
        c = self.context(context)[:, :, None].expand(-1, -1, len(NAMES), -1)
        return self.head(torch.cat((stats.mean(-2), stats.amax(-2), c), -1))


@torch.no_grad()
def cache(project, side, paths, parent, direction, reader, bank, rows, batch, kind):
    classes = dual.identity.CLASSES_PER_SIDE[side]
    if kind != "cal":
        labels = torch.cat([reader(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if kind == "held":
        rank = adoption.load_rank(project, side)
        pawr, amp, dose, cap = compact.teacher(project, side)
        old = previous.cutoff(project, side)
    panels = []
    for view, y_all in enumerate(prior.prev.source_views(project, side, bank, rows)):
        rows_out = []
        for start in range(0, len(y_all), batch):
            y = y_all[start:start+batch].cuda()
            end, anchor, waves, features, context, support = observe(y, paths, parent, direction)
            hit = torch.empty((len(y), 0), dtype=torch.bool, device=y.device)
            margin = torch.empty((len(y), 0), device=y.device)
            if kind != "cal":
                inputs = waves.flatten(1, 2)
                if kind == "held":
                    _, ref, candidate, _, v, _, ctrl, _, _ = adoption.observe(y, paths, parent, direction, rank, gate_features=False)
                    use = (ctrl[:, 1] > old) & v.any(1)
                    previous_output = torch.where(use[:, None], candidate, ref)
                    control = torch.stack((end[:, 0 if side == "wisig" else 1], compact.forward(pawr, amp, dose, cap, y), previous_output), 1)
                    inputs = torch.cat((inputs, control), 1)
                logits = study.classified(reader, inputs, batch, classes)
                label = labels[start:start+len(y)]
                hit = logits.argmax(2) == label[:, None]
                margin = stage.target_margin(logits, label)
            rows_out.append(tuple(v.cpu() for v in (features.half(), context, hit, margin, support.sum(1), anchor)))
        pane = tuple(torch.cat(v) for v in zip(*rows_out, strict=True))
        if not all(bool(v.isfinite().all()) for v in pane):
            raise ValueError("Nonfinite symmetric reference or channel evidence")
        panels.append(pane)
        print("PAWR_CROSSFIT_REFERENCE_CACHE", side, kind, view, len(rows), flush=True)
    return panels


def fit(data, side, mode):
    features, context, hit, margin, _, _ = (torch.cat(t) for t in zip(*data, strict=True))
    hit, margin = (v.unflatten(1, (2, len(NAMES))) for v in (hit, margin))
    changes = (hit[..., 1:].long() - hit[..., :1].long())
    rare = torch.where((changes != 0).flatten(1).any(1) | (hit[:, 0, 0] != hit[:, 1, 0]))[0]
    rng = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model = Rank(mode).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.005)
    for step in range(1, STEPS+1):
        i = torch.randint(len(features), (72,), generator=rng)
        if len(rare):
            i = torch.cat((i, rare[torch.randint(len(rare), (24,), generator=rng)]))
        z = model(features[i].float().cuda(), context[i].cuda())
        good, m = hit[i].float().cuda(), margin[i].cuda()
        event = changes[i].cuda()
        fit_id = F.binary_cross_entropy_with_logits(z[..., 0], good)
        fit_margin = F.smooth_l1_loss(z[..., 1], (m / 2.).asinh())
        opportunity = F.smooth_l1_loss(z[..., 1:, 2], ((m[..., 1:] - m[..., :1]) / .25).asinh())
        harm = F.binary_cross_entropy_with_logits(z[..., 1:, 3], (event < 0).float(), pos_weight=z.new_tensor(4.))
        priority = z[..., 1:, 2] - .75 * (z[..., 1:, 3] - z.new_tensor(4.).log()).sigmoid()
        better = event[..., :, None] > event[..., None, :]
        paired = (better * F.softplus(.10 + priority[..., None, :] - priority[..., :, None])).sum() / better.sum().clamp_min(1)
        loss = fit_id + .55 * fit_margin + .50 * opportunity + .35 * harm + .35 * paired
        dual.step_update(loss, opt, list(model.parameters()))
        opt.step()
        if step in (1, 800, 1600, STEPS):
            print("PAWR_CROSSFIT_REFERENCE_FIT", side, mode, step, float(loss.detach()), flush=True)
    return model.eval().requires_grad_(False)


def decisions(z, old_anchor):
    i = torch.arange(len(z), device=z.device)
    prediction = z[..., 0, 0] + .2 * z[..., 0, 1]
    anchor = prediction.argmax(1)
    risk = (z[..., 1:, 3] - z.new_tensor(4.).log()).sigmoid()
    score = z[..., 1:, 2] - .75 * risk
    a, j = score.max(2)
    return tuple((b, j[i, b]+1, a[i, b]) for b in (old_anchor, anchor))


@torch.no_grad()
def readout(models, data, batch):
    f, c, _, _, n, a = data
    result = []
    for model in models:
        blocks = [decisions(model(x.float().cuda(), y.cuda()), q.cuda()) for x, y, q in
                  zip(f.split(batch), c.split(batch), a.split(batch), strict=True)]
        result.append(tuple(tuple(torch.cat([p[k][i].cpu() for p in blocks]) for i in range(3)) for k in range(2)))
    return result


def calibration(models, panels, batch):
    tables = [readout(models, p, batch) for p in panels[1:]]
    out = torch.empty((len(models), 2, len(RATES)))
    quantile = torch.tensor([1-r for r in RATES])
    for m in range(len(models)):
        for a in range(2):
            score = torch.cat([table[m][a][2][p[4] > 0] for table, p in zip(tables, panels[1:], strict=True)])
            if not len(score):
                raise ValueError("No common windows for frozen source-U cutoffs")
            out[m, a] = torch.quantile(score, quantile)
    return out


def evaluate(models, data, cut, batch):
    _, _, hit, _, windows, old_anchor = data
    h = hit[:, :2*len(NAMES)].unflatten(1, (2, len(NAMES)))
    native, pawr, previous_output = hit[:, -3:].T
    i = torch.arange(len(hit))
    old = h[i, old_anchor, 0]
    active = windows > 0
    every = torch.ones_like(active)
    pair = fixed.robust.compare
    output = {}
    for m, choices in enumerate(readout(models, data, batch)):
        for a, (anchor, action, confidence) in enumerate(choices):
            ref = h[i, anchor, 0]
            local = h[i, anchor, action]
            holder = output[f"{MODES[m]}_{('old_reference', 'new_reference')[a]}"] = dict(ref_vs_native=pair(ref,native,every),
                ref_vs_old=pair(ref,old,every), ref_switches=int((anchor != old_anchor).sum()), rates={})
            available = torch.where(active)[0]
            order = available[confidence[available].argsort(descending=True, stable=True)]
            for ri, rate in enumerate(RATES):
                top = torch.zeros_like(active)
                top[order[:round(rate*len(hit))]] = True
                result = holder["rates"][str(rate)] = {}
                for label, edit in (("matched", top), ("calibrated", active & (confidence > cut[m,a,ri]))):
                    final = torch.where(edit, local, ref)
                    result[label] = dict(writes=int(edit.sum()), windows=int(windows[edit].sum()),
                        vs_ref=pair(local,ref,edit), vs_native=pair(final,native,every), vs_pawr=pair(final,pawr,every),
                        vs_previous=pair(final,previous_output,every), vs_receive=pair(local,h[i,anchor,1],edit),
                        vs_donor=pair(local,h[i,anchor,2],edit), same_anchor_missed=int((edit&~local&~ref&h[i,anchor,1:].any(1)).sum()),
                        actions=torch.bincount(action[edit],minlength=len(NAMES)).tolist(), references=torch.bincount(anchor,minlength=2).tolist())
    old_options = h[i,old_anchor]
    old_any = active & ~old & old_options[:,1:].any(1)
    new_any = active & ~old & h.flatten(1).any(1)
    return dict(rows=len(hit), available=int(active.sum()), native=int(native.sum()), pawr=int(pawr.sum()),
        old_reference=int(old.sum()), previous=int(previous_output.sum()), other_reference_rescue=int((~old & h[i,1-old_anchor,0]).sum()),
        oracle_old_reference=int(old_any.sum()), oracle_both_references=int(new_any.sum()),
        oracle_new_physical=int((active & ~old & ~h[:,:,:4].flatten(1).any(1) & h[:,:,4:].flatten(1).any(1)).sum()),
        candidate_correct=h.sum(0).tolist(), modes=output)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, parent = prior.source_parent(project, side)
    reader = dual.identity.reader(project, side)
    study.smoke(paths, parent, reader, side)
    direction = fixed.robust.frozen_raw(project, side)
    bank, (fit_rows, cal, *test) = adoption.source(project, side, sizes=SIZES, seed=SEED, exclude_adoption=True)
    data = cache(project, side, paths, parent, direction, reader, bank, fit_rows, batch, "fit")
    ranks = [fit(data, side, mode) for mode in MODES]
    del data
    cut = calibration(ranks, cache(project, side, paths, parent, direction, reader, bank, cal, batch, "cal"), batch)
    compact.save(out / "crossfit-reference.pt", dict(side=side, dose=DOSE, modes=MODES, actions=NAMES,
                 models=[r.state_dict() for r in ranks], cuts=cut))
    results = [[evaluate(ranks, p, cut, batch) for p in cache(project, side, paths, parent, direction, reader, bank, r, batch, "held")]
               for r in test]
    dual.bench.write_json(out / "source-u.json", dict(side=side, train=len(fit_rows), calibration=len(cal), hold=[len(r) for r in test],
        panels=results, dose=DOSE, elapsed_seconds=time.perf_counter()-start,
        claim="Same-U, same-window, equal-dose counterfactuals; frozen clean pseudo-class only."))
    print("PAWR_CROSSFIT_REFERENCE_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=12)
    a = p.parse_args()
    run(a.project, a.side, a.root / a.side, a.batch)
