"""Rank equal-dose waveform actions with an explicitly independent donor component."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_group_risk as roles
from . import pawr_split_robust_direction as robust


raw, group, oracle = robust.raw, robust.group, robust.oracle
eq, stage, study, prior, compact, dual = robust.eq, robust.stage, robust.study, robust.prior, robust.compact, robust.dual
SEED, STEPS, DOSE = 2026121501, 2400, .006
ACTIONS = ("receive", "donor", "joint", "unique_donor", "orthogonal_equal", "orthogonal_weighted")
MODES = ("margin_rank", "protected_rank")
RATES = (.05, .20, .50, 1.)
FEATURES = 9


def inner(a, b):
    return (a * b.conj()).real.mean(-1)


def separate(receiver, donor, norm, level, support):
    scale = (norm / level[:, None] * support)[:, :, None, None]
    per_group = support.shape[1] // oracle.GROUPS
    block = torch.cat((receiver, donor), dim=2) * scale
    block = block.unflatten(1, (oracle.GROUPS, per_group)).transpose(2, 3).flatten(-2)
    gram = (block @ block.conj().transpose(-1, -2)).real / block.shape[-1]
    r = gram[..., :2, :2]
    floor = (1e-4 * r.diagonal(dim1=-2, dim2=-1).mean(-1)).clamp_min(1e-8)
    coeff, info = torch.linalg.solve_ex(r + floor[..., None, None] * torch.eye(2, device=r.device), gram[..., :2, 2:])
    if bool(info.any()):
        raise ValueError("Could not project the donor onto the receive directions")
    local = coeff.repeat_interleave(per_group, dim=1).to(receiver.dtype)
    return donor - (receiver.transpose(-1, -2) @ local).transpose(-1, -2), coeff


def waves(y, ref, pool, support, norm, gradient):
    level = eq.power(y).sqrt().clamp_min(1e-7)
    receiver, donor = pool[:, :, (0, 4)], pool[:, :, (1, 2, 3, 5)]
    r_grad, d_grad = gradient[:, :, (0, 4)], gradient[:, :, (1, 2, 3, 5)]
    independent, coeff = separate(receiver, donor, norm, level, support)
    independent_grad = d_grad - (r_grad.unsqueeze(-2) @ coeff).squeeze(-2)
    def direction(basis, g):
        return oracle.gram_direction(basis, norm, level, support, g)
    r, d, j, u = (direction(b, g) for b, g in ((receiver, r_grad), (donor, d_grad), (pool, gradient),
                                                (independent, independent_grad)))
    r_step, u_step = eq.unit_direction(r), eq.unit_direction(u)
    r_power, u_power = eq.power(r).sqrt(), eq.power(u).sqrt()
    mix = (u_power / (r_power + u_power).clamp_min(1e-7)).clamp(.20, .80)
    all_directions = torch.stack((r, d, j, u, r_step + u_step, (1. - mix[..., None]) * r_step + mix[..., None] * u_step), 1)
    patch = DOSE * eq.unit_direction(all_directions) * norm[:, None, :, None]
    a = ref.unflatten(-1, (-1, pool.shape[-1]))
    safe = (patch.abs() <= eq.AMP_CAP * a.abs()[:, None] + 1e-8).all(-1).all(1)
    active = support & safe & (eq.power(all_directions) > 1e-14).all(1)
    patch = patch * active[:, None, :, None]
    choices = a[:, None] + patch
    expected = DOSE * norm[:, None] * active[:, None]
    rmserr = (eq.power(choices - a[:, None]).sqrt() - expected).abs() / level[:, None, None]
    if not bool(choices.isfinite().all()) or rmserr.amax() > 1e-6:
        raise ValueError("Donor intervention changed matched per-window RMS")
    residual = y.unflatten(-1, (-1, pool.shape[-1])) - a
    relative = patch / expected[..., None].clamp_min(1e-7)
    wave_power = eq.power(a).sqrt().clamp_min(1e-7)
    novelty = eq.power(independent).sum(-1) / eq.power(donor).sum(-1).clamp_min(1e-7)
    features = torch.stack((inner(relative, residual[:, None]) / norm[:, None].clamp_min(1e-7),
        inner(relative, a[:, None]) / wave_power[:, None], inner(relative, 1j * a[:, None]) / wave_power[:, None],
        inner(relative, r_step[:, None]), inner(relative, u_step[:, None]), relative.abs().amax(-1),
        (relative[..., 1:] - relative[..., :-1]).abs().mean(-1),
        novelty[:, None].expand_as(relative.real[..., 0]), mix[:, None].expand_as(relative.real[..., 0])), -1)
    return choices.flatten(-2), features, active


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(FEATURES, 48), nn.SiLU(), nn.Linear(48, 48))
        self.shared = nn.Sequential(nn.LayerNorm(group.FEATURES + 128), nn.Linear(group.FEATURES + 128, 96), nn.SiLU())
        self.out = nn.Sequential(nn.LayerNorm(144), nn.Linear(144, 80), nn.SiLU(), nn.Linear(80, 4))

    def forward(self, features, context, support):
        f = self.local(features) * support[:, None, :, None]
        action = f.sum(2) / support.sum(1).clamp_min(1)[:, None, None]
        packet = self.shared(context)[:, None].expand(-1, f.shape[1], -1)
        return self.out(torch.cat((action, packet), -1))


@torch.no_grad()
def examples(project, side, paths, parent, direction, teacher, bank, rows, batch, compare):
    label = torch.cat([teacher(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    if compare:
        pawr, amp, dose, limit = compact.teacher(project, side)
    for scene, packets in enumerate(prior.prev.source_views(project, side, bank, rows)):
        records = []
        for i in range(0, len(rows), batch):
            y = packets[i:i+batch].cuda()
            end, mid, anchor, ref, pool, support, norm = group.extract(y, paths, parent)
            info = group.features(y, end, mid, anchor, ref, pool, support, norm)
            raw_input = raw.observation(y, end, mid, anchor, ref, pool, support, norm, info)[-1]
            pred, embedding = direction(raw_input)
            grad = pred.clamp(-7., 7.).sinh() * group.SCALE
            actions, inputs, supported = waves(y, ref, pool, support, norm, grad)
            base = (ref, end[:, 0 if side == "wisig" else 1], compact.forward(pawr, amp, dose, limit, y)) if compare else (ref,)
            logits = study.classified(teacher, torch.cat((torch.stack(base, 1), actions), 1), batch, classes)
            target = label[i:i+batch]
            data = (inputs.half(), torch.cat((info.mean(1), embedding), 1), supported,
                    logits.argmax(2) == target[:, None], stage.target_margin(logits, target),
                    (eq.power(y-ref) / eq.power(y).clamp_min(1e-8)).sqrt(), anchor)
            records.append(tuple(v.cpu() for v in data))
        result = tuple(torch.cat(x) for x in zip(*records, strict=True))
        if not all(bool(x.isfinite().all()) for x in result):
            raise ValueError("Nonfinite actual-action evidence")
        print("PAWR_UNIQUE_DONOR_EXAMPLES", side, compare, scene, len(rows), flush=True)
        yield result


def fit(data, side, mode):
    x, ctx, support, hit, margin, _, _ = data
    event = hit[:, 1:].long() - hit[:, :1].long()
    gap = ((margin[:, 1:] - margin[:, :1]) / .25).asinh()
    eligible = torch.where(support.any(1))[0]
    if not len(eligible):
        raise ValueError("No legal action training records")
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = Rank().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0005, weight_decay=.003)
    protect = mode == "protected_rank"
    for step in range(1, STEPS + 1):
        ix = eligible[torch.randint(len(eligible), (64,), generator=rng)]
        pred = net(x[ix].cuda().float(), ctx[ix].cuda(), support[ix].cuda())
        target, delta = event[ix].cuda(), gap[ix].cuda()
        margin_loss = F.smooth_l1_loss(pred[..., 3], delta)
        transition = F.cross_entropy(pred[..., :3].transpose(1, 2), target + 1, weight=pred.new_tensor((3., 1., 3.)))
        better = target[..., :, None] > target[..., None, :]
        merit = utility(pred, protect)
        pair = F.softplus(merit[..., None, :] - merit[..., :, None] + .10)
        paired = ((1. + (2. if protect else 0.) * (target[..., None, :] < 0)) * pair * better).sum() / better.sum().clamp_min(1)
        objective = margin_loss + transition + .40 * paired
        dual.step_update(objective, opt, list(net.parameters()))
        opt.step()
        if step in (1, 600, 1600, STEPS):
            print("PAWR_UNIQUE_DONOR_FIT", side, mode, step, float(objective.detach()), flush=True)
    return net.eval().requires_grad_(False)


def utility(out, protect):
    probability = (out[..., :3] - out.new_tensor((3., 1., 3.)).log()).softmax(-1)
    down, _, up = probability.unbind(-1)
    return .15 * out[..., 3] + up - (2.5 if protect else 1.) * down


@torch.no_grad()
def inspect(nets, data, batch):
    x, ctx, supported, hit, _, priority, anchor = data
    masks = supported.any(1)
    available = torch.where(masks)[0]
    order = available[priority[available].argsort(descending=True, stable=True)]
    candidates = hit[:, 3:]
    ref, native, fixed = hit[:, :3].T
    whole_panel = torch.ones_like(masks)
    extra = {}
    for net, name in zip(nets, MODES, strict=True):
        select = torch.cat([utility(net(xb.float().cuda(), cb.cuda(), sb.cuda()), name == "protected_rank").argmax(1).cpu()
                            for xb, cb, sb in zip(x.split(batch), ctx.split(batch), supported.split(batch), strict=True)])
        extra[name] = (candidates.gather(1, select[:, None]).squeeze(1), select)
    full = dict(zip(ACTIONS, ((c, torch.full_like(anchor, j)) for j, c in enumerate(candidates.T)), strict=True)) | extra
    result = {}
    for rate in RATES:
        edit = torch.zeros_like(masks)
        edit[order[:min(len(order), round(rate * len(ref)))]] = True
        result[str(rate)] = dict(writes=int(edit.sum()), windows=int(supported[edit].sum()), modes={})
        for name, (candidate, select) in full.items():
            final = torch.where(edit, candidate, ref)
            result[str(rate)]["modes"][name] = dict(correct=int(final.sum()),
                vs_reference=robust.compare(candidate, ref, edit), vs_native=robust.compare(final, native, whole_panel),
                vs_fixed=robust.compare(final, fixed, whole_panel), vs_receive=robust.compare(candidate, candidates[:, 0], edit),
                vs_donor=robust.compare(candidate, candidates[:, 1], edit), missed=int((edit & ~ref & ~candidate & candidates.any(1)).sum()),
                avoidable_harm=int((edit & ref & ~candidate & candidates.any(1)).sum()),
                below_coverage=int((~edit & masks & ~ref & candidates.any(1)).sum()),
                chosen=torch.bincount(select[edit], minlength=len(ACTIONS)).tolist(),
                anchor={str(k): robust.compare(candidate, ref, edit & (anchor == k)) for k in (0, 1)})
    return dict(reference=int(ref.sum()), native=int(native.sum()), fixed=int(fixed.sum()), available=int(masks.sum()), rates=result)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, parent = prior.source_parent(project, side)
    teacher = dual.identity.reader(project, side)
    study.smoke(paths, parent, teacher, side)
    bank, _, old = compact.source(project, side)
    fit_rows, _, hold = roles.roles(bank, old)
    direction = robust.frozen_raw(project, side)
    chunks = list(examples(project, side, paths, parent, direction, teacher, bank, fit_rows, batch, False))
    data = tuple(torch.cat(v) for v in zip(*chunks, strict=True))
    del chunks
    nets = [fit(data, side, mode) for mode in MODES]
    del data
    compact.save(out / "unique-donor.pt", dict(side=side, parent=robust.PARENT, actions=ACTIONS, models=[net.state_dict() for net in nets], modes=MODES))
    result = [inspect(nets, v, batch) for v in examples(project, side, paths, parent, direction, teacher, bank, hold, batch, True)]
    dual.bench.write_json(out / "source-u.json", dict(side=side, train=len(fit_rows), held=len(hold), dose=DOSE,
        views=result, elapsed_seconds=time.perf_counter()-start, claim="Fixed RMS, shared actual edit windows and packets, own-side frozen clean pseudo-label."))
    print("PAWR_UNIQUE_DONOR_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    run(args.project, args.side, args.root / args.side, args.batch)
