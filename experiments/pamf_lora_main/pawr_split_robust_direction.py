"""Test collection-group weighting and signed direction loss on separate source banks."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import pawr_split_raw_group_response as raw


group, oracle, windows = raw.group, raw.oracle, raw.windows
eq, stage, study, prior, compact, dual = raw.eq, raw.stage, raw.study, raw.prior, raw.compact, raw.dual
PARENT = "20261211-phase1-pawr-sample-response-lora-wisig-s2026121467-r01"
SEED, STEPS, DOSE = 2026121493, 2500, .006
MODES = ("mean", "signed", "group_robust", "group_robust_signed")
RATES = (.05, .20, .50, 1.)


def source_groups(bank, rows):
    keys = torch.as_tensor(bank["source_group_rows"])
    if keys.ndim != 1 or keys.numel() != len(bank["clean"]):
        raise ValueError("Expected one collection group for each source-U physical packet")
    return keys[rows.tolist()].long()


def loss_by_group(scores, target, margin, support, signed):
    weight = support * (1. + 2. * torch.exp(-margin.abs() / .8))[..., None]
    fit = F.smooth_l1_loss(scores, target, reduction="none").mean(-1)
    alignment = F.cosine_similarity(scores, target, dim=-1, eps=1e-4)
    loss = (weight * (fit + .20 * (1. - alignment))).sum((1, 2)) / weight.sum((1, 2))
    if signed:
        relevance = support * (target.norm(dim=-1) > .05) * torch.exp(-margin.abs() / .35)[..., None]
        backward = (relevance * F.relu(.15 - alignment)).sum((1, 2)) / support.sum((1, 2))
        loss = loss + .8 * backward
    return loss


def train(data, keys, side, mode):
    f, derivative, _, margin, support = data
    if len(f) != 3 * len(keys):
        raise ValueError("Directional cache must contain three identically ordered views")
    label = keys.repeat(3)
    valid = support.any(1)
    groups = [torch.where((label == k) & valid)[0] for k in keys.unique()]
    if not groups or any(not len(g) for g in groups):
        raise ValueError("Each fitting group must contain supported observations")
    size = max(1, 60 // len(groups))
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = group.Encoder().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.004)
    running = torch.ones(len(groups), device="cuda")
    robust, signed = mode.startswith("group_robust"), mode.endswith("signed")
    for step in range(1, STEPS + 1):
        ii = torch.stack([g[torch.randint(len(g), (size,), generator=rng)] for g in groups])
        score = model(f[ii.flatten()].cuda())[0].unflatten(0, ii.shape)
        target = (derivative[ii].cuda() / group.SCALE).asinh()
        losses = loss_by_group(score, target, margin[ii].cuda(), support[ii].cuda(), signed)
        running.lerp_(losses.detach().clamp_min(1e-5), .03)
        weight = (.55 / len(groups) + .45 * (2. * running.log()).softmax(0)) if robust else 1. / len(groups)
        objective = (weight * losses).sum()
        dual.step_update(objective, opt, list(model.parameters()))
        opt.step()
        if step in (1, 500, 1500, STEPS):
            print("PAWR_ROBUST_DIRECTION_FIT", side, mode, step, float(objective.detach()), flush=True)
    return model.eval().requires_grad_(False), running.cpu()


def frozen_raw(project, side):
    record = torch.load(project / "runs" / PARENT / side / "raw-response.pt", map_location="cpu", weights_only=True)
    if record["side"] != side or record["parent"] != raw.PARENT:
        raise ValueError("Expected the registered same-domain sample-resolution comparator")
    rank = raw.Encoder().cuda()
    rank.load_state_dict(record["raw"], strict=True)
    return rank.eval().requires_grad_(False)


def compare(prediction, reference, edit):
    scored = torch.where(edit, prediction, reference)
    return [int((scored & ~reference).sum()), int((~scored & reference).sum())]


def summarize(hit, window_count, priority, groups):
    eligible = window_count > 0
    available = torch.where(eligible)[0]
    ordering = available[priority[available].argsort(descending=True, stable=True)]
    ref, native, fixed = hit[:, :3].T
    records = {}
    for rate in RATES:
        chosen = torch.zeros_like(eligible)
        chosen[ordering[:min(len(ordering), round(rate * len(hit)))]] = True
        scores = {}
        for j, mode in enumerate((*MODES, "frozen_raw")):
            receive, donor, joint = hit[:, 3 + 3*j:6 + 3*j].T
            final = torch.where(chosen, joint, ref)
            scores[mode] = dict(
                receive=compare(receive, ref, chosen), donor=compare(donor, ref, chosen),
                joint=compare(joint, ref, chosen), correct=int(final.sum()),
                vs_native=compare(final, native, torch.ones_like(chosen)),
                vs_fixed=compare(final, fixed, torch.ones_like(chosen)),
                vs_receive=compare(joint, receive, chosen), vs_donor=compare(joint, donor, chosen),
                missed=int((chosen & ~joint & (receive | donor) & ~ref).sum()),
                avoidable_harm=int((chosen & ~joint & ref & (receive | donor)).sum()),
                missed_below_cutoff=int((~chosen & eligible & (receive | donor | joint) & ~ref).sum()),
                group_joint={str(k.item()): compare(joint, ref, chosen & (groups == k)) for k in groups.unique()},
            )
        records[str(rate)] = dict(writes=int(chosen.sum()), windows=int(window_count[chosen].sum()), modes=scores)
    return dict(packets=len(ref), available=len(ordering), reference=int(ref.sum()), native=int(native.sum()),
                fixed_pawr=int(fixed.sum()), rates=records)


@torch.no_grad()
def inspect(project, side, paths, parent, ranks, raw_rank, teacher, bank, rows, batch):
    label = torch.cat([teacher(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    pawr, amp, dose, limit = compact.teacher(project, side)
    group_ids = source_groups(bank, rows)
    dose_index = oracle.DOSES.index(DOSE)
    scenes = []
    for scene, packets in enumerate(prior.prev.source_views(project, side, bank, rows)):
        records = []
        offset = 0
        for packet in packets.split(batch):
            y = packet.cuda()
            end, mid, anchor, ref, pool, support, norm = group.extract(y, paths, parent)
            info = group.features(y, end, mid, anchor, ref, pool, support, norm)
            raw_inputs = raw.observation(y, end, mid, anchor, ref, pool, support, norm, info)[-1]
            gradients = [group.estimate(rank, info) for rank in ranks] + [group.estimate(raw_rank, raw_inputs)]
            choices = [oracle.candidates(y, ref, pool, support, norm, g) for g in gradients]
            common = torch.stack([active for _, active in choices]).all(0)
            mask = common.repeat_interleave(pool.shape[-1], dim=1)[:, None]
            forms = [torch.where(mask, wave[:, dose_index::len(oracle.DOSES)], ref[:, None]) for wave, _ in choices]
            base = torch.stack((ref, end[:, 0 if side == "wisig" else 1], compact.forward(pawr, amp, dose, limit, y)), 1)
            logits = study.classified(teacher, torch.cat((base, *forms), 1), batch, classes)
            hit = logits.argmax(2) == label[offset:offset + len(y), None]
            # Use the same received/reference discrepancy to order packet writes for every arm.
            priority = (eq.power(y - ref) / eq.power(y).clamp_min(1e-8)).sqrt()
            records.append(tuple(x.cpu() for x in (hit, common.sum(1), priority)))
            offset += len(y)
        hit, windows_count, priority = (torch.cat(r) for r in zip(*records, strict=True))
        row = summarize(hit, windows_count, priority, group_ids)
        scenes.append(dict(scene=scene, **row))
        print("PAWR_ROBUST_DIRECTION_INSPECT", side, scene, row["available"], flush=True)
    return scenes


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, parent = prior.source_parent(project, side)
    teacher = dual.identity.reader(project, side)
    study.smoke(paths, parent, teacher, side)
    bank, _, old = compact.source(project, side)
    fit, _, hold = windows.roles(bank, old)
    keys = source_groups(bank, fit)
    data = group.train_cache(project, side, paths, parent, teacher, bank, fit, batch)
    ranks, losses = zip(*(train(data, keys, side, mode) for mode in MODES), strict=True)
    del data
    compact.save(out / "robust-direction.pt", dict(side=side, parent=PARENT, modes=MODES, dose=DOSE,
                 models=[net.state_dict() for net in ranks], training_group_loss=torch.stack(losses)))
    views = inspect(project, side, paths, parent, ranks, frozen_raw(project, side), teacher, bank, hold, batch)
    dual.bench.write_json(out / "source-u.json", dict(side=side, train=len(fit), held=len(hold),
        groups={str(k.item()): int((keys == k).sum()) for k in keys.unique()}, dose=DOSE, views=views,
        elapsed_seconds=time.perf_counter() - start,
        claim="Equal support, dose and packet writes based on IQ. Frozen same-side clean pseudo-class, no real TX or deployment threshold."))
    print("PAWR_ROBUST_DIRECTION_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    run(args.project, args.side, args.root / args.side, args.batch)
