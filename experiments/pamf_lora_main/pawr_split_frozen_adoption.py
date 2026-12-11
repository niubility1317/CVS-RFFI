"""Learn when to write a fixed protected PAWR candidate on fresh source U."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_unique_donor as fixed


raw, group, study, prior, compact, dual = fixed.raw, fixed.group, fixed.study, fixed.prior, fixed.compact, fixed.dual
eq, stage = fixed.eq, fixed.stage
PARENT = "20261211-phase1-pawr-unique-donor-lora-wisig-s2026121501-r01"
WISIG_CACHE = "20261019-phase1-reception-restoration-selfsup-manysig-m6-r02"
SEED, STEPS = 2026121513, 3200
SIZES = (2400, 480, 450, 450)
RATES = (.05, .20, .50)
MODES = ("direct_risk", "conditional_risk", "conditional_coherence")
CONTROLS = ("residual", "frozen_merit")
FEATURES = group.FEATURES + 128 + len(fixed.ACTIONS) * 4 + 2 * fixed.FEATURES + 3
PHYSICS = 16


def partition(ids, keys, known, *, sizes=SIZES, seed=SEED):
    choices = []
    rng = np.random.default_rng(seed)
    counts = np.asarray(sizes) // len(np.unique(keys))
    if np.any(counts * len(np.unique(keys)) != sizes):
        raise ValueError("Fit, calibration and held source-U counts must balance over groups")
    for k in np.unique(keys):
        pool = np.setdiff1d(ids[keys == k], known)
        pick = rng.choice(pool, int(counts.sum()), replace=False)
        choices.append(np.split(pick, counts.cumsum()[:-1]))
    roles = tuple(np.concatenate(g) for g in zip(*choices, strict=True))
    joined = np.concatenate(roles)
    if tuple(map(len, roles)) != sizes or len(np.unique(joined)) != len(joined) or np.isin(joined, known).any():
        raise ValueError("New adoption roles must have separate, previously unpaired physical packets")
    return roles


def source(project, side, *, sizes=SIZES, seed=SEED, exclude_adoption=False, exclude_partitions=(), selected_roles=None):
    old_bank, _, _ = compact.source(project, side)
    known = np.asarray(old_bank["physical_u_rows"], dtype=np.int64)
    if side == "lora":
        root = dual.identity.lora_source(project)
        samples = np.load(root / "U_s_packets.npy", mmap_mode="r", allow_pickle=False)
        with np.load(root / "U_s_metadata.npz", allow_pickle=False) as meta:
            if "y" in meta.files or len(meta["ids"]) != len(samples):
                raise ValueError("Expected the registered TX-blind LoRa source-U cache")
            keys = np.asarray(meta["rx_i"])
        ids = np.arange(len(samples))
        if samples.shape[1:] != (8192,) or len(np.unique(keys)) != 5 or not np.isin(known, ids).all():
            raise ValueError("Unexpected LoRa source-U IQ layout or collection groups")
    else:
        root = project / "runs" / WISIG_CACHE / "cache" / "train"
        samples = np.load(root / "clean.npy", mmap_mode="r", allow_pickle=False)
        roles = np.load(root / "roles.npy", mmap_mode="r", allow_pickle=False)
        ids = np.flatnonzero(roles == "U_s")
        collection = np.stack(tuple(np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)[ids]
                                    for name in ("rx", "day")), 1)
        _, keys = np.unique(collection, axis=0, return_inverse=True)
        if samples.shape[1:] != (2, 256) or len(np.unique(keys)) != 15 or not np.isin(known, ids).all():
            raise ValueError("Unexpected WiSig source-U IQ layout or collection groups")
    if exclude_adoption:
        known = np.concatenate((known, *partition(ids, keys, known)))
    for prior_sizes, prior_seed in exclude_partitions:
        known = np.concatenate((known, *partition(ids, keys, known, sizes=prior_sizes, seed=prior_seed)))
    parts = partition(ids, keys, known, sizes=sizes, seed=seed)
    if selected_roles is not None:
        parts = tuple(parts[i] for i in selected_roles)
    indexes = np.concatenate(parts)
    values = samples[indexes]
    if side == "wisig":
        values = values[:, 0] + 1j * values[:, 1]
    clean = dual.io.arr_tensor(np.ascontiguousarray(values, dtype=np.complex64), "cpu")
    clean = clean / eq.power(clean).sqrt().clamp_min(1e-7)[:, None]
    if not bool(clean.isfinite().all()):
        raise ValueError("Nonfinite new source-U IQ")
    group_keys = keys[np.searchsorted(ids, indexes)]
    return dict(clean=clean, physical_u_rows=indexes, source_group_rows=group_keys), np.split(np.arange(len(indexes)), np.cumsum(tuple(map(len, parts)))[:-1])


def load_rank(project, side):
    record = torch.load(project / "runs" / PARENT / side / "unique-donor.pt", map_location="cpu", weights_only=True)
    if record["side"] != side or record["parent"] != fixed.robust.PARENT or tuple(record["actions"]) != fixed.ACTIONS or tuple(record["modes"]) != fixed.MODES:
        raise ValueError("Expected the registered, same-domain protected rank")
    model = fixed.Rank().cuda()
    model.load_state_dict(record["models"][fixed.MODES.index("protected_rank")], strict=True)
    return model.eval().requires_grad_(False)


def phase_evidence(a, b, width):
    x, z = (v.unflatten(-1, (-1, width)) for v in (a, b))
    cross = (x * z.conj()).mean(-1)
    length = (eq.power(x) * eq.power(z)).clamp_min(1e-12).sqrt()
    coh = (cross.abs() / length).clamp(0, 1)
    phase = cross / cross.abs().clamp_min(1e-8)
    weighted = coh * phase
    near = (weighted[:, 1:] * weighted[:, :-1].conj()).real.sum(1) / (coh[:, 1:] * coh[:, :-1]).sum(1).clamp_min(1e-7)
    quarters = weighted.unflatten(1, (4, -1)).mean(2)
    left, right = quarters[:, :2], quarters[:, 2:]
    remote = (left * right.conj()).real.sum(1) / (left.abs() * right.abs()).sum(1).clamp_min(1e-7)
    return torch.stack((coh.mean(1), weighted.mean(1).abs() / coh.mean(1).clamp_min(1e-7), near, remote), 1)


def physical(y, endpoints, ref, choice, width):
    _, _, coh, lag = eq.local.local_alignment(endpoints, width, 2)
    grid = torch.arange(-2, 3, device=y.device)
    paths = ((lag[..., None] == grid) * coh[..., None])
    left = paths[:, :, ::2].sum(2) / coh[:, :, ::2].sum(2).clamp_min(1e-7)[..., None]
    right = paths[:, :, 1::2].sum(2) / coh[:, :, 1::2].sum(2).clamp_min(1e-7)[..., None]
    timing = torch.stack(((left * right).sum(-1).mean(1),
        (lag[..., 1:] == lag[..., :-1]).float().mean((1, 2)),
        coh.mean((1, 2)), (lag.abs() * coh).mean((1, 2)) / coh.mean((1, 2)).clamp_min(1e-7)), 1)
    observed = phase_evidence(y, ref, width)
    written = phase_evidence(y, choice, width) - observed
    between = phase_evidence(endpoints[:, 0], endpoints[:, 1], width)
    return torch.cat((timing, observed, written, between), 1)


@torch.no_grad()
def observe(y, paths, parent, direction, rank, *, gate_features=True):
    end, mid, anchor, ref, pool, support, norm = group.extract(y, paths, parent)
    info = group.features(y, end, mid, anchor, ref, pool, support, norm)
    z, embedding = direction(raw.observation(y, end, mid, anchor, ref, pool, support, norm, info)[-1])
    grad = z.clamp(-7., 7.).sinh() * group.SCALE
    waves, f, supported = fixed.waves(y, ref, pool, support, norm, grad)
    # Unsupported windows carry no ranking evidence. Drop them before FP16 can overflow.
    f = f.masked_fill(~supported[:, None, :, None], 0.).half().float()
    context = torch.cat((info.mean(1), embedding), 1)
    estimate = rank(f, context, supported)
    values = fixed.utility(estimate, protect=True)
    top = values.topk(2, dim=1, sorted=True).values
    # Preserve the previously frozen arm's argmax rule, including candidate-order ties.
    action = values.argmax(1)
    ii = torch.arange(len(y), device=y.device)
    choice, x = waves[ii, action], f[ii, action]
    residual = (eq.power(y - ref) / eq.power(y).clamp_min(1e-8)).sqrt()
    controls = torch.stack((residual, top[:, 0]), 1)
    if not gate_features:
        return end, ref, choice, waves, supported, None, controls, action, anchor
    active = supported.sum(1).clamp_min(1)
    mu = (x * supported[..., None]).sum(1) / active[:, None]
    sd = (((x - mu[:, None]).square() * supported[..., None]).sum(1) / active[:, None]).sqrt()
    common = torch.cat((context, estimate.flatten(1), mu, sd, residual[:, None],
                        (top[:, 0] - top[:, 1])[:, None], supported.float().mean(1)[:, None]), 1)
    features = torch.cat((common, physical(y, end, ref, choice, pool.shape[-1])), 1)
    return end, ref, choice, waves, supported, features, controls, action, anchor


@torch.no_grad()
def cache(project, side, paths, parent, direction, rank, reader, bank, rows, batch, kind):
    labels = None if kind == "cal" else torch.cat([reader(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    if kind == "held":
        pawr, amp, dose, limit = compact.teacher(project, side)
    panels = []
    for scene, packets in enumerate(prior.prev.source_views(project, side, bank, rows)):
        pieces = []
        for start in range(0, len(rows), batch):
            y = packets[start:start + batch].cuda()
            end, ref, chosen, actions, support, features, ctrl, action, anchor = observe(y, paths, parent, direction, rank)
            if labels is not None:
                target = labels[start:start + len(y)]
                cuts = (ref, chosen, end[:, 0 if side == "wisig" else 1], compact.forward(pawr, amp, dose, limit, y)) if kind == "held" else (ref, chosen)
                waves = torch.stack(cuts, 1)
                if kind == "held":
                    waves = torch.cat((waves, actions), 1)
                logits = study.classified(reader, waves, batch, classes)
                hit = logits.argmax(2) == target[:, None]
                margin = stage.target_margin(logits[:, :2], target)
            else:
                hit = torch.zeros((len(y), 2), device=y.device, dtype=torch.bool)
                margin = torch.zeros((len(y), 2), device=y.device)
            row = (features, ctrl, support.sum(1), hit, margin, torch.full_like(action, scene == 0, dtype=torch.bool), action, anchor)
            pieces.append(tuple(v.cpu() for v in row))
        part = tuple(torch.cat(col) for col in zip(*pieces, strict=True))
        if not all(bool(t.isfinite().all()) for t in part):
            raise ValueError("Nonfinite frozen candidate or adoption observation")
        panels.append(part)
        print("PAWR_FROZEN_ADOPTION_CACHE", side, kind, scene, len(rows), flush=True)
    return panels


class Gate(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(nn.LayerNorm(FEATURES + PHYSICS), nn.Linear(FEATURES + PHYSICS, 128), nn.SiLU(),
                                 nn.Linear(128, 72), nn.SiLU(), nn.Linear(72, 5))
        self.register_buffer("log_weight", torch.zeros(3))

    def forward(self, features):
        if self.mode != "conditional_coherence":
            features = torch.cat((features[:, :FEATURES], torch.zeros_like(features[:, FEATURES:])), 1)
        return self.net(features)

    def merit(self, output):
        a, b, c = (output[:, :3] - self.log_weight).sigmoid().unbind(1)
        gain, harm = (a * b, (1. - a) * c) if self.mode != "direct_risk" else (a, b)
        return gain - 2.5 * harm + .03 * output[:, 3]


def targets(hit, mode):
    ref, chosen = hit.T
    gain, harm = ~ref & chosen, ref & ~chosen
    if mode == "direct_risk":
        return torch.stack((gain, harm, ~ref), 1), torch.ones_like(hit[:, :1]).expand(-1, 3)
    return torch.stack((~ref, chosen, ~chosen), 1), torch.stack((torch.ones_like(ref), ~ref, ref), 1)


def fit(panels, side, mode):
    x, _, windows, hit, margin, clean, _, _ = (torch.cat(t) for t in zip(*panels, strict=True))
    eligible = torch.where(windows > 0)[0]
    change = hit[:, 1].long() - hit[:, 0].long()
    target, mask = targets(hit, mode)
    positives = (target[eligible] & mask[eligible]).sum(0).clamp_min(1)
    negatives = (~target[eligible] & mask[eligible]).sum(0)
    weight = (negatives / positives).sqrt().clamp(1., 25.).cuda()
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Gate(mode).cuda()
    model.log_weight.copy_(weight.log())
    opt = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.005)
    for step in range(1, STEPS + 1):
        i = eligible[torch.randint(len(eligible), (96,), generator=rng)]
        out = model(x[i].cuda())
        m = mask[i].cuda()
        cls = F.binary_cross_entropy_with_logits(out[:, :3], target[i].float().cuda(), pos_weight=weight, reduction="none")
        cls = ((cls * m).sum(0) / m.sum(0).clamp_min(1)).mean()
        delta = ((margin[i, 1] - margin[i, 0]).cuda() / .25).asinh()
        continuous = F.smooth_l1_loss(out[:, 3], delta)
        clean_loss = F.binary_cross_entropy_with_logits(out[:, 4], clean[i].float().cuda())
        val = model.merit(out)
        event = change[i].cuda()
        pair = (event[:, None] > 0) & (event[None, :] < 0)
        contrast = (pair * F.softplus(.05 + val[None, :] - val[:, None])).sum() / pair.sum().clamp_min(1)
        value = cls + .45 * continuous + .4 * clean_loss + .25 * contrast
        dual.step_update(value, opt, list(model.parameters()))
        opt.step()
        if step in (1, 800, 1600, STEPS):
            print("PAWR_FROZEN_ADOPTION_FIT", side, mode, step, float(value.detach()), flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def scores(models, panel):
    x, ctrl, *_ = panel
    score = torch.stack([m.merit(m(x.cuda())).cpu() for m in models], 1)
    return torch.cat((ctrl, score), 1)


def calibration(models, panels):
    score = [scores(models, p)[p[2] > 0] for p in panels]
    if any(not len(v) for v in score):
        raise ValueError("Each source view requires actual supported calibration packets")
    practical = torch.quantile(torch.cat(score[1:]), torch.tensor([1. - r for r in RATES]), dim=0)
    clean = torch.quantile(score[0], .99, dim=0)
    return practical, torch.maximum(practical, clean)


def evaluate(models, panel, cuts):
    _, _, window_count, hit, _, _, choice, anchor = panel
    score = scores(models, panel)
    ref, winner, native, original = hit[:, :4].T
    actions = hit[:, 4:]
    support = window_count > 0
    present = torch.where(support)[0]
    every = torch.ones_like(support)
    compare = fixed.robust.compare
    rates = {}
    for ri, rate in enumerate(RATES):
        result = {}
        for j, name in enumerate((*CONTROLS, *MODES)):
            order = present[score[present, j].argsort(descending=True, stable=True)]
            match = torch.zeros_like(support)
            match[order[:round(rate * len(hit))]] = True
            result[name] = {}
            for rule, edit in (("matched", match), ("calibrated", support & (score[:, j] > cuts[0][ri, j])),
                               ("clean_protected", support & (score[:, j] > cuts[1][ri, j]))):
                actual = torch.where(edit, winner, ref)
                result[name][rule] = dict(writes=int(edit.sum()), windows=int(window_count[edit].sum()),
                    vs_ref=compare(winner, ref, edit), vs_native=compare(actual, native, every), vs_pawr=compare(actual, original, every),
                    vs_receive=compare(winner, actions[:, 0], edit), vs_donor=compare(winner, actions[:, 1], edit),
                    missed_ranking=int((edit & ~ref & ~winner & actions.any(1)).sum()),
                    rejected_winner=int((~edit & support & ~ref & winner).sum()),
                    safe_alternative=int((edit & ref & ~winner & actions.any(1)).sum()),
                    chosen=torch.bincount(choice[edit], minlength=len(fixed.ACTIONS)).tolist(),
                    anchor=[int((edit & (anchor == k)).sum()) for k in (0, 1)])
        rates[str(rate)] = result
    return dict(rows=len(hit), native=int(native.sum()), fixed_pawr=int(original.sum()), ref=int(ref.sum()),
        available=int(support.sum()), opportunities=int((~ref & winner & support).sum()), rates=rates)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, parent = prior.source_parent(project, side)
    reader = dual.identity.reader(project, side)
    study.smoke(paths, parent, reader, side)
    direction, rank = fixed.robust.frozen_raw(project, side), load_rank(project, side)
    bank, (train, cal, *test) = source(project, side)
    data = cache(project, side, paths, parent, direction, rank, reader, bank, train, batch, "fit")
    models = [fit(data, side, mode) for mode in MODES]
    fit_counts = [dict(gain=int((~p[3][:, 0] & p[3][:, 1] & (p[2] > 0)).sum()),
                       harm=int((p[3][:, 0] & ~p[3][:, 1] & (p[2] > 0)).sum())) for p in data]
    del data
    cuts = calibration(models, cache(project, side, paths, parent, direction, rank, reader, bank, cal, batch, "cal"))
    compact.save(out / "frozen-adoption.pt", dict(side=side, parent=PARENT, modes=MODES,
                models=[m.state_dict() for m in models], dose=fixed.DOSE, cuts=cuts))
    panels = [[evaluate(models, p, cuts) for p in cache(project, side, paths, parent, direction, rank, reader, bank, role, batch, "held")]
              for role in test]
    dual.bench.write_json(out / "source-u.json", dict(side=side, train=len(train), calibration=len(cal), hold=[len(t) for t in test],
        dose=fixed.DOSE, event_counts=fit_counts, new_gate_parameters=sum(p.numel() for p in models[0].parameters()),
        panels=panels, elapsed_seconds=time.perf_counter()-start, claim="Same frozen action, new source-U roles, no true TX or target."))
    print("PAWR_FROZEN_ADOPTION_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan",))
    parser.add_argument("side", choices=("wisig", "lora"))
    parser.add_argument("project", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    run(args.project, args.side, args.root / args.side, args.batch)
