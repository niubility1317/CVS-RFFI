"""Audit source-U airborne distortion separation without reading any true TX label."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .pawr_frame_attribution import packet_difference


PRIOR = "20261213-phase1-pawr-carrier-frames-lora-wisig-s2026122363-r01"
NAMES = ("joint", "separated", "coupled")
SOLVERS = ("one", "three", "prior")
DIRECT = "20261214-phase1-pawr-direct-inverse-lora-wisig-s2026122393-r01"
LABELS = ("full", "channel", "noise", "natural_channel", "equal_channel", "equal_noise")
BASES = ("raw", "native", "pawr", "v17", "sync")


def ratio(before, after):
    denominator = float(before.double().sum())
    return 1.-float(after.double().sum())/denominator if denominator else None


def dose_decomposition(triplet):
    """Decompose IQ residual energy at a fixed direction. All targets are evaluation-only."""
    target, remaining, power = triplet.double().unbind(-1)
    inner = (target+power-remaining)*.5
    mask = power > 1.e-12
    projected = torch.where(mask, inner.square()/power.clamp_min(1.e-12), 0.).minimum(target)
    available = projected*(inner > 0)
    total = float(target.sum())
    if not total:
        return None
    achieved = 1.-float(remaining.sum())/total
    positive = float(available.sum())/total
    signed = float(projected.sum())/total
    if positive < achieved-1.e-5 or signed > 1.+1.e-5:
        raise ValueError("Invalid scalar projection")
    return dict(achieved=achieved, optimal_nonnegative=positive, optimal_signed=signed,
                recoverable_by_scale=positive-achieved, recoverable_by_flip=signed-positive,
                outside_direction=1.-signed, no_update=int((~mask).sum()),
                reversed=int((mask & (inner < 0)).sum()), nonpositive=int((mask & (inner <= 0)).sum()),
                too_large=int((mask & (inner > 0) & (inner < power)).sum()),
                target_energy=total/target.numel(), update_energy=float(power.mean()))


def component_stats(t, correct, reference):
    before, after, correction = t.unbind(-1)
    reduced = before > after
    return dict(reduction=ratio(before, after), reduced=int(reduced.sum()),
                mean_rms=float(correction.double().sqrt().mean()),
                improved_and_rescued=int((reduced & correct & ~reference).sum()),
                improved_and_harmed=int((reduced & ~correct & reference).sum()),
                degraded_and_rescued=int((~reduced & correct & ~reference).sum()),
                degraded_and_harmed=int((~reduced & ~correct & reference).sum()))


def contribution(full, ref, only_c, only_n):
    result = {}
    for label, mask in (("rescues", full & ~ref), ("harms", ~full & ref)):
        parts = [mask & ((only_c != ref) == i) & ((only_n != ref) == j)
                 for i, j in ((1, 0), (0, 1), (1, 1), (0, 0))]
        result[label] = [int(z.sum()) for z in parts]
    return result


def transition_chain(full, fixed):
    """Partition paired changes by earlier raw/synchronized decisions, without causal claims."""
    raw, sync = fixed["raw"], fixed["sync"]
    out = {}
    for name in ("native", "pawr", "v17"):
        baseline = fixed[name]
        data = {}
        for kind, changed in (("gained", full & ~baseline), ("lost", baseline & ~full)):
            data[kind] = {f"raw{r}_sync{s}": int((changed & (raw == r) & (sync == s)).sum())
                          for r in (0, 1) for s in (0, 1)}
            if sum(data[kind].values()) != int(changed.sum()):
                raise ValueError("Non-exhaustive transition chain")
        out[name] = data
    return out


def recurrence(mask):
    # Same physical packets and environment, independent channel realizations.
    groups = mask.reshape(2, 3, 2, 450).any(1)
    packets = groups.any(1)
    return dict(prior=int(groups[0].sum()), redraw=int(groups[1].sum()),
                both=int((groups[0] & groups[1]).sum()), packets_prior=int(packets[0].sum()),
                packets_redraw=int(packets[1].sum()), packets_both=int(packets.all(0).sum()))


def summarize(rec, rows, rng):
    models = tuple(rec["names"])
    fixed = dict(zip(BASES, rec["fixed"][rows].unbind(-1), strict=True))
    hit, geo = rec["hits"][rows], rec["geometry"][rows]
    shifted = rec["lag"][rows] != 0
    active = rec["active"][rows]
    ref = fixed["sync"]
    if not torch.equal(hit[~active], ref[~active][:, None, None].expand(-1, len(models), len(LABELS))):
        raise ValueError("Bypass did not return original waveform decisions")
    out = dict(controls={k: int(x.sum()) for k, x in fixed.items()}, rows=ref.numel(), active=int(active.sum()),
               shifted=int(shifted.sum()), lag24=int((rec["lag"][rows] == 24).sum()),
               sync=packet_difference(ref, fixed["raw"], rng), methods={})
    old = fixed["native"] | fixed["pawr"] | fixed["v17"]
    complete = hit[..., 0]
    any_candidate = hit[..., [0, 1, 2]].flatten(-2).any(-1)
    out["union"] = dict(full=int(complete.any(-1).sum()),
                        full_new=int((~old & complete.any(-1)).sum()),
                        with_solo=int(any_candidate.sum()), with_solo_new=int((~old & any_candidate).sum()),
                        all_miss=int((~old & ~any_candidate).sum()))
    for j, name in enumerate(models):
        bank = dict(zip(LABELS, hit[..., j, :].unbind(-1), strict=True))
        full = bank["full"]
        data = dict(count=int(full.sum()), new_both=int((full & ~fixed["native"] & ~fixed["pawr"]).sum()),
                    new_three=int((full & ~old).sum()), harms_both=int((~full & fixed["native"] & fixed["pawr"]).sum()),
                    exclusive=int((full & (complete.long().sum(-1) == 1)).sum()))
        for k, value in fixed.items():
            data[k] = packet_difference(full, value, rng)
        for k in ("channel", "noise"):
            data[k] = dict(count=int(bank[k].sum()), versus_sync=packet_difference(bank[k], ref, rng),
                           versus_native=packet_difference(bank[k], fixed["native"], rng),
                           versus_pawr=packet_difference(bank[k], fixed["pawr"], rng),
                           new_both=int((bank[k] & ~fixed["native"] & ~fixed["pawr"]).sum()))
        for kind, keys in (("natural", ("noise", "natural_channel")), ("matched", ("equal_noise", "equal_channel")),
                           ("recompute", ("noise", "channel"))):
            data[kind] = [packet_difference(full, bank[k], rng) for k in keys]
        data["partition"] = contribution(full, ref, bank["channel"], bank["noise"])
        data["transition_chain"] = transition_chain(full, fixed)
        if full.shape[0] == 12:
            data["recurrence"] = {k: recurrence(v) for k, v in (
                ("new_three", full & ~old), ("lost_both", ~full & fixed["native"] & fixed["pawr"]),
                ("native_gain", full & ~fixed["native"]), ("native_loss", ~full & fixed["native"]))}
        for i, label in enumerate(("channel", "noise", "complete")):
            score = full if i == 2 else bank["natural_channel" if i == 0 else "noise"]
            data[label+"_geometry"] = component_stats(geo[:, :, j, 3*i:3*i+3], score, ref)
            data[label+"_geometry"]["dose"] = dose_decomposition(geo[:, :, j, 3*i:3*i+3])
        data["sectors"] = [(full.int()-fixed[k].int()).reshape(-1, 2, 450).sum((0, 2)).tolist()
                           for k in ("native", "pawr")]
        # Error vectors can cancel even when their individual physical estimates are poor.
        totals = geo[:, :, j].double().sum((0, 1)).reshape(3, 3)
        data["cancellation"] = {}
        for position, key in enumerate(("target", "error", "update")):
            c2, n2, total = totals[:, position].tolist()
            data["cancellation"][key] = dict(
                cancelled=1.-total/(c2+n2) if c2+n2 else None,
                cosine=(total-c2-n2)/(2.*(c2*n2)**.5) if c2*n2 else None)
        data["changed_after_sync"] = [int(((full != ref) & mask).sum()) for mask in (shifted, ~shifted)]
        if j:
            data["previous"] = packet_difference(full, complete[..., j-1], rng)
        out["methods"][name] = data
    return out


def analyze(root, side):
    folder = root/side
    info = json.loads((folder/"source-u.json").read_text(encoding="utf8"))
    rec = torch.load(folder/"interventions.pt", map_location="cpu", weights_only=True)
    if (info["seed"] != 2026122393 or info["train"] != 1800 or info["steps"] != 5200
            or info["sync_steps"] != 2600 or info["prior_draws"] != [18, 19, 20]
            or info["additional_draws"] != [33, 34, 35] or info["side"] != side or rec["side"] != side
            or tuple(rec["names"]) not in (NAMES, SOLVERS) or tuple(rec["actions"]) != LABELS or tuple(rec["controls"]) != BASES
            or rec["hits"].shape != (13, 450, 3, 6) or rec["hits"].dtype != torch.bool):
        raise ValueError("Unexpected data role, seed or method")
    prior = torch.load(root.parent/PRIOR/side/"interventions.pt", map_location="cpu", weights_only=True)
    checks = dict(native=prior["fixed"][:7, :, 0 if side=="wisig" else 1],
                  pawr=prior["fixed"][:7, :, 2], v17=prior["hits"][:7, :, 0, 0])
    diffs = {k: int((rec["fixed"][:7, :, BASES.index(k)] != value).sum()) for k, value in checks.items()}
    if any(diffs.values()):
        raise ValueError(f"Changed historical controls: {diffs}")
    result = dict(run=root.name, side=side, differences=diffs, panels={})
    compare = tuple(rec["names"]) == SOLVERS
    if compare:
        first = torch.load(root.parent/DIRECT/side/"interventions.pt", map_location="cpu", weights_only=True)
        if (tuple(first["names"]) != NAMES or first["side"] != side or first["seed"] != rec["seed"]
                or not torch.equal(first["fixed"][..., :4], rec["fixed"][..., :4])):
            raise ValueError("Different physical controls in solver comparison")
        result["paired_with"] = DIRECT
        result["acquisition_differences"] = {k: int((rec[k] != first[k]).sum()) for k in ("lag", "active")}
        result["acquisition_differences"]["sync"] = int((rec["fixed"][..., 4] != first["fixed"][..., 4]).sum())
    rng = np.random.default_rng(info["seed"])
    for label, rows in (("prior", slice(1, 7)), ("redraw", slice(7, 13)), ("pooled", slice(1, 13))):
        result["panels"][label] = item = summarize(rec, rows, rng)
        if compare:
            before = first["hits"][rows, :, :, 0]
            latest = rec["hits"][rows, :, :, 0]
            reference = rec["fixed"][rows, :, 1:4].any(-1)
            union = torch.cat((before, latest), -1)
            extended = torch.cat([obj["hits"][rows, :, :, :3].flatten(-2) for obj in (first, rec)], -1)
            result["panels"][label]["six"] = dict(
                upper=int(union.any(-1).sum()), new_three=int((~reference & union.any(-1)).sum()),
                extended_upper=int(extended.any(-1).sum()),
                extended_new=int((extended.any(-1) & ~reference).sum()),
                extended_missing=int((~extended.any(-1) & ~reference).sum()),
                direct_only=int((before.any(-1) & ~latest.any(-1)).sum()),
                solver_only=int((~before.any(-1) & latest.any(-1)).sum()),
                missed=int((~union.any(-1) & ~reference).sum()),
                exclusive=[int(((union.int().sum(-1)==1) & x).sum()) for x in union.unbind(-1)])
            if label == "pooled":
                item["six"]["recurrence"] = recurrence(~reference & union.any(-1))
            if label == "prior":
                # Only the first three draws have a saved, paired output of both older paths.
                old = prior["fixed"][rows, :, :2]
                old_union = old.any(-1)
                old_paths = dict(dura=int(old[..., 0].sum()), gain=int(old[..., 1].sum()),
                                 union=int(old_union.sum()), methods={})
                for record in (first, rec):
                    for j, method in enumerate(record["names"]):
                        c, n = record["hits"][rows, :, j, 1:3].unbind(-1)
                        hit = c | n
                        old_paths["methods"][method] = dict(
                            channel=int(c.sum()), noise=int(n.sum()),
                            channel_vs_dura=packet_difference(c, old[..., 0], rng),
                            noise_vs_gain=packet_difference(n, old[..., 1], rng),
                            union=int(hit.sum()), new=int((hit & ~old_union).sum()),
                            lost=int((~hit & old_union).sum()),
                            c_only_new=int((c & ~n & ~old_union).sum()),
                            n_only_new=int((~c & n & ~old_union).sum()))
                item["old_paths"] = old_paths
            for i, k in enumerate(SOLVERS):
                item["methods"][k]["vs_v33"] = packet_difference(latest[..., i], before[..., 2], rng)
                item["methods"][k]["vs_v34"] = packet_difference(latest[..., i], latest[..., 0], rng)
        if label == "pooled":
            continue
        old = info["results"][label]
        if old["controls"] != item["controls"] or item["active"] != old["active"]:
            raise ValueError("Unmatched controls or activation")
        for key, x in item["methods"].items():
            y = old["methods"][key]
            if x["count"] != y["count"] or x["new_both"] != y["new"] or x["harms_both"] != y["hurt"]:
                raise ValueError("Different results")
            for mode in ("natural", "matched", "recompute"):
                if [a["net"] for a in x[mode]] != [a["delta"] for a in y[mode]]:
                    raise ValueError("Different branch effects")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
