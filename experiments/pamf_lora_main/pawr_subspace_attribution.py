"""Offline same-observation audit for the four branch subspace readouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .pawr_frame_attribution import packet_difference, partition, rescued


SOURCE = "20261213-phase1-pawr-carrier-frames-lora-wisig-s2026122363-r01"
RAW_STUDIES = ("20261214-phase1-pawr-direct-inverse-lora-wisig-s2026122393-r01",
               "20261214-phase1-pawr-forward-cg-lora-wisig-s2026122403-r01")
NAMES = ("response", "detail", "projection", "extended")
OPERATIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "endpoint_d", "endpoint_g")


def incremental_coverage(root, side, fixed, hits):
    """Measure distinct opportunities, counting only exact matched physical observations once."""
    native = fixed[..., 0 if side == "wisig" else 1]
    reference = native | fixed[..., 2] | fixed[..., 4]
    stages = dict(controls=reference, full=hits[..., 0].any(-1),
                  solos=hits[..., 1:5].flatten(-2).any(-1), endpoints=hits[..., 5:].flatten(-2).any(-1))
    alternatives = []
    for run in RAW_STUDIES:
        earlier = torch.load(root.parent/run/side/"interventions.pt", map_location="cpu", weights_only=True)
        if (earlier["side"] != side or tuple(earlier["actions"][:3]) != ("full", "channel", "noise")
                or not torch.equal(earlier["fixed"][1:7, :, :4],
                                   torch.stack((fixed[..., 5], native, fixed[..., 2], fixed[..., 4]), -1))):
            raise ValueError("Historical waveform controls mismatch")
        alternatives.append(earlier["hits"][1:7, :, :, :3])
    old = torch.cat(alternatives, 2)
    stages["fresh_full"] = old[..., 0].any(-1)
    stages["fresh_solos"] = old[..., 1:].flatten(-2).any(-1)
    reached = torch.zeros_like(reference)
    result = {}
    for name, available in stages.items():
        new = available & ~reached
        reached = reached | available
        by_packet = new.reshape(3, 2, 450).sum(0)
        result[name] = dict(upper=int(reached.sum()), added=int(new.sum()),
                            physical=int(new.any(0).sum()), repeated_environments=int((by_packet>=2).sum()))
    # Additional global candidates that cover all four complete versions' failures.
    alternative = hits[..., 5:].flatten(-2).any(-1)
    for group, fields in (("endpoint", alternative), ("older", old.flatten(-2).any(-1))):
        result[group+"_alone"] = int((fields & ~reference).sum())
    result["overlap"] = int((alternative & old.flatten(-2).any(-1) & ~reference).sum())
    return result


def matched_conflict(wave, reference, native, pawr, v17, scores, mask, method):
    """Post-hoc diagnostic only: do larger predicted signed responses indicate the better arm?"""
    full, d, g = wave[..., 0], wave[..., 4], wave[..., 3]
    columns = ((0,), (1,), (0, 1), (0, 1, 2))[method]
    confidence = scores[..., list(columns)].square().sum(-1)
    gap = confidence[..., 0]-confidence[..., 1]
    split = (d != g) & mask
    # On ties keep the actual joint result. No selection using clean predictions.
    preferred = torch.where(gap > 0, d, torch.where(gap < 0, g, full))
    out = {"different": int(split.sum()), "joint_kept": int((full & split).sum()),
           "larger_score_kept": int((preferred & split).sum()), "ties": int(((gap == 0) & split).sum()),
           "d_only": int((d & split).sum()), "g_only": int((g & split).sum())}
    for k, base in (("reference", reference), ("native", native), ("pawr", pawr), ("v17", v17)):
        out[k] = {}
        for category, changed in (("gain", full & ~base), ("loss", ~full & base)):
            cells = [int((changed & (d == a) & (g == b)).sum())
                     for a, b in ((1, 0), (0, 1), (1, 1), (0, 0))]
            if sum(cells) != int(changed.sum()):
                raise ValueError("Ambiguous single-arm outcomes")
            out[k][category] = cells
    return out


def analyze(root, side):
    folder = root/side
    info = json.loads((folder/"source-u.json").read_text(encoding="utf8"))
    rec = torch.load(folder/"interventions.pt", map_location="cpu", weights_only=True)
    before = torch.load(root.parent/SOURCE/side/"interventions.pt", map_location="cpu", weights_only=True)
    if (info["side"] != side or rec["side"] != side or info["train"] != 1800 or info["fit"] != 960
            or info["seed"] != rec["seed"] or info["seed"] != 2026122413 or info["dose"] != .003
            or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != [36, 37, 38]
            or tuple(rec["names"]) != NAMES or tuple(rec["actions"]) != OPERATIONS
            or rec["hits"].shape != (13, 450, 4, 7) or rec["fixed"].shape != (13, 450, 6)
            or rec["hits"].dtype != torch.bool or rec["scores"].shape != (13, 450, 2, 3)):
        raise ValueError("Invalid subspace experiment")
    checks = {k: int((rec[k][:7] != before[k][:7]).sum()) for k in ("choice", "active", "enabled")}
    checks["fixed"] = int((rec["fixed"][:7, :, :4] != before["fixed"][:7]).sum())
    checks["v17"] = int((rec["fixed"][:7, :, 4] != before["hits"][:7, :, 0, 0]).sum())
    if any(checks.values()):
        raise ValueError(f"Inconsistent replay of earlier controls: {checks}")
    enabled = rec["enabled"]
    if not torch.equal(rec["hits"][~enabled], rec["fixed"][..., 5][~enabled][:, None, None].expand(-1, 4, 7)):
        raise ValueError("Bypass changed a decision")
    rng = np.random.default_rng(info["seed"])
    out = dict(run=root.name, side=side, checks=checks, panels={})
    for label, region in (("prior", slice(1, 7)), ("redraw", slice(7, 13)), ("pooled", slice(1, 13))):
        fixed, hits = rec["fixed"][region], rec["hits"][region]
        controls = dict(zip(("dura", "gain", "pawr", "ref", "v17", "raw"), fixed.unbind(-1), strict=True))
        x = controls["native"] = controls["dura" if side == "wisig" else "gain"]
        z, ref = controls["pawr"], controls["ref"]
        old = controls["dura"] | controls["gain"]
        current = hits[..., 0]
        all_methods = current.any(-1)
        prior_union = x | z | controls["v17"]
        all_solos = hits[..., 1:5].flatten(-2).any(-1)
        old_full = hits[..., 5:7].flatten(-2).any(-1)
        choice, valid = rec["choice"][region], rec["active"][region]
        scores = rec["scores"][region][valid]
        panel = dict(rows=valid.numel(), active=int(valid.sum()),
                     references=torch.bincount(choice.flatten(), minlength=2).tolist(),
                     references_active=torch.bincount(choice[valid], minlength=2).tolist(),
                     positive_scores=(scores > 0).sum(0).tolist(),
                     mean_abs_scores=scores.abs().mean(0).tolist(),
                     controls={k: int(a.sum()) for k, a in controls.items()}, methods={},
                     full=rescued(prior_union, all_methods, x, z),
                     with_solo=rescued(prior_union, all_methods | all_solos, x, z),
                     with_endpoints=rescued(prior_union, all_methods | all_solos | old_full, x, z))
        out["panels"][label] = panel
        if label == "prior":
            panel["stages"] = incremental_coverage(root, side, fixed, hits)
        for j, key in enumerate(NAMES):
            wave = hits[..., j, :]
            full = wave[..., 0]
            row = dict(count=int(full.sum()), credit=partition(wave, ref, x, z),
                       only_here=int((full & (current.int().sum(-1)==1)).sum()),
                       new_three=int((full & ~prior_union).sum()),
                       rescue_both=int((full & ~wave[..., 1] & ~wave[..., 2] & ~wave[..., 3] & ~wave[..., 4]
                                        & ~prior_union).sum()))
            panel["methods"][key] = row
            for k, control in controls.items():
                row[k] = packet_difference(full, control, rng)
            for k, cols in (("natural", (1, 2)), ("matched", (3, 4)), ("whole", (6, 5))):
                row[k] = [packet_difference(full, wave[..., col], rng) for col in cols]
            if j:
                row["previous"] = packet_difference(full, current[..., j-1], rng)
            row["sectors"] = [(full.int()-a.int()).reshape(-1, 2, 450).sum((0, 2)).tolist() for a in (x, z)]
            row["independent"] = {}
            for i, arm in enumerate(("dura", "gain")):
                standalone = wave[..., i+5]
                solo = wave[..., 4-i]
                row["independent"][arm] = dict(
                    count=int(standalone.sum()), comparable=packet_difference(standalone, controls[arm], rng),
                    versus_native=packet_difference(standalone, x, rng), versus_pawr=packet_difference(standalone, z, rng),
                    same_ref=int(solo.sum()), same_ref_delta=packet_difference(solo, ref, rng),
                    new=int((~prior_union & standalone).sum()),
                    unique=int((~old & standalone & ~wave[..., 6-i]).sum()))
                if label == "prior":
                    # Gain's uncorrected endpoint also differs in timing; V17 shares this front end.
                    col = before["actions"].index("endpoint_"+("d" if i == 0 else "g"))
                    v17 = before["hits"][region, :, 0, col]
                    row["independent"][arm]["same_front_end_v17"] = packet_difference(standalone, v17, rng)
            row["endpoint_union"] = rescued(old, wave[..., 5:7].any(-1), x, z)
            row["conflict"] = matched_conflict(wave, ref, x, z, controls["v17"], rec["scores"][region], valid, j)
            row["possible"] = rescued(prior_union, wave[..., :5].any(-1), x, z)
            for label2, (drop_d, drop_g) in {"natural": (1, 2), "matched": (3, 4)}.items():
                both = wave[..., drop_d] & wave[..., drop_g]
                either = wave[..., drop_d] | wave[..., drop_g]
                row[label2+"_interaction"] = dict(
                    joint_only=int((full & ~either).sum()), joint_only_lost=int((~full & both).sum()),
                    donor_held=int((full & (wave[..., drop_d] != wave[..., drop_g])).sum()),
                    donor_lost=int((~full & (wave[..., drop_d] != wave[..., drop_g])).sum()),
                    upper=int(either.sum()))
            if label != "pooled":
                summary = info["results"][label]["methods"][key]
                if (row["count"] != summary["count"] or row["credit"]["new_both"] != summary["new"]
                        or row["credit"]["hurt_both"] != summary["hurt"]):
                    raise ValueError("Different paired labels")
                for mode in ("natural", "matched", "whole"):
                    if [a["net"] for a in row[mode]] != [a["delta"] for a in summary[mode]]:
                        raise ValueError("Inconsistent intervention")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
