"""Physical packet paired analysis of V41-V44 local updates. Never reads an identity label."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .pawr_frame_attribution import packet_difference, partition, rescued


PREVIOUS = "20261214-phase1-pawr-branch-subspace-lora-wisig-s2026122413-r01"
NAMES = ("transport", "innovation", "joint", "stable")
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "endpoint_d", "endpoint_g")
CONTROLS = ("dura", "gain", "pawr", "ref", "v17", "raw", "v40")


def flow(wave, base, support):
    full, d, g = wave[..., 0], wave[..., 4], wave[..., 3]
    result = {}
    for key, changed in (("gain", full & ~base), ("loss", ~full & base)):
        selection = changed & support
        bins = [int((selection & (d == i) & (g == j)).sum()) for i, j in ((1, 0), (0, 1), (1, 1), (0, 0))]
        if sum(bins) != int(selection.sum()):
            raise ValueError("Incomplete gain/loss partition")
        result[key] = bins
    return result


def compare_stages(old, new, native):
    # Among old losses and old rescues vs native, count exactly which observations changed.
    return dict(repaired=int((native & ~old & new).sum()), damaged=int((native & old & ~new).sum()),
                missed=int((native & ~old & ~new).sum()), kept=int((~native & old & new).sum()),
                forfeited=int((~native & old & ~new).sum()), extra=int((~native & ~old & new).sum()))


def across_runs(rec, old, side):
    """Use 18-20 once. Only V17, V40 and both baselines also cover 36-38 and 39-41."""
    rng = np.random.default_rng(2026122424)
    # In 2413 V40 is method 3. In 2423 it is control 6.
    j = 0 if side == "wisig" else 1
    first = torch.cat((old["fixed"][1:, :, [j, 2, 4]], old["hits"][1:, :, 3, :1]), -1)
    added = rec["fixed"][7:, :, [j, 2, 4, 6]]
    fixed = torch.cat((first, added), 0)
    if fixed.shape != (18, 450, 4):
        raise ValueError("Expected exactly nine channel realizations")
    native, pawr, v17, v40 = fixed.unbind(-1)
    out = dict(counts=fixed.sum((0, 1)).tolist(), v17_native=packet_difference(v17, native, rng),
               v17_pawr=packet_difference(v17, pawr, rng), v40_native=packet_difference(v40, native, rng),
               v40_pawr=packet_difference(v40, pawr, rng), v40_v17=packet_difference(v40, v17, rng))
    # Eight-way matching is possible only in draws 18-20.
    previous = old["hits"][1:7, :, :, 0]
    current = rec["hits"][1:7, :, :, 0]
    ctrl = fixed[:6].any(-1)
    prev_union, now_union = previous.any(-1), current.any(-1)
    out["prior"] = dict(controls=int(ctrl.sum()), with_first=int((ctrl | prev_union).sum()),
                        with_second=int((ctrl | now_union).sum()), with_all=int((ctrl | prev_union | now_union).sum()),
                        new_by_second=int((now_union & ~prev_union & ~ctrl).sum()))
    return out


def analyze(root, side):
    rec = torch.load(root/side/"interventions.pt", map_location="cpu", weights_only=True)
    old = torch.load(root.parent/PREVIOUS/side/"interventions.pt", map_location="cpu", weights_only=True)
    info = json.loads((root/side/"source-u.json").read_text(encoding="utf8"))
    if (info["side"] != side or rec["side"] != side or info["train"] != 1800 or info["fit"] != 960
            or info["seed"] != rec["seed"] or info["seed"] != 2026122423 or info["dose"] != .003
            or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != [39, 40, 41]
            or tuple(rec["names"]) != NAMES or tuple(rec["actions"]) != ACTIONS
            or rec["hits"].shape != (13, 450, 4, 7) or rec["fixed"].shape != (13, 450, 7)
            or rec["hits"].dtype != torch.bool or rec["scores"].shape != (13, 450, 2, 4, 2, 4)
            or rec["parent"] != PREVIOUS or old["side"] != side or old["names"][-1] != "extended"):
        raise ValueError("Invalid tangent experiment")
    checks = {k: int((rec[k][:7] != old[k][:7]).sum()) for k in ("choice", "active", "enabled")}
    checks["fixed"] = int((rec["fixed"][:7, :, :6] != old["fixed"][:7]).sum())
    checks["v40"] = int((rec["fixed"][:7, :, 6] != old["hits"][:7, :, -1, 0]).sum())
    if any(checks.values()):
        raise ValueError(f"Different historical control states: {checks}")
    off = ~rec["enabled"]
    if not torch.equal(rec["hits"][off], rec["fixed"][..., 5][off][:, None, None].expand(-1, 4, 7)):
        raise ValueError("Incorrect bypass")
    rng = np.random.default_rng(info["seed"])
    out = dict(run=root.name, side=side, checks=checks, panels={}, combined=across_runs(rec, old, side))
    for label, region in (("prior", slice(1, 7)), ("redraw", slice(7, 13)), ("pooled", slice(1, 13))):
        fixed, hits = rec["fixed"][region], rec["hits"][region]
        controls = dict(zip(CONTROLS, fixed.unbind(-1), strict=True))
        native = controls["native"] = controls["dura" if side == "wisig" else "gain"]
        z, ref, v17, v40 = [controls[k] for k in ("pawr", "ref", "v17", "v40")]
        baseline = native | z | v17 | v40
        choice, valid = rec["choice"][region], rec["active"][region]
        coeff = rec["scores"][region][valid]
        sd, avg = torch.std_mean(coeff, -1, unbiased=False)
        panel = dict(rows=valid.numel(), active=int(valid.sum()),
                     references_active=torch.bincount(choice[valid], minlength=2).tolist(),
                     controls={k: int(a.sum()) for k, a in controls.items()}, methods={},
                     unstable=(avg.abs()<2*sd).float().mean((0, 2)).tolist(),
                     agreement=((coeff.amin(-1)*coeff.amax(-1)) > 0).float().mean((0, 2)).tolist())
        for k, selection in (("full", hits[..., 0].any(-1)), ("with_solo", hits[..., :5].flatten(-2).any(-1)),
                             ("with_endpoints", hits.flatten(-2).any(-1))):
            panel[k] = rescued(baseline, selection, native, z)
        out["panels"][label] = panel
        for i, name in enumerate(NAMES):
            wave = hits[..., i, :]
            full = wave[..., 0]
            row = dict(count=int(full.sum()), credit=partition(wave, ref, native, z),
                       new_four=int((full & ~baseline).sum()),
                       rescue_both=int((full & ~wave[..., 1:5].any(-1) & ~baseline).sum()),
                       conflict=flow(wave, native, torch.ones_like(valid)),
                       shift={k: compare_stages(controls[k], full, native) for k in ("v17", "v40")})
            panel["methods"][name] = row
            for k, value in controls.items():
                row[k] = packet_difference(full, value, rng)
            for k, cols in (("natural", (1, 2)), ("matched", (3, 4)), ("whole", (6, 5))):
                row[k] = [packet_difference(full, wave[..., col], rng) for col in cols]
            row["independent"] = {}
            for j, k in enumerate(("dura", "gain")):
                endpoint = wave[..., 5+j]
                delta = dict(count=int(endpoint.sum()), comparable=packet_difference(endpoint, controls[k], rng),
                             versus_native=packet_difference(endpoint, native, rng),
                             versus_pawr=packet_difference(endpoint, z, rng),
                             same_ref=int(wave[..., 4-j].sum()))
                if label == "prior":
                    delta["same_front_end_v40"] = packet_difference(endpoint, old["hits"][region, :, 3, 5+j], rng)
                row["independent"][k] = delta
            row["sectors"] = [(full.int()-a.int()).reshape(-1, 2, 450).sum((0, 2)).tolist() for a in (native, z)]
            if i > 0:
                row["prev"] = packet_difference(full, hits[..., i-1, 0], rng)
            if label == "prior":
                parent = old["hits"][region, :, 3]
                d, g = parent[..., 4], parent[..., 3]
                event = native & ~v40
                row["legacy_losses"] = []
                for mask in (d != g, d & g, ~d & ~g):
                    row["legacy_losses"].append([int((event & mask & full).sum()), int((event & mask).sum())])
            if label != "pooled":
                summary = info["results"][label]["methods"][name]
                for k in ("native", "pawr", "v17", "v40"):
                    if row[k]["net"] != summary[k]["delta"] or row[k]["repeats"] != summary[k]["draws"]:
                        raise ValueError("Different decision summaries")
                for k in ("natural", "matched", "whole"):
                    if [v["net"] for v in row[k]] != [v["delta"] for v in summary[k]]:
                        raise ValueError("Wrong intervention effect")
            for k, change in row["shift"].items():
                if change["repaired"]-change["damaged"]+change["extra"]-change["forfeited"] != row[k]["net"]:
                    raise ValueError("Invalid matched loss attribution")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
