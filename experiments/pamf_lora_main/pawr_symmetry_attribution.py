"""Compare independent endpoints, signed decisions and paired historical effects on source U."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .pawr_frame_attribution import packet_difference, partition, rescued


PREVIOUS = "20261214-phase1-pawr-local-tangents-lora-wisig-s2026122423-r01"
FIRST = "20261214-phase1-pawr-branch-subspace-lora-wisig-s2026122413-r01"
NAMES = ("delay", "carrier", "field", "protected")
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "endpoint_d", "endpoint_g",
           "invert_d", "invert_g", "invert_both", "fourfold")
FIXED = ("dura", "gain", "pawr", "ref", "v17", "raw")


def shift_counts(earlier, proposed, base):
    return dict(repaired=int((base & ~earlier & proposed).sum()), harmed=int((base & earlier & ~proposed).sum()),
                preserved=int((~base & earlier & proposed).sum()), lost=int((~base & earlier & ~proposed).sum()),
                added=int((~base & ~earlier & proposed).sum()))


def sign_diagnosis(wave, base, rng):
    full, inv_d, inv_g, inv_both = wave[..., 0], wave[..., 7], wave[..., 8], wave[..., 9]
    either = inv_d | inv_g
    other = either | inv_both
    sign_losses = base & ~full
    return dict(chosen_over_d=packet_difference(full, inv_d, rng),
                chosen_over_g=packet_difference(full, inv_g, rng),
                chosen_over_both=packet_difference(full, inv_both, rng),
                unique=int((full & ~other).sum()), unused=int((~full & other).sum()),
                upper=int((full | other).sum()),
                repaired_by_flip=[int((sign_losses & mask).sum()) for mask in
                                  (inv_d & ~inv_g, inv_g & ~inv_d, inv_d & inv_g,
                                   ~either & inv_both, ~other)],
                larger=packet_difference(wave[..., 10], full, rng),
                larger_vs_native=packet_difference(wave[..., 10], base, rng))


def effects_on_v17(new, old, native, rng):
    counts = shift_counts(old, new, native)
    diff = packet_difference(new, old, rng)
    if counts["repaired"]+counts["added"] != diff["gains"] or counts["harmed"]+counts["lost"] != diff["harms"]:
        raise ValueError("Inconsistent V17 losses")
    return counts


def routing_breakdown(hits, indices, active, reference, native, pawr, v17):
    """Keep the actual selected directions fixed. Where did changing family or sign help?"""
    full = hits[..., 3, 0]
    family = indices//2
    same = family[..., 0] == family[..., 1]
    prior = family == 3
    groups = {"both_v17": prior.all(-1), "only_d_v17": prior[..., 0] & ~prior[..., 1],
              "only_g_v17": prior[..., 1] & ~prior[..., 0],
              "same_new": ~prior.any(-1) & same, "different_new": ~prior.any(-1) & ~same}
    if not (torch.stack(list(groups.values()), -1).int().sum(-1)==1).all():
        raise ValueError("Overlapping family strata")
    out = {}
    for name, group in groups.items():
        use = group & active
        better = ~v17 & full & use
        worse = v17 & ~full & use
        out[name] = dict(count=int(use.sum()), gains=int(better.sum()), harms=int(worse.sum()),
                         native=int(((full.int()-native.int())*use).sum()),
                         pawr=int(((full.int()-pawr.int())*use).sum()),
                         flip_rescues=int((worse & hits[..., 3, 7:10].any(-1)).sum()),
                         fixed_family_rescues=int((worse & hits[..., :3, 0].any(-1)).sum()))
    # Distinguish available evidence from a recommendation. No per-packet lookup at inference.
    potential = active & ~reference & hits[..., :3, 0].any(-1)
    offer = hits[..., :3, 0]
    def offered(idx):
        return (idx < 3) & offer.gather(-1, idx.clamp_max(2)[..., None]).squeeze(-1)
    d, g = [offered(idx) for idx in family.unbind(-1)]
    counts = [int((potential & ~full & mask).sum()) for mask in
              (~d & ~g, d & ~g, ~d & g, d & g & ~same, d & g & same)]
    if sum(counts) != int((potential & ~full).sum()):
        raise ValueError("Missing routing stratum")
    return dict(groups=out, possible=int(potential.sum()), taken=int((potential & full).sum()),
                missed_family=counts, missed_flippable=int((potential & ~full & hits[..., 3, 7:10].any(-1)).sum()))


def inspect(root, side):
    rec = torch.load(root/side/"interventions.pt", map_location="cpu", weights_only=True)
    prior = torch.load(root.parent/PREVIOUS/side/"interventions.pt", map_location="cpu", weights_only=True)
    early = torch.load(root.parent/FIRST/side/"interventions.pt", map_location="cpu", weights_only=True)
    info = json.loads((root/side/"source-u.json").read_text(encoding="utf8"))
    if (info["side"] != side or rec["side"] != side or info["train"] != 1800 or info["fit"] != 960
            or info["seed"] != rec["seed"] or info["seed"] != 2026122433 or info["dose"] != .003
            or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != [42, 43, 44]
            or tuple(rec["names"]) != NAMES or tuple(rec["actions"]) != ACTIONS
            or rec["hits"].shape != (13, 450, 4, 11) or rec["fixed"].shape != (13, 450, 6)
            or rec["hits"].dtype != torch.bool or rec["picks"].shape != (13, 450, 2)
            or prior["side"] != side or early["side"] != side or prior["names"][1] != "innovation"):
        raise ValueError("Unsupported response study")
    checks = {k: int((rec[k][:7] != prior[k][:7]).sum()) for k in ("choice", "active", "enabled")}
    checks["prior"] = int((rec["fixed"][:7] != prior["fixed"][:7, :, :6]).sum())
    checks["early"] = int((rec["fixed"][:7] != early["fixed"][:7]).sum())
    if any(checks.values()):
        raise ValueError(f"Different historical control states: {checks}")
    off = ~rec["enabled"]
    if not torch.equal(rec["hits"][off], rec["fixed"][..., 5][off][:, None, None].expand(-1, 4, 11)):
        raise ValueError("Bypass changed a decision")
    rng = np.random.default_rng(info["seed"])
    out = dict(run=root.name, side=side, checks=checks, panels={})
    for label, region in (("prior", slice(1, 7)), ("redraw", slice(7, 13)), ("pooled", slice(1, 13))):
        fixed, hits = rec["fixed"][region], rec["hits"][region]
        controls = dict(zip(FIXED, fixed.unbind(-1), strict=True))
        native = controls["native"] = controls["dura" if side == "wisig" else "gain"]
        pawr, ref, v17 = controls["pawr"], controls["ref"], controls["v17"]
        base = native | pawr | v17
        choice, active = rec["choice"][region], rec["active"][region]
        selected = rec["picks"][region][active]
        panel = dict(rows=active.numel(), active=int(active.sum()),
                     references_active=torch.bincount(choice[active], minlength=2).tolist(),
                     controls={k: int(z.sum()) for k, z in controls.items()}, methods={},
                     signed_choices=[torch.bincount(col, minlength=8).tolist() for col in selected.T],
                     support=rec["support"][region][active].float().mean((0, 3)).tolist())
        proposed = hits[..., 0].any(-1)
        alternatives = hits[..., (0, 7, 8, 9)].flatten(-2).any(-1)
        for key, cand in (("full", proposed), ("with_solo", hits[..., :5].flatten(-2).any(-1)),
                          ("with_endpoints", hits[..., :7].flatten(-2).any(-1)), ("signed", alternatives)):
            panel[key] = rescued(base, cand, native, pawr)
        if label == "prior":
            old = base | prior["hits"][region, :, :, 0].any(-1) | early["hits"][region, :, :, 0].any(-1)
            panel["earlier"] = dict(upper=int(old.sum()), gained=int((~old & proposed).sum()),
                                    physical=int((~old & proposed).any(0).sum()),
                                    signed_extra=int((~old & alternatives).sum()))
            panel["earlier"]["route"] = routing_breakdown(hits, rec["picks"][region], active, old, native, pawr, v17)
        panel["route"] = routing_breakdown(hits, rec["picks"][region], active, base, native, pawr, v17)
        out["panels"][label] = panel
        for i, name in enumerate(NAMES):
            wave = hits[..., i, :]
            full = wave[..., 0]
            item = dict(count=int(full.sum()), credit=partition(wave, ref, native, pawr),
                        novel=int((full & ~base).sum()),
                        shift=effects_on_v17(full, v17, native, rng),
                        signs=sign_diagnosis(wave, native, rng), independent={})
            for k, z in controls.items():
                item[k] = packet_difference(full, z, rng)
            for k, cols in (("natural", (1, 2)), ("matched", (3, 4)), ("whole", (6, 5))):
                item[k] = [packet_difference(full, wave[..., col], rng) for col in cols]
            item["sectors"] = [(full.int()-z.int()).reshape(-1, 2, 450).sum((0, 2)).tolist() for z in (native, pawr)]
            for j, branch in enumerate(("dura", "gain")):
                endpoint = wave[..., 5+j]
                data = dict(count=int(endpoint.sum()), local=int(wave[..., 4-j].sum()),
                            base=packet_difference(endpoint, controls[branch], rng),
                            native=packet_difference(endpoint, native, rng), pawr=packet_difference(endpoint, pawr, rng))
                if label == "prior":
                    data["matched_v42"] = packet_difference(endpoint, prior["hits"][region, :, 1, 5+j], rng)
                item["independent"][branch] = data
            if label == "prior":
                item["v42"] = packet_difference(full, prior["hits"][region, :, 1, 0], rng)
                item["novel_prior"] = int((~old & full).sum())
            if label != "pooled":
                expected = info["results"][label]["methods"][name]
                for k in ("native", "pawr", "v17"):
                    if item[k]["net"] != expected[k]["delta"] or item[k]["repeats"] != expected[k]["draws"]:
                        raise ValueError("Summary mismatch")
                for k in ("natural", "matched", "whole"):
                    if [z["net"] for z in item[k]] != [z["delta"] for z in expected[k]]:
                        raise ValueError("Incorrect withdrawal")
            if sum(item["signs"]["repaired_by_flip"]) != item["native"]["harms"]:
                raise ValueError("Unaccounted counterfactual flip")
            panel["methods"][name] = item
    all_controls = torch.cat((early["fixed"][1:], prior["fixed"][7:, :, :6], rec["fixed"][7:]), 0)
    if all_controls.shape != (24, 450, 6):
        raise ValueError("Non-unique draw count")
    controls = dict(zip(FIXED, all_controls.unbind(-1), strict=True))
    native = controls["dura" if side=="wisig" else "gain"]
    out["combined"] = dict(counts=[int(x.sum()) for x in (native, controls["pawr"], controls["v17"])],
                           native=packet_difference(controls["v17"], native, rng),
                           pawr=packet_difference(controls["v17"], controls["pawr"], rng))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(inspect(args.folder, args.side)))
