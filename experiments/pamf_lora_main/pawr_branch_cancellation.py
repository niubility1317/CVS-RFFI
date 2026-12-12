"""Source-only diagnostics of destructive interference and counterfactual credit.

The capture stores norms, not the four component waveforms. For w=c+d+g,
abs(||w||-||c||) <= ||d+g|| <= ||w||+||c||. The law of cosines bounds
the real D/G cosine. Report pairs whose bounds certify opposition or
alignment. Counts are lower bounds, not estimates of the exact fraction.
"""
import argparse
import json
from pathlib import Path

import torch


def bounds(energy):
    total, d, g, common = energy.double().unbind(-1)
    eligible = (d > 1.e-6) & (g > 1.e-6)
    denom = (2*d*g).clamp_min(1.e-24)
    remaining = d.square()+g.square()
    lo = ((total-common).square()-remaining)/denom
    hi = ((total+common).square()-remaining)/denom
    return eligible, lo, hi


def report(energy, flags, active, native, pawr):
    valid, lower, upper = bounds(energy)
    keep = valid & active
    negative = keep & (upper < -1.e-4)
    strong = keep & (upper < -.5001)
    full = flags["full"]
    ref = flags["reference"]
    total, d, g, c = energy.double()[keep].sum(0)
    if not int(keep.sum()) or not torch.isfinite(energy).all():
        raise ValueError("Missing joint doses")
    out = dict(n=len(full), active=int(active.sum()), comparable=int(keep.sum()),
               negative_lower=int(negative.sum()), strong_lower=int(strong.sum()),
               aligned_lower=int((keep & (lower > .9001)).sum()),
               near_cap_024=int((keep & (energy[:, 0] >= .99*.024)).sum()),
               norm_ratio=float(total/(d+g+c)), components=[float(x/keep.sum()) for x in (total, d, g, c)],
               native_gain=int((full & ~native).sum()), native_loss=int((~full & native).sum()),
               new_vs_both=int((full & ~native & ~pawr).sum()), harms_both=int((~full & native & pawr).sum()),
               strong_gain=int((strong & full & ~native).sum()),
               strong_loss=int((strong & ~full & native).sum()), arms={})
    for name in ("natural_d", "natural_g", "matched_d", "matched_g", "refit_d", "refit_g"):
        helped = full & ~flags[name]
        lost = ~full & flags[name]
        out["arms"][name] = dict(helped=int(helped.sum()), lost=int(lost.sum()),
                                 on_ref_kept=int((helped & ref).sum()),
                                 on_ref_fail=int((helped & ~ref).sum()),
                                 on_native_fail=int((helped & ~native).sum()),
                                 on_both_fail=int((helped & ~native & ~pawr).sum()))
    return out


def analyze(root, side):
    folder = root / side
    meta = json.loads((folder / "source-u.json").read_text(encoding="utf-8"))
    if meta["side"] != side or meta["seed"] not in (2026122253, 2026122263, 2026122283):
        raise ValueError("Unexpected side or run")
    groups = []
    for i, count in enumerate(meta["hold"]):
        v = torch.load(folder / f"effects-{i}.pt", map_location="cpu", weights_only=True)
        if (v["group"] != i or v["side"] != side or count != 450 or len(v["panels"]) != 13
                or list(v["methods"]) != meta["methods"] or (i and v["actions"] != names)):
            raise ValueError("Inconsistent waveform panel")
        names = v["actions"]
        groups.append([torch.stack([p[k] for p in v["panels"][1:]]) for k in (0, 1, 4, 6)])
    output = dict(run=root.name, methods={})
    controls, flags, active, energy = [torch.cat(values, 1) for values in zip(*groups, strict=True)]
    for j, method in enumerate(meta["methods"]):
        results = {}
        for panel, rows in (("archive", slice(6)), ("redraw", slice(6, 12))):
            fixed = controls[rows].flatten(0, 1)
            decisions = dict(zip(names, flags[rows, :, j].flatten(0, 1).unbind(-1), strict=True))
            res = report(energy[rows, :, j].flatten(0, 1), decisions, active[rows].flatten(),
                         fixed[:, 0 if side == "wisig" else 1], fixed[:, 2])
            expected = [g["results"][panel]["methods"][method] for g in meta["panels"]]
            if res["native_gain"]-res["native_loss"] != sum(x["variants"]["full"]["native"]["delta"] for x in expected):
                raise ValueError("Baseline disagreement")
            for name, arm in res["arms"].items():
                delta = sum(x["variants"]["full"]["count"]-x["variants"][name]["count"] for x in expected)
                if arm["helped"]-arm["lost"] != delta:
                    raise ValueError("Withdrawal comparison does not reproduce")
            results[panel] = res
        output["methods"][method] = results
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=("wisig", "lora"))
    ap.add_argument("roots", type=Path, nargs="+")
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps([analyze(root, args.side) for root in args.roots]))
