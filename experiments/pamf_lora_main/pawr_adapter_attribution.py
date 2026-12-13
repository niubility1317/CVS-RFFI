"""Reconcile V17 exactly, then cluster all V17/V21 repeats by physical source packet."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


V17 = "20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01"
V21 = "20261213-phase1-pawr-branch-bending-lora-wisig-s2026122333-r02"
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g",
           "refit_d", "refit_g", "endpoint_d", "endpoint_g")


def packet_difference(outcome, control, rng):
    diff = outcome.int()-control.int()
    packet = diff.sum(0)
    if diff.shape[1] != 450:
        raise ValueError("Different physical packet count")
    bins, count = np.unique(np.array(packet.tolist()), return_counts=True)
    dist = rng.multinomial(450, count/450, 20000) @ bins
    return dict(net=int(packet.sum()), interval=np.quantile(dist, [.025, .975], method="nearest").tolist(),
                gains=int((diff > 0).sum()), harms=int((diff < 0).sum()),
                positive_packets=int((packet > 0).sum()), negative_packets=int((packet < 0).sum()),
                repeats=diff.reshape(-1, 2, 450).sum((1, 2)).tolist())


def original(root, side, name):
    bundle = torch.load(root.parent/name/side/"effects-0.pt", map_location="cpu", weights_only=True)
    if bundle["side"] != side or bundle["group"] != 0 or tuple(bundle["actions"][:9]) != ACTIONS:
        raise ValueError("Mismatched trial")
    fixed, waves, idx, eligible, allowed = [torch.stack([x[k] for x in bundle["panels"]]) for k in range(5)]
    old = waves[:, :, list(bundle["methods"]).index("expanded")]
    ctrl = torch.cat((fixed[..., :3], old[..., bundle["actions"].index("reference"), None]), -1)
    fields = [old[..., :9]]
    if name == V21:
        fields.append(waves[:, :, list(bundle["methods"]).index("paired"), :9])
    return ctrl, torch.cat(fields, -1), idx, eligible, allowed


def panel(controls, hits, side, rng):
    native, pawr, ref = controls[..., 0 if side == "wisig" else 1], controls[..., 2], controls[..., 3]
    eligible = dict(native=native, pawr=pawr, reference=ref, v17=hits[..., 0])
    data = dict(rows=ref.numel(), controls={k: int(z.sum()) for k, z in eligible.items()})
    for j, name in enumerate(("v17", "v21")):
        table = hits[..., 9*j:9*(j+1)]
        now = table[..., 0]
        result = {k: packet_difference(now, z, rng) for k, z in eligible.items()}
        result["count"] = int(now.sum())
        for arm, ix in (("d", [1, 3, 5, 8]), ("g", [2, 4, 6, 7])):
            withdrawn = table[..., ix]
            win = now & ~withdrawn.any(-1)
            loss = ~now & withdrawn.all(-1)
            result[arm] = dict(consistent=int(win.sum()), damaged=int(loss.sum()),
                               new_both=int((win & ~native & ~pawr).sum()),
                               consistent_packets=int(win.any(0).sum()),
                               effect=[packet_difference(now, z, rng) for z in withdrawn.unbind(-1)])
        result["new_both"] = int((now & ~native & ~pawr).sum())
        result["hurt_both"] = int((~now & native & pawr).sum())
        data[name] = result
    if hits.shape[-1] == 20:
        new = hits[..., 9]
        data["adapter_d"] = packet_difference(new, hits[..., 19], rng)
        data["adapter_g"] = packet_difference(new, hits[..., 18], rng)
    return data


def analyze(root, side):
    folder = root/side
    meta = json.loads((folder/"source-u.json").read_text(encoding="utf8"))
    item = torch.load(folder/"interventions.pt", map_location="cpu", weights_only=True)
    names = tuple(name+"_"+k for name in ("v17", "v21") for k in ACTIONS)+("bend_d", "bend_g")
    if (item["side"] != side or tuple(item["names"]) != names or item["seed"] != 2026122353
            or item["parent"] != V21 or meta["parent"] != V21 or item["dose"] != .003
            or meta["prior_draws"] != [18, 19, 20] or meta["additional_draws"] != [24, 25, 26]):
        raise ValueError("Different adapter comparison")
    fixed, hit = item["fixed"], item["hits"]
    if hit.dtype != torch.bool or hit.shape != (13, 450, 20):
        raise ValueError("Missing responses")
    before = original(root, side, V17)
    trained = original(root, side, V21)
    mismatch = {}
    for k, old, ix, ncol in (("previous", before, [0, 7, 8, 9, 10, 11, 12], 9), ("clean", trained, [0], 18)):
        current = (fixed, hit[..., :ncol], item["choice"], item["enabled"], item["active"])
        for name, a, b in zip(("baselines", "waveforms", "choice", "enabled", "active"), current, old, strict=True):
            mismatch[k+"_"+name] = int((a[:len(ix)] != b[ix]).sum())
    if any(mismatch.values()):
        raise ValueError(f"Archived comparisons changed: {mismatch}")
    rng = np.random.default_rng(2026122353)
    prior = (fixed[1:7], hit[1:7])
    fresh = (fixed[7:], hit[7:])
    blocks = ((trained[0][1:7], trained[1][1:7]), prior, (trained[0][7:], trained[1][7:]), fresh)
    panels = {label: panel(*block, side, rng) for label, block in zip(("archive", "prior", "training_replay", "fresh"), blocks, strict=True)}
    panels["pooled"] = panel(torch.cat([a for a, _ in blocks]), torch.cat([b[..., :18] for _, b in blocks]), side, rng)
    for key, name in (("prior", "prior"), ("fresh", "redraw")):
        for method in ("v17", "v21"):
            if panels[key][method]["count"] != meta["results"][name]["methods"][method+"_full"]["count"]:
                raise ValueError("Counterfactual totals changed")
    return dict(run=root.name, side=side, differences=mismatch, panels=panels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
