"""Physical-packet audit for local spectral coordinates and later matched sign policies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


V17 = "20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01"
METHODS = ("expanded", "stationary", "tracked", "remote")
AXES = ("expanded", "swapped", "diagonal", "adaptive")
FRAMES = "20261213-phase1-pawr-carrier-frames-lora-wisig-s2026122363-r01"
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "endpoint_d", "endpoint_g",
           "invert_d", "invert_g", "invert_both", "four_full", "four_d", "four_g", "four_both")
DOSES = {"nominal": (0, 7, 8, 9), "large": (10, 11, 12, 13)}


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


def verify(record, old):
    base, wave, route, enabled, active = [torch.stack([item[i] for item in old["panels"]]) for i in range(5)]
    select = [0, 7, 8, 9, 10, 11, 12]
    v17 = wave[select, :, list(old["methods"]).index("expanded")]
    actions = [list(old["actions"]).index(k) for k in ACTIONS[:7]]
    checks = {"controls": (record["fixed"][:7, :, :3], base[select, :, :3]),
              "reference": (record["fixed"][:7, :, 3], v17[..., list(old["actions"]).index("reference")]),
              "v17_actions": (record["hits"][:7, :, 0, :7], v17[..., actions]),
              "route": (record["choice"][:7], route[select]),
              "enabled": (record["enabled"][:7], enabled[select]),
              "active": (record["active"][:7], active[select])}
    diff = {k: int((first != second).sum()) for k, (first, second) in checks.items()}
    if any(diff.values()):
        raise ValueError(f"V17 replay mismatch: {diff}")
    return diff


def rescued(control, candidates, native, pawr):
    changed = candidates & ~control
    missed = control & ~candidates
    novel = changed & ~native & ~pawr
    return dict(upper=int(candidates.sum()), added=int(changed.sum()), missed=int(missed.sum()),
                delta=int(changed.sum()-missed.sum()), new_both=int(novel.sum()),
                unique_packets=int(novel.any(0).sum()), both_harmed=int((missed & native & pawr).sum()),
                added_by_draw=changed.reshape(-1, 2, 450).sum((1, 2)).tolist(),
                missed_by_draw=missed.reshape(-1, 2, 450).sum((1, 2)).tolist())


def partition(hit, ref, native, pawr):
    full, only_d, only_g = hit[..., 0], hit[..., 2], hit[..., 1]
    data = dict(new_both=int((full & ~native & ~pawr).sum()), hurt_both=int((~full & native & pawr).sum()))
    for key, subset in (("rescues", full & ~ref), ("damage", ~full & ref)):
        cells = [subset & ((only_d != ref) == x) & ((only_g != ref) == y)
                 for x, y in ((1, 0), (0, 1), (1, 1), (0, 0))]
        data[key] = [int(t.sum()) for t in cells]
        if sum(data[key]) != int(subset.sum()):
            raise ValueError("Error attribution is not exhaustive")
    for arm, idx in (("D", [1, 3, 6]), ("G", [2, 4, 5])):
        alternatives = hit[..., idx]
        kept = full & ~alternatives.any(-1)
        data[arm] = dict(consistent=int(kept.sum()), unique_packets=int(kept.any(0).sum()),
                         novel=int((kept & ~native & ~pawr).sum()),
                         harms=int((~full & alternatives.all(-1)).sum()))
    return data


def panel(hit, fixed, active, weight, side, rng, methods=METHODS):
    native = fixed[..., 0 if side == "wisig" else 1]
    pawr, ref = fixed[..., 2], fixed[..., 3]
    v17 = hit[..., 0, 0]
    controls = dict(native=native, pawr=pawr, reference=ref, v17=v17)
    result = dict(controls={k: int(v.sum()) for k, v in controls.items()}, rows=ref.numel(),
                  active=int(active.sum()), methods={}, menus={})
    for j, name in enumerate(methods):
        values = hit[..., j, :]
        full = values[..., 0]
        x = dict(count=int(full.sum()), credit=partition(values, ref, native, pawr))
        for k, z in controls.items():
            x[k] = packet_difference(full, z, rng)
        for k, cols in (("natural", (1, 2)), ("matched", (3, 4)), ("whole", (6, 5))):
            x[k] = [packet_difference(full, values[..., idx], rng) for idx in cols]
        if j:
            x["previous"] = packet_difference(full, hit[..., j-1, 0], rng)
        for k, cols in DOSES.items():
            menu = values[..., list(cols)]
            parent = hit[..., 0, list(cols)].any(-1)
            x[k] = rescued(parent, menu.any(-1), native, pawr)
            x[k]["sign_counts"] = menu.sum((0, 1)).tolist()
            x[k]["reversal"] = packet_difference(menu[..., 0], menu[..., 3], rng)
        result["methods"][name] = x
    for k, cols in DOSES.items():
        menus = hit[..., list(cols)].any(-1)
        y = rescued(menus[..., 0], menus[..., 1:].any(-1), native, pawr)
        y["all_upper"] = int(menus.any(-1).sum())
        y["only_one"] = [int((menus[..., j] & (menus.int().sum(-1) == 1)).sum()) for j in range(4)]
        result["menus"][k] = y
    result["context"] = []
    cuts = ((0., .01), (.01, .10), (.10, .50), (.50, 1.01)) if methods == METHODS else (
        (0., 15.), (15., 30.), (30., 60.), (60., 75.), (75., 90.01))
    for lo, hi in cuts:
        mask = active & (weight >= lo) & (weight < hi)
        a, b = hit[..., 2, 0], hit[..., 3, 0]
        result["context"].append(dict(low=lo, high=hi, count=int(mask.sum()),
                                     gained=int((mask & b & ~a).sum()), hurt=int((mask & ~b & a).sum())))
    if sum(x["count"] for x in result["context"]) != result["active"]:
        raise ValueError("Missing remote support")
    return result


def analyze(root, side):
    source = root/side
    rec = torch.load(source/"interventions.pt", map_location="cpu", weights_only=True)
    info = json.loads((source/"source-u.json").read_text(encoding="utf8"))
    old = torch.load(root.parent/V17/side/"effects-0.pt", map_location="cpu", weights_only=True)
    methods = tuple(rec["names"])
    if (rec["seed"] != 2026122363 or rec["parent"] != V17 or old["group"] != 0
            or old["side"] != side or info["side"] != side or rec["side"] != side
            or rec["hits"].shape != (13, 450, 4, 14) or rec["hits"].dtype != torch.bool
            or methods not in (METHODS, AXES) or tuple(rec["actions"]) != ACTIONS
            or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != [27, 28, 29]):
        raise ValueError("Wrong packet or treatment contract")
    out = dict(run=root.name, side=side, differences=verify(rec, old), panels={})
    if methods == AXES:
        previous = torch.load(root.parent/FRAMES/side/"interventions.pt", map_location="cpu", weights_only=True)
        if (previous["side"] != side or tuple(previous["names"]) != METHODS or tuple(previous["actions"]) != ACTIONS
                or not torch.equal(previous["hits"][:, :, 0], rec["hits"][:, :, 0])
                or any(not torch.equal(previous[k], rec[k]) for k in ("fixed", "choice", "enabled", "active"))):
            raise ValueError("Different controls or V17 intervention histories")
        out["matched"] = FRAMES
        context = rec["angle"]
    else:
        context = rec["attention"][..., 0]
    rng = np.random.default_rng(rec["seed"])
    for name, rows in (("prior", slice(1, 7)), ("redraw", slice(7, 13)), ("pooled", slice(1, 13))):
        x = panel(rec["hits"][rows], rec["fixed"][rows], rec["active"][rows],
                  context[rows], side, rng, methods)
        if methods == AXES:
            baseline = previous["hits"][rows, :, 2, 0]
            ref = rec["fixed"][rows, :, 3]
            for j, kind in enumerate(methods):
                full = rec["hits"][rows, :, j, 0]
                cmp = packet_difference(full, baseline, rng)
                cmp.update(repaired=int((full & ~baseline & ref).sum()),
                           new_rescue=int((full & ~baseline & ~ref).sum()),
                           new_harm=int((~full & baseline & ref).sum()),
                           lost_rescue=int((~full & baseline & ~ref).sum()))
                x["methods"][kind]["v26"] = cmp
            x["union"] = {}
            for dose, columns in DOSES.items():
                all_methods = torch.cat((previous["hits"][rows], rec["hits"][rows, :, 1:]), 2)
                support = all_methods[..., list(columns)].any(-1)
                initial = support[..., :4].any(-1)
                others = support[..., 4:].any(-1)
                first = all_methods[..., 0].any(-1)
                x["union"][dose] = dict(initial=int(initial.sum()), combined=int((initial | others).sum()),
                                         extra=int((others & ~initial).sum()), original_signs=int(first.sum()))
        out["panels"][name] = x
        if name == "pooled":
            continue
        saved = info["results"][name]
        if x["controls"] != saved["controls"] or x["active"] != saved["active"]:
            raise ValueError("Changed comparison controls")
        for key, m in x["methods"].items():
            recorded = saved["methods"][key]
            if recorded["count"] != m["count"]:
                raise ValueError("Different full retention")
            for dose in DOSES:
                if any(m[dose][k] != v for k, v in recorded[dose].items()):
                    raise ValueError("Different signed intervention")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
