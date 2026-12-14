"""Generate same-packet comparison rows for the six independently fitted recovery variants."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIES = (
    ("20261214-phase1-pawr-direct-inverse-lora-wisig-s2026122393-r01", "PAWR_DIRECT_INVERSE_AUDIT_20261214.json",
     {"joint": "V31", "separated": "V32", "coupled": "V33"}),
    ("20261214-phase1-pawr-forward-cg-lora-wisig-s2026122403-r01", "PAWR_FORWARD_CG_AUDIT_20261214.json",
     {"one": "V34", "three": "V35", "prior": "V36"}),
)


def paired(row, key, value):
    net = value["net"]
    if net != value["gains"]-value["harms"] or sum(value["repeats"]) != net:
        raise ValueError("Inconsistent paired contrast")
    row[key+"_delta"] = net
    row[key+"_gain"] = value["gains"]
    row[key+"_loss"] = value["harms"]
    row[key+"_lo"], row[key+"_hi"] = value["interval"]
    row[key+"_draws"] = "/".join(map(str, value["repeats"]))


def records():
    previous = {}
    for run, filename, labels in STUDIES:
        research = json.loads((ROOT/"docs"/filename).read_text(encoding="utf8"))
        for side in ("wisig", "lora"):
            audit = research[side]
            path = ROOT/"automation_reports"/"CV-SincNet"/run/f"{side}-source-u.json"
            info = json.loads(path.read_text(encoding="utf8"))
            if (info["side"] != side or audit["side"] != side or audit["run"] != run
                    or info["seed"] != 2026122393 or info["train"] != 1800 or info["hold"] != [450]
                    or info["steps"] != 5200 or info["sync_steps"] != 2600 or any(audit["differences"].values())
                    or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != [33, 34, 35]):
                raise ValueError("Inconsistent experiment")
            for panel in ("prior", "redraw", "pooled"):
                data = audit["panels"][panel]
                controls = {k: data["controls"][k] for k in ("native", "pawr", "v17", "raw")}
                if run == STUDIES[0][0]:
                    previous[side, panel] = controls
                elif audit["paired_with"] != STUDIES[0][0] or previous[side, panel] != controls:
                    raise ValueError("Incorrect physical controls")
                for method, name in labels.items():
                    item = data["methods"][method]
                    clean = info["results"]["clean"]["methods"][method]["count"]
                    row = dict(side=side, version=name, panel=panel, packets=450, observations=data["rows"],
                               active=data["active"], shifted=data["shifted"], clean=clean,
                               count=item["count"], **data["controls"])
                    for k in data["controls"]:
                        if item[k]["net"] != item["count"]-data["controls"][k]:
                            raise ValueError("Changed control count")
                        paired(row, k, item[k])
                    for intervention in ("natural", "matched", "recompute"):
                        for k, effect in zip(("C", "N"), item[intervention], strict=True):
                            paired(row, intervention+"_"+k, effect)
                    for k in ("channel", "noise"):
                        row[k+"_only"] = item[k]["count"]
                    for k in ("new_both", "new_three", "harms_both"):
                        row[k] = item[k]
                    row["native_suburban"], row["native_urban"] = item["sectors"][0]
                    for k in ("rescues", "harms"):
                        values = item["partition"][k]
                        if sum(values) != item["sync"]["gains" if k == "rescues" else "harms"]:
                            raise ValueError("Non-exhaustive branch split")
                        for typ, count in zip(("C", "N", "either", "joint"), values, strict=True):
                            row[k+"_"+typ] = count
                    for k in ("channel", "noise", "complete"):
                        geo = item[k+"_geometry"]
                        for metric in ("reduction", "mean_rms", "improved_and_rescued", "improved_and_harmed"):
                            row[k+"_"+metric] = geo[metric]
                        for metric in ("recoverable_by_scale", "recoverable_by_flip", "outside_direction",
                                       "no_update", "reversed", "too_large", "target_energy", "update_energy"):
                            row[k+"_"+metric] = geo["dose"][metric]
                    for chain, count in item["transition_chain"]["native"]["lost"].items():
                        row["native_loss_"+chain] = count
                    for k, pair in item["cancellation"].items():
                        row[k+"_cancelled"] = pair["cancelled"]
                        row[k+"_cosine"] = pair["cosine"]
                    for k in ("new_three", "lost_both"):
                        for phase in ("prior", "redraw", "both"):
                            row[k+"_"+phase] = item.get("recurrence", {}).get(k, {}).get(phase)
                    if panel == "pooled":
                        parts = [audit["panels"][p]["methods"][method] for p in ("prior", "redraw")]
                        if any(sum(q[k] for q in parts) != item[k] for k in ("count", "new_three", "harms_both")):
                            raise ValueError("Non-additive replay counts")
                    yield row


if __name__ == "__main__":
    rows = list(records())
    if len(set((x["side"], x["version"], x["panel"]) for x in rows)) != 36:
        raise ValueError("Missing methods")
    with (ROOT/"docs"/"PAWR_DIRECT_COMPARISON_20261214.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "paired comparisons")
