"""Check nominal decisions against the 2303 parent and partition missed source-U opportunities."""
from pathlib import Path
import argparse
import json

import torch


def switching(base, altered):
    gain, loss = base & ~altered, ~base & altered
    return dict(kept_only_by_original=int(gain.sum()), kept_only_by_alternative=int(loss.sum()),
                signed_change=int(gain.sum()-loss.sum()))


def partition(hit, ref):
    """Use outcomes only to bound attainable changes within the declared menu."""
    current = hit[..., 0, 0]
    varying_sign = hit[..., 0, :4].any(-1)
    varying_dose = hit[..., 0].any(-1)
    free = hit[..., :4].flatten(-2).any(-1)
    any_action = hit.flatten(-2).any(-1)
    missed = ~current & ~ref
    cases = dict(sign_only=int((missed & varying_sign & ~varying_dose).sum()),
                 dose_only=int((missed & ~varying_sign & varying_dose).sum()),
                 either=int((missed & varying_sign & varying_dose).sum()),
                 both_required=int((missed & free & ~varying_sign & ~varying_dose).sum()),
                 other_menu_only=int((missed & ~free & any_action).sum()),
                 still_missed=int((missed & ~any_action).sum()))
    if sum(cases.values()) != int(missed.sum()):
        raise ValueError("Missed opportunity accounting failed")
    return dict(kept=int(current.sum()), could_skip=int((~current & ref).sum()),
                new_over_ref=int((current & ~ref).sum()), misses=cases,
                all_controls_upper=int((ref | any_action).sum()))


def orientation(hits):
    # The identified direction compares a measured action to flipping one or both terms.
    d = hits[..., 0].int()-hits[..., 1].int()
    g = hits[..., 0].int()-hits[..., 2].int()
    pair = hits[..., 0].int()-hits[..., 3].int()
    out = {}
    for k, diff in (("d", d), ("g", g), ("pair", pair)):
        test = []
        for j in range(diff.shape[-1]):
            common = diff[..., 0].ne(0) & diff[..., j].ne(0)
            test.append(dict(right=int((diff[..., j] > 0).sum()), wrong=int((diff[..., j] < 0).sum()),
                             same=int((common & (diff[..., 0] == diff[..., j])).sum()),
                             reversed=int((common & (diff[..., 0] != diff[..., j])).sum())))
        out[k] = test
    return out


def analyze(root, side):
    folder = root/side
    with (folder/"source-u.json").open(encoding="utf8") as f:
        info = json.load(f)
    record = torch.load(folder/"interventions.pt", weights_only=True, map_location="cpu")
    previous = torch.load(root.parent/info["parent"]/side/"effects-0.pt", weights_only=True, map_location="cpu")
    if (info["side"] != side or record["side"] != side or previous["side"] != side
            or record["parent"] != info["parent"] or tuple(record["names"][:6]) != (
                "v14", "invert_d", "invert_g", "invert_pair", "shift_half", "pooled")
            or list(record["doses"]) != [.003, .006, .012, .024] or previous["group"] != 0):
        raise ValueError("Different source or intervention family")
    fixed, hit = record["fixed"], record["hits"]
    if hit.dtype != torch.bool or hit.shape != (13, 450, 4, 12):
        raise ValueError("Missing sign-by-dose observations")
    bases, wave, choice, eligible, support = [torch.stack([v[k] for v in previous["panels"]]) for k in range(5)]
    first = previous["actions"].index("full")
    def action(method, key):
        return wave[..., previous["methods"].index(method), previous["actions"].index(key)]
    checks = dict(native_and_pawr=(fixed[..., :3], bases[..., :3]),
                  reference=(fixed[..., 3], action("section", "reference")),
                  chosen=(record["choice"], choice), enabled=(record["enabled"], eligible),
                  support=(record["active"], support),
                  v14=(hit[..., 0, 0], wave[..., previous["methods"].index("section"), first]),
                  v13=(hit[..., 0, 5], action("pooled", "full")),
                  solo_d=(hit[..., 0, 10], action("section", "refit_g")),
                  solo_g=(hit[..., 0, 11], action("section", "refit_d")))
    differences = {key: int((a != b).sum()) for key, (a, b) in checks.items()}
    if any(differences.values()):
        raise ValueError(f"Previous flags changed: {differences}")
    result = dict(side=side, run=root.name, differences=differences, panels={})
    for key, rows in (("clean", slice(1)), ("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        block = hit[rows]
        summary = info["results"][key]
        if not all(int(block[..., j, 0].sum()) == item["count"] for j, item in enumerate(summary["doses"])):
            raise ValueError("Signed results differ from archived counts")
        outcomes = []
        for j, item in enumerate(summary["doses"]):
            pred = block[..., j, 0]
            rivals = {label: switching(pred, block[..., j, k]) for k, label in enumerate(record["names"])}
            if any(v["signed_change"] != item["controls"][k]["delta"] for k, v in rivals.items()):
                raise ValueError("Matched action differences changed")
            outcomes.append(rivals)
        result["panels"][key] = dict(opportunities=partition(block, fixed[rows][..., 3]),
                                    orientation=orientation(block), paired=outcomes)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("side", choices=("wisig", "lora"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.run, args.side)))
