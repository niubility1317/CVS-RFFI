"""Descriptive intersections of frozen source-U decisions, no fitting or waveform reads."""
import argparse
import json
from pathlib import Path

import torch


def read(root, side):
    data = json.loads((root / side / "source-u.json").read_text(encoding="utf8"))
    stacked = []
    for i, size in enumerate(data["hold"]):
        entry = torch.load(root / side / f"effects-{i}.pt", map_location="cpu", weights_only=True)
        if (entry["side"] != side or entry["group"] != i or list(entry["actions"]) != data["actions"]
                or list(entry["modes"]) != data["modes"] or len(entry["panels"]) != 7):
            raise ValueError("Effects and summary are misaligned")
        control, out = [torch.stack(col) for col in list(zip(*entry["panels"], strict=True))[:2]]
        if control.shape != (7, size, 9) or out.shape != (7, size, 3, 19):
            raise ValueError("Incomplete counterfactual table")
        panel = data["panels"][i]["results"]["disturbed"]
        for j, mode in enumerate(data["modes"]):
            expected = [panel["modes"][mode]["variants"][act]["count"] for act in data["actions"]]
            if out[1:, :, j].sum((0, 1)).tolist() != expected:
                raise ValueError("Dose actions disagree with source results")
        stacked.append((control, out))
    base, act = [torch.cat(col, 1)[1:] for col in zip(*stacked, strict=True)]
    return base, {m: dict(zip(data["actions"], act[:, :, j].unbind(-1), strict=True))
                  for j, m in enumerate(data["modes"])}


def changes(value, reference):
    wins = value & ~reference
    losses = reference & ~value
    # Inputs are ordered suburban, urban for each of three draws.
    w, l = [x.reshape(3, 2, -1).sum(0) for x in (wins, losses)]
    return dict(gain=int(wins.sum()), loss=int(losses.sum()), delta=int(value.sum()-reference.sum()),
                gain_repeats=torch.bincount(w.flatten(), minlength=4).tolist()[1:],
                loss_repeats=torch.bincount(l.flatten(), minlength=4).tolist()[1:],
                opposite=int(((w > 0) & (l > 0)).sum()))


def union(choices, reference, native, pawr):
    # The best single choice per packet and sector is a retrospective bound, never a prediction.
    group = torch.stack(choices)
    any_keep = group.any(0)
    persistent = int(group.reshape(len(group), 3, 2, -1).sum(1).amax(0).sum())
    return dict(common_across_draws=persistent, per_view=int(any_keep.sum()),
                extra_over_full=int((any_keep & ~reference).sum()),
                extra_over_both=int((any_keep & ~native & ~pawr).sum()))


def factorial(v, center, native):
    """Attribute changes with all learned coefficients fixed to the full forward pass."""
    zero = v["base_phase"]
    d, g = v["natural_g"], v["natural_d"]  # Labels identify the removed term.
    full = v["full"]
    code = sum(t.long() << shift for t, shift in zip((zero, d, g, full), (3, 2, 1, 0), strict=True))
    cells = {f"{i:04b}": n for i, n in enumerate(torch.bincount(code.flatten(), minlength=16).tolist())}
    both = int(full.sum() - zero.sum())
    alone_d, alone_g = int(d.sum() - zero.sum()), int(g.sum() - zero.sum())
    interaction = both - alone_d - alone_g
    gains = dict(center=int(center.sum()-native.sum()), dose=int(v["base_alone"].sum()-center.sum()),
                 phase=int(zero.sum()-v["base_alone"].sum()), D=alone_d + interaction/2, G=alone_g + interaction/2)
    if sum(gains.values()) != int(full.sum()-native.sum()):
        raise ValueError("Branch allocation does not sum to the original change")
    return dict(patterns=cells, native_decomposition=gains, interaction=interaction, both=both,
                new_alone=[alone_d, alone_g], unique_success=cells["0001"], unique_damage=cells["1110"])


def describe(v, baselines, side):
    d, g, pawr, guard, previous, center, old, root_d, root_g = baselines.unbind(-1)
    native = d if side == "wisig" else g
    main = v["full"]
    removed_d, removed_g = v["matched_d"], v["matched_g"]
    single_d, single_g = v["endpoint_d"], v["endpoint_g"]
    out = dict(retained=int(main.sum()), original=int(native.sum()), pawr=int(pawr.sum()),
               matched_both_needed=int((main & ~removed_d & ~removed_g).sum()),
               matched_both_hurt=int((~main & removed_d & removed_g).sum()),
               endpoints_both_wrong=int((main & ~single_d & ~single_g).sum()),
               endpoints_both_right_lost=int((~main & single_d & single_g).sum()),
               rescued_over_both=int((main & ~native & ~pawr).sum()),
               lost_to_both=int((~main & native & pawr).sum()),
               changes={k: changes(main, b) for k, b in dict(native=native, pawr=pawr, center=center,
                        old=old, matched_d=removed_d, matched_g=removed_g,
                        equal_old=v["equal_old"], weak=v["weak"], strong=v["strong"]).items()})
    options = [main, v["weak"], v["strong"], v["equal_old"]]
    out["factorial"] = factorial(v, center, native)
    out["dose_only"] = union(options, main, native, pawr)
    out["stop_or_dose"] = union([*options, center], main, native, pawr)
    out["removal"] = union([main, removed_d, removed_g], main, native, pawr)
    out["independent_endpoints"] = union([main, single_d, single_g], main, native, pawr)
    return out


def compare(a, b, side):
    left, x = read(a, side)
    right, y = read(b, side)
    shared = [0, 1, 2, 3, 4, 5, 7, 8]
    if not torch.equal(left[..., shared], right[..., shared]) or list(x) != list(y):
        raise ValueError("Per-observation replay controls differ")
    native, pawr = left[..., 0 if side == "wisig" else 1], left[..., 2]
    mode = "joint"
    fixed = [t[m]["full"] for t in (x, y) for m in x]
    return dict(side=side, groups=left.shape[1]//450, views=int(native.numel()),
                controls_equal=int(left[..., shared].numel()),
                by_run={root.name: {m: describe(v[m], controls, side) for m in v}
                        for root, controls, v in ((a, left, x), (b, right, y))},
                across_operators={m: changes(y[m]["full"], x[m]["full"]) for m in x},
                alternative_estimators={root.name: {m: changes(v[m]["full"], v[mode]["full"])
                                         for m in v if m != mode} for root, v in ((a, x), (b, y))},
                six_full=union(fixed, x[mode]["full"], native, pawr),
                both_joint=union([x[mode]["full"], y[mode]["full"]], x[mode]["full"], native, pawr))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("time_band", type=Path)
    parser.add_argument("phase_envelope", type=Path)
    parser.add_argument("side", choices=("wisig", "lora"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(args.time_band, args.phase_envelope, args.side), ensure_ascii=False))
