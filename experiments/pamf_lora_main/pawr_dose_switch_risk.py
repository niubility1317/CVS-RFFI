"""Read-only separability diagnostics for switching endpoints and withdrawing the base.

The score computer receives only relative IQ movements, applied coefficients and the
learned reference role. Outcome flags are used after ranking, only for paired tabulation.
"""
import argparse
import json
from pathlib import Path

import torch


def evidence(reference, movement, total, saturation, coefficients):
    def select(x, index):
        return x.gather(-1, index[..., None]).squeeze(-1)

    own = select(movement[..., 1:3], reference)
    other = select(movement[..., 1:3], 1-reference)
    return {
        "opposite_energy_share": other / (own + other).clamp_min(1e-12),
        "opposite_rms": other,
        "base_retreat": 1 - coefficients[..., 0],
        "cancellation": 1 - total / movement.sum(-1).clamp_min(1e-12),
        "large_step": total,
        "ceiling": saturation,
    }


def auc(scores, wins, losses):
    pos = scores[wins].contiguous().double()
    neg = scores[losses].contiguous().double().sort().values
    if not pos.numel() or not neg.numel():
        return None
    below = torch.searchsorted(neg, pos, right=False)
    tied_or_below = torch.searchsorted(neg, pos, right=True)
    return float((below + tied_or_below).double().mean() / (2 * len(neg)))


def frequency(mask):
    by_pair = mask.reshape(3, 2, -1).sum(0)
    return torch.bincount(by_pair.flatten(), minlength=4).tolist()[1:]


def compare(scores, mask, main, alternate):
    if ((~mask) & (main != alternate)).any():
        raise ValueError("Actions differ on a bypassed packet")
    wins = alternate & ~main
    losses = main & ~alternate
    wi, lo = [x.reshape(3, 2, -1).sum(0) for x in (wins, losses)]
    result = dict(eligible=int(mask.sum()), base=int(main.sum()), alternate=int(alternate.sum()),
                  gain=int(wins.sum()), harm=int(losses.sum()), gain_frequency=frequency(wins),
                  harm_frequency=frequency(losses), reversals=int(((wi > 0) & (lo > 0)).sum()), ranks={})
    # k is fixed within every historical physical group. Equal scores are split at random in
    # expectation, so an all-tied score reproduces the expected random-selection gain/loss.
    for label, arr in scores.items():
        if not torch.isfinite(arr).all():
            raise ValueError("Nonfinite score")
        row = dict(auc=auc(arr, wins, losses), coverage={})
        for percentage in (1, 5, 10, 20):
            weights = []
            for x, ok in zip(arr.split(450, dim=1), mask.split(450, dim=1), strict=True):
                k = round(int(ok.sum()) * percentage / 100)
                if k == 0:
                    weights.append(torch.zeros_like(x, dtype=torch.double))
                    continue
                threshold = x[ok].topk(k).values[-1]
                greater, tied = ok & (x > threshold), ok & (x == threshold)
                fraction = (k - int(greater.sum())) / int(tied.sum())
                weights.append(greater.double() + tied.double() * fraction)
            selected = torch.cat(weights, 1)
            gain, harm = float(selected[wins].sum()), float(selected[losses].sum())
            row["coverage"][str(percentage)] = dict(n=round(float(selected.sum())), gain=gain,
                                                    harm=harm, delta=gain-harm)
        result["ranks"][label] = row
    return result


def audit(run, side):
    summary = json.loads((run / side / "source-u.json").read_text(encoding="utf8"))
    output = dict(run=run.name, side=side, modes={}, base_removal={})
    groups = []
    for i in range(len(summary["hold"])):
        entry = torch.load(run / side / f"effects-{i}.pt", map_location="cpu", weights_only=True)
        if (entry["side"] != side or entry["group"] != i or list(entry["modes"]) != summary["modes"]
                or list(entry["actions"]) != summary["actions"] or len(entry["panels"]) != 7):
            raise ValueError("Inconsistent effects and summary")
        fields = list(zip(*entry["panels"][1:], strict=True))
        groups.append([torch.stack(fields[k]) for k in (1, 3, 4, 7, 8, 10, 11)])
    out, reference, valid, length, dose, cut, coef = [torch.cat(a, 1) for a in zip(*groups, strict=True)]
    for i, name in enumerate(summary["modes"]):
        scores = evidence(reference, length[:, :, i], dose[:, :, i], cut[:, :, i], coef[:, :, i])
        actions = dict(zip(summary["actions"], out[:, :, i].unbind(-1), strict=True))
        other = torch.where(reference == 0, actions["endpoint_g"], actions["endpoint_d"])
        main = actions["full"]
        if int(main.sum()) != sum(g["results"]["disturbed"]["modes"][name]["variants"]["full"]["count"]
                                  for g in summary["panels"]):
            raise ValueError("Full model differs from the frozen replay")
        output["modes"][name] = compare(scores, valid, main, other)
        # Keep the endpoint and the actual D/G/phase components fixed. The two actions without
        # a branch measure its natural contribution after withdrawing the base at the same time.
        zero = actions["no_base"]
        scored = compare(scores, valid, main, zero)
        scored["natural"] = [int(zero.sum() - actions[k].sum())
                             for k in ("no_base_and_time", "no_base_and_gain")]
        scored["with_base"] = [int(main.sum() - actions[k].sum()) for k in ("natural_d", "natural_g")]
        output["base_removal"][name] = scored
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("side", choices=("wisig", "lora"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.run, args.side)))
