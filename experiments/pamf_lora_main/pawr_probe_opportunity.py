"""Post hoc bounds from already fixed source-decision predictions in the 2273 pilot.

No model is fitted here. Only nominal-dose interventions enter the bounds. A
counterfactual using the first realization's outcomes is diagnostic only.
"""
import argparse
import json
from pathlib import Path

import torch


def opportunities(chosen, alternative):
    """Disjoint gains over the selected reference, conditioned on its failure."""
    ref, other = chosen[:, 0], alternative[:, 0]
    signs = chosen[:, 1:].any(1)
    any_view = torch.stack((chosen, alternative), dim=1)
    either_ref = ref | other
    either_d = any_view[:, :, 1:3].flatten(1).any(1)
    either_g = any_view[:, :, 3:5].flatten(1).any(1)
    pair = any_view[:, :, 5:9].flatten(1).any(1)
    best = either_ref | either_d | either_g | pair
    parts = dict(same_sign_only=int((~ref & ~other & signs).sum()),
                 switch_only=int((~ref & other & ~signs).sum()),
                 either=int((~ref & other & signs).sum()),
                 switch_and_sign=int((~ref & ~other & ~signs & best).sum()))
    residual = dict(d_alone_only=int((~either_ref & either_d & ~either_g).sum()),
                    g_alone_only=int((~either_ref & ~either_d & either_g).sum()),
                    either_single=int((~either_ref & either_d & either_g).sum()),
                    pair_required=int((~either_ref & ~either_d & ~either_g & pair).sum()))
    if sum(parts.values()) != int(best.sum()-ref.sum()) or sum(residual.values()) != int(best.sum()-either_ref.sum()):
        raise ValueError("Inconsistent opportunity counts")
    return dict(n=len(ref), selected=int(ref.sum()), same_signed=int((ref | signs).sum()),
                either_reference=int(either_ref.sum()), either_signed=int(best.sum()),
                swap_gains=int((~ref & other).sum()), swap_costs=int((ref & ~other).sum()),
                gains=parts, both_missed=residual, unrecovered=int((~best).sum()))


def replay(hits, roles):
    """If the other reference rescued a first-view error, test the same pair on the redraw."""
    i = torch.arange(len(roles))
    first = hits[0, i, roles, 0]
    other = hits[0, i, 1-roles, 0]
    keep = hits[1, i, roles, 0]
    swap = hits[1, i, 1-roles, 0]
    gain = ~first & other
    n = int(gain.sum())
    return dict(initial=n, repeat_gain=int((gain & ~keep & swap).sum()),
                repeat_cost=int((gain & keep & ~swap).sum()),
                both_keep=int((gain & keep & swap).sum()), both_fail=int((gain & ~keep & ~swap).sum()))


def analyze(root, side):
    folder = root / side
    meta = json.loads((folder / "source-u.json").read_text(encoding="utf-8"))
    row = torch.load(folder / "oof.pt", map_location="cpu", weights_only=True)
    role, flags, folds = row["role"], row["hit"], row["folds"]
    nominal = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    if (row["side"] != side or meta["side"] != side or row["seed"] != meta["seed"]
            or tuple(row["probes"][:9]) != nominal or tuple(flags.shape) != (3840, 2, 25)
            or flags.dtype != torch.bool or not torch.equal(folds[:960].repeat(4), folds)
            or not torch.all((role == 0) | (role == 1))):
        raise ValueError("Incompatible folds, anchors or nominal actions")
    hits = flags[:, :, :9]
    idx = torch.arange(len(hits))
    same, other = hits[idx, role], hits[idx, 1-role]
    out = opportunities(same, other)
    report = meta["report"]
    if out["selected"] != report["counts"]["reference"] or out["same_signed"] != report["oracle"]["single_or_pair"]:
        raise ValueError("Does not reproduce fixed reference and nominal oracle")
    out["baselines"] = report["counts"]
    out["by_draw"] = [opportunities(a, b) for a, b in zip(same.chunk(2), other.chunk(2), strict=True)]
    out["first_to_second"] = replay(hits.reshape(2, 1920, 2, 9), role[:1920])
    out["side"] = side
    out["run"] = root.name
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
