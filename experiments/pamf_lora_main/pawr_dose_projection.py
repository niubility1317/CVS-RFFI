"""Analyze fitted IQ projections on opposite folds in the native PAWR training environment.

Only the first-stage scalar predictions are out of fold. The frozen IQ operators have seen
the full waveform set. No held replay, clean teacher, class labels, or fitting are used.
"""
import argparse
import json
from pathlib import Path

import torch


def residual_direction(gram, targets, i, others):
    """Squared norm of the novel direction and its signed projection onto the IQ residual."""
    # Equilibrate columns before computing the pseudo-inverse of the other directions.
    strength = gram.diagonal(dim1=-2, dim2=-1)[..., others].clamp_min(1e-16).sqrt()
    cross = gram[..., i, others] / strength
    corr = gram[..., others, :][..., others] / strength[..., None] / strength.unsqueeze(-2)
    coeff = (torch.linalg.pinv(corr, hermitian=True, rtol=1e-6) @ cross[..., None])[..., 0]
    sq = gram[..., i, i] - (cross * coeff).sum(-1)
    projection = targets[..., i] - (targets[..., others] * coeff / strength).sum(-1)
    return sq.clamp_min(0.), projection


def summarize(gram, y, mean, beta, weight, i):
    power = gram[..., i, i]
    step = beta[..., i]
    out = {}
    for key, others in (("raw", []), ("minus_base", [0]), ("unique", [j for j in range(4) if j != i])):
        sq, label = (residual_direction(gram, y, i, others) if others else (power, y[..., i]))
        valid = (sq > 1e-9) & (weight > 0)
        w = weight * valid
        value = step * label
        positive = (value > 0) & valid
        negative = (value < 0) & valid
        out[key] = dict(
            weighted_energy_fraction=float((w * step.square() * sq).sum() /
                                           (weight * step.square() * power).sum().clamp_min(1e-15)),
            positive=int(positive.sum()), negative=int(negative.sum()),
            weighted_sign_alignment=float((w * value).sum() / (w * value.abs()).sum().clamp_min(1e-15)),
        )
    error = mean[..., i] - y[..., i]
    out["relative_projection_fit"] = float(1. - (weight * error.square()).sum() /
                                           (weight * y[..., i].square()).sum().clamp_min(1e-15))
    return out


@torch.no_grad()
def analyze(run, side):
    from experiments.pamf_lora_main import pawr_split_dose_equations as d

    head = torch.load(run / side / "dose.pt", map_location="cpu", weights_only=True)
    fit = torch.load(run / side / "fit-terms.pt", map_location="cpu", weights_only=True)
    # The first release saved these two files before a second operator family existed.
    if (run.name == "20261212-phase1-pawr-dose-equations-lora-wisig-s2026122223-r01"
            and (run / "CODE_COMMIT").read_text().strip() == "27fae2a7dfcde9522956a3cef81823cf03e8c4e9"):
        if "control" in head or "control" in fit:
            raise ValueError("Unexpected profile metadata in the original time-band release")
        control = "fixed2203"
    else:
        control = head["control"]
        if control != fit["control"]:
            raise ValueError("Basis and dose model do not match")
    if (head["side"] != side or fit["side"] != side or head["seed"] != d.SEED or fit["seed"] != d.SEED
            or head["parent"] != d.PARENT
            or head["train"] != 1800 or fit["ids"].unique().numel() != 1800 or head["steps"] != d.STEPS):
        raise ValueError("Wrong dose projection source")
    x, gram, target, weight = fit["values"]
    if len(x) != 9000 or x.shape[1] != 2 or head["width"] != x.shape[-1]:
        raise ValueError("Incomplete paired inputs")
    n = head["train"]
    folds = d.c.fold_indices(n)
    # Only perturbed draws are used. Each physical packet belongs to the same fold for both anchors.
    x, gram, target, weight = [v[n:] for v in (x, gram, target, weight)]
    loc = torch.full_like(target, float("nan"))
    scale = torch.full_like(target, float("nan"))
    for arm, states in enumerate(head["models"]):
        for f in range(2):
            net = d.c.Estimator(x.shape[-1], 1)
            net.load_state_dict(states[f], strict=True)
            net.eval()
            ids = (folds[1-f][None] + torch.arange(4)[:, None]*n).flatten()
            for packet in ids.split(128):
                mu, sd = net(x[packet, :, :, arm].flatten(0, 1))
                loc[packet, :, :, arm] = mu.squeeze(-1).unflatten(0, (-1, 2))
                scale[packet, :, :, arm] = sd.squeeze(-1).unflatten(0, (-1, 2))
    if not torch.isfinite(loc).all() or not torch.isfinite(scale).all():
        raise ValueError("Incomplete out-of-fold estimates")
    delta = d.solve(loc, scale, gram)
    delta[..., 0] += 1.
    bound = 1. + torch.tanh(.8 * (loc.abs() / (scale + .015)).mean(-1))
    length = (delta * (gram @ delta[..., None])[..., 0]).sum(-1).clamp_min(0).sqrt()
    dose = delta * (bound/length.clamp_min(1e-9)).clamp_max(1.)[..., None]
    report = dict(run=run.name, side=side, control=control, physical=n, folds=list(map(len, folds)),
                  disturbed=len(x), windows=x.shape[2], anchors={})
    for k, anchor in enumerate(("D", "G")):
        args = [v[:, k].double() for v in (gram, target, loc, dose, weight)]
        report["anchors"][anchor] = {label: summarize(*args, i) for i, label in enumerate(("D", "G"), 1)}
    return report


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("run", type=Path)
    args.add_argument("side", choices=("wisig", "lora"))
    opt = args.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(opt.run, opt.side)))
