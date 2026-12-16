"""Held-source field errors within each scene, with no reader or target labels."""
import csv
from pathlib import Path
import sys

import torch

from probe_physical_rank import (
    CENTERED_ARMS, CHECKED, FIELDS, b, held, model, physical_targets, policy,
)


def score_field(pred, truth):
    """Compare squared errors with global, per-scene and within-packet variation."""
    residual = pred - truth
    local = residual - residual.mean(-1, keepdim=True)

    def skill(err, reference):
        denom = reference.square().sum()
        return float(1 - err.square().sum() / denom) if denom > 1e-10 else ""

    return [
        float(residual.abs().mean()),
        skill(residual, truth - truth.mean()),
        skill(residual, truth - truth.mean((1, 2), keepdim=True)),
        skill(local, truth - truth.mean(-1, keepdim=True)),
    ]


@torch.inference_mode()
def profile(artifacts, baseline, keys):
    # 50 held packets repeated in the same order across all six source scenes.
    with (artifacts / "field-profile.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["side", "arm", "scope", "field", "mae_transformed",
                         "r2", "skill_vs_scene_mean", "within_packet_centered_r2"])
        for side in b.SIDES:
            y, trace = held(baseline, side)
            for key in keys:
                if key == "LR1":  # These channels were not trained in physical units.
                    continue
                net = model(artifacts, side, key)
                n = net.path.fields
                truth = physical_targets(trace, n).double().reshape(6, 50, -1, n)
                pred = torch.cat([
                    net.compute(batch.cuda(), "", False)[3][0].cpu() for batch in y.split(10)
                ]).double().reshape_as(truth)
                if not torch.isfinite(pred).all():
                    raise ValueError(f"Non-finite source estimates: {side} {key}")
                for j, field in enumerate(FIELDS[:n]):
                    for i, scope in enumerate(("six", *b.VIEWS[1:])):
                        index = slice(i - 1, i) if i else slice(None)
                        values = score_field(pred[index, ..., j], truth[index, ..., j])
                        writer.writerow([side, key, scope, field, *values])
                f.flush()
                print(side, key, "profiled", flush=True)


if __name__ == "__main__":
    policy()
    study, artifacts, baseline = sys.argv[1:]
    profile(Path(artifacts), Path(baseline),
            {"centered": CENTERED_ARMS, "physical_rank": CHECKED}[study])
