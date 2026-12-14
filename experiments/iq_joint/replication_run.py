"""Replicate the full S3 to C1/C2/C3 optimization, always within a single source."""
import sys
from types import SimpleNamespace
import bindings as b
import measure_run
import refine_run
from dual import Dual, STEPS
from fit import load, policy
from measurement import NativeMeasurement
from repeat_fusion import repeat_loss
from replication import RUN, SEEDS, FAMILY, base_row


def origin(side, row):
    src = b.source_parent(side)
    base = base_row(row)
    folder = b.RUNS / RUN / side / base
    m = b.read(folder / "frozen.json")
    measure_run.validate_source(side, base, m, seed=SEEDS[row[:2]][0])
    if (m["teacher"] is not True or m["reader_seed"] !=
            {"wisig": 2026092701, "lora": 2026092702}[side] or m["parent"] is not None):
        raise ValueError("A matching source-only replica parent is required")
    return src, folder


def recipe(row):
    return SimpleNamespace(SEED=SEEDS[row[:2]][1], STEPS=STEPS, exposures=1,
                           model=lambda key: Dual(FAMILY[key]), loss=repeat_loss,
                           parent=lambda side: origin(side, row))


def run(action, side, row):
    if side not in b.SIDES or row not in FAMILY:
        raise ValueError((side, row))
    out = b.RUNS / RUN / side / row
    if action == "score" and side == "wisig":
        from score import score
        score(out, side, row)
    elif action == "train":
        if FAMILY[row] == "S3":
            measure_run.train(side, "S3", out, seed=SEEDS[row[:2]][0], stage=row)
        else:
            refine_run.train(side, row, out, recipe(row))
    elif action == "predict":
        if FAMILY[row] == "S3":
            origin(side, row)
            net = load(out / "final.pt", NativeMeasurement("S3")).cuda().eval().requires_grad_(False)
            measure_run.predict_native(side, row, out, net)
        else:
            refine_run.predict(side, row, out, recipe(row))
    else:
        raise ValueError(action)


if __name__ == "__main__":
    policy()
    if sys.argv[1] == "smoke":
        measure_run.smoke(sys.argv[2])
    else:
        run(*sys.argv[1:])
