"""Independent CPU evaluation after all registered outputs on this side are frozen."""
import sys
import numpy as np
import bindings as b
from score import load, score, validate
from score_lcf_prune import compare
from score_coordinate_seeds import HISTORY
from pdv_distill_run import ARMS, BASE, ROOT, p, old

WIDTH = "20261221-phase1-lcf1-half-width-wisig-lora-m2-r01"


def main(side):
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    sys.path.insert(0, str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side == "wisig" else dict.fromkeys(TARGET, 2000)
    archive = HISTORY / "official-target.zip" if side == "lora" else None
    folder = ROOT / side
    arrays = {k: validate(folder / k, side, k, groups) for k in ARMS}
    for k, name in (("PDV4", p.RUN), ("LCF1", old.RUN), ("LCP4", WIDTH)):
        arrays[k] = validate(b.RUNS / name / side / k, side, k, groups)
    reference, ids = arrays["PDV4"]
    for data, current in arrays.values():
        if not np.array_equal(data[:, :, 0], reference[:, :, 0]) or any(
                not np.array_equal(current[g], ids[g]) for g in groups):
            raise ValueError("Different blind row or physical packet order")
    _, truth, strata = load(folder / BASE[0], side, BASE[0], archive)
    pairs = {}
    for i, key in enumerate(ARMS):
        score(folder / key, side, key, archive)
        controls = ["PDV4"] if key in BASE else ["LCF1", "LCP4"]
        controls += [k for k in ARMS[:i] if (k in BASE) == (key in BASE)]
        if key not in BASE:
            from pdv_distill import config
            controls.append(BASE[config(key)[0]])
        pairs[key] = {k: compare(arrays[key][0], arrays[k][0], truth, strata["rx"]) for k in controls}
    b.save(folder / "paired.json", pairs)
    print("INDEPENDENT_COMPLETE", side, len(ARMS), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
