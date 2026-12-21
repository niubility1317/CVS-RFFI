"""CPU truth-side only. Require complete, ordered seven-view predictions before scoring."""
import sys
import numpy as np
import bindings as b
from panel import LCF_PRUNE_ARMS as ARMS
from score import load, score, validate
from score_coordinate_seeds import HISTORY
from lcf_prune_run import ROOT, old


def compare(candidate, baseline, truth, rx):
    hit = candidate[:, :, 1] == truth
    before = baseline[:, :, 1] == truth
    output = {}
    receivers = np.unique(rx)
    draws = np.random.default_rng(20261221).integers(len(receivers), size=(20000, len(receivers)))
    for j, name in enumerate((*b.VIEWS, "six")):
        mask = slice(1, None) if name == "six" else slice(j, j+1)
        gain = hit[mask] & ~before[mask]
        harm = before[mask] & ~hit[mask]
        changed = candidate[mask, :, 1] != baseline[mask, :, 1]
        net = gain.astype(int) - harm
        sums = np.asarray([net[:, rx == r].sum() for r in receivers])
        sizes = np.asarray([net[:, rx == r].size for r in receivers])
        boot = 100 * sums[draws].sum(1) / sizes[draws].sum(1)
        output[name] = dict(fix=int(gain.sum()), harm=int(harm.sum()), net=int(net.sum()),
                            changed=int(changed.sum()), pp=float(100 * net.mean()),
                            ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                            rx=dict(zip(receivers.tolist(), sums.tolist())),
                            tx=[int(net[:, truth == k].sum()) for k in np.unique(truth)])
    return output


def main(side):
    if side not in b.SIDES:
        raise ValueError(side)
    sys.path.insert(0, str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    archive = HISTORY / "official-target.zip" if side == "lora" else None
    groups = b.SPLITS if side == "wisig" else dict.fromkeys(TARGET, 2000)
    folder = ROOT / side
    arrays = {k: validate(folder / k, side, k, groups) for k in ARMS}
    arrays["LCF1"] = validate(b.RUNS / old.RUN / side / "LCF1", side, "LCF1", groups)
    ref, ids = arrays["LCF1"]
    for data, current in arrays.values():
        if not np.array_equal(data[:, :, 0], ref[:, :, 0]) or any(
                not np.array_equal(current[g], ids[g]) for g in groups):
            raise ValueError("Different input predictions or physical IDs")
    _, truth, strata = load(folder / ARMS[0], side, ARMS[0], archive)
    paired = {}
    for i, key in enumerate(ARMS):
        score(folder / key, side, key, archive)
        paired[key] = {base: compare(arrays[key][0], arrays[base][0], truth, strata["rx"])
                       for base in ("LCF1", *ARMS[:i])}
    b.save(folder / "paired.json", paired)


if __name__ == "__main__":
    main(sys.argv[1])
