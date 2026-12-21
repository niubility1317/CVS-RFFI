"""Frozen P-half intervention. Retain both upstream policies and narrow the two projection MLPs."""
import os
import sys
import time
import numpy as np
import torch
import bindings as b
from fit import load, export, policy
from frozen_guide_run import FrozenStudy
from lcf_prune import Recovery, Temporal, Original, rms
from lcf_prune_run import ROOT as PREVIOUS, benchmark, old, parent, stats, validate_freeze
from panel import PANEL
from predict import decide

ROOT = b.RUNS / "20261221-phase1-lcf1-half-width-wisig-lora-m2-r01"
KEY = "LCP4"


def model(side, source=None):
    n = b.N[side]
    if source is None:
        source = Original("LCF1", n)
    net = Recovery("LCP0", n, source)
    net.field = Temporal(source.editor.field, True)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(side):
    if side == "wisig":
        import rx_run
        rx_run.bind()
    dest = ROOT / side / KEY
    dest.mkdir(parents=True)
    original = parent(side)
    half = model(side, original)
    for key, field in (("LCP0", "base"), ("LCP1", "field")):
        path = PREVIOUS / side / key
        validate_freeze(side, key, b.read(path / "frozen.json"))
        weights = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        for name, value in getattr(half, field).state_dict().items():
            if not torch.equal(weights[field+"."+name], value):
                raise ValueError("Different held intervention state")
    del weights
    export(dest / "final.pt", half)
    net = load(dest / "final.pt", model(side)).cuda()
    original.cuda()
    ref, exact, _ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    source = b.source_parent(side) / "R0" / (b.VIEWS[1]+".npy")
    y = b.tensor(np.load(source, mmap_mode="r", allow_pickle=False)[:36, 0])
    if y.shape != (36, b.N[side]):
        raise ValueError("Wrong source geometry")
    packet = y[:8]
    expect = half.cuda()(packet)
    result = net(packet)
    torch.testing.assert_close(result, expect)
    torch.testing.assert_close(net(packet[:1]), result[:1], atol=.001, rtol=.001)
    decide(ref, exact(result), side)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    cost = benchmark({"LCF1": original, KEY: net}, y, exact, ref, side)
    b.save(dest / "cost.json", dict(gpu=torch.cuda.get_device_name(), measurements=cost,
           quantiles=[50, 95], warmup=4, peak_MiB=torch.cuda.max_memory_allocated() // 2**20))
    b.save(dest / "frozen.json", dict(side=side, arm=KEY, parent=old.RUN, steps=0, hidden=96,
           U_label_reads=0, target_reads=0, f_updated=False, **stats(net),
           file_bytes=(dest / "final.pt").stat().st_size))
    print("FROZEN", side, KEY, flush=True)
    batch = 32 if side == "lora" else 256
    data = {}
    start = time.monotonic()
    for name, view, x, ids in b.observed(side, panel=True):
        records = []
        for i in range(0, len(x), batch):
            y = b.tensor(x[i:i+batch])
            z = net(y)
            raw, restored = (decide(ref, exact(t), side) for t in (y, z))
            delta = (rms(z-y) / rms(y)).flatten()
            records.append(torch.stack((raw, restored, delta), 1).cpu())
        data[name+"__"+view] = np.asarray(torch.cat(records).tolist(), dtype=np.float32)
        if view == "clean":
            data[name+"__ids"] = ids
        print("PREDICT", side, name, view, len(x), round(time.monotonic()-start, 2), flush=True)
    guard.end_reader(ref)
    with (dest / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    b.save(dest / "complete.json", dict(side=side, arm=KEY, views=list(b.VIEWS), panel=PANEL,
           modes=["raw", "restored"], truth_read=False, seconds=time.monotonic()-start))
    print("PREDICTIONS_FROZEN", side, KEY, flush=True)


def score_width(side):
    from score import load as scored, score, validate
    from score_coordinate_seeds import HISTORY
    from score_lcf_prune import compare
    sys.path.insert(0, str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    archive = HISTORY / "official-target.zip" if side == "lora" else None
    groups = b.SPLITS if side == "wisig" else dict.fromkeys(TARGET, 2000)
    folder = ROOT / side / KEY
    raw, ids = validate(folder, side, KEY, groups)
    baseline, orig = validate(b.RUNS / old.RUN / side / "LCF1", side, "LCF1", groups)
    if not np.array_equal(raw[:, :, 0], baseline[:, :, 0]) or any(
            not np.array_equal(ids[g], orig[g]) for g in groups):
        raise ValueError("Mismatched reference observations")
    pred, y, strata = scored(folder, side, KEY, archive)
    score(folder, side, KEY, archive)
    b.save(folder / "paired.json", compare(pred, baseline, y, strata["rx"]))


if __name__ == "__main__":
    policy()
    stage, side = sys.argv[1:]
    if side not in b.SIDES:
        raise ValueError("Unknown data side")
    if stage == "evaluate":
        evaluate(side)
        import subprocess
        subprocess.run([sys.executable, "-Bu", __file__, "score", side], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    elif stage == "score":
        score_width(side)
    else:
        raise ValueError("Unknown stage")
