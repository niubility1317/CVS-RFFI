"""Source-only REC inputs, separate from model fitting and all target observations."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import pagr_teacher_precompute as pc

PROJECT = Path.cwd().parents[1]
BANK = "20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02"
RUN = "20261228-phase1-pagr-replay-control-wisig-lora-m6-r01"
TAIL = PROJECT / "releases/20261228-phase1-wisig-crop24-cde-m3-r01-release"
OUT = PROJECT / "runs" / RUN
SEED = 2026122809
WORKERS = 48


def independent(plan, side, visit):
    """Replace shared channels and their descendants only. Retain all marginal scenes and noise."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(side == "lora"), 0, visit, 7]))
    for name in ("channel", "session"):
        a = plan[name]
        a[..., 0] = rng.integers(0, 2**63, size=a.shape[:-1], dtype=np.uint64)
        mask = (plan["parent"] == 0) & ((plan["extra"] == 0) if name == "session" else True)
        a[..., 2][mask] = a[..., 0][mask]
        pc.require(len(np.unique(a[..., 0])) == a[..., 0].size, "independent stream collision")
    return plan


def replace(job):
    visit, start = job
    src = ORIGINAL / f"v{visit}/b{start:04d}"
    dst = pc.BANK / f"v{visit}/b{start:04d}"
    dst.mkdir()
    plan = pc.PLANS[visit]
    arrays = [np.load(src/(key+".npy"), allow_pickle=False)
              for key in ("received", "pre_agc_signal", "physics")]
    count = 0
    for j, g, a in np.ndindex(arrays[0].shape[:3]):
        ix = start+j, g, a
        x = pc.normalize_input(pc.CLEAN[plan["ids"][ix]].astype(np.complex128))[0]
        for v in ((0, 2) if plan["parent"][ix] == 0 else (0,)):
            k = (*ix, v)
            vals = pc.render(pc.SIDE, pc.CFG[plan["scene"][k]], x,
                             *(plan[key][k] for key in ("channel", "session", "noise")))
            for array, value in zip(arrays, vals):
                array[j, g, a, v] = value
            count += 1
    for key, values in zip(("received", "pre_agc_signal", "physics"), arrays):
        pc.require(np.isfinite(values).all(), key)
        with (dst/(key+".npy")).open("xb") as f:
            np.save(f, values, allow_pickle=False)
    return count


def control(side):
    global ORIGINAL
    start = time.monotonic()
    ORIGINAL = PROJECT / "runs" / BANK / side
    dest = OUT / "independent" / side
    dest.mkdir()
    cfg = json.loads((ORIGINAL/"config.json").read_text())
    done = json.loads((ORIGINAL/"complete.json").read_text())
    pc.require(cfg["cycle"] == 0 and cfg["additional_shift"] == 0 and cfg["seed"] == SEED
               and all(done[k] == v for k, v in cfg.items()), "bad replay bank")
    for name in ("clean.npy", "source.npz"):
        (dest/name).symlink_to(ORIGINAL/name)
    tasks = []
    for i in range(6):
        sub = dest/f"v{i}"
        sub.mkdir()
        with np.load(ORIGINAL/sub.name/"plan.npz", allow_pickle=False) as src:
            plan = independent(dict(src), side, i)
        np.savez(sub/"plan.npz", **plan)
        tasks.extend((i, s) for s in range(0, len(plan["ids"]), pc.SHARD))
    cfg.update(design="independent", reference=BANK)
    pc.dump(dest/"config.json", cfg)
    pc.init_bank(dest, side, TAIL)
    count = 0
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for n, size in enumerate(pool.imap_unordered(replace, tasks), 1):
            count += size
            if n == 1 or n % 50 == 0:
                print("CONTROL", side, n, len(tasks), count, round(time.monotonic()-start, 1), flush=True)
    pc.require(len(tasks) == done["shards"] and count >= cfg["observations"]//3, "incomplete")
    pc.dump(dest/"complete.json", dict(cfg, batches=done["batches"], shards=len(tasks),
                                      rendered=count, seconds=time.monotonic()-start))


def validation_row(i):
    x = pc.normalize_input(VALID[i].astype(np.complex128))[0]
    return [pc.render(VSIDE, cfg, x, *KEYS[i, j])[0] for j, cfg in enumerate(VCFG)]


def validation(side):
    global VALID, VSIDE, VCFG, KEYS
    start = time.monotonic()
    src, _, _, classes, width = pc.SOURCES[side]
    root = PROJECT/src
    dest = OUT/"validation"/side
    dest.mkdir()
    VSIDE, VCFG = side, pc.configs(side)
    if side == "wisig":
        sys.path.insert(0, str(TAIL))
        import tail
    with np.load(root/"V_metadata.npz", allow_pickle=False) as file:
        meta = dict(file)
    tx, rx, day = (meta[k] for k in ("y", "rx_i", "day_i"))
    ids = meta["ids"].tolist()
    cfg = json.loads((root/("source_contract.json" if side == "wisig" else "contract.json")).read_text())
    pc.require(ids == cfg["role_ids"]["V"] and len(set(ids)) == len(ids), "V contract mismatch")
    rng = np.random.default_rng([SEED, int(side == "lora"), 100])
    rows = np.concatenate([rng.choice(np.flatnonzero((tx == t) & (rx == r) & (day == d)), 12, replace=False)
                           for t in range(classes) for r in np.unique(rx) for d in np.unique(day)])
    path = root/("V_x.npy" if side == "wisig" else "V_packets.npy")
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    if side == "wisig":
        with np.load(path.resolve().parent/"V_index.npz", allow_pickle=False) as idx:
            lookup = {k:j for j, k in enumerate(idx["ids"].tolist())}
        pc.require(set(ids) == set(lookup), "missing V storage IDs")
        x = raw[[lookup[ids[i]] for i in rows]]
        VALID = x[:, 0]+1j*x[:, 1]
    else:
        pc.require(not path.is_symlink() and raw.shape == (12000, width), "LoRa V storage")
        VALID = raw[rows]
    KEYS = rng.integers(0, 2**63, (len(rows), 6, 3), dtype=np.uint64)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        received = np.asarray(list(pool.imap(validation_row, range(len(rows)))), dtype=np.complex64)
    pc.require(received.shape == (len(rows), 6, width) and np.isfinite(received).all(), "bad V")
    np.savez(dest/"panel.npz", clean=VALID, y=received, tx=tx[rows], rx=rx[rows], day=day[rows], rows=rows)
    pc.dump(dest/"complete.json", dict(side=side, role="V", n=len(rows), seed=SEED, stream=100,
                                      crop=[24, 24+width], additional_shift=0, seconds=time.monotonic()-start))
    print("VALIDATION", side, len(rows), flush=True)


def main():
    OUT.mkdir()
    for name in ("validation", "independent", "cycle1"):
        (OUT/name).mkdir()
    for side in pc.SOURCES:
        validation(side)
    for side in pc.SOURCES:
        control(side)
    args = SimpleNamespace(project=PROJECT, seed=SEED, cycle=1, tail_dir=TAIL, workers=WORKERS)
    for side in pc.SOURCES:
        pc.prepare(side, args, OUT/"cycle1"/side)
    pc.dump(OUT/"complete.json", {"run": RUN, "rows": 6, "target_reads": 0})


if __name__ == "__main__":
    main()
