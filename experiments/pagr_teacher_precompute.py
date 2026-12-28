"""Build aligned, one-use-per-visit LCF1 source replays. No models, V IQ or queries."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
import time

import numpy as np

# Import generator dependencies only while building. The frozen reader has its own simulator.
def normalize_input(x):
    from leo_practical.channel import normalize_input as normalize
    return normalize(x)

# These are the original PAMF source handles, in their native storage formats.
SOURCES = {
    "wisig": ("runs/20261021-phase1-CRIC-DURA-comparison-m153-r02/data/F0", 6300, 56700, 6, 256),
    "lora": ("releases/20261122-phase1-lora-full-aligned-data-r01-release/data/source", 2800, 25200, 10, 8192),
}
COLUMNS = ["elevation_deg", "output_frequency_hz", "quality_snr_db", "agc_gain_db",
           "signal_to_added_noise_db", "residual_scale", "lock_code"]
LOCKS = ("locked", "degraded", "unlocked")
BATCH = 40
SHARD = 5


def dump(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def require(value, why):
    if not value:
        raise ValueError(why)


def sources(project, side, dest):
    """Write clean once. Index every label by physical ID, not by file position."""
    location, nl, nu, classes, width = SOURCES[side]
    root = project / location
    cfg = json.loads((root / ("source_contract.json" if side == "wisig" else "contract.json")).read_text())
    roles = cfg["role_ids"]
    require(cfg["counts"]["L_s"] == nl and cfg["counts"]["U_s"] == nu, "role count")
    merged = set(roles["L_s"]) | set(roles["U_s"])
    require(len(merged) == nl + nu and merged.isdisjoint(roles["V"]), "overlapping source roles")
    clean = np.lib.format.open_memmap(dest/"clean.npy", mode="w+", dtype="complex64", shape=(nl+nu, width))
    meta = {key: np.empty(nl+nu, dtype=np.int64) for key in ("rx_i", "day_i", "domain", "row")}
    meta["tx"] = np.full(nl+nu, -1, dtype=np.int16)
    reordered = {}
    for role, start, n in (("L_s", 0, nl), ("U_s", nl, nu)):
        file = root/(role + ("_x.npy" if side == "wisig" else "_packets.npy"))
        iq = np.load(file, mmap_mode="r", allow_pickle=False)
        with np.load(root/(role+"_metadata.npz"), allow_pickle=False) as m:
            ids = m["ids"].tolist()
            require(ids == roles[role] and len(ids) == n and ("y" in m.files) == (role == "L_s"),
                    "wrong source or TX visibility")
            index = file.resolve().parent/(role+"_index.npz")
            if index.is_file():
                with np.load(index, allow_pickle=False) as raw:
                    stored = raw["ids"].tolist()
                require(len(stored) == n and set(stored) == set(ids), "unmatched storage IDs")
                lookup = {v:i for i,v in enumerate(stored)}
                pos = np.asarray([lookup[v] for v in ids])
            else:
                require(side == "lora" and not file.is_symlink(), "missing native storage index")
                pos = np.arange(n)
            reordered[role] = int(np.sum(pos != np.arange(n)))
            sl = slice(start, start+n)
            for key in ("rx_i", "day_i", "domain"):
                meta[key][sl] = m[key]
            meta["row"][sl] = pos
            if role == "L_s":
                require(set(m["y"].tolist()) == set(range(classes)), "source class map")
                meta["tx"][sl] = m["y"]
            shape = (n, 2, width) if side == "wisig" else (n, width)
            require(iq.shape == shape and iq.dtype == ("float32" if side == "wisig" else "complex64"),
                    "native packet mismatch")
            for j in range(0, n, 256):
                block = iq[pos[j:j+256]]
                if side == "wisig":
                    block = block[:, 0] + 1j*block[:, 1]
                require(np.isfinite(block).all() and np.all(np.any(block != 0, axis=1)), "invalid IQ")
                clean[start+j:start+j+len(block)] = block
    clean.flush()
    require(np.all(meta["tx"][nl:] == -1) and len(np.unique(meta["rx_i"])) == 5, "role metadata")
    np.savez(dest/"source.npz", **meta)
    return meta, reordered


def rectangles(meta, nl, draw):
    """A TX pair crosses a random five-RX cycle, consuming two examples per cell."""
    tx, rx = meta["tx"][:nl], meta["rx_i"][:nl]
    cells = {(a, r): draw.permutation(np.flatnonzero((tx == a) & (rx == r))).tolist()
             for a in np.unique(tx) for r in np.unique(rx)}
    depth = len(next(iter(cells.values())))
    require(depth > 0 and depth % 2 == 0 and all(len(v) == depth for v in cells.values()),
            "this schedule requires the balanced PAMF Main source cells")
    groups = []
    for _ in range(depth//2):
        for a, b in draw.permutation(np.unique(tx)).reshape(-1, 2):
            ring = draw.permutation(np.unique(rx))
            for r, s in zip(ring, np.roll(ring, -1)):
                groups.append(draw.permutation([cells[t,j].pop() for t in (a,b) for j in (r,s)]))
    return draw.permutation(groups)


def make_plan(side, meta, seed, cycle):
    _, nl, nu, _, _ = SOURCES[side]
    n = nl + nu
    def stream(i, name):
        return np.random.default_rng(np.random.SeedSequence([seed, int(side == "lora"), cycle, i, name]))
    deck = stream(0, 0).permuted(np.tile(np.arange(6, dtype=np.int8), (n, 1)), axis=1)
    seen, links, noises = np.zeros((n, 6), bool), [], []
    plans = []
    for i in range(6):
        draw = stream(i, 1)
        labeled = rectangles(meta, nl, draw)
        unlabeled = draw.permutation(np.arange(nl, n)).reshape(-1, 9, 4)
        ids = np.concatenate([labeled[:, None], unlabeled], axis=1)
        order = draw.random(ids.shape[:2]).argsort(1)
        ids = np.take_along_axis(ids, order[:, :, None], axis=1)
        require(np.array_equal(np.sort(ids.ravel()), np.arange(n)), "invalid physical coverage")
        scene = np.empty((*ids.shape, 3), dtype=np.int8)
        sd = stream(i, 2)
        scene[..., 0] = sd.integers(6, size=(*ids.shape[:2], 1))
        scene[..., 1] = deck[ids, i]
        scene[..., 2] = sd.integers(6, size=ids.shape)
        seen[ids, scene[..., 1]] = True
        extra = sd.choice(3, size=ids.shape, p=(.5, .25, .25)).astype(np.int8)
        parent = sd.integers(2, size=ids.shape, dtype=np.int8)
        channel, session, noise = [stream(i, j).integers(0, 2**63, size=scene.shape, dtype=np.uint64)
                                   for j in (3, 4, 5)]
        for x in (channel, session):
            x[..., 0] = x[:, :, :1, 0]
        for x, mask in ((scene, extra < 2), (channel, extra < 2), (session, extra == 0)):
            ref = np.take_along_axis(x, parent[..., None], axis=-1)[..., 0]
            x[..., 2][mask] = ref[mask]
        parent[extra == 2] = -1
        links.extend([channel[:, :, 0, 0].ravel(), channel[..., 1].ravel(), channel[..., 2][extra == 2]])
        noises.append(noise.ravel())
        perm = stream(i, 6).random((len(ids), BATCH*3)).argsort(1).astype(np.int16)
        plans.append(dict(ids=ids, scene=scene, channel=channel, session=session, noise=noise,
                          extra=extra, parent=parent, permutation=perm))
    require(seen.all(), "missing private scene")
    for pieces in (links, noises):
        values = np.concatenate(pieces)
        require(len(np.unique(values)) == len(values), "unplanned random stream reuse")
    return plans


def configs(side):
    from experiments.cvs_sixscene_eval.views import SCENES, configuration
    from leo_practical.channel import Config
    if side == "wisig":
        return [configuration(v) for v in SCENES]
    return [Config(fs_hz=1_000_000, fc_hz=868_100_000, scenario=v, processing_route="full",
                   mode="post_sync", equalization_enabled=False, reference_snr_db=30.,
                   boundary="require_context") for v in SCENES]


def render(side, cfg, x, channel, session, noise):
    from leo_practical.channel import ChannelStream, receiver_for_session
    rx = receiver_for_session(cfg, int(session), "source_replay")
    if side == "wisig":
        from tail import ResidualChannel
        link = ResidualChannel(cfg, int(channel), rx)
        link.latent.rngs["noise"] = np.random.default_rng(int(noise))
        y, m, traces = link.process(x, return_traces=True)
    else:
        link = ChannelStream(cfg, int(channel), rx)
        link.rngs["noise"] = np.random.default_rng(int(noise))
        y, m, traces = link.process(np.pad(x, (0, 24)), preceding_context=np.zeros(128, complex),
                                    return_traces=True)
    require(len(y) == len(x)+24 and m["numerical_filter_latency_samples"] == 24
            and not m["channel_equalization_applied"], "wrong native latency or EQ")
    aux = (m["geometry"]["elevation_deg"], m["output_frequency_hz"], m["quality_snr_db"],
           m["agc_gain_db"], m["signal_to_added_noise_db"], m["residual_scale"],
           LOCKS.index(m["receiver_lock_status"]))
    return y[24:], traces["pre_agc_signal"][24:], aux

def init_bank(folder, side, tail_dir):
    global BANK, CLEAN, PLANS, SIDE, CFG
    BANK, SIDE, CFG = folder, side, configs(side)
    CLEAN = np.load(folder/"clean.npy", mmap_mode="r", allow_pickle=False)
    PLANS = []
    for visit in range(6):
        with np.load(folder/f"v{visit}"/"plan.npz", allow_pickle=False) as data:
            PLANS.append(dict(data))
    if side == "wisig":
        sys.path.insert(0, str(tail_dir))
        from tail import ResidualChannel
        require(callable(ResidualChannel), "missing aligned tail")


def shard(job):
    i, start, stop = job
    plan = PLANS[i]
    ids = plan["ids"][start:stop]
    output = BANK/f"v{i}"/f"b{start:04d}"
    output.mkdir()
    shape = (*ids.shape, 3, CLEAN.shape[1])
    received = np.empty(shape, np.complex64)
    quiet = np.empty_like(received)
    health = np.empty((*shape[:-1], len(COLUMNS)), np.float32)
    for j, g, a in np.ndindex(ids.shape):
        x = normalize_input(CLEAN[ids[j,g,a]].astype(np.complex128))[0]
        for v in range(3):
            ix = start+j, g, a, v
            received[j,g,a,v], quiet[j,g,a,v], health[j,g,a,v] = render(
                SIDE, CFG[plan["scene"][ix]], x, plan["channel"][ix],
                plan["session"][ix], plan["noise"][ix])
    for key, values in (("received", received), ("pre_agc_signal", quiet), ("physics", health)):
        require(np.isfinite(values).all(), f"invalid {key}")
        with (output/(key+".npy")).open("xb") as f:
            np.save(f, values, allow_pickle=False)
    return i, stop-start


def prepare(side, args, dest):
    from experiments.cvs_sixscene_eval.views import SCENES
    t0 = time.monotonic()
    dest.mkdir()
    meta, reordered = sources(args.project, side, dest)
    plans = make_plan(side, meta, args.seed, args.cycle)
    _, nl, nu, _, width = SOURCES[side]
    tasks = []
    for i, plan in enumerate(plans):
        path = dest/f"v{i}"
        path.mkdir()
        np.savez(path/"plan.npz", **plan)
        tasks += [(i, s, min(s+SHARD, len(plan["ids"]))) for s in range(0, len(plan["ids"]), SHARD)]
    counts = np.bincount(np.concatenate([v["scene"].ravel() for v in plans]), minlength=6)
    summary = dict(side=side, seed=args.seed, cycle=args.cycle, source=SOURCES[side][0],
                   source_counts=[nl,nu], reordered=reordered, visits=6, batch=BATCH, shard=SHARD,
                   scenes=list(SCENES), scene_counts=counts.tolist(), observations=int(counts.sum()),
                   tx_visible_on="L_s", query_reads=0, width=width, crop=[24,24+width],
                   fs_hz=configs(side)[0].fs_hz, additional_shift=0,
                   columns=COLUMNS, lock_codes=LOCKS, extra_codes=["noise","session","fresh"])
    dump(dest/"config.json", summary)
    print("PLANS_READY", side, json.dumps(summary), flush=True)
    completed = [0]*6
    # Fail once in the parent on bad files/imports, before creating any workers.
    init_bank(dest, side, args.tail_dir)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for num, (visit, count) in enumerate(pool.imap_unordered(shard, tasks), 1):
            completed[visit] += count
            if num == 1 or num % 20 == 0 or num == len(tasks):
                print("PROGRESS", side, num, len(tasks), sum(completed)*BATCH*3,
                      round(time.monotonic()-t0, 2), flush=True)
    require(completed == [(nl+nu)//BATCH]*6, "incomplete visits")
    summary.update(batches=completed, shards=len(tasks), seconds=round(time.monotonic()-t0, 3))
    dump(dest/"complete.json", summary)
    print("COMPLETE", side, summary["seconds"], flush=True)
    return summary


def batches(folder, visit, offset=0):
    """One traversal. Only received is the model input. Everything else is for losses."""
    folder = Path(folder)
    done = json.loads((folder/"complete.json").read_text())
    require(visit in range(done["visits"]) and done["additional_shift"] == 0, "invalid aligned visit")
    path = folder/f"v{visit}"
    clean = np.load(folder/"clean.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path/"plan.npz", allow_pickle=False) as p, np.load(folder/"source.npz", allow_pickle=False) as m:
        plan, meta = dict(p), dict(m)
    require(0 <= offset < len(plan["ids"]), "invalid consumed batch offset")
    for j in range(offset, len(plan["ids"])):
        ids = plan["ids"][j]
        if j == offset or j % done["shard"] == 0:
            shard_dir = path/f"b{j-j % done['shard']:04d}"
            data = {k:np.load(shard_dir/(k+".npy"), mmap_mode="r", allow_pickle=False)
                    for k in ("received", "pre_agc_signal", "physics")}
        perm = plan["permutation"][j]
        targets = {k:x[j % done["shard"]] for k,x in data.items() if k != "received"}
        targets.update({k:x[ids] for k,x in meta.items()})
        targets.update({k:v[j] for k,v in plan.items()})
        targets["clean"] = clean[ids]
        yield data["received"][j % done["shard"]].reshape(BATCH*3,-1)[perm], targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tail-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cycle", type=int, required=True)
    args = ap.parse_args()
    require(args.workers >= 1 and args.cycle >= 0 and (args.tail_dir/"tail.py").is_file(), "invalid settings")
    args.output.mkdir()
    summary = {side:prepare(side, args, args.output/side) for side in SOURCES}
    dump(args.output/"complete.json", summary)


if __name__ == "__main__":
    main()
