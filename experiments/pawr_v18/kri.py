"""Build single-receiver ORACLE preambles from the archive, keeping test truth separate."""
import argparse
import json
from pathlib import Path
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import resample_poly


DISTANCES = (2, 8, 14, 20, 26, 32, 38, 44, 50, 56, 62)
PERIOD = 9600
N = 2000
SEED = 2026122443
PATTERN = re.compile(r"KRI-16Devices-RawData/(\d+)ft/WiFi_air_X310_([A-Z0-9]+)_(\d+)ft_run([12])\.sigmf-data")


def inventory(archive, source):
    entries = {}
    distances, run = ((8,), 1) if source else (DISTANCES, 2)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith(".sigmf-data"):
                continue
            match = PATTERN.fullmatch(name)
            if not match or match[1] != match[3]:
                raise ValueError(name)
            key = int(match[1]), match[2], int(match[4])
            if key[0] not in distances or key[2] != run:
                continue
            meta = json.loads(z.read(name[:-4]+"meta"))["_metadata"]
            size = meta["annotations"][0]["core:sample_count"]
            if (key in entries or meta["global"]["core:sample_rate"] != 5000000
                    or size != 20006400 or z.getinfo(name).file_size != 16*size):
                raise ValueError(f"Unexpected metadata for {key}")
            entries[key] = name
    ids = sorted({key[1] for key in entries})
    if len(ids) != 16 or set(entries) != {(d, tx, run) for d in distances for tx in ids}:
        raise ValueError("Incomplete KRI 16-device archive")
    return entries, ids


def coherence(wave, lag, count):
    def acc(a):
        s = np.cumsum(a, axis=1, dtype=np.complex128 if np.iscomplexobj(a) else np.float64)
        s = np.pad(s, ((0, 0), (1, 0)))
        return s[:, count:]-s[:, :-count]
    p = acc(abs(wave)**2)
    a = acc(wave[:, :-lag].conj()*wave[:, lag:])
    return abs(a)/np.sqrt(np.maximum(p[:, lag:]*p[:, :-lag], 1.e-24))


def locate(blocks):
    # Independent clock metric on physical preamble repetitions, not the identity classifier.
    short = coherence(blocks[:, :PERIOD+159], 16, 144)
    long = coherence(blocks[:, 160:PERIOD+319], 64, 96)
    quality = .65*short+.35*long
    pos = quality.argmax(1)
    idx = np.arange(len(pos))[:, None]
    raw = blocks[idx, pos[:, None]+np.arange(240)]
    sampled = resample_poly(raw, 5, 4, axis=1, padtype="line")[:, :256]
    level = np.mean(abs(sampled)**2, axis=1, keepdims=True)**.5
    if not np.isfinite(sampled).all() or np.any(level < 1.e-10):
        raise ValueError("Invalid preamble")
    return (sampled/level).astype(np.complex64), pos


def recording(task):
    archive, member, source = task
    stop = N+80 if source else N
    slots = np.arange(stop) if source else np.linspace(0, N-1, 256, dtype=int)
    values, positions = [], []
    with zipfile.ZipFile(archive) as z, z.open(member) as stream:
        initial = np.frombuffer(stream.read((PERIOD+320)*16), dtype="<c16")
        _, first = locate(initial[None])
        # Center each subsequent search on a packet, keeping drift away from slot boundaries.
        offset = int(first[0])+PERIOD//2
        if offset < len(initial):
            pending = initial[offset:]
        else:
            stream.read((offset-len(initial))*16)
            pending = initial[:0]
        for start in range(0, stop, 40):
            x = np.frombuffer(stream.read((PERIOD*40-len(pending))*16), dtype="<c16")
            if len(pending):
                x = np.concatenate((pending, x))
                pending = initial[:0]
            if len(x) != PERIOD*40:
                raise ValueError("Truncated stream")
            if start == 0:
                old = x
                continue
            chunk = np.concatenate((old, x[:320]))
            take = slots[(slots >= start-40) & (slots < start)]
            blocks = np.lib.stride_tricks.sliding_window_view(chunk, PERIOD+320)[(take-start+40)*PERIOD]
            sig, pos = locate(blocks)
            values.append(sig)
            positions.append(take*PERIOD+pos)
            old = x
        last = np.concatenate((old, np.frombuffer(stream.read(320*16), dtype="<c16")))
        take = slots[slots >= stop-40]
        blocks = np.lib.stride_tricks.sliding_window_view(last, PERIOD+320)[(take-stop+40)*PERIOD]
        sig, pos = locate(blocks)
        values.append(sig)
        positions.append(take*PERIOD+pos)
    positions = offset+np.concatenate(positions)
    wave = np.concatenate(values)
    if source:
        # A stream discontinuity may put the same preamble across two searches.
        keep = np.flatnonzero(np.diff(positions, prepend=-320) >= 320)[:N]
        wave, positions = wave[keep], positions[keep]
    if len(positions) != (N if source else len(slots)) or np.any(np.diff(positions) < 320):
        raise ValueError(f"Repeated source support in {member}")
    return wave, positions


def save(root, key, value):
    with (root/(key+".npy")).open("xb") as f:
        np.save(f, value, allow_pickle=False)


def build(archive, out, mode, workers):
    source = mode == "source"
    names, devices = inventory(archive, source)
    directory = out/mode
    directory.mkdir(parents=True, exist_ok=False)
    if not source:
        (out/"truth").mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for distance in ((8,) if source else DISTANCES):
            tasks = [(archive, names[distance, tx, 1 if source else 2], source) for tx in devices]
            record = list(pool.map(recording, tasks))
            signals = np.stack([x[0] for x in record])
            positions = np.stack([x[1] for x in record])
            rng = np.random.default_rng(SEED+distance+int(source))
            if source:
                rank = np.stack([rng.permutation(1400) for _ in devices])
                for key, indices in (("L", rank[:, :140]), ("U", rank[:, 140:]),
                                     ("V", np.broadcast_to(np.arange(1400, N), (16, 600)))):
                    serial = np.repeat(np.arange(16), indices.shape[1])
                    perm = rng.permutation(len(serial))
                    wave = signals[serial, indices.flatten()][perm]
                    save(directory, key, wave)
                    if key == "L":
                        save(directory, "labels", serial[perm])
                    if key != "V":
                        save(directory, key+"_period", ((indices.flatten()[perm]*3)//1400).astype(np.int64))
                save(directory, "offsets", positions)
            else:
                perm = rng.permutation(16*256)
                save(directory, f"d{distance}", signals.reshape(-1, 256)[perm])
                save(out/"truth", f"d{distance}", np.repeat(np.arange(16), 256)[perm])
            print(mode, distance, signals.shape, flush=True)
    (directory/"complete.json").write_text(json.dumps(dict(mode=mode, source="8ft-run1",
        classes=16, seed=SEED, fs=6250000, fc=2450000000, period=PERIOD, dtype="complex128",
        packets=32000 if source else 45056, test_distances=DISTANCES), indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("mode", choices=("source", "target"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    build(args.archive, args.out, args.mode, args.workers)
