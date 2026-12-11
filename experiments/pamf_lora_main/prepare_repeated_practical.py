"""Replay each source packet through an independent practical channel realization."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from .factorized_iq_study import bank
from .observation_gain_train import SCENES, simulate_packet
from .prepare_replay_normal_targets import as_tensor, exact_targets
from .prepare_simulator_phase_targets import RF
from .source_pair_consistency_study import NATIVE, PAIR_RUN, covered_indices
from .trace_dose_iq_model import WINDOW


OFFSET = {"wisig": 2026121171, "lora": 2026121179}
PROVENANCE = "r60_independent_practical_same_packet_v1"


def replay(raw, pid, receiver, scene, delay, rf, sampling):
    x, reference, observed, signal, _, action = simulate_packet(
        raw, pid, receiver, SCENES[scene], delay, *rf, sampling, normalized=True, oracle=True,
    )
    dot = np.vdot(x.astype(np.complex128), reference.astype(np.complex128))
    if abs(dot) <= 1e-10:
        raise ValueError("Degenerate common clean packet phase gauge")
    gauge = dot / abs(dot)
    np.testing.assert_allclose(reference, x * gauge, rtol=2e-6, atol=2e-6)
    push, leverage = exact_targets(action, signal, delay)
    rotation = action.main / np.abs(action.main)
    local = np.pad(rotation[1:] * rotation[:-1].conj(), (1, 0)).reshape(-1, WINDOW)
    increment = np.angle(local.sum(-1)).astype(np.float32)
    return x, observed, signal, np.complex64(gauge), push, leverage, increment


def replay_block(raw, length, values, rf, sampling):
    packets = np.frombuffer(raw, dtype=np.complex64).reshape(-1, length)
    rows = [replay(x, *row, rf, sampling) for x, row in zip(packets, values, strict=True)]
    return tuple(np.stack(column).tobytes() for column in zip(*rows, strict=True))


def prepare(project, side, path, workers, smoke=False):
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    data, _, reserved = bank(project, side)
    fit, held = covered_indices(project, side, data["causal"], reserved, shared_geometry=True,
                                expanded_source=True)
    if (len(fit), len(held)) != (10800, 360):
        raise ValueError("Wrong source fit or held support")
    rows = torch.cat((fit, held)).sort().values
    if smoke:
        timing = data["causal"][fit].bool()
        rows = torch.cat((fit[~timing][:2], fit[timing][:2], held[:2])).sort().values
    release = project / "releases" / f"{PAIR_RUN}-release"
    sys.path.insert(0, str(release / "code"))
    policy = json.loads((release / "experiments/pamf_lora_main/observation_gain_recipe.json")
                        .read_text(encoding="utf-8"))["sampling"]
    policy["disturbance_seed"] += OFFSET[side]
    policy["noise_seed"] += OFFSET[side]
    with np.load(project / "runs" / PAIR_RUN / side / "expanded_selection.npz", allow_pickle=False) as src:
        keys = ("fit_ids", "fit_rx", "scenes", "causal")
        column = [src[k][rows.tolist()].tolist() for k in keys]
        records = list(zip(*column, strict=True))
    width = NATIVE[side][0]
    shape = (len(rows), width)
    fields = dict(observed=torch.empty((len(rows), 2, width), dtype=torch.complex64),
                  signal=torch.empty(shape, dtype=torch.complex64),
                  gauge=torch.empty(len(rows), dtype=torch.complex64),
                  exact_push=torch.empty(shape, dtype=torch.complex64),
                  exact_leverage=torch.empty((len(rows), width // WINDOW), dtype=torch.float32),
                  phase_rate=torch.empty((len(rows), width // WINDOW), dtype=torch.float32))
    old_differences = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for start in range(0, len(rows), 16 * workers):
            bounds = [(a, min(a + 16, len(rows))) for a in range(start, min(start + 16 * workers, len(rows)), 16)]
            futures = [pool.submit(replay_block, data["clean"][rows[a:b]].numpy().tobytes(), width,
                                   records[a:b], RF[side], policy) for a, b in bounds]
            for (a, b), item in zip(bounds, futures, strict=True):
                raw, *out = item.result()
                original = data["clean"][rows[a:b]]
                if not torch.equal(as_tensor(raw, original.shape), original):
                    raise ValueError("Repeated channel replay changed the clean packet")
                for (key, output), value in zip(fields.items(), out, strict=True):
                    arr = as_tensor(value, output[a:b].shape, output.dtype)
                    if not bool(arr.isfinite().all()):
                        raise ValueError(f"Invalid {key} under the repeated practical action")
                    output[a:b] = arr
                clean_captured = fields["signal"][a:b]
                if not bool((fields["observed"][a:b, 0] != fields["observed"][a:b, 1]).any(-1).all()):
                    raise ValueError("Repeated realization did not produce independent receiver-noise draws")
                old_differences += int((clean_captured != data["signal"][rows[a:b]]).any(-1).sum())
            print("INDEPENDENT_PRACTICAL_SOURCE_ROWS", side, bounds[-1][1], len(rows), flush=True)
    if old_differences != len(rows):
        raise ValueError("A repeated practical action exactly matches the original noiseless reception")
    if not smoke:
        with path.open("xb") as handle:
            torch.save(dict(side=side, source=PAIR_RUN, provenance=PROVENANCE, rows=rows,
                            fit=fit, held=held, simulation_seed=policy["disturbance_seed"], **fields), handle)
    print("INDEPENDENT_PRACTICAL_READY", side, len(rows), old_differences, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("side", choices=tuple(NATIVE))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    prepare(a.project, a.side, a.output, a.workers, a.smoke)
