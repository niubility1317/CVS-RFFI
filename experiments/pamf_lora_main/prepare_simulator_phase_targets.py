"""Replay exact source-U pairs and retain the simulator's gauge-free phase increments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from .channel_phase_transport_iq_model import HOP, PHASE_SOURCE
from .observation_gain_train import SCENES, simulate_packet
from .source_pair_consistency_study import NATIVE, PAIR_RUN, covered_indices
from .factorized_iq_study import bank


RF = {"wisig": (25_000_000, 2_462_000_000), "lora": (1_000_000, 868_100_000)}


def replay_block(packet_bytes, width, ids, rx, scenes, causal, rf, policy):
    # Historic archive imports may carry distinct NumPy module instances. Use native bytes
    # for the process boundary, with explicit dtypes restored before simulation.
    packets = np.frombuffer(packet_bytes, dtype=np.complex64).reshape(-1, width)
    values = []
    for x, pid, receiver, scene, delay in zip(packets, ids, rx, scenes, causal, strict=True):
        clean, ref, observed, signal, _, main = simulate_packet(
            x, pid, receiver, SCENES[scene], delay, *rf, policy,
            normalized=True, phase_trace=True,
        )
        pairs = main[1:] * main[:-1].conj()
        # Use the same native 32-sample rate cells as the estimator, dropping the unknown global phase.
        change = np.pad(pairs, (1, 0)).reshape(-1, HOP).sum(-1)
        rate = np.angle(change).astype(np.float32)
        values.append((clean, ref, observed, signal, rate))
    return tuple(np.stack(column).tobytes() for column in zip(*values, strict=True))


def prepare(project, side, output, workers, smoke, *, expanded_source=False):
    data, _, original_held = bank(project, side)
    fit, held = covered_indices(project, side, data["causal"], original_held, shared_geometry=True,
                                expanded_source=expanded_source)
    needed = torch.cat((fit, held)).sort().values
    if smoke:
        # Cover independent aperture and scene branches in a small exact-replay check.
        first = data["causal"][fit].bool()
        needed = torch.cat((fit[~first][:4], fit[first][:4], held[:4])).sort().values
    release = project / "releases" / f"{PAIR_RUN}-release"
    sys.path.insert(0, str(release / "code"))
    cfg = json.loads((release / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text("utf-8"))
    policy = cfg["sampling"]
    pool = project / "runs" / PAIR_RUN / side
    with np.load(pool / "expanded_selection.npz", allow_pickle=False) as archive:
        ids, rx, scenes, causal = (archive[k][needed.numpy()] for k in ("fit_ids", "fit_rx", "scenes", "causal"))
    chunks = [(i, min(i + 24, len(needed))) for i in range(0, len(needed), 24)]
    phase_rate = torch.empty(len(needed), NATIVE[side][0] // HOP, dtype=torch.float32)
    reference_roundoff = 0.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        for start in range(0, len(chunks), workers):
            active = chunks[start:start + workers]
            futures = [
                executor.submit(replay_block, data["clean"][needed[a:b]].numpy().tobytes(), NATIVE[side][0],
                                ids[a:b].tolist(), rx[a:b].tolist(), scenes[a:b].tolist(), causal[a:b].tolist(),
                                RF[side], policy)
                for a, b in active
            ]
            for (a, b), job in zip(active, futures, strict=True):
                resolved = job.result()
                for label, value in zip(("clean", "reference", "observed", "signal"), resolved[:4], strict=True):
                    exact = data[label][needed[a:b]]
                    actual = torch.frombuffer(bytearray(value), dtype=torch.complex64).reshape(exact.shape)
                    if label == "reference":
                        # Preserve the original gauge up to a constant phase and BLAS roundoff.
                        phase_dot = (actual.conj() * exact).sum(-1, keepdim=True)
                        gauge = phase_dot / phase_dot.abs().clamp_min(1e-12)
                        torch.testing.assert_close(actual * gauge, exact, atol=1e-6, rtol=1e-6)
                        reference_roundoff = max(reference_roundoff, float((actual - exact).abs().max()))
                    elif not torch.equal(actual, exact):
                        raise ValueError(f"Exact {side} simulator replay changed {label} at selected rows {a}:{b}")
                phase = torch.frombuffer(bytearray(resolved[-1]), dtype=torch.float32).reshape(phase_rate[a:b].shape)
                if not bool(phase.isfinite().all()):
                    raise ValueError("Invalid calibrated phase-rate target")
                phase_rate[a:b] = phase
                if (a // 24) % 25 == 0 or b == len(needed):
                    print("EXACT_SOURCE_SIMULATOR_PHASE_ROWS", side, b, len(needed), flush=True)
    print("EXACT_SOURCE_SIMULATOR_REFERENCE_GAUGE", side, reference_roundoff, flush=True)
    if not smoke:
        with output.open("xb") as stream:
            torch.save(dict(side=side, source=PAIR_RUN, provenance=PHASE_SOURCE, indices=needed,
                            phase_rate=phase_rate), stream)
    print("EXACT_SOURCE_SIMULATOR_PHASE_COMPLETE", side, len(needed),
          float(phase_rate.abs().quantile(.5)), float(phase_rate.abs().quantile(.95)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("side", choices=tuple(NATIVE))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--expanded-source", action="store_true")
    a = p.parse_args()
    prepare(a.project, a.side, a.output, a.workers, a.smoke, expanded_source=a.expanded_source)


if __name__ == "__main__":
    main()
