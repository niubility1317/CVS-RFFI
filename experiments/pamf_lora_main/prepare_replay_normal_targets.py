"""Prepare exact receiver backprojections and normal diagonals on registered source U."""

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
from .prepare_simulator_phase_targets import RF
from .replay_guided_solver import REPLAY_SOURCE
from .simulator_supervised_iq import CURVATURE_SOURCE
from .source_pair_consistency_study import NATIVE, PAIR_RUN, covered_indices
from .supported_iq_model import TAIL
from .trace_dose_iq_model import WINDOW


def exact_targets(action, signal, delay):
    anchor = np.pad(signal[TAIL:], (0, TAIL)) if delay else signal
    push = action.adjoint_iq(signal - action(anchor)).astype(np.complex64)
    receive_gain = np.abs(action.main) ** 2 + np.abs(action.image) ** 2
    propagation = action.propagation.tocoo()
    direct = receive_gain[propagation.row] * np.abs(propagation.data) ** 2
    energy = np.bincount(propagation.col, weights=direct, minlength=len(signal))
    leverage = np.log(np.maximum(energy.reshape(-1, WINDOW).mean(-1), np.exp(-4.))).clip(-4., 4.)
    return push, leverage.astype(np.float32)


def replay_block(packet_bytes, ref_bytes, length, ids, receivers, scenes, delayed, rf, policy, curvature=False):
    packets = np.frombuffer(packet_bytes, dtype=np.complex64).reshape(-1, length)
    references = np.frombuffer(ref_bytes, dtype=np.complex64).reshape(-1, length)
    outputs = []
    for raw, desired, pid, rx, scene, timing in zip(packets, references, ids, receivers, scenes, delayed, strict=True):
        original, ref, observed, signal, _, action = simulate_packet(
            raw, pid, rx, SCENES[scene], timing, *rf, policy, normalized=True, oracle=True
        )
        dot = np.vdot(ref.astype(np.complex128), desired)
        gauge = dot / abs(dot) if abs(dot) > 1e-12 else 1.
        action.main = action.main * np.conj(gauge)
        action.image = action.image * gauge
        push, leverage = exact_targets(action, signal, timing)
        row = (original, ref, observed, signal, push, leverage)
        if curvature:
            direction = push.copy()
            if timing:
                direction[-TAIL:] = 0
            response = action.adjoint_iq(action(direction)).astype(np.complex64)
            if timing:
                response[-TAIL:] = 0
            row = (*row, response)
        outputs.append(row)
    return tuple(np.stack(values).tobytes() for values in zip(*outputs, strict=True))


def as_tensor(binary, shape, dtype=torch.complex64):
    return torch.frombuffer(bytearray(binary), dtype=dtype).reshape(shape)


def prepare(project, side, output, workers, *, smoke=False, expanded_source=False, curvature=False):
    data, _, reserved = bank(project, side)
    use, held = covered_indices(project, side, data["causal"], reserved, shared_geometry=True,
                                expanded_source=expanded_source)
    rows = torch.cat((use, held)).sort().values
    if smoke:
        first = data["causal"][use].bool()
        rows = torch.cat((use[~first][:4], use[first][:4], held[:4])).sort().values
    release = project / "releases" / f"{PAIR_RUN}-release"
    sys.path.insert(0, str(release / "code"))
    cfg = json.loads((release / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text("utf-8"))
    with np.load(project / "runs" / PAIR_RUN / side / "expanded_selection.npz", allow_pickle=False) as selection:
        columns = [selection[k][rows.tolist()].tolist() for k in ("fit_ids", "fit_rx", "scenes", "causal")]
    width = NATIVE[side][0]
    target_push = torch.empty((len(rows), width), dtype=torch.complex64)
    target_leverage = torch.empty((len(rows), width // WINDOW), dtype=torch.float32)
    if curvature:
        target_response = torch.empty_like(target_push)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        # Limit in-flight waveform bytes, including on the 8192-sample source.
        for start in range(0, len(rows), 16 * workers):
            bounds = [(a, min(a + 16, len(rows))) for a in range(start, min(start + 16 * workers, len(rows)), 16)]
            futures = [
                pool.submit(replay_block, data["clean"][rows[a:b]].numpy().tobytes(),
                            data["reference"][rows[a:b]].numpy().tobytes(),
                            width, *(v[a:b] for v in columns), RF[side], cfg["sampling"], curvature)
                for a, b in bounds
            ]
            for (a, b), work in zip(bounds, futures, strict=True):
                raw, ref, observed, signal, push, leverage, *extra = work.result()
                indices = rows[a:b]
                for name, batch in (("clean", raw), ("observed", observed), ("signal", signal)):
                    expected = data[name][indices]
                    if not torch.equal(as_tensor(batch, expected.shape), expected):
                        raise ValueError(f"Exact {side} replay differs from the registered {name}")
                reference = as_tensor(ref, (b - a, width))
                expected = data["reference"][indices]
                gauge = (reference.conj() * expected).sum(-1, keepdim=True)
                gauge = gauge / gauge.abs().clamp_min(1e-12)
                torch.testing.assert_close(reference * gauge, expected, atol=1e-6, rtol=1e-6)
                target_push[a:b] = as_tensor(push, (b - a, width))
                target_leverage[a:b] = as_tensor(leverage, (b - a, width // WINDOW), dtype=torch.float32)
                if curvature:
                    response = as_tensor(extra[0], (b - a, width))
                    if not bool(response.isfinite().all()):
                        raise ValueError("Nonfinite supported normal response")
                    target_response[a:b] = response
            print("REPLAY_NORMAL_ROWS", side, bounds[-1][1], len(rows), flush=True)
    if not all(bool(torch.isfinite(x).all()) for x in (target_push, target_leverage)):
        raise ValueError("Nonfinite exact solver supervision")
    if not smoke:
        with output.open("xb") as f:
            saved = dict(side=side, source=PAIR_RUN, provenance=REPLAY_SOURCE,
                         indices=rows, exact_push=target_push, exact_leverage=target_leverage)
            if curvature:
                saved.update(curvature_source=CURVATURE_SOURCE, exact_response=target_response)
            torch.save(saved, f)
    print("REPLAY_NORMAL_READY", side, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("side", choices=tuple(NATIVE))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--expanded-source", action="store_true")
    parser.add_argument("--curvature", action="store_true")
    args = parser.parse_args()
    prepare(args.project, args.side, args.output, args.workers, smoke=args.smoke,
            expanded_source=args.expanded_source, curvature=args.curvature)
