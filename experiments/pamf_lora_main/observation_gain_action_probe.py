"""Diagnose estimated and best same-packet short-FIR receive actions on source U."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer
from experiments.pamf_lora_main.observation_gain_train import simulate_packet

REF = "20261206-phase1-clean-noise-lora-wisig-s2026120541-r07"
SELECTION = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r03"
SCENES = ("practical_low_suburban", "practical_low_urban")
LAGS = np.arange(-3, 4)
shared = protocol.shared


def relative_error(value, target):
    return float(np.linalg.norm(value - target) / max(np.linalg.norm(target), 1e-12))


def source_oracle_fits(reference, signal, causal, latency=24):
    # Reproduce the known simulated capture origin before fitting a stationary FIR.
    if causal:
        aligned = np.pad(reference, (latency, 0), mode="reflect")[:len(reference)]
    else:
        aligned = reference
    # The deployed receive action applies FIR before capture timing.
    padded = np.pad(reference, (3, 3))
    matrix = np.stack([padded[3 - lag:3 - lag + len(reference)] for lag in LAGS], axis=1)
    if causal:
        matrix = np.pad(matrix, ((latency, 0), (0, 0)), mode="reflect")[:len(reference)]
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, signal, rcond=1e-5)
    scalar = np.vdot(aligned, signal) / max(np.vdot(aligned, aligned).real, 1e-12)
    return aligned * scalar, matrix @ coefficients, int(rank), float(singular[-1] / singular[0])


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] != REF or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen source-only parent experiment")
    protocol.verify_weights(root, side, rt, cfg)
    shared.prior.base.numerical_policy()
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != (Path(rt["release_root"]) / "code").resolve():
        raise ValueError("Expected the registered source simulator")
    source, ids, _ = shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    manifest = project / "runs" / SELECTION / side / "source-selection.npz"
    with np.load(manifest, allow_pickle=False) as frozen:
        held, fitted, rx = (frozen[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected disjoint source U physical packets")
    packets = protocol.original.packets(source, held, side)
    model = load_observation_restorer(root / side / "noise64" / "model.pt", "cuda")
    data = {}
    for scene in SCENES:
        errors = {name: [] for name in ("estimated_action", "oracle_scalar", "oracle_short_fir")}
        scores = {"aligned_reference": [], "raw_observation": []}
        ranks, conditions, origins = [], [], []
        for start in range(0, len(held), shared.MICRO[side]):
            stop = start + shared.MICRO[side]
            draws = [
                simulate_packet(packet, row, receiver, scene, pos % 2 == 1,
                                *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="oracle")
                for pos, (packet, row, receiver) in enumerate(
                    zip(packets[start:stop], held[start:stop], rx[start:stop], strict=True), start)
            ]
            clean, reference, observed, signal, _ = (np.stack(x) for x in zip(*draws, strict=True))
            to_gpu = lambda x: shared.source_iq_tensor(x, "cuda")
            clean_iq, reference_iq, received = (to_gpu(x) for x in (clean, reference, observed[:, 0]))
            estimate = model._restore(received, reference=reference_iq).signal_prediction
            estimated = np.asarray(estimate.tolist(), dtype=np.complex64)
            decision = reader(clean_iq).argmax(-1)
            scores["aligned_reference"].extend((reader(reference_iq).argmax(-1) == decision).tolist())
            scores["raw_observation"].extend((reader(received).argmax(-1) == decision).tolist())
            for j in range(len(reference)):
                causal = (start + j) % 2 == 1
                scalar, fir, rank, condition = source_oracle_fits(reference[j], signal[j], causal)
                for name, estimate_iq in (("estimated_action", estimated[j]), ("oracle_scalar", scalar),
                                          ("oracle_short_fir", fir)):
                    errors[name].append(relative_error(estimate_iq, signal[j]))
                ranks.append(rank)
                conditions.append(condition)
                origins.append(causal)
        origins = np.asarray(origins)
        summary = {}
        for origin, mask in (("aligned", ~origins), ("causal", origins), ("all", np.ones(len(held), dtype=bool))):
            summary[origin] = {
                "n": int(mask.sum()),
                "errors_p50_p95": {name: np.quantile(np.asarray(values)[mask], [.5, .95]).tolist()
                                    for name, values in errors.items()},
                "classifier_matches": {name: int(np.asarray(values)[mask].sum()) for name, values in scores.items()},
                "fir_rank_min": int(np.asarray(ranks)[mask].min()),
                "fir_condition_ratio_p50": float(np.median(np.asarray(conditions)[mask])),
            }
        data[scene] = summary
    return dict(status="SOURCE_U_PROBE_COMPLETE", side=side, packets=len(held), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                source_role="U_s", source_truth_reads=0, target_reads=0, training_updates=0,
                weights=REF + "/SIDE/noise64", fir_lags=LAGS.tolist(), fit_rule="lstsq_rcond_1e-5",
                errors="residual_rms_over_known_signal_rms", results=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", choices=tuple(shared.WIDTH))
    args = parser.parse_args()
    print(json.dumps(diagnose(args.runtime, args.side), allow_nan=False))
