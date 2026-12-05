"""Source-only diagnostic of the short receive-action coefficient bounds."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import lsq_linear

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain_frequency_probe import source_oracle_fits
from experiments.pamf_lora_main.observation_gain_train import simulate_packet


def oracle_fir(reference, signal, causal, frequency):
    """Fit A(x)=T(rotation*FIR(x)) with the registered seven-tap bounds."""
    n = len(reference)
    padded = np.pad(reference, (3, 3))
    matrix = np.stack([padded[3 - lag:3 - lag + n] for lag in range(-3, 4)], axis=1)
    matrix *= np.exp(2j * np.pi * frequency * np.arange(n) / n)[:, None]
    if causal:
        matrix = np.pad(matrix, ((24, 0), (0, 0)), mode="reflect")[:n]
    design = np.block([[matrix.real, -matrix.imag], [matrix.imag, matrix.real]]).astype(np.float64)
    target = np.concatenate((signal.real, signal.imag)).astype(np.float64)
    unconstrained = np.linalg.lstsq(design, target, rcond=-1)[0]
    lower = np.full(14, -.18)
    upper = np.full(14, .18)
    lower[3], upper[3] = .82, 1.18
    constrained = lsq_linear(design, target, bounds=(lower, upper), tol=1e-7)
    if not constrained.success:
        raise RuntimeError("Bounded short-FIR fitting failed")
    norm = max(np.linalg.norm(target), 1e-12)
    return (float(np.linalg.norm(design @ unconstrained - target) / norm),
            float(np.linalg.norm(design @ constrained.x - target) / norm),
            bool(np.any((unconstrained < lower) | (unconstrained > upper))))


def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] != protocol.COORDINATE_RUN or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen coordinate experiment")
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the registered source simulator")
    shared = protocol.shared
    source, ids, _ = shared.source_access(rt, project, side)
    with np.load(project / "runs" / protocol.FIT_REF / side / "source-selection.npz", allow_pickle=False) as selected:
        held, fitted, receivers = (selected[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected disjoint source-U packets")
    packets = protocol.original.packets(source, held, side)
    values = {coordinate: {"free": [], "bounded": [], "free_violates_bounds": []}
              for coordinate in ("raw_clean", "phase_aligned")}
    for pos, (packet, row, rx) in enumerate(zip(packets, held, receivers, strict=True)):
        causal = pos % 2 == 1
        raw, aligned, _, signal, _ = simulate_packet(packet, row, rx, "practical_low_urban", causal,
                                                    *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="oracle")
        # Select the same source-only FFT ramp used in the preceding diagnostic.
        frequency = source_oracle_fits(aligned, signal, causal)[-1]
        for name, ref in (("raw_clean", raw), ("phase_aligned", aligned)):
            free, bounded, violates = oracle_fir(ref, signal, causal, frequency)
            values[name]["free"].append(free)
            values[name]["bounded"].append(bounded)
            values[name]["free_violates_bounds"].append(violates)
    results = {name: {"free_p50_p95": np.quantile(v["free"], [.5, .95]).tolist(),
                      "bounded_p50_p95": np.quantile(v["bounded"], [.5, .95]).tolist(),
                      "free_violates_bounds": int(sum(v["free_violates_bounds"]))}
               for name, v in values.items()}
    return dict(status="SOURCE_U_BOUNDS_COMPLETE", side=side, packets=len(held), source_truth_reads=0,
                target_reads=0, training_updates=0, results=results)


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
