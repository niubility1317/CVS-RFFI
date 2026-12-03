"""One native-rate Practical source simulator parameterized in physical units."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np


def practical_block(packets, ids, sessions, scene, view, sample_hz, carrier_hz, policy, keep_delay=False):
    from leo_practical.batch import apply_leo_practical_channel_batch
    from leo_practical.channel import Config

    cfg = Config(fs_hz=sample_hz, fc_hz=carrier_hz, scenario=scene, processing_route="full",
                 mode="post_sync", equalization_enabled=False, reference_snr_db=policy["reference_snr_db"],
                 boundary="reflect")
    delay = cfg.fractional_delay_half_length
    unit = packets / np.sqrt(np.mean(np.abs(packets)**2, axis=1, keepdims=True)).clip(1e-6)
    packet_input = np.pad(unit, ((0, 0), (0, delay)))
    y, meta, _ = apply_leo_practical_channel_batch(
        packet_input, cfg, seed=policy["seed"], sample_ids=ids, session_ids=sessions,
        realization_namespace=f"shared-iq-source-U-view-{view}", receiver_seed=policy["receiver_seed"],
        normalize_input_rms=False,
    )
    if any(m["numerical_filter_latency_samples"] != delay or m["channel_equalization_applied"] for m in meta):
        raise ValueError("Expected the shared native delay convention and explicit no-EQ")
    start = 0 if keep_delay else delay
    observed = y[:, start:start + packets.shape[1]].astype(np.complex64, copy=False)
    reference = np.pad(unit, ((0, 0), (delay, 0)), mode="reflect")[:, :packets.shape[1]] if keep_delay else unit
    if observed.shape != packets.shape or not np.isfinite(observed).all():
        raise ValueError("The source Practical simulator must retain finite native IQ")
    return observed, reference


def capture_origins(rx, seed):
    """Give each source packet one aligned and one causal capture."""
    rng = np.random.default_rng(seed)
    causal = np.zeros(len(rx), dtype=bool)
    for receiver in np.unique(rx):
        rows = np.flatnonzero(rx == receiver)
        causal[rng.permutation(rows)[:len(rows) // 2]] = True
    return np.stack((causal, ~causal))


def practical_pairs(raw, row_ids, rx, assignment, sample_hz, carrier_hz, policy, release):
    if len(raw) != len(row_ids) or len(raw) != len(rx) or assignment.shape != (2, len(raw)):
        raise ValueError("Expected two Practical draws per unique source-U packet")
    observed = np.empty((2, *raw.shape), dtype=raw.dtype)
    reference = np.empty_like(observed)
    origins = capture_origins(rx, policy["capture_origin_seed"])
    jobs = []
    for view, labels in enumerate(assignment):
        for tier, scene in enumerate(policy["scenes"]):
            for causal in (False, True):
                rows = np.flatnonzero((labels == tier) & (origins[view] == causal))
                if len(rows):
                    jobs.append((view, scene, rows, causal))
    active_path = sys.path[:]
    try:
        # Spawn must import the current runner and simulator before any frozen reader archive.
        sys.path[:0] = [str(release), str(Path(release) / "code")]
        with ProcessPoolExecutor(max_workers=policy["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            draws = [(view, rows, pool.submit(practical_block, raw[rows], row_ids[rows], rx[rows],
                                            scene, view, sample_hz, carrier_hz, policy, causal))
                     for view, scene, rows, causal in jobs]
            for view, rows, result in draws:
                observed[view, rows], reference[view, rows] = result.result()
    finally:
        sys.path[:] = active_path
    return observed, reference, origins
