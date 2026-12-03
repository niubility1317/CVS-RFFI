"""One native-rate Practical source simulator parameterized in physical units."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np


def practical_block(packets, ids, sessions, scene, view, sample_hz, carrier_hz, policy):
    from leo_practical.batch import apply_leo_practical_channel_batch
    from leo_practical.channel import Config

    cfg = Config(fs_hz=sample_hz, fc_hz=carrier_hz, scenario=scene, processing_route="full",
                 mode="post_sync", equalization_enabled=False, reference_snr_db=policy["reference_snr_db"],
                 boundary="reflect")
    delay = cfg.fractional_delay_half_length
    unit = packets / np.sqrt(np.mean(np.abs(packets)**2, axis=1, keepdims=True)).clip(1e-6)
    padded = np.pad(unit, ((0, 0), (0, delay)))
    y, meta, _ = apply_leo_practical_channel_batch(
        padded, cfg, seed=policy["seed"], sample_ids=ids, session_ids=sessions,
        realization_namespace=f"shared-iq-source-U-view-{view}", receiver_seed=policy["receiver_seed"],
        normalize_input_rms=False,
    )
    if any(m["numerical_filter_latency_samples"] != delay or m["channel_equalization_applied"] for m in meta):
        raise ValueError("Expected the shared native delay convention and explicit no-EQ")
    aligned = y[:, delay:delay + packets.shape[1]].astype(np.complex64, copy=False)
    if aligned.shape != packets.shape or not np.isfinite(aligned).all():
        raise ValueError("The source Practical simulator must retain finite native IQ")
    return aligned


def practical_pairs(raw, row_ids, rx, assignment, sample_hz, carrier_hz, policy, release):
    if len(raw) != len(row_ids) or len(raw) != len(rx) or assignment.shape != (2, len(raw)):
        raise ValueError("Expected two Practical draws per unique source-U packet")
    observed = np.empty((2, *raw.shape), dtype=raw.dtype)
    jobs = [(view, scene, np.flatnonzero(labels == tier)) for view, labels in enumerate(assignment)
            for tier, scene in enumerate(policy["scenes"]) if np.any(labels == tier)]
    active_path = sys.path[:]
    try:
        # Spawn must import the current runner and simulator before any frozen reader archive.
        sys.path[:0] = [str(release), str(Path(release) / "code")]
        with ProcessPoolExecutor(max_workers=policy["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            draws = [(view, rows, pool.submit(practical_block, raw[rows], row_ids[rows], rx[rows],
                                            scene, view, sample_hz, carrier_hz, policy))
                     for view, scene, rows in jobs]
            for view, rows, result in draws:
                observed[view, rows] = result.result()
    finally:
        sys.path[:] = active_path
    return observed
