"""Score the frozen seven-view LoRa benchmark sample independently on CPU."""

import argparse
from pathlib import Path
import zipfile

import numpy as np

from experiments.cric_dura_comparison.evaluation import metrics
from experiments.cric_dura_comparison.io import read, write

from .data import CLASSES, TARGET, VIEWS, label_ids, packet_indices, recording
from .full_packet_data import LIMIT
from .w24_formal_score import paired
from .w24_observation_anchor_run import (
    CENTER_PHASE_RUN, COHERENT_PHASE_RUN, EXPANDED_RUN, LOCAL_PEER_RUN, LOCAL_PHASE_RUN, PAIRED_RUN, PEER_RUN,
    PEER_WIENER_RUN, PER_RX,
    PHASE_ANCHOR_MODE, PHASE_ANCHOR_RUN, PHASE_INCREMENT_RUN, PHASE_PAIR_RUN,
    RECOVERY_CHANNEL_RUN, REDRAW_RUN, REESTIMATE_RUN, REESTIMATED_MODE, RUN, SLOW_PHASE_RUN, SPECTRAL_RESIDUAL_RUN,
    SPLIT_AMPLITUDE_RUN,
    MULTISCALE_COMPLEX_RUN, MULTISCALE_PHASE_RUN, SIGNATURE_CHANNEL_RUN, SIGNATURE_DISTILL_RUN, SIGNATURE_PHASE_RUN,
    SOLVER_AMPLITUDE_RUN, SOLVER_RECEIVED_RUN, RECEIVED_MODES, RECEIVED_UNROLL_RUN, RECEIVED_UNROLL_MODES,
    SPECTRAL_PEER_RUN, SPECTRAL_PEER_MODES,
    RECEIVED_CONTINUATION_RUN, CONTINUATION_MODES,
    RECEIVED_BAND_MIXER_RUN, BAND_MIXER_MODES,
    RECEIVED_COMPLEMENT_RUN, COMPLEMENT_MODES,
    RECEIVED_PROXY_MARGIN_RUN, PROXY_MARGIN_MODES,
    R31_SPLIT_RUN, R31_SPLIT_MODES, R31_RELIABILITY_RUN, R31_RELIABILITY_MODES,
    R31_CONTEXT_PRIOR_RUN, R31_CONTEXT_PRIOR_MODES, R31_DIRECTION_RUN, R31_DIRECTION_MODES,
    R31_RISK_MIX_RUN, R31_RISK_MIX_MODES,
    R31_APERTURE_RUN, R31_APERTURE_BASE_RUN, R31_APERTURE_MODES,
    R31_DIRECTION_DOSE_RUN, R31_DIRECTION_DOSE_MODES, R31_NATIVE_EVIDENCE_RUN, R31_NATIVE_EVIDENCE_MODES,
    R31_PACKET_DIRECTION_RUN, R31_PACKET_DIRECTION_MODES,
    R31_NATIVE_BUDGET_RUN, R31_NATIVE_BUDGET_MODES,
    R31_SPLIT_DIRECTION_RUN, R31_SPLIT_DIRECTION_MODES,
    R31_PAIRED_PRIVATE_RUN, R31_PAIRED_PRIVATE_MODES, R31_EDGE_RUNS, R31_TRANSFER_RUNS, r31_residual_modes,
    TARGET_MODES, TARGET_SEED, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, WIENER_PHASE_RUN, WIENER_REESTIMATE_RUN, WIENER_SHAPE_RUN,
    WIENER_DIRECTION_RUN, WIENER_EXACT_PEER_RUN, WIENER_EXACT_SHAPE_RUN, WIENER_FACTORIZED_RUN,
    WIENER_BALANCED_RUN, WIENER_BAND_SUPERVISION_RUN, WIENER_CARRIER_PRIOR_RUN, WIENER_FIXED_CARRIER_PRIOR_RUN,
    WIENER_FULL_PHASE_RUN,
    WIENER_JOINT_SHAPE_RUN, WIENER_MIDDLE_PHASE_RUN, WIENER_NEAR_LADDER_RUN, WIENER_OUTER_PHASE_RUN, WIENER_PACKET_GEOMETRY_RUN,
    WIENER_PEER_SIGNAL_PRIOR_RUN, WIENER_PRIVATE_RESPONSE_RUN, WIENER_SPLIT_OUTER_PHASE_RUN,
    WIENER_SHAPE_STABLE_RUN, WIENER_SPECTRAL_DIRECTION_RUN, positions,
)


def load_prediction(root):
    state = read(root / 'target-predictions.json')
    run = state.get('run_id')
    modes = (*TARGET_MODES, REESTIMATED_MODE) if run in (REESTIMATE_RUN, WIENER_REESTIMATE_RUN) else TARGET_MODES
    if run in (PHASE_ANCHOR_RUN, SLOW_PHASE_RUN, COHERENT_PHASE_RUN, SPLIT_AMPLITUDE_RUN, PHASE_INCREMENT_RUN,
               LOCAL_PEER_RUN, PHASE_PAIR_RUN, SPECTRAL_RESIDUAL_RUN, PEER_WIENER_RUN, WIENER_PHASE_RUN,
               WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, WIENER_SHAPE_RUN, WIENER_SHAPE_STABLE_RUN,
               WIENER_EXACT_SHAPE_RUN, WIENER_EXACT_PEER_RUN, WIENER_DIRECTION_RUN, WIENER_FACTORIZED_RUN,
               WIENER_PRIVATE_RESPONSE_RUN, WIENER_JOINT_SHAPE_RUN, WIENER_BALANCED_RUN, WIENER_PACKET_GEOMETRY_RUN,
               WIENER_SPECTRAL_DIRECTION_RUN, WIENER_BAND_SUPERVISION_RUN, WIENER_CARRIER_PRIOR_RUN,
               WIENER_FIXED_CARRIER_PRIOR_RUN, WIENER_MIDDLE_PHASE_RUN, WIENER_FULL_PHASE_RUN, WIENER_OUTER_PHASE_RUN,
               WIENER_SPLIT_OUTER_PHASE_RUN, WIENER_NEAR_LADDER_RUN, WIENER_PEER_SIGNAL_PRIOR_RUN, SOLVER_AMPLITUDE_RUN,
               MULTISCALE_PHASE_RUN, SIGNATURE_PHASE_RUN, SIGNATURE_DISTILL_RUN, SIGNATURE_CHANNEL_RUN,
               RECOVERY_CHANNEL_RUN, MULTISCALE_COMPLEX_RUN, SOLVER_RECEIVED_RUN, RECEIVED_UNROLL_RUN, SPECTRAL_PEER_RUN,
               RECEIVED_CONTINUATION_RUN, RECEIVED_BAND_MIXER_RUN, RECEIVED_COMPLEMENT_RUN, RECEIVED_PROXY_MARGIN_RUN,
               R31_SPLIT_RUN, R31_RELIABILITY_RUN, R31_CONTEXT_PRIOR_RUN, R31_DIRECTION_RUN, R31_RISK_MIX_RUN,
               R31_APERTURE_RUN, R31_APERTURE_BASE_RUN, R31_DIRECTION_DOSE_RUN, R31_NATIVE_EVIDENCE_RUN,
               R31_PACKET_DIRECTION_RUN, R31_NATIVE_BUDGET_RUN, R31_SPLIT_DIRECTION_RUN, R31_PAIRED_PRIVATE_RUN,
               *R31_EDGE_RUNS.values(), *R31_TRANSFER_RUNS.values()):
        modes += (PHASE_ANCHOR_MODE,)
    if run == SOLVER_RECEIVED_RUN:
        modes += RECEIVED_MODES
    if run == RECEIVED_UNROLL_RUN:
        modes += RECEIVED_UNROLL_MODES
    if run == SPECTRAL_PEER_RUN:
        modes += SPECTRAL_PEER_MODES
    if run == RECEIVED_CONTINUATION_RUN:
        modes += CONTINUATION_MODES
    if run == RECEIVED_BAND_MIXER_RUN:
        modes += BAND_MIXER_MODES
    if run == RECEIVED_COMPLEMENT_RUN:
        modes += COMPLEMENT_MODES
    if run == RECEIVED_PROXY_MARGIN_RUN:
        modes += PROXY_MARGIN_MODES
    if run == R31_SPLIT_RUN:
        modes += R31_SPLIT_MODES
    if run == R31_RELIABILITY_RUN:
        modes += R31_RELIABILITY_MODES
    if run == R31_CONTEXT_PRIOR_RUN:
        modes += R31_CONTEXT_PRIOR_MODES
    if run == R31_DIRECTION_RUN:
        modes += R31_DIRECTION_MODES
    if run == R31_RISK_MIX_RUN:
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES)
    if run in (R31_APERTURE_RUN, R31_APERTURE_BASE_RUN):
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_APERTURE_MODES)
    if run == R31_DIRECTION_DOSE_RUN:
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_DIRECTION_DOSE_MODES)
    if run == R31_NATIVE_EVIDENCE_RUN:
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_NATIVE_EVIDENCE_MODES)
    if run == R31_PACKET_DIRECTION_RUN:
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_PACKET_DIRECTION_MODES)
    if run == R31_NATIVE_BUDGET_RUN:
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_NATIVE_BUDGET_MODES)
    if run == R31_SPLIT_DIRECTION_RUN:
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_SPLIT_DIRECTION_MODES)
    if run == R31_PAIRED_PRIVATE_RUN:
        modes += (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_PAIRED_PRIVATE_MODES)
    for arm, edge_run in R31_EDGE_RUNS.items():
        if run == edge_run:
            modes += r31_residual_modes({'r31_edge_context': arm})
    for arm, transfer_run in R31_TRANSFER_RUNS.items():
        if run == transfer_run:
            modes += r31_residual_modes({'r31_native_transfer': arm})
    expected = dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET), views=list(VIEWS),
                    modes=list(modes), per_receiver=PER_RX, population_per_receiver=LIMIT,
                    sample_seed=TARGET_SEED, truth_reads=0)
    if run not in (RUN, PAIRED_RUN, PEER_RUN, REESTIMATE_RUN, EXPANDED_RUN, REDRAW_RUN, CENTER_PHASE_RUN,
                   PHASE_ANCHOR_RUN, LOCAL_PHASE_RUN, SLOW_PHASE_RUN, COHERENT_PHASE_RUN, SPLIT_AMPLITUDE_RUN,
                   PHASE_INCREMENT_RUN, LOCAL_PEER_RUN, PHASE_PAIR_RUN, SPECTRAL_RESIDUAL_RUN, PEER_WIENER_RUN,
                   WIENER_PHASE_RUN, WIENER_REESTIMATE_RUN, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN,
                   WIENER_SHAPE_RUN, WIENER_SHAPE_STABLE_RUN, WIENER_EXACT_SHAPE_RUN, WIENER_EXACT_PEER_RUN,
                   WIENER_DIRECTION_RUN, WIENER_FACTORIZED_RUN, WIENER_PRIVATE_RESPONSE_RUN, WIENER_JOINT_SHAPE_RUN,
                   WIENER_BALANCED_RUN, WIENER_PACKET_GEOMETRY_RUN, WIENER_SPECTRAL_DIRECTION_RUN,
                   WIENER_BAND_SUPERVISION_RUN, WIENER_CARRIER_PRIOR_RUN, WIENER_FIXED_CARRIER_PRIOR_RUN,
                   WIENER_MIDDLE_PHASE_RUN, WIENER_FULL_PHASE_RUN, WIENER_OUTER_PHASE_RUN,
                   WIENER_SPLIT_OUTER_PHASE_RUN, WIENER_NEAR_LADDER_RUN, WIENER_PEER_SIGNAL_PRIOR_RUN,
                   SOLVER_AMPLITUDE_RUN, MULTISCALE_PHASE_RUN, SIGNATURE_PHASE_RUN, SIGNATURE_DISTILL_RUN,
                   SIGNATURE_CHANNEL_RUN, RECOVERY_CHANNEL_RUN, MULTISCALE_COMPLEX_RUN, SOLVER_RECEIVED_RUN,
                   RECEIVED_UNROLL_RUN, SPECTRAL_PEER_RUN, RECEIVED_CONTINUATION_RUN, RECEIVED_BAND_MIXER_RUN,
                   RECEIVED_COMPLEMENT_RUN, RECEIVED_PROXY_MARGIN_RUN, R31_SPLIT_RUN, R31_RELIABILITY_RUN,
                   R31_CONTEXT_PRIOR_RUN, R31_DIRECTION_RUN, R31_RISK_MIX_RUN,
                   R31_APERTURE_RUN, R31_APERTURE_BASE_RUN, R31_DIRECTION_DOSE_RUN, R31_NATIVE_EVIDENCE_RUN,
                   R31_PACKET_DIRECTION_RUN, R31_NATIVE_BUDGET_RUN, R31_SPLIT_DIRECTION_RUN, R31_PAIRED_PRIVATE_RUN,
                   *R31_EDGE_RUNS.values(), *R31_TRANSFER_RUNS.values()) or any(
        state.get(k) != v for k, v in expected.items()
    ):
        raise ValueError('Complete registered target prediction metadata is required before truth access')
    activity = np.asarray(state['activity'])
    with np.load(root / 'target-predictions.npz', allow_pickle=False) as archive:
        decisions, selected = archive['decisions'].copy(), archive['positions'].copy()
    if (decisions.shape != (len(TARGET), len(VIEWS), len(modes), PER_RX)
            or decisions.dtype != np.int16 or np.any((decisions < 0) | (decisions >= len(CLASSES)))
            or selected.shape != (len(TARGET), PER_RX) or selected.dtype.kind not in 'iu'
            or not all(np.array_equal(row, positions(i, LIMIT)) for i, row in enumerate(selected))
            or activity.shape != (len(TARGET), len(VIEWS)) or activity.dtype.kind not in 'iu'
            or np.any((activity < 0) | (activity > PER_RX))
            or np.any((decisions[:, :, 1:] != decisions[:, :, :1]).sum(-1) > activity[:, :, None])):
        raise ValueError('Incomplete target predictions, physical IDs, or pass-through coverage')
    return decisions, selected, activity, run, modes


def score(root, truth_archive):
    decisions, selected, activity, run, names = load_prediction(root)
    truth = []
    with zipfile.ZipFile(truth_archive) as handle:
        for i, rx in enumerate(TARGET):
            with recording(handle, f'{rx}_test.h5', root) as capture:
                truth.append(label_ids(capture, LIMIT)[packet_indices(LIMIT, i)[selected[i]]])
    truth = np.stack(truth)
    label = truth.ravel()
    hits = decisions == truth[:, None, None, :]
    modes = {}
    for i, mode in enumerate(names):
        scenes = {}
        for j, scene in enumerate(VIEWS):
            view = decisions[:, j, i, :].ravel()
            summary = metrics(label, view, len(CLASSES))
            summary['correct'] = int(hits[:, j, i, :].sum())
            summary['by_receiver'] = dict(zip(TARGET, hits[:, j, i, :].sum(-1).tolist(), strict=True))
            summary['by_tx'] = {str(tx): dict(count=int((label == k).sum()), correct=int(((label == k) & (view == k)).sum()))
                                for k, tx in enumerate(CLASSES)}
            scenes[scene] = summary
        modes[mode] = dict(by_scene=scenes, six_correct=int(hits[:, 1:, i, :].sum()))
    seed = 2026092702
    comparisons = {}
    for i in range(1, len(names)):
        for j in range(i):
            delta = hits[:, :, i, :].astype(np.int16) - hits[:, :, j, :]
            comparisons[f'{names[i]}_vs_{names[j]}'] = paired(delta[:, :, None, :], (seed,))[str(seed)]
    write(root / 'target-scores.json', dict(status='ANALYZED', run_id=run, truth_last=True,
          per_receiver=PER_RX, n_physical=int(truth.size), model_seed=seed, scores=modes,
          contrasts=comparisons, active_by_scene=dict(zip(VIEWS, activity.sum(0).tolist(), strict=True))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('truth_archive', type=Path)
    args = parser.parse_args()
    score(args.root, args.truth_archive)
