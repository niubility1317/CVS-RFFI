"""Fit the chirp-frame LoRa residual and evaluate bounded DURA updates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path, PurePosixPath
import sys

import numpy as np
import torch
from torch.nn import functional as F

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_restoration.models import complex_iq, pair

from .data import TARGET
from .full_packet_views import native, source_contract, source_role, target_contract
from .w24_multiscale_phase import MultiscalePhaseResidual
from .runner import activate
from .w24_factor_audit import AUG_RUN, load_classifier, panel, score_source, trace_components
from .w24_native_full import DATA_RUN, EDGE, SOURCE, VIEWS, W24_RUN, channel_job
from .w24_native_training import DURA_RUN, dura_model
from .w24_observation_residual import (
    ChirpObservationResidual, LocalPeerSlowPhaseObservationResidual, LocalPhaseObservationResidual,
    PeerChirpObservationResidual, PeerSlowPhaseObservationResidual, PeerWienerObservationResidual,
    SlowPhaseObservationResidual, SpectralObservationResidual,
    SplitObservationResidual, WienerBalancedDirectionRefinement, WienerCarrierPriorRefinement,
    WienerComplexRefinement, WienerDirectionCalibratedRefinement,
    WienerFactorizedShapeRefinement, WienerJointShapeRefinement, WienerNearPhaseRefinement, WienerOuterPhaseRefinement,
    WienerPeerShapeRefinement,
    WienerPhaseDirectionRefinement, WienerPrivateResponseRefinement, WienerSplitOuterPhaseRefinement,
    WienerShapeRefinement, WienerSlowPhaseRefinement, WienerSpectralDirectionRefinement,
    anchor_projection, anchored_unroll, keep_low_noise,
    observation_context, offband_power, phase_preserving_projection,
)
from .w24_observation_residual_source import (
    BATCH, DEVICE, FIRST_NOISY_UPDATE, MODES as OLD_MODES, PER_VIEW, RUN as OLD_RUN, SEED, STEPS,
    TRAIN_NAMESPACE, WAVEFORM_NAMESPACE, as_iq, class_ids, components, dispatch, select_training_panel,
)
from .w24_packet_reconstruction import source_tools
from .w24_peer_signal_prior import WienerPeerSignalPrior
from .w24_r31_blind_prior import BLIND_ARMS, BLIND_MODES, BLIND_PARENT
from .w24_r31_aperture_writeback import WRITEBACK_ARM, WRITEBACK_MODES, WRITEBACK_RUN
from .w24_r31_aperture_fusion import FUSION_GPUS, FUSION_MODES, FUSION_RUNS
from .w24_r31_consensus import CONSENSUS_ARMS, CONSENSUS_MODES, CONSENSUS_PARENT
from .w24_r31_delta_phase import DELTA_PHASE_GPUS, DELTA_PHASE_MODES, DELTA_PHASE_RUNS
from .w24_r31_visible_residual import (
    CALIBRATION_ARMS, GUARD_ARM, TASK_VISIBLE_GPUS, TASK_VISIBLE_RUNS, VISIBLE_GPUS, VISIBLE_MODES,
    VISIBLE_NOISE_ARM, VISIBLE_RUNS,
)
from .w24_r31_direction_metric import DIRECTION_METRIC_ARMS, DIRECTION_METRIC_MODES, REPEAT_ARM, WAVE_ARM
from .w24_r31_direction_ranking import RANKING_GPUS, RANKING_RUNS
from .w24_r31_joint_moments import CROSSED_ARM, INDEPENDENT_ARM, MOMENT_ARMS, MOMENT_MODES
from .w24_r31_local_signature import (
    LOCAL_SIGNATURE_ARM, LOCAL_SIGNATURE_MODES, LOCAL_SIGNATURE_RUN,
    PHYSICAL_DIRECTION_ARM, PHYSICAL_DIRECTION_MODES, PHYSICAL_DIRECTION_RUN,
)
from .w24_r31_signed_coordinates import COORDINATE_ARMS, COORDINATE_GPUS
from .w24_solver_amplitude import (
    amplitude_features, amplitude_mix, mix_received_update, optimal_amplitude_weight, project_received_update,
)
from .w24_source_signature import SIGNATURE_STEPS
from .w24_wide_transfer import TRAIN_RUN


FIT_RUN = '20261207-phase1-lora-dura-observation-anchor-s2026120773-r01'
RUN = FIT_RUN.removesuffix('r01') + 'r02'
PAIRED_RUN = '20261207-phase1-lora-dura-observation-paired-identity-s2026120773-r01'
PEER_RUN = '20261207-phase1-lora-dura-observation-peer-reference-s2026120773-r01'
REESTIMATE_RUN = '20261207-phase1-lora-dura-observation-reestimate-s2026120773-r01'
EXPANDED_RUN = '20261207-phase1-lora-dura-observation-peer-expanded-s2026120773-r01'
REDRAW_RUN = '20261207-phase1-lora-dura-observation-noise-redraw-s2026120773-r01'
CENTER_PHASE_RUN = '20261207-phase1-lora-dura-observation-center-phase-s2026120773-r01'
PHASE_ANCHOR_RUN = '20261207-phase1-lora-dura-observation-phase-anchor-s2026120773-r01'
LOCAL_PHASE_RUN = '20261207-phase1-lora-dura-observation-local-phase-s2026120773-r01'
SLOW_PHASE_RUN = '20261207-phase1-lora-dura-observation-slow-phase-s2026120773-r01'
COHERENT_PHASE_RUN = '20261207-phase1-lora-dura-observation-coherent-phase-s2026120773-r01'
SPLIT_AMPLITUDE_RUN = '20261207-phase1-lora-dura-observation-split-amplitude-s2026120773-r01'
PHASE_INCREMENT_RUN = '20261207-phase1-lora-dura-observation-phase-increment-s2026120773-r01'
LOCAL_PEER_RUN = '20261207-phase1-lora-dura-observation-local-peer-s2026120773-r01'
PHASE_PAIR_RUN = '20261207-phase1-lora-dura-observation-phase-pair-s2026120773-r01'
SPECTRAL_RESIDUAL_RUN = '20261207-phase1-lora-dura-observation-spectral-residual-s2026120773-r01'
PEER_WIENER_RUN = '20261208-phase1-lora-dura-observation-peer-wiener-s2026120773-r01'
WIENER_PHASE_RUN = '20261208-phase1-lora-dura-observation-wiener-slow-phase-s2026120773-r01'
WIENER_REESTIMATE_RUN = '20261208-phase1-lora-dura-observation-wiener-reestimate-s2026120773-r01'
WIENER_COMPLEX_RUN = '20261208-phase1-lora-dura-observation-wiener-complex-s2026120773-r01'
WIENER_DEBIAS_RUN = '20261208-phase1-lora-dura-observation-wiener-debias-s2026120773-r01'
WIENER_SHAPE_RUN = '20261208-phase1-lora-dura-observation-wiener-local-shape-s2026120773-r01'
WIENER_SHAPE_STABLE_RUN = '20261208-phase1-lora-dura-observation-wiener-shape-consistency-s2026120773-r01'
WIENER_EXACT_SHAPE_RUN = '20261208-phase1-lora-dura-observation-wiener-exact-shape-s2026120773-r01'
WIENER_EXACT_PEER_RUN = '20261208-phase1-lora-dura-observation-wiener-exact-peer-s2026120773-r01'
WIENER_DIRECTION_RUN = '20261208-phase1-lora-dura-observation-wiener-direction-calibrated-s2026120773-r01'
WIENER_FACTORIZED_RUN = '20261208-phase1-lora-dura-observation-wiener-factorized-shape-s2026120773-r01'
WIENER_PRIVATE_RESPONSE_RUN = '20261208-phase1-lora-dura-observation-wiener-private-response-s2026120773-r01'
WIENER_JOINT_SHAPE_RUN = '20261208-phase1-lora-dura-observation-wiener-joint-shape-s2026120773-r01'
WIENER_BALANCED_RUN = '20261208-phase1-lora-dura-observation-wiener-balanced-direction-s2026120773-r01'
WIENER_PACKET_GEOMETRY_RUN = '20261208-phase1-lora-dura-observation-wiener-packet-geometry-s2026120773-r01'
WIENER_SPECTRAL_DIRECTION_RUN = '20261208-phase1-lora-dura-observation-wiener-spectral-direction-s2026120773-r01'
WIENER_BAND_SUPERVISION_RUN = '20261208-phase1-lora-dura-observation-wiener-band-supervision-s2026120773-r01'
WIENER_CARRIER_PRIOR_RUN = '20261208-phase1-lora-dura-observation-wiener-carrier-prior-s2026120773-r01'
WIENER_FIXED_CARRIER_PRIOR_RUN = '20261208-phase1-lora-dura-observation-wiener-fixed-carrier-prior-s2026120773-r01'
WIENER_MIDDLE_PHASE_RUN = '20261208-phase1-lora-dura-observation-wiener-middle-phase-s2026120773-r01'
WIENER_FULL_PHASE_RUN = '20261208-phase1-lora-dura-observation-wiener-full-phase-s2026120773-r01'
WIENER_OUTER_PHASE_RUN = '20261208-phase1-lora-dura-observation-wiener-outer-phase-s2026120773-r01'
WIENER_SPLIT_OUTER_PHASE_RUN = '20261208-phase1-lora-dura-observation-wiener-split-outer-phase-s2026120773-r01'
WIENER_NEAR_LADDER_RUN = '20261208-phase1-lora-dura-observation-wiener-near-noise-ladder-s2026120773-r01'
WIENER_PEER_SIGNAL_PRIOR_RUN = '20261208-phase1-lora-dura-observation-wiener-peer-signal-prior-s2026120773-r01'
SOLVER_AMPLITUDE_RUN = '20261208-phase1-lora-dura-solver-amplitude-gate-s2026120773-r01'
SOLVER_RECEIVED_RUN = '20261208-phase1-lora-dura-solver-received-gate-s2026120773-r01'
RECEIVED_UNROLL_RUN = '20261208-phase1-lora-dura-received-unroll-s2026120773-r01'
SPECTRAL_PEER_RUN = '20261208-phase1-lora-dura-received-spectral-peer-s2026120773-r01'
RECEIVED_CONTINUATION_RUN = '20261208-phase1-lora-dura-received-continuation-s2026120773-r01'
RECEIVED_BAND_MIXER_RUN = '20261208-phase1-lora-dura-received-band-mixer-s2026120773-r01'
RECEIVED_COMPLEMENT_RUN = '20261208-phase1-lora-dura-received-complement-s2026120773-r01'
RECEIVED_PROXY_MARGIN_RUN = '20261208-phase1-lora-dura-received-proxy-margin-s2026120773-r01'
R31_SPLIT_RUN = '20261208-phase1-lora-dura-r31-residual-split-s2026120773-r02'
R31_RELIABILITY_RUN = '20261208-phase1-lora-dura-r31-residual-reliability-s2026120773-r02'
R31_CONTEXT_PRIOR_RUN = '20261208-phase1-lora-dura-r31-context-prior-s2026120773-r01'
R31_DIRECTION_RUN = '20261208-phase1-lora-dura-r31-local-direction-s2026120773-r01'
R31_RISK_MIX_RUN = '20261208-phase1-lora-dura-r31-risk-mix-s2026120773-r01'
R31_APERTURE_RUN = '20261208-phase1-lora-dura-r31-aperture-complement-s2026120773-r01'
R31_APERTURE_BASE_RUN = '20261208-phase1-lora-dura-r31-w24-complement-anchor-s2026120773-r01'
R31_DIRECTION_DOSE_RUN = '20261208-phase1-lora-dura-r31-direction-dose-s2026120773-r01'
R31_NATIVE_EVIDENCE_RUN = '20261208-phase1-lora-dura-r31-native-evidence-s2026120773-r01'
R31_PACKET_DIRECTION_RUN = '20261208-phase1-lora-dura-r31-packet-direction-s2026120773-r01'
R31_NATIVE_BUDGET_RUN = '20261208-phase1-lora-dura-r31-native-budget-s2026120773-r01'
R31_SPLIT_DIRECTION_RUN = '20261208-phase1-lora-dura-r31-split-direction-s2026120773-r01'
R31_PAIRED_PRIVATE_RUN = '20261208-phase1-lora-dura-r31-paired-private-s2026120773-r01'
R31_EDGE_RUNS = {
    'edge_only': '20261208-phase1-lora-dura-r31-edge-only-s2026120773-r01',
    'edge_context': '20261208-phase1-lora-dura-r31-edge-context-s2026120773-r01',
    'edge_context_calibrated': '20261208-phase1-lora-dura-r31-edge-context-calibrated-s2026120773-r01',
    'edge_context_direct': '20261208-phase1-lora-dura-r31-edge-context-direct-s2026120773-r01',
}
R31_CANDIDATE_MIX_ARM = 'native_candidate_mix'
R31_TRANSFER_RUNS = {
    'native_local': '20261208-phase1-lora-dura-r31-native-local-transfer-s2026120773-r01',
    'native_peer': '20261208-phase1-lora-dura-r31-native-peer-transfer-s2026120773-r01',
    'native_open': '20261208-phase1-lora-dura-r31-native-open-transfer-s2026120773-r01',
    'native_phase_closure': '20261208-phase1-lora-dura-r31-native-phase-closure-s2026120773-r01',
    'native_relative_envelope': '20261208-phase1-lora-dura-r31-native-relative-envelope-s2026120773-r01',
    'native_exact_endpoint': '20261208-phase1-lora-dura-r31-native-exact-endpoint-s2026120773-r01',
    'native_coverage_receiver': '20261208-phase1-lora-dura-r31-native-coverage-receiver-s2026120773-r01',
    'native_coverage_propagation': '20261208-phase1-lora-dura-r31-native-coverage-propagation-s2026120773-r01',
    'native_coverage_joint': '20261208-phase1-lora-dura-r31-native-coverage-joint-s2026120773-r01',
    'native_unroll_diagonal': '20261208-phase1-lora-dura-r31-native-unroll-diagonal-s2026120773-r02',
    'native_unroll_coupled': '20261208-phase1-lora-dura-r31-native-unroll-coupled-s2026120773-r01',
    'native_signal_augmentation': '20261208-phase1-lora-dura-r31-native-signal-augmentation-s2026120773-r01',
    'native_signal_response': '20261208-phase1-lora-dura-r31-native-signal-response-s2026120773-r01',
    'native_recorded_augmentation': '20261208-phase1-lora-dura-r31-native-recorded-augmentation-s2026120773-r01',
    'native_recorded_response': '20261208-phase1-lora-dura-r31-native-recorded-response-s2026120773-r01',
    'native_recorded_crossed': '20261208-phase1-lora-dura-r31-native-recorded-crossed-s2026120773-r01',
    'native_long_training': '20261209-phase1-lora-dura-r31-native-long-training-s2026120773-r01',
    'native_large_panel': '20261209-phase1-lora-dura-r31-native-large-panel-s2026120773-r01',
    'native_large_noise_levels': '20261209-phase1-lora-dura-r31-native-large-noise-levels-s2026120773-r01',
    'native_peer_scalar': '20261209-phase1-lora-dura-r31-native-peer-scalar-s2026120773-r01',
    'native_peer_fir': '20261209-phase1-lora-dura-r31-native-peer-fir-s2026120773-r01',
    'native_peer_legacy': '20261209-phase1-lora-dura-r31-native-peer-legacy-s2026120773-r01',
    'native_noise_cross_aug': '20261209-phase1-lora-dura-r31-native-noise-cross-aug-s2026120773-r01',
    'native_noise_cross_full': '20261209-phase1-lora-dura-r31-native-noise-cross-full-s2026120773-r01',
    'native_noise_cross_untouched': '20261209-phase1-lora-dura-r31-native-noise-cross-untouched-s2026120773-r01',
    'native_noise_cross_dual_band': '20261209-phase1-lora-dura-r31-native-noise-cross-dual-band-s2026120773-r01',
    'native_trajectory_rollout': '20261209-phase1-lora-dura-r31-native-trajectory-rollout-s2026120773-r01',
    'native_trajectory_replay': '20261209-phase1-lora-dura-r31-native-trajectory-replay-s2026120773-r01',
    'native_tangent_preserve': '20261209-phase1-lora-dura-r31-native-tangent-preserve-s2026120773-r01',
    'native_tangent_estimate': '20261209-phase1-lora-dura-r31-native-tangent-estimate-s2026120773-r01',
    'native_noise_law_scalar': '20261209-phase1-lora-dura-r31-native-noise-law-scalar-s2026120773-r01',
    'native_noise_law_improper': '20261209-phase1-lora-dura-r31-native-noise-law-improper-s2026120773-r01',
    'native_wavelet_shape': '20261209-phase1-lora-dura-r31-native-wavelet-shape-s2026120773-r01',
    'native_wavelet_detail': '20261209-phase1-lora-dura-r31-native-wavelet-detail-s2026120773-r01',
    'native_wavelet_reliability': '20261209-phase1-lora-dura-r31-native-wavelet-reliability-s2026120773-r01',
    'native_joint_direct': '20261209-phase1-lora-dura-r31-native-joint-direct-s2026120773-r01',
    'native_joint_precision': '20261209-phase1-lora-dura-r31-native-joint-precision-s2026120773-r01',
    'native_local_direction_bank': '20261209-phase1-lora-dura-r31-native-local-direction-bank-s2026120773-r01',
    'native_local_direction_free': '20261209-phase1-lora-dura-r31-native-local-direction-free-s2026120773-r01',
    'native_regional_direction': '20261209-phase1-lora-dura-r31-native-regional-direction-s2026120773-r01',
    'native_regional_direction_balanced': '20261209-phase1-lora-dura-r31-native-regional-direction-balanced-s2026120773-r01',
    'native_boundary_direct': '20261209-phase1-lora-dura-r31-native-boundary-direct-s2026120773-r01',
    'native_boundary_paired': '20261209-phase1-lora-dura-r31-native-boundary-paired-s2026120773-r01',
    'native_boundary_oracle_supervision': '20261209-phase1-lora-dura-r31-native-boundary-oracle-supervision-s2026120773-r01',
    'native_packet_spectral': '20261209-phase1-lora-dura-r31-native-packet-spectral-s2026120773-r01',
    'native_packet_spectral_noise': '20261209-phase1-lora-dura-r31-native-packet-spectral-noise-s2026120773-r01',
    'native_spectral_fixed_dose': '20261209-phase1-lora-dura-r31-spectral-fixed-dose-s2026120773-r01',
    'native_spectral_fixed_dose_structure': '20261209-phase1-lora-dura-r31-spectral-fixed-dose-structure-s2026120773-r01',
    'native_spectral_bias_direct': '20261209-phase1-lora-dura-r31-spectral-bias-direct-s2026120773-r01',
    'native_spectral_bias_redraw': '20261209-phase1-lora-dura-r31-spectral-bias-redraw-s2026120773-r01',
    'native_spectral_bias_mean': '20261209-phase1-lora-dura-r31-spectral-bias-mean8-s2026120773-r01',
    'native_spectral_bias_mean_private': '20261209-phase1-lora-dura-r31-spectral-bias-mean8-private-s2026120773-r01',
    'native_dose_refinement': '20261209-phase1-lora-dura-r31-dose-refinement-s2026120773-r01',
    **CONSENSUS_ARMS,
    **BLIND_ARMS,
    **MOMENT_ARMS,
    **DIRECTION_METRIC_ARMS,
    WRITEBACK_ARM: WRITEBACK_RUN,
    LOCAL_SIGNATURE_ARM: LOCAL_SIGNATURE_RUN,
    PHYSICAL_DIRECTION_ARM: PHYSICAL_DIRECTION_RUN,
    **COORDINATE_ARMS,
    **FUSION_RUNS,
    **RANKING_RUNS,
    **DELTA_PHASE_RUNS,
    **VISIBLE_RUNS,
    **TASK_VISIBLE_RUNS,
    R31_CANDIDATE_MIX_ARM: '20261209-phase1-lora-dura-r31-candidate-mix-s2026120773-r01',
}
MULTISCALE_PHASE_RUN = '20261208-phase1-lora-dura-observation-multiscale-phase-s2026120773-r01'
SIGNATURE_PHASE_RUN = '20261208-phase1-lora-dura-observation-signature-phase-s2026120773-r01'
SIGNATURE_DISTILL_RUN = '20261208-phase1-lora-dura-observation-signature-distill-s2026120773-r01'
SIGNATURE_CHANNEL_RUN = '20261208-phase1-lora-dura-observation-signature-channel-s2026120773-r01'
RECOVERY_CHANNEL_RUN = '20261208-phase1-lora-dura-observation-recovery-channel-s2026120773-r01'
MULTISCALE_COMPLEX_RUN = '20261208-phase1-lora-dura-observation-multiscale-complex-s2026120773-r01'
EXPANSION = 4
TARGET_SEED, PER_RX = 2026120761, 32
CAL_PER_RX, CLEAN_QUANTILE = 120, .995
MODES = (*OLD_MODES, 'chirp_noise_only', 'chirp_unbounded', 'chirp_anchored', 'exact_noise_anchored')
TARGET_MODES = ('direct', 'chirp_noise_only', 'chirp_anchored')
REESTIMATED_MODE = 'reestimated_anchor'
PHASE_ANCHOR_MODE = 'phase_anchored'
EXACT_PHASE_ANCHOR_MODE = 'exact_noise_phase_anchored'
SOLVER_SOURCE_MODES = ('amplitude_oracle', 'exact_noise_amplitude_gated')
RECEIVED_MODES = ('received_projected', 'received_gated')
RECEIVED_SOURCE_MODES = (*RECEIVED_MODES, 'exact_noise_received_gated')
RECEIVED_UNROLL_MODES = ('received_stage1', 'received_stage2')
RECEIVED_UNROLL_SOURCE_MODES = (*RECEIVED_UNROLL_MODES, 'exact_noise_received_stage2')
SPECTRAL_PEER_MODES = ('spectral_private', 'spectral_joint')
SPECTRAL_PEER_SOURCE_MODES = (*SPECTRAL_PEER_MODES, 'exact_noise_spectral_joint')
CONTINUATION_MODES = ('continuation_direct', 'continuation_four')
CONTINUATION_SOURCE_MODES = (*CONTINUATION_MODES, 'exact_noise_continuation_four')
BAND_MIXER_MODES = ('band_mix_shared', 'band_mix_local')
BAND_MIXER_SOURCE_MODES = (*BAND_MIXER_MODES, 'exact_noise_band_mix_local')
COMPLEMENT_MODES = ('complement_outside', 'complement_full')
COMPLEMENT_SOURCE_MODES = (*COMPLEMENT_MODES, 'exact_noise_complement_full')
PROXY_MARGIN_MODES = ('proxy_margin_waveform', 'proxy_margin_signed')
PROXY_MARGIN_SOURCE_MODES = (*PROXY_MARGIN_MODES, 'exact_noise_proxy_margin_signed')
R31_SPLIT_MODES = ('r31_split_control', 'r31_repeatable_only', 'r31_split_total')
R31_RELIABILITY_MODES = ('r31_reliable_repeatable', 'r31_reliable_total')
R31_CONTEXT_PRIOR_MODES = ('r31_full_signal_prior', 'r31_masked_signal_prior')
R31_DIRECTION_MODES = ('r31_direction_waveform', 'r31_local_direction', 'r31_local_direction_increment')
R31_RISK_MIX_MODES = ('r31_packet_risk_mix', 'r31_window_risk_mix')
R31_APERTURE_MODES = ('r31_w24_full', 'r31_w24_complement')
R31_DIRECTION_DOSE_MODES = ('r31_dose_waveform', 'r31_dose_feasible', 'r31_dose_outside')
R31_NATIVE_EVIDENCE_MODES = ('r31_native_power', 'r31_native_signed')
R31_PACKET_DIRECTION_MODES = ('r31_packet_local', 'r31_packet_joint')
R31_NATIVE_BUDGET_MODES = ('r31_native_budget_local', 'r31_native_budget_joint')
R31_SPLIT_DIRECTION_MODES = ('r31_split_control', 'r31_split_balanced', 'r31_split_private')
R31_PAIRED_PRIVATE_MODES = ('r31_redraw_single', 'r31_redraw_pair')
CONTRASTS = (
    ('chirp_anchored', 'direct'), ('chirp_anchored', 'residual_r17'),
    ('chirp_anchored', 'chirp_noise_only'), ('chirp_anchored', 'chirp_unbounded'),
    ('chirp_noise_only', 'noise_only'), ('exact_noise_anchored', 'exact_noise_r17'),
)


def aperture_risk(frontend, estimate, target):
    error = estimate - target
    full = error.abs().square().mean(-1) / target.abs().square().mean(-1).clamp_min(.05)
    visible_error, visible_target = (frontend.aperture(x).flatten(1).abs().square().mean(-1)
                                     for x in (error, target))
    return (full + 2. * visible_error / visible_target.clamp_min(.01)).mean()


def matched_identity_risk(frontend, quiet_edit):
    """Quiet means the same receive operator with zero simulated additive noise."""
    return aperture_risk(frontend, quiet_edit, torch.zeros_like(quiet_edit))


def phase_increment_risk(direction, reference_direction, weight):
    """Compare W24 center phase changes at short, medium and longer lags."""
    risks = []
    for lag in (1, 9, 36):
        observed = direction[..., lag:] * direction[..., :-lag].conj()
        expected = reference_direction[..., lag:] * reference_direction[..., :-lag].conj()
        pair_weight = weight[..., lag:] * weight[..., :-lag]
        risks.append((pair_weight * (observed - expected).abs().square()).mean())
    return torch.stack(risks).mean()


def aperture_phase_coordinates(reference, *values):
    amplitude = reference.abs()
    floor = .05 * amplitude.square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12).sqrt()
    weight = (amplitude / floor).clamp_max(1.).square()
    reference_direction = reference / amplitude.clamp_min(floor)
    directions = tuple(value / value.abs().clamp_min(floor) for value in values)
    return reference_direction, directions, weight


def center_phase_coordinates(frontend, reference, *waveforms):
    values = (frontend.aperture(x)[..., :-2 * EDGE] for x in (reference, *waveforms))
    return aperture_phase_coordinates(*values)


def slow_wiener_phase_risk(frontend, corrected, baseline, reference):
    baseline, reference, corrected = (frontend.aperture(x)[..., :-2 * EDGE]
                                      for x in (baseline, reference, corrected))
    pairwise = pair((reference * baseline.conj()).flatten(0, 1))
    smoothed = F.avg_pool1d(F.pad(pairwise, (4, 4), mode='replicate'), 9, stride=1)
    rotation = complex_iq(smoothed).reshape_as(baseline)
    magnitude = rotation.abs()
    rotation = torch.where(magnitude > 1e-8, rotation / magnitude.clamp_min(1e-8), 1.)
    desired, (direction,), weight = aperture_phase_coordinates(baseline * rotation, corrected)
    return (weight * (direction - desired).abs().square()).mean()


def center_magnitude_risk(frontend, corrected, reference):
    magnitude, expected = (frontend.aperture(x)[..., :-2 * EDGE].abs() for x in (corrected, reference))
    floor = .05 * expected.square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12).sqrt()
    return F.smooth_l1_loss((magnitude + floor).log(), (expected + floor).log())


def center_phase_risk(frontend, corrected, reference, *, use_increments=False):
    """Compare complex directions in W24's center points with a quiet-sample floor."""
    reference_direction, (direction,), weight = center_phase_coordinates(frontend, reference, corrected)
    absolute_risk = (weight * (direction - reference_direction).abs().square()).mean()
    if use_increments:
        return absolute_risk + phase_increment_risk(direction, reference_direction, weight)
    return absolute_risk


def paired_center_phase_risk(frontend, first, second, reference, scale_ratio):
    quiet, (left, right), weight = center_phase_coordinates(frontend, reference, first, second * scale_ratio)
    supervised = (left - quiet).abs().square() + (right - quiet).abs().square()
    agreement = (left - right).abs().square()
    return (weight * (supervised + .5 * agreement)).mean()


def paired_noise_risk(frontend, first, second, target_first, target_second, scale_ratio):
    """Match perturbations between observations sharing a signal and receiver."""
    primary = aperture_risk(frontend, first, target_first)
    secondary = aperture_risk(frontend, second, target_second)
    difference = aperture_risk(frontend, first - scale_ratio * second,
                               target_first - scale_ratio * target_second)
    return .5 * (primary + secondary + difference)


def fit_observations(namespace, scene, packet, *, redraw):
    if not redraw:
        return components(namespace, scene, packet)
    identity, receiver, raw = packet
    if scene == 'clean':
        return raw, raw, raw
    received, signal, _, other = trace_components(raw, scene, receiver, identity, namespace, redraw=True)
    return received, signal.astype(np.complex64), other


def bind_redraw_simulator(release_root):
    from .packet_physics import channel, hardware

    # This dedicated fit process first records a legacy replay, then enables operator traces.
    code = Path(release_root).resolve() / 'code'
    for name in tuple(sys.modules):
        if name == 'leo_practical' or name.startswith('leo_practical.'):
            del sys.modules[name]
    channel.cache_clear()
    hardware.cache_clear()
    sys.path.insert(0, str(code))
    from leo_practical import channel as simulator

    if Path(simulator.__file__).resolve() != code / 'leo_practical' / 'channel.py':
        raise ValueError('Noise redraw requires the committed operator-capable simulator')


def calibration_rows(rx, fit_panel):
    available = np.ones(len(rx), dtype=bool)
    available[fit_panel.ravel()] = False
    rng = np.random.default_rng(SEED + 2)
    return np.concatenate([rng.choice(np.flatnonzero((rx == name) & available), CAL_PER_RX, replace=False)
                           for name in SOURCE])


def calibrate(data, rx, fit_panel):
    rows = calibration_rows(rx, fit_panel)
    scores = []
    for indices in np.array_split(rows, len(rows) // BATCH + 1):
        raw = as_iq(data[indices])
        scores.append(offband_power(raw / raw.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()))
    threshold = torch.quantile(torch.cat(scores), CLEAN_QUANTILE)
    return float(threshold), len(rows)


def debias_parent(rt, contract):
    parent_rt = dict(run_root=rt['run_root'], fit_root=rt['wiener_complex_fit_root'],
                     wiener_phase_fit_root=rt['wiener_phase_fit_root'], wiener_fit_root=rt['wiener_fit_root'],
                     wiener_complex=True, paired_identity=True, peer_reference=True, expanded_peer=True, center_phase=True)
    return frozen_head(parent_rt, contract)


def shape_parent(rt, contract):
    parent_rt = {key: rt[key] for key in ('run_root', 'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')}
    parent_rt.update(fit_root=rt['wiener_debias_fit_root'], wiener_debias=True, paired_identity=True,
                     peer_reference=True, expanded_peer=True, center_phase=True, noise_redraw=True)
    return frozen_head(parent_rt, contract)


def exact_shape_parent(rt, contract):
    keys = ('run_root', 'wiener_debias_fit_root', 'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')
    parent_rt = {key: rt[key] for key in keys}
    parent_rt.update(fit_root=rt['wiener_shape_fit_root'], wiener_shape=True, paired_identity=True,
                     peer_reference=True, expanded_peer=True, center_phase=True, noise_redraw=True)
    return frozen_head(parent_rt, contract)


def direction_backbone(rt, contract):
    keys = ('run_root', 'wiener_shape_fit_root', 'wiener_debias_fit_root', 'wiener_complex_fit_root',
            'wiener_phase_fit_root', 'wiener_fit_root')
    parent_rt = {key: rt[key] for key in keys}
    parent_rt.update(fit_root=rt['wiener_exact_peer_fit_root'], wiener_exact_shape=True, exact_peer=True,
                     paired_identity=True, peer_reference=True, expanded_peer=True, center_phase=True)
    return frozen_head(parent_rt, contract)


def joint_shape_backbone(rt, contract):
    keys = ('run_root', 'wiener_shape_fit_root', 'wiener_debias_fit_root', 'wiener_complex_fit_root',
            'wiener_phase_fit_root', 'wiener_fit_root')
    parent_rt = {key: rt[key] for key in keys}
    parent_rt.update(fit_root=rt['wiener_joint_shape_fit_root'], paired_identity=True, peer_reference=True,
                     expanded_peer=True, center_phase=True, noise_redraw=True,
                     wiener_exact_shape=True, joint_shape_geometry=True)
    return frozen_head(parent_rt, contract)


def balanced_backbone(rt, contract):
    keys = ('run_root', 'wiener_joint_shape_fit_root', 'wiener_shape_fit_root', 'wiener_debias_fit_root',
            'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')
    parent_rt = {key: rt[key] for key in keys}
    parent_rt.update(fit_root=rt['wiener_balanced_fit_root'], paired_identity=True, peer_reference=True,
                     expanded_peer=True, center_phase=True, noise_redraw=True,
                     wiener_exact_shape=True, balanced_directions=True)
    return frozen_head(parent_rt, contract)


def spectral_backbone(rt, contract, *, band_trained=False):
    keys = ('run_root', 'wiener_balanced_fit_root', 'wiener_joint_shape_fit_root', 'wiener_shape_fit_root',
            'wiener_debias_fit_root', 'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')
    parent_rt = {key: rt[key] for key in keys}
    parent_rt.update(fit_root=rt['wiener_spectral_fit_root'], paired_identity=True, peer_reference=True,
                     expanded_peer=True, center_phase=True, noise_redraw=True, wiener_exact_shape=True,
                     balanced_directions=True, spectral_directions=True)
    if band_trained:
        parent_rt.update(fit_root=rt['wiener_band_fit_root'], wiener_spectral_fit_root=rt['wiener_spectral_fit_root'],
                         band_supervision=True)
    return frozen_head(parent_rt, contract)


def phase_backbone(rt, contract, *, full_band=False):
    keys = ('run_root', 'wiener_band_fit_root', 'wiener_spectral_fit_root', 'wiener_balanced_fit_root',
            'wiener_joint_shape_fit_root', 'wiener_shape_fit_root', 'wiener_debias_fit_root',
            'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')
    parent_rt = {key: rt[key] for key in keys}
    phase_root = 'wiener_full_phase_fit_root' if full_band else 'wiener_middle_phase_fit_root'
    parent_rt.update(fit_root=rt[phase_root], paired_identity=True, peer_reference=True,
                     expanded_peer=True, center_phase=True, noise_redraw=True, wiener_exact_shape=True,
                     balanced_directions=True, spectral_directions=True, middle_phase=not full_band, full_phase=full_band)
    return frozen_head(parent_rt, contract)


def outer_phase_backbone(rt, contract):
    keys = ('run_root', 'wiener_middle_phase_fit_root', 'wiener_band_fit_root', 'wiener_spectral_fit_root',
            'wiener_balanced_fit_root', 'wiener_joint_shape_fit_root', 'wiener_shape_fit_root',
            'wiener_debias_fit_root', 'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')
    parent_rt = {key: rt[key] for key in keys}
    parent_rt.update(fit_root=rt['wiener_outer_phase_fit_root'], paired_identity=True, peer_reference=True,
                     expanded_peer=True, center_phase=True, noise_redraw=True, wiener_exact_shape=True,
                     balanced_directions=True, spectral_directions=True, outer_phase=True)
    return frozen_head(parent_rt, contract)


def build_head(rt, contract=None):
    if rt.get('multiscale_phase', False):
        parent, _ = exact_shape_parent(rt, contract)
        return MultiscalePhaseResidual(parent, complex_shape=rt.get('complex_shape', False)).to(DEVICE)
    if rt.get('balanced_directions', False):
        spectral = rt.get('spectral_directions', False)
        if rt.get('outer_phase', False):
            middle_stage, _ = phase_backbone(rt, contract)
            constructor = (WienerNearPhaseRefinement if rt.get('near_noise_ladder', False) else
                           WienerSplitOuterPhaseRefinement if rt.get('split_outer_phase', False) else WienerOuterPhaseRefinement)
            return constructor(middle_stage).to(DEVICE)
        full_phase = rt.get('full_phase', False)
        if rt.get('middle_phase', False) or full_phase:
            backbone, _ = spectral_backbone(rt, contract, band_trained=True)
            return WienerPhaseDirectionRefinement(backbone, full_band=full_phase).to(DEVICE)
        if rt.get('band_supervision', False):
            load = spectral_backbone
        else:
            load = balanced_backbone if rt.get('packet_geometry', False) or spectral else joint_shape_backbone
        backbone, _ = load(rt, contract)
        constructor = WienerSpectralDirectionRefinement if spectral else WienerBalancedDirectionRefinement
        return constructor(backbone).to(DEVICE)
    joint = rt.get('joint_shape_geometry', False)
    if rt.get('private_response', False) or joint:
        parent, _ = exact_shape_parent(rt, contract)
        if rt.get('peer_signal_prior', False):
            return WienerPeerSignalPrior(parent).to(DEVICE)
        if rt.get('carrier_prior', False):
            return WienerCarrierPriorRefinement(parent).to(DEVICE)
        constructor = WienerJointShapeRefinement if joint else WienerPrivateResponseRefinement
        return constructor(parent).to(DEVICE)
    calibrated = rt.get('direction_calibrated', False)
    factorized = rt.get('factorized_shape', False)
    if calibrated or factorized:
        backbone, _ = direction_backbone(rt, contract)
        constructor = WienerFactorizedShapeRefinement if factorized else WienerDirectionCalibratedRefinement
        return constructor(backbone).to(DEVICE)
    if rt.get('wiener_exact_shape', False):
        parent, _ = exact_shape_parent(rt, contract)
        constructor = WienerPeerShapeRefinement if rt.get('exact_peer', False) else WienerShapeRefinement
        return constructor(parent).to(DEVICE)
    if rt.get('wiener_shape', False):
        parent, _ = shape_parent(rt, contract)
        return WienerShapeRefinement(parent).to(DEVICE)
    if rt.get('wiener_debias', False):
        parent, _ = debias_parent(rt, contract)
        return WienerComplexRefinement(parent).to(DEVICE)
    if rt.get('wiener_complex', False):
        parent_rt = dict(run_root=rt['run_root'], fit_root=rt['wiener_phase_fit_root'],
                         wiener_fit_root=rt['wiener_fit_root'], wiener_phase=True,
                         paired_identity=True, peer_reference=True, expanded_peer=True, center_phase=True)
        parent, _ = frozen_head(parent_rt, contract)
        return WienerComplexRefinement(parent).to(DEVICE)
    if rt.get('wiener_phase', False):
        base_rt = dict(run_root=rt['run_root'], fit_root=rt['wiener_fit_root'], peer_wiener=True,
                       paired_identity=True, peer_reference=True, expanded_peer=True, center_phase=True)
        wiener, _ = frozen_head(base_rt, contract)
        return WienerSlowPhaseRefinement(wiener).to(DEVICE)
    if rt.get('peer_wiener', False):
        return PeerWienerObservationResidual().to(DEVICE)
    if rt.get('spectral_residual', False):
        return SpectralObservationResidual().to(DEVICE)
    if rt.get('local_peer', False):
        return LocalPeerSlowPhaseObservationResidual().to(DEVICE)
    if rt.get('coherent_phase', False):
        return PeerSlowPhaseObservationResidual().to(DEVICE)
    if rt.get('slow_phase', False):
        return SlowPhaseObservationResidual().to(DEVICE)
    if rt.get('local_phase', False):
        return LocalPhaseObservationResidual().to(DEVICE)
    estimator = PeerChirpObservationResidual if rt.get('peer_reference', False) else ChirpObservationResidual
    return estimator().to(DEVICE)


def training_panel(rx, expanded=False):
    previous = select_training_panel(rx)
    if not expanded:
        return previous
    available = np.ones(len(rx), dtype=bool)
    available[previous.ravel()] = False
    rng = np.random.default_rng(SEED + 3)
    extra_view = (EXPANSION - 1) * PER_VIEW // len(SOURCE)
    added = np.stack([rng.choice(np.flatnonzero((rx == name) & available), len(VIEWS) * extra_view,
                                 replace=False).reshape(len(VIEWS), extra_view) for name in SOURCE], axis=1)
    return np.concatenate((previous, added.reshape(len(VIEWS), -1)), axis=1)


def update_budget(rt):
    if rt.get('multiscale_phase', False):
        return 4096
    return STEPS * EXPANSION if rt.get('expanded_peer', False) else STEPS


def fit(rt):
    if rt.get('r31_native_transfer') in TASK_VISIBLE_RUNS:
        from .w24_r31_task_visible import fit as fit_task_visible

        return fit_task_visible(rt)
    if rt.get('r31_native_transfer') in VISIBLE_RUNS:
        from .w24_r31_visible_residual_fit import fit as fit_visible_residual

        return fit_visible_residual(rt)
    if rt.get('r31_native_transfer') in DELTA_PHASE_RUNS:
        from .w24_r31_delta_phase_fit import fit as fit_delta_phase

        return fit_delta_phase(rt)
    if rt.get('r31_native_transfer') in (*FUSION_RUNS, *RANKING_RUNS):
        from .w24_r31_aperture_fusion_fit import fit as fit_aperture_fusion

        return fit_aperture_fusion(rt)
    if rt.get('r31_native_transfer') in (PHYSICAL_DIRECTION_ARM, *COORDINATE_ARMS):
        from .w24_r31_physical_direction_fit import fit as fit_physical_direction

        return fit_physical_direction(rt)
    if rt.get('r31_native_transfer') in DIRECTION_METRIC_ARMS:
        from .w24_r31_direction_metric_fit import fit as fit_direction_metric

        return fit_direction_metric(rt)
    if rt.get('r31_native_transfer') in MOMENT_ARMS:
        from .w24_r31_joint_moments_fit import fit as fit_moments

        return fit_moments(rt)
    if rt.get('r31_native_transfer') == R31_CANDIDATE_MIX_ARM:
        from .w24_r31_candidate_mix_fit import fit as fit_candidate_mix

        return fit_candidate_mix(rt)
    if rt.get('r31_native_transfer') in BLIND_ARMS:
        from .w24_r31_blind_prior_fit import fit as fit_blind_prior

        return fit_blind_prior(rt)
    if rt.get('r31_native_transfer') in CONSENSUS_ARMS:
        from .w24_r31_consensus_fit import fit as fit_consensus

        return fit_consensus(rt)
    if rt.get('r31_native_transfer'):
        from .w24_r31_native_transfer_fit import fit as fit_transfer

        return fit_transfer(rt)
    if rt.get('r31_edge_context'):
        from .w24_r31_edge_context_fit import fit as fit_edge

        return fit_edge(rt)
    if rt.get('r31_paired_private', False):
        from .w24_r31_paired_private_fit import fit as fit_paired_private

        return fit_paired_private(rt)
    if rt.get('r31_direction_dose', False):
        from .w24_r31_direction_dose_fit import fit as fit_direction_dose

        return fit_direction_dose(rt)
    if rt.get('r31_aperture_complement', False):
        from .w24_r31_aperture_complement_fit import fit as fit_aperture

        return fit_aperture(rt)
    if rt.get('r31_risk_mix', False):
        from .w24_r31_risk_mix_fit import fit as fit_risk_mix

        return fit_risk_mix(rt)
    if rt.get('r31_direction', False):
        from .w24_r31_direction_fit import fit as fit_direction

        return fit_direction(rt)
    if rt.get('r31_context_prior', False):
        from .w24_r31_context_prior_fit import fit as fit_context_prior

        return fit_context_prior(rt)
    if rt.get('r31_residual_split', False):
        from .w24_r31_residual_split_fit import fit as fit_residual_split

        return fit_residual_split(rt)
    if rt.get('received_proxy_margin', False):
        from .w24_received_proxy_margin_fit import fit as fit_proxy_margin

        return fit_proxy_margin(rt)
    if rt.get('received_complement', False):
        from .w24_received_complement_fit import fit as fit_complement

        return fit_complement(rt)
    if rt.get('received_band_mixer', False):
        from .w24_received_band_mixer_fit import fit as fit_band_mixer

        return fit_band_mixer(rt)
    if rt.get('received_unroll', False):
        from .w24_received_unroll_fit import fit as fit_received_unroll

        return fit_received_unroll(rt)
    if rt.get('solver_received_gate', False):
        from .w24_solver_received_fit import fit as fit_solver_received

        return fit_solver_received(rt)
    if rt.get('multiscale_phase', False):
        from .w24_multiscale_phase_fit import fit as fit_multiscale_phase

        return fit_multiscale_phase(rt)
    if rt.get('solver_amplitude_gate', False):
        from .w24_solver_amplitude_fit import fit as fit_solver_amplitude

        return fit_solver_amplitude(rt)
    if rt.get('private_response', False) or rt.get('joint_shape_geometry', False) or rt.get('balanced_directions', False):
        from .w24_observation_private_fit import fit_private_response

        return fit_private_response(rt)
    if rt.get('wiener_exact_shape', False):
        from .w24_observation_exact_fit import fit_exact_shape

        return fit_exact_shape(rt)
    if rt.get('wiener_debias', False) or rt.get('wiener_shape', False):
        from .w24_observation_debias_fit import fit_debias

        return fit_debias(rt)
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    paired_identity = rt.get('paired_identity', False)
    redraw = rt.get('noise_redraw', False)
    center_phase = rt.get('center_phase', False)
    phase_increment = rt.get('phase_increment', False)
    phase_pair = rt.get('phase_pair', False)
    wiener_phase = rt.get('wiener_phase', False)
    wiener_complex = rt.get('wiener_complex', False)
    contract = source_contract(source)
    parent = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    torch.manual_seed(SEED)
    head = build_head(rt, contract)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    row = (ids[0], rx[0], data[0])
    if redraw:
        legacy, _ = fit_observations(TRAIN_NAMESPACE, VIEWS[-1], row, redraw=False)
        bind_redraw_simulator(rt['release_root'])
    with torch.no_grad():
        received, noiseless, *redrawn = fit_observations(
            TRAIN_NAMESPACE, VIEWS[-1], row, redraw=redraw,
        )
        raw, clean = as_iq(received[None]), as_iq(noiseless[None])
        scale, y, channels, coarse, action, variance, predicted = observation_context(parent, raw)
        estimate = head(y, predicted)
        nonzero_initial = rt.get('peer_wiener', False) or wiener_phase or wiener_complex
        radius = torch.zeros_like(estimate) if nonzero_initial else estimate
        result = anchored_unroll(parent, channels, coarse, action, variance, y, radius)
        risk = aperture_risk(frontend, estimate, (raw - clean) / scale)
        if not torch.equal(result, y) or not risk.isfinite() or not float(risk) > 0:
            raise ValueError('Real no-query smoke did not preserve the zero-radius anchor/aperture contract')
        if nonzero_initial:
            for projection in (anchor_projection, phase_preserving_projection):
                output = anchored_unroll(parent, channels, coarse, action, variance, y - estimate, estimate,
                                         projection=projection)
                if output.shape != y.shape or not output.isfinite().all():
                    raise ValueError('The Wiener observation did not produce finite native DURA output')
        if wiener_complex and not torch.equal(estimate, head.parent(y, predicted)):
            raise ValueError('Zero-initialized complex refinement must reproduce the frozen parent')
        if center_phase:
            phase_risk = center_phase_risk(frontend, y - estimate, clean / scale, use_increments=phase_increment)
            if not phase_risk.isfinite() or not phase_risk > 0:
                raise ValueError('Real no-query smoke did not see the simulated W24 center phase error')
        if redraw and (not np.array_equal(received, legacy) or np.array_equal(received, redrawn[0])):
            raise ValueError('Noise redraw must preserve the original replay and change the second observation')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', zero_radius_parity=True, target_reads=0))
    print('OBSERVATION_ANCHOR_SMOKE PASS', flush=True)

    expanded = rt.get('expanded_peer', False)
    panels = training_panel(rx, expanded)
    per_view = panels.shape[1]
    steps = update_budget(rt)
    features = []
    with ThreadPoolExecutor(max_workers=6) as pool, torch.no_grad():
        for scene, rows in zip(VIEWS, panels, strict=True):
            jobs = ((ids[i], rx[i], data[i]) for i in rows)
            pairs = list(pool.map(partial(fit_observations, TRAIN_NAMESPACE, scene, redraw=redraw), jobs))
            for start in range(0, len(pairs), BATCH):
                received, noiseless, *redrawn = (as_iq(np.stack(x)) for x in zip(*pairs[start:start + BATCH], strict=True))
                scale, y, *_, predicted = observation_context(parent, received)
                batch = (y, predicted, (received - noiseless) / scale)
                if paired_identity:
                    _, quiet, *_, predicted_quiet = observation_context(parent, noiseless)
                    batch += (quiet, predicted_quiet)
                if redraw:
                    second = redrawn[0]
                    second_scale, other_y, *_, other_predicted = observation_context(parent, second)
                    batch += (other_y, other_predicted, (second - noiseless) / second_scale, second_scale / scale)
                features.append(batch)
            print('OBSERVATION_ANCHOR_PAIRS', scene, len(rows), flush=True)

    y, predicted, target, *extra_features = (torch.cat(x) for x in zip(*features, strict=True))
    sampler = np.random.default_rng(SEED + 1)
    learned = list(p for p in head.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(learned, lr=3e-4, weight_decay=1e-4)
    for step in range(1, steps + 1):
        view = (step - 1) % len(VIEWS)
        indices = sampler.choice(per_view, BATCH, replace=False) + view * per_view
        batch = tensor(indices.astype(np.int64, copy=False), DEVICE)
        if wiener_phase:
            first, baseline, log_variance = head.residual_and_baseline(y[batch], predicted[batch])
        else:
            first = head(y[batch], predicted[batch])
        if redraw and view != 0:
            other_y, other_predicted, other_target, scale_ratio = (x[batch] for x in extra_features[2:])
            second = head(other_y, other_predicted)
            if phase_pair:
                loss = .5 * (aperture_risk(frontend, first, target[batch]) +
                             aperture_risk(frontend, second, other_target))
                loss = loss + paired_center_phase_risk(frontend, y[batch] - first, other_y - second,
                                                       y[batch] - target[batch], scale_ratio)
            else:
                loss = paired_noise_risk(frontend, first, second, target[batch], other_target, scale_ratio)
        else:
            loss = aperture_risk(frontend, first, target[batch])
        if center_phase and view != 0 and not phase_pair:
            loss = loss + 2. * center_phase_risk(frontend, y[batch] - first, y[batch] - target[batch],
                                                 use_increments=phase_increment)
        if wiener_phase and view != 0:
            slow = slow_wiener_phase_risk(frontend, y[batch] - first, baseline, y[batch] - target[batch])
            true_log_variance = target[batch].abs().square().mean(-1).clamp_min(1e-6).log()
            loss = loss + 4. * slow + .1 * F.smooth_l1_loss(log_variance, true_log_variance)
        if wiener_complex and view != 0:
            corrected, noiseless = y[batch] - first, y[batch] - target[batch]
            loss = loss + 2. * center_magnitude_risk(frontend, corrected, noiseless)
        if paired_identity and view != 0:
            quiet_edit = head(*(x[batch] for x in extra_features[:2]))
            loss = loss + matched_identity_risk(frontend, quiet_edit)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(learned, 1., error_if_nonfinite=True)
        if step == FIRST_NOISY_UPDATE and not grad > 0:
            raise ValueError('First noisy aperture supervisions must yield a positive gradient norm')
        optimizer.step()
        if step <= FIRST_NOISY_UPDATE or step % (320 if expanded else 80) == 0:
            print('OBSERVATION_ANCHOR_UPDATE', step, float(loss.detach()), flush=True)
    threshold, cal_count = calibrate(data, rx, panels)
    if not 0 < threshold < 1:
        raise ValueError('Nonfinite or unusable source threshold')
    with (root / 'observation-anchor.pt').open('xb') as stream:
        torch.save((head.refinement if wiener_phase or wiener_complex else head).state_dict(), stream)
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', seed=SEED, steps=steps, threshold=threshold,
          source_role='U_s', physical_packets=int(panels.size), clean_calibration=cal_count,
          parameters=sum(p.numel() for p in head.parameters()), trainable_parameters=sum(p.numel() for p in learned),
          target_reads=0, F_reads=0, TX_reads=0, V_reads=0,
          source_contract=contract['protocol'], parent=DURA_RUN, paired_identity=paired_identity,
          peer_reference=rt.get('peer_reference', False), expanded_peer=expanded, noise_redraw=redraw,
          center_phase=center_phase, local_phase=rt.get('local_phase', False), slow_phase=rt.get('slow_phase', False),
          coherent_phase=rt.get('coherent_phase', False), phase_increment=phase_increment,
          local_peer=rt.get('local_peer', False), phase_pair=phase_pair,
          spectral_residual=rt.get('spectral_residual', False), peer_wiener=rt.get('peer_wiener', False),
          wiener_phase=wiener_phase, wiener_parent=PEER_WIENER_RUN if wiener_phase else None,
          wiener_complex=wiener_complex, complex_parent=WIENER_PHASE_RUN if wiener_complex else None))


def frozen_head(rt, contract):
    fit_root = Path(rt['fit_root'])
    paired_identity = rt.get('paired_identity', False)
    peers = rt.get('peer_reference', False)
    expanded = rt.get('expanded_peer', False)
    redraw = rt.get('noise_redraw', False)
    center_phase = rt.get('center_phase', False)
    local_phase = rt.get('local_phase', False)
    slow_phase = rt.get('slow_phase', False)
    coherent_phase = rt.get('coherent_phase', False)
    phase_increment = rt.get('phase_increment', False)
    local_peer = rt.get('local_peer', False)
    phase_pair = rt.get('phase_pair', False)
    spectral_residual = rt.get('spectral_residual', False)
    peer_wiener = rt.get('peer_wiener', False)
    wiener_phase = rt.get('wiener_phase', False)
    wiener_complex = rt.get('wiener_complex', False)
    wiener_debias = rt.get('wiener_debias', False)
    wiener_shape = rt.get('wiener_shape', False)
    shape_stable = rt.get('shape_stable', False)
    exact_shape = rt.get('wiener_exact_shape', False)
    exact_peer = rt.get('exact_peer', False)
    direction = rt.get('direction_calibrated', False)
    factorized = rt.get('factorized_shape', False)
    private = rt.get('private_response', False)
    joint = rt.get('joint_shape_geometry', False)
    balanced = rt.get('balanced_directions', False)
    packet_geometry = rt.get('packet_geometry', False)
    spectral = rt.get('spectral_directions', False)
    band_supervision = rt.get('band_supervision', False)
    middle_phase = rt.get('middle_phase', False)
    full_phase = rt.get('full_phase', False)
    outer_phase = rt.get('outer_phase', False)
    split_outer_phase = rt.get('split_outer_phase', False)
    near_noise_ladder = rt.get('near_noise_ladder', False)
    peer_signal_prior = rt.get('peer_signal_prior', False)
    multiscale_phase = rt.get('multiscale_phase', False)
    signature_phase = rt.get('signature_phase', False)
    signature_distill = rt.get('signature_distill', False)
    signature_cross_channel = rt.get('signature_cross_channel', False)
    recovery_cross_channel = rt.get('recovery_cross_channel', False)
    complex_shape = rt.get('complex_shape', False)
    carrier_prior = rt.get('carrier_prior', False)
    fixed_carrier_prior = rt.get('fixed_carrier_prior', False)
    expected = next(name for active, name in ((fixed_carrier_prior, WIENER_FIXED_CARRIER_PRIOR_RUN),
                    (carrier_prior, WIENER_CARRIER_PRIOR_RUN),
                    (complex_shape, MULTISCALE_COMPLEX_RUN), (recovery_cross_channel, RECOVERY_CHANNEL_RUN),
                    (signature_cross_channel, SIGNATURE_CHANNEL_RUN),
                    (signature_distill, SIGNATURE_DISTILL_RUN), (signature_phase, SIGNATURE_PHASE_RUN),
                    (multiscale_phase, MULTISCALE_PHASE_RUN),
                    (peer_signal_prior, WIENER_PEER_SIGNAL_PRIOR_RUN),
                    (near_noise_ladder, WIENER_NEAR_LADDER_RUN), (split_outer_phase, WIENER_SPLIT_OUTER_PHASE_RUN),
                    (outer_phase, WIENER_OUTER_PHASE_RUN),
                    (full_phase, WIENER_FULL_PHASE_RUN),
                    (middle_phase, WIENER_MIDDLE_PHASE_RUN),
                    (band_supervision, WIENER_BAND_SUPERVISION_RUN),
                    (spectral, WIENER_SPECTRAL_DIRECTION_RUN),
                    (packet_geometry, WIENER_PACKET_GEOMETRY_RUN),
                    (balanced, WIENER_BALANCED_RUN), (joint, WIENER_JOINT_SHAPE_RUN),
                    (private, WIENER_PRIVATE_RESPONSE_RUN),
                    (factorized, WIENER_FACTORIZED_RUN), (direction, WIENER_DIRECTION_RUN),
                    (exact_peer, WIENER_EXACT_PEER_RUN), (exact_shape, WIENER_EXACT_SHAPE_RUN),
                    (shape_stable, WIENER_SHAPE_STABLE_RUN), (wiener_shape, WIENER_SHAPE_RUN),
                    (wiener_debias, WIENER_DEBIAS_RUN), (wiener_complex, WIENER_COMPLEX_RUN),
                    (wiener_phase, WIENER_PHASE_RUN), (peer_wiener, PEER_WIENER_RUN),
                    (spectral_residual, SPECTRAL_RESIDUAL_RUN), (phase_pair, PHASE_PAIR_RUN),
                    (local_peer, LOCAL_PEER_RUN),
                    (phase_increment, PHASE_INCREMENT_RUN),
                    (coherent_phase, COHERENT_PHASE_RUN), (slow_phase, SLOW_PHASE_RUN),
                    (local_phase, LOCAL_PHASE_RUN),
                    (center_phase, CENTER_PHASE_RUN),
                    (redraw, REDRAW_RUN),
                    (expanded, EXPANDED_RUN), (peers, PEER_RUN),
                    (paired_identity, PAIRED_RUN), (True, FIT_RUN)) if active)
    if fit_root != Path(rt['run_root']).parent / expected or read(fit_root / 'smoke.json')['status'] != 'PASS':
        raise ValueError('Expected the verified frozen fit from the original run')
    fit_record = read(fit_root / 'fit.json')
    if (fit_record['status'], fit_record['steps'], fit_record['parent'], fit_record['seed']) != (
        'SOURCE_FROZEN', update_budget(rt), DURA_RUN, SEED
    ):
        raise ValueError('Expected preregistered frozen source head')
    if (fit_record['source_contract'] != contract['protocol']
            or fit_record.get('paired_identity', False) != paired_identity
            or fit_record.get('peer_reference', False) != peers
            or fit_record.get('center_phase', False) != center_phase
            or fit_record.get('local_phase', False) != local_phase
            or fit_record.get('slow_phase', False) != slow_phase
            or fit_record.get('coherent_phase', False) != coherent_phase
            or fit_record.get('phase_increment', False) != phase_increment
            or fit_record.get('local_peer', False) != local_peer
            or fit_record.get('phase_pair', False) != phase_pair
            or fit_record.get('spectral_residual', False) != spectral_residual
            or fit_record.get('peer_wiener', False) != peer_wiener
            or fit_record.get('wiener_phase', False) != wiener_phase
            or fit_record.get('wiener_parent') != (PEER_WIENER_RUN if wiener_phase else None)
            or fit_record.get('wiener_complex', False) != wiener_complex
            or fit_record.get('complex_parent') != (WIENER_PHASE_RUN if wiener_complex else None)
            or fit_record.get('wiener_debias', False) != wiener_debias
            or fit_record.get('debias_parent') != (WIENER_COMPLEX_RUN if wiener_debias else None)
            or fit_record.get('wiener_shape', False) != wiener_shape
            or fit_record.get('shape_parent') != (WIENER_DEBIAS_RUN if wiener_shape else None)
            or fit_record.get('shape_stable', False) != shape_stable
            or fit_record.get('wiener_exact_shape', False) != exact_shape
            or fit_record.get('exact_shape_parent') != (WIENER_SHAPE_RUN if exact_shape else None)
            or fit_record.get('exact_peer', False) != exact_peer
            or fit_record.get('direction_calibrated', False) != direction
            or fit_record.get('direction_parent') != (WIENER_EXACT_PEER_RUN if direction else None)
            or fit_record.get('factorized_shape', False) != factorized
            or fit_record.get('factorized_parent') != (WIENER_EXACT_PEER_RUN if factorized else None)
            or fit_record.get('private_response', False) != private
            or fit_record.get('joint_shape_geometry', False) != joint
            or fit_record.get('balanced_directions', False) != balanced
            or fit_record.get('packet_geometry', False) != packet_geometry
            or fit_record.get('spectral_directions', False) != spectral
            or fit_record.get('band_supervision', False) != band_supervision
            or fit_record.get('middle_phase', False) != middle_phase
            or fit_record.get('full_phase', False) != full_phase
            or fit_record.get('outer_phase', False) != outer_phase
            or fit_record.get('split_outer_phase', False) != split_outer_phase
            or fit_record.get('near_noise_ladder', False) != near_noise_ladder
            or fit_record.get('peer_signal_prior', False) != peer_signal_prior
            or fit_record.get('multiscale_phase', False) != multiscale_phase
            or fit_record.get('signature_phase', False) != signature_phase
            or fit_record.get('signature_distill', False) != signature_distill
            or fit_record.get('signature_cross_channel', False) != signature_cross_channel
            or fit_record.get('recovery_cross_channel', False) != recovery_cross_channel
            or fit_record.get('complex_shape', False) != complex_shape
            or (signature_phase and fit_record.get('signature_steps') != (0 if signature_distill else SIGNATURE_STEPS))
            or (signature_distill and fit_record.get('signature_parent') != SIGNATURE_PHASE_RUN)
            or (signature_cross_channel and fit_record.get('signature_holdout_control') != SIGNATURE_PHASE_RUN)
            or (multiscale_phase and (
                fit_record.get('student_views'), fit_record.get('independent_student_noise'),
                fit_record.get('physical_packets'), fit_record.get('noise_amplitudes')
            ) != (2, True, 6720, [.45, .65, .82, 1.]))
            or (near_noise_ladder and (fit_record.get('student_views'), fit_record.get('matched_noise_amplitude'))
                != (3, .5))
            or fit_record.get('carrier_prior', False) != carrier_prior
            or fit_record.get('fixed_carrier_prior', False) != fixed_carrier_prior
            or (fixed_carrier_prior and fit_record.get('carrier_blend') != .5)
            or fit_record.get('balanced_parent') != (WIENER_MIDDLE_PHASE_RUN if outer_phase
                                                      else WIENER_BAND_SUPERVISION_RUN if middle_phase or full_phase
                                                      else WIENER_SPECTRAL_DIRECTION_RUN if band_supervision
                                                     else WIENER_BALANCED_RUN if packet_geometry or spectral
                                                     else WIENER_JOINT_SHAPE_RUN if balanced else None)
            or ((private or joint or balanced) and fit_record.get('independent_student_noise') is not True)
            or fit_record.get('expanded_peer', False) != expanded or fit_record.get('noise_redraw', False) != redraw):
        raise ValueError('Unexpected source fitting contract or objective')
    if any(
        fit_record[key] for key in ('target_reads', 'F_reads', 'TX_reads', 'V_reads')
    ):
        raise ValueError('Unexpected source fitting identity or permissions')
    head = build_head(rt, contract).eval()
    saved = head.refinement if wiener_phase or wiener_complex or wiener_debias or wiener_shape or exact_shape else head
    saved.load_state_dict(torch.load(fit_root / 'observation-anchor.pt', map_location=DEVICE, weights_only=True))
    return head, fit_record['threshold']


def frozen(rt):
    contract = source_contract(Path(rt['source_root']))
    build = exact_shape_parent if rt.get('solver_amplitude_gate', False) else frozen_head
    head, threshold = build(rt, contract)
    if rt.get('split_amplitude', False):
        amplitude_runtime = dict(run_root=rt['run_root'], fit_root=rt['amplitude_fit_root'], paired_identity=True,
                                 peer_reference=True, expanded_peer=True)
        amplitude, amplitude_threshold = frozen_head(amplitude_runtime, contract)
        head = SplitObservationResidual(amplitude, head).eval()
        threshold = max(threshold, amplitude_threshold)
    parent = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    return head, parent, load_classifier(rt, contract, DEVICE), threshold, contract


def reestimated_restore(dura, corrected, estimate, *, projection=anchor_projection):
    condition = pair(corrected)
    coarse, action, variance = dura.estimate(condition)
    return anchored_unroll(dura, condition, coarse, action, variance, corrected, estimate, projection=projection)


def load_solver_gate(rt, contract, threshold):
    if not rt.get('solver_amplitude_gate', False):
        return None
    from .w24_solver_amplitude_fit import frozen_gate

    return frozen_gate(rt, contract, threshold)


def load_received_gate(rt, contract, threshold):
    if not rt.get('solver_received_gate', False):
        return None
    from .w24_solver_received_fit import frozen_received_gate

    return frozen_received_gate(rt, contract, threshold)


def load_received_unroll(rt, contract, threshold, head):
    if rt.get('received_proxy_margin', False):
        from .w24_received_proxy_margin_fit import frozen_proxy

        return frozen_proxy(rt, contract, threshold, head.parent)
    if rt.get('received_complement', False):
        from .w24_received_complement_fit import frozen_complement

        return frozen_complement(rt, contract, threshold, head.parent)
    if rt.get('received_band_mixer', False):
        from .w24_received_band_mixer_fit import frozen_mixer

        return frozen_mixer(rt, contract, threshold, head.parent)
    if not rt.get('received_unroll', False):
        return None
    from .w24_received_unroll_fit import frozen_received_unroll

    refiner = frozen_received_unroll(rt, contract, threshold)

    def readouts(observed, anchor, removed, predicted, *, exact_input=False):
        return refiner(observed, anchor, removed)

    return readouts


def received_readout_modes(rt):
    if rt.get('received_proxy_margin', False):
        return PROXY_MARGIN_SOURCE_MODES
    if rt.get('received_complement', False):
        return COMPLEMENT_SOURCE_MODES
    if rt.get('received_band_mixer', False):
        return BAND_MIXER_SOURCE_MODES
    if rt.get('received_continuation', False):
        return CONTINUATION_SOURCE_MODES
    if rt.get('received_spectral_peer', False):
        return SPECTRAL_PEER_SOURCE_MODES
    return RECEIVED_UNROLL_SOURCE_MODES


def received_solver_readouts(gate, action, observed, predicted, variance, latent, measured, removed):
    projected = project_received_update(action, latent, measured, removed)
    features = amplitude_features(observed, measured, projected, predicted, variance.log().clamp(-16, 4))
    gated = mix_received_update(measured, projected, removed, gate(features))
    return projected, gated


def load_r31_split(rt, contract):
    if rt.get('r31_native_transfer') in TASK_VISIBLE_RUNS:
        from .w24_r31_task_visible import frozen_task_visible

        return frozen_task_visible(rt, contract)
    if rt.get('r31_native_transfer') in VISIBLE_RUNS:
        from .w24_r31_visible_residual_fit import frozen_visible_residual

        return frozen_visible_residual(rt, contract)
    if rt.get('r31_native_transfer') in DELTA_PHASE_RUNS:
        from .w24_r31_delta_phase_fit import frozen_delta_phase

        return frozen_delta_phase(rt, contract)
    if rt.get('r31_native_transfer') in (*FUSION_RUNS, *RANKING_RUNS):
        from .w24_r31_aperture_fusion_fit import frozen_fusion

        return frozen_fusion(rt, contract)
    if rt.get('r31_native_transfer') in (PHYSICAL_DIRECTION_ARM, *COORDINATE_ARMS):
        from .w24_r31_physical_direction_fit import frozen_physical_direction

        return frozen_physical_direction(rt, contract)
    if rt.get('r31_native_transfer') == LOCAL_SIGNATURE_ARM:
        from .w24_r31_local_signature import frozen_local_signature

        return frozen_local_signature(rt, contract)
    if rt.get('r31_native_transfer') in DIRECTION_METRIC_ARMS:
        from .w24_r31_direction_metric_fit import frozen_refinement

        return frozen_refinement(rt, contract)
    if rt.get('r31_native_transfer') == WRITEBACK_ARM:
        from .w24_r31_aperture_writeback import frozen_writeback

        return frozen_writeback(rt, contract)
    if rt.get('r31_native_transfer') in MOMENT_ARMS:
        from .w24_r31_joint_moments_fit import frozen_moments

        return frozen_moments(rt, contract)
    if rt.get('r31_native_transfer') == R31_CANDIDATE_MIX_ARM:
        from .w24_r31_candidate_mix_fit import frozen_mix

        return frozen_mix(rt, contract)
    if rt.get('r31_native_transfer') in BLIND_ARMS:
        from .w24_r31_blind_prior_fit import frozen_blind_prior

        return frozen_blind_prior(rt, contract)
    if rt.get('r31_native_transfer') in CONSENSUS_ARMS:
        from .w24_r31_consensus_fit import frozen_consensus

        return frozen_consensus(rt, contract)
    if rt.get('r31_native_transfer'):
        from .w24_r31_native_transfer_fit import frozen_transfer

        return frozen_transfer(rt, contract)
    if rt.get('r31_edge_context'):
        from .w24_r31_edge_context_fit import frozen_edge

        return frozen_edge(rt, contract)
    if rt.get('r31_direction_dose', False):
        from .w24_r31_direction_dose_fit import frozen_direction_dose

        return frozen_direction_dose(rt, contract)
    if rt.get('r31_aperture_complement', False):
        from .w24_r31_aperture_complement_fit import frozen_aperture_complement

        return frozen_aperture_complement(rt, contract)
    if rt.get('r31_risk_mix', False):
        from .w24_r31_risk_mix_fit import frozen_risk_mix

        return frozen_risk_mix(rt, contract)
    if rt.get('r31_direction', False):
        from .w24_r31_direction_fit import frozen_direction

        return frozen_direction(rt, contract)
    if rt.get('r31_context_prior', False):
        from .w24_r31_context_prior_fit import frozen_prior

        return frozen_prior(rt, contract)
    if rt.get('r31_residual_split', False):
        from .w24_r31_residual_split_fit import frozen_split

        return frozen_split(rt, contract)
    return None


def r31_residual_modes(rt):
    if arm := rt.get('r31_native_transfer'):
        from .w24_r31_dose_refinement import DOSE_REFINEMENT_ARM, DOSE_REFINEMENT_MODES
        from .w24_r31_native_unroll import UNROLL_ARMS

        baseline = (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_PAIRED_PRIVATE_MODES)
        if arm == DOSE_REFINEMENT_ARM:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in DOSE_REFINEMENT_MODES))
        if arm in CONSENSUS_ARMS:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in CONSENSUS_MODES))
        if arm in MOMENT_ARMS:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in MOMENT_MODES))
        if arm in DIRECTION_METRIC_ARMS:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in DIRECTION_METRIC_MODES))
        if arm == WRITEBACK_ARM:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in WRITEBACK_MODES))
        if arm == LOCAL_SIGNATURE_ARM:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in LOCAL_SIGNATURE_MODES))
        if arm in (PHYSICAL_DIRECTION_ARM, *COORDINATE_ARMS):
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in PHYSICAL_DIRECTION_MODES))
        if arm in (*FUSION_RUNS, *RANKING_RUNS):
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in FUSION_MODES))
        if arm in DELTA_PHASE_RUNS:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in DELTA_PHASE_MODES))
        if arm in (*VISIBLE_RUNS, *TASK_VISIBLE_RUNS):
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in VISIBLE_MODES))
        if arm in BLIND_ARMS:
            return (*baseline, *(f'r31_{arm}_{mode}' for mode in BLIND_MODES))
        if arm == R31_CANDIDATE_MIX_ARM:
            from .w24_r31_candidate_mix import MIX_MODES

            return (*baseline, *(f'r31_{arm}_{mode}' for mode in MIX_MODES))
        if arm in UNROLL_ARMS:
            return (*baseline, f'r31_{arm}_stage1', f'r31_{arm}_stage2')
        return (*baseline, f'r31_{arm}_transfer')
    if arm := rt.get('r31_edge_context'):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_PAIRED_PRIVATE_MODES, f'r31_{arm}')
    if rt.get('r31_paired_private', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_PAIRED_PRIVATE_MODES)
    if rt.get('r31_split_direction', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_SPLIT_DIRECTION_MODES)
    if rt.get('r31_native_budget', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_NATIVE_BUDGET_MODES)
    if rt.get('r31_packet_direction', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_PACKET_DIRECTION_MODES)
    if rt.get('r31_native_evidence', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_NATIVE_EVIDENCE_MODES)
    if rt.get('r31_direction_dose', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_DIRECTION_DOSE_MODES)
    if rt.get('r31_aperture_complement', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES, *R31_APERTURE_MODES)
    if rt.get('r31_risk_mix', False):
        return (*R31_DIRECTION_MODES, *R31_RISK_MIX_MODES)
    if rt.get('r31_direction', False):
        return R31_DIRECTION_MODES
    if rt.get('r31_context_prior', False):
        return R31_CONTEXT_PRIOR_MODES
    return R31_RELIABILITY_MODES if rt.get('r31_reliability', False) else R31_SPLIT_MODES


def variants(raw, head, dura, threshold, exact=None, *, reestimate=False, phase_anchor=False,
             reestimate_phase=False, solver_gate=None, received_gate=None, received_unroll=None, r31_split=None):
    scale, y, input_iq, coarse, action, variance, predicted = observation_context(dura, raw)
    active = offband_power(y) > threshold
    estimate = head(y, predicted)
    corrected = y - estimate
    anchored = anchored_unroll(dura, input_iq, coarse, action, variance, corrected, estimate)
    noise_only = keep_low_noise(raw, corrected * scale, active)
    protected = keep_low_noise(raw, anchored * scale, active)
    extra = ()
    split_paths = ()
    if reestimate:
        projection = phase_preserving_projection if reestimate_phase else anchor_projection
        restored = reestimated_restore(dura, corrected, estimate, projection=projection)
        extra = (keep_low_noise(raw, restored * scale, active),)
    if phase_anchor:
        restored = anchored_unroll(dura, input_iq, coarse, action, variance, corrected, estimate,
                                   projection=phase_preserving_projection)
        phase = restored
        if solver_gate is not None:
            weight = solver_gate(amplitude_features(y, corrected, restored, predicted, variance))
            phase = amplitude_mix(corrected, restored, weight)
        extra = (keep_low_noise(raw, phase * scale, active),)
        if r31_split is not None:
            split_paths = tuple(keep_low_noise(raw, wave * scale, active)
                                for wave in r31_split(y, corrected, phase, estimate, active))
    received_paths = ()
    if received_gate is not None:
        latent = complex_iq(dura.unroll(input_iq, coarse, action, variance, measurement=corrected))
        projected, gated = received_solver_readouts(received_gate, action, y, predicted, variance,
                                                    latent, corrected, estimate)
        received_paths = tuple(keep_low_noise(raw, item * scale, active) for item in (projected, gated))
    if received_unroll is not None:
        received_paths = tuple(keep_low_noise(raw, item * scale, active)
                               for item in received_unroll(y, corrected, estimate, predicted))
    if exact is None:
        return (raw, noise_only, protected, *extra, *received_paths, *split_paths), active
    unbounded = (latent if received_gate is not None else
                 complex_iq(dura.unroll(input_iq, coarse, action, variance, measurement=corrected)))
    reference = exact / scale
    true_noise = y - reference
    oracle = anchored_unroll(dura, input_iq, coarse, action, variance, reference, true_noise)
    if phase_anchor:
        oracle_phase = anchored_unroll(dura, input_iq, coarse, action, variance, reference, true_noise,
                                       projection=phase_preserving_projection)
        extra += (oracle_phase * scale,)
        if solver_gate is not None:
            oracle_weight, _ = optimal_amplitude_weight(corrected, restored, reference)
            oracle_blend = amplitude_mix(corrected, restored, oracle_weight)
            exact_weight = solver_gate(amplitude_features(y, reference, oracle_phase, predicted, variance))
            exact_blend = amplitude_mix(reference, oracle_phase, exact_weight)
            extra += (keep_low_noise(raw, oracle_blend * scale, active),
                      keep_low_noise(exact, exact_blend * scale, active))
    if received_gate is not None:
        exact_latent = complex_iq(dura.unroll(input_iq, coarse, action, variance, measurement=reference))
        _, exact_gated = received_solver_readouts(received_gate, action, y, predicted, variance,
                                                  exact_latent, reference, true_noise)
        extra += (*received_paths, keep_low_noise(exact, exact_gated * scale, active))
    if received_unroll is not None:
        _, exact_refined = received_unroll(y, reference, true_noise, predicted, exact_input=True)
        extra += (*received_paths, keep_low_noise(exact, exact_refined * scale, active))
    unguided = keep_low_noise(raw, unbounded * scale, active)
    effective = torch.where(active[:, None], corrected, y)
    energy = torch.stack((true_noise.abs().square().mean(-1),
                          (effective - reference).abs().square().mean(-1),
                          ((protected - noise_only) / scale).abs().square().mean(-1)), dim=1)
    return (noise_only, unguided, protected, oracle * scale, *extra, *split_paths), active, energy


@torch.no_grad()
def predict_source(rt):
    root, source, old = (Path(rt[key]) for key in ('run_root', 'source_root', 'old_run'))
    head, parent, reader, threshold, contract = frozen(rt)
    solver_gate = load_solver_gate(rt, contract, threshold)
    received_gate = load_received_gate(rt, contract, threshold)
    received_unroll = load_received_unroll(rt, contract, threshold, head)
    r31_split = load_r31_split(rt, contract)
    reestimate = rt.get('reestimate', False)
    reestimate_phase = rt.get('reestimate_phase', False)
    phase_anchor = rt.get('phase_anchor', False)
    if root != Path(rt['fit_root']):
        u = native(source, 'U_s', contract['counts']['U_s'])[0]
        packet, _ = components(TRAIN_NAMESPACE, VIEWS[-1], (0, SOURCE[0], u))
        probe, _ = variants(as_iq(packet[None]), head, parent, threshold, reestimate=reestimate,
                            phase_anchor=phase_anchor, reestimate_phase=reestimate_phase, solver_gate=solver_gate,
                            received_gate=received_gate, received_unroll=received_unroll, r31_split=r31_split)
        if any(not wave.isfinite().all() or class_ids(reader, wave).shape != (1,) for wave in probe):
            raise ValueError('Archived W24 reader did not score a real source packet')
        if (received_gate is None and received_unroll is None and r31_split is None
                or rt.get('r31_native_transfer') in (WRITEBACK_ARM, LOCAL_SIGNATURE_ARM)):
            write(root / 'smoke.json', dict(status='PASS', source_role='U_s', E104=True, target_reads=0))
        print('OBSERVATION_ANCHOR_FROZEN_SMOKE PASS', flush=True)
    rows, rx, ids = panel(source, contract)
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    previous = read(old / 'source-predictions.json')
    if (previous['status'], previous['modes'], previous['views'], previous['physical_ids'],
            previous['source_truth_reads'], previous['target_reads']) != (
            'PREDICTIONS_FROZEN', list(OLD_MODES), list(VIEWS), ids, 0, 0):
        raise ValueError('Expected same blind source panel and v1 frozen controls')
    r31_controls = None
    if r31_split is not None:
        from .w24_dura_margin_audit import archived_controls

        r31_controls = archived_controls(Path(rt['fit_root']), ids, ('chirp_noise_only', PHASE_ANCHOR_MODE))
    decisions, stats = {}, {}
    with np.load(old / 'predictions.npz', allow_pickle=False) as archive, ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            pairs = pool.map(partial(components, WAVEFORM_NAMESPACE, scene), jobs)
            chunks, direct, energies, count = [], [], [], 0
            margin_rows = []
            for start in range(0, len(jobs), BATCH):
                observed, exact = (as_iq(np.stack(x)) for x in
                                   zip(*(next(pairs) for _ in range(min(BATCH, len(jobs) - start))), strict=True))
                outputs, active, energy = variants(observed, head, parent, threshold, exact, reestimate=reestimate,
                                                   phase_anchor=phase_anchor, reestimate_phase=reestimate_phase,
                                                   solver_gate=solver_gate, received_gate=received_gate,
                                                   received_unroll=received_unroll, r31_split=r31_split)
                chunks.append(np.stack([class_ids(reader, wave) for wave in outputs]))
                direct.append(class_ids(reader, observed))
                energies.extend(energy.tolist())
                count += int(active.sum())
                if rt.get('received_proxy_margin', False) and scene == VIEWS[-1]:
                    from .w24_received_proxy_margin_fit import source_e104_margin

                    margin_rows.extend(source_e104_margin(
                        reader, received_unroll, head, parent, threshold, observed, exact, outputs[-3:-1],
                    ))
            if not np.array_equal(np.concatenate(direct), archive[scene][0]):
                raise ValueError(f'Observation replay did not match the frozen direct source decisions at {scene}')
            decisions[scene] = np.concatenate((archive[scene], np.concatenate(chunks, axis=1)), axis=0)
            if r31_controls is not None:
                indexes = (MODES.index('chirp_noise_only'), len(MODES))
                if not np.array_equal(decisions[scene][list(indexes)], r31_controls[scene]):
                    raise ValueError(f'Dual residual source replay did not reproduce R31 at {scene}')
            stats[scene] = dict(active=count, power_median=np.median(energies, axis=0).tolist())
            if margin_rows:
                coefficients = np.asarray(margin_rows)
                valid = np.square(coefficients[:, 0]) > 1e-10
                if not valid.any():
                    raise ValueError('The frozen low-urban margin audit measured no nonzero reference direction')
                ratios = coefficients[valid, 1:] / coefficients[valid, :1]
                stats[scene]['frozen_margin'] = dict(
                    modes=['r79_full', *PROXY_MARGIN_MODES], n=int(valid.sum()),
                    sign_match=(ratios > 0).mean(0).tolist(), median_signed_ratio=np.median(ratios, axis=0).tolist(),
                    relative_absolute_error=(np.abs(coefficients[valid, 1:] - coefficients[valid, :1]).sum(0)
                                             / np.abs(coefficients[valid, 0]).sum()).tolist(),
                )
            print('OBSERVATION_ANCHOR_SOURCE_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **decisions)
    modes = (*MODES, REESTIMATED_MODE) if reestimate else MODES
    if phase_anchor:
        modes += (PHASE_ANCHOR_MODE, EXACT_PHASE_ANCHOR_MODE)
    if solver_gate is not None:
        modes += SOLVER_SOURCE_MODES
    if received_gate is not None:
        modes += RECEIVED_SOURCE_MODES
    if received_unroll is not None:
        modes += received_readout_modes(rt)
    if r31_split is not None:
        modes += r31_residual_modes(rt)
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(modes), views=list(VIEWS), waveform=stats, source_truth_reads=0, target_reads=0))


def positions(ordinal, count):
    return np.sort(np.random.default_rng([TARGET_SEED, ordinal]).choice(count, PER_RX, replace=False))


@torch.no_grad()
def predict_target(rt):
    root, target = (Path(rt[key]) for key in ('run_root', 'target_root'))
    head, parent, reader, threshold, contract = frozen(rt)
    solver_gate = load_solver_gate(rt, contract, threshold)
    received_gate = load_received_gate(rt, contract, threshold)
    received_unroll = load_received_unroll(rt, contract, threshold, head)
    r31_split = load_r31_split(rt, contract)
    reestimate = rt.get('reestimate', False)
    reestimate_phase = rt.get('reestimate_phase', False)
    phase_anchor = rt.get('phase_anchor', False)
    count = target_contract(target)['per_receiver']
    predictions, indices, activity = [], [], []
    for ordinal, rx in enumerate(TARGET):
        selected = positions(ordinal, count)
        indices.append(selected)
        clean = native(target, rx, count)
        by_view, counts = [], []
        for scene in VIEWS:
            packets = np.stack([channel_job(scene, rx, (int(i), clean[i])) for i in selected])
            guesses, active_count = [], 0
            for start in range(0, PER_RX, BATCH):
                outputs, active = variants(as_iq(packets[start:start + BATCH]), head, parent, threshold,
                                           reestimate=reestimate, phase_anchor=phase_anchor,
                                           reestimate_phase=reestimate_phase, solver_gate=solver_gate,
                                           received_gate=received_gate, received_unroll=received_unroll,
                                           r31_split=r31_split)
                guesses.append(np.stack([class_ids(reader, wave) for wave in outputs]))
                active_count += int(active.sum())
            by_view.append(np.concatenate(guesses, axis=1))
            counts.append(active_count)
        predictions.append(by_view)
        activity.append(counts)
        print('OBSERVATION_ANCHOR_TARGET_PREDICTED', rx, PER_RX, flush=True)
    out = root / 'target-predictions.npz'
    np.savez(out, decisions=np.asarray(predictions, dtype=np.int16), positions=np.stack(indices))
    modes = (*TARGET_MODES, REESTIMATED_MODE) if reestimate else TARGET_MODES
    if phase_anchor:
        modes += (PHASE_ANCHOR_MODE,)
    if received_gate is not None:
        modes += RECEIVED_MODES
    if received_unroll is not None:
        modes += received_readout_modes(rt)[:2]
    if r31_split is not None:
        modes += r31_residual_modes(rt)
    write(root / 'target-predictions.json', dict(status='PREDICTIONS_FROZEN', run_id=rt['run_id'],
          receivers=list(TARGET), views=list(VIEWS), modes=list(modes), per_receiver=PER_RX,
          population_per_receiver=count, sample_seed=TARGET_SEED, truth_reads=0, activity=activity))


def main():
    from .publish import release, release_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'fit', 'predict-source', 'score-source', 'predict-target'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument('--paired-identity', action='store_true')
    candidate.add_argument('--peer-reference', action='store_true')
    candidate.add_argument('--reestimate', action='store_true')
    candidate.add_argument('--expanded-peer', action='store_true')
    candidate.add_argument('--noise-redraw', action='store_true')
    candidate.add_argument('--center-phase', action='store_true')
    candidate.add_argument('--phase-anchor', action='store_true')
    candidate.add_argument('--local-phase', action='store_true')
    candidate.add_argument('--slow-phase', action='store_true')
    candidate.add_argument('--coherent-phase', action='store_true')
    candidate.add_argument('--split-amplitude', action='store_true')
    candidate.add_argument('--phase-increment', action='store_true')
    candidate.add_argument('--local-peer', action='store_true')
    candidate.add_argument('--phase-pair', action='store_true')
    candidate.add_argument('--spectral-residual', action='store_true')
    candidate.add_argument('--peer-wiener', action='store_true')
    candidate.add_argument('--wiener-phase', action='store_true')
    candidate.add_argument('--wiener-reestimate', action='store_true')
    candidate.add_argument('--wiener-complex', action='store_true')
    candidate.add_argument('--wiener-debias', action='store_true')
    candidate.add_argument('--wiener-shape', action='store_true')
    candidate.add_argument('--wiener-shape-stable', action='store_true')
    candidate.add_argument('--wiener-exact-shape', action='store_true')
    candidate.add_argument('--wiener-exact-peer', action='store_true')
    candidate.add_argument('--wiener-direction-calibrated', action='store_true')
    candidate.add_argument('--wiener-factorized-shape', action='store_true')
    candidate.add_argument('--wiener-private-response', action='store_true')
    candidate.add_argument('--wiener-joint-shape', action='store_true')
    candidate.add_argument('--wiener-balanced-direction', action='store_true')
    candidate.add_argument('--wiener-packet-geometry', action='store_true')
    candidate.add_argument('--wiener-spectral-direction', action='store_true')
    candidate.add_argument('--wiener-band-supervision', action='store_true')
    candidate.add_argument('--wiener-carrier-prior', action='store_true')
    candidate.add_argument('--wiener-fixed-carrier-prior', action='store_true')
    candidate.add_argument('--wiener-middle-phase', action='store_true')
    candidate.add_argument('--wiener-full-phase', action='store_true')
    candidate.add_argument('--wiener-outer-phase', action='store_true')
    candidate.add_argument('--wiener-split-outer-phase', action='store_true')
    candidate.add_argument('--wiener-near-noise-ladder', action='store_true')
    candidate.add_argument('--wiener-peer-signal-prior', action='store_true')
    candidate.add_argument('--solver-amplitude-gate', action='store_true')
    candidate.add_argument('--multiscale-phase', action='store_true')
    candidate.add_argument('--signature-phase', action='store_true')
    candidate.add_argument('--signature-distill', action='store_true')
    candidate.add_argument('--signature-cross-channel', action='store_true')
    candidate.add_argument('--recovery-cross-channel', action='store_true')
    candidate.add_argument('--complex-shape', action='store_true')
    candidate.add_argument('--solver-received-gate', action='store_true')
    candidate.add_argument('--received-unroll', action='store_true')
    candidate.add_argument('--received-spectral-peer', action='store_true')
    candidate.add_argument('--received-continuation', action='store_true')
    candidate.add_argument('--received-band-mixer', action='store_true')
    candidate.add_argument('--received-complement', action='store_true')
    candidate.add_argument('--received-proxy-margin', action='store_true')
    candidate.add_argument('--r31-residual-split', action='store_true')
    candidate.add_argument('--r31-residual-reliability', action='store_true')
    candidate.add_argument('--r31-context-prior', action='store_true')
    candidate.add_argument('--r31-direction', action='store_true')
    candidate.add_argument('--r31-risk-mix', action='store_true')
    candidate.add_argument('--r31-aperture-complement', action='store_true')
    candidate.add_argument('--r31-aperture-from-r31', action='store_true')
    candidate.add_argument('--r31-direction-dose', action='store_true')
    candidate.add_argument('--r31-native-evidence', action='store_true')
    candidate.add_argument('--r31-packet-direction', action='store_true')
    candidate.add_argument('--r31-native-budget', action='store_true')
    candidate.add_argument('--r31-split-direction', action='store_true')
    candidate.add_argument('--r31-paired-private', action='store_true')
    candidate.add_argument('--r31-edge-context', choices=tuple(R31_EDGE_RUNS))
    candidate.add_argument('--r31-native-transfer', choices=tuple(R31_TRANSFER_RUNS))
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        rt = {key: rt[key] for key in ('project', 'python', 'frozen_sources')}
        runs = PurePosixPath(rt['project']) / 'runs'
        releases = runs.parent / 'releases'
        data = releases / f'{DATA_RUN}-release' / 'data'
        aperture_complement = args.r31_aperture_complement or args.r31_aperture_from_r31
        split_direction = (args.r31_split_direction or args.r31_paired_private
                           or bool(args.r31_edge_context) or bool(args.r31_native_transfer))
        native_budget = args.r31_native_budget or split_direction
        packet_direction = args.r31_packet_direction or native_budget
        direction_dose = args.r31_direction_dose or args.r31_native_evidence or packet_direction
        if (args.r31_residual_split or args.r31_residual_reliability or args.r31_context_prior
                or args.r31_direction or args.r31_risk_mix or aperture_complement or direction_dose):
            reliability = args.r31_residual_reliability
            run = R31_RELIABILITY_RUN if reliability else R31_SPLIT_RUN
            if args.r31_context_prior:
                run = R31_CONTEXT_PRIOR_RUN
            if args.r31_direction:
                run = R31_DIRECTION_RUN
            if args.r31_risk_mix:
                run = R31_RISK_MIX_RUN
            if aperture_complement:
                run = R31_APERTURE_BASE_RUN if args.r31_aperture_from_r31 else R31_APERTURE_RUN
            if direction_dose:
                run = R31_NATIVE_EVIDENCE_RUN if args.r31_native_evidence else R31_DIRECTION_DOSE_RUN
            if packet_direction:
                run = R31_PACKET_DIRECTION_RUN
            if args.r31_native_budget:
                run = R31_NATIVE_BUDGET_RUN
            if args.r31_split_direction:
                run = R31_SPLIT_DIRECTION_RUN
            if args.r31_paired_private:
                run = R31_PAIRED_PRIVATE_RUN
            if args.r31_edge_context:
                run = R31_EDGE_RUNS[args.r31_edge_context]
            if args.r31_native_transfer:
                run = R31_TRANSFER_RUNS[args.r31_native_transfer]
            rt.update(run_id=run, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                      run_root=str(runs / run), release_root=str(releases / f'{run}-release'),
                      source_root=str(data / 'source'), target_root=str(data / 'target'),
                      classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
                      w24_release_root=str(releases / f'{W24_RUN}-release'),
                      training_release_root=str(releases / f'{TRAIN_RUN}-release'),
                      old_run=str(runs / OLD_RUN), fit_root=str(runs / WIENER_SHAPE_RUN),
                      wiener_shape_fit_root=str(runs / WIENER_SHAPE_RUN),
                      wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN),
                      wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN),
                      wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
                      train=args.r31_native_transfer not in (WRITEBACK_ARM, LOCAL_SIGNATURE_ARM),
                      r31_residual_split=True, r31_reliability=reliability,
                      r31_context_prior=args.r31_context_prior, r31_direction=args.r31_direction,
                      r31_risk_mix=args.r31_risk_mix, r31_aperture_complement=aperture_complement,
                      r31_aperture_from_r31=args.r31_aperture_from_r31, r31_direction_dose=direction_dose,
                      r31_native_evidence=args.r31_native_evidence,
                      r31_packet_direction=packet_direction, r31_native_budget=native_budget,
                      r31_split_direction=split_direction, r31_paired_private=args.r31_paired_private,
                      r31_edge_context=args.r31_edge_context,
                      r31_native_transfer=args.r31_native_transfer,
                      wiener_shape=True, paired_identity=True,
                      peer_reference=True, expanded_peer=True, noise_redraw=True,
                      center_phase=True, phase_anchor=True, gpu_min_free_mib=6144,
                      allowed_gpus=[3, 6] if args.r31_native_transfer == 'native_local' else
                      [1, 2] if args.r31_native_transfer == 'native_peer' else
                      [4, 7, 0] if args.r31_native_transfer == 'native_open' else
                      [3, 6] if args.r31_native_transfer == 'native_phase_closure' else
                      [1, 2] if args.r31_native_transfer == 'native_relative_envelope' else
                      [4, 7, 0] if args.r31_native_transfer == 'native_exact_endpoint' else
                      [3, 6] if args.r31_native_transfer == 'native_coverage_receiver' else
                      [1, 2] if args.r31_native_transfer == 'native_coverage_propagation' else
                      [4, 7, 0] if args.r31_native_transfer == 'native_coverage_joint' else
                      [6, 2] if args.r31_native_transfer == 'native_unroll_diagonal' else
                      [7, 2] if args.r31_native_transfer == 'native_unroll_coupled' else
                      [1, 3, 6] if args.r31_native_transfer == 'native_signal_augmentation' else
                      [7, 2, 4] if args.r31_native_transfer == 'native_signal_response' else
                      [1, 4] if args.r31_native_transfer == 'native_recorded_augmentation' else
                      [2, 6] if args.r31_native_transfer == 'native_recorded_response' else
                      [3, 7] if args.r31_native_transfer == 'native_recorded_crossed' else
                      [1, 4] if args.r31_native_transfer == 'native_long_training' else
                      [2, 6] if args.r31_native_transfer == 'native_large_panel' else
                      [3, 7] if args.r31_native_transfer == 'native_large_noise_levels' else
                      [1, 3] if args.r31_native_transfer == 'native_peer_scalar' else
                      [2, 6] if args.r31_native_transfer == 'native_peer_fir' else
                      [7, 4] if args.r31_native_transfer == 'native_peer_legacy' else
                      [1, 4] if args.r31_native_transfer == 'native_noise_cross_aug' else
                      [2, 6] if args.r31_native_transfer == 'native_noise_cross_full' else
                      [3] if args.r31_native_transfer == 'native_noise_cross_untouched' else
                      [7] if args.r31_native_transfer == 'native_noise_cross_dual_band' else
                      [2, 6] if args.r31_native_transfer == 'native_trajectory_rollout' else
                      [7, 4] if args.r31_native_transfer == 'native_trajectory_replay' else
                      [1, 4] if args.r31_native_transfer == 'native_tangent_preserve' else
                      [2, 7] if args.r31_native_transfer == 'native_tangent_estimate' else
                      [1, 4] if args.r31_native_transfer == 'native_noise_law_scalar' else
                      [2, 7] if args.r31_native_transfer == 'native_noise_law_improper' else
                      [1, 4] if args.r31_native_transfer == 'native_wavelet_shape' else
                      [2, 7] if args.r31_native_transfer == 'native_wavelet_detail' else
                      [4, 3] if args.r31_native_transfer == 'native_wavelet_reliability' else
                      [2, 3] if args.r31_native_transfer == 'native_joint_direct' else
                      [4, 7] if args.r31_native_transfer == 'native_joint_precision' else
                      [2, 3] if args.r31_native_transfer == 'native_local_direction_bank' else
                      [4, 7] if args.r31_native_transfer == 'native_local_direction_free' else
                      [1] if args.r31_native_transfer == 'native_regional_direction' else
                      [7] if args.r31_native_transfer == 'native_regional_direction_balanced' else
                      [2, 3] if args.r31_native_transfer == 'native_boundary_direct' else
                      [4, 7] if args.r31_native_transfer == 'native_boundary_paired' else
                      [1] if args.r31_native_transfer == 'native_boundary_oracle_supervision' else
                      [4] if args.r31_native_transfer == 'native_packet_spectral' else
                      [2] if args.r31_native_transfer == 'native_packet_spectral_noise' else
                      [4] if args.r31_native_transfer == 'native_spectral_fixed_dose' else
                      [2] if args.r31_native_transfer == 'native_spectral_fixed_dose_structure' else
                      [4] if args.r31_native_transfer in ('native_spectral_bias_direct', 'native_spectral_bias_mean') else
                      [2] if args.r31_native_transfer in ('native_spectral_bias_redraw', 'native_spectral_bias_mean_private') else
                      [3] if args.r31_native_transfer == 'native_dose_refinement' else
                      [2] if args.r31_native_transfer == 'native_consensus_alternating' else
                      [4] if args.r31_native_transfer == 'native_consensus_dual' else
                      [2] if args.r31_native_transfer == 'native_blind_same_chirp' else
                      [4] if args.r31_native_transfer == 'native_blind_cross_chirp' else
                      [2] if args.r31_native_transfer == INDEPENDENT_ARM else
                      [4] if args.r31_native_transfer == CROSSED_ARM else
                      [2] if args.r31_native_transfer == WAVE_ARM else
                      [4] if args.r31_native_transfer == REPEAT_ARM else
                      [4] if args.r31_native_transfer == WRITEBACK_ARM else
                      [4] if args.r31_native_transfer == LOCAL_SIGNATURE_ARM else
                      [2] if args.r31_native_transfer == PHYSICAL_DIRECTION_ARM else
                      COORDINATE_GPUS[args.r31_native_transfer] if args.r31_native_transfer in COORDINATE_ARMS else
                      FUSION_GPUS[args.r31_native_transfer] if args.r31_native_transfer in FUSION_RUNS else
                      RANKING_GPUS[args.r31_native_transfer] if args.r31_native_transfer in RANKING_RUNS else
                      DELTA_PHASE_GPUS[args.r31_native_transfer] if args.r31_native_transfer in DELTA_PHASE_RUNS else
                      VISIBLE_GPUS[args.r31_native_transfer] if args.r31_native_transfer in VISIBLE_RUNS else
                      TASK_VISIBLE_GPUS[args.r31_native_transfer] if args.r31_native_transfer in TASK_VISIBLE_RUNS else
                      [4] if args.r31_native_transfer == R31_CANDIDATE_MIX_ARM else
                      [3, 6, 7] if args.r31_edge_context == 'edge_only' else
                      [1, 2, 4] if args.r31_edge_context == 'edge_context' else
                      [4, 6, 2] if args.r31_edge_context == 'edge_context_calibrated' else
                      [7, 0, 5] if args.r31_edge_context == 'edge_context_direct' else
                      [3, 6, 1] if (args.r31_native_budget or args.r31_paired_private) else
                      [7, 3, 6, 1] if direction_dose else
                      [7, 1, 6, 3] if args.r31_aperture_from_r31 else
                      [3, 7, 6, 1] if aperture_complement else
                      [7, 3, 6, 1] if args.r31_risk_mix else
                      [3, 7, 6, 1] if args.r31_direction else
                      [1, 6, 3, 7, 0, 2, 5] if args.r31_context_prior
                      else ([1, 5, 7, 2] if reliability else [3, 6, 0]))
            rt['external_releases'] = [rt[key] for key in (
                'source_root', 'target_root', 'classifier_root', 'dura_parent', 'w24_release_root',
                'training_release_root', 'old_run', 'fit_root', 'wiener_debias_fit_root', 'wiener_complex_fit_root',
                'wiener_phase_fit_root', 'wiener_fit_root',
            )]
            if args.r31_risk_mix or aperture_complement or direction_dose:
                rt['direction_root'] = str(runs / R31_DIRECTION_RUN)
                rt['external_releases'].append(rt['direction_root'])
            if aperture_complement or direction_dose:
                rt['risk_mix_root'] = str(runs / R31_RISK_MIX_RUN)
                rt['external_releases'].append(rt['risk_mix_root'])
            if args.r31_edge_context or args.r31_native_transfer:
                rt['edge_parent_root'] = str(runs / R31_PAIRED_PRIVATE_RUN)
                rt['external_releases'].append(rt['edge_parent_root'])
            writeback = args.r31_native_transfer in (
                WRITEBACK_ARM, LOCAL_SIGNATURE_ARM, PHYSICAL_DIRECTION_ARM, *COORDINATE_ARMS, *FUSION_RUNS,
                *RANKING_RUNS, *DELTA_PHASE_RUNS, *VISIBLE_RUNS, *TASK_VISIBLE_RUNS, *DIRECTION_METRIC_ARMS)
            consensus = writeback or args.r31_native_transfer in (*CONSENSUS_ARMS, *MOMENT_ARMS)
            blind_prior = args.r31_native_transfer in BLIND_ARMS
            candidate_mix = args.r31_native_transfer == R31_CANDIDATE_MIX_ARM
            bias_split = consensus or blind_prior or candidate_mix or args.r31_native_transfer in (
                                                       'native_spectral_bias_direct', 'native_spectral_bias_redraw',
                                                       'native_spectral_bias_mean', 'native_spectral_bias_mean_private',
                                                       'native_dose_refinement')
            if bias_split or args.r31_native_transfer in ('native_local_direction_bank', 'native_local_direction_free',
                                            'native_regional_direction', 'native_regional_direction_balanced',
                                            'native_boundary_direct', 'native_boundary_paired', 'native_boundary_oracle_supervision',
                                            'native_packet_spectral', 'native_packet_spectral_noise',
                                            'native_spectral_fixed_dose', 'native_spectral_fixed_dose_structure'):
                rt['local_direction_parent'] = str(runs / R31_TRANSFER_RUNS['native_joint_precision'])
                rt['external_releases'].append(rt['local_direction_parent'])
            if bias_split or args.r31_native_transfer in ('native_boundary_direct', 'native_boundary_paired', 'native_boundary_oracle_supervision',
                                            'native_packet_spectral', 'native_packet_spectral_noise',
                                            'native_spectral_fixed_dose', 'native_spectral_fixed_dose_structure'):
                rt['boundary_parent_root'] = str(runs / R31_TRANSFER_RUNS['native_regional_direction'])
                rt['external_releases'].append(rt['boundary_parent_root'])
            if bias_split or args.r31_native_transfer in ('native_spectral_fixed_dose', 'native_spectral_fixed_dose_structure'):
                rt['fixed_dose_parent'] = str(runs / R31_TRANSFER_RUNS['native_packet_spectral_noise'])
                rt['external_releases'].append(rt['fixed_dose_parent'])
            if bias_split:
                rt['fixed_bias_parent'] = str(runs / R31_TRANSFER_RUNS['native_spectral_fixed_dose_structure'])
                rt['external_releases'].append(rt['fixed_bias_parent'])
            if args.r31_native_transfer == 'native_dose_refinement':
                rt['dose_refinement_parent'] = str(runs / R31_TRANSFER_RUNS['native_spectral_bias_redraw'])
                rt['external_releases'].append(rt['dose_refinement_parent'])
            if consensus:
                rt['consensus_parent'] = str(runs / R31_TRANSFER_RUNS[CONSENSUS_PARENT])
                rt['external_releases'].append(rt['consensus_parent'])
            if writeback:
                rt['writeback_parent'] = str(runs / R31_TRANSFER_RUNS[CROSSED_ARM])
                rt['external_releases'].append(rt['writeback_parent'])
            if args.r31_native_transfer in TASK_VISIBLE_RUNS:
                rt['fit_in_w24_archive'] = True
                rt['visible_task_parent'] = str(runs / VISIBLE_RUNS[VISIBLE_NOISE_ARM])
                rt['external_releases'].append(rt['visible_task_parent'])
            if args.r31_native_transfer in CALIBRATION_ARMS:
                rt['margin_task_parent'] = str(runs / TASK_VISIBLE_RUNS[GUARD_ARM])
                rt['external_releases'].append(rt['margin_task_parent'])
            if args.r31_native_transfer == LOCAL_SIGNATURE_ARM:
                rt['wave_root'] = str(runs / R31_TRANSFER_RUNS[WAVE_ARM])
                rt['external_releases'].append(rt['wave_root'])
            if blind_prior:
                rt['blind_prior_parent'] = str(runs / R31_TRANSFER_RUNS[BLIND_PARENT])
                rt['external_releases'].append(rt['blind_prior_parent'])
            if candidate_mix:
                rt['learned_checkpoint'] = str(runs / R31_TRANSFER_RUNS[CONSENSUS_PARENT])
                rt['consensus_parent'] = rt['blind_prior_parent'] = rt['learned_checkpoint']
                rt['candidate_roots'] = [str(runs / run) for run in (*CONSENSUS_ARMS.values(), *BLIND_ARMS.values())]
                rt['external_releases'].extend((rt['learned_checkpoint'], *rt['candidate_roots']))
            return release(Path.cwd(), args.output, rt, args.ssh_config)
        coherent_phase = args.coherent_phase or args.split_amplitude or args.local_peer or args.phase_pair
        slow_phase = args.slow_phase or coherent_phase or args.phase_increment
        wiener_phase = args.wiener_phase or args.wiener_reestimate
        wiener_shape = args.wiener_shape or args.wiener_shape_stable
        exact_peer = args.wiener_exact_peer or args.wiener_direction_calibrated or args.wiener_factorized_shape
        outer_phase = args.wiener_outer_phase or args.wiener_split_outer_phase or args.wiener_near_noise_ladder
        phase_direction = args.wiener_middle_phase or args.wiener_full_phase or outer_phase
        spectral = args.wiener_spectral_direction or args.wiener_band_supervision or phase_direction
        balanced = args.wiener_balanced_direction or args.wiener_packet_geometry or spectral
        carrier_prior = args.wiener_carrier_prior or args.wiener_fixed_carrier_prior
        joint = args.wiener_joint_shape or carrier_prior or args.wiener_peer_signal_prior
        paired_response = args.wiener_private_response or joint or balanced
        received_unroll = (args.received_unroll or args.received_spectral_peer or args.received_continuation
                           or args.received_band_mixer or args.received_complement or args.received_proxy_margin)
        frozen_receive_head = args.solver_received_gate or received_unroll
        complex_shape = args.complex_shape or frozen_receive_head
        recovery_cross_channel = args.recovery_cross_channel or complex_shape
        signature_distill = args.signature_distill or recovery_cross_channel
        signature_phase = args.signature_phase or signature_distill or args.signature_cross_channel
        multiscale_phase = args.multiscale_phase or signature_phase
        exact_shape = (args.wiener_exact_shape or exact_peer or paired_response
                       or args.solver_amplitude_gate or multiscale_phase)
        distillation = args.wiener_debias or wiener_shape
        wiener_family = args.wiener_complex or distillation or wiener_phase or exact_shape
        center_phase = (args.center_phase or args.phase_anchor or args.local_phase or slow_phase
                        or args.spectral_residual or args.peer_wiener or wiener_family)
        peer_reference = args.peer_reference or args.reestimate or args.expanded_peer or args.noise_redraw or center_phase
        train = args.paired_identity or (peer_reference and not (
            args.reestimate or args.phase_anchor or args.split_amplitude or args.wiener_reestimate
        ))
        paired_identity = args.paired_identity or peer_reference
        run = next(name for active, name in ((args.reestimate, REESTIMATE_RUN), (args.peer_reference, PEER_RUN),
                   (args.expanded_peer, EXPANDED_RUN), (args.noise_redraw, REDRAW_RUN),
                   (args.center_phase, CENTER_PHASE_RUN), (args.phase_anchor, PHASE_ANCHOR_RUN),
                   (args.local_phase, LOCAL_PHASE_RUN), (args.slow_phase, SLOW_PHASE_RUN),
                   (args.coherent_phase, COHERENT_PHASE_RUN), (args.split_amplitude, SPLIT_AMPLITUDE_RUN),
                   (args.phase_increment, PHASE_INCREMENT_RUN), (args.local_peer, LOCAL_PEER_RUN),
                   (args.phase_pair, PHASE_PAIR_RUN), (args.spectral_residual, SPECTRAL_RESIDUAL_RUN),
                   (args.peer_wiener, PEER_WIENER_RUN), (args.wiener_phase, WIENER_PHASE_RUN),
                   (args.wiener_reestimate, WIENER_REESTIMATE_RUN),
                   (args.wiener_complex, WIENER_COMPLEX_RUN),
                   (args.wiener_debias, WIENER_DEBIAS_RUN),
                   (args.wiener_shape, WIENER_SHAPE_RUN),
                   (args.wiener_shape_stable, WIENER_SHAPE_STABLE_RUN),
                   (args.wiener_exact_shape, WIENER_EXACT_SHAPE_RUN),
                   (args.wiener_exact_peer, WIENER_EXACT_PEER_RUN),
                   (args.wiener_direction_calibrated, WIENER_DIRECTION_RUN),
                   (args.wiener_factorized_shape, WIENER_FACTORIZED_RUN),
                   (args.wiener_private_response, WIENER_PRIVATE_RESPONSE_RUN),
                   (args.wiener_joint_shape, WIENER_JOINT_SHAPE_RUN),
                   (args.wiener_balanced_direction, WIENER_BALANCED_RUN),
                   (args.wiener_packet_geometry, WIENER_PACKET_GEOMETRY_RUN),
                   (args.wiener_spectral_direction, WIENER_SPECTRAL_DIRECTION_RUN),
                   (args.wiener_band_supervision, WIENER_BAND_SUPERVISION_RUN),
                   (args.wiener_carrier_prior, WIENER_CARRIER_PRIOR_RUN),
                   (args.wiener_fixed_carrier_prior, WIENER_FIXED_CARRIER_PRIOR_RUN),
                   (args.wiener_middle_phase, WIENER_MIDDLE_PHASE_RUN),
                   (args.wiener_full_phase, WIENER_FULL_PHASE_RUN),
                   (args.wiener_outer_phase, WIENER_OUTER_PHASE_RUN),
                   (args.wiener_split_outer_phase, WIENER_SPLIT_OUTER_PHASE_RUN),
                   (args.wiener_near_noise_ladder, WIENER_NEAR_LADDER_RUN),
                   (args.wiener_peer_signal_prior, WIENER_PEER_SIGNAL_PRIOR_RUN),
                   (args.solver_amplitude_gate, SOLVER_AMPLITUDE_RUN),
                   (args.solver_received_gate, SOLVER_RECEIVED_RUN),
                   (args.received_unroll, RECEIVED_UNROLL_RUN),
                   (args.received_spectral_peer, SPECTRAL_PEER_RUN),
                   (args.received_continuation, RECEIVED_CONTINUATION_RUN),
                   (args.received_band_mixer, RECEIVED_BAND_MIXER_RUN),
                   (args.received_complement, RECEIVED_COMPLEMENT_RUN),
                   (args.received_proxy_margin, RECEIVED_PROXY_MARGIN_RUN),
                   (args.complex_shape, MULTISCALE_COMPLEX_RUN),
                   (args.recovery_cross_channel, RECOVERY_CHANNEL_RUN),
                   (args.signature_cross_channel, SIGNATURE_CHANNEL_RUN), (args.signature_distill, SIGNATURE_DISTILL_RUN),
                   (args.signature_phase, SIGNATURE_PHASE_RUN),
                   (args.multiscale_phase, MULTISCALE_PHASE_RUN),
                   (args.paired_identity, PAIRED_RUN), (True, RUN)) if active)
        fit_run = next(name for active, name in ((frozen_receive_head, MULTISCALE_COMPLEX_RUN),
                       (train, run), (args.phase_anchor, CENTER_PHASE_RUN),
                       (args.split_amplitude, COHERENT_PHASE_RUN), (args.reestimate, PEER_RUN),
                       (args.wiener_reestimate, WIENER_PHASE_RUN), (True, FIT_RUN)) if active)
        rt.update(run_id=run, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                  run_root=str(runs / run), release_root=str(releases / f'{run}-release'),
                  source_root=str(data / 'source'), target_root=str(data / 'target'),
                  classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
                  w24_release_root=str(releases / f'{W24_RUN}-release'),
                  training_release_root=str(releases / f'{TRAIN_RUN}-release'),
                  old_run=str(runs / OLD_RUN), fit_root=str(runs / fit_run),
                  paired_identity=paired_identity, peer_reference=peer_reference, train=train,
                  reestimate=args.reestimate or args.wiener_reestimate, reestimate_phase=args.wiener_reestimate,
                  expanded_peer=args.expanded_peer or args.peer_wiener or wiener_family,
                  noise_redraw=(args.noise_redraw or args.phase_pair or distillation or paired_response
                                or args.solver_amplitude_gate or multiscale_phase),
                  center_phase=center_phase,
                  phase_anchor=(args.phase_anchor or slow_phase or args.spectral_residual or args.peer_wiener
                                or args.wiener_phase or args.wiener_complex or distillation or exact_shape),
                  local_phase=args.local_phase or slow_phase,
                  slow_phase=slow_phase, coherent_phase=coherent_phase, split_amplitude=args.split_amplitude,
                  phase_increment=args.phase_increment, local_peer=args.local_peer, phase_pair=args.phase_pair,
                  spectral_residual=args.spectral_residual, peer_wiener=args.peer_wiener, wiener_phase=wiener_phase,
                  wiener_complex=args.wiener_complex, wiener_debias=args.wiener_debias, wiener_shape=wiener_shape,
                  shape_stable=args.wiener_shape_stable, wiener_exact_shape=exact_shape, exact_peer=exact_peer,
                  direction_calibrated=args.wiener_direction_calibrated,
                  factorized_shape=args.wiener_factorized_shape,
                  private_response=args.wiener_private_response,
                  joint_shape_geometry=joint, carrier_prior=carrier_prior,
                  fixed_carrier_prior=args.wiener_fixed_carrier_prior,
                  balanced_directions=balanced, packet_geometry=args.wiener_packet_geometry,
                  spectral_directions=spectral, band_supervision=args.wiener_band_supervision,
                  middle_phase=args.wiener_middle_phase, full_phase=args.wiener_full_phase,
                  outer_phase=outer_phase, split_outer_phase=args.wiener_split_outer_phase,
                  near_noise_ladder=args.wiener_near_noise_ladder,
                  peer_signal_prior=args.wiener_peer_signal_prior,
                  solver_amplitude_gate=args.solver_amplitude_gate,
                  solver_received_gate=args.solver_received_gate,
                  received_unroll=received_unroll, received_spectral_peer=args.received_spectral_peer,
                  received_continuation=args.received_continuation, received_band_mixer=args.received_band_mixer,
                  received_complement=args.received_complement,
                  received_proxy_margin=args.received_proxy_margin,
                  multiscale_phase=multiscale_phase, signature_phase=signature_phase, signature_distill=signature_distill,
                  signature_cross_channel=args.signature_cross_channel,
                  recovery_cross_channel=recovery_cross_channel, complex_shape=complex_shape,
                  allowed_gpus=([3, 7, 0, 2, 6] if frozen_receive_head else
                                [7, 0, 2, 6, 3] if signature_distill else
                                [3, 0, 2, 6, 7] if args.wiener_shape_stable or exact_peer or paired_response
                                or args.solver_amplitude_gate or multiscale_phase
                                else [0, 2, 6, 7] if args.peer_reference or args.expanded_peer or args.center_phase or (slow_phase and train)
                                else [7, 0, 2, 6]))
        rt['external_releases'] = [rt[key] for key in ('source_root', 'target_root', 'classifier_root',
                                   'dura_parent', 'w24_release_root', 'old_run')]
        rt['external_releases'].append(rt['training_release_root' if train else 'fit_root'])
        if frozen_receive_head:
            rt['external_releases'].append(rt['fit_root'])
        if args.received_band_mixer or args.received_complement or args.received_proxy_margin:
            rt['continuation_root'] = str(runs / RECEIVED_CONTINUATION_RUN)
            rt['external_releases'].append(rt['continuation_root'])
        if args.received_complement or args.received_proxy_margin:
            rt['band_mixer_root'] = str(runs / RECEIVED_BAND_MIXER_RUN)
            rt['external_releases'].append(rt['band_mixer_root'])
        if args.received_proxy_margin:
            rt['complement_root'] = str(runs / RECEIVED_COMPLEMENT_RUN)
            rt['packet_comparator_root'] = str(runs / SIGNATURE_CHANNEL_RUN)
            rt['external_releases'].extend(rt[key] for key in ('complement_root', 'packet_comparator_root'))
        if args.split_amplitude:
            rt['amplitude_fit_root'] = str(runs / EXPANDED_RUN)
            rt['external_releases'].append(rt['amplitude_fit_root'])
        if wiener_family:
            rt['wiener_fit_root'] = str(runs / PEER_WIENER_RUN)
            rt['external_releases'].append(rt['wiener_fit_root'])
        if args.wiener_complex or distillation or exact_shape:
            rt['wiener_phase_fit_root'] = str(runs / WIENER_PHASE_RUN)
            rt['external_releases'].append(rt['wiener_phase_fit_root'])
        if distillation or exact_shape:
            rt['wiener_complex_fit_root'] = str(runs / WIENER_COMPLEX_RUN)
            rt['external_releases'].append(rt['wiener_complex_fit_root'])
        if wiener_shape or exact_shape:
            rt['wiener_debias_fit_root'] = str(runs / WIENER_DEBIAS_RUN)
            rt['external_releases'].append(rt['wiener_debias_fit_root'])
        if exact_shape:
            rt['wiener_shape_fit_root'] = str(runs / WIENER_SHAPE_RUN)
            rt['external_releases'].append(rt['wiener_shape_fit_root'])
        if args.wiener_direction_calibrated or args.wiener_factorized_shape:
            rt['wiener_exact_peer_fit_root'] = str(runs / WIENER_EXACT_PEER_RUN)
            rt['external_releases'].append(rt['wiener_exact_peer_fit_root'])
        if balanced:
            rt['wiener_joint_shape_fit_root'] = str(runs / WIENER_JOINT_SHAPE_RUN)
            rt['external_releases'].append(rt['wiener_joint_shape_fit_root'])
        if args.wiener_packet_geometry or spectral:
            rt['wiener_balanced_fit_root'] = str(runs / WIENER_BALANCED_RUN)
            rt['external_releases'].append(rt['wiener_balanced_fit_root'])
        if args.wiener_band_supervision or phase_direction:
            rt['wiener_spectral_fit_root'] = str(runs / WIENER_SPECTRAL_DIRECTION_RUN)
            rt['external_releases'].append(rt['wiener_spectral_fit_root'])
        if phase_direction:
            rt['wiener_band_fit_root'] = str(runs / WIENER_BAND_SUPERVISION_RUN)
            rt['external_releases'].append(rt['wiener_band_fit_root'])
        if outer_phase:
            rt['wiener_middle_phase_fit_root'] = str(runs / WIENER_MIDDLE_PHASE_RUN)
            rt['external_releases'].append(rt['wiener_middle_phase_fit_root'])
        if (signature_distill or args.signature_cross_channel) and not frozen_receive_head:
            teacher = runs / SIGNATURE_PHASE_RUN
            rt['signature_source_root'] = str(teacher)
            rt['external_releases'].extend(str(teacher / name)
                                           for name in ('fit.json', 'smoke.json', 'source-signature.pt'))
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        phases = ('predict-source', 'score-source', 'predict-target')
        if rt.get('train', rt.get('paired_identity', False)):
            phases = ('fit', *phases)
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__, phases=phases)
    elif args.phase == 'score-source':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('Independent source truth scorer must run without GPUs')
        modes, contrasts = MODES, CONTRASTS
        if rt.get('reestimate', False):
            modes += (REESTIMATED_MODE,)
            contrasts += tuple((REESTIMATED_MODE, ref) for ref in TARGET_MODES)
        if rt.get('phase_anchor', False):
            modes += (PHASE_ANCHOR_MODE, EXACT_PHASE_ANCHOR_MODE)
            contrasts += tuple((PHASE_ANCHOR_MODE, ref) for ref in TARGET_MODES)
            contrasts += ((EXACT_PHASE_ANCHOR_MODE, 'exact_noise_anchored'), (EXACT_PHASE_ANCHOR_MODE, 'exact_noise'))
        if rt.get('solver_amplitude_gate', False):
            modes += SOLVER_SOURCE_MODES
            contrasts += (('amplitude_oracle', PHASE_ANCHOR_MODE), ('amplitude_oracle', 'chirp_noise_only'),
                          ('exact_noise_amplitude_gated', EXACT_PHASE_ANCHOR_MODE),
                          ('exact_noise_amplitude_gated', 'exact_noise'))
        if rt.get('solver_received_gate', False):
            modes += RECEIVED_SOURCE_MODES
            contrasts += (('received_projected', 'chirp_noise_only'), ('received_gated', 'chirp_noise_only'),
                          ('received_gated', 'received_projected'), ('exact_noise_received_gated', 'exact_noise'))
        if rt.get('received_unroll', False):
            first, second, exact = received_readout_modes(rt)
            modes += (first, second, exact)
            contrasts += ((first, 'chirp_noise_only'), (second, 'chirp_noise_only'), (second, first), (exact, 'exact_noise'))
        if rt.get('r31_residual_split', False):
            readouts = r31_residual_modes(rt)
            modes += readouts
            contrasts += tuple((mode, PHASE_ANCHOR_MODE) for mode in readouts)
            contrasts += tuple((readouts[-1], ref) for ref in readouts[:-1])
        score_source(args.runtime, modes=modes, contrasts=contrasts)
    else:
        activate(rt)
        {'fit': fit, 'predict-source': predict_source, 'predict-target': predict_target}[args.phase](rt)


if __name__ == '__main__':
    main()
