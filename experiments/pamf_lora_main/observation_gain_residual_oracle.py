"""Separate residual-gain capacity, disturbance, and receive action on frozen source packets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch

from . import observation_gain as restoration
from . import observation_gain_exact_source_v_action as exact
from . import observation_gain_receive_support as receive_support
from . import observation_gain_stage_fates as stage_fates
from . import observation_gain_stage_dose as stage_dose
from . import observation_gain_delivered_step as delivered_step
from . import observation_gain_stage_measurement_terms as measurement_terms
from . import simulator_disturbance_counterfactual as simulator_disturbance
from . import clean_operator_components, physical_inverse_inputs, post_correction_oracle
from . import stage_action_components, stage_action_probe
from . import simulator_joint_terms, simulator_measurement_carry, simulator_physical_noise_factorial
from .observation_gain import SOLVE_RELAXATION_BOUNDS, load_observation_restorer, radial_prior_activation, rms
from .observation_gain_action_components import oracle_batch
from .observation_gain_noise_axes import noise_interventions, nonzero, packet_norm
from .simulator_inversion import expected_noise_power as simulator_noise_power

replay = exact.replay
protocol = replay.protocol
read, write, atomic, shared = replay.read, replay.write, replay.atomic, replay.shared

RUN = "20261206-diagnostic-source-v-residual-oracle-lora-wisig-s2026120541-r119"
FACTORIAL_RUN = "20261206-diagnostic-source-v-disturbance-action-lora-wisig-s2026120541-r124"
TOTAL_AXES_RUN = "20261207-diagnostic-source-v-total-noise-axes-lora-wisig-s2026120541-r126"
DELIVERED_AXIS_RUN = "20261207-diagnostic-source-v-delivered-direction-lora-wisig-s2026120541-r131"
RECEIVER_DOSE_RUN = "20261207-diagnostic-source-v-receiver-dose-lora-wisig-s2026120541-r133"
PRECISION_DIRECTION_RUN = "20261207-diagnostic-source-v-precision-directions-lora-wisig-s2026120541-r135"
PRIOR_ACTION_RUN = "20261207-diagnostic-source-v-prior-action-lora-wisig-s2026120541-r136"
ACTION_GAUGE_RUN = "20261207-diagnostic-source-v-action-gauge-lora-wisig-s2026120541-r137"
STAGE_BALANCE_RUN = "20261207-diagnostic-source-v-stage-balance-lora-wisig-s2026120541-r139"
BAND_DIRECTION_RUN = "20261207-diagnostic-source-v-band-direction-lora-wisig-s2026120541-r140"
COMPLEX_PRIOR_RUN = "20261207-diagnostic-source-v-complex-prior-lora-wisig-s2026120541-r141"
PRIOR_COMPONENT_RUN = "20261207-diagnostic-source-v-prior-components-lora-wisig-s2026120541-r143"
PRIOR_SOLVE_OVERLAP_RUN = "20261207-diagnostic-source-v-prior-solve-overlap-lora-wisig-s2026120541-r144"
JOINT_OBSERVATION_RUN = "20261207-diagnostic-source-v-joint-observation-evidence-lora-wisig-s2026120541-r146"
SIMULATOR_ASSISTED_RUN = "20261207-diagnostic-source-v-simulator-assisted-lora-wisig-s2026120541-r147"
INVERSE_GAIN_RUN = "20261207-phase1-simulator-inverse-real-gain-lora-wisig-s2026120541-r148"
EARLY_REFERENCE_RUN = "20261207-diagnostic-source-v-early-late-reference-lora-wisig-s2026120541-r149"
REFERENCE_COORDINATE_RUN = "20261207-diagnostic-source-v-reference-coordinate-lora-wisig-s2026120541-r150"
SIMULATOR_PRECISION_RUN = "20261207-diagnostic-source-v-simulator-precision-lora-wisig-s2026120541-r152"
STAGE_FATES_RUN = "20261207-diagnostic-source-v-joint-stage-fates-lora-wisig-s2026120541-r154"
RECEIVE_SUPPORT_RUN = "20261207-diagnostic-source-v-receive-support-lora-wisig-s2026120541-r156"
SIMULATOR_JOINT_RUN = "20261207-phase1-simulator-joint-real-gain-lora-wisig-s2026120541-r158"
SIMULATOR_FIT_RUNS = (INVERSE_GAIN_RUN, SIMULATOR_JOINT_RUN)
STAGE_DOSE_RUN = "20261207-diagnostic-source-v-stage-dose-lora-wisig-s2026120541-r159"
DELIVERED_STEP_RUN = "20261207-diagnostic-source-v-delivered-step-lora-wisig-s2026120541-r160"
SIMULATOR_TERMS_RUN = "20261207-diagnostic-source-v-simulator-first-terms-lora-wisig-s2026120541-r162"
SIMULATOR_DISTURBANCE_RUN = "20261207-diagnostic-source-v-simulator-disturbance-direction-lora-wisig-s2026120541-r165"
SIMULATOR_CARRY_RUN = "20261207-diagnostic-source-v-simulator-measurement-carry-lora-wisig-s2026120541-r167"
SIMULATOR_CARRY_RECOVERY_RUN = "20261207-diagnostic-source-v-simulator-measurement-carry-recovery-lora-wisig-s2026120541-r168"
SIMULATOR_CARRY_RUNS = (SIMULATOR_CARRY_RUN, SIMULATOR_CARRY_RECOVERY_RUN)
SIMULATOR_PHYSICAL_NOISE_RUN = "20261207-diagnostic-source-v-physical-noise-precision-lora-wisig-s2026120541-r171"
SIMULATOR_NOISE_REPLAY_RUNS = (SIMULATOR_DISTURBANCE_RUN, *SIMULATOR_CARRY_RUNS, SIMULATOR_PHYSICAL_NOISE_RUN)
SIMULATOR_FROZEN_DIAGNOSTICS = {
    SIMULATOR_TERMS_RUN: simulator_joint_terms,
    SIMULATOR_DISTURBANCE_RUN: simulator_disturbance,
    **dict.fromkeys(SIMULATOR_CARRY_RUNS, simulator_measurement_carry),
    SIMULATOR_PHYSICAL_NOISE_RUN: simulator_physical_noise_factorial,
}
SIMULATOR_FROZEN_RUNS = tuple(SIMULATOR_FROZEN_DIAGNOSTICS)
STAGE_MEASUREMENT_TERMS_RUN = "20261207-diagnostic-source-v-carried-second-terms-lora-wisig-s2026120541-r169"
PHYSICAL_INVERSE_INPUTS_RUN = "20261207-diagnostic-source-v-physical-inverse-inputs-lora-wisig-s2026120541-r176"
CLEAN_OPERATOR_COMPONENTS_RUN = "20261207-diagnostic-source-v-clean-operator-components-lora-wisig-s2026120541-r177"
POST_CORRECTION_ORACLE_RUN = "20261207-diagnostic-source-v-post-correction-oracle-lora-wisig-s2026120541-r179"
STAGE_ACTION_RUN = "20261207-diagnostic-source-v-stage-action-lora-wisig-s2026120541-r183"
LATE_COMPONENTS_RUN = "20261207-diagnostic-source-v-late-action-components-lora-wisig-s2026120541-r188"
FROZEN_FIT_ONLY_RUNS = (PHYSICAL_INVERSE_INPUTS_RUN, CLEAN_OPERATOR_COMPONENTS_RUN)
FULL_PANELS = (*SIMULATOR_FIT_RUNS, STAGE_FATES_RUN, STAGE_DOSE_RUN, DELIVERED_STEP_RUN, STAGE_MEASUREMENT_TERMS_RUN,
               POST_CORRECTION_ORACLE_RUN, STAGE_ACTION_RUN, LATE_COMPONENTS_RUN,
               *FROZEN_FIT_ONLY_RUNS, *SIMULATOR_FROZEN_RUNS)
NATIVE_ONLY_RUNS = (STAGE_FATES_RUN, RECEIVE_SUPPORT_RUN, STAGE_DOSE_RUN, DELIVERED_STEP_RUN, STAGE_MEASUREMENT_TERMS_RUN,
                    CLEAN_OPERATOR_COMPONENTS_RUN)
MODULE = "experiments.pamf_lora_main.observation_gain_residual_oracle"
PARENT, ARM = protocol.GAIN_RESIDUAL_RUN, "rhs_adjoint"
MODES = ("raw", "learned", "off", "oracle_real", "oracle_real_capped", "exact_direction_equal",
         "exact_noise", "exact_action_noise", "strong_exact_noise", "strong_exact_action_noise")
CONTRASTS = (
    ("learned", "raw"), ("learned", "off"), ("learned", "strongest"),
    ("oracle_real", "learned"), ("oracle_real_capped", "learned"),
    ("exact_direction_equal", "oracle_real_capped"), ("exact_direction_equal", "learned"),
    ("exact_noise", "exact_direction_equal"), ("exact_noise", "learned"),
    ("exact_action_noise", "exact_noise"), ("strong_exact_noise", "exact_noise"),
    ("strong_exact_action_noise", "exact_action_noise"), ("strong_exact_action_noise", "strong_exact_noise"),
    ("strong_exact_action_noise", "strongest"),
)


FACTORIAL_MODES = ("raw", "learned", "off", "exact_noise", "exact_action", "exact_action_noise")
FACTORIAL_CONTRASTS = (
    ("learned", "raw"), ("learned", "off"), ("learned", "strongest"),
    ("exact_noise", "learned"), ("exact_action", "learned"), ("exact_action_noise", "learned"),
    ("exact_action_noise", "exact_noise"), ("exact_action_noise", "exact_action"),
    ("exact_action_noise", "strongest"),
)


TOTAL_MODES = ("raw", "learned", "off", "partial_direction", "exact_direction", "exact_dose",
               "partial_joint", "exact_noise")
TOTAL_CONTRASTS = (
    ("learned", "raw"), ("learned", "off"), ("learned", "strongest"),
    ("partial_direction", "learned"), ("exact_direction", "learned"), ("exact_dose", "learned"),
    ("partial_joint", "learned"), ("partial_joint", "partial_direction"), ("exact_noise", "learned"),
    ("exact_noise", "exact_direction"), ("exact_noise", "exact_dose"), ("exact_noise", "strongest"),
)


DELIVERED_MODES = ("raw", "learned", "off", "second_prior", "second_full", "learned_direction_best_dose",
                   "known_direction_same_dose", "known_direction_full_dose")
DELIVERED_CONTRASTS = (
    ("learned", "raw"), ("learned", "off"), ("second_prior", "learned"), ("second_full", "learned"),
    ("learned_direction_best_dose", "learned"), ("known_direction_same_dose", "learned"),
    ("known_direction_full_dose", "known_direction_same_dose"), ("known_direction_full_dose", "second_full"),
    ("known_direction_full_dose", "learned"), ("known_direction_full_dose", "strongest"),
)


RECEIVER_DOSE_ARMS = {
    "half_gain": (.5, 1.),
    "half_solve": (1., .5),
    "half_both": (.5, .5),
    "quarter_solve": (1., .25),
}
RECEIVER_DOSE_MODES = ("raw", "learned", "off", *RECEIVER_DOSE_ARMS, "receiver_off")
RECEIVER_DOSE_CONTRASTS = (
    ("learned", "raw"), ("learned", "off"), ("learned", "receiver_off"),
    *((arm, "learned") for arm in RECEIVER_DOSE_ARMS),
    ("half_both", "half_gain"), ("half_both", "half_solve"), ("half_both", "strongest"),
)


PRECISION_DIRECTIONS = {
    "estimated_low": (False, .2), "exact_low": (True, .2),
    "estimated_high": (False, .7), "exact_high": (True, .7),
}
PRECISION_DIRECTION_MODES = ("raw", "learned", "off", *PRECISION_DIRECTIONS)
PRECISION_DIRECTION_CONTRASTS = (
    ("learned", "off"), ("estimated_low", "learned"), ("estimated_high", "learned"),
    ("estimated_low", "off"), ("exact_low", "estimated_low"), ("exact_high", "estimated_high"),
    ("estimated_high", "estimated_low"), ("exact_high", "exact_low"),
    ("exact_low", "off"), ("exact_high", "off"), ("exact_low", "strongest"), ("exact_high", "strongest"),
)


PRIOR_FRACTION = .25
PRIOR_ACTION_MODES = ("raw", "learned", "off", "stage1", "prior", "equal_prior", "partial_prior",
                      "partial_unsolved", "exact_action", "partial_both", "aligned_clean")
PRIOR_ACTION_CONTRASTS = (
    ("learned", "off"), ("prior", "stage1"), ("off", "prior"),
    ("equal_prior", "off"), ("partial_prior", "off"), ("partial_unsolved", "prior"),
    ("partial_prior", "partial_unsolved"), ("exact_action", "off"), ("partial_both", "partial_prior"),
    ("partial_both", "exact_action"), ("partial_both", "strongest"), ("aligned_clean", "off"),
)


ACTION_GAUGE_MODES = ("raw", "learned", "off", "native_action", "aligned_action", "exact_noise",
                      "native_both", "aligned_both")
ACTION_GAUGE_CONTRASTS = (
    ("native_action", "off"), ("aligned_action", "native_action"), ("aligned_action", "off"),
    ("exact_noise", "off"), ("native_both", "native_action"), ("aligned_both", "aligned_action"),
    ("aligned_both", "native_both"), ("aligned_both", "exact_noise"), ("aligned_both", "off"),
    ("aligned_both", "strongest"),
)


STAGE_BALANCE_ARMS = {"half_first": (.5, 1.), "half_second_prior": (1., .5), "half_both": (.5, .5)}
STAGE_BALANCE_MODES = ("raw", "learned", "off", *STAGE_BALANCE_ARMS)
STAGE_BALANCE_CONTRASTS = (
    ("learned", "off"), *((key, "learned") for key in STAGE_BALANCE_ARMS),
    ("half_both", "half_first"), ("half_both", "half_second_prior"), ("half_both", "strongest"),
)


BAND_MODES = ("raw", "learned", "off", "half_both", "context_bands", "observed_bands", "canonical_bands")
BAND_CONTRASTS = (
    ("half_both", "learned"),
    *((mode, control) for mode in BAND_MODES[4:] for control in ("half_both", "learned", "strongest")),
    ("observed_bands", "context_bands"), ("canonical_bands", "observed_bands"),
)
BAND_FRACTION = .5
BAND_CONTRAST = .75


COMPLEX_PRIOR_MODES = ("raw", "learned", "off", "clipped_complex", "radial", "radial_matched")
COMPLEX_PRIOR_CONTRASTS = (
    *((mode, "learned") for mode in COMPLEX_PRIOR_MODES[3:]),
    ("radial", "clipped_complex"), ("radial_matched", "radial"), ("radial_matched", "strongest"),
)
PRIOR_COMPONENT_ARMS = ("scalar_half", "amplitude_weighted", "tangent_weighted")
PRIOR_COMPONENT_MODES = ("raw", "learned", "off", "first_solved", "baseline_prior",
                         *PRIOR_COMPONENT_ARMS, *(f"{arm}_prior" for arm in PRIOR_COMPONENT_ARMS))
PRIOR_COMPONENT_CONTRASTS = (
    ("baseline_prior", "first_solved"), ("learned", "baseline_prior"), ("scalar_half", "learned"),
    ("amplitude_weighted", "scalar_half"), ("tangent_weighted", "scalar_half"),
    ("amplitude_weighted", "tangent_weighted"),
    *((f"{arm}_prior", "first_solved") for arm in PRIOR_COMPONENT_ARMS),
    *((arm, f"{arm}_prior") for arm in PRIOR_COMPONENT_ARMS),
)
PRIOR_COMPONENT_FLOOR = .5
PRIOR_COMPONENT_FRACTION = .5
PRIOR_COMPONENT_ATTENUATION = .25
PRIOR_SOLVE_MODES = ("raw", "learned", "off", "first_solved", "physics_only", "scalar_half",
                     "dampen_aligned", "dampen_opposing")
PRIOR_SOLVE_CONTRASTS = (
    ("physics_only", "first_solved"), ("physics_only", "learned"), ("scalar_half", "physics_only"),
    ("dampen_aligned", "scalar_half"), ("dampen_opposing", "scalar_half"), ("dampen_aligned", "dampen_opposing"),
    ("physics_only", "strongest"), ("dampen_aligned", "physics_only"), ("dampen_opposing", "physics_only"),
)
PRIOR_SOLVE_MIN_RMS = 1e-5
JOINT_OBSERVATION_MODES = ("raw", "learned", "off", "first_solved", "noise_free_equal", "consistent_equal",
                           "exact_action_equal", "target_equal", "consistent_full")
JOINT_OBSERVATION_CONTRASTS = (
    ("learned", "first_solved"), ("noise_free_equal", "learned"), ("consistent_equal", "noise_free_equal"),
    ("exact_action_equal", "noise_free_equal"), ("target_equal", "consistent_equal"),
    ("consistent_full", "consistent_equal"), ("consistent_equal", "learned"), ("target_equal", "learned"),
    ("consistent_equal", "strongest"), ("target_equal", "strongest"),
)
SIMULATOR_ASSISTED_MODES = ("raw", "learned", "off", "native_timing", "solve_only", "sim_joint", "sim_joint_off",
                            "sim_power_joint", "sim_inverse")
SIMULATOR_ASSISTED_CONTRASTS = (
    ("native_timing", "learned"), ("solve_only", "native_timing"), ("sim_joint", "learned"), ("sim_joint", "solve_only"),
    ("sim_joint", "sim_joint_off"), ("sim_power_joint", "sim_joint"), ("sim_inverse", "sim_joint"),
    ("sim_inverse", "raw"), *((arm, "strongest") for arm in SIMULATOR_ASSISTED_MODES[3:]),
)
INVERSE_GAIN_MODES = ("raw", "learned", "off", "inverse", "inverse_fixed", "inverse_conditional")
INVERSE_GAIN_CONTRASTS = (
    ("inverse", "raw"), ("inverse_fixed", "inverse"), ("inverse_conditional", "inverse"),
    ("inverse_conditional", "inverse_fixed"), ("inverse_conditional", "learned"),
    *((arm, ref) for arm in INVERSE_GAIN_MODES[3:] for ref in ("strongest", "primary_control", "other_control")),
)
EARLY_REFERENCE_MODES = ("raw", "learned", "off", "coarse", "first_solved", "early_equal", "early_equal_final",
                         "late_equal", "early_half", "early_half_final", "full_timed_reference", "native_clean")
EARLY_REFERENCE_CONTRASTS = (
    ("first_solved", "coarse"), ("early_equal", "coarse"), ("early_equal", "first_solved"),
    ("late_equal", "first_solved"),
    ("early_equal", "late_equal"), ("early_equal_final", "early_equal"), ("early_equal_final", "learned"),
    ("early_half", "early_equal"), ("early_half_final", "early_half"), ("native_clean", "full_timed_reference"),
    *((arm, "strongest") for arm in ("early_equal_final", "late_equal", "early_half", "early_half_final", "full_timed_reference")),
)
REFERENCE_COORDINATE_FACTORS = {
    "canonical": (),
    "phase_only": ("phase",),
    "rms_only": ("rms",),
    "timing_only": ("timing",),
    "phase_rms": ("phase", "rms"),
    "phase_timing": ("phase", "timing"),
    "rms_timing": ("rms", "timing"),
    "full_reference": ("phase", "rms", "timing"),
}
REFERENCE_COORDINATE_MODES = ("raw", "learned", "off", "learned_latent", "native_clean", *REFERENCE_COORDINATE_FACTORS)
REFERENCE_COORDINATE_CONTRASTS = (
    ("canonical", "native_clean"), ("phase_only", "canonical"), ("rms_only", "canonical"),
    ("timing_only", "canonical"), ("full_reference", "phase_rms"), ("full_reference", "phase_timing"),
    ("full_reference", "rms_timing"), ("full_reference", "native_clean"), ("learned_latent", "learned"),
    ("learned_latent", "strongest"), ("phase_rms", "strongest"),
)
SIMULATOR_PRECISION_MODES = ("raw", "learned", "off", "reference_inverse", "scalar_discrepancy",
                            "full_precision", "full_discrepancy")
SIMULATOR_PRECISION_CONTRASTS = (
    ("reference_inverse", "raw"), ("scalar_discrepancy", "reference_inverse"),
    ("full_precision", "reference_inverse"), ("full_discrepancy", "full_precision"),
    ("full_discrepancy", "scalar_discrepancy"), ("full_discrepancy", "reference_inverse"),
    ("full_discrepancy", "strongest"), ("reference_inverse", "strongest"),
)


SIMULATOR_JOINT_MODES = ("raw", "learned", "off", "physical", "gain_off_fit", "gain_on",
                         "gain_on_readout_off", "first_stage")
SIMULATOR_JOINT_CONTRASTS = (
    ("physical", "raw"), ("gain_off_fit", "physical"), ("gain_on", "physical"),
    ("gain_on", "gain_off_fit"), ("gain_on", "gain_on_readout_off"),
    ("gain_on", "first_stage"), ("gain_on", "learned"), ("gain_on", "strongest"),
    ("gain_on", "primary_control"), ("gain_on", "other_control"),
)


class Diagnostic(NamedTuple):
    parent: str
    arm: str
    modes: tuple
    contrasts: tuple


def diagnostic(run_id):
    if run_id == RUN:
        return Diagnostic(PARENT, ARM, MODES, CONTRASTS)
    if run_id == FACTORIAL_RUN:
        return Diagnostic(protocol.TF_GAIN_RUN, "tf_real", FACTORIAL_MODES, FACTORIAL_CONTRASTS)
    if run_id == TOTAL_AXES_RUN:
        return Diagnostic(protocol.DELIVERED_GAIN_RUN, "delivered_total", TOTAL_MODES, TOTAL_CONTRASTS)
    if run_id == DELIVERED_AXIS_RUN:
        return Diagnostic(protocol.RELAXATION_RUN, "guided_step", DELIVERED_MODES, DELIVERED_CONTRASTS)
    if run_id == RECEIVER_DOSE_RUN:
        return Diagnostic(protocol.RECEIVER_CONTEXT_RUN, "receiver_coherent", RECEIVER_DOSE_MODES,
                          RECEIVER_DOSE_CONTRASTS)
    if run_id == PRECISION_DIRECTION_RUN:
        return Diagnostic(protocol.PRECISION_GAIN_RUN, "directional", PRECISION_DIRECTION_MODES,
                          PRECISION_DIRECTION_CONTRASTS)
    if run_id == PRIOR_ACTION_RUN:
        return Diagnostic(protocol.PRECISION_GAIN_RUN, "directional", PRIOR_ACTION_MODES, PRIOR_ACTION_CONTRASTS)
    if run_id == ACTION_GAUGE_RUN:
        return Diagnostic(protocol.PRECISION_GAIN_RUN, "directional", ACTION_GAUGE_MODES, ACTION_GAUGE_CONTRASTS)
    if run_id == STAGE_BALANCE_RUN:
        return Diagnostic(protocol.CANONICAL_PRIOR_RUN, "canonical_prior", STAGE_BALANCE_MODES,
                          STAGE_BALANCE_CONTRASTS)
    if run_id == BAND_DIRECTION_RUN:
        return Diagnostic(protocol.CANONICAL_PRIOR_RUN, "canonical_prior", BAND_MODES, BAND_CONTRASTS)
    if run_id == COMPLEX_PRIOR_RUN:
        return Diagnostic(protocol.CANONICAL_PRIOR_RUN, "canonical_prior", COMPLEX_PRIOR_MODES, COMPLEX_PRIOR_CONTRASTS)
    if run_id == PRIOR_COMPONENT_RUN:
        return Diagnostic(protocol.BOUNDED_ACTIVATION_RUN, "radial", PRIOR_COMPONENT_MODES, PRIOR_COMPONENT_CONTRASTS)
    if run_id == PRIOR_SOLVE_OVERLAP_RUN:
        return Diagnostic(protocol.BOUNDED_ACTIVATION_RUN, "radial", PRIOR_SOLVE_MODES, PRIOR_SOLVE_CONTRASTS)
    if run_id == JOINT_OBSERVATION_RUN:
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", JOINT_OBSERVATION_MODES, JOINT_OBSERVATION_CONTRASTS)
    if run_id == SIMULATOR_ASSISTED_RUN:
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", SIMULATOR_ASSISTED_MODES, SIMULATOR_ASSISTED_CONTRASTS)
    if run_id == INVERSE_GAIN_RUN:
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", INVERSE_GAIN_MODES, INVERSE_GAIN_CONTRASTS)
    if run_id == SIMULATOR_JOINT_RUN:
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", SIMULATOR_JOINT_MODES, SIMULATOR_JOINT_CONTRASTS)
    if run_id == EARLY_REFERENCE_RUN:
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", EARLY_REFERENCE_MODES, EARLY_REFERENCE_CONTRASTS)
    if run_id == REFERENCE_COORDINATE_RUN:
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", REFERENCE_COORDINATE_MODES, REFERENCE_COORDINATE_CONTRASTS)
    if run_id == SIMULATOR_PRECISION_RUN:
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", SIMULATOR_PRECISION_MODES, SIMULATOR_PRECISION_CONTRASTS)
    if run_id == STAGE_FATES_RUN:
        return Diagnostic(protocol.PAIRED_INNOVATION_RUN, "peer_calibration", stage_fates.MODES, stage_fates.CONTRASTS)
    if run_id == RECEIVE_SUPPORT_RUN:
        return Diagnostic(protocol.DELIVERED_TRAJECTORY_RUN, "clean_solved", receive_support.MODES,
                          receive_support.CONTRASTS)
    if run_id == STAGE_DOSE_RUN:
        return Diagnostic(protocol.JOINT_DOSE_RUN, "dose_source_calibrated", stage_dose.MODES, stage_dose.CONTRASTS)
    if run_id == DELIVERED_STEP_RUN:
        return Diagnostic(protocol.JOINT_DOSE_RUN, "dose_source_calibrated", delivered_step.MODES, delivered_step.CONTRASTS)
    if run_id == STAGE_MEASUREMENT_TERMS_RUN:
        return Diagnostic(protocol.STAGE_MEASUREMENT_RUN, "second_carried", measurement_terms.MODES,
                          measurement_terms.CONTRASTS)
    if run_id == STAGE_ACTION_RUN:
        return Diagnostic(protocol.CARRIED_NOISELESS_RUN, "carried_noiseless",
                          stage_action_probe.MODES, stage_action_probe.CONTRASTS)
    if run_id == LATE_COMPONENTS_RUN:
        return Diagnostic(protocol.CARRIED_NOISELESS_RUN, "carried_noiseless",
                          stage_action_components.MODES, stage_action_components.CONTRASTS)
    if run_id == POST_CORRECTION_ORACLE_RUN:
        return Diagnostic(protocol.POST_CORRECTION_PRECISION_RUN, "remaining_noise",
                          post_correction_oracle.MODES, post_correction_oracle.CONTRASTS)
    if run_id in FROZEN_FIT_ONLY_RUNS:
        module = physical_inverse_inputs if run_id == PHYSICAL_INVERSE_INPUTS_RUN else clean_operator_components
        return Diagnostic(protocol.R168_STUDENT_RUN, "ridge005", module.MODES, module.CONTRASTS)
    if run_id in SIMULATOR_FROZEN_DIAGNOSTICS:
        module = SIMULATOR_FROZEN_DIAGNOSTICS[run_id]
        return Diagnostic(protocol.JOINT_UPDATE_RUN, "calibrated", module.MODES, module.CONTRASTS)
    raise ValueError("Expected a registered source residual-oracle run")


def spec(runtime):
    rt = read(runtime)
    plan = diagnostic(rt["run_id"])
    project = Path(rt["project"])
    root = project / "runs" / rt["run_id"]
    if (Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / f"{rt['run_id']}-release"):
        raise ValueError("Expected the registered immutable source residual-oracle run")
    parent_rt, _, parent, cfg = protocol.spec(project / "releases" / f"{plan.parent}-release" / "runtime.json")
    state = read(parent / "state.json")
    if rt["run_id"] in FROZEN_FIT_ONLY_RUNS:
        if state.get("target_reads") != 0:
            raise ValueError("The fixed-ridge diagnostic requires source-only parent training")
    elif (state["status"], state.get("truth_last"), state.get("target_reads")) != ("SOURCE_SCORED", True, 0):
        raise ValueError("Expected frozen and independently scored parent source predictions")
    return rt, project, root, parent_rt, parent, cfg


def diagnostic_cases(run_id):
    return ("clean",) if run_id == CLEAN_OPERATOR_COMPONENTS_RUN else exact.VIEWS


def source_panel(run_id, parent_rt, project, parent, cfg, side):
    if run_id in FROZEN_FIT_ONLY_RUNS:
        # The chosen fit row is fixed independently of the unfinished second ridge row.
        ids, rx, day, frame, *_ = protocol.original_predictions(parent_rt, project, side, cfg)
        return ids, rx, day, None, frame[:, :len(protocol.original.CONTROLS)]
    ids, rx, day, decisions, _, controls = protocol.frozen(parent_rt, project, parent, cfg, side)
    return ids, rx, day, decisions, controls


def real_residual_projection(residual, target, window):
    """Project each window bin onto its real residual direction with the R118 gain bound."""
    n_fft = len(window)
    spectra = torch.stft(torch.cat((residual, target)), n_fft, hop_length=n_fft // 2, window=window,
                         pad_mode="constant", normalized=True, onesided=False, return_complex=True)
    basis, desired = spectra.chunk(2)
    gain = (basis.conj() * desired).real / basis.abs().square().clamp_min(1e-12)
    return torch.istft(gain.clamp(-.35, .35) * basis, n_fft, hop_length=n_fft // 2, window=window,
                       normalized=True, onesided=False, length=residual.shape[-1], return_complex=True)


def solver_readouts(model, raw, noiseless, oracle):
    cfg = model.config
    if not model.innovation_at_solve or cfg.get("innovation_gain_window") != 128:
        raise ValueError("Expected the frozen R118 framed solver gain")
    if (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 2):
        raise ValueError("Expected the registered R118 solve budget")
    gain = model.stage.innovation_gain
    scale = rms(raw)
    signal = noiseless / scale
    true_noise = raw - noiseless
    out = dict(learned=model._restore(raw, capture=True),
               off=model._restore(raw, solve_gain_mode="off", capture=True))
    doses = tuple(packet_norm(stage.innovation_edit / scale) for stage in out["learned"].stages)

    for mode in ("oracle_real", "oracle_real_capped", "exact_direction_equal"):
        budgets = iter(doses)

        def propose(measurement, residual):
            budget = next(budgets)
            target = signal - measurement
            if mode == "exact_direction_equal":
                return target * (budget / nonzero(packet_norm(target)))
            edit = real_residual_projection(residual, target, gain.window)
            if mode == "oracle_real_capped":
                edit = edit * (budget / nonzero(packet_norm(edit))).clamp(max=1.)
            return edit

        with patch.object(gain, "forward", side_effect=propose):
            out[mode] = model._restore(raw, capture=True)

    out["exact_noise"] = model._restore(raw, known_noise=true_noise, capture=True)
    with patch.object(model, "receive_action", return_value=oracle):
        out["exact_action_noise"] = model._restore(raw, known_noise=true_noise, capture=True)
    try:
        cfg.update(solve_strength=12., cg_steps=12)
        out["strong_exact_noise"] = model._restore(raw, known_noise=true_noise, capture=True)
        with patch.object(model, "receive_action", return_value=oracle):
            out["strong_exact_action_noise"] = model._restore(raw, known_noise=true_noise, capture=True)
    finally:
        cfg.update(solve_strength=.7, cg_steps=2)

    metrics = {}
    for mode, item in out.items():
        for j, stage in enumerate(item.stages, 1):
            _, prior, solved = stage.trajectory
            metrics[f"{mode}_stage{j}_update_ratio"] = (rms(solved - prior) / scale).flatten().tolist()
            if stage.innovation_edit is not None:
                remaining = true_noise - stage.noise
                applied = stage.innovation_edit
                metrics[f"{mode}_stage{j}_remaining_after_ratio"] = (rms(remaining - applied) / scale).flatten().tolist()
                metrics[f"{mode}_stage{j}_gain_ratio"] = (rms(applied) / scale).flatten().tolist()
                if mode.endswith("capped") or mode.endswith("equal"):
                    actual = packet_norm(applied / scale)
                    metrics[f"{mode}_stage{j}_dose_match"] = torch.isclose(
                        actual, doses[j - 1], atol=1e-7, rtol=1e-4).flatten().tolist()
    return [raw, *(out[mode].restored for mode in MODES[1:])], metrics


def factorial_readouts(model, raw, noiseless, oracle):
    cfg = model.config
    if (not model.innovation_at_solve or cfg.get("innovation_gain_window") != 128
            or cfg.get("innovation_context") != "time_frequency_real"
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)):
        raise ValueError("Expected the frozen real contextual gain and 0.7/CG4")
    exact_noise = raw - noiseless
    learned = model._restore(raw, capture=True)
    gain_off = model._restore(raw, solve_gain_mode="off", capture=True)
    noise = model._restore(raw, known_noise=exact_noise, capture=True)
    # Use the substituted action for the learned residuals and the solve in both stages.
    with patch.object(model, "receive_action", return_value=oracle):
        action = model._restore(raw, capture=True)
        both = model._restore(raw, known_noise=exact_noise, capture=True)
    rows = (learned, gain_off, noise, action, both)
    scale = rms(raw)
    metrics = {}
    for mode, row in zip(FACTORIAL_MODES[1:], rows, strict=True):
        for stage_id, (stage, anchor) in enumerate(zip(row.stages, learned.stages, strict=True), 1):
            incoming, prior, solved = stage.trajectory
            learned_incoming, _, learned_solved = anchor.trajectory
            values = {
                "update_ratio": solved - prior,
                "incoming_residual_change_ratio": incoming - learned_incoming,
                "postsolve_change_ratio": solved - learned_solved,
            }
            learned_disturbance = stage.noise
            if stage.innovation_edit is not None:
                learned_disturbance = learned_disturbance + stage.innovation_edit
            values["remaining_noise_ratio"] = exact_noise - learned_disturbance
            for name, wave in values.items():
                metrics[f"{mode}_stage{stage_id}_{name}"] = (rms(wave) / scale).flatten().tolist()
    return [raw, *(row.restored for row in rows)], metrics


def partial_noise_edits(estimate, exact):
    """Move the baseline unit direction one quarter toward truth, with optional half dose repair."""
    magnitude, desired = packet_norm(estimate), packet_norm(exact)
    directions = .75 * estimate / nonzero(magnitude) + .25 * exact / nonzero(desired)
    unit = directions / nonzero(packet_norm(directions))
    direction_available = magnitude > 0.
    same = torch.where(direction_available, unit * magnitude, estimate)
    # A zero exact disturbance has no direction. Dose can still shrink toward zero.
    joint = torch.where(direction_available, unit * ((magnitude + desired) / 2.), estimate)
    return same, joint


def total_axis_readouts(model, raw, noiseless, _oracle):
    cfg = model.config
    if (not model.innovation_at_solve or cfg.get("innovation_context") != "time_frequency_real"
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)):
        raise ValueError("Expected the frozen real contextual gain and 0.7/CG4")
    learned = model._restore(raw, capture=True)
    off = model._restore(raw, solve_gain_mode="off", capture=True)
    exact = raw - noiseless
    estimates = tuple(stage.noise + stage.innovation_edit for stage in learned.stages)
    partial_dir, partial_joint = zip(*(partial_noise_edits(estimate, exact) for estimate in estimates), strict=True)
    direction, dose = zip(*(noise_interventions(estimate, exact) for estimate in estimates), strict=True)
    injections = (partial_dir, direction, dose, partial_joint, (exact,) * len(estimates))
    replayed = model._restore(raw, known_noise=estimates, capture=True)
    for original, replay in zip(learned.stages, replayed.stages, strict=True):
        # Reconstituting the original RHS changes addition order at FP32 roundoff.
        mismatch = packet_norm(original.trajectory[-1] - replay.trajectory[-1])
        if bool((mismatch > 5e-5 * nonzero(packet_norm(raw))).any()):
            raise ValueError("Replaying the total disturbance changed the original solve")
    rows = [model._restore(raw, known_noise=values, capture=True) for values in injections]
    raw_norm = nonzero(packet_norm(raw))
    exact_norm = packet_norm(exact)
    metrics = {"true_rms_ratio": (exact_norm / raw_norm).flatten().tolist()}
    for mode, row in zip(TOTAL_MODES[1:], (learned, off, *rows), strict=True):
        for j, stage in enumerate(row.stages, 1):
            correction = stage.noise if stage.innovation_edit is None else stage.noise + stage.innovation_edit
            magnitude = packet_norm(correction)
            numerator = (correction.conj() * exact).real.sum(dim=-1, keepdim=True)
            _, prior, solved = stage.trajectory
            values = {
                "rms_ratio": magnitude / raw_norm,
                "remaining_rms_ratio": packet_norm(exact - correction) / raw_norm,
                "direction_cosine": (numerator / nonzero(exact_norm * magnitude)).clamp(-1., 1.),
                "update_rms_ratio": packet_norm(solved - prior) / raw_norm,
            }
            for name, value in values.items():
                metrics[f"{mode}_stage{j}_{name}"] = value.flatten().tolist()
    return [raw, learned.restored, off.restored, *(row.restored for row in rows)], metrics


def align_shape(reference, anchor):
    """Use reference waveform shape at the current prior's RMS and global phase."""
    coherence = (reference.conj() * anchor).sum(-1, keepdim=True)
    phase = torch.where(coherence.abs() > 0., coherence / nonzero(coherence.abs()), torch.ones_like(coherence))
    return reference * phase * (packet_norm(anchor) / nonzero(packet_norm(reference)))


def delivered_axis_readouts(model, raw, reference, _oracle):
    cfg = model.config
    if (not cfg.get("solve_relaxation") or not cfg.get("observation_frame", False)
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)):
        raise ValueError("Expected a R130 finite solve with relaxation in the observation frame")
    learned = model._restore(raw, capture=True)
    off = model._restore(raw, solve_gain_mode="off")
    prior, solved = (learned.timing.apply(state) for state in learned.stages[-1].trajectory[1:])
    used_step = solved - prior
    alpha = learned.stages[-1].solve_relaxation
    # The head applies a positive scalar in the same frame as the captured CG update.
    full = used_step / alpha
    target = align_shape(learned.timing.apply(reference), prior) - prior
    magnitude = packet_norm(full)
    target_norm = packet_norm(target)
    direction = target / nonzero(target_norm)
    unit = full / nonzero(magnitude)
    # The allowed best dose cannot change the original CG direction or timing.
    best_dose = ((target.conj() * unit).real.sum(dim=-1, keepdim=True) / nonzero(magnitude)).clamp(
        *SOLVE_RELAXATION_BOUNDS)
    same_dose = direction * packet_norm(used_step)
    full_dose = direction * magnitude
    raw_norm = nonzero(packet_norm(raw))

    def normalized(value):
        return (packet_norm(value) / raw_norm).flatten().tolist()

    metrics = {
        "finite_step_rms_ratio": normalized(full),
        "accepted_step_rms_ratio": normalized(used_step),
        "aligned_reference_gap_rms_ratio": normalized(target),
        "exact_same_dose_count": torch.isclose(packet_norm(same_dose), packet_norm(used_step),
                                               rtol=1e-4, atol=1e-7).flatten().tolist(),
        "exact_full_dose_count": torch.isclose(packet_norm(full_dose), magnitude,
                                               rtol=1e-4, atol=1e-7).flatten().tolist(),
        "learned_direction_cosine": (unit.conj() * direction).real.sum(-1).clamp(-1., 1.).tolist(),
        "learned_best_step_amount": best_dose.flatten().tolist(),
        "learned_step_amount": alpha.flatten().tolist(),
    }
    return [raw, learned.restored, off.restored, prior, prior + full, prior + best_dose * full,
            prior + same_dose, prior + full_dose], metrics


def fractional_receiver_restore(model, raw, gain_factor, solve_factor):
    """Scale the added residual gain and accepted CG update in each live stage."""
    gain_head = model.stage.innovation_gain
    original_gain = gain_head.forward
    original_solve = restoration.proximal
    count = 0

    def scaled_gain(*args, **kwargs):
        return gain_factor * original_gain(*args, **kwargs)

    def scaled_solve(proposal, *args, **kwargs):
        nonlocal count
        count += 1
        full = original_solve(proposal, *args, **kwargs)
        return full if solve_factor == 1. else torch.lerp(proposal, full, solve_factor)

    with patch.object(gain_head, "forward", side_effect=scaled_gain), patch.object(
        restoration, "proximal", side_effect=scaled_solve
    ):
        result = model._restore(raw, capture=True)
    if count != 2:
        raise RuntimeError("Receiver dose intervention must run both physical solves")
    return result


def receiver_dose_readouts(model, raw, noiseless, _oracle):
    cfg = model.config
    if (cfg.get("receiver_context") != "coherent" or cfg.get("solve_relaxation")
            or cfg.get("innovation_context") != "time_frequency_real"
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)):
        raise ValueError("Expected the R132 coherent receive context with fixed 0.7/CG4")
    outputs = {
        "learned": model._restore(raw, capture=True),
        "off": model._restore(raw, solve_gain_mode="off", capture=True),
    }
    for mode, (gain, step) in RECEIVER_DOSE_ARMS.items():
        outputs[mode] = fractional_receiver_restore(model, raw, gain, step)
    outputs["receiver_off"] = model._restore(raw, receiver_context_off=True, capture=True)
    true = raw - noiseless
    level = rms(raw)
    metrics = {}
    for mode, row in outputs.items():
        for stage_id, stage in enumerate(row.stages, 1):
            _, prior, solved = stage.trajectory
            extra = stage.innovation_edit if stage.innovation_edit is not None else torch.zeros_like(raw)
            estimates = {
                "direct_rms_ratio": stage.noise,
                "gain_rms_ratio": extra,
                "noise_before_gain_ratio": true - stage.noise,
                "noise_after_gain_ratio": true - stage.noise - extra,
                "update_rms_ratio": solved - prior,
            }
            for key, wave in estimates.items():
                metrics[f"{mode}_stage{stage_id}_{key}"] = (rms(wave) / level).flatten().tolist()
    return [raw, *(outputs[mode].restored for mode in RECEIVER_DOSE_MODES[1:])], metrics


def fixed_precision_direction(model, raw, true_noise, *, known, fraction):
    """Replace the nuisance template only, preserving a fixed attenuation in its span."""
    level = rms(raw)
    observed_context_residual = (raw / level - model.signal_context(raw.detach()) / level.detach()
                                 if known else None)
    make_template = restoration.remaining_precision
    visits = 0

    def controlled_template(signal, innovation, context_remainder, precision):
        nonlocal visits
        visits += 1
        if known:
            estimated_noise = observed_context_residual - context_remainder
            context_remainder = true_noise / level - estimated_noise
        result = make_template(signal, innovation, context_remainder, precision)
        valid = result.energy > 1e-6
        inverse_norm = torch.where(valid, result.energy.clamp_min(1e-6).rsqrt(), 0.)
        return result._replace(weighted_template=result.weighted_template * inverse_norm,
                               energy=valid.to(result.energy.dtype),
                               innovation_projection=result.innovation_projection * inverse_norm,
                               signal_projection=result.signal_projection * inverse_norm)

    gamma = fraction / (1. - fraction)

    def fixed_gain(features):
        return torch.full_like(features[:, :1], gamma)

    with patch.object(restoration, "remaining_precision", side_effect=controlled_template), patch.object(
        model.precision_gain, "forward", side_effect=fixed_gain
    ):
        result = model._restore(raw, capture=True)
    if visits != 2:
        raise RuntimeError("Precision direction must be re-estimated for both actual solves")
    return result


def precision_direction_readouts(model, raw, noiseless, _oracle):
    cfg = model.config
    if cfg.get("precision_gain") != "directional" or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4):
        raise ValueError("Expected the frozen R134 directional precision and fixed 0.7/CG4")
    true_noise = raw - noiseless
    outputs = {
        "learned": model._restore(raw, capture=True),
        "off": model._restore(raw, solve_gain_mode="off", capture=True),
    }
    for mode, (known, fraction) in PRECISION_DIRECTIONS.items():
        outputs[mode] = fixed_precision_direction(model, raw, true_noise, known=known, fraction=fraction)
    metrics = {}
    level = rms(raw)
    for mode, row in outputs.items():
        for j, stage in enumerate(row.stages, 1):
            _, prior, solved = stage.trajectory
            readout = stage.precision_gain
            metrics[f"{mode}_stage{j}_update_rms"] = (rms(solved - prior) / level).flatten().tolist()
            if readout is None:
                continue
            left = (true_noise - stage.noise) / level
            overlap = restoration.packet_inner(readout.weighted_template, left).real.abs()
            metrics[f"{mode}_stage{j}_true_projection"] = overlap.flatten().tolist()
            metrics[f"{mode}_stage{j}_applied_fraction"] = readout.fraction.flatten().tolist()
            if mode in PRECISION_DIRECTIONS:
                expected = PRECISION_DIRECTIONS[mode][1]
                matched = torch.isclose(readout.fraction, torch.full_like(readout.fraction, expected))
                metrics[f"{mode}_stage{j}_dose_match"] = matched.flatten().tolist()
    return [raw, *(outputs[mode].restored for mode in PRECISION_DIRECTION_MODES[1:])], metrics


class PriorReference(NamedTuple):
    canonical: torch.Tensor
    action: object
    native_clean: torch.Tensor | None = None


def frozen_second_equation(model, raw):
    cfg = model.config
    if (cfg.get("precision_gain") != "directional" or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)
            or not cfg.get("observation_frame")):
        raise ValueError("Expected the frozen R134 directional model in observation coordinates")
    with patch.object(restoration, "proximal", wraps=restoration.proximal) as captured:
        off = model._restore(raw, solve_gain_mode="off", capture=True)
    if captured.call_count != 2 or captured.call_args.kwargs:
        raise ValueError("Expected the two unmodified observation equations with gain off")
    return off, captured.call_args.args


def prior_action_readouts(model, raw, noiseless, reference):
    """Change the second-stage prior and operator independently at fixed measurement."""
    learned = model._restore(raw)
    original = restoration.proximal
    off, equation = frozen_second_equation(model, raw)
    proposal, measurement, estimated, weight, iterations, precision = equation
    scale = rms(raw)
    stage1 = off.stages[0].trajectory[-1] / scale
    original_output = off.stages[-1].trajectory[-1] / scale
    canonical = reference.canonical / scale
    target = align_shape(canonical, proposal)
    gap = target - stage1
    dose = packet_norm(proposal - stage1)
    matched_prior = stage1 + torch.where(packet_norm(gap) > 0.,
                                         gap * (dose / nonzero(packet_norm(gap))), proposal - stage1)
    partial = torch.lerp(proposal, target, PRIOR_FRACTION)
    exact = reference.action

    def solve(prior, action):
        return original(prior, measurement, action, weight, iterations, precision)

    modes = {
        "stage1": stage1, "prior": proposal, "equal_prior": solve(matched_prior, estimated),
        "partial_prior": solve(partial, estimated), "partial_unsolved": partial,
        "exact_action": solve(proposal, exact), "partial_both": solve(partial, exact),
        "aligned_clean": target,
    }
    output = {name: off.timing.apply(state) * scale for name, state in modes.items()}
    normalizer = nonzero(packet_norm(raw / scale))
    metrics = {
        "native_canonical_action_error": (packet_norm(exact.apply(canonical) - noiseless / scale)
                                          / nonzero(packet_norm(noiseless / scale))).flatten().tolist(),
        "prior_equal_edit_dose_match": torch.isclose(packet_norm(matched_prior - stage1), dose,
                                                     atol=1e-6, rtol=1e-4).flatten().tolist(),
        "learned_prior_edit_rms": (dose / normalizer).flatten().tolist(),
        "partial_prior_edit_rms": (packet_norm(partial - proposal) / normalizer).flatten().tolist(),
    }
    for name, state in {"off": original_output, **modes}.items():
        metrics[f"{name}_reference_gap"] = (packet_norm(state - target) / normalizer).flatten().tolist()
    starts = {"off": proposal, "equal_prior": matched_prior, "partial_prior": partial,
              "exact_action": proposal, "partial_both": partial}
    for name, prior in starts.items():
        state = original_output if name == "off" else modes[name]
        metrics[f"{name}_solve_rms"] = (packet_norm(state - prior) / normalizer).flatten().tolist()
    return [raw, learned.restored, off.restored, *(output[mode] for mode in PRIOR_ACTION_MODES[3:])], metrics


class RephasedSourceAction(NamedTuple):
    original: object
    factor: torch.Tensor

    def apply(self, wave):
        return self.original.apply(wave / self.factor)

    def adjoint(self, wave):
        return self.original.adjoint(wave) / self.factor.conj()


def receiving_coordinates(canonical, proposal, action):
    """Express the exact forward map in the phase and RMS frame of the present prior."""
    canonical_energy = restoration.power(canonical)
    canonical_norm = canonical_energy.sqrt()
    coherence = restoration.packet_inner(canonical, proposal)
    phase = torch.where(coherence.abs() > 0., coherence / nonzero(coherence.abs()), torch.ones_like(coherence))
    gain = restoration.power(proposal).sqrt() / nonzero(canonical_norm)
    factor = torch.where((canonical_norm > 1e-8) & (gain > 1e-8), phase * gain, torch.ones_like(coherence))
    return RephasedSourceAction(action, factor)


def action_gauge_readouts(model, raw, noiseless, reference):
    learned = model._restore(raw)
    off, equation = frozen_second_equation(model, raw)
    proposal, measurement, estimated, weight, iterations, precision = equation
    scale = rms(raw)
    clean_observed = noiseless / scale
    canonical = reference.canonical / scale
    exact = reference.action
    aligned = receiving_coordinates(canonical, proposal, exact)
    matched_canonical = aligned.factor * canonical

    def solve(received, action):
        return restoration.proximal(proposal, received, action, weight, iterations, precision)

    variants = {
        "native_action": solve(measurement, exact),
        "aligned_action": solve(measurement, aligned),
        "exact_noise": solve(clean_observed, estimated),
        "native_both": solve(clean_observed, exact),
        "aligned_both": solve(clean_observed, aligned),
    }
    normalizer = nonzero(packet_norm(raw / scale))
    signal_norm = nonzero(packet_norm(clean_observed))
    metrics = {
        "native_canonical_error": (packet_norm(exact.apply(canonical) - clean_observed) / signal_norm).flatten().tolist(),
        "aligned_canonical_error": (packet_norm(aligned.apply(matched_canonical) - clean_observed)
                                    / signal_norm).flatten().tolist(),
        "estimated_aligned_error": (packet_norm(estimated.apply(matched_canonical) - clean_observed)
                                     / signal_norm).flatten().tolist(),
        "gauge_amplitude": aligned.factor.abs().flatten().tolist(),
        "gauge_abs_phase": aligned.factor.angle().abs().flatten().tolist(),
        "remaining_noise_rms": (packet_norm(measurement - clean_observed) / normalizer).flatten().tolist(),
    }
    for name, state in {"off": off.stages[-1].trajectory[-1] / scale, **variants}.items():
        metrics[f"{name}_solve_rms"] = (packet_norm(state - proposal) / normalizer).flatten().tolist()
        metrics[f"{name}_canonical_gap"] = (packet_norm(state - matched_canonical) / normalizer).flatten().tolist()
    return [raw, learned.restored, off.restored,
            *(off.timing.apply(variants[mode]) * scale for mode in ACTION_GAUGE_MODES[3:])], metrics


def balanced_stage_restore(model, iq, first_fraction, prior_fraction):
    """Adjust the first accepted physical step and the live second pre-solve prior."""
    original_prior = model.stage.prior.forward
    original_solve = restoration.proximal
    solves, prior_calls = [], []

    def scaled_prior(features):
        logits = original_prior(features)
        prior_calls.append(logits)
        return logits

    def scaled_solve(proposal, *args, **kwargs):
        solved = original_solve(proposal, *args, **kwargs)
        solves.append(solved - proposal)
        if len(solves) == 1 and first_fraction != 1.:
            return torch.lerp(proposal, solved, first_fraction)
        return solved

    with patch.object(model.stage.prior, "forward", side_effect=scaled_prior), patch.object(
        restoration, "proximal", side_effect=scaled_solve
    ):
        result = model._restore(iq, capture=True, second_prior_fraction=prior_fraction if prior_fraction != 1. else None)
    if len(solves) != 2 or len(prior_calls) != 2:
        raise ValueError("Expected the same two live prior and physical updates")
    return result, solves[0] * rms(iq), prior_calls[-1]


def stage_balance_readouts(model, raw, _noiseless, _reference):
    cfg = model.config
    if (cfg.get("precision_gain") != "directional" or cfg.get("precision_gain_limit") != .25
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)):
        raise ValueError("Expected the fixed R138 directional and bounded-solver contract")
    learned = model._restore(raw, capture=True)
    off = model._restore(raw, solve_gain_mode="off")
    rows = [raw, learned.restored, off.restored]
    metrics = {}
    scale = rms(raw)
    for mode, (first, prior) in STAGE_BALANCE_ARMS.items():
        result, first_full, second_logits = balanced_stage_restore(model, raw, first, prior)
        rows.append(result.restored)
        first_in, second_in = (stage.trajectory for stage in result.stages)
        first_step = first_in[2] - first_in[1]
        prior_step = second_in[1] - first_in[2]
        prior_full = cfg["prior_limit"] * result.timing.advance(restoration.unpack(second_logits).tanh()) * scale
        delta = {
            "accepted_first_step": first_step, "accepted_second_prior": prior_step,
            "second_innovation_change": second_in[0] - learned.stages[1].trajectory[0],
            "last_step": second_in[2] - second_in[1],
        }
        for key, wave in delta.items():
            metrics[f"{mode}_{key}_rms"] = (packet_norm(wave) / nonzero(packet_norm(raw))).flatten().tolist()
        for key, accepted, requested in (("first_step", first_step, first * first_full),
                                          ("second_prior", prior_step, prior * prior_full)):
            ratio = packet_norm(accepted - requested) / nonzero(packet_norm(raw))
            match = ratio < 5e-6
            if not bool(match.all()):
                raise ValueError(f"{mode} did not realize the fixed {key} fraction")
            metrics[f"{mode}_{key}_dose_match"] = match.flatten().tolist()
    return rows, metrics


def band_direction_update(update, support, dose_reference, bands):
    """Redistribute a fixed half-step across FFT bands using a signed complex alignment."""
    left, right = (torch.fft.fft(wave, norm="ortho").reshape(len(wave), bands, -1)
                   for wave in (update, support))
    numerator = (left.conj() * right).real.sum(-1, keepdim=True)
    energy = left.abs().square().sum(-1, keepdim=True) * right.abs().square().sum(-1, keepdim=True)
    alignment = (numerator / nonzero(energy.sqrt())).clamp(-1., 1.)
    weighted = (left * (1. + BAND_CONTRAST * alignment)).flatten(1)
    delta = torch.fft.ifft(weighted, norm="ortho")
    size, available = packet_norm(dose_reference), packet_norm(delta)
    fallback = available == 0.
    directed = torch.where(fallback, dose_reference, delta * (size / nonzero(available)))
    return directed, alignment.squeeze(-1), fallback


def band_directed_restore(model, raw, frame, matched_steps, canonical=None):
    scale = rms(raw)
    bands = model.config["precision"]["bands"]
    original_solve = restoration.proximal
    solves = 0
    edits = []

    def direct(previous, update, action):
        if canonical is None:
            support = action.adjoint(frame - action.apply(previous))
        else:
            support = align_shape(canonical, previous) - previous
        dose_reference = matched_steps[len(edits)]
        direction, alignment, fallback = band_direction_update(update, support, dose_reference, bands)
        edits.append((direction, dose_reference, alignment, fallback))
        return direction

    def hook(proposal, measurement, action, *args, **kwargs):
        nonlocal solves
        solves += 1
        result = original_solve(proposal, measurement, action, *args, **kwargs)
        return proposal + direct(proposal, result - proposal, action) if solves == 1 else result

    with patch.object(restoration, "proximal", side_effect=hook):
        result = model._restore(raw, capture=True, second_prior_transform=direct)
    if solves != 2 or len(edits) != 2:
        raise ValueError("Expected two live stages and two directional updates")
    proof = {}
    trajectory = tuple(stage.trajectory for stage in result.stages)
    actual = (trajectory[0][2] - trajectory[0][1], trajectory[1][1] - trajectory[0][2])
    for i, ((proposed, dose_reference, align, fallback), written) in enumerate(zip(edits, actual, strict=True), 1):
        reference = nonzero(packet_norm(raw))
        expected = packet_norm(dose_reference) * scale
        dose_match = (packet_norm(written) - expected).abs() / reference < 5e-6
        wave_match = packet_norm(written - proposed * scale) / reference < 5e-6
        if not bool((dose_match & wave_match).all()):
            raise ValueError("The live update did not preserve the matched half dose")
        proof[f"stage{i}_dose_match"] = (dose_match & wave_match).flatten().tolist()
        proof[f"stage{i}_fallback_dose_count"] = fallback.flatten().tolist()
        proof[f"stage{i}_relative_redirect"] = (packet_norm(written - dose_reference * scale)
                                                  / reference).flatten().tolist()
        proof[f"stage{i}_band_alignment"] = align.mean(-1).tolist()
    return result, proof


def band_direction_readouts(model, raw, noiseless, reference):
    cfg = model.config
    if (cfg.get("precision_gain") != "directional" or cfg.get("precision_gain_limit") != .25
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)):
        raise ValueError("Expected frozen bounded directional R138")
    learned = model._restore(raw)
    off = model._restore(raw, solve_gain_mode="off")
    scalar, _, _ = balanced_stage_restore(model, raw, BAND_FRACTION, BAND_FRACTION)
    scale = rms(raw)
    first, second = (item.trajectory for item in scalar.stages)
    matched_steps = ((first[2] - first[1]) / scale, (second[1] - first[2]) / scale)
    observed_signal = model.signal_context(raw) / scale
    options = (
        ("context_bands", observed_signal, None),
        ("observed_bands", noiseless / scale, None),
        ("canonical_bands", None, reference.canonical / scale),
    )
    metrics = {}
    waves = [raw, learned.restored, off.restored, scalar.restored]
    for name, frame, canonical in options:
        result, proof = band_directed_restore(model, raw, frame, matched_steps, canonical)
        waves.append(result.restored)
        metrics.update({f"{name}_{key}": values for key, values in proof.items()})
    return waves, metrics


def precise_prior_norm(wave):
    return wave.abs().square().sum(-1, keepdim=True, dtype=torch.float64).sqrt().to(wave.real.dtype)


def prior_components(state, edit):
    """Resolve the edit along and across the current latent carrier where its phase is usable."""
    size = state.abs()
    supported = size >= PRIOR_COMPONENT_FLOOR
    carrier = torch.where(supported, state / size.clamp_min(PRIOR_COMPONENT_FLOOR), 0.)
    amplitude = carrier * (carrier.conj() * edit).real
    tangent = torch.where(supported, edit - amplitude, 0.)
    return supported, amplitude, tangent


def component_prior_readouts(model, raw, _noiseless, _reference):
    cfg = model.config
    if (cfg.get("prior_activation") != "radial" or cfg.get("precision_gain") != "directional"
            or cfg.get("precision_gain_limit") != .25 or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)
            or not cfg.get("observation_frame")):
        raise ValueError("Expected the frozen R142 radial observation-frame recipe")
    learned = model._restore(raw, capture=True)
    off = model._restore(raw, solve_gain_mode="off")
    first = learned.stages[0].trajectory[2]
    full = learned.stages[1].trajectory[1] - first
    raw_norm = nonzero(precise_prior_norm(raw))
    expected_norm = PRIOR_COMPONENT_FRACTION * precise_prior_norm(full)
    metrics = {}
    finals, priors = [], []
    for mode in PRIOR_COMPONENT_ARMS:
        def transform(state, edit, _action):
            supported, amplitude, tangent = prior_components(state, edit)
            if mode == "scalar_half":
                total = nonzero(precise_prior_norm(edit))
                metrics["stage2_carrier_support"] = supported.float().mean(-1).tolist()
                metrics["stage2_amplitude_energy"] = (precise_prior_norm(amplitude) / total).square().flatten().tolist()
                metrics["stage2_tangent_energy"] = (precise_prior_norm(tangent) / total).square().flatten().tolist()
                return PRIOR_COMPONENT_FRACTION * edit
            weak = tangent if mode == "amplitude_weighted" else amplitude
            direction = edit - (1. - PRIOR_COMPONENT_ATTENUATION) * weak
            dose = PRIOR_COMPONENT_FRACTION * precise_prior_norm(edit)
            return direction * (dose / nonzero(precise_prior_norm(direction)))

        result = model._restore(raw, capture=True, second_prior_transform=transform)
        if any(not torch.equal(a, b) for a, b in zip(learned.stages[0].trajectory, result.stages[0].trajectory,
                                                   strict=True)):
            raise ValueError("The second prior intervention changed the first stage")
        _, prior, final = result.stages[1].trajectory
        dose = precise_prior_norm(prior - first)
        matched = (dose - expected_norm).abs() <= 5e-6 * raw_norm
        if not bool(matched.all()):
            raise ValueError(f"{mode} did not match the actual second prior dose")
        metrics[f"{mode}_dose_match"] = matched.flatten().tolist()
        metrics[f"{mode}_solve_displacement"] = (precise_prior_norm(final - prior) / raw_norm).flatten().tolist()
        finals.append(result.restored)
        priors.append(result.timing.apply(prior))
    return [raw, learned.restored, off.restored, learned.timing.apply(first),
            learned.timing.apply(learned.stages[1].trajectory[1]), *finals, *priors], metrics


def prior_solve_overlap(edit, correction):
    size = precise_prior_norm(correction)
    usable = size >= (PRIOR_SOLVE_MIN_RMS * correction.size(-1) ** .5)
    unit = torch.where(usable, correction / nonzero(size), 0.)
    coordinate = (unit.conj() * edit).real.sum(-1, keepdim=True, dtype=torch.float64).to(edit.real.dtype)
    return unit, coordinate


def prior_solve_overlap_readouts(model, raw, _noiseless, _reference):
    cfg = model.config
    if (cfg.get("prior_activation") != "radial" or cfg.get("precision_gain") != "directional"
            or cfg.get("precision_gain_limit") != .25 or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)
            or not cfg.get("observation_frame")):
        raise ValueError("Expected the frozen R142 radial observation-frame recipe")
    learned = model._restore(raw, capture=True)
    off = model._restore(raw, solve_gain_mode="off")
    physics = model._restore(raw, capture=True, second_prior_fraction=0.)
    first = learned.stages[0].trajectory[2]
    if not torch.equal(first, physics.stages[1].trajectory[1]):
        raise ValueError("Physics baseline does not start at the first solved state")
    scale = rms(raw)
    correction = (physics.stages[1].trajectory[2] - first) / scale
    original_edit = (learned.stages[1].trajectory[1] - first) / scale
    raw_norm = nonzero(precise_prior_norm(raw))
    metrics = {"physics_only_displacement": (precise_prior_norm(correction * scale) / raw_norm).flatten().tolist()}
    output = [raw, learned.restored, off.restored, learned.timing.apply(first), physics.restored]
    for mode in PRIOR_SOLVE_MODES[5:]:
        def transform(_state, edit, _action):
            unit, coordinate = prior_solve_overlap(edit, correction)
            norm = precise_prior_norm(edit)
            if mode == "scalar_half":
                metrics["prior_solve_alignment"] = (coordinate / nonzero(norm)).flatten().tolist()
                metrics["positive_overlap_dose_count"] = (coordinate > 0.).flatten().tolist()
                metrics["negative_overlap_dose_count"] = (coordinate < 0.).flatten().tolist()
                return PRIOR_COMPONENT_FRACTION * edit
            weak = coordinate.clamp_min(0.) if mode == "dampen_aligned" else coordinate.clamp_max(0.)
            direction = edit - (1. - PRIOR_COMPONENT_ATTENUATION) * weak * unit
            return direction * (PRIOR_COMPONENT_FRACTION * norm / nonzero(precise_prior_norm(direction)))

        result = model._restore(raw, capture=True, second_prior_transform=transform)
        if any(not torch.equal(a, b) for a, b in zip(learned.stages[0].trajectory, result.stages[0].trajectory,
                                                   strict=True)):
            raise ValueError("Prior and physics overlap arm changed the first stage")
        written = result.stages[1].trajectory[1] - first
        wanted = PRIOR_COMPONENT_FRACTION * precise_prior_norm(original_edit * scale)
        matched = (precise_prior_norm(written) - wanted).abs() <= 5e-6 * raw_norm
        if not bool(matched.all()):
            raise ValueError(f"{mode} did not match the actual second prior dose")
        metrics[f"{mode}_dose_match"] = matched.flatten().tolist()
        output.append(result.restored)
    return output, metrics


def prior_activation_restore(model, raw, mode, matched_deltas=()):
    """Change the actual complex prior before the receiver residual and CG are formed."""
    readings = []
    limit = model.config["prior_limit"]

    def activate(features, timing):
        logits = restoration.unpack(model.stage.prior(features))
        legacy = logits.tanh()
        radial = mode in ("radial", "radial_matched")
        proposed = radial_prior_activation(logits) if radial else legacy
        if mode == "clipped_complex":
            proposed = legacy / legacy.abs().clamp_min(1.)
        edit = limit * timing.advance(proposed)
        fallback = torch.zeros_like(edit[:, :1].real, dtype=torch.bool)
        if mode == "radial_matched":
            reference = matched_deltas[len(readings)]
            norm = precise_prior_norm(edit)
            fallback = norm == 0.
            edit = torch.where(fallback, reference, edit * (precise_prior_norm(reference) / nonzero(norm)))
        readings.append((legacy, proposed, edit, fallback))
        return edit

    with patch.object(model, "prior_delta", side_effect=activate):
        output = model._restore(raw, capture=True)
    if len(readings) != 2:
        raise ValueError("Complex prior diagnostic must run both actual pre-solve edits")
    return output, readings


def joint_observation_readouts(model, raw, noiseless, reference):
    """Replace one observation-evidence term while reading out the actual latent writeback."""
    cfg = model.config
    if (cfg.get("joint_update") != "calibrated" or cfg.get("precision_gain") != "directional"
            or cfg.get("precision_gain_limit") != .25 or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)
            or not cfg.get("observation_frame")):
        raise ValueError("Expected the frozen R145 calibrated joint update")
    solve = restoration.solve_receive_increment
    executed = []

    def capture_increment(rhs, action, weight, steps, precision=None, *, diagonal=None):
        update = solve(rhs, action, weight, steps, precision, diagonal=diagonal)
        executed.append((rhs, action, weight, steps, precision, diagonal, update))
        return update

    with patch.object(restoration, "solve_receive_increment", side_effect=capture_increment):
        learned = model._restore(raw, capture=True)
    if len(executed) != 2:
        raise ValueError("Expected exactly two native joint solves")
    off = model._restore(raw, solve_gain_mode="off")
    rhs, estimated, weight, steps, precision, diagonal, baseline_update = executed[1]
    scale = rms(raw)
    first_in = learned.stages[0].trajectory[2] / scale
    prior_edit = learned.stages[1].trajectory[1] / scale - first_in
    canonical = reference.canonical / scale
    receiver_clean = noiseless / scale
    exact = receiving_coordinates(canonical, first_in, reference.action)
    target = exact.factor * canonical
    ideal_delta = target - first_in

    def increment(action, residual):
        term = weight * action.adjoint(restoration.apply_precision(residual, precision))
        return solve(prior_edit + term, action, weight, steps, precision, diagonal=diagonal), term

    noise_free, clean_term = increment(estimated, receiver_clean - estimated.apply(first_in))
    consistent, consistent_term = increment(estimated, estimated.apply(ideal_delta))
    exact_update, _ = increment(exact, receiver_clean - exact.apply(first_in))
    variants = {"noise_free_equal": noise_free, "consistent_equal": consistent,
                "exact_action_equal": exact_update, "target_equal": ideal_delta, "consistent_full": consistent}
    output = [raw, learned.restored, off.restored, learned.timing.apply(learned.stages[0].trajectory[2])]
    base_dose = precise_prior_norm(baseline_update)
    raw_norm = nonzero(precise_prior_norm(raw / scale))
    receive_norm = nonzero(precise_prior_norm(receiver_clean))
    native_error = precise_prior_norm(reference.action.apply(canonical) - receiver_clean) / receive_norm
    gauge_error = precise_prior_norm(exact.apply(target) - receiver_clean) / receive_norm
    metrics = {
        "native_action_replay_error": native_error.flatten().tolist(),
        "aligned_action_replay_error": gauge_error.flatten().tolist(),
        "estimated_action_error": (precise_prior_norm(estimated.apply(target) - receiver_clean) / receive_norm).flatten().tolist(),
        "baseline_update_rms": (base_dose / raw_norm).flatten().tolist(),
        "true_noise_term_shift": (precise_prior_norm(clean_term - (rhs - prior_edit)) / raw_norm).flatten().tolist(),
        "operator_mismatch_term_shift": (precise_prior_norm(consistent_term - clean_term) / raw_norm).flatten().tolist(),
    }
    for name, requested in variants.items():
        size = precise_prior_norm(requested)
        metrics[f"{name}_before_scaling_rms"] = (size / raw_norm).flatten().tolist()
        if name.endswith("_equal"):
            fallback = size == 0.
            delta = torch.where(fallback, baseline_update, requested * (base_dose / nonzero(size)))
            written = (first_in + delta) - first_in
            match = (precise_prior_norm(written) - base_dose).abs() <= 5e-6 * raw_norm
            if not bool(match.all()):
                raise ValueError(f"{name} did not match the actual second-stage writeback dose")
            metrics[f"{name}_dose_match"] = match.flatten().tolist()
            metrics[f"{name}_fallback_dose_count"] = fallback.flatten().tolist()
        else:
            delta = requested
        output.append(learned.timing.apply((first_in + delta) * scale))
    return output, metrics


def early_reference_readouts(model, raw, _noiseless, reference):
    cfg = model.config
    if (cfg.get("joint_update") != "calibrated" or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)
            or not cfg.get("observation_frame") or reference.native_clean is None):
        raise ValueError("Expected R145 calibrated and its matched native source reference")
    learned = model._restore(raw, capture=True)
    off = model._restore(raw, solve_gain_mode="off")
    scale = rms(raw)
    raw_norm = nonzero(precise_prior_norm(raw / scale))
    coarse = learned.coarse / scale
    first = learned.stages[0].trajectory[2] / scale
    final = learned.stages[1].trajectory[2] / scale
    target = align_shape(reference.canonical / scale, coarse)
    early_gap, late_gap = target - coarse, target - first
    base_length = precise_prior_norm(first - coarse) + precise_prior_norm(final - first)
    early_distance, late_distance = precise_prior_norm(early_gap), precise_prior_norm(late_gap)
    direction = early_gap / nonzero(early_distance)
    late_projection = (direction.conj() * late_gap).real.sum(-1, keepdim=True).clamp_min(0.)
    dose = torch.minimum(base_length, torch.minimum(early_distance, late_projection))
    delta = dose * direction
    solve = restoration.solve_receive_increment

    def replace_first(delta):
        solves = 0

        def update(*args, **kwargs):
            nonlocal solves
            solves += 1
            return delta if solves == 1 else solve(*args, **kwargs)

        with patch.object(restoration, "solve_receive_increment", side_effect=update):
            output = model._restore(raw, capture=True)
        if (solves != 2 or not torch.equal(output.coarse, learned.coarse)
                or not torch.equal(output.timing.gate, learned.timing.gate)):
            raise ValueError("The source intervention altered the coarse state or timing")
        written = output.stages[0].trajectory[2] / scale - coarse
        if not bool((precise_prior_norm(written - delta) <= 5e-6 * raw_norm).all()):
            raise ValueError("The replacement did not enter the first physical writeback")
        return output

    early = replace_first(delta)
    half = replace_first(.5 * early_gap)
    early_actual = early.stages[0].trajectory[2] / scale - coarse
    late_written = first + delta
    late_actual = late_written - first
    early_error = (precise_prior_norm(early_actual) - dose).abs()
    late_error = (precise_prior_norm(late_actual) - dose).abs()
    match = torch.maximum(early_error, late_error) <= 5e-6 * raw_norm
    vector_match = precise_prior_norm(early_actual - late_actual) <= 5e-6 * raw_norm
    if not bool((match & vector_match).all()):
        raise ValueError("Expected the same delivered early and late reference vectors")
    metrics = dict(equal_dose_match=match.flatten().tolist(),
                   equal_vector_dose_match=vector_match.flatten().tolist(),
                   distance_capped_dose_count=(dose < base_length).flatten().tolist(),
                   zero_edit_dose_count=(dose == 0.).flatten().tolist())
    for name, size in (("learned_path_length", base_length), ("equal_edit", dose),
                       ("coarse_reference_gap", early_distance), ("first_reference_gap", late_distance),
                       ("early_real_second_step", precise_prior_norm(
                           early.stages[1].trajectory[2] / scale - early.stages[0].trajectory[2] / scale)),
                       ("half_real_second_step", precise_prior_norm(
                           half.stages[1].trajectory[2] / scale - half.stages[0].trajectory[2] / scale))):
        metrics[name] = (size / raw_norm).flatten().tolist()
    readout = learned.timing.apply
    return [raw, learned.restored, off.restored, readout(learned.coarse), readout(learned.stages[0].trajectory[2]),
            readout(early.stages[0].trajectory[2]), early.restored, readout(late_written * scale),
            readout(half.stages[0].trajectory[2]), half.restored, readout(target * scale), reference.native_clean], metrics


def reference_coordinate_readouts(model, raw, _unused, reference):
    cfg = model.config
    if cfg.get("joint_update") != "calibrated" or not cfg.get("observation_frame") or reference.native_clean is None:
        raise ValueError("Expected R145 in observation coordinates with same-packet source reference")
    learned = model._restore(raw, capture=True)
    off = model._restore(raw, solve_gain_mode="off")
    scale = rms(raw)
    canonical = reference.canonical
    normalized = canonical / scale
    anchor = learned.coarse / scale
    coherence = (normalized.conj() * anchor).sum(-1, keepdim=True)
    phase = torch.where(coherence.abs() > 0., coherence / nonzero(coherence.abs()), torch.ones_like(coherence))
    amplitude = packet_norm(anchor) / nonzero(packet_norm(normalized))
    matched = align_shape(normalized, anchor) * scale
    latent = learned.stages[-1].trajectory[2]
    gate = learned.timing.gate.flatten()
    waves = [raw, learned.restored, off.restored, latent, reference.native_clean]
    for factors in REFERENCE_COORDINATE_FACTORS.values():
        wave = canonical
        if "phase" in factors and "rms" in factors:
            wave = matched
        elif "phase" in factors:
            wave = canonical * phase
        elif "rms" in factors:
            wave = canonical * amplitude
        if "timing" in factors:
            wave = learned.timing.apply(wave)
        waves.append(wave)
    replay_error = precise_prior_norm(learned.restored - learned.timing.apply(latent)) / nonzero(precise_prior_norm(raw))
    if not bool((replay_error < 5e-6).all()):
        raise ValueError("Latent readout is not the native input to the frozen timing transform")
    return waves, dict(phase_abs_radians=phase.angle().abs().flatten().tolist(),
                       amplitude_multiplier=amplitude.flatten().tolist(),
                       timing_gate=gate.tolist(), timing_active_dose_count=(gate > 0.).tolist(),
                       learned_output_timing_error=replay_error.flatten().tolist())


class SimulatorReceiveMetadata(NamedTuple):
    action: object
    expected_noise_power: torch.Tensor


def simulator_metadata_batch(clean, raw, scene, render, device, *, include_disturbance=False):
    actions, powers, errors, disturbances = [], [], [], []
    for clean_i, raw_i, render_i in zip(clean, raw, render, strict=True):
        if scene == "clean":
            noiseless, action, _, error = exact.traced_packet(clean_i, raw_i, scene, render_i)
            expected_power = 0.
        else:
            recorded = render_i()
            noiseless, action, _, error = exact.traced_packet(clean_i, raw_i, scene, lambda: recorded)
            _, _, _, aperture, _, metadata, trace = recorded
            expected_power = simulator_noise_power(metadata, trace, aperture)
        if include_disturbance:
            disturbances.append(raw_i - noiseless)
        actions.append(action)
        powers.append(expected_power)
        errors.append(error)
    power_tensor = torch.as_tensor(powers, device=device, dtype=torch.float32)[:, None]
    source_disturbance = (shared.source_iq_tensor(np.asarray(disturbances, dtype=np.complex64), device)
                          if include_disturbance else None)
    return source_disturbance, SimulatorReceiveMetadata(oracle_batch(actions), power_tensor), errors


def simulator_assisted_readouts(model, raw, _unused, metadata):
    """Use the applied receive operator and expected noise power, without the noise realization."""
    cfg = model.config
    if (cfg.get("joint_update") != "calibrated" or cfg.get("precision_gain") != "directional"
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4) or not cfg.get("observation_frame")):
        raise ValueError("Expected the frozen R145 calibrated joint update")
    action, noise_power = metadata
    if noise_power.shape != (len(raw), 1) or not bool((torch.isfinite(noise_power) & (noise_power >= 0.)).all()):
        raise ValueError("Expected a finite nonnegative nominal noise power per packet")
    learned = model._restore(raw)
    off = model._restore(raw, solve_gain_mode="off")
    scale = rms(raw)
    normalized_noise = noise_power / scale.square()
    precision = restoration.observation_precision(raw / scale, **cfg["precision"])
    reliability = (1. + normalized_noise).reciprocal()
    original_timing = model.timing.forward

    def simulator_timing(observed):
        frame = original_timing(observed)
        # The supplied operator maps the native source time grid directly into the observed grid.
        return frame._replace(gate=torch.zeros_like(frame.gate))

    with patch.object(model.timing, "forward", side_effect=simulator_timing):
        native_timing = model._restore(raw, capture=True)
        solve_only = model._restore(raw, known_action=action, capture=True)
        with patch.object(model, "receive_action", return_value=action):
            joint = model._restore(raw, capture=True)
            joint_off = model._restore(raw, solve_gain_mode="off")
            with patch.object(restoration, "observation_precision", return_value=precision * reliability):
                joint_power = model._restore(raw, capture=True)

    weight = (normalized_noise + .05).reciprocal()
    inverse = restoration.solve_receive_increment(weight * action.adjoint(raw / scale), action, weight, 12) * scale
    actual_innovation = joint.stages[0].trajectory[0]
    expected_innovation = raw - action.apply(joint.coarse)
    innovation_error = precise_prior_norm(actual_innovation - expected_innovation) / nonzero(precise_prior_norm(raw))
    if (not bool((innovation_error < 5e-6).all())
            or any(bool(result.timing.gate.any()) for result in (native_timing, solve_only, joint, joint_power))):
        raise ValueError("Declared simulator operator or native timing did not enter the first stage")
    metrics = {
        "normalized_nominal_noise_power": normalized_noise.flatten().tolist(),
        "nominal_reliability": reliability.flatten().tolist(),
        "first_innovation_replay_error": innovation_error.flatten().tolist(),
    }
    for name, result in (("sim_joint", joint), ("sim_power_joint", joint_power)):
        for i, stage in enumerate(result.stages, 1):
            metrics[f"{name}_stage_{i}_attenuation"] = stage.precision_gain.fraction.flatten().tolist()
    return [raw, learned.restored, off.restored, native_timing.restored, solve_only.restored, joint.restored, joint_off.restored,
            joint_power.restored, inverse], metrics


def simulator_noise_precision_readouts(model, raw, _unused, metadata):
    from .simulator_precision import PRECISION_ARMS, simulator_precision_readouts

    observed = np.asarray(raw.tolist(), dtype=np.complex64)
    variance = metadata.expected_noise_power.flatten().tolist()
    with ThreadPoolExecutor(max_workers=2) as executor:
        results, anisotropy = zip(*executor.map(simulator_precision_readouts, metadata.action.actions, observed,
                                                variance), strict=True)
    metrics = {"iq_precision_eigenvalue_ratio": list(anisotropy)}
    energy = np.maximum(np.mean(np.abs(observed.astype(np.complex128)) ** 2, axis=-1), 1e-12)
    metrics["nominal_noise_fraction"] = (np.asarray(variance) / energy).tolist()
    output = [raw, model(raw), model._restore(raw, solve_gain_mode="off").restored]
    for name in PRECISION_ARMS:
        rows = [result[name] for result in results]
        waves = np.stack([result.wave for result in rows])
        output.append(replay.tensor(waves.view(np.float32), raw.device).view(torch.complex64))
        metrics[f"{name}_ridge"] = [row.ridge for row in rows]
        metrics[f"{name}_residual_fraction"] = [row.residual / scale for row, scale in zip(rows, energy, strict=True)]
        metrics[f"{name}_outside_dose_count"] = [row.outside for row in rows]
    return output, metrics


def inverse_gain_readouts(model, raw, _unused, metadata, *, gains):
    from time import perf_counter

    from .simulator_inversion import inverse_evidence

    base = [raw, model(raw), model._restore(raw, solve_gain_mode="off").restored]
    observed = np.asarray(raw.tolist(), dtype=np.complex64)
    stats, elapsed = [], []
    for action, received, variance in zip(metadata.action.actions, observed,
                                          metadata.expected_noise_power.flatten().tolist(), strict=True):
        start = perf_counter()
        stats.append(inverse_evidence(action, received, variance))
        elapsed.append(1000. * (perf_counter() - start))
    front_values, directions, features = (np.stack(values) for values in zip(*stats, strict=True))
    front = replay.tensor(front_values.view(np.float32), raw.device).view(torch.complex64)
    direction = replay.tensor(directions.view(np.float32), raw.device).view(torch.complex64)
    features = replay.tensor(features, raw.device)
    metrics = {"cpu_inverse_and_band_basis_ms": elapsed}
    output = [*base, front]
    for name, gain in gains.items():
        restored = gain(front, direction, features)
        coefficients = gain.coefficients(features)
        metrics[f"{name}_gain_mean"] = coefficients.mean(-1).tolist()
        metrics[f"{name}_gain_max_abs"] = coefficients.abs().amax(-1).tolist()
        metrics[f"{name}_relative_edit"] = ((restored - front).abs().square().mean(-1).sqrt() / rms(raw).flatten()).tolist()
        output.append(restored)
    return output, metrics


def simulator_joint_readouts(model, raw, _unused, metadata, *, models):
    from .simulator_joint_restorer import SimulatorAction, SimulatorObservation

    side_info = SimulatorObservation(SimulatorAction.pack(metadata.action.actions, raw.device),
                                     metadata.expected_noise_power)
    fitted = models["gain"].estimate(raw, side_info)
    switched_off = models["gain"].estimate(raw, side_info, gain=False)
    no_gain_fit = models["gain_off"].estimate(raw, side_info, gain=False)
    scale = rms(raw).flatten()

    def relative_rms(wave):
        return (wave.abs().square().mean(-1).sqrt() / scale).tolist()

    statistics = {}
    for i, (with_gain, without_gain) in enumerate(zip(fitted.stages, switched_off.stages, strict=True), 1):
        statistics.update({
            f"stage_{i}_gain_edit_relative": relative_rms(with_gain.gain_edit),
            f"stage_{i}_disturbance_relative": relative_rms(with_gain.disturbance),
            f"stage_{i}_innovation_change_relative": relative_rms(with_gain.innovation - without_gain.innovation),
            f"stage_{i}_waveform_change_relative": relative_rms(with_gain.waveform - without_gain.waveform),
        })
    return [raw, model(raw), model._restore(raw, solve_gain_mode="off").restored, fitted.initial,
            no_gain_fit.waveform, fitted.waveform, switched_off.waveform, fitted.stages[0].waveform], statistics


def diagnostic_subset(rt, rx):
    if rt["run_id"] in FULL_PANELS:
        if len(rx) != 600 or len(np.unique(rx)) != 5 or not np.all(np.unique(rx, return_counts=True)[1] == 120):
            raise ValueError("Expected the full balanced source V panel")
        return np.arange(len(rx))
    return exact.panel(rx)


def complex_prior_readouts(model, raw, _noiseless, _reference):
    cfg = model.config
    if (cfg.get("precision_gain") != "directional" or cfg.get("precision_gain_limit") != .25
            or (cfg["solve_strength"], cfg["cg_steps"]) != (.7, 4)):
        raise ValueError("Expected frozen R138 bounded directional weights")
    learned, baseline = prior_activation_restore(model, raw, "complex")
    off = model._restore(raw, solve_gain_mode="off")
    references = tuple(reading[2] for reading in baseline)
    rows = [raw, learned.restored, off.restored]
    edits = {"learned": baseline}
    executed = {"learned": learned}
    for mode in COMPLEX_PRIOR_MODES[3:]:
        result, readouts = prior_activation_restore(model, raw, mode, references)
        rows.append(result.restored)
        edits[mode] = readouts
        executed[mode] = result
    metrics = {}
    raw_norm = nonzero(packet_norm(raw))
    scale = rms(raw)
    for mode, values in edits.items():
        result = executed[mode]
        first, second = (stage.trajectory for stage in result.stages)
        applied_edits = (first[1] - result.coarse, second[1] - first[2])
        for i, ((old, applied, edit, fallback), written) in enumerate(zip(values, applied_edits, strict=True), 1):
            prefix = f"{mode}_stage{i}"
            metrics[f"{prefix}_over_peak_fraction"] = (old.abs() > 1.).float().mean(-1).tolist()
            metrics[f"{prefix}_legacy_peak"] = old.abs().amax(-1).tolist()
            metrics[f"{prefix}_over_any_dose_count"] = (old.abs().amax(-1) > 1.).tolist()
            metrics[f"{prefix}_used_activation_peak"] = applied.abs().amax(-1).tolist()
            metrics[f"{prefix}_used_edit_rms"] = (packet_norm(edit * scale) / raw_norm).flatten().tolist()
            delta = edit - references[i-1]
            metrics[f"{prefix}_edit_difference"] = (packet_norm(delta * scale) / raw_norm).flatten().tolist()
            if mode == "radial_matched":
                mismatch = (precise_prior_norm(written) - precise_prior_norm(references[i - 1]) * scale).abs() / raw_norm
                matched = mismatch < 5e-6
                if not bool(matched.all()):
                    raise ValueError("The radial direction did not match the frozen packet prior dose")
                metrics[f"{prefix}_dose_match"] = matched.flatten().tolist()
                metrics[f"{prefix}_fallback_dose_count"] = fallback.flatten().tolist()
    return rows, metrics


def factorial_interaction(hits):
    """Per-packet change in the benefit of exact noise under exact receive action."""
    return (hits["exact_action_noise"].astype(np.int8) - hits["exact_action"]
            - hits["exact_noise"] + hits["learned"])


def traced_batch(clean, raw, scene, render, device, *, include_canonical=False, include_native_clean=False):
    parts = [exact.traced_packet(clean_i, raw_i, scene, trace)
             for clean_i, raw_i, trace in zip(clean, raw, render, strict=True)]
    signals, actions, canonical, errors = zip(*parts, strict=True)
    signal = shared.source_iq_tensor(np.asarray(signals, dtype=np.complex64), device)
    operator = oracle_batch(actions)
    if include_canonical:
        waveform = shared.source_iq_tensor(np.asarray(canonical, dtype=np.complex64), device)
        native = shared.source_iq_tensor(np.asarray(clean, dtype=np.complex64), device) if include_native_clean else None
        operator = PriorReference(waveform, operator, native)
    return signal, operator, list(errors)


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, parent_rt, parent, cfg = spec(runtime)
    plan = diagnostic(rt["run_id"])
    readouts = {FACTORIAL_RUN: factorial_readouts, TOTAL_AXES_RUN: total_axis_readouts,
                DELIVERED_AXIS_RUN: delivered_axis_readouts, RECEIVER_DOSE_RUN: receiver_dose_readouts,
                 PRECISION_DIRECTION_RUN: precision_direction_readouts, PRIOR_ACTION_RUN: prior_action_readouts,
                 ACTION_GAUGE_RUN: action_gauge_readouts, STAGE_BALANCE_RUN: stage_balance_readouts,
                 BAND_DIRECTION_RUN: band_direction_readouts, COMPLEX_PRIOR_RUN: complex_prior_readouts,
                 PRIOR_COMPONENT_RUN: component_prior_readouts,
                 PRIOR_SOLVE_OVERLAP_RUN: prior_solve_overlap_readouts,
                 JOINT_OBSERVATION_RUN: joint_observation_readouts,
                 EARLY_REFERENCE_RUN: early_reference_readouts,
                 REFERENCE_COORDINATE_RUN: reference_coordinate_readouts,
                 SIMULATOR_PRECISION_RUN: simulator_noise_precision_readouts,
                 STAGE_FATES_RUN: stage_fates.readouts,
                 RECEIVE_SUPPORT_RUN: receive_support.readouts,
                 STAGE_DOSE_RUN: stage_dose.readouts,
                 DELIVERED_STEP_RUN: delivered_step.readouts,
                 STAGE_MEASUREMENT_TERMS_RUN: measurement_terms.readouts,
                 PHYSICAL_INVERSE_INPUTS_RUN: physical_inverse_inputs.readouts,
                 CLEAN_OPERATOR_COMPONENTS_RUN: clean_operator_components.readouts,
                 POST_CORRECTION_ORACLE_RUN: post_correction_oracle.readouts,
                 STAGE_ACTION_RUN: stage_action_probe.readouts,
                 LATE_COMPONENTS_RUN: stage_action_components.readouts,
                 SIMULATOR_ASSISTED_RUN: simulator_assisted_readouts}.get(
        rt["run_id"], solver_readouts)
    stage_audit = rt["run_id"] == STAGE_FATES_RUN
    native_only = rt["run_id"] in NATIVE_ONLY_RUNS
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Receiver replay requires the registered current simulator")
    shared.prior.base.numerical_policy()
    protocol.verify_weights(parent, side, parent_rt, cfg,
                            only=plan.arm if rt["run_id"] in FROZEN_FIT_ONLY_RUNS else None)
    source, source_ids, _ = shared.source_access(rt, project, side)
    model = load_observation_restorer(parent / side / plan.arm / "model.pt", "cuda")
    if rt["run_id"] == INVERSE_GAIN_RUN:
        from functools import partial
        from .simulator_inversion_source import load_models

        readouts = partial(inverse_gain_readouts, gains=load_models(root / side, rt["code_commit"], "cuda"))
    elif rt["run_id"] == SIMULATOR_JOINT_RUN:
        from functools import partial
        from .simulator_joint_source import load_frozen

        readouts = partial(simulator_joint_readouts, models=load_frozen(root / side, rt["code_commit"], side, "cuda"))
    elif rt["run_id"] in SIMULATOR_FROZEN_RUNS:
        from functools import partial
        from .simulator_joint_source import load_frozen

        joint_root = project / "runs" / SIMULATOR_JOINT_RUN
        joint_runtime = read(project / "releases" / f"{SIMULATOR_JOINT_RUN}-release" / "runtime.json")
        if (joint_runtime["run_id"] != SIMULATOR_JOINT_RUN
                or read(joint_root / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0)):
            raise ValueError("Expected the completed frozen simulator-conditioned experiment")
        models = load_frozen(joint_root / side, joint_runtime["code_commit"], side, "cuda")
        diagnostic_module = SIMULATOR_FROZEN_DIAGNOSTICS[rt["run_id"]]
        readouts = partial(diagnostic_module.readouts, restored=models["gain"])
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    classes = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]

    def classify(wave):
        logits = reader(wave)
        if logits.shape != (len(wave), classes) or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid frozen source logits")
        return logits.argmax(-1).tolist()

    smoke = shared.source_iq_tensor(protocol.original.packets(source, source_ids[:2], side), "cuda")
    clean_smoke = np.asarray(smoke.tolist(), dtype=np.complex64)
    native_reference = rt["run_id"] in (EARLY_REFERENCE_RUN, REFERENCE_COORDINATE_RUN)
    full_reference = native_reference or rt["run_id"] in (PRIOR_ACTION_RUN, ACTION_GAUGE_RUN, BAND_DIRECTION_RUN, JOINT_OBSERVATION_RUN)

    def diagnostic_batch(clean, received, scene, render):
        if rt["run_id"] == LATE_COMPONENTS_RUN:
            return stage_action_components.prepare_batch(clean, received, scene, render, "cuda")
        if rt["run_id"] in (SIMULATOR_ASSISTED_RUN, *SIMULATOR_FIT_RUNS, SIMULATOR_PRECISION_RUN, *SIMULATOR_FROZEN_RUNS):
            return simulator_metadata_batch(clean, received, scene, render, "cuda",
                                            include_disturbance=rt["run_id"] in SIMULATOR_NOISE_REPLAY_RUNS)
        return traced_batch(clean, received, scene, render, "cuda", include_canonical=full_reference,
                            include_native_clean=native_reference)

    noiseless, oracle = (None, None) if native_only else diagnostic_batch(
        clean_smoke, clean_smoke, "clean", (None,) * len(smoke))[:2]
    for wave in readouts(model, smoke, noiseless, oracle)[0]:
        classify(wave)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day, old, controls = source_panel(rt["run_id"], parent_rt, project, parent, cfg, side)
    subset = diagnostic_subset(rt, rx)
    ids, rx, day = ids[subset], rx[subset], day[subset]
    arm = list(protocol.TRIALS[plan.parent]).index(plan.arm)
    if rt["run_id"] == DELIVERED_STEP_RUN:
        prior_root = project / "runs" / STAGE_DOSE_RUN
        prior_runtime = read(project / "releases" / f"{STAGE_DOSE_RUN}-release" / "runtime.json")
        prior_state = read(prior_root / "state.json")
        if prior_state != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
            raise ValueError("Expected the independently scored R159 source diagnostic")
        stage_panel = frozen(prior_runtime, prior_root, side)
        if any(not np.array_equal(actual, reference) for actual, reference in zip((ids, rx, day), stage_panel[:3], strict=True)):
            raise ValueError("The R159 dose anchor must share the registered source panel")
        stage_quarter = stage_panel[-1][:, stage_dose.MODES.index("learned_first_quarter_second"), :]
    if rt["run_id"] in SIMULATOR_FROZEN_RUNS:
        joint_panel = frozen(joint_runtime, joint_root, side)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), joint_panel[:3], strict=True)):
            raise ValueError("The frozen R158 anchor must match all source packet and group IDs")
    witness_run, witness_names = None, ()
    if rt["run_id"] in SIMULATOR_CARRY_RUNS:
        witness_run = SIMULATOR_DISTURBANCE_RUN
        witness_names = simulator_measurement_carry.DISTURBANCE_ANCHORS
    elif rt["run_id"] == SIMULATOR_PHYSICAL_NOISE_RUN:
        witness_run = SIMULATOR_CARRY_RECOVERY_RUN
        witness_names = ("exact_physical",)
    elif rt["run_id"] == CLEAN_OPERATOR_COMPONENTS_RUN:
        witness_run = PHYSICAL_INVERSE_INPUTS_RUN
        witness_names = ("raw", "learned", "off")
    elif rt["run_id"] == LATE_COMPONENTS_RUN:
        witness_run = STAGE_ACTION_RUN
        witness_names = ("exact_noise", "exact_second")
    if witness_run is not None:
        witness_root = project / "runs" / witness_run
        witness_runtime = read(project / "releases" / f"{witness_run}-release" / "runtime.json")
        if read(witness_root / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
            raise ValueError("Expected completed source disturbance reference predictions")
        witness_panel = frozen(witness_runtime, witness_root, side)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), witness_panel[:3], strict=True)):
            raise ValueError("The disturbance reference must use the same registered source packet and group IDs")
        witness_modes = diagnostic(witness_run).modes
    if not native_only:
        clean, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("The probe must preserve the registered source panel order")
    indices = replay.tensor(rows, "cpu")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    batches, diagnostics, dose_masks = [], {}, []
    batch_size = shared.prior.stage.BATCH[side]
    for j, scene in enumerate(diagnostic_cases(rt["run_id"])):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices]
        outputs, stats = [], {}
        for start in range(0, len(ids), batch_size):
            stop = min(start + batch_size, len(ids))
            raw = observed[start:stop]
            noiseless, oracle, errors = None, None, None
            if not native_only:
                trace = (lambda i=i: render(i, scene) for i in range(start, stop))
                received = np.asarray(raw.tolist(), dtype=np.complex64)
                noiseless, oracle, errors = diagnostic_batch(clean[start:stop], received, scene, trace)
            reference = (shared.source_iq_tensor(np.asarray(clean[start:stop], dtype=np.complex64), "cuda")
                         if rt["run_id"] == DELIVERED_AXIS_RUN else noiseless)
            waves, summary = readouts(model, raw.cuda(), reference, oracle)
            outputs.append([classify(wave) for wave in waves])
            if errors is not None:
                summary["operator_relative_trace_error"] = errors
            for key, values in summary.items():
                stats.setdefault(key, []).extend(values)
        decided = np.concatenate(outputs, axis=-1).astype(np.int16)
        references = [controls[j, protocol.original.CONTROLS.index("raw"), subset]]
        if old is not None:
            references.extend(old[j, arm, protocol.readouts(plan.parent).index(mode), subset]
                              for mode in ("final", "solve_gain_off"))
        for column, reference in zip(decided[:len(references)], references, strict=True):
            if not np.array_equal(column, reference):
                raise ValueError("Diagnostic decisions differ from the available frozen source reference")
        if rt["run_id"] == POST_CORRECTION_ORACLE_RUN:
            column = plan.modes.index("fixed_ridge015")
            fixed = protocol.readouts(plan.parent).index("fixed_ridge015")
            if not np.array_equal(decided[column], old[j, arm, fixed, subset]):
                raise ValueError("The fixed ridge must replay the frozen R175 decision")
        if stage_audit and not np.array_equal(decided[plan.modes.index("first_prior_latent")],
                old[j, arm, protocol.readouts(plan.parent).index("stage1_prior"), subset]):
            raise ValueError("Latent first-prior witness differs from the frozen parent")
        if rt["run_id"] == STAGE_DOSE_RUN:
            parent_modes = protocol.readouts(plan.parent)
            for column, anchor in stage_dose.PARENT_READOUTS.items():
                if not np.array_equal(decided[plan.modes.index(column)], old[j, arm, parent_modes.index(anchor), subset]):
                    raise ValueError("A fixed stage-dose readout disagrees with the frozen parent scalar dose")
        if rt["run_id"] in (DELIVERED_STEP_RUN, STAGE_MEASUREMENT_TERMS_RUN):
            anchor = protocol.readouts(plan.parent).index("stage1_solved_observed")
            if not np.array_equal(decided[plan.modes.index("stage_one")], old[j, arm, anchor, subset]):
                raise ValueError("The first-stage output changed from the frozen parent")
        if rt["run_id"] == DELIVERED_STEP_RUN:
            if not np.array_equal(decided[plan.modes.index("quarter_second")], stage_quarter[j]):
                raise ValueError("The quarter second-stage output changed from R159")
        if rt["run_id"] in SIMULATOR_FROZEN_RUNS:
            for column, anchor in diagnostic_module.PAIRED_ANCHORS.items():
                if not np.array_equal(decided[plan.modes.index(column)], joint_panel[-1][j, SIMULATOR_JOINT_MODES.index(anchor)]):
                    raise ValueError("A simulator joint term replay disagrees with the frozen R158 decision")
        for anchor in witness_names:
            reference_decisions = witness_panel[-1][j, witness_modes.index(anchor)]
            if not np.array_equal(decided[plan.modes.index(anchor)], reference_decisions):
                raise ValueError("The physical disturbance intervention differs from its frozen reference")
        if not all(np.isfinite(value).all() for value in stats.values()):
            raise FloatingPointError("Nonfinite residual diagnostic")
        diagnostics[scene] = {key: int(np.sum(values)) if key.endswith(("_dose_match", "_dose_count"))
                              else np.quantile(values, [.1, .5, .9]).tolist() for key, values in stats.items()}
        batches.append(decided)
        if rt["run_id"] == PRECISION_DIRECTION_RUN:
            dose_masks.append(np.stack([
                np.asarray(stats[f"{mode}_stage1_dose_match"], dtype=bool)
                & np.asarray(stats[f"{mode}_stage2_dose_match"], dtype=bool)
                for mode in PRECISION_DIRECTIONS
            ]))
        print("SOURCE_RESIDUAL_ORACLE_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        additional = {"known_dose_mask": np.stack(dose_masks)} if dose_masks else {}
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(batches), **additional)
    write(folder / "prediction.json", dict(**expected(rt), diagnostics=diagnostics))


def expected(rt):
    plan = diagnostic(rt["run_id"])
    count = 600 if rt["run_id"] in FULL_PANELS else exact.COUNT
    evidence = dict(status="PREDICTIONS_FROZEN", count=count, code_commit=rt["code_commit"],
                    parent=plan.parent, arm=plan.arm, cases=list(diagnostic_cases(rt["run_id"])), modes=list(plan.modes),
                    exact_observed_replay=True, source_truth_reads=0, target_reads=0)
    if rt["run_id"] in (FACTORIAL_RUN, TOTAL_AXES_RUN, DELIVERED_AXIS_RUN, RECEIVER_DOSE_RUN, PRECISION_DIRECTION_RUN, PRIOR_ACTION_RUN, ACTION_GAUGE_RUN, STAGE_BALANCE_RUN, BAND_DIRECTION_RUN, COMPLEX_PRIOR_RUN):
        evidence.update(solve_strength=.7, cg_steps=4)
    if rt["run_id"] == STAGE_ACTION_RUN:
        evidence.update(physical_inverse_ridge=.15, cg_steps=12, exact_noise_stage=1,
                        second_stage_measurement="carried", oracle_input="same_packet_source_simulation",
                        exact_action_scope="stage_specific_solve_only")
    if rt["run_id"] == LATE_COMPONENTS_RUN:
        evidence.update(physical_inverse_ridge=.15, cg_steps=12, exact_noise_stage=1,
                        second_stage_measurement="carried", oracle_input="same_packet_source_simulation",
                        exact_action_scope="late_solve_components_only", witness_run=STAGE_ACTION_RUN)
    if rt["run_id"] == POST_CORRECTION_ORACLE_RUN:
        evidence.update(cg_steps=12, precision_source="same_packet_stage_corrected_minus_noiseless",
                        replacement_stages={"exact_first": [1], "exact_second": [2], "exact_both": [1, 2]})
    if rt["run_id"] == DELIVERED_AXIS_RUN:
        evidence.update(stage=2, output_frame="observed", reference="same_packet_clean_in_frozen_timing_aligned_to_stage2_prior")
    if rt["run_id"] == RECEIVER_DOSE_RUN:
        evidence["gain_solve_doses"] = {key: list(factors) for key, factors in RECEIVER_DOSE_ARMS.items()}
    if rt["run_id"] == PRECISION_DIRECTION_RUN:
        evidence["precision_fractions"] = {mode: value for mode, (_, value) in PRECISION_DIRECTIONS.items()}
        evidence["fixed_dose_coverage"] = "prediction_mask_requiring_both_stages"
    if rt["run_id"] == PRIOR_ACTION_RUN:
        evidence.update(stage=2, prior_fraction=PRIOR_FRACTION, direct_disturbance="frozen_estimate",
                        reference="physical_canonical_shape_at_learned_prior_phase_and_scale")
    if rt["run_id"] == ACTION_GAUGE_RUN:
        evidence.update(stage=2, reference="native_source_canonical", calibration="stage2_prior_phase_and_rms",
                        direct_disturbance="frozen_estimate_or_exact_source_simulation")
    if rt["run_id"] == STAGE_BALANCE_RUN:
        evidence["stage_balance_fractions"] = {mode: list(pair) for mode, pair in STAGE_BALANCE_ARMS.items()}
    if rt["run_id"] == BAND_DIRECTION_RUN:
        evidence.update(bands=16, accepted_fraction=BAND_FRACTION, signed_band_contrast=BAND_CONTRAST)
    if rt["run_id"] == COMPLEX_PRIOR_RUN:
        evidence.update(activation_peak_limit=1., matched_prior_norm="same_packet_in_both_stages")
    if rt["run_id"] == PRIOR_COMPONENT_RUN:
        evidence.update(solve_strength=.7, cg_steps=4, stage=2, carrier_floor=PRIOR_COMPONENT_FLOOR,
                        prior_fraction=PRIOR_COMPONENT_FRACTION, attenuated_component=PRIOR_COMPONENT_ATTENUATION,
                        matched_prior_norm="same_packet_actual_second_prior", first_stage_unchanged=True)
    if rt["run_id"] == PRIOR_SOLVE_OVERLAP_RUN:
        evidence.update(solve_strength=.7, cg_steps=4, stage=2, prior_fraction=PRIOR_COMPONENT_FRACTION,
                        overlap_attenuation=PRIOR_COMPONENT_ATTENUATION, first_stage_unchanged=True,
                        correction_frame="latent_second_solve_without_second_prior", min_rms=PRIOR_SOLVE_MIN_RMS)
    if rt["run_id"] == JOINT_OBSERVATION_RUN:
        evidence.update(solve_strength=.7, cg_steps=4, stage=2,
                        match="same_packet_learned_delivered_joint_increment",
                        gauge="stage1_solved_rms_and_complex_phase", precision_and_diagonal="frozen_second_stage")
    if rt["run_id"] == SIMULATOR_ASSISTED_RUN:
        evidence.update(solve_strength=.7, cg_steps=4, metadata_inputs=["applied_receive_action", "nominal_noise_power"],
                        native_timing_for_simulator_action=True, auxiliary_inverse_cg_steps=12,
                        exact_noise_inputs=0, clean_reference_inputs=0)
    if rt["run_id"] == INVERSE_GAIN_RUN:
        evidence.update(metadata_inputs=["applied_receive_action", "nominal_noise_power"],
                        inverse="exact_real_banded_ridge", native_timing_for_simulator_action=True,
                        exact_noise_inputs=0, clean_reference_inputs=0)
    if rt["run_id"] == SIMULATOR_JOINT_RUN:
        from .simulator_joint_restorer import INITIAL_STEPS, STAGE_STEPS
        from .simulator_joint_source import ARMS

        evidence.update(metadata_inputs=["applied_receive_action", "nominal_noise_power"],
                        initial_cg_steps=INITIAL_STEPS, stage_cg_steps=STAGE_STEPS, training_arms=list(ARMS),
                        exact_noise_inputs=0, clean_reference_inputs=0)
    if rt["run_id"] == EARLY_REFERENCE_RUN:
        evidence.update(solve_strength=.7, cg_steps=4, reference="native_source_aligned_to_coarse_shape",
                        common_dose="identical_coarse_direction_vector_capped_at_both_origins",
                        early_second_solve="fully_recomputed", includes_native_clean=True)
    if rt["run_id"] == REFERENCE_COORDINATE_RUN:
        evidence.update(factors=["global_phase", "rms_rescaling", "frozen_output_timing"], full_factorial=True,
                        reference="same_packet_canonical_and_native_clean", includes_learned_latent=True)
    if rt["run_id"] == SIMULATOR_PRECISION_RUN:
        from .simulator_precision import DISCREPANCY_BRACKET, DISCREPANCY_STEPS

        evidence.update(metadata_inputs=["applied_receive_action", "nominal_noise_power"],
                        precision="same_packet_normalized_real_iq_covariance", discrepancy="expected_weighted_noise_power",
                        ridge_bracket=list(DISCREPANCY_BRACKET), discrepancy_bisections=DISCREPANCY_STEPS,
                        exact_noise_inputs=0, clean_reference_inputs=0)
    if rt["run_id"] == STAGE_FATES_RUN:
        evidence.update(stages=[1, 2], output_frame="frozen_observed", stage_base="unchanged_deployed_state",
                        same_joint_equation=True, simulator_reads=0, clean_reference_inputs=0)
    if rt["run_id"] == RECEIVE_SUPPORT_RUN:
        evidence.update(stages=[1, 2], preserved_rhs="direct_measurement_after_learned_noise_subtraction",
                        filtered_rhs="prior_plus_real_gain_adjoint", receive_support="weighted_normal_resolvent_cg4",
                        norm_matching="reference_trajectory_learned_right_hand_side", simulator_reads=0,
                        clean_reference_inputs=0)
    if rt["run_id"] == STAGE_DOSE_RUN:
        evidence.update(stages=[1, 2], stage_doses={key: list(value) for key, value in stage_dose.DOSES.items()},
                        matched_parent_dose_columns=stage_dose.PARENT_READOUTS, second_stage_recomputed=True,
                        measurement_rhs_preserved=True, simulator_reads=0, clean_reference_inputs=0)
    if rt["run_id"] == DELIVERED_STEP_RUN:
        evidence.update(stage=2, output_frame="frozen_observed", matched_first_stage=True,
                        first_stage_anchor=plan.parent, quarter_stage_anchor=STAGE_DOSE_RUN,
                        simulator_reads=0, clean_reference_inputs=0)
    if rt["run_id"] == SIMULATOR_TERMS_RUN:
        evidence.update(term_anchor=SIMULATOR_JOINT_RUN, anchor_modes=simulator_joint_terms.PAIRED_ANCHORS,
                        metadata_inputs=["applied_receive_action", "nominal_noise_power"],
                        same_initial_waveform=True, terms=["native_prior", "receiver_disturbance"],
                        exact_noise_inputs=0, clean_reference_inputs=0)
    if rt["run_id"] == SIMULATOR_DISTURBANCE_RUN:
        evidence.update(term_anchor=SIMULATOR_JOINT_RUN, anchor_modes=simulator_disturbance.PAIRED_ANCHORS,
                        metadata_inputs=["applied_receive_action", "nominal_noise_power"],
                        oracle_input="same_packet_received_minus_noiseless_source_simulation",
                        oracle_stage=1, second_stage_recomputed=True, same_initial_waveform=True)
    if rt["run_id"] in SIMULATOR_CARRY_RUNS:
        evidence.update(term_anchor=SIMULATOR_JOINT_RUN, disturbance_anchor=SIMULATOR_DISTURBANCE_RUN,
                        same_first_stage=True, shared_second_innovation_budget=True,
                        second_stage_factors=["carry_accepted_measurement", "learn_residual_disturbance"],
                        oracle_input="same_packet_received_minus_noiseless_source_simulation")
    if rt["run_id"] == STAGE_MEASUREMENT_TERMS_RUN:
        evidence.update(stage=2, same_first_stage=True, same_stage_two_prior=True, same_normal_operator=True,
                        second_stage_edit_doses={name: list(doses) for name, doses in measurement_terms.DOSES.items()},
                        first_stage_anchor=plan.parent, simulator_reads=0, clean_reference_inputs=0)
    if rt["run_id"] == CLEAN_OPERATOR_COMPONENTS_RUN:
        evidence.update(physical_inverse_ridge=.05, cg_steps=12, simulator_reads=0,
                        component_scope="physical_solve", preserved_scalar_normalizer=True,
                        reference_run=PHYSICAL_INVERSE_INPUTS_RUN)
    if rt["run_id"] == PHYSICAL_INVERSE_INPUTS_RUN:
        evidence.update(physical_inverse_ridge=.05, cg_steps=12, exact_noise_stage=1,
                        second_stage_measurement="carried",
                        exact_action_scope="physical_solve_after_estimated_disturbance_and_dose",
                        oracle_input="same_packet_source_simulation", fit_row="ridge005")
    if rt["run_id"] == SIMULATOR_PHYSICAL_NOISE_RUN:
        evidence.update(term_anchor=SIMULATOR_JOINT_RUN, exact_physical_anchor=SIMULATOR_CARRY_RECOVERY_RUN,
                        fixed_applied_action=True, no_learned_terms_in_factorial=True,
                        observation_and_noise_power={
                            mode: list(condition) for mode, condition in simulator_physical_noise_factorial.CONDITIONS.items()
                        }, oracle_input="same_packet_received_minus_noiseless_source_simulation")
    return evidence


def frozen(rt, root, side):
    folder = root / side
    proof = read(folder / "prediction.json")
    if any(proof.get(key) != value for key, value in expected(rt).items()):
        raise ValueError("Incomplete frozen source residual-oracle metadata")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
        if rt["run_id"] == PRECISION_DIRECTION_RUN:
            mask = saved["known_dose_mask"]
            if mask.shape != (len(exact.VIEWS), len(PRECISION_DIRECTIONS), exact.COUNT) or mask.dtype != np.bool_:
                raise ValueError("Incomplete both-stage dose mask")
    if decisions.shape != (len(proof["cases"]), len(proof["modes"]), proof["count"]):
        raise ValueError("Incomplete frozen residual-oracle decisions")
    return ids, rx, day, decisions


def matched_precision_dose(a, b, mask_a, mask_b, rx, cells, rng, draw_count):
    valid = mask_a & mask_b
    valid_cells = [cell[valid[cell]] for cell in cells]
    result = dict(n=int(valid.sum()), rx_n={str(rx[cell[0]]): len(x)
                                           for cell, x in zip(cells, valid_cells, strict=True)})
    if result["n"]:
        draws = np.concatenate([rng.choice(cell, (draw_count, len(cell))) for cell in valid_cells if len(cell)], axis=1)
        paired = a.astype(np.int8) - b.astype(np.int8)
        result.update(shared.count_delta(a[valid], b[valid]),
                      ci95_pp=np.quantile(paired[draws].mean(-1) * 100., [.025, .975]).tolist())
    return result


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, parent_rt, parent, cfg = spec(runtime)
    plan = diagnostic(rt["run_id"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Source truth requires both frozen prediction panels")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    for side, (ids, rx, day, decisions) in matrices.items():
        dose_masks = None
        if rt["run_id"] == PRECISION_DIRECTION_RUN:
            with np.load(root / side / "predictions.npz", allow_pickle=False) as saved:
                dose_masks = saved["known_dose_mask"]
        prior = source_panel(rt["run_id"], parent_rt, project, parent, cfg, side)
        subset = diagnostic_subset(rt, prior[1])
        if any(not np.array_equal(a, b[subset]) for a, b in zip((ids, rx, day), prior[:3], strict=True)):
            raise ValueError("Frozen diagnostic physical IDs differ from the registered balanced panel")
        truth = source_truth(project, side, ids, rx)
        screen = cfg["source_screen"]
        rng = np.random.default_rng(screen["bootstrap_seed"])
        cells = [np.flatnonzero(rx == label) for label in np.unique(rx)]
        draws = np.concatenate([rng.choice(cell, (screen["draws"], len(cell))) for cell in cells], axis=1)
        results = {}
        for j, scene in enumerate(diagnostic_cases(rt["run_id"])):
            hits = dict(zip(plan.modes, decisions[j] == truth, strict=True))
            references = {key: prior[-1][j, i, subset] == truth
                          for i, key in enumerate(protocol.original.CONTROLS[:-1])}
            strongest = max(references, key=lambda key: references[key].sum())
            hits["strongest"] = references[strongest]
            if rt["run_id"] in (*SIMULATOR_FIT_RUNS, STAGE_DOSE_RUN, DELIVERED_STEP_RUN, STAGE_MEASUREMENT_TERMS_RUN,
                                POST_CORRECTION_ORACLE_RUN, STAGE_ACTION_RUN, LATE_COMPONENTS_RUN,
                                *FROZEN_FIT_ONLY_RUNS, *SIMULATOR_FROZEN_RUNS):
                hits.update(primary_control=references["full"], other_control=references["other"])
            contrasts = {}
            for first, second in plan.contrasts:
                a, b = hits[first], hits[second]
                paired = a.astype(np.int8) - b.astype(np.int8)
                contrasts[f"{first}_vs_{second}"] = dict(**shared.count_delta(a, b),
                    ci95_pp=np.quantile(paired[draws].mean(axis=-1) * 100, [.025, .975]).tolist())
            results[scene] = dict(strongest=strongest, counts={key: int(value.sum()) for key, value in hits.items()},
                contrasts=contrasts, rx={str(rx[cell[0]]): {key: int(value[cell].sum()) for key, value in hits.items()}
                                        for cell in cells})
            if rt["run_id"] == STAGE_ACTION_RUN:
                effects = {}
                for title, (base, first, second, both) in stage_action_probe.CELL_NAMES.items():
                    value = hits[both].astype(np.int8) - hits[first] - hits[second] + hits[base]
                    effects[title] = dict(net=int(value.sum()), delta_pp=float(value.mean() * 100),
                                          ci95_pp=np.quantile(value[draws].mean(-1) * 100, [.025, .975]).tolist())
                results[scene]["stage_action_interactions"] = effects
            if rt["run_id"] == STAGE_FATES_RUN:
                results[scene]["packet_fates"] = stage_fates.packet_fates(hits, hits["strongest"], np.ones(len(rx), bool))
                results[scene]["fates_by_group"] = {
                    kind: {str(label): stage_fates.packet_fates(hits, hits["strongest"], labels == label)
                           for label in np.unique(labels)}
                    for kind, labels in (("rx", rx), ("tx", truth), ("day", day))
                }
                results[scene]["term_interactions"] = {}
                for prefix, joint, origin in (("first", "first_solved", "coarse"),
                                               ("second", "learned", "first_solved")):
                    interaction = (hits[joint].astype(np.int8) - hits[f"{prefix}_prior_only"]
                                   - hits[f"{prefix}_observation_only"] + hits[origin])
                    results[scene]["term_interactions"][prefix] = dict(
                        net=int(interaction.sum()),
                        ci95_pp=np.quantile(interaction[draws].mean(axis=-1) * 100, [.025, .975]).tolist())
            if rt["run_id"] == STAGE_DOSE_RUN:
                effect = stage_dose.interaction(hits)
                results[scene]["fixed_stage_interaction"] = dict(
                    net=int(effect.sum()), ci95_pp=np.quantile(effect[draws].mean(axis=1) * 100, [.025, .975]).tolist())
            if rt["run_id"] == SIMULATOR_TERMS_RUN:
                interactions = {}
                for stage in ("first", "final"):
                    paired = simulator_joint_terms.interaction(hits, stage)
                    interactions[stage] = dict(net=int(paired.sum()),
                        ci95_pp=np.quantile(paired[draws].mean(axis=1) * 100, [.025, .975]).tolist())
                results[scene]["term_interactions"] = interactions
            if rt["run_id"] in (*SIMULATOR_FIT_RUNS, STAGE_DOSE_RUN, DELIVERED_STEP_RUN, STAGE_MEASUREMENT_TERMS_RUN,
                                POST_CORRECTION_ORACLE_RUN, STAGE_ACTION_RUN, LATE_COMPONENTS_RUN,
                                *FROZEN_FIT_ONLY_RUNS, *SIMULATOR_FROZEN_RUNS):
                common_wrong = ~(references["full"] | references["other"])
                groups = {}
                for kind, labels in (("rx", rx), ("tx", truth), ("day", day)):
                    groups[kind] = {}
                    for label in np.unique(labels):
                        mask = labels == label
                        strongest_group = max(references, key=lambda key: int(references[key][mask].sum()))
                        groups[kind][str(label)] = dict(
                            n=int(mask.sum()), control=strongest_group,
                            modes={key: shared.count_delta(value[mask], references[strongest_group][mask])
                                   for key, value in hits.items()},
                        )
                results[scene].update(groups=groups, common_wrong_n=int(common_wrong.sum()),
                                      common_wrong_repaired={key: int((value & common_wrong).sum())
                                                             for key, value in hits.items()})
            if dose_masks is not None:
                dose_by_mode = dict(zip(PRECISION_DIRECTIONS, dose_masks[j], strict=True))
                matched = {}
                for level in ("low", "high"):
                    first, second = f"exact_{level}", f"estimated_{level}"
                    matched[f"{first}_vs_{second}"] = matched_precision_dose(
                        hits[first], hits[second], dose_by_mode[first], dose_by_mode[second],
                        rx, cells, rng, screen["draws"])
                results[scene]["matched_dose_contrasts"] = matched
            if rt["run_id"] in (FACTORIAL_RUN, RECEIVER_DOSE_RUN, PRIOR_ACTION_RUN, ACTION_GAUGE_RUN,
                                STAGE_BALANCE_RUN, EARLY_REFERENCE_RUN, STAGE_MEASUREMENT_TERMS_RUN,
                                SIMULATOR_PHYSICAL_NOISE_RUN, PHYSICAL_INVERSE_INPUTS_RUN, *SIMULATOR_CARRY_RUNS):
                if rt["run_id"] in (FACTORIAL_RUN, PHYSICAL_INVERSE_INPUTS_RUN):
                    values = factorial_interaction(hits)
                elif rt["run_id"] == STAGE_MEASUREMENT_TERMS_RUN:
                    values = measurement_terms.interaction(hits)
                elif rt["run_id"] in SIMULATOR_CARRY_RUNS:
                    values = simulator_measurement_carry.interaction(hits)
                elif rt["run_id"] == SIMULATOR_PHYSICAL_NOISE_RUN:
                    values = simulator_physical_noise_factorial.interaction(hits)
                elif rt["run_id"] == RECEIVER_DOSE_RUN:
                    values = hits["half_both"].astype(np.int8) - hits["half_gain"] - hits["half_solve"] + hits["learned"]
                elif rt["run_id"] == PRIOR_ACTION_RUN:
                    values = hits["partial_both"].astype(np.int8) - hits["partial_prior"] - hits["exact_action"] + hits["off"]
                elif rt["run_id"] == ACTION_GAUGE_RUN:
                    values = hits["aligned_both"].astype(np.int8) - hits["aligned_action"] - hits["exact_noise"] + hits["off"]
                elif rt["run_id"] == EARLY_REFERENCE_RUN:
                    values = hits["early_equal"].astype(np.int8) - hits["coarse"] - hits["late_equal"] + hits["first_solved"]
                else:
                    values = hits["half_both"].astype(np.int8) - hits["half_first"] - hits["half_second_prior"] + hits["learned"]
                results[scene]["interaction"] = dict(net=int(values.sum()), delta_pp=float(values.mean() * 100),
                    ci95_pp=np.quantile(values[draws].mean(axis=-1) * 100, [.025, .975]).tolist(),
                    rx={str(rx[cell[0]]): {"n": len(cell), "net": int(values[cell].sum())} for cell in cells})
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              physical_packets=len(ids), results=results))


def fit_inverse(runtime, side):
    from .simulator_inversion_source import fit_registered, identity_evidence
    from .simulator_inversion import InverseGain, band_masks

    rt, project, root, _, parent, cfg = spec(runtime)
    if rt["run_id"] == SIMULATOR_JOINT_RUN:
        from .simulator_joint_source import train_registered

        release_code = (Path(rt["release_root"]) / "code").resolve()
        sys.path.insert(0, str(release_code))
        from leo_practical import channel

        if Path(channel.__file__).resolve().parents[1] != release_code:
            raise ValueError("Source fitting requires the committed simulator")
        shared.prior.base.numerical_policy()
        with torch.no_grad():
            source, ids, _ = shared.source_access(rt, project, side)
            packet = shared.source_iq_tensor(protocol.original.packets(source, ids[:2], side), "cuda")
            model = load_observation_restorer(parent / side / "calibrated" / "model.pt", "cuda").eval()
            reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
            if not bool(reader(model(packet)).isfinite().all()):
                raise FloatingPointError("Invalid frozen no-query smoke")
        print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
        del model, reader
        train_registered(rt, project, root, side, cfg)
        return
    if rt["run_id"] != INVERSE_GAIN_RUN:
        raise ValueError("Inverse-gain training is limited to the registered simulator input experiment")
    shared.prior.base.numerical_policy()
    with torch.no_grad():
        source, ids, _ = shared.source_access(rt, project, side)
        packet = shared.source_iq_tensor(protocol.original.packets(source, ids[:2], side), "cuda")
        frozen_model = load_observation_restorer(parent / side / "calibrated" / "model.pt", "cuda").eval()
        reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
        baseline = reader(frozen_model(packet))
        masks = replay.tensor(band_masks(packet.shape[-1]), packet.device).unsqueeze(0)
        restored = InverseGain("conditional").cuda().eval()(*identity_evidence(packet, masks))
        if (restored.shape != packet.shape or not bool(restored.isfinite().all())
                or not bool(baseline.isfinite().all()) or not bool(reader(restored).isfinite().all())):
            raise FloatingPointError("Simulator-inverse native no-query smoke failed")
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
    del frozen_model, reader
    torch.cuda.empty_cache()
    fit_registered(rt, side, project, root, cfg)


def dispatch(runtime):
    rt, _, root, *_ = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("The two source panels require distinct registered GPUs")
    root.mkdir()
    for side in shared.WIDTH:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))

    def prepare_predict(side, gpu):
        if rt["run_id"] in SIMULATOR_FIT_RUNS:
            replay.child(runtime, root, "fit_inverse", side, gpu, module=MODULE)
        replay.child(runtime, root, "predict", side, gpu, module=MODULE)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(prepare_predict, side, gpu) for side, gpu in rt["gpus"].items()]
            for job in jobs:
                job.result()
        for side in shared.WIDTH:
            frozen(rt, root, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        replay.child(runtime, root, "score", module=MODULE)
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    run_id = ctx.get("run_id", RUN)
    diagnostic(run_id)
    rt.update(run_id=run_id, code_commit=release_commit(repo), runner=MODULE,
              run_root=str(project / "runs" / run_id), release_root=str(project / "releases" / f"{run_id}-release"))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "fit_inverse", "predict", "score", "publish"):
        command = sub.add_parser(action)
        if action == "publish":
            for option in ("repo", "output", "context", "ssh-config"):
                command.add_argument("--" + option, type=Path, required=True)
        else:
            command.add_argument("runtime", type=Path)
            if action in ("fit_inverse", "predict"):
                command.add_argument("side", choices=tuple(shared.WIDTH))
    options = vars(parser.parse_args())
    action = options.pop("action")
    dict(dispatch=dispatch, fit_inverse=fit_inverse, predict=predict, score=score, publish=publish)[action](**options)
