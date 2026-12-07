
"""Fit and score matched source-only native IQ restoration variants."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from . import observation_gain_source as original
from .observation_gain import ObservationGainRestorer, equal_edit, load_observation_restorer, relative_band_log_variance, rms
from .observation_gain_train import TEACHER_CONFIDENCE, applied_measurement_correction, fit, fit_pairs


RUN = "20261205-phase1-clean-trajectory-lora-wisig-s2026120541-r05"
NOISE_RUN = "20261206-phase1-clean-noise-lora-wisig-s2026120541-r07"
DIRECTION_RUN = "20261206-phase1-noise-direction-lora-wisig-s2026120541-r09"
SOLVE_RUN = "20261206-phase1-solve-strength-lora-wisig-s2026120541-r11"
PHASE_RUN = "20261206-phase1-phase-frequency-lora-wisig-s2026120541-r14"
CONTEXT_RUN = "20261206-phase1-phase-context-lora-wisig-s2026120541-r16"
COORDINATE_RUN = "20261206-phase1-raw-coordinate-lora-wisig-s2026120541-r18"
FIR_RUN = "20261206-phase1-fir-range-lora-wisig-s2026120541-r20"
TIMING_RUN = "20261206-phase1-timing-balance-lora-wisig-s2026120541-r22"
BOUNDARY_RUN = "20261206-phase1-boundary-augmentation-lora-wisig-s2026120541-r24"
CONTINUOUS_RUN = "20261206-phase1-continuous-timing-lora-wisig-s2026120541-r26"
SPECTRAL_RUN = "20261206-phase1-spectral-timing-lora-wisig-s2026120541-r28"
FRAME_RUN = "20261206-phase1-output-frame-lora-wisig-s2026120541-r30"
CLEAN_FRAME_RUN = "20261206-phase1-output-clean-lora-wisig-s2026120541-r31"
FRAME_DIRECTION_RUN = "20261206-phase1-frame-direction-lora-wisig-s2026120541-r33"
NOISE_CONTEXT_RUN = "20261206-phase1-noise-context-lora-wisig-s2026120541-r36"
RELATIVE_NOISE_RUN = "20261206-phase1-relative-noise-lora-wisig-s2026120541-r37"
REPEAT_DIRECTION_RUN = "20261206-phase1-repeat-direction-lora-wisig-s2026120541-r40"
SPECTRAL_REPEAT_RUN = "20261206-phase1-spectral-repeat-lora-wisig-s2026120541-r42"
GLOBAL_PHASE_RUN = "20261206-phase1-global-phase-lora-wisig-s2026120541-r46"
PHASE_SUPERVISION_RUN = "20261206-phase1-phase-supervision-lora-wisig-s2026120541-r48"
STFT_DIRECTION_RUN = "20261206-phase1-local-spectral-noise-lora-wisig-s2026120541-r51"
ACTION_FIDELITY_RUN = "20261206-phase1-action-fidelity-lora-wisig-s2026120541-r58"
LARGE_SOURCE_RUN = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
LARGE_SCHEDULE_RUN = "20261206-phase1-expanded-schedule-lora-wisig-s2026120541-r61"
SPECTRAL_CAPACITY_RUN = "20261206-phase1-spectral-capacity-lora-wisig-s2026120541-r65"
TIMING_SCALE_RUN = "20261206-phase1-balanced-timing-lora-wisig-s2026120541-r67"
TIMING_GRADIENT_RUN = "20261206-phase1-timing-gradient-lora-wisig-s2026120541-r70"
HARD_TIMING_RUN = "20261206-phase1-hard-timing-lora-wisig-s2026120541-r75"
WEIGHTED_TIMING_RUN = "20261206-phase1-hard-timing-weighted-lora-wisig-s2026120541-r78"
PRETRAIN_TIMING_RUN = "20261206-phase1-timing-pretrain-lora-wisig-s2026120541-r79"
OVERLAP_NOISE_RUN = "20261206-phase1-overlap-noise-lora-wisig-s2026120541-r83"
OUTSIDE_NOISE_RUN = "20261206-phase1-outside-noise-lora-wisig-s2026120541-r85"
TEMPORAL_STRUCTURE_RUN = "20261206-phase1-temporal-structure-lora-wisig-s2026120541-r90"
LOCAL_STRUCTURE_RUN = "20261206-phase1-local-waveform-lora-wisig-s2026120541-r92"
NORMAL_EQUATION_RUN = "20261206-phase1-normal-equation-noise-lora-wisig-s2026120541-r95"
TEACHER_RUN = "20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98"
ACTION_SUPPORT_RUN = "20261206-phase1-shared-action-support-lora-wisig-s2026120541-r103"
GAIN_NORMALIZATION_RUN = "20261206-phase1-shared-gain-normalization-lora-wisig-s2026120541-r104"
OPERATOR_PROBE_RUN = "20261206-phase1-shared-operator-probes-lora-wisig-s2026120541-r105"
PROJECTED_DIRECTION_RUN = "20261206-phase1-shared-projected-direction-lora-wisig-s2026120541-r107"
CONDITIONAL_DOSE_RUN = "20261206-phase1-shared-conditional-dose-lora-wisig-s2026120541-r108"
SOLVER_PROBE_RUN = "20261206-phase1-shared-solver-probe-lora-wisig-s2026120541-r111"
SOURCE_SIGNAL_SOLVE_RUN = "20261206-phase1-shared-source-signal-solve-lora-wisig-s2026120541-r114"
SPECTRAL_RELIABILITY_RUN = "20261206-phase1-shared-spectral-reliability-lora-wisig-s2026120541-r115"
INNOVATION_GAIN_RUN = "20261206-phase1-shared-innovation-gain-lora-wisig-s2026120541-r116"
PROXIMAL_GAIN_RUN = "20261206-phase1-shared-proximal-gain-lora-wisig-s2026120541-r117"
GAIN_RESIDUAL_RUN = "20261206-phase1-shared-gain-residual-lora-wisig-s2026120541-r118"
SOLVE_GRAM_RUN = "20261206-phase1-shared-solver-gram-lora-wisig-s2026120541-r120"
ADAPTIVE_SOLVE_RUN = "20261206-phase1-shared-adaptive-solve-lora-wisig-s2026120541-r122"
TF_GAIN_RUN = "20261206-phase1-shared-tf-direction-lora-wisig-s2026120541-r123"
DELIVERED_GAIN_RUN = "20261206-phase1-shared-solve-disturbance-lora-wisig-s2026120541-r125"
CONTEXT_SIGNAL_RUN = "20261207-phase1-shared-context-disturbance-lora-wisig-s2026120541-r127"
CONTEXT_SCALE_RUN = "20261207-phase1-shared-context-scale-lora-wisig-s2026120541-r128"
RELAXATION_RUN = "20261207-phase1-shared-solver-relaxation-lora-wisig-s2026120541-r130"
RECEIVER_CONTEXT_RUN = "20261207-phase1-shared-receiver-context-lora-wisig-s2026120541-r132"
PRECISION_GAIN_RUN = "20261207-phase1-shared-precision-gain-lora-wisig-s2026120541-r134"
CANONICAL_PRIOR_RUN = "20261207-phase1-shared-canonical-prior-lora-wisig-s2026120541-r138"
BOUNDED_ACTIVATION_RUN = "20261207-phase1-shared-bounded-activation-lora-wisig-s2026120541-r142"
JOINT_UPDATE_RUN = "20261207-phase1-shared-joint-update-lora-wisig-s2026120541-r145"
NATIVE_COORDINATE_RUN = "20261207-phase1-shared-native-coordinate-lora-wisig-s2026120541-r151"
PAIRED_INNOVATION_RUN = "20261207-phase1-shared-paired-innovation-lora-wisig-s2026120541-r153"
DELIVERED_TRAJECTORY_RUN = "20261207-phase1-shared-delivered-trajectory-lora-wisig-s2026120541-r155"
JOINT_DOSE_RUN = "20261207-phase1-shared-joint-dose-lora-wisig-s2026120541-r157"
FIRST_LOCAL_RUN = "20261207-phase1-shared-first-local-spectrum-lora-wisig-s2026120541-r161"
SIGNAL_GUARD_RUN = "20261207-phase1-shared-observation-signal-guard-lora-wisig-s2026120541-r163"
SIGNAL_GUARD_RECOVERY_RUN = "20261207-phase1-shared-observation-signal-guard-recovery-lora-wisig-s2026120541-r164"
SIGNAL_GUARD_RUNS = (SIGNAL_GUARD_RUN, SIGNAL_GUARD_RECOVERY_RUN)
STAGE_MEASUREMENT_RUN = "20261207-phase1-shared-carried-measurement-lora-wisig-s2026120541-r166"
FIRST_MEASUREMENT_RUN = "20261207-phase1-shared-first-measurement-supervision-lora-wisig-s2026120541-r170"
R168_STUDENT_RUN = "20261207-phase1-r168-trainable-lora-wisig-s2026120541-r172"
POST_CORRECTION_PRECISION_RUN = "20261207-phase1-shared-post-correction-precision-lora-wisig-s2026120541-r175"
CLEAN_ACTION_DISTURBANCE_RUN = "20261207-phase1-shared-clean-action-disturbance-lora-wisig-s2026120541-r178"
CARRIED_NOISELESS_RUN = "20261207-phase1-r168-carried-noiseless-lora-wisig-s2026120541-r180"
PHASE_ALIGNED_INVERSE_RUN = "20261207-phase1-r168-phase-aligned-lora-wisig-s2026120541-r181"
REFINED_RECEIVER_RUN = "20261207-phase1-r168-refined-receiver-lora-wisig-s2026120541-r182"
MULTIPEAK_REPEAT_RUN = "20261207-phase1-r168-multipeak-repeat-lora-wisig-s2026120541-r184"
LATE_INVERSE_SUPERVISION_RUN = "20261207-phase1-r168-late-inverse-lora-wisig-s2026120541-r185"
CARRIED_RECEIVER_RUN = "20261207-phase1-r168-carried-receiver-lora-wisig-s2026120541-r186"
SPECTRAL_FLOOR_RUN = "20261207-phase1-r168-spectral-floor-lora-wisig-s2026120541-r187"
FACTORIZED_ACTION_RUN = "20261207-phase1-r168-factorized-action-lora-wisig-s2026120541-r189"
PHYSICAL_INVERSE_RUNS = (R168_STUDENT_RUN, POST_CORRECTION_PRECISION_RUN, CLEAN_ACTION_DISTURBANCE_RUN,
                         CARRIED_NOISELESS_RUN, PHASE_ALIGNED_INVERSE_RUN, REFINED_RECEIVER_RUN,
                         MULTIPEAK_REPEAT_RUN, LATE_INVERSE_SUPERVISION_RUN, CARRIED_RECEIVER_RUN,
                         SPECTRAL_FLOOR_RUN, FACTORIZED_ACTION_RUN)
STAGE_MEASUREMENT_RUNS = (STAGE_MEASUREMENT_RUN, FIRST_MEASUREMENT_RUN, *PHYSICAL_INVERSE_RUNS)
JOINT_DOSE_RUNS = (JOINT_DOSE_RUN, FIRST_LOCAL_RUN, *STAGE_MEASUREMENT_RUNS, *SIGNAL_GUARD_RUNS)
REAL_GAIN_JOINT_RUNS = (PAIRED_INNOVATION_RUN, DELIVERED_TRAJECTORY_RUN, *JOINT_DOSE_RUNS)
SOLVE_GAIN_FAMILY = (PROXIMAL_GAIN_RUN, GAIN_RESIDUAL_RUN, SOLVE_GRAM_RUN, ADAPTIVE_SOLVE_RUN, TF_GAIN_RUN,
                     DELIVERED_GAIN_RUN, CONTEXT_SIGNAL_RUN, CONTEXT_SCALE_RUN, RELAXATION_RUN, RECEIVER_CONTEXT_RUN,
                     PRECISION_GAIN_RUN, CANONICAL_PRIOR_RUN, BOUNDED_ACTIVATION_RUN, JOINT_UPDATE_RUN,
                     NATIVE_COORDINATE_RUN, *REAL_GAIN_JOINT_RUNS)
PROBE_FAMILY = (OPERATOR_PROBE_RUN, PROJECTED_DIRECTION_RUN, CONDITIONAL_DOSE_RUN, SOLVER_PROBE_RUN,
                SOURCE_SIGNAL_SOLVE_RUN, SPECTRAL_RELIABILITY_RUN, INNOVATION_GAIN_RUN, *SOLVE_GAIN_FAMILY)
ACTION_FAMILY = (ACTION_SUPPORT_RUN, GAIN_NORMALIZATION_RUN, *PROBE_FAMILY)
FIT_REF = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r03"
READOUT_REF = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r04"
MODULE = "experiments.pamf_lora_main.observation_gain_clean_source"
TRIALS = {
    RUN: {"clean16": {"clean_trajectory": 16.}, "clean48": {"clean_trajectory": 48.}},
    NOISE_RUN: {"noise16": {"clean_trajectory": 48., "clean_noise": 16.},
                "noise64": {"clean_trajectory": 48., "clean_noise": 64.}},
}
TRIALS[DIRECTION_RUN] = {
    "direction01": {"clean_trajectory": 48., "clean_noise": 64., "noise_direction": .1},
    "direction05": {"clean_trajectory": 48., "clean_noise": 64., "noise_direction": .5},
}
TRIALS[SOLVE_RUN] = {
    "solve15": {"clean_trajectory": 48., "clean_noise": 64., "solve_strength": 1.5},
    "solve30": {"clean_trajectory": 48., "clean_noise": 64., "solve_strength": 3.},
}
TRIALS[PHASE_RUN] = {
    "phase0": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.},
    "phase05": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8., "phase_frequency": .5},
}
TRIALS[CONTEXT_RUN] = {
    "context05": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_context": "long", "phase_frequency": .5},
    "context40": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_context": "long", "phase_frequency": 4.},
}
TRIALS[COORDINATE_RUN] = {
    "rawshort": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                 "raw_coordinate": True, "phase_frequency": .5},
    "rawlong": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_context": "long", "raw_coordinate": True, "phase_frequency": .5},
}
TRIALS[FIR_RUN] = {
    "fir36": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .36},
    "fir72": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .72},
}
TRIALS[TIMING_RUN] = {
    "timing3": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_frequency": .5, "tap_limit": .36, "timing_positive_weight": 3.},
    "timing5": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_frequency": .5, "tap_limit": .36, "timing_positive_weight": 5.},
}
TRIALS[BOUNDARY_RUN] = {
    "zero50": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
               "phase_frequency": .5, "tap_limit": .36, "zero_fraction": .5},
    "zero100": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_frequency": .5, "tap_limit": .36, "zero_fraction": 1.},
}
TRIALS[CONTINUOUS_RUN] = {
    "soft1": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .36, "continuous_timing": True},
    "soft3": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .36, "continuous_timing": True,
              "timing_positive_weight": 3.},
}
TRIALS[SPECTRAL_RUN] = {
    "spec1": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True},
    "spec3": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
              "timing_positive_weight": 3.},
}
TRIALS[FRAME_RUN] = {
    "frame4": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
               "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
               "observation_frame": True, "clean_identity": 4.},
    "frame16": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                "observation_frame": True, "clean_identity": 16.},
}
TRIALS[CLEAN_FRAME_RUN] = {
    "frame64": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                "observation_frame": True, "clean_identity": 64.},
    "frame256": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                 "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                 "observation_frame": True, "clean_identity": 256.},
}
TRIALS[FRAME_DIRECTION_RUN] = {
    "dir05": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
              "observation_frame": True, "clean_identity": 256., "noise_direction": .5},
    "dir20": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
              "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
              "observation_frame": True, "clean_identity": 256., "noise_direction": 2.},
}
TRIALS[NOISE_CONTEXT_RUN] = {
    "context32": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "stage_context_dilation": 32},
    "context64": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "stage_context_dilation": 64},
}
TRIALS[RELATIVE_NOISE_RUN] = {
    "rel025": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
               "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
               "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
               "noise_relative": .25},
    "rel100": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
               "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
               "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
               "noise_relative": 1.},
}
TRIALS[REPEAT_DIRECTION_RUN] = {
    "repeat35": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                 "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                 "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                 "noise_relative": .25, "repeat_direction_limit": .35},
    "repeat100": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "noise_relative": .25, "repeat_direction_limit": 1.},
}
TRIALS[SPECTRAL_REPEAT_RUN] = {
    "spectral1": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "noise_relative": .25, "repeat_spectral_limit": 1.},
    "spectral4": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "noise_relative": .25, "repeat_spectral_limit": 4.},
}
TRIALS[GLOBAL_PHASE_RUN] = {
    "global_aligned": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                       "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                       "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                       "noise_relative": .25, "global_phase": True},
    "global_raw": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                   "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                   "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                   "noise_relative": .25, "global_phase": True, "raw_coordinate": True},
}
TRIALS[PHASE_SUPERVISION_RUN] = {
    "phase05": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                "noise_relative": .25, "global_phase": True, "raw_coordinate": True,
                "global_phase_supervision": .5},
    "phase20": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                "noise_relative": .25, "global_phase": True, "raw_coordinate": True,
                "global_phase_supervision": 2.},
}
TRIALS[STFT_DIRECTION_RUN] = {
    "stft16_64": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "noise_relative": .25, "stage_stft_windows": (16, 64)},
    "stft32_128": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                   "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                   "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                   "noise_relative": .25, "stage_stft_windows": (32, 128)},
}
TRIALS[ACTION_FIDELITY_RUN] = {
    "action09": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                 "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                 "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                 "noise_relative": .25, "stage_stft_windows": (32, 128), "action_fidelity": .9},
    "action30": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                 "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                 "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                 "noise_relative": .25, "stage_stft_windows": (32, 128), "action_fidelity": 3.},
}
TRIALS[LARGE_SOURCE_RUN] = {
    "pool_base": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "noise_relative": .25, "stage_stft_windows": (32, 128), "action_fidelity": .3},
    "pool_action09": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                      "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                      "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                      "noise_relative": .25, "stage_stft_windows": (32, 128), "action_fidelity": .9},
}
TRIALS[LARGE_SCHEDULE_RUN] = {
    "steps1280": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "noise_relative": .25, "stage_stft_windows": (32, 128), "action_fidelity": .3,
                  "steps": 1280},
    "steps2560": {"clean_trajectory": 48., "clean_noise": 64., "phase_cycles": 8.,
                  "phase_frequency": .5, "tap_limit": .36, "spectral_timing": True,
                  "observation_frame": True, "clean_identity": 256., "noise_direction": .5,
                  "noise_relative": .25, "stage_stft_windows": (32, 128), "action_fidelity": .3,
                  "steps": 2560},
}
TRIALS[SPECTRAL_CAPACITY_RUN] = {
    "spectral20": {**TRIALS[LARGE_SCHEDULE_RUN]["steps1280"], "spectral_width": 20},
    "spectral28": {**TRIALS[LARGE_SCHEDULE_RUN]["steps1280"], "spectral_width": 28},
}
TRIALS[TIMING_SCALE_RUN] = {
    "timing2": {**TRIALS[LARGE_SCHEDULE_RUN]["steps1280"], "timing": 2.},
    "timing4": {**TRIALS[LARGE_SCHEDULE_RUN]["steps1280"], "timing": 4.},
}
TRIALS[TIMING_GRADIENT_RUN] = {
    "timing_only": {**TRIALS[TIMING_SCALE_RUN]["timing4"], "timing_gradient_rule": "timing_only"},
    "project_conflict": {**TRIALS[TIMING_SCALE_RUN]["timing4"], "timing_gradient_rule": "project_conflict"},
}
TRIALS[HARD_TIMING_RUN] = {
    "hard05": {**TRIALS[TIMING_GRADIENT_RUN]["project_conflict"], "timing_hard_threshold": .5,
               "stream_source": True},
    "hard075": {**TRIALS[TIMING_GRADIENT_RUN]["project_conflict"], "timing_hard_threshold": .75,
                "stream_source": True},
}
TRIALS[WEIGHTED_TIMING_RUN] = {
    "positive2": {**TRIALS[HARD_TIMING_RUN]["hard05"], "timing_positive_weight": 2.},
    "positive4": {**TRIALS[HARD_TIMING_RUN]["hard05"], "timing_positive_weight": 4.},
}
TRIALS[PRETRAIN_TIMING_RUN] = {
    "pretrain_joint": {**TRIALS[HARD_TIMING_RUN]["hard05"], "timing_pretrain_steps": 300},
    "pretrain_frozen": {**TRIALS[HARD_TIMING_RUN]["hard05"], "timing_pretrain_steps": 300,
                        "timing_gradient_rule": "frozen"},
}
TRIALS[OVERLAP_NOISE_RUN] = {
    "overlap025": {**TRIALS[HARD_TIMING_RUN]["hard05"], "noise_overlap": .25},
    "overlap100": {**TRIALS[HARD_TIMING_RUN]["hard05"], "noise_overlap": 1.},
}
TRIALS[OUTSIDE_NOISE_RUN] = {
    "outside025": {**TRIALS[OVERLAP_NOISE_RUN]["overlap100"], "noise_outside": .25},
    "outside100": {**TRIALS[OVERLAP_NOISE_RUN]["overlap100"], "noise_outside": 1.},
}
TRIALS[TEMPORAL_STRUCTURE_RUN] = {
    "temporal025": {**TRIALS[OVERLAP_NOISE_RUN]["overlap100"], "temporal_bilinear": .25},
    "temporal100": {**TRIALS[OVERLAP_NOISE_RUN]["overlap100"], "temporal_bilinear": 1.},
}
TRIALS[LOCAL_STRUCTURE_RUN] = {
    "local025": {**TRIALS[OVERLAP_NOISE_RUN]["overlap100"], "local_waveform": .25},
    "local100": {**TRIALS[OVERLAP_NOISE_RUN]["overlap100"], "local_waveform": 1.},
}
TRIALS[NORMAL_EQUATION_RUN] = {
    "adjoint025": {**TRIALS[LOCAL_STRUCTURE_RUN]["local025"], "normal_equation_noise": .25},
    "adjoint100": {**TRIALS[LOCAL_STRUCTURE_RUN]["local025"], "normal_equation_noise": 1.},
}
TRIALS[TEACHER_RUN] = {
    "teacher025": {**TRIALS[LOCAL_STRUCTURE_RUN]["local025"], "clean_teacher": .25},
    "teacher100": {**TRIALS[LOCAL_STRUCTURE_RUN]["local025"], "clean_teacher": 1.},
}
TRIALS[ACTION_SUPPORT_RUN] = {
    "gain_delay": {**TRIALS[LOCAL_STRUCTURE_RUN]["local025"], "action_half_width": 16,
                   "action_gain_limit": 4., "action_fidelity": .9, "clean_action": 1.},
}
TRIALS[ACTION_SUPPORT_RUN]["bounded_noise"] = {
    **TRIALS[ACTION_SUPPORT_RUN]["gain_delay"], "bound_noise_by_innovation": True,
}
TRIALS[GAIN_NORMALIZATION_RUN] = {
    "normalized_gain": {**TRIALS[ACTION_SUPPORT_RUN]["gain_delay"], "normalize_receive_response": True},
}
TRIALS[GAIN_NORMALIZATION_RUN]["supervised_gain"] = {
    **TRIALS[GAIN_NORMALIZATION_RUN]["normalized_gain"], "receive_amplitude": 1.,
}
TRIALS[OPERATOR_PROBE_RUN] = {
    "forward_probe": {**TRIALS[GAIN_NORMALIZATION_RUN]["normalized_gain"], "operator_probe_forward": .75},
    "forward_adjoint": {**TRIALS[GAIN_NORMALIZATION_RUN]["normalized_gain"], "operator_probe_forward": .375,
                        "operator_probe_adjoint": .375},
}
TRIALS[PROJECTED_DIRECTION_RUN] = {
    "projected_direction": {**TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"], "noise_direction": 0.,
                            "projected_noise_direction": .5},
    "mixed_direction": {**TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"], "noise_direction": .25,
                        "projected_noise_direction": .25},
}
TRIALS[CONDITIONAL_DOSE_RUN] = {
    "observed_dose": {**TRIALS[PROJECTED_DIRECTION_RUN]["mixed_direction"], "noise": .5, "noise_dose": .5},
    "projected_dose": {**TRIALS[PROJECTED_DIRECTION_RUN]["mixed_direction"], "noise": .5, "projected_noise_dose": .5},
}
TRIALS[SOLVER_PROBE_RUN] = {
    "fixed_probe": {**TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"], "operator_probe_adjoint": 0.,
                    "operator_probe_solve": .375},
}
TRIALS[SOLVER_PROBE_RUN]["stronger_probe"] = {
    **TRIALS[SOLVER_PROBE_RUN]["fixed_probe"], "solve_strength": 3.,
}
TRIALS[SOURCE_SIGNAL_SOLVE_RUN] = {
    "detached_prior": {**TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"], "operator_probe_adjoint": 0.,
                       "source_signal_solve": .375, "source_signal_detach_prior": True},
}
TRIALS[SOURCE_SIGNAL_SOLVE_RUN]["joint_prior"] = {
    **TRIALS[SOURCE_SIGNAL_SOLVE_RUN]["detached_prior"], "source_signal_detach_prior": False,
}
TRIALS[SPECTRAL_RELIABILITY_RUN] = {
    "injected_band": {**TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"], "band_reliability": True,
                      "band_precision": .25, "band_precision_target": "injected"},
}
TRIALS[SPECTRAL_RELIABILITY_RUN]["remaining_band"] = {
    **TRIALS[SPECTRAL_RELIABILITY_RUN]["injected_band"], "band_precision_target": "remaining",
}
TRIALS[INNOVATION_GAIN_RUN] = {
    "global_innovation": {**TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"], "innovation_gain_window": 0},
    "framed_innovation": {**TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"], "innovation_gain_window": 128},
}
TRIALS[PROXIMAL_GAIN_RUN] = {
    arm: {**trial, "innovation_at_solve": True} for arm, trial in TRIALS[INNOVATION_GAIN_RUN].items()
}
TRIALS[GAIN_RESIDUAL_RUN] = {
    f"rhs_{space}": {**TRIALS[PROXIMAL_GAIN_RUN]["framed_innovation"],
                     "gain_residual": .375, "gain_residual_space": space}
    for space in ("observation", "adjoint")
}
TRIALS[SOLVE_GRAM_RUN] = {
    arm: {**TRIALS[GAIN_RESIDUAL_RUN]["rhs_adjoint"], "operator_normal_gram": .375,
          "solve_strength": weight, "cg_steps": 4}
    for arm, weight in (("gram_base", .7), ("gram_stronger", 3.))
}
TRIALS[ADAPTIVE_SOLVE_RUN] = {
    name: {**TRIALS[SOLVE_GRAM_RUN]["gram_base"], "adaptive_solve_strength": True, "solve_direction": weight}
    for name, weight in (("learned_strength", 0.), ("guided_strength", .375))
}
TRIALS[TF_GAIN_RUN] = {
    f"tf_{mode}": {**TRIALS[SOLVE_GRAM_RUN]["gram_base"], "innovation_context": f"time_frequency_{mode}"}
    for mode in ("real", "complex")
}
TRIALS[DELIVERED_GAIN_RUN] = {
    f"delivered_{scope}": {**TRIALS[TF_GAIN_RUN]["tf_real"], "gain_residual_space": f"solve_{scope}"}
    for scope in ("gain", "total")
}
TRIALS[CONTEXT_SIGNAL_RUN] = {
    f"context_{mode}": {**TRIALS[DELIVERED_GAIN_RUN]["delivered_total"],
                        "context_signal_mode": mode, "context_signal": .375}
    for mode in ("blind", "center")
}
TRIALS[CONTEXT_SCALE_RUN] = {
    arm: {**trial, "context_signal_scale": "causal_rms"} for arm, trial in TRIALS[CONTEXT_SIGNAL_RUN].items()
}
TRIALS[RELAXATION_RUN] = {
    arm: {**TRIALS[CONTEXT_SCALE_RUN]["context_blind"], "solve_relaxation": True, "solve_relaxation_target": weight}
    for arm, weight in (("learned_step", 0.), ("guided_step", .375))
}
TRIALS[RECEIVER_CONTEXT_RUN] = {
    f"receiver_{mode}": {**TRIALS[CONTEXT_SCALE_RUN]["context_blind"], "receiver_context": mode}
    for mode in ("magnitude", "coherent")
}
TRIALS[PRECISION_GAIN_RUN] = {
    mode: {**{key: value for key, value in TRIALS[RECEIVER_CONTEXT_RUN]["receiver_coherent"].items()
              if key not in ("innovation_context", "innovation_gain_window")},
           "precision_gain": mode, "gain_residual_space": "solve_direct", "precision_calibration": .25}
    for mode in ("directional", "scalar")
}
TRIALS[CANONICAL_PRIOR_RUN] = {
    name: {**TRIALS[PRECISION_GAIN_RUN]["directional"], "precision_gain_limit": .25, "canonical_prior": strength}
    for name, strength in (("bounded_control", 0.), ("canonical_prior", .75))
}
TRIALS[BOUNDED_ACTIVATION_RUN] = {
    mode: {**TRIALS[CANONICAL_PRIOR_RUN]["canonical_prior"], "prior_activation": mode}
    for mode in ("radial", "cartesian")
}
TRIALS[JOINT_UPDATE_RUN] = {
    mode: {**TRIALS[BOUNDED_ACTIVATION_RUN]["radial"], "joint_update": mode, "joint_stability": calibration}
    for mode, calibration in (("undamped", 0.), ("fixed", 0.), ("calibrated", .25))
}
TRIALS[NATIVE_COORDINATE_RUN] = {
    mode: {**TRIALS[JOINT_UPDATE_RUN]["calibrated"], "raw_coordinate": True,
           "probe_native_coordinate": True, "observation_frame": observed}
    for mode, observed in (("native_phase", True), ("native_output", False))
}
TRIALS[PAIRED_INNOVATION_RUN] = {
    name: {**TRIALS[RECEIVER_CONTEXT_RUN]["receiver_coherent"], "joint_update": "fixed",
           "prior_activation": "radial", "canonical_prior": .75,
           "gain_residual_space": "paired_observation", "gain_residual_peer": paired}
    for name, paired in (("clean_calibration", False), ("peer_calibration", True))
}
TRIALS[DELIVERED_TRAJECTORY_RUN] = {
    name: {**TRIALS[PAIRED_INNOVATION_RUN]["peer_calibration"], "clean_trajectory_on_solved": True,
           "early_reconstruction": early_weight}
    for name, early_weight in (("clean_solved", 0.), ("clean_solved_early", 1.))
}
TRIALS[JOINT_DOSE_RUN] = {
    name: {**TRIALS[DELIVERED_TRAJECTORY_RUN]["clean_solved"], "joint_dose_head": True,
           "joint_dose_calibration": weight}
    for name, weight in (("dose_end_to_end", 0.), ("dose_source_calibrated", .375))
}
TRIALS[FIRST_LOCAL_RUN] = {
    "first_local_waveform": {**TRIALS[JOINT_DOSE_RUN]["dose_source_calibrated"], "first_local_waveform": .5},
    "first_local_spectrum": {**TRIALS[JOINT_DOSE_RUN]["dose_source_calibrated"], "first_local_spectrum": .5},
}
TRIALS[SIGNAL_GUARD_RUN] = {
    f"signal_{mode}": {**TRIALS[JOINT_DOSE_RUN]["dose_source_calibrated"], "observation_signal_guard": mode}
    for mode in ("matched_rms", "projected")
}
TRIALS[SIGNAL_GUARD_RECOVERY_RUN] = TRIALS[SIGNAL_GUARD_RUN]
TRIALS[STAGE_MEASUREMENT_RUN] = {
    f"second_{mode}": {**TRIALS[JOINT_DOSE_RUN]["dose_source_calibrated"], "second_stage_measurement": mode}
    for mode in ("original", "carried")
}
TRIALS[FIRST_MEASUREMENT_RUN] = {
    f"first_measured_{geometry}": {**TRIALS[STAGE_MEASUREMENT_RUN]["second_carried"], "gain_residual": 0.,
                                  "first_measurement": .375, "first_measurement_geometry": geometry}
    for geometry in ("sample", "adjoint")
}
TRIALS[R168_STUDENT_RUN] = {
    name: {**TRIALS[FIRST_MEASUREMENT_RUN]["first_measured_sample"], "first_measurement_target": "noiseless",
           "raw_coordinate": True, "probe_native_coordinate": True, "observation_frame": False,
           "cg_steps": 12, "solve_strength": 1. / ridge, "physical_inverse_ridge": ridge}
    for name, ridge in (("ridge005", .05), ("ridge015", .15))
}
TRIALS[POST_CORRECTION_PRECISION_RUN] = {
    "remaining_noise": {**TRIALS[R168_STUDENT_RUN]["ridge015"], "post_correction_precision": True,
                        "remaining_noise_calibration": .375}
}
TRIALS[CLEAN_ACTION_DISTURBANCE_RUN] = {
    "clean_joint": {**TRIALS[R168_STUDENT_RUN]["ridge005"], "clean_joint_calibration": .75}
}
TRIALS[CARRIED_NOISELESS_RUN] = {
    "carried_noiseless": {**TRIALS[R168_STUDENT_RUN]["ridge015"], "second_measurement": .375}
}
TRIALS[PHASE_ALIGNED_INVERSE_RUN] = {
    "phase_aligned": {**TRIALS[CARRIED_NOISELESS_RUN]["carried_noiseless"],
                      "raw_coordinate": False, "probe_native_coordinate": False}
}
TRIALS[REFINED_RECEIVER_RUN] = {
    "refined_receiver": {**TRIALS[PHASE_ALIGNED_INVERSE_RUN]["phase_aligned"], "refine_receive_action": True}
}
TRIALS[MULTIPEAK_REPEAT_RUN] = {
    "multipeak_repeat": {**TRIALS[CARRIED_NOISELESS_RUN]["carried_noiseless"], "repeat_peaks": 4}
}
TRIALS[LATE_INVERSE_SUPERVISION_RUN] = {
    "late_inverse": {**TRIALS[REFINED_RECEIVER_RUN]["refined_receiver"], "late_inverse": .375}
}
TRIALS[CARRIED_RECEIVER_RUN] = {
    "carried_receiver": {**TRIALS[REFINED_RECEIVER_RUN]["refined_receiver"], "refine_on_carried_observation": True}
}
TRIALS[SPECTRAL_FLOOR_RUN] = {
    "spectral_floor": {**TRIALS[CARRIED_RECEIVER_RUN]["carried_receiver"], "spectral_noise_window": 128}
}
TRIALS[FACTORIZED_ACTION_RUN] = {
    "factorized_action": {**TRIALS[CARRIED_RECEIVER_RUN]["carried_receiver"], "late_factorized_action": .375}
}
CARRIED_ACTION_RUNS = (CARRIED_RECEIVER_RUN, SPECTRAL_FLOOR_RUN, FACTORIZED_ACTION_RUN)
REFINED_ACTION_RUNS = (REFINED_RECEIVER_RUN, LATE_INVERSE_SUPERVISION_RUN, *CARRIED_ACTION_RUNS)
LARGE_SOURCE_PER_RECEIVER = 2560
READOUTS = ("final", "stage1_prior", "equal_base", "base_equal", "equal_prior", "prior_equal",
            "equal_legacy", "legacy_equal")
SOLVE_GAIN_READOUTS = ("solve_gain_off", "solve_gain_fixed_rms")
PRECISION_GAIN_READOUTS = ("solve_gain_off", "fixed_precision_gain", "other_precision_geometry")
CANONICAL_PRIOR_READOUTS = ("coarse_observed", "stage1_solved_observed", "stage2_prior_observed")
JOINT_DOSE_READOUTS = {"joint_dose_quarter": .25, "joint_dose_full": 1.}
OTHER_SOLVE_WEIGHT = "other_solve_weight"
FIXED_SOLVE_READOUTS = {"fixed_weak_solve": .7, "fixed_strong_solve": 3.}
FIXED_POST_CORRECTION_READOUTS = {"fixed_ridge005": .05, "fixed_ridge015": .15}
INPHASE_READOUT = "inphase_equal"
CONTEXT_OFF_READOUT = "context_off"
RECEIVER_OFF_READOUT = "receiver_context_off"
RELAXATION_READOUTS = {"fixed_full_step": (1., 1.), "fixed_second_half_step": (1., .5)}
shared = original.shared
read, write, atomic = original.read, original.write, original.atomic


def readouts(run):
    if run == POST_CORRECTION_PRECISION_RUN:
        return (READOUTS + SOLVE_GAIN_READOUTS + tuple(JOINT_DOSE_READOUTS) + CANONICAL_PRIOR_READOUTS
                + tuple(FIXED_POST_CORRECTION_READOUTS))
    if run == MULTIPEAK_REPEAT_RUN:
        return (READOUTS + SOLVE_GAIN_READOUTS + tuple(JOINT_DOSE_READOUTS) + CANONICAL_PRIOR_READOUTS
                + ("single_repeat",))
    if run in REFINED_ACTION_RUNS:
        refine_readouts = ("refine_action_off",)
        if run in CARRIED_ACTION_RUNS:
            refine_readouts += ("reestimate_from_raw",)
        if run == SPECTRAL_FLOOR_RUN:
            refine_readouts += ("periodic_noise_evidence",)
        return (READOUTS + SOLVE_GAIN_READOUTS + tuple(JOINT_DOSE_READOUTS) + CANONICAL_PRIOR_READOUTS
                + refine_readouts)
    if run in JOINT_DOSE_RUNS:
        return READOUTS + SOLVE_GAIN_READOUTS + tuple(JOINT_DOSE_READOUTS) + CANONICAL_PRIOR_READOUTS
    if run == DELIVERED_TRAJECTORY_RUN:
        return READOUTS + SOLVE_GAIN_READOUTS + CANONICAL_PRIOR_READOUTS
    if run in (JOINT_UPDATE_RUN, NATIVE_COORDINATE_RUN):
        channels = READOUTS + PRECISION_GAIN_READOUTS + CANONICAL_PRIOR_READOUTS + ("fixed_joint_stability",)
        return channels + ("alternate_output_timing",) if run == NATIVE_COORDINATE_RUN else channels
    if run in (CANONICAL_PRIOR_RUN, BOUNDED_ACTIVATION_RUN):
        return READOUTS + PRECISION_GAIN_READOUTS + CANONICAL_PRIOR_READOUTS
    if run == PRECISION_GAIN_RUN:
        return READOUTS + PRECISION_GAIN_READOUTS
    if run == SOLVE_GRAM_RUN:
        return READOUTS + SOLVE_GAIN_READOUTS + (OTHER_SOLVE_WEIGHT,)
    if run == ADAPTIVE_SOLVE_RUN:
        return READOUTS + SOLVE_GAIN_READOUTS + tuple(FIXED_SOLVE_READOUTS)
    if run == TF_GAIN_RUN:
        return READOUTS + SOLVE_GAIN_READOUTS + (INPHASE_READOUT,)
    if run == RECEIVER_CONTEXT_RUN:
        return READOUTS + SOLVE_GAIN_READOUTS + (CONTEXT_OFF_READOUT, RECEIVER_OFF_READOUT)
    if run == RELAXATION_RUN:
        return READOUTS + SOLVE_GAIN_READOUTS + (CONTEXT_OFF_READOUT, *RELAXATION_READOUTS)
    if run in (CONTEXT_SIGNAL_RUN, CONTEXT_SCALE_RUN):
        return READOUTS + SOLVE_GAIN_READOUTS + (CONTEXT_OFF_READOUT,)
    return READOUTS + SOLVE_GAIN_READOUTS if run in SOLVE_GAIN_FAMILY else READOUTS


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    run = rt["run_id"]
    if run not in TRIALS or root != project / "runs" / run or rt["fit_ref"] != FIT_REF or rt["readout_ref"] != READOUT_REF:
        raise ValueError("Unexpected immutable Clean trajectory run or ancestry")
    return rt, project, root, read(original.RECIPE)


def recipe_for(cfg, trial):
    action_options = ("action_half_width", "action_gain_limit", "bound_noise_by_innovation", "cg_steps", "adaptive_solve_strength",
                      "normalize_receive_response", "band_reliability", "innovation_gain_window", "innovation_at_solve",
                      "innovation_context", "context_signal_mode", "context_signal_scale", "solve_relaxation", "receiver_context",
                      "precision_gain", "precision_gain_limit", "prior_activation", "joint_update", "joint_dose_head", "observation_signal_guard",
                      "second_stage_measurement", "physical_inverse_ridge", "post_correction_precision", "refine_receive_action",
                      "refine_on_carried_observation", "spectral_noise_window",
                      "repeat_peaks")
    loss = {key: value for key, value in trial.items()
            if key not in (*action_options, "solve_strength", "phase_cycles", "phase_context", "raw_coordinate", "tap_limit", "zero_fraction", "continuous_timing", "spectral_timing", "observation_frame", "stage_context_dilation", "repeat_direction_limit", "repeat_spectral_limit", "global_phase", "stage_stft_windows", "steps", "spectral_width", "timing_gradient_rule", "timing_hard_threshold", "stream_source", "timing_pretrain_steps")}
    model = dict(cfg["model"])
    model.update({key: trial[key] for key in action_options if key in trial})
    if "spectral_width" in trial:
        model["spectral_width"] = trial["spectral_width"]
    if "timing_hard_threshold" in trial:
        model["timing_hard_threshold"] = trial["timing_hard_threshold"]
    if "solve_strength" in trial:
        model["solve_strength"] = trial["solve_strength"]
    if "phase_cycles" in trial:
        model["phase_cycles"] = trial["phase_cycles"]
    if "phase_context" in trial:
        model["phase_context"] = trial["phase_context"]
    if "raw_coordinate" in trial:
        model["raw_coordinate"] = trial["raw_coordinate"]
    if "tap_limit" in trial:
        model["tap_limit"] = trial["tap_limit"]
    if "continuous_timing" in trial:
        model["continuous_timing"] = trial["continuous_timing"]
    if "spectral_timing" in trial:
        model["spectral_timing"] = trial["spectral_timing"]
    if "observation_frame" in trial:
        model["observation_frame"] = trial["observation_frame"]
    if "stage_context_dilation" in trial:
        model["stage_context_dilation"] = trial["stage_context_dilation"]
    if "repeat_direction_limit" in trial:
        model["repeat_direction_limit"] = trial["repeat_direction_limit"]
    if "repeat_spectral_limit" in trial:
        model["repeat_spectral_limit"] = trial["repeat_spectral_limit"]
    if "global_phase" in trial:
        model["global_phase"] = trial["global_phase"]
    if "stage_stft_windows" in trial:
        model["stage_stft_windows"] = trial["stage_stft_windows"]
    optimizer = dict(cfg["optimizer"])
    if "steps" in trial:
        optimizer["steps"] = trial["steps"]
    if "timing_gradient_rule" in trial:
        optimizer["timing_gradient_rule"] = trial["timing_gradient_rule"]
    if "stream_source" in trial:
        optimizer["stream_source"] = trial["stream_source"]
    if "timing_pretrain_steps" in trial:
        optimizer["timing_pretrain_steps"] = trial["timing_pretrain_steps"]
    return dict(cfg, model=model, optimizer=optimizer, loss=dict(cfg["loss"], **loss))


def source_pairs(project, side, cfg):
    ref = project / "runs" / FIT_REF / side
    if read(ref / "prepare.json") != original.preparation_contract(cfg, original.PAIRED_RUN):
        raise ValueError("Expected the original verified source-U IQ and simulation contract")
    return project / "runs" / original.PAIRED_RUN / side / "paired.pt"


def prepare_operator_probes(rt, source, ids, source_receivers, project, folder, side, cfg):
    from .observation_gain_probe_training import PROBE_SEED, build_probes

    pool = project / "runs" / LARGE_SOURCE_RUN / side
    with np.load(pool / "expanded_selection.npz", allow_pickle=False) as selected:
        fit, rx, scenes, causal = (selected[k] for k in ("fit_ids", "fit_rx", "scenes", "causal"))
    legal = dict(zip(ids.tolist(), source_receivers.tolist(), strict=True))
    if (len(fit) != 5 * LARGE_SOURCE_PER_RECEIVER or len(np.unique(fit)) != len(fit)
            or any(legal.get(pid) != receiver for pid, receiver in zip(fit.tolist(), rx.tolist(), strict=True))):
        raise ValueError("Probes must reuse the registered same-side source-U IDs and receiver order")
    cache = torch.load(str(pool / "expanded_pairs.pt"), weights_only=True, mmap=True, map_location="cpu")
    if len(cache["clean"]) != len(fit) or cache["causal"].tolist() != causal.tolist():
        raise ValueError("Probe timing differs from the original source-U selection")
    build_probes(original.packets(source, fit, side), fit, rx, scenes, causal, shared.NATIVE_RF_HZ[side],
                 cfg["sampling"], rt["release_root"], cache, folder / "operator-probes.pt")
    write(folder / "probe-prepare.json", dict(status="READY", source_role="U_s", exact_waveform_replay=True,
          count=len(fit), seed=PROBE_SEED, source_pool=LARGE_SOURCE_RUN, target_reads=0))


def operator_probe_pool(run, project, root, side):
    if run == OPERATOR_PROBE_RUN:
        return root / side
    parent = project / "runs" / OPERATOR_PROBE_RUN
    state = read(parent / "state.json")
    if (state.get("status"), state.get("target_reads")) != ("SOURCE_SCORED", 0):
        raise ValueError("Expected the completed R105 same-side probe cache")
    return parent / side


def expanded_selection(ids, source_receivers, held, seed):
    if not np.isin(held, ids).all():
        raise ValueError("The source-U diagnostic holdout must remain excluded")
    rng = np.random.default_rng(seed)
    receivers = np.unique(source_receivers)
    selected_ids = []
    for receiver in receivers:
        eligible = ids[(source_receivers == receiver) & ~np.isin(ids, held)]
        if len(eligible) < LARGE_SOURCE_PER_RECEIVER:
            raise ValueError("Insufficient disjoint source-U packets for expanded pool")
        selected_ids.append(rng.choice(eligible, LARGE_SOURCE_PER_RECEIVER, replace=False))
    fit_ids = np.stack(selected_ids).ravel()
    fit_rx = np.repeat(receivers, LARGE_SOURCE_PER_RECEIVER)
    slots = np.tile(np.arange(LARGE_SOURCE_PER_RECEIVER), len(receivers))
    scenes = slots % len(original.SCENES)
    causal = (slots // len(original.SCENES)) % 2 == 1
    return fit_ids, fit_rx, scenes, causal


@torch.no_grad()
def prepare(runtime, side):
    rt, project, root, cfg = spec(runtime)
    shared.prior.base.numerical_policy()
    source, ids, source_receivers = shared.source_access(rt, project, side)
    raw = shared.source_iq_tensor(original.packets(source, ids[:2], side), "cuda")
    model = load_observation_restorer(project / "runs" / FIT_REF / side / "observation" / "model.pt", "cuda")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    restored = model(raw)
    logits = reader(restored)
    if logits.shape != (2, shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
        raise FloatingPointError("Invalid frozen source reader")
    if rt["run_id"] in ACTION_FAMILY:
        for arm, trial in TRIALS[rt["run_id"]].items():
            candidate = ObservationGainRestorer(recipe_for(cfg, trial)["model"]).cuda().eval()
            recovered = candidate(raw)
            decision = reader(recovered)
            if (recovered.shape != raw.shape or not bool(recovered.isfinite().all())
                    or decision.shape != logits.shape or not bool(decision.isfinite().all())):
                raise FloatingPointError(f"Native source-U smoke failed for {arm}")
    if rt["run_id"] == TEACHER_RUN:
        from .shared_iq_recognizer import training_recognizer

        del reader
        guide = training_recognizer(rt, side)
        with torch.enable_grad():
            probe = restored.detach().requires_grad_(True)
            guided_logits = guide(probe)
            torch.testing.assert_close(guided_logits.detach(), logits, rtol=1e-5, atol=1e-5)
            gradient, = torch.autograd.grad(guided_logits[:, 0].sum(), probe)
            if not bool(gradient.isfinite().all() & (gradient.abs().amax() > 0)):
                raise FloatingPointError("The frozen source teacher has no finite input gradient")
        print("FROZEN_SOURCE_TEACHER_GRADIENT_SMOKE_PASS", side, flush=True)
    if not source_pairs(project, side, cfg).is_file():
        raise FileNotFoundError("Missing verified source-U IQ pairs")
    if rt["run_id"] in (LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
        pool_root = project / "runs" / LARGE_SOURCE_RUN
        if (read(pool_root / "state.json")["status"] != "SOURCE_SCORED" or
                not (pool_root / side / "expanded_pairs.pt").is_file()):
            raise FileNotFoundError("Expected the fixed same-side expanded source pool")
    if rt["run_id"] == LARGE_SOURCE_RUN:
        with np.load(project / "runs" / FIT_REF / side / "source-selection.npz", allow_pickle=False) as selected:
            held = selected["oracle_ids"]
        fit_ids, fit_rx, scenes, causal = expanded_selection(ids, source_receivers, held,
                                                              cfg["sampling"]["selection_seed"])
        data = fit_pairs(original.packets(source, fit_ids, side), fit_ids, fit_rx, scenes, causal,
                         shared.NATIVE_RF_HZ[side], cfg["sampling"], rt["release_root"])
        data["causal"] = tensor(causal)
        if not all(bool(value.isfinite().all()) for value in data.values()):
            raise FloatingPointError("Nonfinite expanded source-U pair")
        torch.testing.assert_close(data["observed"], data["signal"][:, None, :] + data["noise"],
                                   atol=3e-7, rtol=3e-7)
        with (root / side / "expanded_selection.npz").open("xb") as stream:
            np.savez(stream, fit_ids=fit_ids, fit_rx=fit_rx, scenes=scenes, causal=causal)
        with (root / side / "expanded_pairs.pt").open("xb") as stream:
            torch.save(data, stream)
        print("EXPANDED_SOURCE_PAIRS_READY", side, len(fit_ids), flush=True)
    if rt["run_id"] == BOUNDARY_RUN:
        with np.load(project / "runs" / FIT_REF / side / "source-selection.npz", allow_pickle=False) as selected:
            fit_ids, fit_rx, scenes, causal = (selected[key] for key in ("fit_ids", "fit_rx", "scenes", "causal"))
        if not np.isin(fit_ids, ids).all():
            raise ValueError("Zero-context pairs must reuse the registered source-U physical packets")
        data = fit_pairs(original.packets(source, fit_ids, side), fit_ids, fit_rx, scenes, causal,
                         shared.NATIVE_RF_HZ[side], cfg["sampling"], rt["release_root"], zero_context=True)
        data["causal"] = tensor(causal)
        if not all(bool(value.isfinite().all()) for value in data.values()):
            raise FloatingPointError("Nonfinite zero-context source-U pair")
        torch.testing.assert_close(data["observed"], data["signal"][:, None, :] + data["noise"],
                                   atol=3e-7, rtol=3e-7)
        with (root / side / "paired_zero.pt").open("xb") as stream:
            torch.save(data, stream)
        print("ZERO_CONTEXT_SOURCE_PAIRS_READY", side, len(fit_ids), flush=True)
    if rt["run_id"] == OPERATOR_PROBE_RUN:
        print("SOURCE_ACTION_PROBE_SMOKE_PASS", side, flush=True)
        del reader, model, candidate
        torch.cuda.empty_cache()
        prepare_operator_probes(rt, source, ids, source_receivers, project, root / side, side, cfg)
    if rt["run_id"] in PROBE_FAMILY and rt["run_id"] != OPERATOR_PROBE_RUN:
        probe_pool = operator_probe_pool(rt["run_id"], project, root, side)
        if not (probe_pool / "operator-probes.pt").is_file():
            raise FileNotFoundError("Missing verified R105 operator probe cache")
    write(root / side / "prepare.json", dict(status="READY", source_role="U_s", recognizer_reads_for_fit=0,
                                               source_v_reads=0, source_truth_reads=0, target_reads=0))
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)


def train(runtime, side, arm):
    rt, project, root, base = spec(runtime)
    if read(root / side / "prepare.json") != dict(status="READY", source_role="U_s", recognizer_reads_for_fit=0,
                                                  source_v_reads=0, source_truth_reads=0, target_reads=0):
        raise ValueError("Expected the source-only prepared training inputs")
    shared.prior.base.numerical_policy()
    trial = TRIALS[rt["run_id"]][arm]
    cfg = recipe_for(base, trial)
    pair_path = (root / side / "expanded_pairs.pt" if rt["run_id"] == LARGE_SOURCE_RUN else
                 project / "runs" / LARGE_SOURCE_RUN / side / "expanded_pairs.pt" if rt["run_id"] in (LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY) else
                 source_pairs(project, side, base))
    pairs = torch.load(str(pair_path), weights_only=True, mmap=True, map_location="cpu")
    data = (dict(pairs) if rt["run_id"] in (HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY) else
            {key: value.cuda() for key, value in pairs.items()})
    if rt["run_id"] in PROBE_FAMILY:
        from .observation_gain_probe_training import PROBE_KEYS, PROBE_SEED

        folder = operator_probe_pool(rt["run_id"], project, root, side)
        proof = dict(status="READY", source_role="U_s", exact_waveform_replay=True, count=len(pairs["clean"]),
                     seed=PROBE_SEED, source_pool=LARGE_SOURCE_RUN, target_reads=0)
        if read(folder / "probe-prepare.json") != proof:
            raise ValueError("Expected the verified same-side action probes")
        probes = torch.load(str(folder / "operator-probes.pt"), weights_only=True, mmap=True, map_location="cpu")
        if set(probes) != set(PROBE_KEYS) or any(value.shape != pairs["clean"].shape for value in probes.values()):
            raise ValueError("The action targets must preserve the native physical packet layout")
        data.update(probes)
        if not trial.get("operator_probe_adjoint"):
            data.pop("probe_adjoint_target")
    zero_packets = 0
    if rt["run_id"] == BOUNDARY_RUN:
        zero = torch.load(str(root / side / "paired_zero.pt"), weights_only=True, mmap=True, map_location="cpu")
        if set(zero) != set(pairs) or any(zero[key].shape != pairs[key].shape for key in pairs):
            raise ValueError("Zero-context source pairs must match the original packet layout")
        if not torch.equal(zero["causal"], pairs["causal"]) or not torch.equal(zero["clean"], pairs["clean"]):
            raise ValueError("Boundary variants must share physical clean packets and timing origins")
        per_receiver = cfg["sampling"]["fit_per_receiver"]
        slots = torch.arange(len(data["clean"]), device="cuda") % per_receiver
        full = per_receiver - per_receiver % 24
        half_mask = torch.where(slots < full, slots % 24 < 12, slots - full < (per_receiver - full) // 2)
        mask = torch.ones_like(slots, dtype=torch.bool) if trial["zero_fraction"] == 1. else half_mask
        zero_packets = int(mask.sum().item())
        if zero_packets != len(slots) * trial["zero_fraction"]:
            raise ValueError("Boundary mix must match the registered fraction")
        for key in ("reference", "observed", "signal", "noise"):
            data[key][mask] = zero[key].cuda()[mask]
    seed = cfg["source_screen"]["model_seed"]
    torch.cuda.reset_peak_memory_stats()
    fit_options, training_reader = {}, None
    if rt["run_id"] == TEACHER_RUN:
        from .shared_iq_recognizer import TEACHER_ID, training_recognizer

        # Each spawned fit process activates its own registered reader archive.
        shared.source_access(rt, project, side)
        fit_options["reader"] = training_recognizer(rt, side)
        training_reader = TEACHER_ID[side]
    net, evidence = fit("observation", cfg, data, 5, shared.MICRO[side], seed, **fit_options)
    forward_reads = evidence.get("teacher_clean_forward_packets", 0) + evidence.get("teacher_restored_forward_packets", 0)
    folder = root / side / arm
    with (folder / "model.pt").open("xb") as stream:
        torch.save(dict(arm="observation", recipe=cfg, state_dict=net.state_dict()), stream)
    write(folder / "fit.json", dict(status="WEIGHTS_FROZEN", code_commit=rt["code_commit"], variant=arm,
          source_role="U_s", recognizer_reads=forward_reads, training_recognizer=training_reader,
          clean_teacher_weight=cfg["loss"].get("clean_teacher", 0.),
          teacher_confidence=TEACHER_CONFIDENCE if training_reader else None,
          source_v_reads=0, source_truth_reads=0, target_reads=0,
          initialization="fresh", seed=seed, clean_trajectory=trial["clean_trajectory"],
          clean_trajectory_on_solved=cfg["loss"].get("clean_trajectory_on_solved", False),
          early_reconstruction_weight=cfg["loss"].get("early_reconstruction", 0.),
          clean_noise=cfg["loss"]["clean_noise"], solve_strength=cfg["model"]["solve_strength"],
          phase_cycles=cfg["model"].get("phase_cycles", 2.), phase_frequency=cfg["loss"].get("phase_frequency", 0.),
          phase_context=cfg["model"].get("phase_context", "short"),
          raw_coordinate=cfg["model"].get("raw_coordinate", False),
          tap_limit=cfg["model"].get("tap_limit", .18),
          timing_positive_weight=cfg["loss"].get("timing_positive_weight", 1.),
          timing_loss_weight=cfg["loss"]["timing"],
          zero_fraction=trial.get("zero_fraction", 0.),
          zero_packets=zero_packets,
          continuous_timing=cfg["model"].get("continuous_timing", False),
          spectral_timing=cfg["model"].get("spectral_timing", False),
          observation_frame=cfg["model"].get("observation_frame", False),
          clean_identity=cfg["loss"]["clean_identity"],
          noise_direction=cfg["loss"].get("noise_direction", 0.),
          noise_relative=cfg["loss"].get("noise_relative", 0.),
          noise_overlap_weight=cfg["loss"].get("noise_overlap", 0.),
          noise_outside_weight=cfg["loss"].get("noise_outside", 0.),
          temporal_bilinear_weight=cfg["loss"].get("temporal_bilinear", 0.),
          local_waveform_weight=cfg["loss"].get("local_waveform", 0.),
          normal_equation_noise_weight=cfg["loss"].get("normal_equation_noise", 0.),
          stage_context_dilation=cfg["model"].get("stage_context_dilation", 16),
          repeat_direction_limit=cfg["model"].get("repeat_direction_limit"),
          repeat_spectral_limit=cfg["model"].get("repeat_spectral_limit"),
          global_phase=cfg["model"].get("global_phase", False),
          global_phase_supervision=cfg["loss"].get("global_phase_supervision", 0.),
          stage_stft_windows=cfg["model"].get("stage_stft_windows"),
          action_fidelity=cfg["loss"]["action_fidelity"],
          action_half_width=cfg["model"].get("action_half_width", 3),
          action_gain_limit=cfg["model"].get("action_gain_limit"),
          bound_noise_by_innovation=cfg["model"].get("bound_noise_by_innovation", False),
          clean_action_weight=cfg["loss"].get("clean_action", 0.), cg_steps=cfg["model"]["cg_steps"],
          normalize_receive_response=cfg["model"].get("normalize_receive_response", False),
          receive_amplitude_weight=cfg["loss"].get("receive_amplitude", 0.),
          operator_probe_forward_weight=cfg["loss"].get("operator_probe_forward", 0.),
          operator_probe_adjoint_weight=cfg["loss"].get("operator_probe_adjoint", 0.),
          operator_probe_solve_weight=cfg["loss"].get("operator_probe_solve", 0.),
          source_signal_solve_weight=cfg["loss"].get("source_signal_solve", 0.),
          source_signal_detach_prior=cfg["loss"].get("source_signal_detach_prior"),
          band_reliability=cfg["model"].get("band_reliability", False),
          band_precision_weight=cfg["loss"].get("band_precision", 0.),
          band_precision_target=cfg["loss"].get("band_precision_target"),
          innovation_gain_window=cfg["model"].get("innovation_gain_window"),
          innovation_at_solve=cfg["model"].get("innovation_at_solve", False),
          innovation_context=cfg["model"].get("innovation_context"),
          context_signal_mode=cfg["model"].get("context_signal_mode"),
          context_signal_weight=cfg["loss"].get("context_signal", 0.),
          context_signal_scale=cfg["model"].get("context_signal_scale", "native"),
          receiver_context=cfg["model"].get("receiver_context"),
          precision_gain=cfg["model"].get("precision_gain"),
          precision_gain_limit=cfg["model"].get("precision_gain_limit"),
          canonical_prior_weight=cfg["loss"].get("canonical_prior", 0.),
          prior_activation=cfg["model"].get("prior_activation", "complex"),
          joint_update=cfg["model"].get("joint_update"),
          joint_stability_weight=cfg["loss"].get("joint_stability", 0.),
          joint_dose_head=cfg["model"].get("joint_dose_head", False),
          joint_dose_calibration_weight=cfg["loss"].get("joint_dose_calibration", 0.),
          first_local_waveform_weight=cfg["loss"].get("first_local_waveform", 0.),
          first_local_spectrum_weight=cfg["loss"].get("first_local_spectrum", 0.),
          first_measurement_weight=cfg["loss"].get("first_measurement", 0.),
          first_measurement_geometry=cfg["loss"].get("first_measurement_geometry"),
          first_measurement_target=cfg["loss"].get("first_measurement_target"),
          second_measurement_weight=cfg["loss"].get("second_measurement", 0.),
          late_inverse_weight=cfg["loss"].get("late_inverse", 0.),
          late_factorized_action_weight=cfg["loss"].get("late_factorized_action", 0.),
          physical_inverse_ridge=cfg["model"].get("physical_inverse_ridge"),
          post_correction_precision=cfg["model"].get("post_correction_precision", False),
          refine_receive_action=cfg["model"].get("refine_receive_action", False),
          repeat_peaks=cfg["model"].get("repeat_peaks", 1),
          remaining_noise_calibration_weight=cfg["loss"].get("remaining_noise_calibration", 0.),
          clean_joint_calibration_weight=cfg["loss"].get("clean_joint_calibration", 0.),
          observation_signal_guard=cfg["model"].get("observation_signal_guard"),
          second_stage_measurement=cfg["model"].get("second_stage_measurement"),
          refine_on_carried_observation=cfg["model"].get("refine_on_carried_observation", False),
          spectral_noise_window=cfg["model"].get("spectral_noise_window"),
          probe_native_coordinate=cfg["loss"].get("probe_native_coordinate", False),
          precision_calibration=cfg["loss"].get("precision_calibration", 0.),
          gain_residual_weight=cfg["loss"].get("gain_residual", 0.),
          gain_residual_space=cfg["loss"].get("gain_residual_space"),
          gain_residual_peer=cfg["loss"].get("gain_residual_peer", False),
          operator_normal_gram_weight=cfg["loss"].get("operator_normal_gram", 0.),
          adaptive_solve_strength=cfg["model"].get("adaptive_solve_strength", False),
          solve_direction_weight=cfg["loss"].get("solve_direction", 0.),
          solve_relaxation=cfg["model"].get("solve_relaxation", False),
          solve_relaxation_target_weight=cfg["loss"].get("solve_relaxation_target", 0.),
          projected_noise_direction_weight=cfg["loss"].get("projected_noise_direction", 0.),
          noise_weight=cfg["loss"]["noise"], noise_dose_weight=cfg["loss"].get("noise_dose", 0.),
          projected_noise_dose_weight=cfg["loss"].get("projected_noise_dose", 0.),
          spectral_width=cfg["model"]["spectral_width"],
          timing_hard_threshold=cfg["model"].get("timing_hard_threshold"),
          source_pool_packets=len(data["clean"]),
          peak_allocated_bytes=torch.cuda.max_memory_allocated(), **evidence))
    print("WEIGHTS_FROZEN", side, arm, flush=True)


def signal_guard_parent(project):
    parent_rt, _, parent, parent_cfg = spec(project / "releases" / f"{SIGNAL_GUARD_RUN}-release" / "runtime.json")
    if parent_rt["run_id"] != SIGNAL_GUARD_RUN:
        raise ValueError("Expected the original signal guard experiment")
    return parent_rt, parent, parent_cfg


def fitted_arm(root, side, arm, rt):
    if rt["run_id"] == SIGNAL_GUARD_RECOVERY_RUN and side == "wisig" and arm == "signal_matched_rms":
        parent_rt, parent, _ = signal_guard_parent(Path(rt["project"]))
        return parent / side / arm, parent_rt["code_commit"]
    return root / side / arm, rt["code_commit"]


def verify_weights(root, side, rt, cfg, *, only=None):
    trials = TRIALS[rt["run_id"]]
    selected = trials.items() if only is None else ((only, trials[only]),)
    for arm, trial in selected:
        folder, fit_commit = fitted_arm(root, side, arm, rt)
        proof = read(folder / "fit.json")
        expected = dict(status="WEIGHTS_FROZEN", code_commit=fit_commit, variant=arm, source_role="U_s",
                        recognizer_reads=0, source_v_reads=0, source_truth_reads=0, target_reads=0,
                        seed=cfg["source_screen"]["model_seed"], initialization="fresh",
                        clean_trajectory=trial["clean_trajectory"], steps=trial.get("steps", cfg["optimizer"]["steps"]))
        if rt["run_id"] in (NOISE_RUN, DIRECTION_RUN, SOLVE_RUN, PHASE_RUN, CONTEXT_RUN, COORDINATE_RUN, FIR_RUN, TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN, SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["clean_noise"] = trial["clean_noise"]
        if rt["run_id"] == SOLVE_RUN:
            expected["solve_strength"] = trial["solve_strength"]
        if rt["run_id"] in (PHASE_RUN, CONTEXT_RUN, COORDINATE_RUN, FIR_RUN, TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN, SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected.update(phase_cycles=trial["phase_cycles"], phase_frequency=trial.get("phase_frequency", 0.))
        if rt["run_id"] == CONTEXT_RUN:
            expected["phase_context"] = trial["phase_context"]
        if rt["run_id"] == COORDINATE_RUN:
            expected.update(raw_coordinate=True, phase_context=trial.get("phase_context", "short"))
        if rt["run_id"] in (FIR_RUN, TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN, SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["tap_limit"] = trial["tap_limit"]
        if rt["run_id"] == TIMING_RUN:
            expected["timing_positive_weight"] = trial["timing_positive_weight"]
        if rt["run_id"] == BOUNDARY_RUN:
            expected.update(zero_fraction=trial["zero_fraction"],
                            zero_packets=int(5 * cfg["sampling"]["fit_per_receiver"] * trial["zero_fraction"]))
        if rt["run_id"] == CONTINUOUS_RUN:
            expected.update(continuous_timing=True, timing_positive_weight=trial.get("timing_positive_weight", 1.))
        if rt["run_id"] in (SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected.update(spectral_timing=True, timing_positive_weight=trial.get("timing_positive_weight", 1.))
        if rt["run_id"] in (FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected.update(observation_frame=trial.get("observation_frame", True), clean_identity=trial["clean_identity"])
        if rt["run_id"] in (FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["noise_direction"] = trial["noise_direction"]
        if rt["run_id"] == NOISE_CONTEXT_RUN:
            expected["stage_context_dilation"] = trial["stage_context_dilation"]
        if rt["run_id"] in (RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["noise_relative"] = trial["noise_relative"]
        if rt["run_id"] == REPEAT_DIRECTION_RUN:
            expected["repeat_direction_limit"] = trial["repeat_direction_limit"]
        if rt["run_id"] == SPECTRAL_REPEAT_RUN:
            expected["repeat_spectral_limit"] = trial["repeat_spectral_limit"]
        if rt["run_id"] in (GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN):
            expected.update(global_phase=True, raw_coordinate=trial.get("raw_coordinate", False))
        if rt["run_id"] == PHASE_SUPERVISION_RUN:
            expected["global_phase_supervision"] = trial["global_phase_supervision"]
        if rt["run_id"] in (STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["stage_stft_windows"] = list(trial["stage_stft_windows"])
        if rt["run_id"] in (ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["action_fidelity"] = trial["action_fidelity"]
        if rt["run_id"] in (LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["source_pool_packets"] = 5 * LARGE_SOURCE_PER_RECEIVER
        if rt["run_id"] == SPECTRAL_CAPACITY_RUN:
            expected["spectral_width"] = trial["spectral_width"]
        if rt["run_id"] in (TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["timing_loss_weight"] = trial["timing"]
        if rt["run_id"] in (TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["timing_gradient_rule"] = trial["timing_gradient_rule"]
        if rt["run_id"] in (HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected.update(timing_hard_threshold=trial["timing_hard_threshold"], stream_source=True)
        if rt["run_id"] in (OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["noise_overlap_weight"] = trial["noise_overlap"]
        if rt["run_id"] == OUTSIDE_NOISE_RUN:
            expected["noise_outside_weight"] = trial["noise_outside"]
        if rt["run_id"] == TEMPORAL_STRUCTURE_RUN:
            expected["temporal_bilinear_weight"] = trial["temporal_bilinear"]
        if rt["run_id"] in (LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
            expected["local_waveform_weight"] = trial["local_waveform"]
        if rt["run_id"] == NORMAL_EQUATION_RUN:
            expected["normal_equation_noise_weight"] = trial["normal_equation_noise"]
        if rt["run_id"] in ACTION_FAMILY:
            expected.update(action_half_width=trial["action_half_width"], action_gain_limit=trial["action_gain_limit"],
                            bound_noise_by_innovation=trial.get("bound_noise_by_innovation", False),
                            clean_action_weight=trial["clean_action"], cg_steps=trial.get("cg_steps", cfg["model"]["cg_steps"]),
                            solve_strength=trial.get("solve_strength", cfg["model"]["solve_strength"]))
        if rt["run_id"] in (GAIN_NORMALIZATION_RUN, *PROBE_FAMILY):
            expected.update(normalize_receive_response=True, receive_amplitude_weight=trial.get("receive_amplitude", 0.))
        if rt["run_id"] in PROBE_FAMILY:
            expected.update(operator_probe_forward_weight=trial["operator_probe_forward"],
                            operator_probe_adjoint_weight=trial.get("operator_probe_adjoint", 0.))
        if rt["run_id"] == SOLVER_PROBE_RUN:
            expected["operator_probe_solve_weight"] = trial["operator_probe_solve"]
        if rt["run_id"] == SOURCE_SIGNAL_SOLVE_RUN:
            expected.update(source_signal_solve_weight=trial["source_signal_solve"],
                            source_signal_detach_prior=trial["source_signal_detach_prior"])
        if rt["run_id"] == SPECTRAL_RELIABILITY_RUN:
            expected.update(band_reliability=True, band_precision_weight=trial["band_precision"],
                            band_precision_target=trial["band_precision_target"])
        if "innovation_gain_window" in trial:
            expected["innovation_gain_window"] = trial["innovation_gain_window"]
        if rt["run_id"] in SOLVE_GAIN_FAMILY:
            expected["innovation_at_solve"] = True
        if "gain_residual_space" in trial:
            expected.update(gain_residual_weight=trial["gain_residual"],
                            gain_residual_space=trial["gain_residual_space"])
        if rt["run_id"] in REAL_GAIN_JOINT_RUNS:
            expected.update(gain_residual_peer=trial["gain_residual_peer"], joint_update=trial["joint_update"],
                            prior_activation=trial["prior_activation"], canonical_prior_weight=trial["canonical_prior"])
        if rt["run_id"] in (DELIVERED_TRAJECTORY_RUN, *JOINT_DOSE_RUNS):
            expected.update(clean_trajectory_on_solved=True, early_reconstruction_weight=trial["early_reconstruction"])
        if rt["run_id"] in JOINT_DOSE_RUNS:
            expected.update(joint_dose_head=True, joint_dose_calibration_weight=trial["joint_dose_calibration"])
        if rt["run_id"] in SIGNAL_GUARD_RUNS:
            expected["observation_signal_guard"] = trial["observation_signal_guard"]
        if rt["run_id"] in STAGE_MEASUREMENT_RUNS:
            expected["second_stage_measurement"] = trial["second_stage_measurement"]
        if rt["run_id"] in (FIRST_MEASUREMENT_RUN, *PHYSICAL_INVERSE_RUNS):
            expected.update(first_measurement_weight=trial["first_measurement"],
                            first_measurement_geometry=trial["first_measurement_geometry"])
        if rt["run_id"] in PHYSICAL_INVERSE_RUNS:
            expected.update(first_measurement_target=trial["first_measurement_target"],
                            physical_inverse_ridge=trial["physical_inverse_ridge"],
                            solve_strength=trial["solve_strength"],
                            raw_coordinate=trial["raw_coordinate"],
                            probe_native_coordinate=trial["probe_native_coordinate"])
        if rt["run_id"] == POST_CORRECTION_PRECISION_RUN:
            expected.update(post_correction_precision=True,
                            remaining_noise_calibration_weight=trial["remaining_noise_calibration"])
        if rt["run_id"] == CLEAN_ACTION_DISTURBANCE_RUN:
            expected["clean_joint_calibration_weight"] = trial["clean_joint_calibration"]
        if rt["run_id"] in REFINED_ACTION_RUNS:
            expected["refine_receive_action"] = True
        if rt["run_id"] == MULTIPEAK_REPEAT_RUN:
            expected["repeat_peaks"] = 4
        if rt["run_id"] in CARRIED_ACTION_RUNS:
            expected["refine_on_carried_observation"] = True
        if rt["run_id"] == SPECTRAL_FLOOR_RUN:
            expected["spectral_noise_window"] = trial["spectral_noise_window"]
        if rt["run_id"] == LATE_INVERSE_SUPERVISION_RUN:
            expected["late_inverse_weight"] = trial["late_inverse"]
        if rt["run_id"] == FACTORIZED_ACTION_RUN:
            expected["late_factorized_action_weight"] = trial["late_factorized_action"]
        if rt["run_id"] in (CARRIED_NOISELESS_RUN, PHASE_ALIGNED_INVERSE_RUN, MULTIPEAK_REPEAT_RUN,
                            *REFINED_ACTION_RUNS):
            expected["second_measurement_weight"] = trial["second_measurement"]
        if rt["run_id"] == FIRST_LOCAL_RUN:
            expected.update(first_local_waveform_weight=trial.get("first_local_waveform", 0.),
                            first_local_spectrum_weight=trial.get("first_local_spectrum", 0.))
        if "operator_normal_gram" in trial:
            expected["operator_normal_gram_weight"] = trial["operator_normal_gram"]
        if rt["run_id"] == ADAPTIVE_SOLVE_RUN:
            expected.update(adaptive_solve_strength=True, solve_direction_weight=trial["solve_direction"])
        if "innovation_context" in trial:
            expected["innovation_context"] = trial["innovation_context"]
        if "context_signal_mode" in trial:
            expected.update(context_signal_mode=trial["context_signal_mode"], context_signal_weight=trial["context_signal"])
        if "context_signal_scale" in trial:
            expected["context_signal_scale"] = trial["context_signal_scale"]
        if rt["run_id"] == RELAXATION_RUN:
            expected.update(solve_relaxation=True, solve_relaxation_target_weight=trial["solve_relaxation_target"])
        if "receiver_context" in trial:
            expected["receiver_context"] = trial["receiver_context"]
        if "precision_gain" in trial:
            expected.update(precision_gain=trial["precision_gain"],
                            precision_calibration=trial["precision_calibration"])
        if rt["run_id"] in (CANONICAL_PRIOR_RUN, BOUNDED_ACTIVATION_RUN, JOINT_UPDATE_RUN, NATIVE_COORDINATE_RUN):
            expected.update(precision_gain_limit=trial["precision_gain_limit"],
                            canonical_prior_weight=trial["canonical_prior"])
        if rt["run_id"] in (PROJECTED_DIRECTION_RUN, CONDITIONAL_DOSE_RUN):
            expected["projected_noise_direction_weight"] = trial["projected_noise_direction"]
        if rt["run_id"] == CONDITIONAL_DOSE_RUN:
            expected.update(noise_weight=trial["noise"], noise_dose_weight=trial.get("noise_dose", 0.),
                            projected_noise_dose_weight=trial.get("projected_noise_dose", 0.))
        if rt["run_id"] in (BOUNDED_ACTIVATION_RUN, JOINT_UPDATE_RUN, NATIVE_COORDINATE_RUN):
            expected["prior_activation"] = trial["prior_activation"]
        if rt["run_id"] in (JOINT_UPDATE_RUN, NATIVE_COORDINATE_RUN):
            expected.update(joint_update=trial["joint_update"], joint_stability_weight=trial["joint_stability"])
        if rt["run_id"] == NATIVE_COORDINATE_RUN:
            expected.update(raw_coordinate=True, probe_native_coordinate=True)
        if rt["run_id"] == TEACHER_RUN:
            from .shared_iq_recognizer import TEACHER_ID

            pool = 5 * LARGE_SOURCE_PER_RECEIVER
            exposures = 2 * cfg["optimizer"]["effective_batch"] * expected["steps"]
            expected.update(recognizer_reads=pool + exposures, training_recognizer=TEACHER_ID[side],
                            clean_teacher_weight=trial["clean_teacher"], teacher_confidence=TEACHER_CONFIDENCE,
                            teacher_clean_forward_packets=pool, teacher_restored_forward_packets=exposures)
            if not (0 < proof.get("teacher_qualified_source_packets", 0) <= pool and
                    0 < proof.get("teacher_qualified_noisy_exposures", 0) <= exposures):
                raise ValueError("Missing actual source-U teacher exposures")
        if rt["run_id"] == PRETRAIN_TIMING_RUN:
            expected.update(timing_pretrain_steps=trial["timing_pretrain_steps"],
                            timing_pretrain_physical_packets=5 * LARGE_SOURCE_PER_RECEIVER,
                            timing_pretrain_feature_rows=15 * LARGE_SOURCE_PER_RECEIVER,
                            timing_pretrain_feature_exposures=15 * LARGE_SOURCE_PER_RECEIVER * trial["timing_pretrain_steps"],
                            timing_pretrain_positive_weight=2.)
        if any(proof.get(key) != value for key, value in expected.items()) or not (folder / "model.pt").is_file():
            raise ValueError("Missing matching Clean trajectory weights")


def original_predictions(rt, project, side, cfg):
    score_root = project / "runs" / READOUT_REF
    if read(score_root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("The original independent, complete prediction frame is required")
    prediction_root = score_root / side
    code = read(prediction_root / "prediction.json")["commit"]
    fitted = project / "runs" / FIT_REF / side
    watched = original.frozen_predictions(prediction_root, code, cfg, fitted=fitted, fit_code=original.FIT_COMMIT)
    if rt["run_id"] in (NOISE_RUN, DIRECTION_RUN, SOLVE_RUN, PHASE_RUN, CONTEXT_RUN, COORDINATE_RUN, FIR_RUN, TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN, SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
        parent_run, parent_arm = ((LOCAL_STRUCTURE_RUN, "local025") if rt["run_id"] in (NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY) else
                                  (OVERLAP_NOISE_RUN, "overlap100") if rt["run_id"] in (OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN) else
                                  (HARD_TIMING_RUN, "hard05") if rt["run_id"] == OVERLAP_NOISE_RUN else
                                  (TIMING_GRADIENT_RUN, "project_conflict") if rt["run_id"] in (HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN) else
                                  (TIMING_SCALE_RUN, "timing4") if rt["run_id"] == TIMING_GRADIENT_RUN else
                                  (LARGE_SCHEDULE_RUN, "steps1280") if rt["run_id"] in (SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN) else
                                  (LARGE_SOURCE_RUN, "pool_base") if rt["run_id"] == LARGE_SCHEDULE_RUN else
                                  (STFT_DIRECTION_RUN, "stft32_128") if rt["run_id"] in (ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN) else
                                  (GLOBAL_PHASE_RUN, "global_raw") if rt["run_id"] == PHASE_SUPERVISION_RUN else
                                  (RELATIVE_NOISE_RUN, "rel025") if rt["run_id"] in (REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, STFT_DIRECTION_RUN) else
                                  (FRAME_DIRECTION_RUN, "dir05") if rt["run_id"] in (NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN) else
                                  (CLEAN_FRAME_RUN, "frame256") if rt["run_id"] == FRAME_DIRECTION_RUN else
                                  (FRAME_RUN, "frame16") if rt["run_id"] == CLEAN_FRAME_RUN else
                                  (SPECTRAL_RUN, "spec1") if rt["run_id"] == FRAME_RUN else
                                  (CONTINUOUS_RUN, "soft1") if rt["run_id"] == SPECTRAL_RUN else
                                  (FIR_RUN, "fir36") if rt["run_id"] in (TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN) else
                                  (PHASE_RUN, "phase05") if rt["run_id"] in (CONTEXT_RUN, COORDINATE_RUN, FIR_RUN) else
                                  (NOISE_RUN, "noise64") if rt["run_id"] in (SOLVE_RUN, PHASE_RUN) else (RUN, "clean48"))
        baseline_rt, _, baseline_root, baseline_cfg = spec(project / "releases" / f"{parent_run}-release" / "runtime.json")
        if read(baseline_root / "state.json")["status"] != "SOURCE_SCORED":
            raise ValueError("The paired Clean48 baseline must have already frozen and scored")
        ids, rx, day, matched, _, _ = frozen(baseline_rt, project, baseline_root, baseline_cfg, side)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), watched[:3], strict=True)):
            raise ValueError("The matched Clean48 baseline has a different source-V row ordering")
        old = watched[3].copy()
        modes = (*original.CONTROLS, *original.READOUTS)
        old[:, modes.index("observation")] = matched[:, list(TRIALS[parent_run]).index(parent_arm), READOUTS.index("final")]
        watched = (*watched[:3], old, *watched[4:])
    return watched


def action_evidence(result, observed, simulated_noise=None, *, solve_gain=False, actual_joint_measurement=False):
    scale = rms(observed)
    metrics = {f"stage_{i}_noise_rms_ratio": (rms(stage.noise) / scale).flatten()
               for i, stage in enumerate(result.stages, 1)}
    if simulated_noise is not None:
        reference_rms = rms(simulated_noise)
        metrics["simulated_noise_rms_ratio"] = (reference_rms / scale).flatten()
    context_signal = getattr(result, "context_signal", None)
    if context_signal is not None:
        context_residual = observed - context_signal
        metrics["context_residual_rms_ratio"] = (rms(context_residual) / scale).flatten()
        if simulated_noise is not None:
            inner = (context_residual.conj() * simulated_noise).real.mean(-1, keepdim=True)
            metrics["context_residual_noise_cosine"] = (inner / (rms(context_residual) * reference_rms)).flatten()
            metrics["context_remaining_noise_rms_ratio"] = (rms(simulated_noise - context_residual) / scale).flatten()
    for i, stage in enumerate(result.stages, 1):
        stage_noise = simulated_noise
        if stage_noise is not None:
            if actual_joint_measurement and stage.observation_offset is not None:
                stage_noise = stage_noise - stage.observation_offset
            inner = (stage.noise.conj() * stage_noise).real.mean(-1, keepdim=True)
            metrics[f"stage_{i}_noise_cosine"] = (inner / (rms(stage.noise) * rms(stage_noise))).flatten()
        weight = getattr(stage, "solve_weight", None)
        if weight is not None:
            metrics[f"stage_{i}_solve_weight"] = weight.flatten()
        correction_read = getattr(stage, "post_correction", None)
        if correction_read is not None:
            metrics[f"stage_{i}_predicted_remaining_noise_ratio"] = correction_read.noise_ratio.flatten()
            if simulated_noise is not None:
                noiseless = observed - simulated_noise
                mismatch = correction_read.observation - noiseless
                ratio = (mismatch.abs().square().mean(-1)
                         / correction_read.observation.abs().square().mean(-1).clamp_min(1e-12))
                metrics[f"stage_{i}_actual_remaining_noise_ratio"] = ratio
                metrics[f"stage_{i}_remaining_noise_ratio_absolute_error"] = (
                    correction_read.noise_ratio.flatten() - ratio).abs()
        step = getattr(stage, "solve_relaxation", None)
        if step is not None:
            metrics[f"stage_{i}_solve_relaxation"] = step.flatten()
        precision_read = stage.precision_gain
        if precision_read is not None:
            metrics[f"stage_{i}_precision_gamma"] = precision_read.gamma.flatten()
            metrics[f"stage_{i}_precision_fraction"] = precision_read.fraction.flatten()
            metrics[f"stage_{i}_precision_signal_projection"] = precision_read.signal_projection.flatten()
            _, prior, solved = stage.trajectory
            metrics[f"stage_{i}_solve_update_rms_ratio"] = (rms(solved - prior) / scale).flatten()
            if simulated_noise is not None:
                remaining = (simulated_noise - stage.noise) / scale
                overlap = (precision_read.weighted_template.conj() * remaining).real.mean(-1)
                metrics[f"stage_{i}_precision_noise_projection"] = overlap.abs()
        innovation_edit = getattr(stage, "innovation_edit", None)
        quadrature_edit = getattr(stage, "quadrature_edit", None)
        if quadrature_edit is not None:
            metrics[f"stage_{i}_quadrature_edit_rms_ratio"] = (rms(quadrature_edit) / scale).flatten()
        if innovation_edit is not None:
            edit_rms = rms(innovation_edit)
            metrics[f"stage_{i}_innovation_edit_rms_ratio"] = (edit_rms / scale).flatten()
            if stage.trajectory is not None:
                prior, solved = stage.trajectory[1:]
                metrics[f"stage_{i}_solve_update_rms_ratio"] = (rms(solved - prior) / scale).flatten()
            if stage_noise is not None:
                before = stage_noise - stage.noise
                edit_reference = before if actual_joint_measurement else stage_noise
                inner = (innovation_edit.conj() * edit_reference).real.mean(-1, keepdim=True)
                metrics[f"stage_{i}_innovation_edit_noise_cosine"] = (inner / (edit_rms * rms(edit_reference))).flatten()
                if solve_gain:
                    applied_edit = stage.joint_dose * innovation_edit if actual_joint_measurement else innovation_edit
                    after = before - applied_edit
                    metrics[f"stage_{i}_remaining_noise_before_ratio"] = (rms(before) / scale).flatten()
                    metrics[f"stage_{i}_remaining_noise_after_ratio"] = (rms(after) / scale).flatten()
        predicted = getattr(stage, "log_band_variance", None)
        if predicted is None:
            continue
        metrics[f"stage_{i}_band_log_variance_std"] = predicted.std(-1, unbiased=False)
        if simulated_noise is not None:
            remaining = (simulated_noise - stage.noise) / scale
            target = relative_band_log_variance(remaining, predicted.shape[-1])
            metrics[f"stage_{i}_remaining_band_mae"] = (predicted - target).abs().mean(-1)
    metrics["receiver_amplitude"] = (result.phase_rotation.abs().mean(-1) if result.receive_amplitude is None
                                     else result.receive_amplitude.flatten())
    if result.response_normalizer is not None:
        metrics["response_normalizer"] = result.response_normalizer.flatten()
    if result.signal_prediction is not None:
        metrics["clean_projection_rms_ratio"] = (rms(result.signal_prediction - observed) / scale).flatten()
    if simulated_noise is not None:
        for i, stage in enumerate(result.stages, 1):
            remaining = simulated_noise
            if stage.observation_offset is not None:
                remaining = remaining - stage.observation_offset
            for name, evidence in (("repeat", stage.repeat_evidence), ("spectral", stage.spectral_evidence)):
                if evidence is not None:
                    estimate = -evidence
                    similarity = (estimate.conj() * remaining).mean(-1, keepdim=True).real
                    metrics[f"stage_{i}_{name}_noise_cosine"] = (
                        similarity / (rms(estimate) * rms(remaining))).flatten()
    if result.receive_refinement_ratio is not None:
        metrics["stage_2_receive_refinement_ratio"] = result.receive_refinement_ratio.flatten()
    if result.refined_action is not None and result.refined_action.signal_prediction is not None:
        metrics["stage_2_clean_projection_rms_ratio"] = (
            rms(result.refined_action.signal_prediction - observed) / scale).flatten()
    return metrics


def solve_at_other_weight(model, raw):
    """Freeze the same model and change only the observation weight for this source readout."""
    original_weight = model.config["solve_strength"]
    try:
        model.config["solve_strength"] = 3. if original_weight == .7 else .7
        return model(raw)
    finally:
        model.config["solve_strength"] = original_weight


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, cfg = spec(runtime)
    verify_weights(root, side, rt, cfg)
    shared.prior.base.numerical_policy()
    shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    arms = TRIALS[rt["run_id"]]
    models = {arm: load_observation_restorer(fitted_arm(root, side, arm, rt)[0] / "model.pt", "cuda")
              for arm in arms}
    fitted = project / "runs" / FIT_REF / side
    reference = {arm: load_observation_restorer(fitted / arm / "model.pt", "cuda") for arm in ("observation", "prior")}
    if rt["run_id"] in (NOISE_RUN, DIRECTION_RUN, SOLVE_RUN, PHASE_RUN, CONTEXT_RUN, COORDINATE_RUN, FIR_RUN, TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN, SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
        parent_run, parent_arm = ((LOCAL_STRUCTURE_RUN, "local025") if rt["run_id"] in (NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY) else
                                  (OVERLAP_NOISE_RUN, "overlap100") if rt["run_id"] in (OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN) else
                                  (HARD_TIMING_RUN, "hard05") if rt["run_id"] == OVERLAP_NOISE_RUN else
                                  (TIMING_GRADIENT_RUN, "project_conflict") if rt["run_id"] in (HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN) else
                                  (TIMING_SCALE_RUN, "timing4") if rt["run_id"] == TIMING_GRADIENT_RUN else
                                  (LARGE_SCHEDULE_RUN, "steps1280") if rt["run_id"] in (SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN) else
                                  (LARGE_SOURCE_RUN, "pool_base") if rt["run_id"] == LARGE_SCHEDULE_RUN else
                                  (STFT_DIRECTION_RUN, "stft32_128") if rt["run_id"] in (ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN) else
                                  (GLOBAL_PHASE_RUN, "global_raw") if rt["run_id"] == PHASE_SUPERVISION_RUN else
                                  (RELATIVE_NOISE_RUN, "rel025") if rt["run_id"] in (REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, STFT_DIRECTION_RUN) else
                                  (FRAME_DIRECTION_RUN, "dir05") if rt["run_id"] in (NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN) else
                                  (CLEAN_FRAME_RUN, "frame256") if rt["run_id"] == FRAME_DIRECTION_RUN else
                                  (FRAME_RUN, "frame16") if rt["run_id"] == CLEAN_FRAME_RUN else
                                  (SPECTRAL_RUN, "spec1") if rt["run_id"] == FRAME_RUN else
                                  (CONTINUOUS_RUN, "soft1") if rt["run_id"] == SPECTRAL_RUN else
                                  (FIR_RUN, "fir36") if rt["run_id"] in (TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN) else
                                  (PHASE_RUN, "phase05") if rt["run_id"] in (CONTEXT_RUN, COORDINATE_RUN, FIR_RUN) else
                                  (NOISE_RUN, "noise64") if rt["run_id"] in (SOLVE_RUN, PHASE_RUN) else (RUN, "clean48"))
        parent = project / "runs" / parent_run / side / parent_arm / "model.pt"
        reference["observation"] = load_observation_restorer(parent, "cuda")
    legacy = shared.load_frozen_reference(project, side, read(shared.RECIPE))
    all_ids, _, _, _, _ = shared.prior.previous.combined_controls(project, side)
    ids, rx, day, old, *_ = original_predictions(rt, project, side, cfg)
    selected = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[selected], ids):
        raise ValueError("Must replay exactly the original source-V physical packet order")
    indices = tensor(selected.astype(np.int64, copy=False), "cuda")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    mode_names = (*original.CONTROLS, *original.READOUTS)
    decided, edits = [], []
    action_diagnostics = {} if rt["run_id"] in ACTION_FAMILY else None
    if rt["run_id"] in PROBE_FAMILY:
        from .observation_gain_exact_source_v_probe import replay_inputs

        _, replay_received = replay_inputs(project, side, ids, rx, day)
    batch = shared.prior.stage.BATCH[side]
    for i, scene in enumerate(original.VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cuda")
        observed = frame.received[indices]
        witness = np.asarray(reader(observed[:batch]).argmax(-1).tolist())
        if not np.array_equal(witness, old[i, mode_names.index("raw"), :batch]):
            raise ValueError("Frozen input or original head differs from the first screen")
        by_view, edit_view = [], []
        action_batch = {arm: {} for arm in ("r92", *models)} if action_diagnostics is not None else None
        true_noise = None
        if rt["run_id"] in PROBE_FAMILY and scene != "clean":
            received, signal = map(np.stack, zip(*(replay_received(j, scene) for j in range(len(ids))), strict=True))
            if not torch.equal(shared.source_iq_tensor(received, "cuda"), observed):
                raise ValueError("Noise-direction audit requires the identical frozen received source V waveform")
            true_noise = observed - shared.source_iq_tensor(signal, "cuda")
        noise_batches = true_noise.split(batch) if true_noise is not None else (None,) * ((len(observed) + batch - 1) // batch)
        for raw, noise_truth in zip(observed.split(batch), noise_batches, strict=True):
            prior = reference["prior"](raw)
            clean_reference = raw if action_batch is not None and scene == "clean" else None
            if action_batch is not None:
                matched = reference["observation"]._restore(raw, reference=clean_reference)
                for key, values in action_evidence(matched, raw, noise_truth).items():
                    action_batch["r92"].setdefault(key, []).extend(values.tolist())
                base = matched.restored
            else:
                base = reference["observation"](raw)
            legacy_wave = legacy(raw)
            wave_sets = []
            for arm, model in models.items():
                run = model._restore(raw, capture=True, reference=clean_reference)
                if action_batch is not None:
                    diagnostics = action_evidence(
                        run, raw, noise_truth, solve_gain=model.innovation_at_solve,
                        actual_joint_measurement=rt["run_id"] in STAGE_MEASUREMENT_RUNS)
                    if rt["run_id"] == CLEAN_ACTION_DISTURBANCE_RUN and clean_reference is not None:
                        scale = rms(raw)
                        diagnostics["clean_action_identity_error_ratio"] = (
                            rms(run.signal_prediction - raw) / scale).flatten()
                        for stage_id, state in enumerate(run.stages, 1):
                            diagnostics[f"stage_{stage_id}_clean_applied_disturbance_ratio"] = (
                                rms(applied_measurement_correction(state)) / scale).flatten()
                    for key, values in diagnostics.items():
                        action_batch[arm].setdefault(key, []).extend(values.tolist())
                wave_set = (run.restored, run.stages[0].trajectory[1], *equal_edit(raw, run.restored, base),
                            *equal_edit(raw, run.restored, prior), *equal_edit(raw, run.restored, legacy_wave))
                if rt["run_id"] in STAGE_MEASUREMENT_RUNS:
                    scale = rms(raw).flatten()
                    for i, stage in enumerate(run.stages, 1):
                        offset = stage.observation_offset
                        for label, field in (("observation_offset", offset), ("input_innovation", stage.trajectory[0]),
                                             ("local_noise", stage.noise)):
                            value = (field.abs().square().mean(-1).sqrt() / scale if field is not None
                                     else torch.zeros_like(scale))
                            action_batch[arm].setdefault(f"stage_{i}_{label}_rms_ratio", []).extend(value.tolist())
                if rt["run_id"] in SIGNAL_GUARD_RUNS:
                    for i, stage in enumerate(run.stages, 1):
                        predicted = raw - stage.trajectory[0]
                        for edit_name, edit in (("disturbance", stage.noise), ("gain", stage.innovation_edit)):
                            correlation = (predicted.conj() * edit).mean(-1, keepdim=True).abs() / (rms(predicted) * rms(edit))
                            action_batch[arm].setdefault(
                                f"stage_{i}_{edit_name}_signal_coherence", []).extend(correlation.flatten().tolist())
                if rt["run_id"] in (PRECISION_GAIN_RUN, CANONICAL_PRIOR_RUN, BOUNDED_ACTIVATION_RUN,
                                   JOINT_UPDATE_RUN, NATIVE_COORDINATE_RUN, *REAL_GAIN_JOINT_RUNS):
                    off = model._restore(raw, solve_gain_mode="off", capture=True)
                    for i, (learned, disabled) in enumerate(zip(run.stages, off.stages, strict=True), 1):
                        for position, label in ((0, "innovation"), (2, "output")):
                            difference = learned.trajectory[position] - disabled.trajectory[position]
                            value = (difference.abs().square().mean(-1).sqrt() / rms(raw).flatten())
                            action_batch[arm].setdefault(f"stage_{i}_off_{label}_rms_ratio", []).extend(value.tolist())
                    extra_modes = ("fixed_rms",) if rt["run_id"] in REAL_GAIN_JOINT_RUNS else PRECISION_GAIN_READOUTS[1:]
                    wave_set += (off.restored, *(model._restore(raw, solve_gain_mode=mode).restored
                                                 for mode in extra_modes))
                    if rt["run_id"] in JOINT_DOSE_RUNS:
                        wave_set += tuple(model._restore(raw, fixed_joint_dose=dose).restored
                                          for dose in JOINT_DOSE_READOUTS.values())
                        for i, stage in enumerate(run.stages, 1):
                            action_batch[arm].setdefault(f"stage_{i}_joint_dose", []).extend(
                                stage.joint_dose.flatten().tolist())
                    observed_output = model.config.get("observation_frame", False)
                    if rt["run_id"] in (CANONICAL_PRIOR_RUN, BOUNDED_ACTIVATION_RUN, JOINT_UPDATE_RUN, NATIVE_COORDINATE_RUN,
                                       DELIVERED_TRAJECTORY_RUN, *JOINT_DOSE_RUNS):
                        states = (run.coarse, run.stages[0].trajectory[2], run.stages[1].trajectory[1])
                        wave_set += tuple(run.timing.apply(state) for state in states) if observed_output else states
                    if rt["run_id"] in (JOINT_UPDATE_RUN, NATIVE_COORDINATE_RUN):
                        wave_set += (model._restore(raw, fixed_joint_stability=True).restored,)
                        previous = run.coarse
                        scale = rms(raw)
                        for i, stage in enumerate(run.stages, 1):
                            ratio = stage.joint_stability if stage.joint_stability is not None else torch.ones_like(raw.real[:, :1])
                            action_batch[arm].setdefault(f"stage_{i}_nominal_stability", []).extend(ratio.mean(-1).tolist())
                            _, prior, solved = stage.trajectory
                            for label, change in (("prior", prior - previous), ("joint_update", solved - previous)):
                                action_batch[arm].setdefault(f"stage_{i}_{label}_rms_ratio", []).extend(
                                    (rms(change) / scale).flatten().tolist())
                            previous = solved
                    if rt["run_id"] == NATIVE_COORDINATE_RUN:
                        latent = run.stages[-1].trajectory[2]
                        wave_set += (latent if observed_output else run.timing.apply(latent),)
                    if rt["run_id"] == BOUNDED_ACTIVATION_RUN:
                        state = run.coarse
                        denom = rms(raw).flatten() * model.config["prior_limit"]
                        for j, stage in enumerate(run.stages, 1):
                            _, proposal, next_state = stage.trajectory
                            peak = (proposal - state).abs().amax(-1) / denom
                            action_batch[arm].setdefault(f"stage_{j}_prior_peak", []).extend(peak.tolist())
                            state = next_state
                elif rt["run_id"] in SOLVE_GAIN_FAMILY:
                    wave_set += tuple(model._restore(raw, solve_gain_mode=mode).restored
                                      for mode in ("off", "fixed_rms"))
                if rt["run_id"] == SOLVE_GRAM_RUN:
                    wave_set += (solve_at_other_weight(model, raw),)
                if rt["run_id"] == ADAPTIVE_SOLVE_RUN:
                    wave_set += tuple(model._restore(raw, fixed_solve_weight=weight).restored
                                      for weight in FIXED_SOLVE_READOUTS.values())
                if rt["run_id"] in (CONTEXT_SIGNAL_RUN, CONTEXT_SCALE_RUN, RELAXATION_RUN, RECEIVER_CONTEXT_RUN):
                    wave_set += (model._restore(raw, context_off=True).restored,)
                if rt["run_id"] == RECEIVER_CONTEXT_RUN:
                    wave_set += (model._restore(raw, receiver_context_off=True).restored,)
                if rt["run_id"] == RELAXATION_RUN:
                    wave_set += tuple(model._restore(raw, fixed_solve_relaxation=steps).restored
                                      for steps in RELAXATION_READOUTS.values())
                if rt["run_id"] == TF_GAIN_RUN:
                    inphase = (model._restore(raw, solve_gain_mode=INPHASE_READOUT)
                               if model.stage.innovation_gain.quadrature else run)
                    if model.stage.innovation_gain.quadrature:
                        for j, stage in enumerate(inphase.stages, 1):
                            action_batch[arm].setdefault(f"stage_{j}_inphase_dose_match", []).extend(
                                stage.inphase_dose_match.flatten().tolist())
                            action_batch[arm].setdefault(f"stage_{j}_inphase_fallback", []).extend(
                                stage.inphase_fallback.flatten().tolist())
                    wave_set += (inphase.restored,)
                if rt["run_id"] == MULTIPEAK_REPEAT_RUN:
                    wave_set += (model._restore(raw, single_repeat=True).restored,)
                if rt["run_id"] in REFINED_ACTION_RUNS:
                    wave_set += (model._restore(raw, refine_action_off=True).restored,)
                if rt["run_id"] in CARRIED_ACTION_RUNS:
                    wave_set += (model._restore(raw, reestimate_from_raw=True).restored,)
                if rt["run_id"] == SPECTRAL_FLOOR_RUN:
                    wave_set += (model._restore(raw, periodic_noise_evidence=True).restored,)
                if rt["run_id"] == POST_CORRECTION_PRECISION_RUN:
                    wave_set += tuple(model._restore(raw, fixed_post_correction_ridge=ridge).restored
                                      for ridge in FIXED_POST_CORRECTION_READOUTS.values())
                wave_sets.append(torch.stack(wave_set))
            waves = torch.stack(wave_sets)
            if not bool(waves.isfinite().all()):
                raise FloatingPointError("Nonfinite candidate prediction")
            decisions = [[reader(wave).argmax(-1).tolist() for wave in group] for group in waves]
            by_view.append(np.asarray(decisions, dtype=np.int16))
            edit_view.append(np.asarray((rms(waves - raw) / rms(raw)).squeeze(-1).tolist(), dtype=np.float32))
        decided.append(np.concatenate(by_view, axis=-1))
        edits.append(np.concatenate(edit_view, axis=-1))
        if action_batch is not None:
            action_diagnostics[scene] = {arm: {key: int(np.sum(values)) if key.endswith(("_dose_match", "_fallback"))
                                               else np.quantile(values, [.1, .5, .9]).tolist()
                                               for key, values in metrics.items()}
                                         for arm, metrics in action_batch.items()}
        print("SOURCE_V_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(decided), edits=np.stack(edits))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"],
          source_truth_reads=0, target_reads=0, reference_run=READOUT_REF, cases=list(original.VIEWS),
          parent_reference=(f"{LOCAL_STRUCTURE_RUN}/local025" if rt["run_id"] in (NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY) else
                            f"{OVERLAP_NOISE_RUN}/overlap100" if rt["run_id"] in (OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN) else
                            f"{HARD_TIMING_RUN}/hard05" if rt["run_id"] == OVERLAP_NOISE_RUN else
                            f"{TIMING_GRADIENT_RUN}/project_conflict" if rt["run_id"] in (HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN) else
                            f"{TIMING_SCALE_RUN}/timing4" if rt["run_id"] == TIMING_GRADIENT_RUN else
                            f"{LARGE_SCHEDULE_RUN}/steps1280" if rt["run_id"] in (SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN) else
                            f"{LARGE_SOURCE_RUN}/pool_base" if rt["run_id"] == LARGE_SCHEDULE_RUN else
                            f"{STFT_DIRECTION_RUN}/stft32_128" if rt["run_id"] in (ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN) else
                            f"{GLOBAL_PHASE_RUN}/global_raw" if rt["run_id"] == PHASE_SUPERVISION_RUN else
                            f"{RELATIVE_NOISE_RUN}/rel025" if rt["run_id"] in (REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, STFT_DIRECTION_RUN) else
                            f"{FRAME_DIRECTION_RUN}/dir05" if rt["run_id"] in (NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN) else
                            f"{CLEAN_FRAME_RUN}/frame256" if rt["run_id"] == FRAME_DIRECTION_RUN else
                            f"{FRAME_RUN}/frame16" if rt["run_id"] == CLEAN_FRAME_RUN else
                            f"{SPECTRAL_RUN}/spec1" if rt["run_id"] == FRAME_RUN else
                            f"{CONTINUOUS_RUN}/soft1" if rt["run_id"] == SPECTRAL_RUN else
                            f"{FIR_RUN}/fir36" if rt["run_id"] in (TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN) else
                            f"{PHASE_RUN}/phase05" if rt["run_id"] in (CONTEXT_RUN, COORDINATE_RUN, FIR_RUN) else
                            f"{NOISE_RUN}/noise64" if rt["run_id"] in (SOLVE_RUN, PHASE_RUN) else
                            f"{RUN}/clean48" if rt["run_id"] in (NOISE_RUN, DIRECTION_RUN) else f"{FIT_REF}/observation"),
          variants=list(arms), modes=list(readouts(rt["run_id"])), count=len(ids),
          **({"action_diagnostics_p10_p50_p90": action_diagnostics} if action_diagnostics is not None else {}),
          latency={key: shared.benchmark(net, observed[:1]) for key, net in models.items()}))


def frozen(rt, project, root, cfg, side):
    verify_weights(root, side, rt, cfg)
    folder = root / side
    proof = read(folder / "prediction.json")
    arms = TRIALS[rt["run_id"]]
    n = cfg["source_screen"]["validation_per_receiver"] * 5
    expected = dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"], count=n, source_truth_reads=0,
                    target_reads=0, cases=list(original.VIEWS), variants=list(arms), modes=list(readouts(rt["run_id"])),
                    reference_run=READOUT_REF)
    if rt["run_id"] in (NOISE_RUN, DIRECTION_RUN, SOLVE_RUN, PHASE_RUN, CONTEXT_RUN, COORDINATE_RUN, FIR_RUN, TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN, SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, FRAME_DIRECTION_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN, HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN, OVERLAP_NOISE_RUN, OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY):
        expected["parent_reference"] = (f"{LOCAL_STRUCTURE_RUN}/local025" if rt["run_id"] in (NORMAL_EQUATION_RUN, TEACHER_RUN, *ACTION_FAMILY) else
                            f"{OVERLAP_NOISE_RUN}/overlap100" if rt["run_id"] in (OUTSIDE_NOISE_RUN, TEMPORAL_STRUCTURE_RUN, LOCAL_STRUCTURE_RUN) else
                            f"{HARD_TIMING_RUN}/hard05" if rt["run_id"] == OVERLAP_NOISE_RUN else
                            f"{TIMING_GRADIENT_RUN}/project_conflict" if rt["run_id"] in (HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, PRETRAIN_TIMING_RUN) else
                            f"{TIMING_SCALE_RUN}/timing4" if rt["run_id"] == TIMING_GRADIENT_RUN else
                            f"{LARGE_SCHEDULE_RUN}/steps1280" if rt["run_id"] in (SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN) else
                            f"{LARGE_SOURCE_RUN}/pool_base" if rt["run_id"] == LARGE_SCHEDULE_RUN else
                            f"{STFT_DIRECTION_RUN}/stft32_128" if rt["run_id"] in (ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN) else
                            f"{GLOBAL_PHASE_RUN}/global_raw" if rt["run_id"] == PHASE_SUPERVISION_RUN else
                            f"{RELATIVE_NOISE_RUN}/rel025" if rt["run_id"] in (REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, STFT_DIRECTION_RUN) else
                            f"{FRAME_DIRECTION_RUN}/dir05" if rt["run_id"] in (NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN) else
                            f"{CLEAN_FRAME_RUN}/frame256" if rt["run_id"] == FRAME_DIRECTION_RUN else
                            f"{FRAME_RUN}/frame16" if rt["run_id"] == CLEAN_FRAME_RUN else
                                         f"{SPECTRAL_RUN}/spec1" if rt["run_id"] == FRAME_RUN else
                                         f"{CONTINUOUS_RUN}/soft1" if rt["run_id"] == SPECTRAL_RUN else
                                         f"{FIR_RUN}/fir36" if rt["run_id"] in (TIMING_RUN, BOUNDARY_RUN, CONTINUOUS_RUN) else
                                         f"{PHASE_RUN}/phase05" if rt["run_id"] in (CONTEXT_RUN, COORDINATE_RUN, FIR_RUN) else
                                         f"{NOISE_RUN}/noise64" if rt["run_id"] in (SOLVE_RUN, PHASE_RUN)
                                         else f"{RUN}/clean48")
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete frozen source-V prediction record")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions, edits = (saved[key] for key in ("ids", "rx", "day", "decisions", "edits"))
    shape = (len(original.VIEWS), len(arms), len(readouts(rt["run_id"])), n)
    if decisions.shape != shape or edits.shape != shape or not np.isfinite(edits).all():
        raise ValueError("Invalid coverage for paired readouts")
    first_ids, first_rx, first_day, old, *_ = original_predictions(rt, project, side, cfg)
    if any(not np.array_equal(new, before) for new, before in zip((ids, rx, day), (first_ids, first_rx, first_day), strict=True)):
        raise ValueError("Original panel identity differs")
    return ids, rx, day, decisions, edits, old


def evaluate(truth, rx, day, decisions, edits, old, cfg, arms, *, matched_action=None, matched_key=None,
             modes=READOUTS, matched_first=None, first_reference_key="first_stage_vs_r157_first_stage"):
    screen = cfg["source_screen"]
    rng = np.random.default_rng(screen["bootstrap_seed"])
    cells = [np.flatnonzero(rx == label) for label in np.unique(rx)]
    draws = np.concatenate([rng.choice(cell, (screen["draws"], len(cell))) for cell in cells], 1)
    labels = (*original.CONTROLS, *original.READOUTS)
    controls = dict(zip(labels, (old == truth).transpose(1, 0, 2), strict=True))
    report = {}

    def delta(a, b):
        counts = shared.count_delta(a.reshape(-1), b.reshape(-1))
        paired = (a.astype(np.int8) - b).reshape(-1, len(rx)).mean(0)
        counts["ci95_pp"] = np.quantile(paired[draws].mean(1) * 100, [.025, .975]).tolist()
        return counts

    for i, arm in enumerate(arms):
        hits = dict(zip(modes, (decisions[:, i] == truth).transpose(1, 0, 2), strict=True))
        final = hits["final"]
        scenes, screen_tests, failures = {}, {}, []
        for j, scene in enumerate(original.VIEWS):
            cand = final[j]
            strong = max(original.CONTROLS[:-1], key=lambda key: controls[key][j].sum())
            comparisons = {name: delta(cand, controls[name][j]) for name in (*original.CONTROLS, "observation", "prior")}
            groups = {}
            for kind, grouping in (("rx", rx), ("tx", truth), ("day", day)):
                groups[kind] = {}
                for group in np.unique(grouping):
                    mask = grouping == group
                    baseline = max(original.CONTROLS[:-1], key=lambda key: controls[key][j, mask].sum())
                    values = dict(n=int(mask.sum()), correct=int(cand[mask].sum()), control=baseline,
                                  **shared.count_delta(cand[mask], controls[baseline][j, mask]))
                    groups[kind][str(group)] = values
                    if kind != "day" and values["n"] >= screen["subgroup_min_packets"] and values["delta_pp"] < -screen["subgroup_max_drop_pp"]:
                        failures.append((scene, kind, str(group)))
            common = ~(controls["full"][j] | controls["other"][j])
            scenes[scene] = dict(correct=int(cand.sum()), prior_correct=int(hits["stage1_prior"][j].sum()),
                                 pair=comparisons, repaired_both_wrong=int((cand & common).sum()),
                                 common_wrong_n=int(common.sum()), **groups,
                                 edits_p50_p95=np.quantile(edits[j, i], [.5, .95], axis=-1).tolist())
            bound = screen["clean_noninferiority_pp" if j == 0 else "low_view_noninferiority_pp"]
            screen_tests[scene] = comparisons[strong]["delta_pp"] >= -bound

        hard = {}
        pairs = (("vs_parent", final, controls["observation"]), ("equal_vs_parent", hits["equal_base"], hits["base_equal"]),
                 ("vs_prior", final, controls["prior"]), ("equal_vs_prior", hits["equal_prior"], hits["prior_equal"]),
                 ("vs_legacy", final, controls["legacy_reference"]), ("equal_vs_legacy", hits["equal_legacy"], hits["legacy_equal"]),
                 ("vs_half_strength", final, controls["half_strength_merge"]))
        for name, cand, ctrl in pairs:
            a, b = cand[1:], ctrl[1:]
            record = delta(a, b)
            harmed = int((~a & controls["raw"][1:]).sum())
            ref_harmed = int((~b & controls["raw"][1:]).sum())
            hard[name] = dict(record, harmed_raw_correct=harmed, ref_harmed_raw_correct=ref_harmed)
            screen_tests[name] = record["ci95_pp"][0] > 0. and harmed <= ref_harmed
        report[arm] = dict(scenes=scenes, hard=hard, checks=screen_tests, subgroup_failures=failures,
                           passed=all(screen_tests.values()) and not failures)
        if arm == "global_raw" and "global_aligned" in arms:
            aligned = decisions[:, list(arms).index("global_aligned"), READOUTS.index("final")] == truth
            report[arm]["matched_global_aligned"] = {
                "scenes": {scene: delta(final[j], aligned[j]) for j, scene in enumerate(original.VIEWS)},
                "hard": delta(final[1:], aligned[1:]),
            }
        for name in (*SOLVE_GAIN_READOUTS, OTHER_SOLVE_WEIGHT, *FIXED_SOLVE_READOUTS, INPHASE_READOUT,
                     CONTEXT_OFF_READOUT, RECEIVER_OFF_READOUT, *RELAXATION_READOUTS, *PRECISION_GAIN_READOUTS[1:],
                     *JOINT_DOSE_READOUTS, *CANONICAL_PRIOR_READOUTS, "fixed_joint_stability", "alternate_output_timing",
                     *FIXED_POST_CORRECTION_READOUTS, "refine_action_off", "single_repeat", "reestimate_from_raw",
                     "periodic_noise_evidence"):
            if name in hits:
                report[arm][f"vs_{name}"] = {
                    "scenes": {scene: delta(final[j], hits[name][j]) for j, scene in enumerate(original.VIEWS)},
                    "hard": delta(final[1:], hits[name][1:]),
                }
        if all(name in hits for name in CANONICAL_PRIOR_READOUTS):
            report[arm]["trajectory_correct"] = {
                scene: {name: int(hits[name][j].sum()) for name in (*CANONICAL_PRIOR_READOUTS, "final")}
                for j, scene in enumerate(original.VIEWS)
            }
        if matched_action is not None:
            matched = matched_action[arm] == truth
            report[arm][matched_key] = {
                "scenes": {scene: delta(final[j], matched[j]) for j, scene in enumerate(original.VIEWS)},
                "hard": delta(final[1:], matched[1:]),
            }
        if matched_first is not None:
            first = hits["stage1_solved_observed"]
            parent_first = matched_first == truth
            report[arm][first_reference_key] = {
                "scenes": {scene: delta(first[j], parent_first[j]) for j, scene in enumerate(original.VIEWS)},
                "hard": delta(first[1:], parent_first[1:]),
            }
            stage_control = {"first_local_spectrum": "first_local_waveform",
                             "signal_projected": "signal_matched_rms", "second_carried": "second_original",
                             "first_measured_adjoint": "first_measured_sample"}.get(arm)
            if stage_control is not None:
                control = decisions[:, list(arms).index(stage_control), modes.index("stage1_solved_observed")] == truth
                name = {"first_local_waveform": "first_stage_vs_local_waveform_first_stage",
                        "signal_matched_rms": "first_stage_vs_matched_rms_first_stage",
                        "second_original": "first_stage_vs_original_measurement_first_stage",
                        "first_measured_sample": "first_stage_vs_sample_measurement_first_stage"}[stage_control]
                report[arm][name] = {
                    "scenes": {scene: delta(first[j], control[j]) for j, scene in enumerate(original.VIEWS)},
                    "hard": delta(first[1:], control[1:]),
                }
        if arm == "supervised_gain" and "normalized_gain" in arms:
            normalized = decisions[:, list(arms).index("normalized_gain"), READOUTS.index("final")] == truth
            report[arm]["matched_normalized_gain"] = {
                "scenes": {scene: delta(final[j], normalized[j]) for j, scene in enumerate(original.VIEWS)},
                "hard": delta(final[1:], normalized[1:]),
            }
        if arm == "forward_adjoint" and "forward_probe" in arms:
            forward = decisions[:, list(arms).index("forward_probe"), READOUTS.index("final")] == truth
            report[arm]["matched_forward_probe"] = {
                "scenes": {scene: delta(final[j], forward[j]) for j, scene in enumerate(original.VIEWS)},
                "hard": delta(final[1:], forward[1:]),
            }
        matched_arms = {"mixed_direction": "projected_direction", "projected_dose": "observed_dose",
                        "stronger_probe": "fixed_probe", "joint_prior": "detached_prior",
                        "remaining_band": "injected_band", "framed_innovation": "global_innovation",
                        "rhs_adjoint": "rhs_observation", "gram_stronger": "gram_base",
                        "guided_strength": "learned_strength", "tf_complex": "tf_real",
                        "delivered_total": "delivered_gain", "context_blind": "context_center",
                        "guided_step": "learned_step", "receiver_coherent": "receiver_magnitude", "directional": "scalar",
                        "canonical_prior": "bounded_control", "radial": "cartesian", "native_output": "native_phase",
                        "peer_calibration": "clean_calibration", "clean_solved_early": "clean_solved",
                        "dose_source_calibrated": "dose_end_to_end", "first_local_spectrum": "first_local_waveform",
                        "signal_projected": "signal_matched_rms", "second_carried": "second_original",
                        "first_measured_adjoint": "first_measured_sample"}
        references = {"fixed": ("undamped",), "calibrated": ("undamped", "fixed")}.get(arm, ())
        if arm in matched_arms:
            references = (matched_arms[arm],)
        for reference_arm in references:
            reference = decisions[:, list(arms).index(reference_arm), READOUTS.index("final")] == truth
            report[arm][f"matched_{reference_arm}"] = {
                "scenes": {scene: delta(final[j], reference[j]) for j, scene in enumerate(original.VIEWS)},
                "hard": delta(final[1:], reference[1:]),
            }
        if any(arm in TRIALS[run] for run in REAL_GAIN_JOINT_RUNS):
            comparisons = {"vs_gain_off": hits["solve_gain_off"], "vs_gain_fixed_rms": hits["solve_gain_fixed_rms"]}
            if arm in matched_arms:
                comparisons[f"vs_{matched_arms[arm]}"] = reference
            harmed = int((~final[1:] & controls["raw"][1:]).sum())
            for name, baseline in comparisons.items():
                reference_harmed = int((~baseline[1:] & controls["raw"][1:]).sum())
                pair = delta(final[1:], baseline[1:])
                hard[name] = dict(pair, harmed_raw_correct=harmed, ref_harmed_raw_correct=reference_harmed)
                screen_tests[name] = pair["ci95_pp"][0] > 0. and harmed <= reference_harmed
            report[arm]["passed"] = all(screen_tests.values()) and not failures
    return report


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, cfg = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Score only after independent, complete frozen source predictions")
    if rt["run_id"] == SIGNAL_GUARD_RECOVERY_RUN:
        parent_rt, parent, parent_cfg = signal_guard_parent(project)
        matrices = {"lora": frozen(parent_rt, project, parent, parent_cfg, "lora"),
                    "wisig": frozen(rt, project, root, cfg, "wisig")}
    else:
        matrices = {side: frozen(rt, project, root, cfg, side) for side in shared.WIDTH}
    matched_action, matched_first = {}, {}
    matched_specs = {GAIN_NORMALIZATION_RUN: (ACTION_SUPPORT_RUN, "gain_delay", "matched_r103_gain_delay"),
                     OPERATOR_PROBE_RUN: (GAIN_NORMALIZATION_RUN, "normalized_gain", "matched_r104_normalized_gain"),
                     PROJECTED_DIRECTION_RUN: (OPERATOR_PROBE_RUN, "forward_adjoint", "matched_r105_forward_adjoint"),
                     CONDITIONAL_DOSE_RUN: (PROJECTED_DIRECTION_RUN, "mixed_direction", "matched_r107_mixed_direction"),
                     SOLVER_PROBE_RUN: (OPERATOR_PROBE_RUN, "forward_adjoint", "matched_r105_forward_adjoint"),
                     SOURCE_SIGNAL_SOLVE_RUN: (OPERATOR_PROBE_RUN, "forward_adjoint", "matched_r105_forward_adjoint"),
                     SPECTRAL_RELIABILITY_RUN: (OPERATOR_PROBE_RUN, "forward_adjoint", "matched_r105_forward_adjoint"),
                     INNOVATION_GAIN_RUN: (OPERATOR_PROBE_RUN, "forward_adjoint", "matched_r105_forward_adjoint"),
                     PROXIMAL_GAIN_RUN: (INNOVATION_GAIN_RUN, None, "matched_r116_same_transform"),
                     GAIN_RESIDUAL_RUN: (PROXIMAL_GAIN_RUN, "framed_innovation", "matched_r117_framed"),
                     SOLVE_GRAM_RUN: (GAIN_RESIDUAL_RUN, "rhs_adjoint", "matched_r118_adjoint"),
                     ADAPTIVE_SOLVE_RUN: (SOLVE_GRAM_RUN, "gram_base", "matched_r120_base"),
                     TF_GAIN_RUN: (SOLVE_GRAM_RUN, "gram_base", "matched_r120_base"),
                     DELIVERED_GAIN_RUN: (TF_GAIN_RUN, "tf_real", "matched_r123_real"),
                     CONTEXT_SIGNAL_RUN: (DELIVERED_GAIN_RUN, "delivered_total", "matched_r125_total"),
                     CONTEXT_SCALE_RUN: (CONTEXT_SIGNAL_RUN, None, "matched_r127_same"),
                     RELAXATION_RUN: (CONTEXT_SCALE_RUN, "context_blind", "matched_r128_blind"),
                     RECEIVER_CONTEXT_RUN: (CONTEXT_SCALE_RUN, "context_blind", "matched_r128_blind"),
                     PRECISION_GAIN_RUN: (RECEIVER_CONTEXT_RUN, "receiver_coherent", "matched_r132_coherent"),
                     CANONICAL_PRIOR_RUN: (PRECISION_GAIN_RUN, "directional", "matched_r134_directional"),
                     BOUNDED_ACTIVATION_RUN: (CANONICAL_PRIOR_RUN, "canonical_prior", "matched_r138_canonical"),
                     JOINT_UPDATE_RUN: (BOUNDED_ACTIVATION_RUN, "radial", "matched_r142_radial"),
                     NATIVE_COORDINATE_RUN: (JOINT_UPDATE_RUN, "calibrated", "matched_r145_calibrated"),
                     PAIRED_INNOVATION_RUN: (JOINT_UPDATE_RUN, "fixed", "matched_r145_fixed"),
                     DELIVERED_TRAJECTORY_RUN: (PAIRED_INNOVATION_RUN, "peer_calibration", "matched_r153_peer"),
                     JOINT_DOSE_RUN: (DELIVERED_TRAJECTORY_RUN, "clean_solved", "matched_r155_clean_solved"),
                     FIRST_LOCAL_RUN: (JOINT_DOSE_RUN, "dose_source_calibrated", "matched_r157_source_calibrated"),
                     FIRST_MEASUREMENT_RUN: (STAGE_MEASUREMENT_RUN, "second_carried", "matched_r166_second_carried"),
                     R168_STUDENT_RUN: (FIRST_MEASUREMENT_RUN, "first_measured_sample", "matched_r170_first_sample"),
                     **{run: (JOINT_DOSE_RUN, "dose_source_calibrated", "matched_r157_source_calibrated")
                        for run in (STAGE_MEASUREMENT_RUN, *SIGNAL_GUARD_RUNS)}}
    matched_key = None
    if rt["run_id"] in matched_specs:
        matched_run, matched_arm, matched_key = matched_specs[rt["run_id"]]
        parent_rt, _, parent_root, parent_cfg = spec(project / "releases" / f"{matched_run}-release" / "runtime.json")
        state = read(parent_root / "state.json")
        if (state.get("status"), state.get("truth_last"), state.get("target_reads")) != ("SOURCE_SCORED", True, 0):
            raise ValueError("The preregistered action comparison requires the completed source-only matched run")
        for side, matrix in matrices.items():
            parent = frozen(parent_rt, project, parent_root, parent_cfg, side)
            if any(not np.array_equal(a, b) for a, b in zip(matrix[:3], parent[:3], strict=True)):
                raise ValueError("The matched control must use the same source V packet order")
            parent_arms = list(TRIALS[matched_run])
            matched_action[side] = {arm: parent[3][:, parent_arms.index(matched_arm or arm), READOUTS.index("final")]
                                    for arm in TRIALS[rt["run_id"]]}
            if rt["run_id"] in (FIRST_LOCAL_RUN, *STAGE_MEASUREMENT_RUNS, *SIGNAL_GUARD_RUNS):
                stage_mode = readouts(matched_run).index("stage1_solved_observed")
                matched_first[side] = parent[3][:, parent_arms.index(matched_arm), stage_mode]
    for side, (ids, rx, day, decisions, edits, old) in matrices.items():
        truth = source_truth(project, side, ids, rx)
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
                                                      results=evaluate(truth, rx, day, decisions, edits, old, cfg,
                                                                       TRIALS[rt["run_id"]],
                                                                       matched_action=matched_action.get(side),
                                                                       matched_key=matched_key, modes=readouts(rt["run_id"]),
                                                                       matched_first=matched_first.get(side),
                                                                        first_reference_key=(
                                                                            "first_stage_vs_r166_first_stage"
                                                                            if rt["run_id"] == FIRST_MEASUREMENT_RUN
                                                                            else "first_stage_vs_r157_first_stage"))))


def child(root, runtime, stage, side=None, arm=None, gpu=None):
    argv = [sys.executable, "-u", "-m", MODULE, stage, str(runtime)]
    folder = root
    if side is not None:
        argv.append(side)
        folder /= side
    if arm is not None:
        argv.append(arm)
        folder /= arm
    if gpu is not None:
        minimum = (8192 if read(runtime)["run_id"] in (LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TIMING_SCALE_RUN, TIMING_GRADIENT_RUN) and stage == "train" and side == "lora"
                   else shared.MIN_FREE_MIB[side])
        if shared.free_memory().get(gpu, 0) < minimum:
            raise RuntimeError(f"GPU {gpu} is below the registered {minimum} MiB free memory floor")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    with (folder / f"{stage}.log").open("x", encoding="utf-8") as log:
        worker = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", stage, side, arm, worker.pid, gpu, flush=True)
        if worker.wait():
            raise RuntimeError(f"Failed {stage} {side} {arm}. See {log.name}")


def wait_for_signal_guard_artifact(parent, proof, status):
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        try:
            if read(proof).get("status") == status:
                return
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        phase = read(parent / "state.json")["status"]
        if phase in ("TECHNICAL_FAILURE", "SOURCE_SCORED"):
            raise RuntimeError(f"Original signal guard run reached {phase} without {proof.name}")
        time.sleep(15.)
    raise TimeoutError(f"Original signal guard run has not yet produced {proof}")


def dispatch_signal_guard_recovery(runtime, rt, project, root, cfg):
    gpus = rt["gpus"]
    if set(gpus) != {"wisig"} or len(gpus["wisig"]) != 1:
        raise ValueError("This recovery owns only the missing WiSig projected training row")
    parent_rt, parent, parent_cfg = signal_guard_parent(project)
    if (parent / "wisig" / "signal_projected" / "train.log").exists():
        raise ValueError("The original WiSig projected row already started")
    gpu, = gpus["wisig"]
    root.mkdir()
    (root / "wisig" / "signal_projected").mkdir(parents=True)
    (root / "lora").mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0, reused_parent=SIGNAL_GUARD_RUN))
    try:
        child(root, runtime, "prepare", "wisig", gpu=gpu)
        child(root, runtime, "train", "wisig", "signal_projected", gpu)
        wait_for_signal_guard_artifact(parent, parent / "wisig" / "signal_matched_rms" / "fit.json", "WEIGHTS_FROZEN")
        child(root, runtime, "predict", "wisig", gpu=gpu)
        wait_for_signal_guard_artifact(parent, parent / "lora" / "prediction.json", "PREDICTIONS_FROZEN")
        frozen(parent_rt, project, parent, parent_cfg, "lora")
        frozen(rt, project, root, cfg, "wisig")
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0, reused_parent=SIGNAL_GUARD_RUN))
        child(root, runtime, "score")
    except (OSError, ValueError, RuntimeError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    results = {side: read(root / side / "source-scores.json")["results"] for side in shared.WIDTH}
    advance = [arm for arm in TRIALS[rt["run_id"]] if all(rows[arm]["passed"] for rows in results.values())]
    atomic(root / "state.json", dict(status="SOURCE_SCORED", advance=advance, truth_last=True, target_reads=0,
                                     reused_parent=SIGNAL_GUARD_RUN))


def dispatch(runtime):
    rt, project, root, cfg = spec(runtime)
    if rt["run_id"] == SIGNAL_GUARD_RECOVERY_RUN:
        dispatch_signal_guard_recovery(runtime, rt, project, root, cfg)
        return
    gpus = rt["gpus"]
    arms = TRIALS[rt["run_id"]]
    allowed_slots = (1, len(arms)) if rt["run_id"] == R168_STUDENT_RUN else (len(arms),)
    assigned = [card for cards in gpus.values() for card in cards]
    if (set(gpus) != set(shared.WIDTH) or any(len(cards) not in allowed_slots for cards in gpus.values())
            or len(set(assigned)) != len(assigned)):
        raise ValueError("Expected distinct registered GPU slots for the source runs")
    root.mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0, gpu_assignments=gpus))
    for side in gpus:
        for arm in arms:
            (root / side / arm).mkdir(parents=True)

    def side_queue(side, cards):
        child(root, runtime, "prepare", side, gpu=cards[0])
        if len(cards) == 1:
            for arm in arms:
                child(root, runtime, "train", side, arm, cards[0])
        else:
            with ThreadPoolExecutor(max_workers=len(cards)) as pool:
                jobs = [pool.submit(child, root, runtime, "train", side, arm, gpu) for arm, gpu in zip(arms, cards, strict=True)]
                for job in jobs:
                    job.result()
        child(root, runtime, "predict", side, gpu=cards[0])

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(side_queue, side, cards) for side, cards in gpus.items()]
            for job in jobs:
                job.result()
        for side in gpus:
            frozen(rt, project, root, cfg, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(root, runtime, "score")
    except (OSError, ValueError, RuntimeError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    results = {side: read(root / side / "source-scores.json")["results"] for side in gpus}
    advance = [arm for arm in arms if all(rows[arm]["passed"] for rows in results.values())]
    atomic(root / "state.json", dict(status="SOURCE_SCORED", advance=advance, truth_last=True, target_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    p = PurePosixPath(rt["project"])
    run = ctx.get("run_id", RUN)
    if run not in TRIALS:
        raise ValueError("Unknown Clean training recipe")
    rt.update(run_id=run, code_commit=release_commit(repo), runner=MODULE, fit_ref=FIT_REF, readout_ref=READOUT_REF,
              run_root=str(p / "runs" / run), release_root=str(p / "releases" / f"{run}-release"))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "prepare", "train", "predict", "score", "publish"):
        cli = subs.add_parser(action)
        if action == "publish":
            for arg in ("repo", "output", "context", "ssh-config"):
                cli.add_argument("--" + arg, type=Path, required=True)
        else:
            cli.add_argument("runtime", type=Path)
            if action in ("prepare", "train", "predict"):
                cli.add_argument("side", choices=tuple(shared.WIDTH))
            if action == "train":
                cli.add_argument("arm", choices=tuple(arm for variants in TRIALS.values() for arm in variants))
    options = vars(parser.parse_args())
    action = options.pop("action")
    dict(dispatch=dispatch, prepare=prepare, train=train, predict=predict, score=score, publish=publish)[action](**options)


if __name__ == "__main__":
    main()
