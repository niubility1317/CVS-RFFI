"""Sole launch owner. Each dependent job receives a new process and a private log."""
import os
import subprocess
import sys
import time
from pathlib import Path
from bindings import ARMS, ROOT, SIDES, save, read

CWD=Path(__file__).resolve().parent
MIN_FREE=12500


def available(min_free=MIN_FREE):
    info=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu,uuid",
        "--format=csv,noheader,nounits"],text=True)
    jobs=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,process_name",
        "--format=csv,noheader"],text=True).splitlines()
    cards=[]
    for row in info.splitlines():
        idx,mem,util,uid=[x.strip() for x in row.split(",")]
        busy=sum(j.startswith(uid) and "python" in j.lower() for j in jobs)
        if int(mem)>=min_free and busy<2:
            cards.append((int(util)//20,-int(mem),int(idx)))
    return [i for _,_,i in sorted(cards)]


def schedule(measurement=False):
    root=ROOT
    arms=ARMS
    min_free=MIN_FREE
    if measurement=="multi_direction":
        from multi_direction_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="multi_direction_run.py"
        min_free=10240
    elif measurement=="signed_replicas":
        from signed_replicas_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="signed_replicas_run.py"
        min_free=10240
    elif measurement=="signed_risk":
        from signed_risk_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="signed_risk_run.py"
        min_free=10240
    elif measurement=="action_replicas":
        from action_replicas_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="action_replicas_run.py"
        min_free=10240
    elif measurement=="branch_calibration":
        from branch_calibration_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="branch_calibration_run.py"
        min_free=6144
    elif measurement=="fingerprint_experts":
        from fingerprint_experts_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="fingerprint_experts_run.py"
        min_free=6144
    elif measurement=="dual_timescale":
        from dual_timescale_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="dual_timescale_run.py"
        min_free=6144
    elif measurement=="joint_outcomes":
        from joint_outcomes_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="joint_outcomes_run.py"
        min_free=6144
    elif measurement=="noise_review":
        from noise_review_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="noise_review_run.py"
        min_free=6144
    elif measurement=="path_contrast":
        from path_contrast_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="path_contrast_run.py"
        min_free=6144
    elif measurement=="event_replay":
        from event_replay_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="event_replay_run.py"
        min_free=6144
    elif measurement=="event_direction":
        from event_direction_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="event_direction_run.py"
        min_free=6144
    elif measurement=="value_fit":
        from value_fit_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="value_fit_run.py"
        min_free=6144
    elif measurement=="action_control":
        from action_control_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="action_control_run.py"
        min_free=6144
    elif measurement=="disagreement":
        from disagreement_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="disagreement_run.py"
        min_free=6144
    elif measurement=="counter_filter":
        from counter_filter_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="counter_filter_run.py"
        min_free=6144
    elif measurement=="balanced_modes":
        from balanced_modes_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="balanced_modes_run.py"
        min_free=6144
    elif measurement=="margin_release":
        from margin_release_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="margin_release_run.py"
        min_free=6144
    elif measurement=="conditional_residual":
        from conditional_residual_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="conditional_residual_run.py"
        min_free=6144
    elif measurement=="window_action":
        from window_action_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="window_action_run.py"
        min_free=6144
    elif measurement=="peak_margin":
        from peak_margin_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="peak_margin_run.py"
        min_free=6144
    elif measurement=="local_fusion":
        from local_fusion_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="local_fusion_run.py"
        min_free=6144
    elif measurement=="direct_paired":
        from direct_paired_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="direct_paired_run.py"
        min_free=6144
    elif measurement=="multi_reference":
        from multi_reference_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="multi_reference_run.py"
        min_free=6144
    elif measurement=="contrast_geometry":
        from contrast_geometry_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="contrast_geometry_run.py"
        min_free=6144
    elif measurement=="candidate_teacher":
        from candidate_teacher_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="candidate_teacher_run.py"
        min_free=6144
    elif measurement=="native_pair":
        from native_pair_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="native_pair_run.py"
        min_free=6144
    elif measurement=="reward_field":
        from reward_field_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="reward_field_run.py"
        min_free=6144
    elif measurement=="margin_components":
        from margin_components_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="margin_components_run.py"
        min_free=6144
    elif measurement=="complex_wave":
        from complex_wave_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="complex_wave_run.py"
        min_free=6144
    elif measurement=="dynamic_replay":
        from dynamic_replay_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="dynamic_replay_run.py"
        min_free=6144
    elif measurement=="raw_return":
        from raw_return_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="raw_return_run.py"
        min_free=6144
    elif measurement=="reference_trust":
        from reference_trust_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="reference_trust_run.py"
        min_free=6144
    elif measurement=="margin_transfer":
        from margin_transfer_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="margin_transfer_run.py"
        min_free=6144
    elif measurement=="edit_risk":
        from edit_risk_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="edit_risk_run.py"
        min_free=6144
    elif measurement=="detail_residual":
        from detail_residual_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="detail_residual_run.py"
        min_free=6144
    elif measurement=="noise_rotation":
        from noise_rotation_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="noise_rotation_run.py"
        min_free=6144
    elif measurement=="diversity_repeats":
        from diversity_repeats_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="diversity_repeats_run.py"
        min_free=6144
    elif measurement=="packet_diversity":
        from packet_diversity_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="packet_diversity_run.py"
        min_free=6144
    elif measurement=="anchor_state":
        from anchor_state_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="anchor_state_run.py"
        min_free=6144
    elif measurement=="switch_cost":
        from switch_cost_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="switch_cost_run.py"
        min_free=6144
    elif measurement=="twin_repeats":
        from twin_repeats_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="twin_repeats_run.py"
        min_free=6144
    elif measurement=="twin_policy":
        from twin_policy_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="twin_policy_run.py"
        min_free=6144
    elif measurement=="group_protection":
        from group_protection_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="group_protection_run.py"
        min_free=6144
    elif measurement=="joint_response":
        from joint_response_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="joint_response_run.py"
        min_free=6144
    elif measurement=="replay_correction":
        from replay_correction_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="replay_correction_run.py"
        min_free=6144
    elif measurement=="paired_ranking":
        from paired_ranking_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="paired_ranking_run.py"
        min_free=6144
    elif measurement=="step_response":
        from step_response_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="step_response_run.py"
        min_free=6144
    elif measurement=="equal_amplitude":
        from equal_amplitude_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="equal_amplitude_run.py"
        min_free=8192
    elif measurement=="native_detail":
        from native_detail_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="native_detail_run.py"
        min_free=8192
    elif measurement=="common_repair":
        from common_repair_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="common_repair_run.py"
        min_free=10240
    elif measurement=="receiver_risk":
        from receiver_risk_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="receiver_risk_run.py"
        min_free=10240
    elif measurement=="independent_harm":
        from independent_harm_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="independent_harm_run.py"
        min_free=10240
    elif measurement=="feature_rank":
        from feature_rank_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="feature_rank_run.py"
        min_free=10240
    elif measurement=="relative_action":
        from relative_action_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="relative_action_run.py"
        min_free=10240
    elif measurement=="expected_utility":
        from expected_utility_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="expected_utility_run.py"
        min_free=10240
    elif measurement=="step_choice":
        from step_choice_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="step_choice_run.py"
        min_free=10240
    elif measurement=="action_value":
        from action_value_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="action_value_run.py"
        min_free=10240
    elif measurement=="direction_replicas":
        from direction_replicas_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="direction_replicas_run.py"
        min_free=10240
    elif measurement=="direction_student":
        from direction_student_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="direction_student_run.py"
        min_free=10240
    elif measurement=="direction_access":
        from direction_access import RUN, SCENES
        arms=()
        root=ROOT.parent/RUN
        runner="direction_access.py"
        min_free=10240
    elif measurement=="identity_direction":
        from identity_direction import RUN, SCENES
        arms=()
        root=ROOT.parent/RUN
        runner="identity_direction.py"
        min_free=10240
    elif measurement=="identity_priority":
        from identity_priority_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="identity_priority_run.py"
        min_free=10240
    elif measurement=="identity_repair":
        from identity_repair_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="identity_repair_run.py"
        min_free=10240
    elif measurement=="noise_response":
        from noise_response_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="noise_response_run.py"
        min_free=9600
    elif measurement=="noise_reentry":
        from noise_reentry_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="noise_reentry_run.py"
        min_free=7800
    elif measurement=="sample_replicas":
        from sample_replicas_run import RUN, ARMS as arms, SHARDS, first as group_lead, SEEDS as paired_seeds
        root=ROOT.parent/RUN
        runner="sample_replicas_run.py"
        min_free=9600
    elif measurement=="sample_field":
        from sample_field_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="sample_field_run.py"
        min_free=9600
    elif measurement=="branch_replicas":
        from branch_replicas_run import RUN, ARMS as arms, SHARDS, first as group_lead, SEEDS as paired_seeds
        root=ROOT.parent/RUN
        runner="branch_replicas_run.py"
        min_free=7800
    elif measurement=="branch_impact":
        from branch_impact_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="branch_impact_run.py"
        min_free=7800
    elif measurement=="motion_twins":
        from motion_twins_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="motion_twins_run.py"
        min_free=7800
    elif measurement=="motion_field":
        from motion_field_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="motion_field_run.py"
        min_free=7800
    elif measurement=="coordinate_seeds":
        from coordinate_seeds_run import RUN, ARMS as arms, FITS, first as group_lead
        root=ROOT.parent/RUN
        runner="coordinate_seeds_run.py"
        min_free=7800
    elif measurement=="coordinate_fusion":
        from coordinate_fusion_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="coordinate_fusion_run.py"
        min_free=7800
    elif measurement=="step_replay":
        from step_replay_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="step_replay_run.py"
        min_free=7800
    elif measurement=="local_step":
        from local_step_run import RUN, ARMS as arms, SHARDS, first as group_lead
        root=ROOT.parent/RUN
        runner="local_step_run.py"
        min_free=7800
    elif measurement=="path_replay":
        from path_replay_run import RUN, ARMS as arms, SHARDS
        root=ROOT.parent/RUN
        runner="path_replay_run.py"
        min_free=7800
    elif measurement=="fingerprint_preserve":
        from fingerprint_preserve_run import RUN, ARMS as arms, SHARDS
        root=ROOT.parent/RUN
        runner="fingerprint_preserve_run.py"
        min_free=7800
    elif measurement=="rank_repeats":
        from rank_repeats_run import RUN, ARMS as arms, first as group_lead
        root=ROOT.parent/RUN
        runner="rank_repeats_run.py"
        min_free=7800
    elif measurement=="pair_rank":
        from pair_rank_run import RUN, ARMS as arms, origin
        root=ROOT.parent/RUN
        runner="pair_rank_run.py"
        min_free=7800
    elif measurement=="candidate_benefit":
        from candidate_benefit_run import RUN, ARMS as arms, SHARDS, origin
        root=ROOT.parent/RUN
        runner="candidate_benefit_run.py"
        min_free=7800
    elif measurement=="twin_residual":
        from twin_residual_run import RUN, ARMS as arms, SHARDS
        root=ROOT.parent/RUN
        runner="twin_residual_run.py"
        min_free=7800
    elif measurement=="temporal_repeats":
        from temporal_repeats_run import RUN, ARMS as arms, origin
        root=ROOT.parent/RUN
        runner="temporal_repeats_run.py"
        min_free=5400
    elif measurement=="temporal_critic":
        from temporal_critic_run import RUN, ARMS as arms, SHARDS, origin
        root=ROOT.parent/RUN
        runner="temporal_critic_run.py"
        min_free=5400
    elif measurement=="repeated_benefit":
        from repeated_benefit_run import RUN, ARMS as arms, SHARDS, design
        root=ROOT.parent/RUN
        runner="repeated_benefit_run.py"
        min_free=5400
    elif measurement=="supported_repeats":
        from supported_repeats_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="supported_repeats_run.py"
        min_free=8500
    elif measurement=="supported_repair":
        from supported_repair_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="supported_repair_run.py"
        min_free=8500
    elif measurement=="action_surface":
        from action_surface_run import RUN, ARMS as arms, SHARDS
        root=ROOT.parent/RUN
        runner="action_surface_run.py"
        min_free=9100
    elif measurement=="period_detail":
        from period_detail_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="period_detail_run.py"
        min_free=9800
    elif measurement=="band_space":
        from band_space_run import RUN, ARMS as arms, SHARDS
        root=ROOT.parent/RUN
        runner="band_space_run.py"
        min_free=9000
    elif measurement=="risk_field":
        from risk_field_run import RUN, ARMS as arms, SHARDS
        root=ROOT.parent/RUN
        runner="risk_field_run.py"
        min_free=7800
    elif measurement=="packet_metric":
        from packet_metric_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="packet_metric_run.py"
        min_free=9000
    elif measurement=="coherent_consensus":
        from coherent_consensus_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="coherent_consensus_run.py"
        min_free=7800
    elif measurement=="coherent_modes":
        from coherent_modes_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="coherent_modes_run.py"
        min_free=7800
    elif measurement=="wave_consistency":
        from wave_consistency_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="wave_consistency_run.py"
        min_free=7800
    elif measurement=="cycle_posterior":
        from cycle_posterior_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="cycle_posterior_run.py"
        min_free=7800
    elif measurement=="joint_residual":
        from joint_residual_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="joint_residual_run.py"
        min_free=7800
    elif measurement=="locked_factorial":
        from locked_factorial_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="locked_factorial_run.py"
        min_free=7800
    elif measurement=="frozen_guide":
        from frozen_guide_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="frozen_guide_run.py"
        min_free=7800
    elif measurement=="unified_g":
        from unified_g_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="unified_g_run.py"
        min_free=7800
    elif measurement=="local_anchor":
        from local_anchor_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="local_anchor_run.py"
        min_free=7800
    elif measurement=="mixed_reader":
        from mixed_reader_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="mixed_reader_run.py"
        min_free=7800
    elif measurement=="local_seed":
        from local_seed_run import RUN, ARMS as arms, pairing
        root=ROOT.parent/RUN
        runner="local_seed_run.py"
        min_free=7800
    elif measurement=="noise_action":
        from noise_action_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="noise_action_run.py"
        min_free=7800
    elif measurement=="local_replay":
        from local_replay_run import RUN, ARMS as arms, STREAMS, stream
        root=ROOT.parent/RUN
        runner="local_replay_run.py"
        min_free=7800
    elif measurement=="cross_replay":
        from cross_replay_run import RUN, ARMS as arms, STREAMS, stream
        root=ROOT.parent/RUN
        runner="cross_replay_run.py"
        min_free=7800
    elif measurement=="centered":
        from centered_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="centered_run.py"
        min_free=7800
    elif measurement=="replay_student":
        from replay_student_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="replay_student_run.py"
        min_free=7800
    elif measurement=="physical_rank":
        from physical_rank_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="physical_rank_run.py"
        min_free=7800
    elif measurement=="student":
        from student_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="student_run.py"
        min_free=7800
    elif measurement=="branch":
        from branch_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="branch_run.py"
        min_free=7800
    elif measurement=="gain_repeats":
        from gain_repeats_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="gain_repeats_run.py"
        min_free=7800
    elif measurement=="gain_anchor":
        from gain_anchor_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="gain_anchor_run.py"
        min_free=7800
    elif measurement=="action_seeds":
        from action_seeds_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="action_seeds_run.py"
        min_free=7800
    elif measurement=="action":
        from action_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="action_run.py"
        min_free=7800
    elif measurement=="observable_seeds":
        from observable_seeds_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="observable_seeds_run.py"
        min_free=7800
    elif measurement=="observable":
        from observable_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="observable_run.py"
        min_free=7800
    elif measurement=="rx_finish":
        from rx_finish import RUN, ARMS as arms, JOINT_ARMS, independent
        root=ROOT.parent/RUN
        runner="rx_finish.py"
        min_free=6300
    elif measurement=="rx_bound":
        from rx_run import RUN, ARMS as arms, RX_BASE, JOINT_ARMS
        root=ROOT.parent/RUN
        runner="rx_run.py"
        min_free=6300
    elif measurement=="aligned_joint":
        from aligned_joint_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="aligned_joint_run.py"
        min_free=6300
    elif measurement=="efficient_completion":
        from efficient_completion_run import RUN, ARMS as arms, RETRY, ROWS
        root=ROOT.parent/RUN
        runner="efficient_completion_run.py"
        min_free=7200
    elif measurement=="joint_n5":
        from joint_n5_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="joint_n5_run.py"
        min_free=8500
    elif measurement=="path_n5":
        from path_n5 import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="path_n5_run.py"
        min_free=8500
    elif measurement=="efficient":
        from efficient_run import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="efficient_run.py"
        min_free=7200
    elif measurement=="medium_completion":
        from medium_completion_run import RUN, ARMS as arms, RETRY, ROWS
        root=ROOT.parent/RUN
        runner="medium_completion_run.py"
        min_free=6500
    elif measurement=="paired_medium":
        from paired_medium import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="paired_medium_run.py"
        min_free=6500
    elif measurement=="graph_completion":
        from graph_completion_run import RUN, ARMS as arms, RETRY
        root=ROOT.parent/RUN
        runner="graph_completion_run.py"
        min_free=6500
    elif measurement=="medium":
        from medium import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="medium_run.py"
        min_free=7200
    elif measurement=="local_grid":
        from local_grid import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="local_grid_run.py"
        min_free=5400
    elif measurement=="guided_cal":
        from guided_cal import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="guided_cal_run.py"
        min_free=6000
    elif measurement=="calibration":
        from calibration import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="calibration_run.py"
        min_free=6500
    elif measurement=="graph_fit":
        from graph_fit import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="graph_fit_run.py"
        min_free=9500
    elif measurement=="stagewise":
        from stagewise import RUN, ARMS as arms, EARLY
        root=ROOT.parent/RUN
        runner="stagewise_run.py"
        min_free=9500
    elif measurement=="grid_seeds":
        from grid_seeds import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="grid_seeds_run.py"
        min_free=9500
    elif measurement=="screen":
        from screen import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="screen_run.py"
        min_free=9500
    elif measurement=="many":
        from many import RUN, ARMS as arms, EXPANDED
        root=ROOT.parent/RUN
        runner="many_run.py"
        min_free=9500
    elif measurement=="profile_spectrum":
        from profile_spectrum import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="profile_spectrum_run.py"
    elif measurement=="paired_spectral":
        from paired_spectral import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="paired_spectral_run.py"
    elif measurement=="spectral":
        from spectral import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="spectral_run.py"
    elif measurement=="recovery":
        from recovery import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="recovery_run.py"
    elif measurement=="intervention":
        from intervention import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="intervention_run.py"
    elif measurement=="replication":
        from replication import RUN, ARMS as arms, base_row
        root=ROOT.parent/RUN
        runner="replication_run.py"
    elif measurement=="dual":
        from dual import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="dual_run.py"
    elif measurement=="conditional":
        from conditional import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="conditional_run.py"
    elif measurement=="aperture":
        from aperture import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="aperture_run.py"
    elif measurement=="repeat":
        from repeat_fusion import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="repeat_run.py"
    elif measurement=="noise":
        from paired_noise import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="noise_run.py"
    elif measurement=="refinement":
        from refinement import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="refine_run.py"
    elif measurement:
        from measurement import RUN, ARMS as arms
        root=ROOT.parent/RUN
        runner="measure_run.py"
    root.mkdir(exist_ok=False)
    logs=root/"logs"
    logs.mkdir()
    queue=[]
    sides=("lora",) if measurement=="graph_completion" else SIDES
    if measurement in ("aligned_joint","rx_bound","rx_finish"):
        sides=("wisig",)
    for side in (reversed(sides) if measurement else sides):
        (root/side).mkdir()
        for dest in arms:
            (root/side/dest).mkdir()
        def add(kind,script,args,needs,artifact,gpu=True):
            queue.append((side+"-"+kind,script,[*args,side],[side+"-"+n for n in needs],
                          root/side/artifact if artifact else None,gpu))
        if measurement:
            if measurement=="rx_bound":
                add("build",runner,["build"],[],"bank.json",gpu=False)
                add("smoke",runner,["smoke"],["build"],None)
            else:
                add("smoke",runner,["smoke"],[],None)
            if measurement in ("identity_direction","direction_access"):
                for scene in SCENES:
                    add(scene,runner,[scene],["smoke"],scene+".json")
                continue
            if measurement=="local_replay" or (measurement=="cross_replay" and side=="wisig"):
                for draw in STREAMS:
                    add(draw,runner,[draw],["smoke"],draw+".pt")
            if measurement=="replay_student":
                from replay_student_run import STRATEGIES, strategy
                for draw in STRATEGIES:
                    add(draw,runner,[draw],["smoke"],draw+".pt")
            if measurement in ("risk_field","band_space","action_surface","repeated_benefit","temporal_critic","twin_residual","candidate_benefit","fingerprint_preserve","path_replay","local_step","step_replay","motion_field","branch_impact","sample_field","noise_response","identity_repair","direction_student","action_value","step_choice","relative_action","feature_rank","native_detail","step_response","joint_response","twin_policy","switch_cost","packet_diversity","noise_rotation","detail_residual","edit_risk","margin_transfer","reference_trust","raw_return","dynamic_replay","complex_wave","multi_reference","direct_paired"):
                for i in range(SHARDS):
                    name=f"shard{i}"
                    add(name,runner,[name],["smoke"],name+".pt",gpu=measurement!="path_replay")
            if measurement=="student":
                add("prepare",runner,["prepare"],["smoke"],"source.pt")
            if measurement=="many":
                add("expand",runner,["expand"],["smoke"],"many.json",gpu=False)
            if measurement=="coordinate_seeds":
                for fit in FITS:
                    (root/side/fit).mkdir()
                    queue.append((f"{side}-fit-{fit}",runner,["fit",side,fit],[side+"-smoke"],
                                  root/side/fit/"frozen.json",True))
            if measurement in ("branch_replicas","sample_replicas"):
                for suffix in paired_seeds:
                    for i in range(SHARDS):
                        name=f"shard{suffix}{i}"
                        add(name,runner,[name],["smoke"],name+".pt")
            if measurement in ("noise_review","path_contrast","event_replay","event_direction","value_fit","action_control","disagreement","counter_filter","balanced_modes","margin_release","conditional_residual","window_action","peak_margin","local_fusion","direct_paired","multi_reference","contrast_geometry","candidate_teacher","native_pair","reward_field","margin_components","complex_wave","dual_timescale","dynamic_replay","joint_outcomes","raw_return","reference_trust","margin_transfer","fingerprint_experts","edit_risk","detail_residual","branch_calibration","noise_rotation","diversity_repeats","packet_diversity","anchor_state","switch_cost","twin_repeats","twin_policy","group_protection","joint_response","replay_correction","paired_ranking","step_response","equal_amplitude","native_detail","common_repair","receiver_risk","independent_harm","feature_rank","relative_action","expected_utility","step_choice","multi_direction","signed_replicas","signed_risk","action_replicas","action_value","direction_replicas","direction_student","identity_priority","identity_repair","noise_response","noise_reentry","sample_replicas","sample_field","branch_replicas","branch_impact","motion_twins","motion_field","rank_repeats","local_step","step_replay","coordinate_fusion","coordinate_seeds"):
                deps=([f"{side}-shard{i}" for i in range(SHARDS)] if measurement in ("local_step","step_replay","motion_field","branch_impact","sample_field","noise_response","identity_repair","direction_student","action_value","step_choice","relative_action","feature_rank","native_detail","step_response","joint_response","twin_policy","switch_cost","packet_diversity","noise_rotation","detail_residual","edit_risk","margin_transfer","reference_trust","raw_return","dynamic_replay","complex_wave","multi_reference","direct_paired") else [side+"-smoke"])
                for arm in reversed(arms):
                    lead=group_lead(arm)
                    if measurement in ("branch_replicas","sample_replicas"):
                        deps=[f"{side}-shard{lead[-1]}{i}" for i in range(SHARDS)]
                    if measurement=="coordinate_seeds":
                        deps=[f"{side}-fit-{k}" for k in FITS if k[-1]==lead[-1]]
                    operation="bind" if measurement in ("branch_calibration","coordinate_fusion","coordinate_seeds","noise_reentry","equal_amplitude") else "train"
                    train=f"{side}-{operation}-{lead}"
                    pred=f"{side}-predict-{lead}"
                    if arm==lead:
                        queue.append((train,runner,[operation,side,lead],deps,root/side/lead/"frozen.json",operation!="bind"))
                        queue.append((pred,runner,["predict",side,lead],[train],root/side/lead/"complete.json",True))
                    if side=="wisig":
                        queue.append((f"{side}-score-{arm}",runner,["score",side,arm],[pred],root/side/arm/"metrics.json",False))
                continue
            for arm in reversed(arms):
                if measurement in ("medium_completion","efficient_completion") and (side,arm) not in ROWS:
                    continue
                previous=side+("-prepare" if measurement=="student" else "-smoke")
                if measurement=="local_replay" or (measurement=="cross_replay" and side=="wisig"):
                    previous=side+"-"+stream(arm)
                if measurement=="replay_student":
                    previous=side+"-"+strategy(arm)
                if measurement=="rx_finish" and arm in JOINT_ARMS:
                    previous=side+"-train-Z0"
                if measurement=="rx_bound" and arm not in RX_BASE:
                    previous=side+("-train-Z0" if arm in JOINT_ARMS else "-train-RX3")
                if measurement=="many" and arm in EXPANDED:
                    previous=side+"-expand"
                if measurement=="stagewise" and arm in EARLY:
                    previous=side+"-train-G0"
                if measurement=="replication" and arm!=base_row(arm):
                    previous=side+"-train-"+base_row(arm)
                for stage,artifact in (("train","frozen.json"),("predict","complete.json"),("score","metrics.json")):
                    if measurement=="rx_finish" and arm=="RX3" and stage!="score":
                        continue
                    if measurement in ("medium_completion","efficient_completion") and stage=="train" and (side,arm)!=RETRY:
                        continue
                    if measurement=="graph_completion" and stage=="train" and arm!=RETRY:
                        continue
                    if measurement in ("calibration","local_grid","coherent_consensus") and stage=="train":
                        continue
                    if stage=="score" and side=="lora":
                        continue
                    key=f"{side}-{stage}-{arm}"
                    needs=[previous]
                    if measurement in ("risk_field","band_space","action_surface","twin_residual","fingerprint_preserve","path_replay") and stage=="train":
                        needs=[f"{side}-shard{i}" for i in range(SHARDS)]
                    if measurement=="pair_rank" and stage=="train" and origin(arm)!=arm:
                        needs=[f"{side}-train-{origin(arm)}"]
                    if measurement=="candidate_benefit" and stage=="train":
                        needs=([f"{side}-shard{i}" for i in range(SHARDS)] if origin(arm)==arm
                               else [f"{side}-train-{origin(arm)}"])
                    if measurement=="repeated_benefit" and stage=="train" and design(arm)[0]:
                        needs=[f"{side}-shard{i}" for i in range(SHARDS)]
                    if measurement=="temporal_repeats" and stage=="train":
                        if origin(arm)!=arm and not origin(arm).startswith("PV1"):
                            needs=[f"{side}-train-{origin(arm)}"]
                    if measurement=="temporal_critic" and stage=="train":
                        if origin(arm)==arm:
                            needs=[f"{side}-shard{i}" for i in range(SHARDS)]
                        elif origin(arm)!="PV1":
                            needs=[f"{side}-train-{origin(arm)}"]
                    if measurement=="local_seed" and stage=="predict" and pairing(arm)[0]!="RS5":
                        needs.append(side+"-train-"+pairing(arm)[2])
                    queue.append((key,runner,[stage,side,arm],needs,
                                  root/side/arm/artifact,stage!="score"))
                    previous=key
            continue
        add("smoke","fit.py",["smoke"],[],None)
        for arm in ARMS:
            if side=="lora":
                add(arm,"fit.py",[arm],["smoke"],arm+"/frozen.json")
            dependency=arm if side=="lora" else "smoke"
            queue.append((side+"-predict-"+arm,"predict.py",[side,arm],[side+"-"+dependency],
                          root/side/arm/"complete.json",True))
            if side=="wisig":
                queue.append((side+"-score-"+arm,"score.py",[side,arm],[side+"-predict-"+arm],
                              root/side/arm/"metrics.json",False))
    running={}
    done=set()
    failed={}
    while queue or running:
        for key,(proc,gpu,output,log) in list(running.items()):
            rc=proc.poll()
            if rc is None:
                continue
            log.close()
            del running[key]
            ok=rc==0 and (output.is_file() if output else
                          "REAL_CHECKPOINT_NO_QUERY_PASS" in Path(log.name).read_text())
            if ok:
                done.add(key)
            else:
                failed[key]=rc
            print("END",key,"PASS" if ok else "FAILED",rc,flush=True)
        ready=[j for j in queue if set(j[3])<=done]
        if not failed and ready:
            ready.sort(key=lambda j:0 if "-score-" in j[0] or "-predict-" in j[0] else 1)
            for job in ready:
                key,script,args,need,output,needs_gpu=job
                gpu=None
                if measurement=="rx_finish" and "-train-" in key and not independent(args[-1]):
                    continue
                if needs_gpu:
                    used={e[1] for e in running.values()}
                    choice=[x for x in available(min_free) if x not in used]
                    if measurement=="graph_completion":
                        choice=[card for card in choice if card!=1]
                    if measurement in ("medium_completion","efficient_completion","rx_bound"):
                        choice=[card for card in choice if card not in (1,6)]
                    if not choice:
                        continue
                    gpu=choice[0]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
                         OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
                log=(logs/(key+".log")).open("xb")
                proc=subprocess.Popen([sys.executable,"-Bu",script,*args],cwd=CWD,env=env,
                                      stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                queue.remove(job)
                running[key]=(proc,gpu,output,log)
                print("START",key,"pid",proc.pid,"gpu",gpu,"min_free",min_free,flush=True)
        state=dict(pid=os.getpid(),running={k:[v[0].pid,v[1]] for k,v in running.items()},
                   done=sorted(done),failed=failed,pending=[t[0] for t in queue])
        save(root/"state.tmp",state)
        (root/"state.tmp").replace(root/"state.json")
        if failed and not running:
            break
        if running or queue:
            time.sleep(60 if measurement and measurement not in ("cross_replay","noise_action","local_replay","local_seed","mixed_reader","local_anchor","unified_g","frozen_guide","locked_factorial","joint_residual","cycle_posterior","wave_consistency","coherent_modes","coherent_consensus","packet_metric","risk_field","period_detail","band_space","action_surface","supported_repair","supported_repeats","repeated_benefit","temporal_critic","temporal_repeats","twin_residual","candidate_benefit","pair_rank","rank_repeats","fingerprint_preserve","path_replay","local_step","step_replay","coordinate_fusion","coordinate_seeds","motion_field","motion_twins","branch_impact","branch_replicas","sample_field","sample_replicas","noise_reentry","noise_response","identity_repair","identity_priority","identity_direction","direction_student","direction_replicas","action_value","action_replicas","signed_risk","signed_replicas","multi_direction","direction_access","step_choice","expected_utility","relative_action","feature_rank","independent_harm","receiver_risk","common_repair","native_detail","equal_amplitude","step_response","paired_ranking","replay_correction","joint_response","group_protection","twin_policy","twin_repeats","switch_cost","anchor_state","packet_diversity","diversity_repeats","noise_rotation","branch_calibration","detail_residual","edit_risk","fingerprint_experts","margin_transfer","reference_trust","raw_return","joint_outcomes","dynamic_replay","dual_timescale","complex_wave","margin_components","reward_field","native_pair","candidate_teacher","contrast_geometry","multi_reference","direct_paired","local_fusion","peak_margin","window_action","conditional_residual","margin_release","balanced_modes","counter_filter","disagreement","action_control","value_fit","event_direction","event_replay","path_contrast","noise_review") and not any(k.endswith("-smoke") for k in running) else 12)
    if failed:
        raise RuntimeError(str(failed))
    save(root/"remote_complete.json",state)
    print("REMOTE_COMPLETE",flush=True)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["measurement"],["refinement"],["noise"],["repeat"],["aperture"],["conditional"],["dual"],["replication"],["intervention"],["recovery"],["spectral"],["paired_spectral"],["profile_spectrum"],["many"],["screen"],["grid_seeds"],["stagewise"],["graph_fit"],["calibration"],["guided_cal"],["local_grid"],["medium"],["graph_completion"],["paired_medium"],["medium_completion"],["efficient"],["path_n5"],["joint_n5"],["efficient_completion"],["aligned_joint"],["rx_bound"],["rx_finish"],["observable"],["observable_seeds"],["action"],["action_seeds"],["gain_anchor"],["gain_repeats"],["branch"],["student"],["physical_rank"],["replay_student"],["centered"],["cross_replay"],["noise_action"],["local_replay"],["local_seed"],["mixed_reader"],["local_anchor"],["unified_g"],["frozen_guide"],["locked_factorial"],["joint_residual"],["cycle_posterior"],["wave_consistency"],["coherent_modes"],["coherent_consensus"],["packet_metric"],["risk_field"],["period_detail"],["band_space"],["action_surface"],["supported_repair"],["supported_repeats"],["repeated_benefit"],["temporal_critic"],["temporal_repeats"],["twin_residual"],["candidate_benefit"],["pair_rank"],["rank_repeats"],["fingerprint_preserve"],["path_replay"],["local_step"],["step_replay"],["coordinate_fusion"],["coordinate_seeds"],["motion_field"],["motion_twins"],["branch_impact"],["branch_replicas"],["sample_field"],["sample_replicas"],["noise_reentry"],["noise_response"],["identity_repair"],["identity_priority"],["identity_direction"],["direction_student"],["direction_replicas"],["action_value"],["action_replicas"],["signed_risk"],["signed_replicas"],["multi_direction"],["direction_access"],["step_choice"],["expected_utility"],["relative_action"],["feature_rank"],["independent_harm"],["receiver_risk"],["common_repair"],["native_detail"],["equal_amplitude"],["step_response"],["paired_ranking"],["replay_correction"],["joint_response"],["group_protection"],["twin_policy"],["twin_repeats"],["switch_cost"],["anchor_state"],["packet_diversity"],["diversity_repeats"],["noise_rotation"],["branch_calibration"],["detail_residual"],["edit_risk"],["fingerprint_experts"],["margin_transfer"],["reference_trust"],["raw_return"],["joint_outcomes"],["dynamic_replay"],["dual_timescale"],["complex_wave"],["margin_components"],["reward_field"],["native_pair"],["candidate_teacher"],["contrast_geometry"],["multi_reference"],["direct_paired"],["local_fusion"],["peak_margin"],["window_action"],["conditional_residual"],["margin_release"],["balanced_modes"],["counter_filter"],["disagreement"],["action_control"],["value_fit"],["event_direction"],["event_replay"],["path_contrast"],["noise_review"]):
        raise ValueError(sys.argv[1:])
    schedule(sys.argv[1] if len(sys.argv)>1 else False)
