#!/usr/bin/env bash
set -euo pipefail
project=$1
out=$2
phase=$3
wisig_gpu=${4:-4}
lora_gpu=${5:-2}
extra=("${@:6}")
side_list=(wisig lora)
if [[ "$phase" = native_rebuild && "${extra[0]:-}" = --wisig-replay ]]; then side_list=(wisig); fi
if [[ "$phase" = upstream_repeat ]]; then side_list=(wisig); fi
if [[ "$phase" = stage_reference_audit ]]; then side_list=(wisig); fi
if [[ "$phase" = group_source_v && -n "${PAWR_GROUP_V_SIDE:-}" ]]; then
    [[ $PAWR_GROUP_V_SIDE = wisig || $PAWR_GROUP_V_SIDE = lora ]]
    side_list=("$PAWR_GROUP_V_SIDE")
fi
if [[ "$phase" = frozen_adoption && -n "${PAWR_FROZEN_ADOPTION_SIDE:-}" ]]; then
    [[ $PAWR_FROZEN_ADOPTION_SIDE = wisig || $PAWR_FROZEN_ADOPTION_SIDE = lora ]]
    side_list=("$PAWR_FROZEN_ADOPTION_SIDE")
fi
if [[ "$phase" = branch_residual && "${extra[0]:-}" = --reuse-source-fit ]]; then
    side_list=(lora)
fi
release=$(cd "$(dirname "$0")/../.." && pwd)
py=/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python
entry=$release/experiments/pamf_lora_main/pawr_split_launch.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=
for name in cvs_F_supcon50_clean_20261016_r02 cvs_SIGTIME_RDrop_AF50_20261015_r02 \
  cvs_SIGTIME_t2_locked_tailavg_sourcefold_20261015_r01 cvs_SIGTIME_evidence_responsibility_train20_20261015_r02 \
  pamf_stage2_inference_20261021_r01; do
    dir=$project/releases/$name
    PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$dir:$dir/code"
done
[[ $phase = audit || $phase = train || $phase = opportunity || $phase = shortlist || $phase = equal_dose || $phase = dose_mix || $phase = stage_dose || $phase = window_margin || $phase = clean_projection || $phase = margin_direction || $phase = group_response || $phase = raw_group_response || $phase = group_source_v || $phase = group_risk || $phase = robust_direction || $phase = unique_donor || $phase = frozen_adoption || $phase = frozen_adoption_v || $phase = crossfit_reference || $phase = reference_switch || $phase = donor_fusion || $phase = donor_dose_profile || $phase = donor_cg || $phase = packet_opportunity || $phase = symmetric_innovation || $phase = branch_residual || $phase = guided_branch || $phase = ratio_fusion || $phase = window_allocation || $phase = window_policy || $phase = marginal_fusion || $phase = stage_transport || $phase = stage_selector || $phase = stage_reference_audit || $phase = stage_advantage || $phase = stage_dose_audit || $phase = stage_dose_policy || $phase = native_branch_refine || $phase = local_direction_refine || $phase = window_mixture || $phase = residual_route || $phase = component_transfer || $phase = anchored_turn || $phase = paired_geometry || $phase = endpoint_transport || $phase = branch_utility || $phase = branch_marginal || $phase = local_patch || $phase = axis_repeat || $phase = cross_window || $phase = paired_targets || $phase = weighted_measurement || $phase = conditional_measurement || $phase = physical_response || $phase = upstream_consensus || $phase = upstream_repeat || $phase = orthogonal_evidence || $phase = native_rebuild || $phase = timing_recovery || $phase = weak_transfer || $phase = rotated_basis || $phase = peer_repeat || $phase = balanced_peer || $phase = dose_reversal || $phase = frozen_components || $phase = separate_utilities || $phase = joint_waveform || $phase = frame_transfer || $phase = signed_frames || $phase = complementary_envelope || $phase = conditional_response || $phase = effect_learning || $phase = protected_operators || $phase = nested_response || $phase = innovation_tilt || $phase = tilt_replication || $phase = repeated_risk || $phase = tangent_residual || $phase = separated_fields || $phase = directional_dose || $phase = residual_roles || $phase = continuous_margins || $phase = crossfit_fields || $phase = moment_inversion || $phase = phase_cycle || $phase = coupled_operators || $phase = role_contrast || $phase = dose_equations || $phase = orthogonal_dose || $phase = base_withdrawal || $phase = orthogonal_shape || $phase = signed_response || $phase = probe_transfer || $phase = output_reversal || $phase = packet_projection || $phase = coded_segments || $phase = sign_location || $phase = private_directions || $phase = branch_bending || $phase = factorial_risk || $phase = adapter_swap || $phase = carrier_frames || $phase = frame_axes || $phase = crossed_frames || $phase = direct_inverse || $phase = forward_cg || $phase = branch_subspace || $phase = local_tangents || $phase = symmetry ]]
run() {
    local stage=$1 side=$2
    shift 2
    "$py" -u "$entry" "pawr_split_$phase" "$project" "$stage" "$side" "$project" "$out" "$@" "${extra[@]}"
}

worker() {
    local side=$1 gpu=$2 panel i
    export CUDA_VISIBLE_DEVICES=$gpu
    if [[ "$phase" = audit ]]; then
        for panel in hold0 hold1; do
            run predict "$side" --panel "$panel" > "$out/$side/predict-$panel.log" 2>&1
        done
    else
        if [[ "$phase" != equal_dose && "$phase" != group_source_v && "$phase" != frozen_adoption_v ]]; then
            run fit "$side" > "$out/$side/fit.log" 2>&1
        fi
        for ((i=0;i<180;i++)); do
            if grep -qsx "PAWR_SPLIT_HELD_READY $side" "$out/$side/prepare.log"; then break; fi
            sleep 4
        done
        grep -qsx "PAWR_SPLIT_HELD_READY $side" "$out/$side/prepare.log"
        for panel in hold0 hold1; do
            run predict "$side" --panel "$panel" > "$out/$side/predict-$panel.log" 2>&1
        done
    fi
    echo PREDICTION_COMPLETE "$side"
}
cd "$release"
pids=()
if [[ "$phase" = stage_dose || "$phase" = window_margin || "$phase" = clean_projection || "$phase" = margin_direction || "$phase" = group_response || "$phase" = raw_group_response || "$phase" = group_risk || "$phase" = robust_direction || "$phase" = unique_donor || "$phase" = frozen_adoption || "$phase" = crossfit_reference || "$phase" = reference_switch || "$phase" = donor_fusion || "$phase" = donor_dose_profile || "$phase" = donor_cg || "$phase" = packet_opportunity || "$phase" = symmetric_innovation || "$phase" = branch_residual || "$phase" = guided_branch || "$phase" = ratio_fusion || "$phase" = window_allocation || "$phase" = window_policy || "$phase" = marginal_fusion || "$phase" = stage_transport || "$phase" = stage_selector || "$phase" = stage_reference_audit || "$phase" = stage_advantage || "$phase" = stage_dose_audit || "$phase" = stage_dose_policy || "$phase" = native_branch_refine || "$phase" = local_direction_refine || "$phase" = window_mixture || "$phase" = residual_route || "$phase" = component_transfer || "$phase" = anchored_turn || "$phase" = paired_geometry || "$phase" = endpoint_transport || "$phase" = branch_utility || "$phase" = branch_marginal || "$phase" = local_patch || "$phase" = axis_repeat || "$phase" = cross_window || "$phase" = paired_targets || "$phase" = weighted_measurement || "$phase" = conditional_measurement || "$phase" = physical_response || "$phase" = upstream_consensus || "$phase" = upstream_repeat || "$phase" = orthogonal_evidence || "$phase" = native_rebuild || "$phase" = timing_recovery || "$phase" = weak_transfer || "$phase" = rotated_basis || "$phase" = peer_repeat || "$phase" = balanced_peer || "$phase" = dose_reversal || "$phase" = frozen_components || "$phase" = separate_utilities || "$phase" = joint_waveform || "$phase" = frame_transfer || "$phase" = signed_frames || "$phase" = complementary_envelope || "$phase" = conditional_response || "$phase" = effect_learning || "$phase" = protected_operators || "$phase" = nested_response || "$phase" = innovation_tilt || "$phase" = tilt_replication || "$phase" = repeated_risk || "$phase" = tangent_residual || "$phase" = separated_fields || "$phase" = directional_dose || "$phase" = residual_roles || "$phase" = continuous_margins || "$phase" = crossfit_fields || "$phase" = moment_inversion || "$phase" = phase_cycle || "$phase" = coupled_operators || "$phase" = role_contrast || "$phase" = dose_equations || "$phase" = orthogonal_dose || "$phase" = base_withdrawal || "$phase" = orthogonal_shape || "$phase" = signed_response || "$phase" = probe_transfer || "$phase" = output_reversal || "$phase" = packet_projection || "$phase" = coded_segments || "$phase" = sign_location || "$phase" = private_directions || "$phase" = branch_bending || "$phase" = factorial_risk || "$phase" = adapter_swap || "$phase" = carrier_frames || "$phase" = frame_axes || "$phase" = crossed_frames || "$phase" = direct_inverse || "$phase" = forward_cg || "$phase" = branch_subspace || "$phase" = local_tangents || "$phase" = symmetry ]]; then
    for side in "${side_list[@]}"; do
        gpu=$wisig_gpu
        if [[ "$side" = lora ]]; then gpu=$lora_gpu; fi
        CUDA_VISIBLE_DEVICES=$gpu run scan "$side" > "$out/$side/source-u.log" 2>&1 &
        pids+=("$!")
    done
    echo LAUNCHED "${pids[@]}"
    status=0
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    test "$status" = 0
    marker=PAWR_STAGE_DOSE_U_COMPLETE
    if [[ "$phase" = window_margin ]]; then marker=PAWR_WINDOW_U_COMPLETE; fi
    if [[ "$phase" = clean_projection ]]; then marker=PAWR_PROJECTION_U_COMPLETE; fi
    if [[ "$phase" = margin_direction ]]; then marker=PAWR_MARGIN_DIRECTION_U_COMPLETE; fi
    if [[ "$phase" = group_response ]]; then marker=PAWR_GROUP_RESPONSE_U_COMPLETE; fi
    if [[ "$phase" = raw_group_response ]]; then marker=PAWR_RAW_RESPONSE_U_COMPLETE; fi
    if [[ "$phase" = group_risk ]]; then marker=PAWR_GROUP_RISK_U_COMPLETE; fi
    if [[ "$phase" = robust_direction ]]; then marker=PAWR_ROBUST_DIRECTION_U_COMPLETE; fi
    if [[ "$phase" = unique_donor ]]; then marker=PAWR_UNIQUE_DONOR_U_COMPLETE; fi
    if [[ "$phase" = frozen_adoption ]]; then marker=PAWR_FROZEN_ADOPTION_U_COMPLETE; fi
    if [[ "$phase" = crossfit_reference ]]; then marker=PAWR_CROSSFIT_REFERENCE_U_COMPLETE; fi
    if [[ "$phase" = reference_switch ]]; then marker=PAWR_REFERENCE_SWITCH_U_COMPLETE; fi
    if [[ "$phase" = donor_fusion ]]; then marker=PAWR_DONOR_FUSION_U_COMPLETE; fi
    if [[ "$phase" = donor_dose_profile ]]; then marker=PAWR_DONOR_PROFILE_U_COMPLETE; fi
    if [[ "$phase" = donor_cg ]]; then marker=PAWR_DONOR_CG_U_COMPLETE; fi
    if [[ "$phase" = packet_opportunity ]]; then marker=PAWR_PACKET_OPPORTUNITY_U_COMPLETE; fi
    if [[ "$phase" = symmetric_innovation ]]; then marker=PAWR_SYMMETRIC_INNOVATION_U_COMPLETE; fi
    if [[ "$phase" = branch_residual ]]; then marker=PAWR_BRANCH_RESIDUAL_U_COMPLETE; fi
    if [[ "$phase" = guided_branch ]]; then marker=PAWR_GUIDED_BRANCH_U_COMPLETE; fi
    if [[ "$phase" = ratio_fusion ]]; then marker=PAWR_RATIO_FUSION_U_COMPLETE; fi
    if [[ "$phase" = window_allocation ]]; then marker=PAWR_WINDOW_ALLOCATION_U_COMPLETE; fi
    if [[ "$phase" = window_policy ]]; then marker=PAWR_WINDOW_POLICY_U_COMPLETE; fi
    if [[ "$phase" = marginal_fusion ]]; then marker=PAWR_MARGINAL_U_COMPLETE; fi
    if [[ "$phase" = stage_transport ]]; then marker=PAWR_STAGE_TRANSPORT_U_COMPLETE; fi
    if [[ "$phase" = stage_selector ]]; then marker=PAWR_STAGE_SELECTOR_U_COMPLETE; fi
    if [[ "$phase" = stage_reference_audit ]]; then marker=PAWR_STAGE_REFERENCE_U_COMPLETE; fi
    if [[ "$phase" = stage_advantage ]]; then marker=PAWR_STAGE_ADVANTAGE_U_COMPLETE; fi
    if [[ "$phase" = stage_dose_audit ]]; then marker=PAWR_STAGE_DOSE_AUDIT_U_COMPLETE; fi
    if [[ "$phase" = stage_dose_policy ]]; then marker=PAWR_DOSE_POLICY_U_COMPLETE; fi
    if [[ "$phase" = native_branch_refine ]]; then marker=PAWR_NATIVE_REFINE_U_COMPLETE; fi
    if [[ "$phase" = local_direction_refine ]]; then marker=PAWR_LOCAL_DIRECTION_U_COMPLETE; fi
    if [[ "$phase" = window_mixture ]]; then marker=PAWR_WINDOW_MIXTURE_U_COMPLETE; fi
    if [[ "$phase" = residual_route ]]; then marker=PAWR_RESIDUAL_ROUTE_U_COMPLETE; fi
    if [[ "$phase" = component_transfer ]]; then marker=PAWR_COMPONENT_TRANSFER_U_COMPLETE; fi
    if [[ "$phase" = anchored_turn ]]; then marker=PAWR_ANCHORED_TURN_U_COMPLETE; fi
    if [[ "$phase" = paired_geometry ]]; then marker=PAWR_PAIRED_GEOMETRY_U_COMPLETE; fi
    if [[ "$phase" = endpoint_transport ]]; then marker=PAWR_ENDPOINT_TRANSPORT_U_COMPLETE; fi
    if [[ "$phase" = branch_utility ]]; then marker=PAWR_BRANCH_UTILITY_U_COMPLETE; fi
    if [[ "$phase" = branch_marginal ]]; then marker=PAWR_BRANCH_MARGINAL_U_COMPLETE; fi
    if [[ "$phase" = local_patch ]]; then marker=PAWR_LOCAL_PATCH_U_COMPLETE; fi
    if [[ "$phase" = axis_repeat ]]; then marker=PAWR_AXIS_REPEAT_U_COMPLETE; fi
    if [[ "$phase" = cross_window ]]; then marker=PAWR_CROSS_WINDOW_U_COMPLETE; fi
    if [[ "$phase" = paired_targets ]]; then marker=PAWR_PAIRED_TARGETS_U_COMPLETE; fi
    if [[ "$phase" = weighted_measurement ]]; then marker=PAWR_WEIGHTED_MEASUREMENT_U_COMPLETE; fi
    if [[ "$phase" = conditional_measurement ]]; then marker=PAWR_CONDITIONAL_MEASUREMENT_U_COMPLETE; fi
    if [[ "$phase" = physical_response ]]; then marker=PAWR_PHYSICAL_RESPONSE_U_COMPLETE; fi
    if [[ "$phase" = upstream_consensus ]]; then marker=PAWR_UPSTREAM_CONSENSUS_U_COMPLETE; fi
    if [[ "$phase" = orthogonal_evidence ]]; then marker=PAWR_ORTHOGONAL_EVIDENCE_U_COMPLETE; fi
    if [[ "$phase" = native_rebuild ]]; then marker=PAWR_NATIVE_REBUILD_U_COMPLETE; fi
    if [[ "$phase" = timing_recovery ]]; then marker=PAWR_TIMING_RECOVERY_U_COMPLETE; fi
    if [[ "$phase" = weak_transfer ]]; then marker=PAWR_WEAK_TRANSFER_U_COMPLETE; fi
    if [[ "$phase" = rotated_basis ]]; then marker=PAWR_ROTATED_BASIS_U_COMPLETE; fi
    if [[ "$phase" = peer_repeat ]]; then marker=PAWR_PEER_REPEAT_U_COMPLETE; fi
    if [[ "$phase" = balanced_peer ]]; then marker=PAWR_BALANCED_PEER_U_COMPLETE; fi
    if [[ "$phase" = dose_reversal ]]; then marker=PAWR_DOSE_REVERSAL_U_COMPLETE; fi
    if [[ "$phase" = frozen_components ]]; then marker=PAWR_FROZEN_COMPONENTS_U_COMPLETE; fi
    if [[ "$phase" = separate_utilities ]]; then marker=PAWR_SEPARATE_UTILITIES_U_COMPLETE; fi
    if [[ "$phase" = joint_waveform ]]; then marker=PAWR_JOINT_WAVEFORM_U_COMPLETE; fi
    if [[ "$phase" = frame_transfer ]]; then marker=PAWR_FRAME_TRANSFER_U_COMPLETE; fi
    if [[ "$phase" = signed_frames ]]; then marker=PAWR_SIGNED_FRAMES_U_COMPLETE; fi
    if [[ "$phase" = complementary_envelope ]]; then marker=PAWR_COMPLEMENTARY_ENVELOPE_U_COMPLETE; fi
    if [[ "$phase" = conditional_response ]]; then marker=PAWR_CONDITIONAL_RESPONSE_U_COMPLETE; fi
    if [[ "$phase" = effect_learning ]]; then marker=PAWR_EFFECT_LEARNING_U_COMPLETE; fi
    if [[ "$phase" = protected_operators ]]; then marker=PAWR_PROTECTED_OPERATORS_U_COMPLETE; fi
    if [[ "$phase" = nested_response ]]; then marker=PAWR_NESTED_RESPONSE_U_COMPLETE; fi
    if [[ "$phase" = innovation_tilt ]]; then marker=PAWR_INNOVATION_TILT_U_COMPLETE; fi
    if [[ "$phase" = tilt_replication ]]; then marker=PAWR_TILT_REPLICATION_U_COMPLETE; fi
    if [[ "$phase" = repeated_risk ]]; then marker=PAWR_REPEATED_RISK_U_COMPLETE; fi
    if [[ "$phase" = tangent_residual ]]; then marker=PAWR_TANGENT_RESIDUAL_U_COMPLETE; fi
    if [[ "$phase" = separated_fields ]]; then marker=PAWR_SEPARATED_FIELDS_U_COMPLETE; fi
    if [[ "$phase" = directional_dose ]]; then marker=PAWR_DIRECTIONAL_DOSE_U_COMPLETE; fi
    if [[ "$phase" = residual_roles ]]; then marker=PAWR_RESIDUAL_ROLES_U_COMPLETE; fi
    if [[ "$phase" = continuous_margins ]]; then marker=PAWR_CONTINUOUS_MARGINS_U_COMPLETE; fi
    if [[ "$phase" = crossfit_fields ]]; then marker=PAWR_CROSSFIT_FIELDS_U_COMPLETE; fi
    if [[ "$phase" = moment_inversion ]]; then marker=PAWR_MOMENT_INVERSION_U_COMPLETE; fi
    if [[ "$phase" = phase_cycle ]]; then marker=PAWR_PHASE_CYCLE_U_COMPLETE; fi
    if [[ "$phase" = coupled_operators ]]; then marker=PAWR_COUPLED_OPERATORS_U_COMPLETE; fi
    if [[ "$phase" = role_contrast ]]; then marker=PAWR_ROLE_CONTRAST_U_COMPLETE; fi
    if [[ "$phase" = dose_equations ]]; then marker=PAWR_DOSE_EQUATIONS_U_COMPLETE; fi
    if [[ "$phase" = orthogonal_dose ]]; then marker=PAWR_ORTHOGONAL_DOSE_U_COMPLETE; fi
    if [[ "$phase" = base_withdrawal ]]; then marker=PAWR_BASE_WITHDRAWAL_U_COMPLETE; fi
    if [[ "$phase" = orthogonal_shape ]]; then marker=PAWR_ORTHOGONAL_SHAPE_U_COMPLETE; fi
    if [[ "$phase" = signed_response ]]; then marker=PAWR_SIGNED_RESPONSE_U_COMPLETE; fi
    if [[ "$phase" = probe_transfer ]]; then marker=PAWR_PROBE_TRANSFER_U_COMPLETE; fi
    if [[ "$phase" = output_reversal ]]; then marker=PAWR_OUTPUT_REVERSAL_U_COMPLETE; fi
    if [[ "$phase" = packet_projection ]]; then marker=PAWR_PACKET_PROJECTION_U_COMPLETE; fi
    if [[ "$phase" = coded_segments ]]; then marker=PAWR_CODED_SEGMENTS_U_COMPLETE; fi
    if [[ "$phase" = sign_location ]]; then marker=PAWR_SIGN_LOCATION_U_COMPLETE; fi
    if [[ "$phase" = private_directions ]]; then marker=PAWR_PRIVATE_DIRECTIONS_U_COMPLETE; fi
    if [[ "$phase" = branch_bending ]]; then marker=PAWR_BRANCH_BENDING_U_COMPLETE; fi
    if [[ "$phase" = factorial_risk ]]; then marker=PAWR_FACTORIAL_RISK_U_COMPLETE; fi
    if [[ "$phase" = adapter_swap ]]; then marker=PAWR_ADAPTER_SWAP_U_COMPLETE; fi
    if [[ "$phase" = carrier_frames ]]; then marker=PAWR_CARRIER_FRAMES_U_COMPLETE; fi
    if [[ "$phase" = frame_axes ]]; then marker=PAWR_FRAME_AXES_U_COMPLETE; fi
    if [[ "$phase" = crossed_frames ]]; then marker=PAWR_CROSSED_FRAMES_U_COMPLETE; fi
    if [[ "$phase" = direct_inverse ]]; then marker=PAWR_DIRECT_INVERSE_U_COMPLETE; fi
    if [[ "$phase" = forward_cg ]]; then marker=PAWR_FORWARD_CG_U_COMPLETE; fi
    if [[ "$phase" = branch_subspace ]]; then marker=PAWR_BRANCH_SUBSPACE_U_COMPLETE; fi
    if [[ "$phase" = local_tangents ]]; then marker=PAWR_LOCAL_TANGENTS_U_COMPLETE; fi
    if [[ "$phase" = symmetry ]]; then marker=PAWR_SYMMETRY_U_COMPLETE; fi
    if [[ "$phase" = upstream_repeat ]]; then marker=PAWR_UPSTREAM_REPEAT_U_COMPLETE; fi
    for side in "${side_list[@]}"; do
        grep -qx "$marker $side" "$out/$side/source-u.log"
    done
    echo ALL_SOURCE_U
    exit 0
fi
if [[ "$phase" != audit ]]; then
    audit=$project/runs/20261211-phase1-pawr-ranking-adoption-audit-lora-wisig-s2026121341-r01
    grep -qx ALL_SCORED "$audit/controller.log"
    if [[ "$phase" = opportunity || "$phase" = shortlist ]]; then
        prev=$project/runs/20261211-phase1-pawr-ranking-adoption-split-lora-wisig-s2026121349-r01
        grep -qx ALL_SCORED "$prev/controller.log"
    fi
    if [[ "$phase" = shortlist ]]; then
        previous=$project/runs/20261211-phase1-pawr-opportunity-adoption-lora-wisig-s2026121369-r01
        grep -qx ALL_SCORED "$previous/controller.log"
    fi
    if [[ "$phase" = equal_dose ]]; then
        previous=$project/runs/20261211-phase1-pawr-relative-shortlist-lora-wisig-s2026121381-r01
        grep -qx ALL_SCORED "$previous/controller.log"
    fi
    if [[ "$phase" = dose_mix ]]; then
        previous=$project/runs/20261211-phase1-pawr-dual-path-equal-dose-lora-wisig-s2026121393-r01
        grep -qx ALL_SCORED "$previous/controller.log"
    fi
    for side in "${side_list[@]}"; do
        grep -qx "PAWR_SPLIT_COUNTERFACTUAL_TRUTH_LAST $side" "$audit/$side/score.log"
        CUDA_VISIBLE_DEVICES= run prepare "$side" > "$out/$side/prepare.log" 2>&1 &
        pids+=("$!")
    done
fi
for side in "${side_list[@]}"; do
    gpu=$wisig_gpu
    if [[ "$side" = lora ]]; then gpu=$lora_gpu; fi
    worker "$side" "$gpu" > "$out/$side/controller.log" 2>&1 &
    pids+=("$!")
done
echo LAUNCHED "${pids[@]}"
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
test "$status" = 0
for side in "${side_list[@]}"; do
    grep -qx "PREDICTION_COMPLETE $side" "$out/$side/controller.log"
    CUDA_VISIBLE_DEVICES= run score "$side" > "$out/$side/score.log" 2>&1
done
echo ALL_SCORED
