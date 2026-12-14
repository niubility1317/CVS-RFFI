"""Load frozen recovery archives in their registered native environment."""

from importlib import import_module
from pathlib import Path
import runpy
import sys


if __name__=="__main__":
    study=sys.argv.pop(1)
    if study not in ("pawr_split_audit","pawr_split_train","pawr_split_opportunity","pawr_split_shortlist","pawr_split_equal_dose","pawr_split_dose_mix","pawr_split_stage_dose","pawr_split_window_margin","pawr_split_clean_projection","pawr_split_margin_direction","pawr_split_group_response","pawr_split_raw_group_response","pawr_split_group_source_v","pawr_split_group_risk","pawr_split_robust_direction","pawr_split_unique_donor","pawr_split_frozen_adoption","pawr_split_frozen_adoption_v","pawr_split_crossfit_reference","pawr_split_reference_switch","pawr_split_donor_fusion","pawr_split_donor_dose_profile","pawr_split_donor_cg","pawr_split_packet_opportunity","pawr_split_symmetric_innovation","pawr_split_branch_residual","pawr_split_guided_branch","pawr_split_ratio_fusion","pawr_split_window_allocation","pawr_split_window_policy","pawr_split_marginal_fusion","pawr_split_stage_transport","pawr_split_stage_selector","pawr_split_stage_reference_audit","pawr_split_stage_advantage","pawr_split_stage_dose_audit","pawr_split_stage_dose_policy","pawr_split_native_branch_refine","pawr_split_local_direction_refine","pawr_split_window_mixture","pawr_split_residual_route","pawr_split_component_transfer","pawr_split_anchored_turn","pawr_split_paired_geometry","pawr_split_endpoint_transport","pawr_split_branch_utility","pawr_split_branch_marginal","pawr_split_local_patch","pawr_split_axis_repeat","pawr_split_cross_window","pawr_split_paired_targets","pawr_split_weighted_measurement","pawr_split_conditional_measurement","pawr_split_physical_response","pawr_split_upstream_consensus","pawr_split_upstream_repeat","pawr_split_orthogonal_evidence","pawr_split_native_rebuild","pawr_split_timing_recovery","pawr_split_weak_transfer","pawr_split_rotated_basis","pawr_split_peer_repeat","pawr_split_balanced_peer","pawr_split_dose_reversal","pawr_split_frozen_components","pawr_split_separate_utilities","pawr_split_joint_waveform","pawr_split_frame_transfer","pawr_split_signed_frames","pawr_split_complementary_envelope","pawr_split_conditional_response","pawr_split_effect_learning","pawr_split_protected_operators","pawr_split_nested_response","pawr_split_innovation_tilt","pawr_split_tilt_replication","pawr_split_repeated_risk","pawr_split_tangent_residual","pawr_split_separated_fields","pawr_split_directional_dose","pawr_split_residual_roles","pawr_split_continuous_margins","pawr_split_crossfit_fields","pawr_split_moment_inversion","pawr_split_phase_cycle","pawr_split_coupled_operators","pawr_split_role_contrast","pawr_split_dose_equations","pawr_split_orthogonal_dose","pawr_split_base_withdrawal","pawr_split_orthogonal_shape","pawr_split_signed_response","pawr_split_probe_transfer", "pawr_split_output_reversal", "pawr_split_packet_projection", "pawr_split_coded_segments", "pawr_split_sign_location", "pawr_split_private_directions","pawr_split_branch_bending","pawr_split_factorial_risk","pawr_split_adapter_swap","pawr_split_carrier_frames","pawr_split_frame_axes","pawr_split_crossed_frames","pawr_split_direct_inverse","pawr_split_forward_cg", "pawr_split_branch_subspace", "pawr_split_local_tangents", "pawr_split_symmetry"):
        raise ValueError("Expected a registered PAWR consistency stage")
    project=Path(sys.argv.pop(1))
    release=Path(__file__).resolve().parents[2]
    roots=project/"releases"
    names=(
        "20261211-phase1-pawr-consistency-focused-lora-wisig-s2026121309-r01-release",
        "20261211-phase1-pawr-local-selector-lora-wisig-s2026121289-r01-release",
        "20261211-phase1-pawr-benefit-risk-lora-wisig-s2026121261-r02-release",
        "20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r02-release",
        "20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r02-release",
        "20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r02-release",
        "20261210-phase1-same-domain-dual-branch-lora-wisig-s2026121151-r02-release",
    )
    methods=[release,*(roots/n for n in names)]
    replay=roots/"20261207-diagnostic-r168-branch-prefix-lora-wisig-s2026120744-r01-release"
    teacher=roots/"20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98-release"
    reader=roots/"20261125-phase1-wisig-native-fir-source-m4-r01-release"
    sys.path[:0]=list(map(str,(*methods,replay,replay/"code",teacher,teacher/"code",reader)))
    package="experiments.pamf_lora_main"
    for name in ("experiments",package,"experiments.cric_dura_comparison","experiments.pamf_unrolled_restore"):
        loaded=import_module(name)
        loaded.__path__=list(loaded.__path__)
    import_module(package).__path__[:0]=[str(p/"experiments"/"pamf_lora_main") for p in methods]
    runpy.run_module(f"{package}.{study}",run_name="__main__")
