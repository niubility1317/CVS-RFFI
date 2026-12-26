"""Deterministic one-in-five panel. Neither labels nor any predictions define membership."""
import numpy as np
from grid_seeds import ARMS as GRID_ARMS
from graph_fit import ARMS as GRAPH_ARMS
from paired_medium import ARMS as PAIRED_MEDIUM

PANEL = "packet_blocks_5_seed_2026121581"
SEED = 2026121581
SHORT_ARMS = ("H1","H2","H3")
STAGE_ARMS = ("G0","G1","G2","G3","G4")
CAL_ARMS = ("V1","V2","V3","V4")
GUIDED_ARMS = tuple(f"W{i}" for i in range(1,9))
LOCAL_ARMS = tuple(f"L{i:02}" for i in range(1,13))
CORRECTIONS = CAL_ARMS + GUIDED_ARMS + LOCAL_ARMS
MEDIUM_ARMS = ("U1","U2","U3","U4")
EFFICIENT_ARMS = tuple(f"Q{i}" for i in range(8))
PATH_ARMS = tuple(f"Z{i}" for i in range(8))
JOINT_ARMS = tuple(f"JT{i}" for i in range(6))
RX_BASE = ("RX3","RX4")
OBSERVABLE_ARMS = tuple(f"O{i}" for i in range(8))
OBSERVABLE_REPEATS = tuple(a+s for s in ("B","C") for a in OBSERVABLE_ARMS)
ACTION_ARMS = tuple(f"AF{i}" for i in range(8))
ACTION_TUNED = ("AF6","AF7")
ACTION_CONTROLS = ("AF8","AF9")
ACTION_REPEATS = tuple(a+d for d in "BC" for a in ACTION_ARMS) + tuple(
    a+d for d in "ABC" for a in ACTION_CONTROLS)
JOINT_REPEATS = tuple(a for a in ACTION_REPEATS if a[:-1] in ACTION_TUNED + ACTION_CONTROLS)
ANCHOR_ARMS = tuple(f"AX{i}" for i in range(1,9))
ANCHOR_REPEATS = tuple(a+d for d in "BC" for a in ANCHOR_ARMS)
BRANCH_ARMS = tuple(f"BR{i}" for i in range(1,9))
STUDENT_ARMS = tuple(f"ST{i}" for i in range(8))
LOW_RANK_ARMS = tuple(f"{p}{i}" for p in ("LR","HR") for i in range(8))
LONG_REPLAY_ARMS = tuple(f"RS{i}" for i in range(8))
CENTERED_ARMS = tuple(f"DC{i}" for i in range(8))
CROSS_REPLAY_ARMS = tuple(f"CX{i:02}" for i in range(24))
NOISE_ACTION_ARMS = tuple(f"NA{i:02}" for i in range(16))
LOCAL_REPLAY_ARMS = tuple(f"XA{i:02}" for i in range(32))
LOCAL_SEED_G = tuple(key+d for key in NOISE_ACTION_ARMS[1::2] for d in "BC")
LOCAL_SEED_F = ("RS5B","RS5C")
LOCAL_SEED_ARMS = LOCAL_SEED_G + LOCAL_SEED_F
MIXED_READER_ARMS = tuple(f"MF{i:02}" for i in range(2,20))
LOCAL_ANCHOR_ARMS = tuple(f"AC{i:02}" for i in range(10))
UNIFIED_G_ARMS = tuple(f"UG{i:02}" for i in range(20))
FROZEN_GUIDE_ARMS = tuple(f"FG{i:02}" for i in range(12))
SUPPORTED_REPAIR_ARMS = tuple(f"PV{i}" for i in range(8))
ACTION_SURFACE_ARMS = tuple(f"QS{i}" for i in range(8))
BAND_SPACE_ARMS = tuple(f"BS{i}" for i in range(10))
PERIOD_DETAIL_ARMS = tuple(f"PD{i}" for i in range(4))
RISK_FIELD_ARMS = tuple(f"RF{i}" for i in range(8))
PACKET_METRIC_ARMS = tuple(f"PM{i}" for i in range(4))
CONSENSUS_ARMS = tuple(f"CC{i}" for i in range(4))
COHERENT_MODES_ARMS = tuple(f"CM{i}" for i in range(4))
WAVE_CONSISTENCY_ARMS = tuple(f"WC{i}" for i in range(4))
CYCLE_POSTERIOR_ARMS = tuple(f"CP{i}" for i in range(4))
JOINT_RESIDUAL_ARMS = tuple("JF"+c for c in "DEFGHIJK")
LOCKED_FACTORIAL_ARMS = tuple(f"RV{i}" for i in range(6))
SUPPORTED_REPEATS = tuple(k+d for d in ("B","C") for k in SUPPORTED_REPAIR_ARMS)
REPEATED_BENEFIT_ARMS = tuple(f"DR{i}" for i in range(1,12))
TEMPORAL_CRITIC_ARMS = tuple(f"TC{i}" for i in range(1,12))
TEMPORAL_REPEATS = tuple(k+d for d in ("B","C") for k in TEMPORAL_CRITIC_ARMS)
TWIN_RESIDUAL_ARMS = tuple(f"TR{i}" for i in range(8))
CANDIDATE_BENEFIT_ARMS = tuple(f"BQ{i}" for i in range(8))
PAIR_RANK_ARMS = tuple(f"PR{i}" for i in range(16))
RANK_REPEATS = tuple(k+d for d in ("B","C") for k in PAIR_RANK_ARMS)
COORDINATE_ARMS = tuple(f"CFX{i}" for i in range(17))
COORDINATE_REPEATS = tuple(k+d for d in ("B","C") for k in COORDINATE_ARMS)
STEP_REPLAY_ARMS = tuple(f"MRP{i}" for i in range(2,16))
LOCAL_STEP_ARMS = tuple(f"LSA{i}" for i in range(16))
PATH_REPLAY_ARMS = tuple(f"HX{i}" for i in range(20))
FINGERPRINT_ARMS = tuple(f"FP{i}" for i in range(16))
MOTION_ARMS = tuple("MTF"+str(i) for i in range(8))
MOTION_TWIN_ARMS = tuple("MTW"+str(i) for i in range(8))
IMPACT_ARMS = tuple("BIP"+str(i) for i in range(13))
IMPACT_REPEATS = tuple(k+d for d in ("B","C") for k in IMPACT_ARMS)
SAMPLE_FIELD_ARMS = tuple("SFD"+str(i) for i in range(12))
SAMPLE_FIELD_REPEATS = tuple(k+d for d in ("B","C") for k in SAMPLE_FIELD_ARMS)
REENTRY_ARMS = tuple("NRE"+str(i) for i in range(16))
NOISE_REVIEW_ARMS = tuple("NRC"+str(i) for i in range(160))
PATH_CONTRAST_ARMS = tuple("PXC"+str(i) for i in range(160))
EVENT_REPLAY_ARMS = tuple("ERP"+str(i) for i in range(160))
EVENT_DIRECTION_ARMS = tuple("ECD"+str(i) for i in range(160))
VALUE_FIT_ARMS = tuple("VFN"+str(i) for i in range(160))
ACTION_CONTROL_ARMS = tuple("AXC"+str(i) for i in range(160))
DISAGREEMENT_ARMS = tuple("DSR"+str(i) for i in range(160))
COUNTER_FILTER_ARMS = tuple("CFL"+str(i) for i in range(160))
BALANCED_MODES_ARMS = tuple("BMR"+str(i) for i in range(160))
MARGIN_RELEASE_ARMS = tuple("MRL"+str(i) for i in range(160))
CONDITIONAL_RESIDUAL_ARMS = tuple("CNR"+str(i) for i in range(64))
WINDOW_ACTION_ARMS = tuple("WAC"+str(i) for i in range(64))
PEAK_MARGIN_ARMS = tuple("CPK"+str(i) for i in range(64))
LOCAL_FUSION_ARMS = tuple("LCF"+str(i) for i in range(64))
DIRECT_PAIRED_ARMS = tuple("DPC"+str(i) for i in range(64))
MULTI_REFERENCE_ARMS = tuple("MCR"+str(i) for i in range(64))
CONTRAST_GEOMETRY_ARMS = tuple("CGE"+str(i) for i in range(48))
CANDIDATE_TEACHER_ARMS = tuple("CKD"+str(i) for i in range(48))
NATIVE_PAIR_ARMS = tuple("NPR"+str(i) for i in range(48))
REWARD_FIELD_ARMS = tuple("RFD"+str(i) for i in range(48))
MARGIN_COMPONENT_ARMS = tuple("IDR"+str(i) for i in range(30))
COMPLEX_WAVE_ARMS = tuple("SCW"+str(i) for i in range(24))
DUAL_TIMESCALE_ARMS = tuple("DTS"+str(i) for i in range(24))
DYNAMIC_REPLAY_ARMS = tuple("DYN"+str(i) for i in range(24))
JOINT_OUTCOME_ARMS = tuple("JOC"+str(i) for i in range(16))
RAW_RETURN_ARMS = tuple("RWR"+str(i) for i in range(16))
REFERENCE_TRUST_ARMS = tuple("RLT"+str(i) for i in range(16))
MARGIN_TRANSFER_ARMS = tuple("MTR"+str(i) for i in range(16))
FINGERPRINT_EXPERT_ARMS = tuple("FPE"+str(i) for i in range(16))
EDIT_RISK_ARMS = tuple("EDR"+str(i) for i in range(16))
DETAIL_RESIDUAL_ARMS = tuple("LDR"+str(i) for i in range(16))
BRANCH_CALIBRATION_ARMS = tuple("BCL"+str(i) for i in range(32))
NOISE_ROTATION_ARMS = tuple("NRW"+str(i) for i in range(32))
DIVERSITY_REPEAT_ARMS = tuple("PDR"+str(i) for i in range(80))
PACKET_DIVERSITY_ARMS = tuple("PDV"+str(i) for i in range(32))
ANCHOR_STATE_ARMS = tuple("AST"+str(i) for i in range(32))
SWITCH_COST_ARMS = tuple("SWC"+str(i) for i in range(32))
TWIN_REPEAT_ARMS = tuple("TRP"+str(i) for i in range(64))
TWIN_POLICY_ARMS = tuple("TWP"+str(i) for i in range(32))
GROUP_PROTECTION_ARMS = tuple("GPR"+str(i) for i in range(32))
JOINT_RESPONSE_ARMS = tuple("JFR"+str(i) for i in range(32))
REPLAY_CORRECTION_ARMS = tuple("IPC"+str(i) for i in range(32))
PAIRED_RANKING_ARMS = tuple("PRR"+str(i) for i in range(32))
STEP_RESPONSE_ARMS = tuple("SIR"+str(i) for i in range(24))
EQUAL_AMPLITUDE_ARMS = tuple("EQA"+str(i) for i in range(24))
NATIVE_DETAIL_ARMS = tuple("NDT"+str(i) for i in range(24))
COMMON_REPAIR_ARMS = tuple("CPR"+str(i) for i in range(24))
RECEIVER_RISK_ARMS = tuple("RBG"+str(i) for i in range(48))
INDEPENDENT_HARM_ARMS = tuple("DHP"+str(i) for i in range(48))
FEATURE_RANK_ARMS = tuple("AFC"+str(i) for i in range(32))
RELATIVE_ACTION_ARMS = tuple("RAC"+str(i) for i in range(32))
EXPECTED_UTILITY_ARMS = tuple("EVC"+str(i) for i in range(32))
STEP_CHOICE_ARMS = tuple("STC"+str(i) for i in range(32))
MULTI_DIRECTION_ARMS = tuple("MDR"+str(i) for i in range(32))
SIGNED_RISK_ARMS = tuple("SRK"+str(i) for i in range(16))
SIGNED_RISK_REPEATS = tuple(k+s for s in ("B","C") for k in SIGNED_RISK_ARMS)
ACTION_VALUE_ARMS = tuple("AVP"+str(i) for i in range(16))
ACTION_VALUE_REPEATS = tuple(k+s for s in ("B","C") for k in ACTION_VALUE_ARMS)
DIRECTION_ARMS = tuple("DGR"+str(i) for i in range(16))
DIRECTION_REPEATS = tuple(k+s for s in ("B","C") for k in DIRECTION_ARMS)
PRIORITY_ARMS = tuple("IPP"+str(i) for i in range(8))
IDENTITY_ARMS = tuple("IDP"+str(i) for i in range(8))
RESPONSE_ARMS = tuple("NRT"+str(i) for i in range(16))
LCF_PRUNE_ARMS = ("LCP0", "LCP1", "LCP2", "LCP3")
PDV_DISTILL_ARMS = tuple("PDP"+str(j) for j in range(5)) + tuple("LCD"+str(j) for j in range(8))
LCD6_SHARED_ARMS = tuple("SFX"+str(j) for j in range(6))
LCD6_PRIOR_ARMS = ("SPW1","SPM1","SPW4","SPM4")
LCD6_FIXED_ARMS = ("EXF2","EXF5")
SFX5_ASYM_ARMS = tuple("ASD"+str(i) for i in range(9))
SFX5_MOBILE_ARMS = tuple("SMD"+str(i) for i in range(4))
SFX5_OBSERVATION_ARMS = tuple("OMD"+str(i) for i in range(4))
SFX5_PROGRESSIVE_ARMS = tuple("PKD"+str(i) for i in range(9))
SFX5_GUARD_ARMS = tuple("DCP"+str(i) for i in range(12))
SFX5_DIRECTION_ARMS = tuple("DGD"+str(i) for i in range(12))
SFX5_CURVE_ARMS = tuple("DCR"+str(i) for i in range(12))
DCR_TC_ARMS = tuple("TCA"+str(i) for i in range(16))
DCR_EDIT_ARMS = tuple("ECA"+str(i) for i in range(16))
DCR_BLOCK_ARMS = tuple("WCA"+str(i) for i in range(16))
TCA_COMPACT_ARMS = tuple("QKD"+str(i) for i in range(12))
MULTIPATH_AXIAL_ARMS = tuple("MPA"+str(i) for i in range(12))
TWC_JACOBIAN_ARMS = tuple("JWC"+str(i) for i in range(12))
PERIODIC_KD_ARMS = tuple("PWC"+str(i) for i in range(12))
DCR_TIED_ARMS = tuple("TWC"+str(i) for i in range(16))
DCR_RANK_ARMS = tuple("RCA"+str(i) for i in range(16))
DUAL_FRAME_ARMS = tuple("FPA"+str(i) for i in range(12))
RCA_DELTA_ARMS = tuple("RAD"+str(i) for i in range(20))
CYCLIC_SUBSPACE_ARMS = tuple("CSM"+str(i) for i in range(12))
FILTERED_MODAL_ARMS = tuple("FMR"+str(i) for i in range(12))
FREQUENCY_TRACKING_ARMS = tuple("FRQ"+str(i) for i in range(12))
LOCAL_PROJECTION_ARMS = tuple("LRP"+str(i) for i in range(12))
BTF_TRANSFER_ARMS = tuple("BTR"+str(i) for i in range(24))
FIELD_BRIDGE_ARMS = tuple("BTF"+str(i) for i in range(24))
BRIDGE_GAIN_ARMS = tuple("BGC"+str(i) for i in range(24))
DECISION_BRIDGE_ARMS = tuple("BPD"+str(i) for i in range(12))
RCA_BRIDGE_ARMS = tuple("BRG"+str(i) for i in range(12))
SHARED_AXIAL_ARMS = tuple("RAX"+str(i) for i in range(12))
TIMING_CAPACITY_ARMS = tuple("TSD"+str(i) for i in range(12))
BRIDGE_STUDENT_ARMS = tuple("BST"+str(i) for i in range(24))
BTF_FACTOR_ARMS = tuple("BTL"+str(i) for i in range(24))
BTL_RESIDUAL_ARMS = tuple("BLR"+str(i) for i in range(24))
BTL_SPLIT_ARMS = tuple("BDS"+str(i) for i in range(48))
BTL_ADAPTIVE_ARMS = tuple("BAG"+str(i) for i in range(48))
SCREEN_ARMS = BTL_ADAPTIVE_ARMS + BTL_SPLIT_ARMS + BTL_RESIDUAL_ARMS + BTF_FACTOR_ARMS + BRIDGE_STUDENT_ARMS + BTF_TRANSFER_ARMS + FIELD_BRIDGE_ARMS + BRIDGE_GAIN_ARMS + DECISION_BRIDGE_ARMS + RCA_BRIDGE_ARMS + SHARED_AXIAL_ARMS + TIMING_CAPACITY_ARMS + LOCAL_PROJECTION_ARMS + FREQUENCY_TRACKING_ARMS + FILTERED_MODAL_ARMS + CYCLIC_SUBSPACE_ARMS + RCA_DELTA_ARMS + MULTIPATH_AXIAL_ARMS + TWC_JACOBIAN_ARMS + PERIODIC_KD_ARMS + DCR_TIED_ARMS + DCR_RANK_ARMS + DUAL_FRAME_ARMS + TCA_COMPACT_ARMS + DCR_BLOCK_ARMS + DCR_TC_ARMS + DCR_EDIT_ARMS + SFX5_CURVE_ARMS + SFX5_DIRECTION_ARMS + SFX5_GUARD_ARMS + SFX5_PROGRESSIVE_ARMS + SFX5_OBSERVATION_ARMS + SFX5_MOBILE_ARMS + SFX5_ASYM_ARMS + LCD6_FIXED_ARMS + LCD6_PRIOR_ARMS + LCD6_SHARED_ARMS + ("PDS3", "LCS3") + PDV_DISTILL_ARMS + ("LCP4",) + LCF_PRUNE_ARMS + NOISE_REVIEW_ARMS + PATH_CONTRAST_ARMS + EVENT_REPLAY_ARMS + EVENT_DIRECTION_ARMS + VALUE_FIT_ARMS + ACTION_CONTROL_ARMS + DISAGREEMENT_ARMS + COUNTER_FILTER_ARMS + BALANCED_MODES_ARMS + MARGIN_RELEASE_ARMS + CONDITIONAL_RESIDUAL_ARMS + WINDOW_ACTION_ARMS + PEAK_MARGIN_ARMS + LOCAL_FUSION_ARMS + DIRECT_PAIRED_ARMS + MULTI_REFERENCE_ARMS + CONTRAST_GEOMETRY_ARMS + CANDIDATE_TEACHER_ARMS + NATIVE_PAIR_ARMS + REWARD_FIELD_ARMS + MARGIN_COMPONENT_ARMS + COMPLEX_WAVE_ARMS + DUAL_TIMESCALE_ARMS + DYNAMIC_REPLAY_ARMS + JOINT_OUTCOME_ARMS + RAW_RETURN_ARMS + REFERENCE_TRUST_ARMS + MARGIN_TRANSFER_ARMS + FINGERPRINT_EXPERT_ARMS + EDIT_RISK_ARMS + DETAIL_RESIDUAL_ARMS + BRANCH_CALIBRATION_ARMS + NOISE_ROTATION_ARMS + DIVERSITY_REPEAT_ARMS + PACKET_DIVERSITY_ARMS + ANCHOR_STATE_ARMS + SWITCH_COST_ARMS + TWIN_REPEAT_ARMS + TWIN_POLICY_ARMS + GROUP_PROTECTION_ARMS + JOINT_RESPONSE_ARMS + REPLAY_CORRECTION_ARMS + PAIRED_RANKING_ARMS + STEP_RESPONSE_ARMS + EQUAL_AMPLITUDE_ARMS + NATIVE_DETAIL_ARMS + COMMON_REPAIR_ARMS + RECEIVER_RISK_ARMS + INDEPENDENT_HARM_ARMS + FEATURE_RANK_ARMS + RELATIVE_ACTION_ARMS + EXPECTED_UTILITY_ARMS + STEP_CHOICE_ARMS + MULTI_DIRECTION_ARMS + SIGNED_RISK_REPEATS + SIGNED_RISK_ARMS + ACTION_VALUE_REPEATS + ACTION_VALUE_ARMS + DIRECTION_REPEATS + DIRECTION_ARMS + PRIORITY_ARMS + IDENTITY_ARMS + RESPONSE_ARMS + REENTRY_ARMS + SAMPLE_FIELD_REPEATS + SAMPLE_FIELD_ARMS + IMPACT_REPEATS + IMPACT_ARMS + MOTION_TWIN_ARMS + MOTION_ARMS + COORDINATE_REPEATS + COORDINATE_ARMS + STEP_REPLAY_ARMS + LOCAL_STEP_ARMS + PATH_REPLAY_ARMS + FINGERPRINT_ARMS + RANK_REPEATS + PAIR_RANK_ARMS + CANDIDATE_BENEFIT_ARMS + TWIN_RESIDUAL_ARMS + TEMPORAL_REPEATS + TEMPORAL_CRITIC_ARMS + REPEATED_BENEFIT_ARMS + SUPPORTED_REPEATS + SUPPORTED_REPAIR_ARMS + ACTION_SURFACE_ARMS + BAND_SPACE_ARMS + PERIOD_DETAIL_ARMS + RISK_FIELD_ARMS + PACKET_METRIC_ARMS + CONSENSUS_ARMS + COHERENT_MODES_ARMS + WAVE_CONSISTENCY_ARMS + CYCLE_POSTERIOR_ARMS + JOINT_RESIDUAL_ARMS + LOCKED_FACTORIAL_ARMS + FROZEN_GUIDE_ARMS + UNIFIED_G_ARMS + LOCAL_ANCHOR_ARMS + MIXED_READER_ARMS + LOCAL_SEED_ARMS + LOCAL_REPLAY_ARMS + NOISE_ACTION_ARMS + CROSS_REPLAY_ARMS + CENTERED_ARMS + LONG_REPLAY_ARMS + LOW_RANK_ARMS + STUDENT_ARMS + BRANCH_ARMS + ANCHOR_REPEATS + ANCHOR_ARMS + ACTION_REPEATS + ACTION_ARMS + OBSERVABLE_REPEATS + OBSERVABLE_ARMS + RX_BASE + JOINT_ARMS + PATH_ARMS + EFFICIENT_ARMS + SHORT_ARMS + GRID_ARMS + STAGE_ARMS + GRAPH_ARMS + CORRECTIONS + MEDIUM_ARMS + PAIRED_MEDIUM


PAGR_DIRECT_ARMS = tuple("PGD"+str(i) for i in range(72))
SCREEN_ARMS += PAGR_DIRECT_ARMS
PAGR_EDIT_ARMS = tuple("PGE"+str(i) for i in range(96))
SCREEN_ARMS += PAGR_EDIT_ARMS
PAGR_LCF_ARMS = tuple("PGT"+str(i) for i in range(48))
SCREEN_ARMS += PAGR_LCF_ARMS
BAND_REPAIR_ARMS = tuple("SBR"+str(i) for i in range(16))
SCREEN_ARMS += BAND_REPAIR_ARMS
MARGIN_GAIN_ARMS = tuple("MGC"+str(i) for i in range(8))
SCREEN_ARMS += MARGIN_GAIN_ARMS
CYCLE_FIELD_ARMS = tuple("CGR"+str(i) for i in range(8))
SCREEN_ARMS += CYCLE_FIELD_ARMS
RAMP_FIELD_ARMS = tuple("RPA"+str(i) for i in range(8))
SCREEN_ARMS += RAMP_FIELD_ARMS
PAIRED_FRONT_ARMS = ("PNF0","PNF1")
SCREEN_ARMS += PAIRED_FRONT_ARMS
BIAS_FRONT_ARMS = ("BVC0","BVC1")
SCREEN_ARMS += BIAS_FRONT_ARMS
LOCAL_RISK_ARMS = ("LRC0","LRC1")
SCREEN_ARMS += LOCAL_RISK_ARMS
RECEIVER_FILTER_ARMS = ("RCF0","RCF1")
SCREEN_ARMS += RECEIVER_FILTER_ARMS
FOLD_MASK_ARMS = ("FMC0","FMC1")
SCREEN_ARMS += FOLD_MASK_ARMS
NOISE_BIAS_ARMS = ("NBD0","NBD1")
SCREEN_ARMS += NOISE_BIAS_ARMS
PACKET_CHOICE_ARMS = ("SPC0","SPC1")
SCREEN_ARMS += PACKET_CHOICE_ARMS
CONDITIONAL_CHOICE_ARMS = ("CSP0","CSP1")
SCREEN_ARMS += CONDITIONAL_CHOICE_ARMS
CROSS_EQUALIZER_ARMS = tuple("XEQ"+str(i) for i in range(4))
SCREEN_ARMS += CROSS_EQUALIZER_ARMS
EDGE_COMPLETION_ARMS = ("ECP0","ECP1","ECP2")
SCREEN_ARMS += EDGE_COMPLETION_ARMS
PACKET_MEMORY_ARMS = tuple("PMR"+str(i) for i in range(4))
SCREEN_ARMS += PACKET_MEMORY_ARMS
RELATIONAL_WAVE_ARMS = tuple("RLM"+str(i) for i in range(4))
SCREEN_ARMS += RELATIONAL_WAVE_ARMS
READER_TRANSFER_ARMS = tuple("RXT"+str(i) for i in range(4))
SCREEN_ARMS += READER_TRANSFER_ARMS
PHASE_PROJECTION_ARMS = tuple("PHC"+str(i) for i in range(4))
SCREEN_ARMS += PHASE_PROJECTION_ARMS
COHERENT_PHASE_ARMS = tuple("ORC"+str(i) for i in range(4))
SCREEN_ARMS += COHERENT_PHASE_ARMS
REPEAT_RISK_ARMS = tuple("NRV"+str(i) for i in range(4))
SCREEN_ARMS += REPEAT_RISK_ARMS
PAIRED_CURVATURE_ARMS = tuple("APS"+str(i) for i in range(4))
SCREEN_ARMS += PAIRED_CURVATURE_ARMS
REPAIR_GUARD_ARMS = tuple("RPG"+str(i) for i in range(4))
SCREEN_ARMS += REPAIR_GUARD_ARMS
FRAME_GUARD_ARMS = tuple("SFQ"+str(i) for i in range(4))
SCREEN_ARMS += FRAME_GUARD_ARMS
FRAME_PHASE_ARMS = ("SFP1","SFP2","SFP3")
SCREEN_ARMS += FRAME_PHASE_ARMS


def positions(side, ordinal, count):
    if side not in ("wisig","lora") or count%5 or (side=="lora" and count!=2000):
        raise ValueError("Unknown group geometry")
    rng = np.random.default_rng([SEED,int(side=="lora"),ordinal])
    sample = np.arange(0,count,5)+rng.integers(0,5,count//5)
    if side=="lora":
        # The blind cache was shuffled independently per receiver at conversion.
        order = np.random.default_rng([392005,1,ordinal]).permutation(count)
        return np.sort(np.argsort(order)[sample])
    return sample


def panel_indices(side, groups):
    offset = 0
    chunks = []
    for ordinal,count in enumerate(groups.values()):
        chunks.append(positions(side,ordinal,count)+offset)
        offset += count
    return np.concatenate(chunks)
