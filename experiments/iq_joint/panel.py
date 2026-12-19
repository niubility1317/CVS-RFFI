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
SCREEN_ARMS = FINGERPRINT_EXPERT_ARMS + EDIT_RISK_ARMS + DETAIL_RESIDUAL_ARMS + BRANCH_CALIBRATION_ARMS + NOISE_ROTATION_ARMS + DIVERSITY_REPEAT_ARMS + PACKET_DIVERSITY_ARMS + ANCHOR_STATE_ARMS + SWITCH_COST_ARMS + TWIN_REPEAT_ARMS + TWIN_POLICY_ARMS + GROUP_PROTECTION_ARMS + JOINT_RESPONSE_ARMS + REPLAY_CORRECTION_ARMS + PAIRED_RANKING_ARMS + STEP_RESPONSE_ARMS + EQUAL_AMPLITUDE_ARMS + NATIVE_DETAIL_ARMS + COMMON_REPAIR_ARMS + RECEIVER_RISK_ARMS + INDEPENDENT_HARM_ARMS + FEATURE_RANK_ARMS + RELATIVE_ACTION_ARMS + EXPECTED_UTILITY_ARMS + STEP_CHOICE_ARMS + MULTI_DIRECTION_ARMS + SIGNED_RISK_REPEATS + SIGNED_RISK_ARMS + ACTION_VALUE_REPEATS + ACTION_VALUE_ARMS + DIRECTION_REPEATS + DIRECTION_ARMS + PRIORITY_ARMS + IDENTITY_ARMS + RESPONSE_ARMS + REENTRY_ARMS + SAMPLE_FIELD_REPEATS + SAMPLE_FIELD_ARMS + IMPACT_REPEATS + IMPACT_ARMS + MOTION_TWIN_ARMS + MOTION_ARMS + COORDINATE_REPEATS + COORDINATE_ARMS + STEP_REPLAY_ARMS + LOCAL_STEP_ARMS + PATH_REPLAY_ARMS + FINGERPRINT_ARMS + RANK_REPEATS + PAIR_RANK_ARMS + CANDIDATE_BENEFIT_ARMS + TWIN_RESIDUAL_ARMS + TEMPORAL_REPEATS + TEMPORAL_CRITIC_ARMS + REPEATED_BENEFIT_ARMS + SUPPORTED_REPEATS + SUPPORTED_REPAIR_ARMS + ACTION_SURFACE_ARMS + BAND_SPACE_ARMS + PERIOD_DETAIL_ARMS + RISK_FIELD_ARMS + PACKET_METRIC_ARMS + CONSENSUS_ARMS + COHERENT_MODES_ARMS + WAVE_CONSISTENCY_ARMS + CYCLE_POSTERIOR_ARMS + JOINT_RESIDUAL_ARMS + LOCKED_FACTORIAL_ARMS + FROZEN_GUIDE_ARMS + UNIFIED_G_ARMS + LOCAL_ANCHOR_ARMS + MIXED_READER_ARMS + LOCAL_SEED_ARMS + LOCAL_REPLAY_ARMS + NOISE_ACTION_ARMS + CROSS_REPLAY_ARMS + CENTERED_ARMS + LONG_REPLAY_ARMS + LOW_RANK_ARMS + STUDENT_ARMS + BRANCH_ARMS + ANCHOR_REPEATS + ANCHOR_ARMS + ACTION_REPEATS + ACTION_ARMS + OBSERVABLE_REPEATS + OBSERVABLE_ARMS + RX_BASE + JOINT_ARMS + PATH_ARMS + EFFICIENT_ARMS + SHORT_ARMS + GRID_ARMS + STAGE_ARMS + GRAPH_ARMS + CORRECTIONS + MEDIUM_ARMS + PAIRED_MEDIUM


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
