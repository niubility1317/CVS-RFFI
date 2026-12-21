"""Independent paired analysis on N607 after each motion row freezes."""
import csv
import sys
import tarfile
import time
import numpy as np
from bindings import RUNS,SIM,SPLITS,read,save
from panel import NOISE_REVIEW_ARMS,PATH_CONTRAST_ARMS,EVENT_REPLAY_ARMS,EVENT_DIRECTION_ARMS,VALUE_FIT_ARMS,ACTION_CONTROL_ARMS,DISAGREEMENT_ARMS,COUNTER_FILTER_ARMS,BALANCED_MODES_ARMS,MARGIN_RELEASE_ARMS,CONDITIONAL_RESIDUAL_ARMS,WINDOW_ACTION_ARMS,PEAK_MARGIN_ARMS,LOCAL_FUSION_ARMS,DIRECT_PAIRED_ARMS,MULTI_REFERENCE_ARMS,CONTRAST_GEOMETRY_ARMS,CANDIDATE_TEACHER_ARMS,NATIVE_PAIR_ARMS,REWARD_FIELD_ARMS,MARGIN_COMPONENT_ARMS,COMPLEX_WAVE_ARMS,DUAL_TIMESCALE_ARMS,DYNAMIC_REPLAY_ARMS,JOINT_OUTCOME_ARMS,RAW_RETURN_ARMS,REFERENCE_TRUST_ARMS,MARGIN_TRANSFER_ARMS,FINGERPRINT_EXPERT_ARMS,EDIT_RISK_ARMS,DETAIL_RESIDUAL_ARMS,BRANCH_CALIBRATION_ARMS,NOISE_ROTATION_ARMS,DIVERSITY_REPEAT_ARMS,PACKET_DIVERSITY_ARMS,ANCHOR_STATE_ARMS,SWITCH_COST_ARMS,TWIN_REPEAT_ARMS,TWIN_POLICY_ARMS,GROUP_PROTECTION_ARMS,JOINT_RESPONSE_ARMS,REPLAY_CORRECTION_ARMS,PAIRED_RANKING_ARMS,STEP_RESPONSE_ARMS,EQUAL_AMPLITUDE_ARMS,NATIVE_DETAIL_ARMS,COMMON_REPAIR_ARMS,RECEIVER_RISK_ARMS,INDEPENDENT_HARM_ARMS,FEATURE_RANK_ARMS,RELATIVE_ACTION_ARMS,EXPECTED_UTILITY_ARMS,STEP_CHOICE_ARMS,MULTI_DIRECTION_ARMS,MOTION_ARMS,MOTION_TWIN_ARMS,IMPACT_ARMS,IMPACT_REPEATS,SAMPLE_FIELD_ARMS,SAMPLE_FIELD_REPEATS,REENTRY_ARMS,RESPONSE_ARMS,IDENTITY_ARMS,PRIORITY_ARMS,DIRECTION_ARMS,DIRECTION_REPEATS,ACTION_VALUE_ARMS,ACTION_VALUE_REPEATS,SIGNED_RISK_ARMS,SIGNED_RISK_REPEATS
from paired_lora import RUNS as NAMES
from paired_damage import damage
from predict import modes
from score import load,score,validate
from score_coordinate_seeds import HISTORY

PRIOR="20261217-phase1-iq-motion-field-wisig-lora-m16-r85"
TWINS=__name__=="__main__" and sys.argv[1:]==["motion_twins"]
ARMS=MOTION_TWIN_ARMS if TWINS else MOTION_ARMS
REFS=("TC1","PR5","CFX5")+(("MTF4","MTF5","MTF6","MTF7") if TWINS else ())
RUN="20261217-phase1-iq-motion-twins-wisig-lora-m16-r86" if TWINS else PRIOR
IMPACT=__name__=="__main__" and sys.argv[1:]==["branch_impact"]
if IMPACT:
    RUN="20261217-phase1-iq-branch-impact-wisig-lora-m26-r87"
    ARMS=IMPACT_ARMS
    REFS=("TC1","PR5","CFX1","CFX5","CFX9","CFX13","CFX16")
REPLICAS=__name__=="__main__" and sys.argv[1:]==["branch_replicas"]
if REPLICAS:
    RUN="20261217-phase1-iq-branch-replicas-wisig-lora-m52-r88"
    ORIGINAL="20261217-phase1-iq-branch-impact-wisig-lora-m26-r87"
    PAIRED="20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84"
    ARMS=IMPACT_REPEATS
    REFS=("TC1","PR5",*IMPACT_ARMS,*(f"CFX{i}{s}" for s in ("","B","C") for i in (1,5,9,13,16)))
SAMPLE=__name__=="__main__" and sys.argv[1:]==["sample_field"]
if SAMPLE:
    RUN="20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89"
    ORIGINAL="20261217-phase1-iq-branch-impact-wisig-lora-m26-r87"
    ARMS=SAMPLE_FIELD_ARMS
    REFS=("TC1","PR5","CFX5","BIP0","BIP2","BIP9","BIP11","BIP12")
SAMPLE_REPEAT=__name__=="__main__" and sys.argv[1:]==["sample_replicas"]
if SAMPLE_REPEAT:
    RUN="20261217-phase1-iq-sample-replicas-wisig-lora-m48-r90"
    ORIGINAL="20261217-phase1-iq-branch-impact-wisig-lora-m26-r87"
    PAIRED="20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84"
    IMPACT_PAIR="20261217-phase1-iq-branch-replicas-wisig-lora-m52-r88"
    INITIAL="20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89"
    ARMS=SAMPLE_FIELD_REPEATS
    REFS=("TC1","PR5",*SAMPLE_FIELD_ARMS,*(k+s for s in ("","B","C") for k in
            ("CFX5","BIP0","BIP2","BIP9","BIP11","BIP12")))
REENTRY=__name__=="__main__" and sys.argv[1:]==["noise_reentry"]
if REENTRY:
    RUN="20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91"
    ORIGINAL="20261217-phase1-iq-branch-impact-wisig-lora-m26-r87"
    INITIAL="20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89"
    ARMS=REENTRY_ARMS
    REFS=("TC1","PR5","CFX5","BIP2","BIP12","SFD4","SFD5","SFD11")
RESPONSE=__name__=="__main__" and sys.argv[1:]==["noise_response"]
DIRECTION_REPEAT=__name__=="__main__" and sys.argv[1:]==["direction_replicas"]
ACTION_REPEAT=__name__=="__main__" and sys.argv[1:]==["action_replicas"]
SIGNED_REPEAT=__name__=="__main__" and sys.argv[1:]==["signed_replicas"]
NOISE_REVIEW=__name__=="__main__" and sys.argv[1:]==["noise_review"]
PATH_CONTRAST=NOISE_REVIEW or __name__=="__main__" and sys.argv[1:]==["path_contrast"]
EVENT_REPLAY=PATH_CONTRAST or __name__=="__main__" and sys.argv[1:]==["event_replay"]
EVENT_DIRECTION=EVENT_REPLAY or __name__=="__main__" and sys.argv[1:]==["event_direction"]
VALUE_FIT=EVENT_DIRECTION or __name__=="__main__" and sys.argv[1:]==["value_fit"]
ACTION_CONTROL=VALUE_FIT or __name__=="__main__" and sys.argv[1:]==["action_control"]
DISAGREEMENT=ACTION_CONTROL or __name__=="__main__" and sys.argv[1:]==["disagreement"]
COUNTER_FILTER=DISAGREEMENT or __name__=="__main__" and sys.argv[1:]==["counter_filter"]
BALANCED_MODES=COUNTER_FILTER or __name__=="__main__" and sys.argv[1:]==["balanced_modes"]
MARGIN_RELEASE=BALANCED_MODES or __name__=="__main__" and sys.argv[1:]==["margin_release"]
CONDITIONAL_RESIDUAL=MARGIN_RELEASE or __name__=="__main__" and sys.argv[1:]==["conditional_residual"]
WINDOW_ACTION=CONDITIONAL_RESIDUAL or __name__=="__main__" and sys.argv[1:]==["window_action"]
PEAK_MARGIN=WINDOW_ACTION or __name__=="__main__" and sys.argv[1:]==["peak_margin"]
LOCAL_FUSION=PEAK_MARGIN or __name__=="__main__" and sys.argv[1:]==["local_fusion"]
DIRECT_PAIRED=LOCAL_FUSION or __name__=="__main__" and sys.argv[1:]==["direct_paired"]
MULTI_REFERENCE=DIRECT_PAIRED or __name__=="__main__" and sys.argv[1:]==["multi_reference"]
CONTRAST_GEOMETRY=MULTI_REFERENCE or __name__=="__main__" and sys.argv[1:]==["contrast_geometry"]
CANDIDATE_TEACHER=CONTRAST_GEOMETRY or __name__=="__main__" and sys.argv[1:]==["candidate_teacher"]
NATIVE_PAIR=CANDIDATE_TEACHER or __name__=="__main__" and sys.argv[1:]==["native_pair"]
REWARD_FIELD=NATIVE_PAIR or __name__=="__main__" and sys.argv[1:]==["reward_field"]
MARGIN_COMPONENTS=REWARD_FIELD or __name__=="__main__" and sys.argv[1:]==["margin_components"]
COMPLEX_WAVE=MARGIN_COMPONENTS or __name__=="__main__" and sys.argv[1:]==["complex_wave"]
DUAL_TIMESCALE=COMPLEX_WAVE or __name__=="__main__" and sys.argv[1:]==["dual_timescale"]
DYNAMIC_REPLAY=DUAL_TIMESCALE or __name__=="__main__" and sys.argv[1:]==["dynamic_replay"]
JOINT_OUTCOMES=DYNAMIC_REPLAY or __name__=="__main__" and sys.argv[1:]==["joint_outcomes"]
RAW_RETURN=JOINT_OUTCOMES or __name__=="__main__" and sys.argv[1:]==["raw_return"]
REFERENCE_TRUST=RAW_RETURN or __name__=="__main__" and sys.argv[1:]==["reference_trust"]
MARGIN_TRANSFER=REFERENCE_TRUST or __name__=="__main__" and sys.argv[1:]==["margin_transfer"]
FINGERPRINT_EXPERT=MARGIN_TRANSFER or __name__=="__main__" and sys.argv[1:]==["fingerprint_experts"]
EDIT_RISK=FINGERPRINT_EXPERT or __name__=="__main__" and sys.argv[1:]==["edit_risk"]
DETAIL_RESIDUAL=EDIT_RISK or __name__=="__main__" and sys.argv[1:]==["detail_residual"]
BRANCH_CALIBRATION=DETAIL_RESIDUAL or __name__=="__main__" and sys.argv[1:]==["branch_calibration"]
NOISE_ROTATION=BRANCH_CALIBRATION or __name__=="__main__" and sys.argv[1:]==["noise_rotation"]
DIVERSITY_REPEAT=__name__=="__main__" and sys.argv[1:]==["diversity_repeats"]
PACKET_DIVERSITY=NOISE_ROTATION or DIVERSITY_REPEAT or __name__=="__main__" and sys.argv[1:]==["packet_diversity"]
ANCHOR_STATE=PACKET_DIVERSITY or __name__=="__main__" and sys.argv[1:]==["anchor_state"]
SWITCH_COST=ANCHOR_STATE or __name__=="__main__" and sys.argv[1:]==["switch_cost"]
TWIN_REPEAT=__name__=="__main__" and sys.argv[1:]==["twin_repeats"]
TWIN_POLICY=SWITCH_COST or TWIN_REPEAT or __name__=="__main__" and sys.argv[1:]==["twin_policy"]
GROUP_PROTECTION=TWIN_POLICY or __name__=="__main__" and sys.argv[1:]==["group_protection"]
JOINT_RESPONSE=GROUP_PROTECTION or __name__=="__main__" and sys.argv[1:]==["joint_response"]
REPLAY_CORRECTION=JOINT_RESPONSE or __name__=="__main__" and sys.argv[1:]==["replay_correction"]
PAIRED_RANKING=REPLAY_CORRECTION or __name__=="__main__" and sys.argv[1:]==["paired_ranking"]
STEP_RESPONSE=PAIRED_RANKING or __name__=="__main__" and sys.argv[1:]==["step_response"]
EQUAL_AMPLITUDE=STEP_RESPONSE or __name__=="__main__" and sys.argv[1:]==["equal_amplitude"]
NATIVE_DETAIL=EQUAL_AMPLITUDE or __name__=="__main__" and sys.argv[1:]==["native_detail"]
COMMON_REPAIR=NATIVE_DETAIL or __name__=="__main__" and sys.argv[1:]==["common_repair"]
RECEIVER_RISK=COMMON_REPAIR or __name__=="__main__" and sys.argv[1:]==["receiver_risk"]
INDEPENDENT_HARM=RECEIVER_RISK or __name__=="__main__" and sys.argv[1:]==["independent_harm"]
FEATURE_RANK=INDEPENDENT_HARM or __name__=="__main__" and sys.argv[1:]==["feature_rank"]
RELATIVE_ACTION=FEATURE_RANK or __name__=="__main__" and sys.argv[1:]==["relative_action"]
EXPECTED_UTILITY=RELATIVE_ACTION or __name__=="__main__" and sys.argv[1:]==["expected_utility"]
STEP_CHOICE=EXPECTED_UTILITY or __name__=="__main__" and sys.argv[1:]==["step_choice"]
MULTI=STEP_CHOICE or __name__=="__main__" and sys.argv[1:]==["multi_direction"]
SIGNED_RISK=MULTI or SIGNED_REPEAT or (__name__=="__main__" and sys.argv[1:]==["signed_risk"])
ACTION_VALUE=SIGNED_RISK or ACTION_REPEAT or (__name__=="__main__" and sys.argv[1:]==["action_value"])
DIRECTION=ACTION_VALUE or DIRECTION_REPEAT or (__name__=="__main__" and sys.argv[1:]==["direction_student"])
PRIORITY=DIRECTION or (__name__=="__main__" and sys.argv[1:]==["identity_priority"])
IDENTITY=PRIORITY or (__name__=="__main__" and sys.argv[1:]==["identity_repair"])
if RESPONSE or IDENTITY:
    RUN="20261217-phase1-iq-noise-response-wisig-lora-m32-r92"
    ORIGINAL="20261217-phase1-iq-branch-impact-wisig-lora-m26-r87"
    INITIAL="20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89"
    FROZEN="20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91"
    ARMS=RESPONSE_ARMS
    REFS=("TC1","PR5","CFX5","BIP2","BIP12","SFD4","SFD5","SFD11",*REENTRY_ARMS)
if IDENTITY:
    RUN="20261218-phase1-iq-identity-repair-wisig-lora-m16-r93"
    ARMS=IDENTITY_ARMS
    REFS=("TC1","PR5","CFX5","BIP2","BIP12","SFD4","SFD5","SFD11")
if PRIORITY:
    PREVIOUS=RUN
    RUN="20261218-phase1-iq-identity-priority-wisig-lora-m16-r94"
    ARMS=PRIORITY_ARMS
    REFS=(*REFS,"IDP0","IDP2","IDP4")
if DIRECTION:
    PRIOR_MODEL=RUN
    RUN="20261218-phase1-iq-direction-student-wisig-lora-m32-r96"
    ARMS=DIRECTION_ARMS
    REFS=("TC1","PR5","CFX5","BIP2","BIP12","SFD4","SFD5","SFD11","IPP5","IPP7")
if DIRECTION_REPEAT:
    ORIGINAL_DIRECTION=RUN
    RUN="20261218-phase1-iq-direction-replicas-wisig-lora-m64-r97"
    ARMS=DIRECTION_REPEATS
    REFS=(*REFS,*DIRECTION_ARMS)
if ACTION_VALUE:
    ORIGINAL_DIRECTION=RUN
    RUN="20261218-phase1-iq-action-value-wisig-lora-m32-r98"
    ARMS=ACTION_VALUE_ARMS
    REFS=(*REFS,*DIRECTION_ARMS)
if ACTION_REPEAT:
    ORIGINAL_VALUE=RUN
    RUN="20261218-phase1-iq-action-replicas-wisig-lora-m64-r99"
    ARMS=ACTION_VALUE_REPEATS
    REFS=(*REFS,*ACTION_VALUE_ARMS)
if SIGNED_RISK:
    ORIGINAL_VALUE=RUN
    RUN="20261218-phase1-iq-signed-risk-wisig-lora-m32-r100"
    ARMS=SIGNED_RISK_ARMS
    REFS=("TC1","PR5","CFX5","BIP12","SFD11","DGR0","DGR2","DGR4",*ACTION_VALUE_ARMS)
if SIGNED_REPEAT:
    ORIGINAL_RISK=RUN
    MATCHED_VALUE="20261218-phase1-iq-action-replicas-wisig-lora-m64-r99"
    RUN="20261218-phase1-iq-signed-replicas-wisig-lora-m64-r101"
    ARMS=SIGNED_RISK_REPEATS
    REFS=(*REFS,*SIGNED_RISK_ARMS,"AVP14B","AVP14C")
if MULTI:
    ORIGINAL_RISK=RUN
    RUN="20261218-phase1-iq-multiple-directions-wisig-lora-m64-r103"
    ARMS=MULTI_DIRECTION_ARMS
    REFS=("TC1","PR5","CFX5","BIP12","SFD11","DGR0","DGR4","DGR10","DGR14",
          "AVP14","SRK0","SRK1","SRK4","SRK5")
if STEP_CHOICE:
    ORIGINAL_MULTI=RUN
    RUN="20261218-phase1-iq-step-choice-wisig-lora-m64-r105"
    ARMS=STEP_CHOICE_ARMS
    REFS=(*REFS,"MDR20","MDR21","MDR28","MDR29")
if EXPECTED_UTILITY:
    ORIGINAL_STEP=RUN
    RUN="20261218-phase1-iq-expected-utility-wisig-lora-m64-r106"
    ARMS=EXPECTED_UTILITY_ARMS
    REFS=(*REFS,*STEP_CHOICE_ARMS)
if RELATIVE_ACTION:
    ORIGINAL_EXPECTED=RUN
    RUN="20261218-phase1-iq-relative-action-wisig-lora-m64-r107"
    ARMS=RELATIVE_ACTION_ARMS
    REFS=("TC1","PR5","CFX5","BIP12","SFD11","AVP14","SRK1","MDR20","MDR28","STC8","STC13","STC15","EVC8","EVC15","EVC28","EVC29")
if FEATURE_RANK:
    ORIGINAL_RELATIVE=RUN
    RUN="20261218-phase1-iq-feature-rank-wisig-lora-m64-r108"
    ARMS=FEATURE_RANK_ARMS
    REFS=(*REFS,*RELATIVE_ACTION_ARMS)
if INDEPENDENT_HARM:
    ORIGINAL_FEATURE=RUN
    RUN="20261218-phase1-iq-independent-harm-wisig-lora-m96-r110"
    ARMS=INDEPENDENT_HARM_ARMS
    REFS=("TC1","PR5","CFX5","BIP12","SFD11","AVP14","SRK1","MDR20","MDR28","STC8","STC13","STC15","EVC8","EVC15","EVC28","EVC29","RAC0","RAC2","RAC4","RAC6","RAC10","RAC26","RAC30","AFC3","AFC6","AFC23","AFC31")
if RECEIVER_RISK:
    ORIGINAL_INDEPENDENT=RUN
    RUN="20261218-phase1-iq-receiver-risk-wisig-lora-m96-r111"
    ARMS=RECEIVER_RISK_ARMS
    REFS=(*REFS,*INDEPENDENT_HARM_ARMS[12:24])
if COMMON_REPAIR:
    ORIGINAL_RECEIVER=RUN
    RUN="20261218-phase1-iq-common-repair-wisig-lora-m48-r113"
    ARMS=COMMON_REPAIR_ARMS
    REFS=("TC1","PR5","CFX5","SFD11","AVP14","SRK1","RAC10","RAC30","DHP20","DHP22","DHP40","RBG20","RBG28","RBG47")
if NATIVE_DETAIL:
    ORIGINAL_COMMON=RUN
    RUN="20261218-phase1-iq-native-detail-wisig-lora-m48-r114"
    ARMS=NATIVE_DETAIL_ARMS
    REFS=(*REFS,"CPR7","CPR10","CPR13","CPR19","CPR22")
if EQUAL_AMPLITUDE:
    ORIGINAL_DETAIL=RUN
    RUN="20261218-phase1-iq-equal-amplitude-wisig-lora-m48-r115"
    ARMS=EQUAL_AMPLITUDE_ARMS
    REFS=(*REFS,*(NATIVE_DETAIL_ARMS[i] for i in (2,3,8,9,14,15,20,21)))
if STEP_RESPONSE:
    ORIGINAL_AMPLITUDE=RUN
    RUN="20261218-phase1-iq-step-response-wisig-lora-m48-r117"
    ARMS=STEP_RESPONSE_ARMS
    REFS=(*REFS,*(EQUAL_AMPLITUDE_ARMS[i] for i in (1,7,10,12,13,16,19)))
if PAIRED_RANKING:
    ORIGINAL_RESPONSE=RUN
    RUN="20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118"
    ARMS=PAIRED_RANKING_ARMS
    REFS=(*REFS,*STEP_RESPONSE_ARMS[:6],*(STEP_RESPONSE_ARMS[i] for i in (7,13,15,17,19)))
if REPLAY_CORRECTION:
    ORIGINAL_RANKING=RUN
    RUN="20261218-phase1-iq-replay-correction-wisig-lora-m64-r119"
    ARMS=REPLAY_CORRECTION_ARMS
    REFS=(*REFS,*PAIRED_RANKING_ARMS)
if JOINT_RESPONSE:
    RUN="20261218-phase1-iq-joint-response-wisig-lora-m64-r120"
    ARMS=JOINT_RESPONSE_ARMS
if GROUP_PROTECTION:
    ORIGINAL_JOINT=RUN
    RUN="20261218-phase1-iq-group-protection-wisig-lora-m64-r122"
    ARMS=GROUP_PROTECTION_ARMS
    REFS=(*REFS,*JOINT_RESPONSE_ARMS)
if TWIN_POLICY:
    ORIGINAL_PROTECTION=RUN
    RUN="20261218-phase1-iq-twin-policy-wisig-lora-m64-r123"
    ARMS=TWIN_POLICY_ARMS
    REFS=(*REFS,*GROUP_PROTECTION_ARMS)
if SWITCH_COST:
    ORIGINAL_TWIN=RUN
    RUN="20261218-phase1-iq-switch-cost-wisig-lora-m64-r126"
    ARMS=SWITCH_COST_ARMS
    REFS=(*REFS,*TWIN_POLICY_ARMS)
if ANCHOR_STATE:
    ORIGINAL_SWITCH=RUN
    RUN="20261218-phase1-iq-anchor-state-wisig-lora-m64-r127"
    ARMS=ANCHOR_STATE_ARMS
    REFS=(*REFS,*SWITCH_COST_ARMS)
if PACKET_DIVERSITY:
    ORIGINAL_ANCHOR=RUN
    RUN="20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128"
    ARMS=PACKET_DIVERSITY_ARMS
    REFS=(*REFS,*ANCHOR_STATE_ARMS)
if NOISE_ROTATION:
    ORIGINAL_DIVERSITY=RUN
    RUN="20261219-phase1-iq-noise-rotation-wisig-lora-m64-r130"
    ARMS=NOISE_ROTATION_ARMS
    REFS=("TC1","PR5","AVP14","SRK1","SIR1","GPR22","TWP16","TWP24","TWP31","SWC16",
          *ANCHOR_STATE_ARMS[16:24],*PACKET_DIVERSITY_ARMS)
if BRANCH_CALIBRATION:
    ORIGINAL_ROTATION=RUN
    RUN="20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131"
    ARMS=BRANCH_CALIBRATION_ARMS
    REFS=(*REFS,*NOISE_ROTATION_ARMS)
if DETAIL_RESIDUAL:
    ORIGINAL_BCL=RUN
    RUN="20261219-phase1-iq-detail-residual-wisig-lora-m32-r132"
    ARMS=DETAIL_RESIDUAL_ARMS
    REFS=(*REFS,*BRANCH_CALIBRATION_ARMS)
if EDIT_RISK:
    ORIGINAL_DETAIL=RUN
    RUN="20261219-phase1-iq-edit-risk-wisig-lora-m32-r133"
    ARMS=EDIT_RISK_ARMS
    REFS=(*REFS,*DETAIL_RESIDUAL_ARMS)
if FINGERPRINT_EXPERT:
    ORIGINAL_EDIT_RISK=RUN
    RUN="20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134"
    ARMS=FINGERPRINT_EXPERT_ARMS
    REFS=(*REFS,*EDIT_RISK_ARMS)
if MARGIN_TRANSFER:
    ORIGINAL_FPE=RUN
    RUN="20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135"
    ARMS=MARGIN_TRANSFER_ARMS
    REFS=(*REFS,*FINGERPRINT_EXPERT_ARMS)
if REFERENCE_TRUST:
    ORIGINAL_MTR=RUN
    RUN="20261219-phase1-iq-reference-trust-wisig-lora-m32-r136"
    ARMS=REFERENCE_TRUST_ARMS
    REFS=(*REFS,*MARGIN_TRANSFER_ARMS)
if RAW_RETURN:
    ORIGINAL_RLT=RUN
    RUN="20261219-phase1-iq-raw-return-wisig-lora-m32-r137"
    ARMS=RAW_RETURN_ARMS
    REFS=(*REFS,*REFERENCE_TRUST_ARMS)
if JOINT_OUTCOMES:
    ORIGINAL_RWR=RUN
    RUN="20261219-phase1-iq-joint-outcomes-wisig-lora-m32-r138"
    ARMS=JOINT_OUTCOME_ARMS
    REFS=(*REFS,*RAW_RETURN_ARMS)
if DYNAMIC_REPLAY:
    ORIGINAL_JOC=RUN
    RUN="20261219-phase1-iq-dynamic-replay-wisig-lora-m48-r139"
    ARMS=DYNAMIC_REPLAY_ARMS
    REFS=(*REFS,*JOINT_OUTCOME_ARMS)
if DUAL_TIMESCALE:
    ORIGINAL_DYN=RUN
    RUN="20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140"
    ARMS=DUAL_TIMESCALE_ARMS
    REFS=(*REFS,*DYNAMIC_REPLAY_ARMS)
if COMPLEX_WAVE:
    ORIGINAL_DTS=RUN
    RUN="20261219-phase1-iq-complex-wave-wisig-lora-m48-r141"
    ARMS=COMPLEX_WAVE_ARMS
    REFS=(*REFS,*DUAL_TIMESCALE_ARMS)
if MARGIN_COMPONENTS:
    ORIGINAL_SCW=RUN
    RUN="20261219-phase1-iq-identity-direction-wisig-lora-m60-r142"
    ARMS=MARGIN_COMPONENT_ARMS
    REFS=(*REFS,*COMPLEX_WAVE_ARMS)
if REWARD_FIELD:
    ORIGINAL_IDR=RUN
    RUN="20261219-phase1-iq-reward-field-wisig-lora-m96-r143"
    ARMS=REWARD_FIELD_ARMS
    REFS=(*REFS,*MARGIN_COMPONENT_ARMS)
if NATIVE_PAIR:
    ORIGINAL_RFD=RUN
    RUN="20261219-phase1-iq-native-pair-wisig-lora-m96-r144"
    ARMS=NATIVE_PAIR_ARMS
    REFS=(*REFS,*REWARD_FIELD_ARMS)
if CANDIDATE_TEACHER:
    ORIGINAL_NPR=RUN
    RUN="20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145"
    ARMS=CANDIDATE_TEACHER_ARMS
    REFS=(*REFS,*NATIVE_PAIR_ARMS)
if CONTRAST_GEOMETRY:
    ORIGINAL_CKD=RUN
    RUN="20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146"
    ARMS=CONTRAST_GEOMETRY_ARMS
    REFS=(*REFS,*CANDIDATE_TEACHER_ARMS)
if MULTI_REFERENCE:
    ORIGINAL_CGE=RUN
    RUN="20261219-phase1-iq-multi-reference-wisig-lora-m128-r147"
    ARMS=MULTI_REFERENCE_ARMS
    REFS=(*REFS,*CONTRAST_GEOMETRY_ARMS)
if DIRECT_PAIRED:
    ORIGINAL_MCR=RUN
    RUN="20261219-phase1-iq-direct-paired-wisig-lora-m128-r148"
    ARMS=DIRECT_PAIRED_ARMS
    REFS=(*REFS,*MULTI_REFERENCE_ARMS)
if LOCAL_FUSION:
    ORIGINAL_DPC=RUN
    RUN="20261219-phase1-iq-local-fusion-wisig-lora-m128-r149"
    ARMS=LOCAL_FUSION_ARMS
    REFS=(*REFS,*DIRECT_PAIRED_ARMS)
if PEAK_MARGIN:
    ORIGINAL_LCF=RUN
    RUN="20261219-phase1-iq-peak-margin-wisig-lora-m128-r150"
    ARMS=PEAK_MARGIN_ARMS
    REFS=(*REFS,*LOCAL_FUSION_ARMS)
if WINDOW_ACTION:
    ORIGINAL_CPK=RUN
    RUN="20261220-phase1-iq-window-action-wisig-lora-m128-r151"
    ARMS=WINDOW_ACTION_ARMS
    REFS=(*REFS,*PEAK_MARGIN_ARMS)
if CONDITIONAL_RESIDUAL:
    ORIGINAL_WAC=RUN
    RUN="20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152"
    ARMS=CONDITIONAL_RESIDUAL_ARMS
    REFS=(*REFS,*WINDOW_ACTION_ARMS)
if MARGIN_RELEASE:
    ORIGINAL_CNR=RUN
    RUN="20261220-phase1-iq-margin-release-wisig-lora-m320-r153"
    ARMS=MARGIN_RELEASE_ARMS
    REFS=(*REFS,*CONDITIONAL_RESIDUAL_ARMS)
if BALANCED_MODES:
    ORIGINAL_MRL=RUN
    RUN="20261220-phase1-iq-balanced-modes-wisig-lora-m320-r154"
    ARMS=BALANCED_MODES_ARMS
    REFS=(*REFS,*MARGIN_RELEASE_ARMS)
if COUNTER_FILTER:
    ORIGINAL_BMR=RUN
    RUN="20261220-phase1-iq-counter-filter-fix-wisig-lora-m320-r155"
    ARMS=COUNTER_FILTER_ARMS
    REFS=(*REFS,*BALANCED_MODES_ARMS)
if DISAGREEMENT:
    ORIGINAL_CFL=RUN
    RUN="20261220-phase1-iq-disagreement-wisig-lora-m320-r156"
    ARMS=DISAGREEMENT_ARMS
    REFS=(*REFS,*COUNTER_FILTER_ARMS)
if ACTION_CONTROL:
    ORIGINAL_DSR=RUN
    RUN="20261220-phase1-iq-action-control-wisig-lora-m320-r157"
    ARMS=ACTION_CONTROL_ARMS
    REFS=(*REFS,*DISAGREEMENT_ARMS)
if VALUE_FIT:
    ORIGINAL_AXC=RUN
    RUN="20261220-phase1-iq-value-fit-wisig-lora-m320-r158"
    ARMS=VALUE_FIT_ARMS
    REFS=(*REFS,*ACTION_CONTROL_ARMS)
if EVENT_DIRECTION:
    ORIGINAL_VFN=RUN
    RUN="20261221-phase1-iq-event-direction-wisig-lora-m320-r159"
    ARMS=EVENT_DIRECTION_ARMS
    REFS=(*REFS,*VALUE_FIT_ARMS)
if EVENT_REPLAY:
    ORIGINAL_ECD=RUN
    RUN="20261221-phase1-iq-event-replay-wisig-lora-m320-r160"
    ARMS=EVENT_REPLAY_ARMS
    REFS=(*REFS,*EVENT_DIRECTION_ARMS)
if PATH_CONTRAST:
    ORIGINAL_ERP=RUN
    RUN="20261221-phase1-iq-path-contrast-fix-wisig-lora-m320-r161"
    ARMS=PATH_CONTRAST_ARMS
    REFS=(*REFS,*EVENT_REPLAY_ARMS)
if NOISE_REVIEW:
    ORIGINAL_PXC=RUN
    RUN="20261221-phase1-iq-noise-review-wisig-lora-m320-r162"
    ARMS=NOISE_REVIEW_ARMS
    REFS=(*REFS,*PATH_CONTRAST_ARMS)
if DIVERSITY_REPEAT:
    ORIGINAL_DIVERSITY=RUN
    RUN="20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129"
    ARMS=DIVERSITY_REPEAT_ARMS
    REFS=("TC1","PR5","AVP14","SRK1","SIR1","GPR22","TWP16","TWP24","TWP31","SWC16",
          *ANCHOR_STATE_ARMS[16:24],*PACKET_DIVERSITY_ARMS)
if TWIN_REPEAT:
    ORIGINAL_TWIN=RUN
    RUN="20261218-phase1-iq-twin-repeats-wisig-lora-m128-r125"
    ARMS=TWIN_REPEAT_ARMS
    REFS=("TC1","PR5","AVP14","SRK1","CPR7","SIR1","GPR22",*TWIN_POLICY_ARMS)
REMOTE=RUNS/RUN
ROOT=RUNS/(RUN+"-scores")


def first(key):
    if MARGIN_RELEASE:
        return ARMS[ARMS.index(key)//20*20]
    if REWARD_FIELD:
        return ARMS[ARMS.index(key)//8*8]
    if MARGIN_COMPONENTS:
        return ARMS[ARMS.index(key)//5*5]
    if DETAIL_RESIDUAL:
        return ARMS[ARMS.index(key)//4*4]
    if PAIRED_RANKING:
        return ARMS[ARMS.index(key)//8*8]
    if NATIVE_DETAIL:
        return ARMS[ARMS.index(key)//6*6]
    if COMMON_REPAIR:
        return ARMS[ARMS.index(key)//3*3]
    if INDEPENDENT_HARM:
        return ARMS[ARMS.index(key)//12*12]
    if STEP_CHOICE:
        return ARMS[ARMS.index(key)&~7]
    if ACTION_VALUE:
        return ARMS[ARMS.index(key)&~3]
    if DIRECTION:
        return ARMS[ARMS.index(key)&~1]
    if IDENTITY:
        return key
    if REENTRY or RESPONSE:
        return ARMS[ARMS.index(key)&~3]
    if SAMPLE or SAMPLE_REPEAT:
        return ARMS[ARMS.index(key)//3*3]
    if REPLICAS:
        return IMPACT_ARMS[min(9,IMPACT_ARMS.index(key[:-1])//3*3)]+key[-1]
    if IMPACT:
        return ARMS[min(9,ARMS.index(key)//3*3)]
    return ARMS[ARMS.index(key)&~1]


def compare_packed(hits,rx,arms,refs):
    """Same six-view paired counts and identical first-seed receiver draws as compare."""
    receivers,index=np.unique(rx,return_inverse=True)
    count=len(receivers)
    sizes=np.bincount(index)*6
    draws=np.random.default_rng(2026122502).integers(count,size=(20000,count))
    weights=np.stack([(draws==j).sum(1) for j in range(count)]).astype(np.float64)
    denom=sizes@weights
    order=(*refs,*arms)
    per_rx=[]
    totals=[]
    masks=[]
    for key in order:
        y=hits[key]
        if y.shape!=(7,len(rx)) or y.dtype!=np.bool_:
            raise ValueError("Expected boolean hits on clean and all six paired views")
        per_rx.append(np.bincount(index,weights=y[1:].sum(0)))
        totals.append([y[1:].sum(),y[0].sum(),y[-1].sum()])
        masks.append(np.packbits(y[1:]))
    per_rx=np.stack(per_rx)
    totals=np.stack(totals)
    masks=np.stack(masks)
    bits=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1).astype(np.uint8)
    for i in range(len(refs),len(order)):
        for start in range(0,i,96):
            end=min(i,start+96)
            common=bits[masks[start:end]&masks[i]].sum(1,dtype=np.int64)
            change=totals[i]-totals[start:end]
            net=per_rx[i]-per_rx[start:end]
            boot=100*(net@weights)/denom
            low,high=np.quantile(boot,[.025,.975],axis=1)
            for j,k in enumerate(range(start,end)):
                gained=totals[i,0]-common[j]
                lost=totals[k,0]-common[j]
                d,clean,urban=change[j]
                yield [order[i],order[k],int(gained),int(lost),int(d),count,
                       int((net[j]>0).sum()),int((net[j]<0).sum()),d/sizes.sum()*100,
                       clean/len(rx)*100,urban/len(rx)*100,low[j],high[j]]


def compare(hits,rx):
    receivers,index=np.unique(rx,return_inverse=True)
    count=len(receivers)
    sizes=np.bincount(index)*6
    draws=np.random.default_rng(2026122502).integers(count,size=(20000,count))
    for i,a in enumerate(ARMS):
        previous=(*REFS,*ARMS[:i])
        if REPLICAS or SAMPLE_REPEAT:
            previous=tuple(k for k in previous if k in ("TC1","PR5") or k.endswith(a[-1]))
        for other in previous:
            diff=hits[a].astype(int)-hits[other].astype(int)
            d=diff[1:]
            net=np.bincount(index,weights=d.sum(0))
            boot=100*net[draws].sum(1)/sizes[draws].sum(1)
            yield [a,other,int((d>0).sum()),int((d<0).sum()),int(d.sum()),count,
                   int((net>0).sum()),int((net<0).sum()),d.mean()*100,diff[0].mean()*100,
                   diff[-1].mean()*100,*np.quantile(boot,[.025,.975])]


def main():
    sys.path.insert(0,str(SIM))
    from experiments.pamf_lora_main.data import TARGET
    archive=HISTORY/"official-target.zip"
    meta=read(HISTORY/"config.json")
    if not archive.is_file() or not (RUNS/(NAMES["coordinate_fusion"]+"-scores")/"finished.json").is_file():
        raise ValueError("Original coordinate reference is incomplete")
    ROOT.mkdir(mode=0o700)

    def locate(key,side):
        if key in ARMS:
            return (ROOT if side=="lora" else REMOTE)/side/key
        if NOISE_REVIEW and key in PATH_CONTRAST_ARMS:
            return RUNS/(ORIGINAL_PXC+"-scores" if side=="lora" else ORIGINAL_PXC)/side/key
        if PATH_CONTRAST and key in EVENT_REPLAY_ARMS:
            return RUNS/(ORIGINAL_ERP+"-scores" if side=="lora" else ORIGINAL_ERP)/side/key
        if EVENT_REPLAY and key in EVENT_DIRECTION_ARMS:
            return RUNS/(ORIGINAL_ECD+"-scores" if side=="lora" else ORIGINAL_ECD)/side/key
        if EVENT_DIRECTION and key in VALUE_FIT_ARMS:
            return RUNS/(ORIGINAL_VFN+"-scores" if side=="lora" else ORIGINAL_VFN)/side/key
        if VALUE_FIT and key in ACTION_CONTROL_ARMS:
            return RUNS/(ORIGINAL_AXC+"-scores" if side=="lora" else ORIGINAL_AXC)/side/key
        if ACTION_CONTROL and key in DISAGREEMENT_ARMS:
            return RUNS/(ORIGINAL_DSR+"-scores" if side=="lora" else ORIGINAL_DSR)/side/key
        if DISAGREEMENT and key in COUNTER_FILTER_ARMS:
            return RUNS/(ORIGINAL_CFL+"-scores" if side=="lora" else ORIGINAL_CFL)/side/key
        if COUNTER_FILTER and key in BALANCED_MODES_ARMS:
            return RUNS/(ORIGINAL_BMR+"-scores" if side=="lora" else ORIGINAL_BMR)/side/key
        if BALANCED_MODES and key in MARGIN_RELEASE_ARMS:
            return RUNS/(ORIGINAL_MRL+"-scores" if side=="lora" else ORIGINAL_MRL)/side/key
        if MARGIN_RELEASE and key in CONDITIONAL_RESIDUAL_ARMS:
            return RUNS/(ORIGINAL_CNR+"-scores" if side=="lora" else ORIGINAL_CNR)/side/key
        if CONDITIONAL_RESIDUAL and key in WINDOW_ACTION_ARMS:
            return RUNS/(ORIGINAL_WAC+"-scores" if side=="lora" else ORIGINAL_WAC)/side/key
        if WINDOW_ACTION and key in PEAK_MARGIN_ARMS:
            return RUNS/(ORIGINAL_CPK+"-scores" if side=="lora" else ORIGINAL_CPK)/side/key
        if PEAK_MARGIN and key in LOCAL_FUSION_ARMS:
            return RUNS/(ORIGINAL_LCF+"-scores" if side=="lora" else ORIGINAL_LCF)/side/key
        if LOCAL_FUSION and key in DIRECT_PAIRED_ARMS:
            return RUNS/(ORIGINAL_DPC+"-scores" if side=="lora" else ORIGINAL_DPC)/side/key
        if DIRECT_PAIRED and key in MULTI_REFERENCE_ARMS:
            return RUNS/(ORIGINAL_MCR+"-scores" if side=="lora" else ORIGINAL_MCR)/side/key
        if MULTI_REFERENCE and key in CONTRAST_GEOMETRY_ARMS:
            return RUNS/(ORIGINAL_CGE+"-scores" if side=="lora" else ORIGINAL_CGE)/side/key
        if CONTRAST_GEOMETRY and key in CANDIDATE_TEACHER_ARMS:
            return RUNS/(ORIGINAL_CKD+"-scores" if side=="lora" else ORIGINAL_CKD)/side/key
        if CANDIDATE_TEACHER and key in NATIVE_PAIR_ARMS:
            return RUNS/(ORIGINAL_NPR+"-scores" if side=="lora" else ORIGINAL_NPR)/side/key
        if NATIVE_PAIR and key in REWARD_FIELD_ARMS:
            return RUNS/(ORIGINAL_RFD+"-scores" if side=="lora" else ORIGINAL_RFD)/side/key
        if REWARD_FIELD and key in MARGIN_COMPONENT_ARMS:
            return RUNS/(ORIGINAL_IDR+"-scores" if side=="lora" else ORIGINAL_IDR)/side/key
        if MARGIN_COMPONENTS and key in COMPLEX_WAVE_ARMS:
            return RUNS/(ORIGINAL_SCW+"-scores" if side=="lora" else ORIGINAL_SCW)/side/key
        if COMPLEX_WAVE and key in DUAL_TIMESCALE_ARMS:
            return RUNS/(ORIGINAL_DTS+"-scores" if side=="lora" else ORIGINAL_DTS)/side/key
        if DUAL_TIMESCALE and key in DYNAMIC_REPLAY_ARMS:
            return RUNS/(ORIGINAL_DYN+"-scores" if side=="lora" else ORIGINAL_DYN)/side/key
        if DYNAMIC_REPLAY and key in JOINT_OUTCOME_ARMS:
            return RUNS/(ORIGINAL_JOC+"-scores" if side=="lora" else ORIGINAL_JOC)/side/key
        if JOINT_OUTCOMES and key in RAW_RETURN_ARMS:
            return RUNS/(ORIGINAL_RWR+"-scores" if side=="lora" else ORIGINAL_RWR)/side/key
        if RAW_RETURN and key in REFERENCE_TRUST_ARMS:
            return RUNS/(ORIGINAL_RLT+"-scores" if side=="lora" else ORIGINAL_RLT)/side/key
        if REFERENCE_TRUST and key in MARGIN_TRANSFER_ARMS:
            return RUNS/(ORIGINAL_MTR+"-scores" if side=="lora" else ORIGINAL_MTR)/side/key
        if MARGIN_TRANSFER and key in FINGERPRINT_EXPERT_ARMS:
            return RUNS/(ORIGINAL_FPE+"-scores" if side=="lora" else ORIGINAL_FPE)/side/key
        if FINGERPRINT_EXPERT and key in EDIT_RISK_ARMS:
            return RUNS/(ORIGINAL_EDIT_RISK+"-scores" if side=="lora" else ORIGINAL_EDIT_RISK)/side/key
        if EDIT_RISK and key in DETAIL_RESIDUAL_ARMS:
            return RUNS/(ORIGINAL_DETAIL+"-scores" if side=="lora" else ORIGINAL_DETAIL)/side/key
        if DETAIL_RESIDUAL and key in BRANCH_CALIBRATION_ARMS:
            return RUNS/(ORIGINAL_BCL+"-scores" if side=="lora" else ORIGINAL_BCL)/side/key
        if BRANCH_CALIBRATION and key in NOISE_ROTATION_ARMS:
            return RUNS/(ORIGINAL_ROTATION+"-scores" if side=="lora" else ORIGINAL_ROTATION)/side/key
        if (DIVERSITY_REPEAT or NOISE_ROTATION) and key in PACKET_DIVERSITY_ARMS:
            return RUNS/(ORIGINAL_DIVERSITY+"-scores" if side=="lora" else ORIGINAL_DIVERSITY)/side/key
        if PACKET_DIVERSITY and key in ANCHOR_STATE_ARMS:
            return RUNS/(ORIGINAL_ANCHOR+"-scores" if side=="lora" else ORIGINAL_ANCHOR)/side/key
        if ANCHOR_STATE and key in SWITCH_COST_ARMS:
            return RUNS/(ORIGINAL_SWITCH+"-scores" if side=="lora" else ORIGINAL_SWITCH)/side/key
        if (TWIN_REPEAT or SWITCH_COST) and key in TWIN_POLICY_ARMS:
            return RUNS/(ORIGINAL_TWIN+"-scores" if side=="lora" else ORIGINAL_TWIN)/side/key
        if TWIN_POLICY and key in GROUP_PROTECTION_ARMS:
            return RUNS/(ORIGINAL_PROTECTION+"-scores" if side=="lora" else ORIGINAL_PROTECTION)/side/key
        if GROUP_PROTECTION and key in JOINT_RESPONSE_ARMS:
            return RUNS/(ORIGINAL_JOINT+"-scores" if side=="lora" else ORIGINAL_JOINT)/side/key
        if REPLAY_CORRECTION and key in PAIRED_RANKING_ARMS:
            return RUNS/(ORIGINAL_RANKING+"-scores" if side=="lora" else ORIGINAL_RANKING)/side/key
        if PAIRED_RANKING and key in STEP_RESPONSE_ARMS:
            return RUNS/(ORIGINAL_RESPONSE+"-scores" if side=="lora" else ORIGINAL_RESPONSE)/side/key
        if STEP_RESPONSE and key in EQUAL_AMPLITUDE_ARMS:
            return RUNS/(ORIGINAL_AMPLITUDE+"-scores" if side=="lora" else ORIGINAL_AMPLITUDE)/side/key
        if EQUAL_AMPLITUDE and key in NATIVE_DETAIL_ARMS:
            return RUNS/(ORIGINAL_DETAIL+"-scores" if side=="lora" else ORIGINAL_DETAIL)/side/key
        if NATIVE_DETAIL and key in COMMON_REPAIR_ARMS:
            return RUNS/(ORIGINAL_COMMON+"-scores" if side=="lora" else ORIGINAL_COMMON)/side/key
        if COMMON_REPAIR and key in RECEIVER_RISK_ARMS:
            return RUNS/(ORIGINAL_RECEIVER+"-scores" if side=="lora" else ORIGINAL_RECEIVER)/side/key
        if RECEIVER_RISK and key in INDEPENDENT_HARM_ARMS:
            return RUNS/(ORIGINAL_INDEPENDENT+"-scores" if side=="lora" else ORIGINAL_INDEPENDENT)/side/key
        if INDEPENDENT_HARM and key in FEATURE_RANK_ARMS:
            return RUNS/(ORIGINAL_FEATURE+"-scores" if side=="lora" else ORIGINAL_FEATURE)/side/key
        if FEATURE_RANK and key in RELATIVE_ACTION_ARMS:
            return RUNS/(ORIGINAL_RELATIVE+"-scores" if side=="lora" else ORIGINAL_RELATIVE)/side/key
        if RELATIVE_ACTION and key in EXPECTED_UTILITY_ARMS:
            return RUNS/(ORIGINAL_EXPECTED+"-scores" if side=="lora" else ORIGINAL_EXPECTED)/side/key
        if EXPECTED_UTILITY and key in STEP_CHOICE_ARMS:
            return RUNS/(ORIGINAL_STEP+"-scores" if side=="lora" else ORIGINAL_STEP)/side/key
        if STEP_CHOICE and key in MULTI_DIRECTION_ARMS:
            return RUNS/(ORIGINAL_MULTI+"-scores" if side=="lora" else ORIGINAL_MULTI)/side/key
        if (MULTI or SIGNED_REPEAT) and key in SIGNED_RISK_ARMS:
            return RUNS/(ORIGINAL_RISK+"-scores" if side=="lora" else ORIGINAL_RISK)/side/key
        if SIGNED_REPEAT and key in ACTION_VALUE_REPEATS:
            return RUNS/(MATCHED_VALUE+"-scores" if side=="lora" else MATCHED_VALUE)/side/key
        if (ACTION_REPEAT or SIGNED_RISK) and key in ACTION_VALUE_ARMS:
            return RUNS/(ORIGINAL_VALUE+"-scores" if side=="lora" else ORIGINAL_VALUE)/side/key
        if (DIRECTION_REPEAT or ACTION_VALUE) and key in DIRECTION_ARMS:
            return RUNS/(ORIGINAL_DIRECTION+"-scores" if side=="lora" else ORIGINAL_DIRECTION)/side/key
        if DIRECTION and key in PRIORITY_ARMS:
            return RUNS/(PRIOR_MODEL+"-scores" if side=="lora" else PRIOR_MODEL)/side/key
        if PRIORITY and key in IDENTITY_ARMS:
            return RUNS/(PREVIOUS+"-scores" if side=="lora" else PREVIOUS)/side/key
        if RESPONSE and key in REENTRY_ARMS:
            return RUNS/(FROZEN+"-scores" if side=="lora" else FROZEN)/side/key
        if (SAMPLE_REPEAT or REENTRY or RESPONSE or IDENTITY) and key in SAMPLE_FIELD_ARMS:
            return RUNS/(INITIAL+"-scores" if side=="lora" else INITIAL)/side/key
        if SAMPLE_REPEAT and key in IMPACT_REPEATS:
            return RUNS/(IMPACT_PAIR+"-scores" if side=="lora" else IMPACT_PAIR)/side/key
        if (REPLICAS or SAMPLE or SAMPLE_REPEAT or REENTRY or RESPONSE or IDENTITY) and key in IMPACT_ARMS:
            return RUNS/(ORIGINAL+"-scores" if side=="lora" else ORIGINAL)/side/key
        if (REPLICAS or SAMPLE_REPEAT) and key.startswith("CFX") and key[-1] in "BC":
            return RUNS/(PAIRED+"-scores" if side=="lora" else PAIRED)/side/key
        if key in MOTION_ARMS:
            return RUNS/(PRIOR+"-scores" if side=="lora" else PRIOR)/side/key
        if key.startswith("CFX"):
            prior=NAMES["coordinate_fusion"]
            root=RUNS/(prior+"-scores")/"scores" if side=="lora" else RUNS
            return root/prior/side/key
        if side=="lora":
            return HISTORY/"scores"/meta["mapping"][key]/side/key
        return RUNS/meta["wisig_mapping"][key]/side/key

    pending=list(ARMS)
    deadline=time.monotonic()+8*3600
    while pending or not (REMOTE/"remote_complete.json").is_file():
        if time.monotonic()>deadline:
            raise TimeoutError("Waiting for the complete coordinate matrix")
        if (REMOTE/"state.json").exists():
            state=read(REMOTE/"state.json")
            if state["failed"]:
                raise RuntimeError(state["failed"])
            for key in pending.copy():
                if "lora-predict-"+first(key) not in state["done"]:
                    continue
                dest=locate(key,"lora")
                dest.mkdir(parents=True)
                for f in ("complete.json","predictions.npz"):
                    (dest/f).symlink_to(REMOTE/"lora"/key/f)
                score(dest,"lora",key,archive)
                pending.remove(key)
        if pending or not (REMOTE/"remote_complete.json").is_file():
            time.sleep(60)
    summaries={}
    difficult={}
    with tarfile.open(ROOT/"results.tar.gz","x:gz") as tar:
        for side in ("lora","wisig"):
            groups=SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
            labels=archive if side=="lora" else None
            base,truth,meta_rx=load(locate("TC1",side),side,"TC1",labels)
            paths={a:str(locate(a,side)) for a in (*REFS,*ARMS)}
            save(ROOT/("damage-"+side+".json"),damage(side,paths,labels))
            hits={}
            for key in paths:
                array,_=validate(locate(key,side),side,key,groups)
                if not np.array_equal(base[:,:,0],array[:,:,0]):
                    raise ValueError("Different blind input")
                hits[key]=array[:,:,modes(key).index("restored")]==truth
            with (ROOT/("paired-"+side+".csv")).open("x",encoding="utf8",newline="") as f:
                w=csv.writer(f)
                w.writerow(["a","b","fix","harm","net","receivers","rx_up","rx_down","delta_pp",
                            "clean_pp","low_urban_pp","lower","upper"])
                if MARGIN_RELEASE:
                    w.writerows(compare_packed(hits,meta_rx["rx"],ARMS,REFS))
                else:
                    w.writerows(compare(hits,meta_rx["rx"]))
            for key in ARMS:
                for f in ("complete.json","frozen.json","actions.json","ablation.json","metrics.json",
                          "results.csv","coverage.json"):
                    folder=locate(key,side) if f in ("results.csv","metrics.json") else REMOTE/side/key
                    tar.add(folder/f,arcname=f"{side}/{key}/{f}",recursive=False)
            if DIRECTION_REPEAT or ACTION_REPEAT or SIGNED_REPEAT:
                from direction_intervals import estimates
                families=SIGNED_RISK_ARMS if SIGNED_REPEAT else ACTION_VALUE_ARMS if ACTION_REPEAT else DIRECTION_ARMS
                if SIGNED_REPEAT:
                    difficult[side]=estimates(hits,meta_rx["rx"],side,candidates=families,matched_ref="AVP14")
                summaries[side]=estimates(hits,meta_rx["rx"],side,candidates=families)
            if REPLICAS or SAMPLE_REPEAT:
                from branch_intervals import resample
                summaries[side]=resample(hits,meta_rx["rx"],side,sample=SAMPLE_REPEAT)
                if SAMPLE_REPEAT:
                    difficult[side]=resample(hits,meta_rx["rx"],side,sample=True,view=6)
            if IMPACT or REPLICAS or SAMPLE or SAMPLE_REPEAT or REENTRY or RESPONSE or IDENTITY:
                for lead in (k for k in ARMS if first(k)==k):
                    tar.add(REMOTE/side/lead/"receiver.json",arcname=f"{side}/{lead}/receiver.json",recursive=False)
            elif not TWINS:
                tar.add(REMOTE/side/ARMS[-2]/"cuts.json",arcname=f"cuts-{side}.json",recursive=False)
            for name in ("paired-"+side+".csv","damage-"+side+".json"):
                tar.add(ROOT/name,arcname=name,recursive=False)
        if DIRECTION_REPEAT or ACTION_REPEAT or SIGNED_REPEAT:
            from direction_intervals import write_intervals
            if SIGNED_REPEAT:
                write_intervals(ROOT/"matched-avp14.csv",difficult)
                tar.add(ROOT/"matched-avp14.csv",arcname="matched-avp14.csv",recursive=False)
            write_intervals(ROOT/"direction-intervals.csv",summaries)
            tar.add(ROOT/"direction-intervals.csv",arcname="direction-intervals.csv",recursive=False)
        if REPLICAS or SAMPLE_REPEAT:
            from branch_intervals import save_intervals
            save_intervals(ROOT/"intervals.csv",summaries,sample=SAMPLE_REPEAT)
            if SAMPLE_REPEAT:
                save_intervals(ROOT/"low-urban-intervals.csv",difficult,sample=True)
                tar.add(ROOT/"low-urban-intervals.csv",arcname="low-urban-intervals.csv",recursive=False)
            tar.add(ROOT/"intervals.csv",arcname="intervals.csv",recursive=False)
    save(ROOT/"finished.json",dict(rows=2*len(ARMS),bytes=(ROOT/"results.tar.gz").stat().st_size))
    print("SERVER_SCORES_READY",flush=True)


if __name__=="__main__":
    if sys.argv[1:] and not (TWINS or IMPACT or REPLICAS or SAMPLE or SAMPLE_REPEAT or REENTRY or RESPONSE or IDENTITY):
        raise ValueError("Unknown score matrix")
    main()
