"""Pair already frozen LoRa decision rows. Keep all views and seeds of an RX together."""
import csv
from pathlib import Path
import sys
import numpy as np
from bindings import read
from score import load, validate
from predict import modes
from panel import ACTION_ARMS, OBSERVABLE_ARMS, ACTION_CONTROLS, ANCHOR_ARMS, BRANCH_ARMS, STUDENT_ARMS, LOW_RANK_ARMS, LONG_REPLAY_ARMS, CENTERED_ARMS, CROSS_REPLAY_ARMS, NOISE_ACTION_ARMS, LOCAL_REPLAY_ARMS, LOCAL_SEED_G, MIXED_READER_ARMS, LOCAL_ANCHOR_ARMS, UNIFIED_G_ARMS, FROZEN_GUIDE_ARMS, LOCKED_FACTORIAL_ARMS, JOINT_RESIDUAL_ARMS, CYCLE_POSTERIOR_ARMS, WAVE_CONSISTENCY_ARMS, COHERENT_MODES_ARMS, CONSENSUS_ARMS, PACKET_METRIC_ARMS, RISK_FIELD_ARMS, BAND_SPACE_ARMS, ACTION_SURFACE_ARMS, SUPPORTED_REPAIR_ARMS, SUPPORTED_REPEATS, REPEATED_BENEFIT_ARMS, TEMPORAL_CRITIC_ARMS, TEMPORAL_REPEATS, TWIN_RESIDUAL_ARMS, CANDIDATE_BENEFIT_ARMS, PAIR_RANK_ARMS, RANK_REPEATS, FINGERPRINT_ARMS, PATH_REPLAY_ARMS, LOCAL_STEP_ARMS, STEP_REPLAY_ARMS, COORDINATE_ARMS, PERIOD_DETAIL_ARMS

RUNS={
    "period_detail":"20261217-phase1-iq-period-detail-wisig-lora-m8-r66",
    "coordinate_fusion":"20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83",
    "step_replay":"20261217-phase1-iq-matched-replay-wisig-lora-m28-r82",
    "local_step":"20261217-phase1-iq-local-action-wisig-lora-m32-r81",
    "path_replay":"20261217-phase1-iq-path-replay-wisig-lora-m40-r80",
    "fingerprint_preserve":"20261217-phase1-iq-fingerprint-preserve-wisig-lora-m32-r78",
    "rank_repeats":"20261217-phase1-iq-rank-repeats-wisig-lora-m64-r77",
    "pair_rank":"20261217-phase1-iq-pair-rank-wisig-lora-m32-r76",
    "candidate_benefit":"20261217-phase1-iq-candidate-benefit-wisig-lora-m16-r75",
    "twin_residual":"20261217-phase1-iq-twin-residual-wisig-lora-m16-r74",
    "temporal_repeats":"20261217-phase1-iq-temporal-repeats-wisig-lora-m44-r73",
    "temporal_critic":"20261217-phase1-iq-temporal-critic-wisig-lora-m22-r72",
    "repeated_benefit":"20261217-phase1-iq-repeated-benefit-wisig-lora-m22-r71",
    "supported_repeats":"20261217-phase1-iq-supported-repeats-wisig-lora-m32-r70",
    "supported_repair":"20261217-phase1-iq-supported-repair-wisig-lora-m16-r69",
    "action_surface":"20261217-phase1-iq-action-surface-wisig-lora-m16-r68",
    "band_space":"20261217-phase1-iq-band-space-wisig-lora-m20-r67",
    "risk_field":"20261217-phase1-iq-risk-field-wisig-lora-m16-r65",
    "packet_metric":"20261217-phase1-iq-packet-metric-wisig-lora-m8-r64",
    "coherent_consensus":"20261217-phase1-iq-coherent-consensus-wisig-lora-m8-r63",
    "coherent_modes":"20261217-phase1-iq-coherent-modes-wisig-lora-m8-r62",
    "wave_consistency":"20261217-phase1-iq-wave-consistency-wisig-lora-m8-r61",
    "cycle_posterior":"20261217-phase1-iq-cycle-posterior-wisig-lora-m8-r60",
    "joint_residual":"20261217-phase1-iq-joint-residual-wisig-lora-m16-r59",
    "locked_factorial":"20261217-phase1-iq-locked-factorial-wisig-lora-m12-r58",
    "frozen_guide":"20261216-phase1-iq-frozen-guidance-wisig-lora-m24-r57",
    "unified_g":"20261216-phase1-iq-unified-recovery-wisig-lora-m40-r56",
    "local_anchor":"20261216-phase1-iq-local-anchors-wisig-lora-m20-r55",
    "local_seed":"20261216-phase1-iq-local-paired-seeds-wisig-lora-m36-r53",
    "mixed_reader":"20261216-phase1-iq-physical-pair-mix-wisig-lora-m36-r54",
    "local_replay":"20261216-phase1-iq-local-cross-replay-wisig-lora-m64-r52",
    "cross_replay":"20261216-phase1-iq-cross-replay-recovery-wisig-lora-m48-r51",
    "noise_action":"20261216-phase1-iq-local-noise-action-wisig-lora-m32-r50",
    "parent":"20261215-phase1-iq-n5-joint-pamf-wisig-lora-m12-r32",
    "first":"20261216-phase1-iq-observable-n5-wisig-lora-m16-r37",
    "repeats":"20261216-phase1-iq-observable-seeds-wisig-lora-m32-r38",
    "action":"20261216-phase1-iq-action-n5-wisig-lora-m16-r39",
    "action_all":"20261216-phase1-iq-action-seeds-wisig-lora-m44-r40",
    "anchor":"20261216-phase1-iq-gain-anchor-wisig-lora-m16-r41",
    "anchor_all":"20261216-phase1-iq-gain-repeats-wisig-lora-m32-r42",
    "branch":"20261216-phase1-iq-residual-router-wisig-lora-m16-r43",
    "student":"20261216-phase1-iq-frozen-student-wisig-lora-m16-r44",
    "physical_rank":"20261216-phase1-iq-physical-rank-wisig-lora-m32-r46",
    "replay_student":"20261216-phase1-iq-full-hard-student-wisig-lora-m16-r47",
    "centered":"20261216-phase1-iq-centered-adapters-wisig-lora-m16-r48",
}


def shifts(x,y,rx_draw):
    # [continuation, scene, packet]. Resample whole receivers, preserving pairs.
    if x.shape[1:]!=(7,6000) or y.shape[1:]!=x.shape[1:]:
        raise ValueError("Incomplete panel")
    d=x.astype(int)-y.astype(int)
    impaired=d[:,1:]
    per_rx=impaired.reshape(len(d),6,15,400).mean((0,1,3))*100.
    packet=impaired.mean((0,1))
    samples=per_rx[rx_draw].mean(1)
    return [len(d),int((impaired>0).sum()),int((impaired<0).sum()),int(impaired.sum()),
            int((packet>0).sum()),int((packet<0).sum()),int((per_rx>0).sum()),int((per_rx<0).sum()),
            impaired.mean()*100,d[:,0].mean()*100,d[:,-1].mean()*100,
            *np.quantile(samples,[.025,.975])]


def analyze(root,archive,study,out):
    extra=study in ("repeats","action_all","anchor_all","local_seed")
    if study not in RUNS or study=="parent":
        raise ValueError(study)
    names=ACTION_ARMS if study=="action" else OBSERVABLE_ARMS
    if study=="action_all":
        names=ACTION_ARMS+ACTION_CONTROLS
    if study in ("anchor","anchor_all"):
        names=ANCHOR_ARMS
    if study in ("branch","student"):
        names=BRANCH_ARMS if study=="branch" else STUDENT_ARMS
    if study=="physical_rank":
        names=LOW_RANK_ARMS
    if study=="replay_student":
        names=LONG_REPLAY_ARMS
    if study=="centered":
        names=CENTERED_ARMS
    if study=="cross_replay":
        names=CROSS_REPLAY_ARMS
    if study=="noise_action":
        names=NOISE_ACTION_ARMS
    if study=="local_replay":
        names=LOCAL_REPLAY_ARMS
    if study=="local_seed":
        names=NOISE_ACTION_ARMS[1::2]+("RS5",)
    if study=="mixed_reader":
        names=MIXED_READER_ARMS
    if study=="local_anchor":
        names=LOCAL_ANCHOR_ARMS
    if study=="unified_g":
        names=UNIFIED_G_ARMS
    if study=="frozen_guide":
        names=FROZEN_GUIDE_ARMS
    if study=="locked_factorial":
        names=LOCKED_FACTORIAL_ARMS
    if study=="joint_residual":
        names=JOINT_RESIDUAL_ARMS
    if study=="cycle_posterior":
        names=CYCLE_POSTERIOR_ARMS
    if study=="wave_consistency":
        names=WAVE_CONSISTENCY_ARMS
    if study=="coherent_modes":
        names=COHERENT_MODES_ARMS
    if study=="coherent_consensus":
        names=CONSENSUS_ARMS
    if study=="packet_metric":
        names=PACKET_METRIC_ARMS
    if study=="risk_field":
        names=RISK_FIELD_ARMS
    if study=="band_space":
        names=BAND_SPACE_ARMS
    if study=="action_surface":
        names=ACTION_SURFACE_ARMS
    if study=="supported_repair":
        names=SUPPORTED_REPAIR_ARMS
    if study=="supported_repeats":
        names=SUPPORTED_REPEATS
    if study=="repeated_benefit":
        names=REPEATED_BENEFIT_ARMS
    if study=="temporal_critic":
        names=TEMPORAL_CRITIC_ARMS
    if study=="temporal_repeats":
        names=TEMPORAL_REPEATS
    if study=="twin_residual":
        names=TWIN_RESIDUAL_ARMS
    if study=="candidate_benefit":
        names=CANDIDATE_BENEFIT_ARMS
    if study=="pair_rank":
        names=PAIR_RANK_ARMS
    if study=="rank_repeats":
        names=RANK_REPEATS
    if study=="fingerprint_preserve":
        names=FINGERPRINT_ARMS
    if study=="path_replay":
        names=PATH_REPLAY_ARMS
    if study=="local_step":
        names=LOCAL_STEP_ARMS
    if study=="step_replay":
        names=STEP_REPLAY_ARMS
    if study=="coordinate_fusion":
        names=COORDINATE_ARMS
    if study=="period_detail":
        names=PERIOD_DETAIL_ARMS
    draws=("","B","C") if extra else ("",)
    def folder(stage,key):
        return root/RUNS[stage]/"lora"/key
    rows={"N5":(folder("parent","JT0"),"JT0")}
    for k in names:
        for suffix in draws:
            key=k+suffix
            stage=study if suffix or not extra else "first"
            if study=="action_all" and not suffix:
                stage="action" if k in ACTION_ARMS else study
                if k in ACTION_CONTROLS:
                    key+="A"
            if study=="anchor_all" and not suffix:
                stage="anchor"
            if study=="local_seed" and not suffix:
                stage="replay_student" if k=="RS5" else "local_replay"
                key="RS5" if k=="RS5" else LOCAL_REPLAY_ARMS[2*NOISE_ACTION_ARMS.index(k)+1]
            rows[k+suffix]=(folder(stage,key),key)
    if study=="anchor":
        for k in ("AF6","AF7"):
            rows[k]=(folder("action",k),k)
        rows["AF8"]=(folder("action_all","AF8A"),"AF8A")
    if study=="anchor_all":
        for k in ("AF0","AF6","AF7","AF8","AF9"):
            for d in draws:
                key=k+(d or ("A" if k in ACTION_CONTROLS else ""))
                source="action_all" if d or k in ACTION_CONTROLS else "action"
                rows[k+d]=(folder(source,key),key)
    if study in ("branch","student","physical_rank"):
        for key in ("AF8A","AF9A"):
            rows[key]=(folder("action_all",key),key)
        for key in ("AX1","AX8"):
            rows[key]=(folder("anchor",key),key)
    if study=="replay_student":
        for key in ("ST2","ST3","ST4","ST5"):
            rows[key]=(folder("student",key),key)
    if study=="centered":
        for key in ("LR2","HR5"):
            rows[key]=(folder("physical_rank",key),key)
        rows["AF8A"]=(folder("action_all","AF8A"),"AF8A")
    if study=="local_replay":
        for key in ("RS0","RS1","RS4","RS5"):
            rows[key]=(folder("replay_student",key),key)
        for key in NOISE_ACTION_ARMS:
            rows[key]=(folder("noise_action",key),key)
    if study=="cross_replay":
        for key in LONG_REPLAY_ARMS[:6]:
            rows[key]=(folder("replay_student",key),key)
        for key in ("LR2","HR5","DC0","DC1"):
            rows[key]=(folder("centered" if key.startswith("DC") else "physical_rank",key),key)
    if study=="noise_action":
        for key in ("DC0","DC1"):
            rows[key]=(folder("centered",key),key)
        rows["AF8A"]=(folder("action_all","AF8A"),"AF8A")
    if study=="mixed_reader":
        rows["RS5"]=(folder("replay_student","RS5"),"RS5")
        rows["XA27"]=(folder("local_replay","XA27"),"XA27")
    if study=="local_anchor":
        for key in ("RS1","RS5"):
            rows[key]=(folder("replay_student",key),key)
        for key in ("XA25","XA27"):
            rows[key]=(folder("local_replay",key),key)
    if study=="frozen_guide":
        for key in ("UG12","UG13"):
            rows[key]=(folder("unified_g",key),key)
    if study=="locked_factorial":
        for key in ("UG16","UG17"):
            rows[key]=(folder("unified_g",key),key)
    if study=="coordinate_fusion":
        for key in ("PR1","PR9","PR13"):
            rows[key]=(folder("pair_rank",key),key)
        rows["LSA9"]=(folder("local_step","LSA9"),"LSA9")
        rows["MRP13"]=(folder("step_replay","MRP13"),"MRP13")
    if study in ("step_replay","coordinate_fusion"):
        for key in ("LSA14","LSA15"):
            rows[key]=(folder("local_step",key),key)
    if study in ("local_step","step_replay","coordinate_fusion"):
        for key in ("HX1","HX8","HX9","HX10","HX11"):
            rows[key]=(folder("path_replay",key),key)
        for trial,key in (("pair_rank","PR5"),("fingerprint_preserve","FP12"),("twin_residual","TR2")):
            rows[key]=(folder(trial,key),key)
    if study=="path_replay":
        for key in ("FP0","FP1","FP12"):
            rows[key]=(folder("fingerprint_preserve",key),key)
    if study in ("rank_repeats","fingerprint_preserve","path_replay"):
        for key in PAIR_RANK_ARMS:
            rows[key]=(folder("pair_rank",key),key)
        for key in ("TR2","TR6"):
            rows[key]=(folder("twin_residual",key),key)
        rows["BQ3"]=(folder("candidate_benefit","BQ3"),"BQ3")
    if study=="pair_rank":
        for key in CANDIDATE_BENEFIT_ARMS:
            rows[key]=(folder("candidate_benefit",key),key)
    if study in ("candidate_benefit","pair_rank"):
        for key in TWIN_RESIDUAL_ARMS:
            rows[key]=(folder("twin_residual",key),key)
    if study in ("twin_residual","candidate_benefit","pair_rank","rank_repeats","fingerprint_preserve","path_replay","local_step","step_replay","coordinate_fusion"):
        for trial,key in (("temporal_critic","TC1"),("temporal_critic","TC4"),("supported_repair","PV1"),
                          ("first","O7"),("risk_field","RF2"),("packet_metric","PM0")):
            rows[key]=(folder(trial,key),key)
    if study=="temporal_repeats":
        for key in ("PV1B","PV1C"):
            rows[key]=(folder("supported_repeats",key),key)
        for key in TEMPORAL_CRITIC_ARMS:
            rows[key]=(folder("temporal_critic",key),key)
        rows["O7"]=(folder("first","O7"),"O7")
        rows["RF2"]=(folder("risk_field","RF2"),"RF2")
    if study=="temporal_critic":
        rows["DR6"]=(folder("repeated_benefit","DR6"),"DR6")
    if study in ("repeated_benefit","temporal_critic"):
        for key in ("PV1","PV5"):
            rows[key]=(folder("supported_repair",key),key)
    if study=="supported_repeats":
        for key in SUPPORTED_REPAIR_ARMS:
            rows[key]=(folder("supported_repair",key),key)
    if study in ("supported_repair","supported_repeats","repeated_benefit","temporal_critic"):
        for key in ("QS1","QS7"):
            rows[key]=(folder("action_surface",key),key)
    if study in ("band_space","action_surface","supported_repair","supported_repeats","repeated_benefit","temporal_critic"):
        rows["RF2"]=(folder("risk_field","RF2"),"RF2")
    if study in ("risk_field","period_detail","band_space","action_surface","supported_repair","supported_repeats","repeated_benefit","temporal_critic"):
        for key in ("PM0","PM1"):
            rows[key]=(folder("packet_metric",key),key)
        rows["O7"]=(folder("first","O7"),"O7")
        rows["CM3"]=(folder("coherent_modes","CM3"),"CM3")
    if study=="packet_metric":
        rows["CM3"]=(folder("coherent_modes","CM3"),"CM3")
    if study in ("packet_metric","coherent_consensus"):
        rows["O7"]=(folder("first","O7"),"O7")
        rows["WC3"]=(folder("wave_consistency","WC3"),"WC3")
    if study in ("coherent_modes","coherent_consensus","packet_metric"):
        rows["CP3"]=(folder("cycle_posterior","CP3"),"CP3")
    if study in ("joint_residual","cycle_posterior","wave_consistency","coherent_modes"):
        for key in ("UG12","UG16"):
            rows[key]=(folder("unified_g",key),key)
        rows["FG04"]=(folder("frozen_guide","FG04"),"FG04")
    if study in ("unified_g","frozen_guide","locked_factorial","joint_residual","cycle_posterior","wave_consistency","coherent_modes"):
        rows["O7"]=(folder("first","O7"),"O7")
        for key in ("NA12","NA13"):
            rows[key]=(folder("noise_action",key),key)
    # Validate every prediction and prior independent score before using the labels.
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from experiments.pamf_lora_main.data import TARGET
    groups=dict.fromkeys(TARGET,2000)
    metrics={}
    blocks={}
    for name,(path,arm) in rows.items():
        result=read(path/"metrics.json")
        if (result["side"],result["arm"])!=("lora",arm):
            raise ValueError("Score row mismatch")
        blocks[name]=validate(path,"lora",arm,groups)[0]
        metrics[name]=result["summary"]
        if not np.array_equal(blocks[name][:,:,0],blocks["N5"][:,:,0]):
            raise ValueError("Mismatched direct predictions")
    _,labels,strata=load(rows["N5"][0],"lora","JT0",archive)
    np.testing.assert_array_equal(strata["rx"],np.repeat(TARGET,400))
    hits={}
    for name,(_,arm) in rows.items():
        paired=name!="N5" and "tuned_restored" in modes(arm)
        direct=arm in ("ST0","ST1")
        primary="tuned_raw" if direct else "tuned_restored"
        readouts=("restored",primary) if paired else ("restored",)
        if study=="local_seed" and arm in LOCAL_SEED_G+LOCAL_REPLAY_ARMS:
            readouts=("restored","old_student_g")
        elif arm in CROSS_REPLAY_ARMS+LOCAL_REPLAY_ARMS+MIXED_READER_ARMS+LOCAL_ANCHOR_ARMS:
            readouts+=("old_student_g","new_student_n5")
        for mode in readouts:
            flag=blocks[name][:,:,modes(arm).index(mode)]==labels
            for section,part in (("six",flag[1:]),("clean",flag[:1]),("practical_low_urban",flag[-1:])):
                if int(part.sum())!=metrics[name][section][mode]["correct"]:
                    raise ValueError("Mismatch with frozen score")
            suffix="_original" if paired and mode=="restored" else ""
            if study!="local_seed" and mode in ("old_student_g","new_student_n5"):
                suffix="_"+mode
            hits[name+suffix]=flag
    single={k:v[None] for k,v in hits.items()}
    rx_draw=np.random.default_rng(2026121691).integers(15,size=(20000,15))
    pairs=[(k,"N5") for k in names]+[(k,names[0]) for k in names[1:]]
    if study=="coordinate_fusion":
        bases=("TC1","TC4","PV1","O7","RF2","PM0","N5","TR2","PR5","FP12","HX1","HX8","HX9","HX10","HX11",
               "PR1","PR9","PR13","LSA9","LSA14","LSA15","MRP13")
        pairs=[(k,v) for k in names for v in bases]+[(k,names[16]) for k in names[:16]]
        pairs+=[(names[i],names[j]) for i in range(16) for j in range(i//4*4,i)]
    elif study=="step_replay":
        bases=("TC1","TC4","PV1","O7","RF2","PM0","N5","TR2","PR5","FP12","HX1","HX8","HX9","HX10","HX11")
        all_keys=("LSA14","LSA15",*names)
        pairs=[(k,v) for k in names for v in (*bases,"LSA14","LSA15")]
        pairs+=[(all_keys[i],all_keys[i^mask]) for i in range(16) for mask in (1,2,4,8)
                if i&mask and ((i^mask)>=2 or i==1)]
    elif study=="local_step":
        bases=("TC1","TC4","PV1","O7","RF2","PM0","N5","TR2","PR5","FP12","HX1","HX8","HX9","HX10","HX11")
        pairs=[(k,v) for k in names for v in bases]
        pairs+=[(names[i],names[i^mask]) for i in range(16) for mask in (1,2,4,8) if i&mask]
    elif study=="path_replay":
        bases=("TC1","TC4","PV1","O7","RF2","PM0","N5","TR2","TR6","BQ3","PR5","FP0","FP1","FP12")
        pairs=[(k,v) for k in names for v in bases]
        pairs+=[(names[i],names[i^mask]) for i in range(8) for mask in (1,2,4) if i&mask]
        pairs+=[(k,"HX7") for k in names[8:]]+[("HX7","HX0")]
    elif study=="fingerprint_preserve":
        bases=("TC1","TC4","PV1","O7","RF2","PM0","N5","TR2","TR6","BQ3","PR5")
        pairs=[(k,v) for k in names for v in bases]+[(k,names[0]) for k in names[1:]]
        pairs+=[(names[i],names[j]) for i,j in ((8,2),(8,3),(9,8),(10,8),(11,9),(11,10),
                                                 (12,11),(13,12),(14,12),(15,12))]
    elif study=="rank_repeats":
        bases=("TC1","TC4","PV1","O7","RF2","PM0","N5","TR2","TR6","BQ3")
        pairs=[(k,v) for k in names for v in (*bases,k[:-1])]
        pairs+=[(names[i],names[i^mask]) for mask in (8,4,2,1) for i in range(32) if i&mask]
    elif study=="pair_rank":
        bases=("TC1","TC4","PV1","O7","RF2","PM0","N5",*TWIN_RESIDUAL_ARMS,*CANDIDATE_BENEFIT_ARMS)
        pairs=[(k,v) for k in names for v in bases]
        pairs+=[(names[i],names[i^mask]) for mask in (8,4,2,1) for i in range(16) if i&mask]
    elif study=="candidate_benefit":
        pairs=[(k,v) for k in names for v in ("TC1","TC4","PV1","O7","RF2","PM0","N5",*TWIN_RESIDUAL_ARMS)]
        pairs+=[(names[i],names[i^mask]) for mask in (4,2,1) for i in range(8) if i&mask]
    elif study=="twin_residual":
        pairs=[(k,v) for k in names for v in ("TC1","TC4","PV1","O7","RF2","PM0","N5")]
        pairs+=[(names[i],names[i^mask]) for mask in (4,2,1) for i in range(8) if i&mask]
    elif study=="temporal_repeats":
        pairs=[(k,v) for k in names for v in ("O7","RF2","N5","PV1"+k[-1],k[:-1])]
        for d in ("B","C"):
            cell=["PV1"+d]+[k+d for k in TEMPORAL_CRITIC_ARMS]
            pairs+=[(cell[i],cell[i-6]) for i in range(6,12)]
            pairs+=[(cell[i],cell[i-3]) for i in range(12) if i%6>=3]
            pairs+=[(cell[i],cell[i-i%3]) for i in range(12) if i%3]
        pairs=list(dict.fromkeys(pairs))
    elif study=="temporal_critic":
        pairs=[(k,v) for k in names for v in ("N5","O7","RF2","PV1","PV5","DR6","QS1","PM0")]
        cell=("PV1",*names)
        pairs+=[(cell[i],cell[i-6]) for i in range(6,12)]
        pairs+=[(cell[i],cell[i-3]) for i in range(12) if i%6>=3]
        pairs+=[(cell[i],cell[i-i%3]) for i in range(12) if i%3]
        pairs=list(dict.fromkeys(pairs))
    elif study=="repeated_benefit":
        pairs=[(k,v) for k in names for v in ("N5","O7","RF2","PV1","PV5","QS1","PM0")]
        cell=("PV1",*names)
        pairs+=[(cell[i],cell[i-6]) for i in range(6,12)]
        pairs+=[(cell[i],cell[i-3]) for i in range(12) if i%6>=3]
        pairs+=[(cell[i],cell[i-i%3]) for i in range(12) if i%3]
        pairs=list(dict.fromkeys(pairs))
    elif study=="supported_repeats":
        pairs=[(k,v) for k in names for v in ("N5","O7","PM0","PM1","RF2","QS1","QS7",k[:-1])]
        pairs+=[(names[i],names[i ^ (1<<j)]) for j in range(3) for i in range(16) if i & (1<<j)]
    elif study=="supported_repair":
        pairs=[(k,v) for k in names for v in ("N5","O7","PM0","PM1","RF2","QS1","QS7")]
        pairs+=[(names[i],names[i ^ (1<<j)]) for j in range(3) for i in range(8) if i & (1<<j)]
    elif study=="action_surface":
        pairs=[(k,v) for k in names for v in ("N5","O7","PM0","PM1","RF2")]
        pairs+=[(names[i],names[i-1]) for i in (1,3,5,7)]
        pairs+=[(names[i],names[i-2]) for i in range(2,8)]
    elif study=="band_space":
        pairs=[(k,v) for k in names for v in ("N5","O7","PM0","PM1","RF2")]
        pairs+=[(names[i],names[i-1]) for i in (1,3,5,7,9)]
        pairs+=[(names[i],names[j]) for i,j in ((4,0),(4,2),(4,6),(5,1),(5,3),(5,7),(4,8),(5,9))]
    elif study=="period_detail":
        pairs=[(k,v) for k in names for v in ("N5","O7","PM0","PM1","CM3")]
        pairs+=[(names[i],names[i-1]) for i in range(1,4)]
    elif study=="risk_field":
        pairs=[(k,v) for k in names for v in ("N5","O7","PM0","PM1","CM3")]
        pairs+=[(names[i],names[i-1]) for i in (1,3,5,7)]
        pairs+=[(names[i],names[i-2]) for i in range(2,8)]
    elif study=="packet_metric":
        pairs=[(k,v) for k in names for v in ("N5","O7","CP3","WC3","CM3")]
        pairs+=[("PM1","PM0"),("PM2","PM0"),("PM3","PM1"),("PM3","PM2")]
    elif study=="coherent_consensus":
        pairs=[(k,v) for k in names for v in ("N5","O7","CP3","WC3")]
        pairs+=[("CC1","CC0"),("CC2","CC1"),("CC3","CC2")]
    elif study=="coherent_modes":
        pairs=[(k,v) for k in names for v in ("N5","O7","NA13_original","UG16","FG04","CP3")]
        pairs+=[("CM2","CM0"),("CM2","CM1"),("CM3","CM2")]
    elif study=="wave_consistency":
        pairs=[(k,v) for k in names for v in ("N5","O7","NA13_original","UG16","FG04")]
        pairs+=[("WC1","WC0"),("WC2","WC0"),("WC3","WC0"),("WC3","WC1"),("WC3","WC2")]
    elif study=="cycle_posterior":
        pairs=[(k,v) for k in names for v in ("N5","O7","NA13_original","UG16","FG04")]
        pairs+=[("CP1","CP0"),("CP2","CP0"),("CP3","CP0"),("CP3","CP1"),("CP3","CP2")]
    elif study=="joint_residual":
        pairs=[(k,v) for k in names for v in ("N5","O7","NA13_original","UG12","UG16","FG04")]
        pairs+=[("JFE","JFD"),("JFF","JFE"),("JFG","JFF"),("JFH","JFG"),
                ("JFH","JFI"),("JFI","JFG"),("JFJ","JFF"),("JFK","JFJ"),
                ("JFF","JFD"),("JFG","JFD"),("JFK","JFD")]
    elif study=="locked_factorial":
        pairs=[(k,v) for k in names for v in ("N5","O7","NA13_original","UG16","UG17")]
        pairs+=[("UG17","RV0"),("UG17","RV1"),("RV2","UG16"),("RV3","RV0"),
                ("RV4","RV1"),("RV5","UG17"),("RV3","RV2"),("RV5","RV4"),
                ("RV4","RV2"),("RV5","RV3")]
        pairs=list(dict.fromkeys(pairs))
    elif study=="frozen_guide":
        pairs=[]
        for i,k in enumerate(names):
            pairs.extend(((k,"N5"),(k,"O7"),(k,"NA13_original"),(k,"UG13" if i%2 else "UG12")))
            if i%2:
                pairs.append((k,names[i-1]))
            if i>=4:
                pairs.append((k,names[i-2]))
            if i in (4,5):
                pairs.append((k,names[i-4]))
    elif study=="unified_g":
        pairs=[]
        for i,k in enumerate(names):
            pairs.extend(((k,"N5"),(k,"O7"),(k,"NA13_original")))
            if i%2==0:
                pairs.append((k,"NA12_original"))
            else:
                pairs.append((k,names[i-1]))
            for j in {4:[2,0],6:[2],8:[4,6],10:[6],12:[10],14:[12],16:[12],18:[14,16]}.get(i-i%2,[]):
                pairs.append((k,names[j+i%2]))
    elif study=="local_anchor":
        pairs=[]
        for i,k in enumerate(names):
            ref="RS5" if i%2 else "RS1"
            base="XA27" if i%2 else "XA25"
            primary=k+"_old_student_g"
            pairs.extend(((primary,"N5"),(primary,ref),(primary,base+"_old_student_g"),
                          (k+"_original",base+"_original"),(primary,k)))
            if i in (4,5,8,9):
                pairs.append((primary,names[i-2]+"_old_student_g"))
            if i>=6:
                pairs.append((primary,names[i-4]+"_old_student_g"))
    elif study=="local_seed":
        pairs=[("RS5","N5")]
        for i,k in enumerate(names[:-1]):
            pairs.extend(((k,"N5"),(k,"RS5"),(k+"_original","N5")))
            if i:
                pairs.append((k,names[i-1]))
    elif study=="mixed_reader":
        prior="XA27_old_student_g"
        grid=(prior,"XA27")+names
        pairs=[]
        for i,k in enumerate(names,2):
            pairs.extend(((k,"N5"),(k,"RS5"),(k,"XA27"),(k,prior),
                          (k+"_new_student_n5","RS5"),(k,k+"_new_student_n5")))
            if i>=5 and i%5>=2:
                pairs.append((k,grid[i%5]))
            if i%5>=2 and i>=5:
                pairs.append((k,grid[i-i%5]))
            if i%5>=3:
                pairs.append((k,grid[i-i%5+2]))
            if i%5==4:
                pairs.append((k,grid[i-1]))
    elif study=="local_replay":
        pairs=[(k,"N5") for k in names]
        for i,k in enumerate(names):
            ref=LONG_REPLAY_ARMS[4*((i//2)%2)+i%2]
            g=NOISE_ACTION_ARMS[i//2]
            pairs.extend(((k,ref),(k,g),(k,k+"_original"),(k+"_old_student_g",ref),
                          (k+"_new_student_n5",ref),(k,k+"_old_student_g"),(k,k+"_new_student_n5")))
            if i>=4:
                pairs.append((k,names[i-4]))
            if i%2:
                pairs.append((k,names[i-1]))
            if i%4>=2:
                pairs.append((k,names[i-2]))
    elif study=="cross_replay":
        pairs=[(k,"N5") for k in names]
        for i,k in enumerate(names):
            ref=LONG_REPLAY_ARMS[i%6]
            g=("LR2","HR5","DC0","DC1")[i//6]
            pairs.extend(((k,ref),(k,g),(k,k+"_original"),(k+"_old_student_g",ref),
                          (k+"_new_student_n5",ref),(k,k+"_old_student_g"),(k,k+"_new_student_n5")))
            if i%6>=2:
                pairs.append((k,names[i-2]))
            if i%6>=4:
                pairs.append((k,names[i-4]))
            if i%2:
                pairs.append((k,names[i-1]))
            if i>=12:
                pairs.append((k,names[i-12]))
    elif study=="noise_action":
        pairs=[(k,"N5") for k in names]
        for i,k in enumerate(names):
            dc=CENTERED_ARMS[i%2]
            pairs.extend(((k,dc),(k,"AF8A"),(k,k+"_original"),(k+"_original",dc+"_original")))
            if i>=2:
                pairs.extend(((k,names[i-2]),(k+"_original",names[i-2]+"_original")))
            if i%2:
                pairs.append((k,names[i-1]))
    elif study=="centered":
        pairs+=[(k,"AF8A") for k in names]
        pairs+=[(k,"LR2" if i%2==0 else "HR5") for i,k in enumerate(names)]
        pairs+=[("DC2","DC0"),("DC3","DC1"),("DC4","DC2"),("DC5","DC3"),
                ("DC6","DC4"),("DC7","DC5"),("DC3","DC2"),("DC5","DC4"),("DC7","DC6")]
        pairs+=[(k,k+"_original") for k in names]
    elif study=="replay_student":
        pairs+=[(key,"ST2" if i%2==0 else "ST3") for i,key in enumerate(names)]
        pairs+=[("RS3","RS1"),("RS5","RS1"),("RS7","RS1"),
                ("RS4","RS2"),("RS5","RS3"),("RS6","RS4"),("RS7","RS5"),
                ("RS3","RS2"),("RS5","RS4"),("RS7","RS6")]
    elif study=="physical_rank":
        pairs+=[(k,"AF8A") for k in names]
        pairs+=[("LR2","LR1")]+[(k,"LR2") for k in names[3:8]]
        pairs+=[(f"HR{i+1}",f"HR{i}") for i in (0,2,4,6)]
        pairs+=[(f"HR{i}",base) for i,base in ((4,"LR2"),(5,"LR2"),(6,"LR3"),(7,"LR3"))]
        pairs+=[("HR4","HR2"),("HR5","HR3"),("HR6","HR4"),("HR7","HR5")]
        pairs+=[(k,k+"_original") for k in names]
    elif study=="branch":
        pairs+=[(k,"AX1" if i%2==0 else "AX8") for i,k in enumerate(names)]
        pairs+=[(k,"AF8A" if i%2==0 else "AF9A") for i,k in enumerate(names)]
        pairs+=[(k,"BR2") for k in ("BR4","BR6","BR8")]
        pairs+=[("BR4","BR3"),("BR6","BR5"),("BR8","BR7")]
        pairs+=[(k,k+"_original") for k in names]
    elif study=="student":
        pairs+=[(k,"AF8A") for k in names]
        pairs+=[("ST3","ST1"),("ST5","ST1"),("ST7","ST1"),
                ("ST3","ST2"),("ST5","ST4"),("ST7","ST6"),
                ("ST4","ST2"),("ST5","ST3"),("ST6","ST2"),("ST7","ST3")]
    elif study in ("anchor","anchor_all"):
        pairs+=[("AX1","AF6"),("AX8","AF7"),("AX4","AX2"),("AX4","AX3"),
                ("AX5","AX4"),("AX6","AX4"),("AX6","AX5"),("AX4","AX7"),
                ("AX7","AF8"),("AX5","AX8"),("AX4","AF6")]
        pairs+=[(k,k+"_original") for k in names]
        if study=="anchor_all":
            pairs+=[(k,"AF0") for k in names]+[("AX8","AF9"),("AX1","AF8")]
    elif study in ("action","action_all"):
        pairs+=list(zip(names[2:5],names[1:4]))+[("AF5","AF4"),("AF6","AF4"),("AF7","AF6"),
            ("AF7","AF4"),("AF6","AF6_original"),("AF7","AF7_original"),
            ("AF7_original","AF6_original"),("AF6_original","AF4")]
        if study=="action_all":
            pairs+=[("AF6","AF8"),("AF7","AF9"),("AF9","AF8"),("AF8","AF8_original"),
                    ("AF9","AF9_original"),("AF9_original","AF8_original"),
                    ("AF6_original","AF8_original"),("AF7_original","AF9_original")]
    else:
        pairs+=[("O3","O2"),("O5","O4"),("O7","O6"),("O4","O2"),("O5","O3"),("O6","O4"),("O7","O5")]
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["a","b","draw","n_seeds","wrong_to_right","right_to_wrong","net",
                    "packages_up","packages_down","rx_up","rx_down","delta_pp","clean_pp","low_urban_pp",
                    "receiver_resample_p025","receiver_resample_p975"])
        def table(k,d):
            base,sep,suffix=k.partition("_")
            return single[k if k=="N5" else base+d+sep+suffix]
        for a,b in pairs:
            for d in draws:
                w.writerow([a,b,d or "A",*shifts(table(a,d),table(b,d),rx_draw)])
            if extra:
                pair=[np.concatenate([table(k,d) for d in draws]) for k in (a,b)]
                w.writerow([a,b,"mean",*shifts(*pair,rx_draw)])
    print(study,len(rows),len(pairs),"PAIRED_OK",flush=True)


if __name__=="__main__":
    analyze(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
