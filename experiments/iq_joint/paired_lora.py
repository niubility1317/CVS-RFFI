"""Pair already frozen LoRa decision rows. Keep all views and seeds of an RX together."""
import csv
from pathlib import Path
import sys
import numpy as np
from bindings import read
from score import load, validate
from predict import modes
from panel import ACTION_ARMS, OBSERVABLE_ARMS, ACTION_CONTROLS, ANCHOR_ARMS, BRANCH_ARMS, STUDENT_ARMS, LOW_RANK_ARMS, LONG_REPLAY_ARMS, CENTERED_ARMS, CROSS_REPLAY_ARMS, NOISE_ACTION_ARMS, LOCAL_REPLAY_ARMS

RUNS={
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
    extra=study in ("repeats","action_all","anchor_all")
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
        if arm in CROSS_REPLAY_ARMS+LOCAL_REPLAY_ARMS:
            readouts+=("old_student_g","new_student_n5")
        for mode in readouts:
            flag=blocks[name][:,:,modes(arm).index(mode)]==labels
            for section,part in (("six",flag[1:]),("clean",flag[:1]),("practical_low_urban",flag[-1:])):
                if int(part.sum())!=metrics[name][section][mode]["correct"]:
                    raise ValueError("Mismatch with frozen score")
            suffix="_original" if paired and mode=="restored" else ""
            if mode in ("old_student_g","new_student_n5"):
                suffix="_"+mode
            hits[name+suffix]=flag
    single={k:v[None] for k,v in hits.items()}
    rx_draw=np.random.default_rng(2026121691).integers(15,size=(20000,15))
    pairs=[(k,"N5") for k in names]+[(k,names[0]) for k in names[1:]]
    if study=="local_replay":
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
