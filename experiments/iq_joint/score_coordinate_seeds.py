"""Independent truth-last scoring of the two additional paired seed sets."""
import csv
import sys
import tarfile
import time
import numpy as np
from bindings import SIM,RUNS,read,save
from panel import COORDINATE_REPEATS as ARMS
from paired_lora import RUNS as NAMES,shifts
from paired_damage import damage
from score import score,validate,load
from predict import modes

RUN="20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84"
REMOTE=RUNS/RUN
ROOT=RUNS/(RUN+"-scores")
HISTORY=RUNS/(NAMES["path_replay"]+"-independent-scoring")/"official-labels"


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown coordinate seed")
    return "CFX"+str(int(key[3:-1])&~3)+key[-1]


def comparisons():
    result=[]
    for key in ARMS:
        suffix=key[-1]
        i=int(key[3:-1])
        refs=["TC1","PR5","PR5"+suffix,key[:-1]]
        if i<16:
            refs.append("CFX16"+suffix)
            if i//4!=1:
                refs.append("PR"+str(i//4*4+1)+suffix)
            refs.extend("CFX"+str(j)+suffix for j in range(i//4*4,i))
        result.extend((key,k) for k in refs)
    return result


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
        if key.startswith("CFX"):
            prior=NAMES["coordinate_fusion"]
            root=RUNS/(prior+"-scores")/"scores" if side=="lora" else RUNS
            return root/prior/side/key
        if key.startswith("PR") and key[-1] in "BC":
            return RUNS/NAMES["rank_repeats"]/side/key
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
    pairs=comparisons()
    if len(set(pairs))!=240 or len(pairs)!=240:
        raise ValueError("Invalid comparison schedule")
    groups=dict.fromkeys(TARGET,2000)
    base,truth,_=load(locate("TC1","lora"),"lora","TC1",archive)
    hits={}
    for key in sorted({key for pair in pairs for key in pair}):
        item,_=validate(locate(key,"lora"),"lora",key,groups)
        if not np.array_equal(base[:,:,0],item[:,:,0]):
            raise ValueError("Mismatched direct captures")
        hits[key]=(item[:,:,modes(key).index("restored")]==truth)[None]
    samples=np.random.default_rng(2026121691).integers(15,size=(20000,15))
    with (ROOT/"paired-lora.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["a","b","draw","n_seeds","wrong_to_right","right_to_wrong","net",
                    "packages_up","packages_down","rx_up","rx_down","delta_pp","clean_pp","low_urban_pp",
                    "receiver_resample_p025","receiver_resample_p975"])
        for a,ref in pairs:
            w.writerow([a,ref,a[-1],*shifts(hits[a],hits[ref],samples)])
    for side in ("wisig","lora"):
        paths={a:str(locate(a,side)) for a in ("TC1","PR5",*ARMS)}
        save(ROOT/("damage-"+side+".json"),damage(side,paths,archive if side=="lora" else None))
    with tarfile.open(ROOT/"results.tar.gz","x:gz") as dest:
        for side in ("wisig","lora"):
            for key in ARMS:
                for f in ("complete.json","frozen.json","actions.json","ablation.json","metrics.json","results.csv"):
                    folder=locate(key,side) if f in ("metrics.json","results.csv") else REMOTE/side/key
                    dest.add(folder/f,arcname=f"{side}/{key}/{f}",recursive=False)
            for suffix in "BC":
                for i in (0,4,8,12):
                    key=f"LSA{i}{suffix}"
                    for f in ("frozen.json","coverage.json"):
                        dest.add(REMOTE/side/key/f,arcname=f"fits/{side}/{key}/{f}",recursive=False)
            dest.add(ROOT/("damage-"+side+".json"),arcname="damage-"+side+".json",recursive=False)
        dest.add(ROOT/"paired-lora.csv",arcname="paired-lora.csv",recursive=False)
    save(ROOT/"finished.json",dict(rows=68,pairs=len(pairs),bytes=(ROOT/"results.tar.gz").stat().st_size))
    print("SERVER_SCORES_READY",flush=True)


if __name__=="__main__":
    main()
