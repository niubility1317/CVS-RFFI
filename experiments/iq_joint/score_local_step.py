"""CPU-only truth-side owner for the local step study on N607."""
import csv
from pathlib import Path
import sys
import tarfile
import time

from bindings import RUNS,SIM,read,save
from panel import LOCAL_STEP_ARMS as ARMS
from paired_lora import RUNS as NAMES,analyze
from paired_damage import damage
from plateau_audit import audit
from score import score

PREVIOUS=RUNS/(NAMES["path_replay"]+"-independent-scoring")
HISTORY=PREVIOUS/"official-labels"
RUN=NAMES["local_step"]
REMOTE=RUNS/RUN
ROOT=RUNS/(RUN+"-scores")


def main():
    sys.path.insert(0,str(SIM))
    archive=HISTORY/"official-target.zip"
    cfg=read(HISTORY/"config.json")
    if not archive.is_file() or not (HISTORY/"finished.json").is_file():
        raise ValueError("Missing independent scoring archive")
    mapping=cfg["mapping"]
    if cfg["wisig_mapping"]["JT0"]==mapping["JT0"]:
        raise ValueError("Wrong historical WiSig N5 run")
    ROOT.mkdir(mode=0o700)
    staged=ROOT/"scores"
    staged.mkdir()
    for run in set(mapping.values()):
        (staged/run).symlink_to(PREVIOUS/"scores"/run,target_is_directory=True)

    def locate(arm,side):
        if arm in ARMS:
            parent=REMOTE if side=="wisig" else staged/RUN
        elif side=="wisig":
            parent=RUNS/cfg["wisig_mapping"][arm]
        else:
            parent=staged/mapping[arm]
        return parent/side/arm

    pending=list(ARMS)
    deadline=time.monotonic()+6*3600
    while pending or not (REMOTE/"remote_complete.json").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Waiting for predictions")
        state=read(REMOTE/"state.json") if (REMOTE/"state.json").is_file() else None
        if state is not None:
            if state["failed"]:
                raise RuntimeError(state["failed"])
            for k in pending.copy():
                lead=ARMS[ARMS.index(k)&~3]
                if "lora-predict-"+lead not in state["done"]:
                    continue
                folder=locate(k,"lora")
                folder.mkdir(parents=True)
                for file in ("complete.json","predictions.npz"):
                    (folder/file).symlink_to(REMOTE/"lora"/k/file)
                score(folder,"lora",k,archive)
                pending.remove(k)
        if pending or not (REMOTE/"remote_complete.json").exists():
            time.sleep(60)
    paired=ROOT/"paired-lora.csv"
    analyze(staged,archive,"local_step",paired)
    with paired.open(encoding="utf8") as f:
        if len(list(csv.DictReader(f)))!=272:
            raise ValueError("Incomplete paired comparison")
    old=("JT0","O7","NA13","UG16","FG04","RV2")
    for side in ("lora","wisig"):
        def paths(keys):
            return {a:str(locate(a,side)) for a in keys}
        src=archive if side=="lora" else None
        save(ROOT/("damage-"+side+".json"),damage(side,paths(("TC1","PR5","HX9",*ARMS)),src))
        save(ROOT/("rescue-"+side+".json"),audit(side,paths(old),src,paths(ARMS)))
    with tarfile.open(ROOT/"results.tar.gz","x:gz") as dest:
        for side in ("wisig","lora"):
            for key in ARMS:
                for name in ("frozen.json","coverage.json","complete.json","ablation.json",
                             "actions.json","metrics.json","results.csv"):
                    folder=locate(key,side) if name in ("metrics.json","results.csv") else REMOTE/side/key
                    dest.add(folder/name,arcname=f"{side}/{key}/{name}",recursive=False)
            for role in ("damage","rescue"):
                file=ROOT/(role+"-"+side+".json")
                dest.add(file,arcname=file.name,recursive=False)
        dest.add(paired,arcname=paired.name,recursive=False)
    save(ROOT/"finished.json",dict(rows=32,pairs=272,bytes=(ROOT/"results.tar.gz").stat().st_size))
    print("SERVER_SCORES_READY",flush=True)


if __name__=="__main__":
    main()
