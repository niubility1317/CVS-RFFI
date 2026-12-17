"""CPU-only truth-side owner for the local step study on N607."""
import csv
from pathlib import Path
import sys
import tarfile
import time

from bindings import RUNS,SIM,read,save
from panel import LOCAL_STEP_ARMS,STEP_REPLAY_ARMS,COORDINATE_ARMS
from paired_lora import RUNS as NAMES,analyze
from paired_damage import damage
from plateau_audit import audit
from score import score

PREVIOUS=RUNS/(NAMES["path_replay"]+"-independent-scoring")
HISTORY=PREVIOUS/"official-labels"



def main(study="local_step"):
    if study not in ("local_step","step_replay","coordinate_fusion"):
        raise ValueError("Wrong score matrix")
    replay=study=="step_replay"
    fusion=study=="coordinate_fusion"
    arms=COORDINATE_ARMS if fusion else (STEP_REPLAY_ARMS if replay else LOCAL_STEP_ARMS)
    n_pairs=414 if fusion else (264 if replay else 272)
    run_name=NAMES[study]
    remote=RUNS/run_name
    dest_root=RUNS/(run_name+"-scores")
    upstream=RUNS/(NAMES["local_step"]+"-scores")
    sys.path.insert(0,str(SIM))
    archive=HISTORY/"official-target.zip"
    cfg=read(HISTORY/"config.json")
    if not archive.is_file() or not (HISTORY/"finished.json").is_file():
        raise ValueError("Missing independent scoring archive")
    mapping=cfg["mapping"]
    if cfg["wisig_mapping"]["JT0"]==mapping["JT0"]:
        raise ValueError("Wrong historical WiSig N5 run")
    dest_root.mkdir(mode=0o700)
    staged=dest_root/"scores"
    staged.mkdir()
    for run in set(mapping.values()):
        (staged/run).symlink_to(PREVIOUS/"scores"/run,target_is_directory=True)

    if fusion:
        previous=RUNS/(NAMES["step_replay"]+"-scores")
        (staged/NAMES["step_replay"]).symlink_to(previous/"scores"/NAMES["step_replay"],target_is_directory=True)
    if replay or fusion:
        (staged/NAMES["local_step"]).symlink_to(upstream/"scores"/NAMES["local_step"],target_is_directory=True)

    def locate(arm,side):
        if arm in arms:
            parent=remote if side=="wisig" else staged/run_name
        elif side=="wisig":
            parent=RUNS/cfg["wisig_mapping"][arm]
        else:
            parent=staged/mapping[arm]
        return parent/side/arm

    pending=list(arms)
    deadline=time.monotonic()+6*3600
    while pending or not (remote/"remote_complete.json").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Waiting for predictions")
        state=read(remote/"state.json") if (remote/"state.json").is_file() else None
        if state is not None:
            if state["failed"]:
                raise RuntimeError(state["failed"])
            for k in pending.copy():
                lead=arms[arms.index(k)&(~1 if replay else ~3)]
                if "lora-predict-"+lead not in state["done"]:
                    continue
                folder=locate(k,"lora")
                folder.mkdir(parents=True)
                for file in ("complete.json","predictions.npz"):
                    (folder/file).symlink_to(remote/"lora"/k/file)
                score(folder,"lora",k,archive)
                pending.remove(k)
        if pending or not (remote/"remote_complete.json").exists():
            time.sleep(60)
    paired=dest_root/"paired-lora.csv"
    if replay:
        while not (upstream/"finished.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Waiting for original matching controls")
            time.sleep(60)
    analyze(staged,archive,study,paired)
    with paired.open(encoding="utf8") as f:
        if len(list(csv.DictReader(f)))!=n_pairs:
            raise ValueError("Incomplete paired comparison")
    old=("JT0","O7","NA13","UG16","FG04","RV2")
    for side in ("lora","wisig"):
        def paths(keys):
            return {a:str(locate(a,side)) for a in keys}
        src=archive if side=="lora" else None
        save(dest_root/("damage-"+side+".json"),damage(side,paths(("TC1","PR5","HX9",*arms)),src))
        save(dest_root/("rescue-"+side+".json"),audit(side,paths(old),src,paths(arms)))
    with tarfile.open(dest_root/"results.tar.gz","x:gz") as dest:
        for side in ("wisig","lora"):
            for key in arms:
                files=("frozen.json","complete.json","ablation.json","actions.json","metrics.json","results.csv")
                for name in files if fusion else (*files,"coverage.json"):
                    folder=locate(key,side) if name in ("metrics.json","results.csv") else remote/side/key
                    dest.add(folder/name,arcname=f"{side}/{key}/{name}",recursive=False)
            for role in ("damage","rescue"):
                file=dest_root/(role+"-"+side+".json")
                dest.add(file,arcname=file.name,recursive=False)
        dest.add(paired,arcname=paired.name,recursive=False)
    save(dest_root/"finished.json",dict(rows=2*len(arms),pairs=n_pairs,bytes=(dest_root/"results.tar.gz").stat().st_size))
    print("SERVER_SCORES_READY",flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
