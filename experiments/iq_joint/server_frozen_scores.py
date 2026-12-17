"""Independent CPU scoring from complete N607 rows, with no training process imports."""
import csv
import json
from pathlib import Path
import sys
import tarfile
import time
import zipfile


def write_json(path,record):
    with path.open("x",encoding="utf8") as f:
        json.dump(record,f,ensure_ascii=False)


def main(directory):
    cfg=json.loads((directory/"config.json").read_text())
    release=Path(cfg["release"])
    root=Path(cfg["runs"])
    sys.path[:0]=[str(release),str(directory)]
    from bindings import SIM
    sys.path.insert(0,str(SIM))
    from experiments.pamf_lora_main.data import TARGET
    from score import score
    from paired_lora import analyze
    from paired_damage import damage
    from plateau_audit import audit
    archive=directory/"official-target.zip"
    targets=[name+"_test.h5" for name in TARGET]
    if targets!=list(cfg["members"]):
        raise ValueError("Unexpected receiver order")
    until=time.monotonic()+6*3600
    def wait_for(ready):
        while not ready():
            if time.monotonic()>until:
                raise TimeoutError("Waiting for input or frozen output")
            time.sleep(90)
    wait_for(lambda:all((directory/"input"/member).is_file() for member in targets))
    if not archive.exists():
        with zipfile.ZipFile(directory/"transfer.zip","x",compression=zipfile.ZIP_STORED) as out:
            for name in targets:
                src=directory/"input"/name
                if src.stat().st_size!=cfg["members"][name]:
                    raise ValueError("Incomplete recording transfer")
                out.write(src,name)
        (directory/"transfer.zip").rename(archive)
    print("OFFICIAL_MEMBERS_READY",len(targets),flush=True)
    staged=directory/"scores"
    paths=cfg["mapping"]
    def locate(key,side):
        if side=="wisig":
            return root/cfg["wisig_mapping"][key]/side/key
        return staged/paths[key]/side/key
    for arm,run in paths.items():
        row=locate(arm,"lora")
        row.mkdir(parents=True,exist_ok=True)
        for name in ("complete.json","predictions.npz"):
            link=row/name
            if not link.is_symlink():
                link.symlink_to(root/run/"lora"/arm/name)
    keys=cfg["hx"]
    new=root/paths[keys[0]]
    todo=[k for k in keys if k not in cfg["scored"]]
    while todo:
        state=json.loads((new/"state.json").read_text())
        if state["failed"]:
            raise RuntimeError(state["failed"])
        for key in todo.copy():
            if "lora-predict-"+key not in state["done"]:
                continue
            dest=locate(key,"lora")
            if not (dest/"metrics.json").is_file():
                score(dest,"lora",key,archive)
            todo.remove(key)
        if todo:
            wait_for(lambda:any("lora-predict-"+key in json.loads((new/"state.json").read_text())["done"]
                                for key in todo))
    wait_for(lambda:(new/"remote_complete.json").is_file())
    print("ROWS_COMPLETE",len(keys),flush=True)
    paired=directory/"paired-lora.csv"
    if not paired.exists():
        analyze(staged,archive,"path_replay",paired)
    with paired.open(encoding="utf8") as f:
        if len(list(csv.DictReader(f)))!=305:
            raise ValueError("Unexpected pair count")
    old=("JT0","O7","NA13","UG16","FG04","RV2")
    def index(names,side):
        return {k:str(locate(k,side)) for k in names}
    for name,arms,bases in (("fp",cfg["fp"],["TC1","PR5"]),
                            ("hx",keys,["TC1","PR5","FP0","FP12"])):
        for side in ("lora","wisig"):
            src=archive if side=="lora" else None
            cells=directory/(name+"-damage-"+side+".json")
            rescue=directory/(name+"-rescue-"+side+".json")
            if not cells.exists():
                write_json(cells,damage(side,index(bases+arms,side),src))
            if not rescue.exists():
                write_json(rescue,audit(side,index(old,side),src,index(arms,side)))
    with tarfile.open(directory/"results.tar.gz","x:gz") as dest:
        for key in keys:
            for side in ("wisig","lora"):
                files=("frozen.json","complete.json","coverage.json","ablation.json","metrics.json","results.csv")
                for f in files:
                    folder=locate(key,side) if f in ("metrics.json","results.csv") else new/side/key
                    dest.add(folder/f,arcname=f"{side}/{key}/{f}",recursive=False)
        dest.add(paired,arcname=paired.name,recursive=False)
        for name in ("fp","hx"):
            for role in ("damage","rescue"):
                for side in ("wisig","lora"):
                    f=directory/f"{name}-{role}-{side}.json"
                    dest.add(f,arcname=f.name,recursive=False)
    write_json(directory/"finished.json",{"prediction_rows":40,"server_scored_lora":len(keys)-len(cfg["scored"]),
                                          "previous_lora":len(cfg["scored"]),"pairs":305,
                                          "bytes":(directory/"results.tar.gz").stat().st_size})
    print("SERVER_SCORES_READY",flush=True)


if __name__=="__main__":
    main(Path(__file__).resolve().parent)
