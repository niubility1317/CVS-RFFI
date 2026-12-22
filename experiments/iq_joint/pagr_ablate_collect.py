"""Mirror completed PAGR paper tables on the host without accessing target IQ or truth."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

RUN="20261223-phase1-pagr-ablation-wisig-lora-m58-r01"
SIDES=("wisig","lora")
GROUPS=("AB","C0","C1","C2","C3","C4","C5")
BASE=Path("automation_reports/CV-SincNet")/RUN
TABLES=("per_seed.csv","summary.csv","subgroups.csv","gains.csv","scored.json","cost.json")
FINAL=("summary.csv","contrasts.csv","gain_distribution.csv","costs.csv","report.md")
QUIET={"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}


def monitor(root,repo,once):
    report=root/BASE
    mirror=repo/BASE
    spec=json.loads((report/"experiment.json").read_text(encoding="utf8"))
    run=spec["execution"]["remote_run_root"]
    if run!="/home/szu2070436088/2510044040/CV-SincNet/runs/"+RUN or spec["run_id"]!=RUN:
        raise ValueError("Unexpected run")
    cache=root/"local_artifacts"/RUN
    ssh=["C:/Program Files/Git/usr/bin/ssh.exe","-F",str(root/"tools/n607_ssh_config"),
         "-T","-o","BatchMode=yes","-o","ConnectTimeout=10","N607"]
    def read(cmd):
        return subprocess.check_output([*ssh,"cd "+run+" && "+cmd],timeout=60,**QUIET)

    def fetch(files):
        missing=[f for f in files if not (report/f).is_file()]
        if missing:
            body=read("tar -czf - "+" ".join(missing))
            with tarfile.open(fileobj=io.BytesIO(body),mode="r:gz") as ar:
                for rel in missing:
                    entry=ar.getmember(rel)
                    if not entry.isfile():
                        raise ValueError(rel)
                    data=ar.extractfile(entry).read()
                    if not data:
                        raise ValueError("Empty result "+rel)
                    for base in (report,mirror):
                        dst=base/rel
                        dst.parent.mkdir(exist_ok=True,parents=True)
                        with dst.open("xb") as f:
                            f.write(data)

    while True:
        try:
            state=json.loads(read("cat state.json"))
            done=set(state["done"])
            rows=[]
            for side in SIDES:
                for group in GROUPS:
                    stem=side+"-"
                    prefix=side+"/"+group+"/"
                    if stem+"score-"+group in done:
                        fetch([prefix+f for f in TABLES]+([prefix+"frozen.json"] if group!="AB" else [])+[prefix+"calibration.json"])
                        status="已独立评分"
                    elif stem+"predict-"+group in done:
                        status="七景已冻结"
                    elif stem+"fit-"+group in done:
                        status="已冻结模型"
                    else:
                        status="等待"
                    for field,desc in (("running","执行"),("failed","失败")):
                        for job in state[field]:
                            if job.startswith(stem) and job.endswith("-"+group):
                                phase={"fit":"训练或校准","predict":"全量预测","score":"独立评分"}[job.split("-")[1]]
                                status=desc+" "+phase
                                if field=="running" and state[field][job][1] is not None:
                                    status+=" · GPU "+str(state[field][job][1])
                    if status=="已独立评分":
                        path=(report/side/group/"summary.csv").as_posix()
                        status="[已独立评分]("+path+")"
                    rows.append("| "+side+" | "+group+" | "+status+" |")
                if side+"-score-summary" in done:
                    fetch([side+"/"+f for f in FINAL])
            stamp=time.strftime("%Y-%m-%d %H:%M:%S")
            txt=["# PAGR-Net 消融进度","",stamp+" 本机读回，完成 "+str(len(done))+" / 46 个工序。","",
                 "| 数据集 | 作业 | 状态 |","|---|---|---|",*rows,"",
                 "[执行矩阵]("+str((report/"matrix.md").as_posix())+")"]
            for side in SIDES:
                if (report/side/"report.md").is_file():
                    txt.append("["+side+" 结果]("+(report/side/"report.md").as_posix()+")")
            (cache/"progress.md").write_text("\n".join(txt)+"\n",encoding="utf8")
            print(stamp,len(done),state["failed"],flush=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as err:
            if once:
                raise
            print("TRANSFER_PENDING",repr(err),flush=True)
            time.sleep(180)
            continue
        if once:
            return
        if not state["running"] and (state["failed"] or not state["pending"]):
            break
        time.sleep(180)
    complete=not state["failed"] and all(s+"-score-summary" in done for s in SIDES)
    if complete:
        for side in SIDES:
            with (report/side/"summary.csv").open(encoding="utf8") as f:
                records=list(csv.DictReader(f))
            if len(records)!=(496 if side=="wisig" else 248):
                raise ValueError("Unexpected aggregate count")
    message=("所有 14 个训练或校准作业组已完成七景预测及评分。[WiSig 结果](wisig/report.md) · [LoRa 结果](lora/report.md)"
             if complete else "保留部分产物。技术失败清单 "+str(state["failed"]))
    status="ANALYZED" if complete else "PARTIAL"
    cmd=[sys.executable,"-X","utf8",str(root/"tools/experiment_registry.py"),"record",RUN,
         "--status",status,"--note",message,"--evidence","wisig/summary.csv" if complete else "report.md"]
    prior=(report/"events.jsonl").read_text(encoding="utf8")
    if prior!=(mirror/"events.jsonl").read_text(encoding="utf8"):
        raise RuntimeError("Event files changed independently")
    for base in (report,mirror):
        with (base/"report.md").open("a",encoding="utf8") as f:
            f.write("\n## "+status+"\n\n"+message+"\n")
    subprocess.run(cmd,cwd=root,check=True,**QUIET)
    (mirror/"events.jsonl").write_bytes((report/"events.jsonl").read_bytes())
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=repo,**QUIET).decode().strip()
    if git("branch","--show-current")!="codex/pagr-paper-20261222" or git("diff","--cached","--name-only"):
        print("GIT_DELIVERY_PENDING",flush=True)
        return
    paths=[str(BASE/"report.md"),str(BASE/"events.jsonl")]
    for side in SIDES:
        for name in FINAL:
            if (mirror/side/name).is_file():
                paths.append(str(BASE/side/name))
        for group in GROUPS:
            for name in TABLES+("calibration.json","frozen.json"):
                if (mirror/side/group/name).is_file():
                    paths.append(str(BASE/side/group/name))
    git("add","-f","--",*paths)
    git("commit","--only","-m","Report PAGR-Net paired paper ablation outcomes","--",*paths)
    git("push")
    head=git("rev-parse","HEAD")
    actual=git("ls-remote","--heads","origin","refs/heads/codex/pagr-paper-20261222").split()[0]
    print("VERIFIED" if actual==head else "FAILED",head,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--once",action="store_true")
    options=parser.parse_args()
    monitor(options.root,Path(__file__).resolve().parents[2],options.once)
