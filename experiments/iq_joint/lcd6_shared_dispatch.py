"""One owner, immutable row outputs, independent CPU scoring after freeze."""
import os
import subprocess
import sys
import time
from pathlib import Path
from bindings import SIDES,save
from dispatch import available
from lcd6_shared_run import ARMS, CONFIG, ROOT, MATRICES


def jobs():
    tasks = []
    for side in SIDES:
        def add(stage, suffix, deps, outputs):
            name = side+"-"+stage+("-"+suffix if suffix else "")
            args = ([stage,side]+([suffix] if suffix else [])) if stage!="score" else [side,suffix]
            tasks.append((name,stage,args,deps,[ROOT/side/item for item in outputs]))
        add("prepare","",[],["source.json"])
        for family in MATRICES:
            keys = [k for k in ARMS if CONFIG[k][0]==family]
            add("fit",family,[side+"-prepare"],[k+"/frozen.json" for k in keys])
        for key in ARMS:
            add("predict",key,[side+"-fit-"+CONFIG[key][0]],[key+"/complete.json"])
            add("score",key,[side+"-predict-"+key],[key+"/paired.json"])
        add("score","pairs",[side+"-score-"+k for k in ARMS],["contrasts.json"])
    return tasks


def main():
    ROOT.mkdir()
    logs = ROOT/"logs"
    logs.mkdir()
    for side in SIDES:
        (ROOT/side).mkdir()
    queue, running, done, failed = jobs(), {}, [], {}
    while True:
        for key,(proc,gpu,fp,outputs) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            fp.close()
            del running[key]
            if rc or not all(f.is_file() for f in outputs):
                failed[key] = rc
            else:
                done.append(key)
            print("END",key,rc,flush=True)
        ready = [job for job in queue if set(job[3]).issubset(done)]
        ready.sort(key=lambda j: {"score":0, "predict":1, "prepare":2, "fit":3}[j[1]])
        if ready and not failed:
            for job in ready:
                key, stage, args, deps, outputs = job
                used = [a[1] for a in running.values()]
                gpu = None
                if stage=="score":
                    if used.count(None)>=2:
                        continue
                    script = "score_lcd6_shared.py"
                else:
                    choices = [g for g in available(8000) if g not in used]
                    if not choices:
                        continue
                    gpu = choices[0]
                    script = "lcd6_shared_run.py"
                fp = (logs/(key+".log")).open("xb")
                proc = subprocess.Popen([sys.executable,"-Bu",script,*args],
                         cwd=Path(__file__).resolve().parent,stdin=subprocess.DEVNULL,
                         stdout=fp,stderr=subprocess.STDOUT,env=dict(os.environ,
                         CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu)))
                running[key] = (proc,gpu,fp,outputs)
                queue.remove(job)
                print("START",key,proc.pid,gpu,flush=True)
        save(ROOT/"state.tmp",dict(pid=os.getpid(),failed=failed,done=done,
             running={k:[v[0].pid,v[1]] for k,v in running.items()},pending=[t[0] for t in queue]))
        (ROOT/"state.tmp").replace(ROOT/"state.json")
        if not running and (not queue or failed):
            break
        time.sleep(12)
    if failed:
        raise RuntimeError(failed)
    save(ROOT/"finished.json",dict(tasks=len(done),rows=2*len(ARMS)))


if __name__=="__main__":
    main()
