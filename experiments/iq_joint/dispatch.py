"""Sole launch owner. Each dependent job receives a new process and a private log."""
import os
import subprocess
import sys
import time
from pathlib import Path
from bindings import ARMS, ROOT, SIDES, save, read

CWD=Path(__file__).resolve().parent
MIN_FREE=12500


def available():
    info=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu,uuid",
        "--format=csv,noheader,nounits"],text=True)
    jobs=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,process_name",
        "--format=csv,noheader"],text=True).splitlines()
    cards=[]
    for row in info.splitlines():
        idx,mem,util,uid=[x.strip() for x in row.split(",")]
        busy=sum(j.startswith(uid) and "python" in j.lower() for j in jobs)
        if int(mem)>=MIN_FREE and busy<2:
            cards.append((int(util)//20,-int(mem),int(idx)))
    return [i for _,_,i in sorted(cards)]


def schedule():
    root=ROOT
    root.mkdir(exist_ok=False)
    logs=root/"logs"
    logs.mkdir()
    queue=[]
    for side in SIDES:
        (root/side).mkdir()
        for dest in ("base","R0",*ARMS):
            (root/side/dest).mkdir()
        def add(kind,script,args,needs,artifact,gpu=True):
            queue.append((side+"-"+kind,script,[*args,side],[side+"-"+n for n in needs],
                          root/side/artifact if artifact else None,gpu))
        add("smoke","fit.py",["smoke"],[],None)
        add("pairs","pairs.py",["pairs"],["smoke"],"pairs.json",False)
        add("oracle","pairs.py",["oracle"],["smoke"],"R0/exact.json")
        add("R0","fit.py",["diagnostic"],["oracle"],"R0/diagnostic.json")
        add("base","fit.py",["base"],["pairs","R0"],"base/frozen.json")
        for arm in ARMS:
            add(arm,"fit.py",[arm],["base"],arm+"/frozen.json")
            queue.append((side+"-predict-"+arm,"predict.py",[side,arm],[side+"-"+arm],
                          root/side/arm/"complete.json",True))
            if side=="wisig":
                queue.append((side+"-score-"+arm,"score.py",[side,arm],[side+"-predict-"+arm],
                              root/side/arm/"metrics.json",False))
    running={}
    done=set()
    failed={}
    while queue or running:
        for key,(proc,gpu,output,log) in list(running.items()):
            rc=proc.poll()
            if rc is None:
                continue
            log.close()
            del running[key]
            ok=rc==0 and (output.is_file() if output else
                          "REAL_CHECKPOINT_NO_QUERY_PASS" in Path(log.name).read_text())
            if ok:
                done.add(key)
            else:
                failed[key]=rc
            print("END",key,"PASS" if ok else "FAILED",rc,flush=True)
        ready=[j for j in queue if set(j[3])<=done]
        if not failed and ready:
            ready.sort(key=lambda j:0 if "-score-" in j[0] or "-predict-" in j[0] else 1)
            for job in ready:
                key,script,args,need,output,needs_gpu=job
                gpu=None
                if needs_gpu:
                    used={e[1] for e in running.values()}
                    choice=[x for x in available() if x not in used]
                    if not choice:
                        continue
                    gpu=choice[0]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
                         OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
                log=(logs/(key+".log")).open("xb")
                proc=subprocess.Popen([sys.executable,"-Bu",script,*args],cwd=CWD,env=env,
                                      stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                queue.remove(job)
                running[key]=(proc,gpu,output,log)
                print("START",key,"pid",proc.pid,"gpu",gpu,"min_free",MIN_FREE,flush=True)
        state=dict(pid=os.getpid(),running={k:[v[0].pid,v[1]] for k,v in running.items()},
                   done=sorted(done),failed=failed,pending=[t[0] for t in queue])
        save(root/"state.tmp",state)
        (root/"state.tmp").replace(root/"state.json")
        if failed and not running:
            break
        if running or queue:
            time.sleep(12)
    if failed:
        raise RuntimeError(str(failed))
    save(root/"remote_complete.json",state)
    print("REMOTE_COMPLETE",flush=True)


if __name__=="__main__":
    schedule()
