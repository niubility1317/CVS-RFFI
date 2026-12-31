"""One REC publisher. Cooperate via N607 shared per-card locks and visible reservations."""
import os
import subprocess
import sys
import time
from pathlib import Path
from common import METRIC, DOSE, BLEND, STACK, RXSCORE, RXOUT, RX_ARMS, PERIODIC, CONSENSUS, CHOICE, MODAL, PROJECT, ORIGINAL, SIDE, SIDES, save, read, BASE, RUN, ARMS, check

ORDER = (4,5,6,7,2,3,0,1)
MARGIN = 1536


def snapshot():
    def query(fields):
        result = subprocess.check_output(["nvidia-smi","--query-"+fields,
                                         "--format=csv,noheader,nounits"],text=True)
        return [line.split(", ") for line in result.splitlines() if line.strip()]
    cards = {int(i):(uuid,int(free)) for i,uuid,free in query("gpu=index,uuid,memory.free")}
    apps = {(uuid,int(pid)):int(mem) for uuid,pid,mem in query("compute-apps=gpu_uuid,pid,used_memory")}
    return cards,apps


def measured_reservation(measured):
    # N607: process memory exceeds the torch peak by ~0.4 GiB for these paths.
    # Keep 896 MiB per process plus 25% growth and the independent per-card MARGIN.
    return max(1536,128*((5*int(measured)+4*896+511)//512))


def choices(cards, apps, states, need):
    free = {g:cards[g][1]-MARGIN for g in ORDER}
    occupancy = dict.fromkeys(ORDER,0)
    same = dict.fromkeys(ORDER,0)
    ready = []
    for line,state in states.items():
        jobs = state.get("jobs")
        entries = state.get("reservations",[]) if jobs is None else [
            j for j in jobs if j["status"] in ("RESERVED","STARTING","RUNNING")]
        for r in entries:
            g = int(r["gpu"])
            occupancy[g] += 1
            if state.get("run_id")==RUN:
                same[g] += 1
            used = apps.get((cards[g][0],r.get("pid")),0)
            free[g] -= max(0,int(r["peak_mib"])-used)
        if line.upper().startswith("OSR"):
            pending = (state.get("ready") or state.get("ready_tasks") or []) if jobs is None else [
                j for j in jobs if j["status"]=="READY"]
            for job in pending:
                peak = job.get("peak_mib") if isinstance(job,dict) else None
                need_osr = int(peak or state.get("peak_mib") or state.get("expected_peak_mib") or 8192)
                ready.append(need_osr+max(0,3072-MARGIN))
    # Account for ready OSR work once, preserving one growth lane for a large waiting job.
    protected = set()
    for peak in sorted(ready,reverse=True):
        options = [g for g in range(8) if g not in protected and free[g]>=peak]
        if options:
            g = min(options,key=lambda i:(occupancy[i],i))
            free[g] -= peak
            occupancy[g] += 1
        elif not protected:
            protected.add(max(free,key=free.get))
    return sorted((g for g in ORDER if g not in protected and free[g]>=need),
                  key=lambda g:(same[g],occupancy[g],ORDER.index(g)))


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    save(tmp,data)
    tmp.replace(path)


def states(shared):
    result = {}
    for path in shared.glob("*.json"):
        obj = read(path)
        if time.time()-obj.get("updated",0)>120 and obj.get("owner")=="REC" and obj.get("pid"):
            # Old stopped REC controllers can retain dead workers in the shared state.
            # Do not edit their state or resume them. Count every still-live reservation.
            def status(pid):
                try:
                    return (Path("/proc")/str(pid)/"stat").read_text().split(") ")[1].split()[0]
                except FileNotFoundError:
                    return "gone"
            if status(obj["pid"]) in ("T","Z","gone"):
                obj["reservations"] = [v for v in obj.get("reservations",[])
                                       if not v.get("pid") or status(v["pid"]) not in ("gone","Z")]
        result[path.stem] = obj
    return result


def jobs():
    if PERIODIC or CONSENSUS or CHOICE or MODAL:
        from choice_jobs import matrix
        yield from matrix()
        return
    yield "smoke",SIDE,"ALL",[],BASE/SIDE/"smoke.json"
    yield "predict",SIDE,"PARENT",["smoke-"+SIDE+"-ALL"],BASE/SIDE/"PARENT"/"predicted.json"
    for arm in ARMS:
        for side in SIDES:
            folder = BASE/side/arm
            yield "fit",side,arm,["smoke-"+side+"-ALL"],folder/"validation.json"
            key = side+"-"+arm
            yield "predict",side,arm,["fit-"+key],folder/"predicted.json"
            deps = ["predict-"+key,"predict-"+side+"-PARENT"]
            yield "score",side,arm,deps,folder/"scored.json"


def dispatch():
    import fcntl
    check(Path.cwd().resolve()==(PROJECT/"releases"/(RUN+"-release")).resolve(),"wrong release")
    BASE.mkdir()
    logs = BASE/"logs"
    logs.mkdir()
    for side in SIDES:
        (BASE/side).mkdir()
    shared = PROJECT/"runtime/phase2_gpu"
    queue = shared/("REC-"+RUN+".json")
    check(not queue.exists(),"queue collision")
    wait = {"-".join(job[:3]):job for job in jobs()}
    live, failed, done, peaks = {},{},[],{}
    pid = os.getpid()

    def available(name,job):
        if job[1] not in SIDES or not set(job[3]).issubset(done):
            return False
        if PERIODIC or CONSENSUS or CHOICE or MODAL or job[0]!="fit":
            return True
        old=read(PROJECT/"runs"/ORIGINAL/"state.json")
        # Failed dispatchers stop taking new tasks, but their healthy workers are allowed to finish.
        check(old["failed"] and not any(k.startswith("predict-") for k in
              [*old["done"],*old["running"],*old["failed"]]),"original owner is still dispatching")
        return name not in old["running"]

    def eligible(need):
        return choices(*snapshot(),states(shared),need)

    def bucket(stage,side,arm):
        return (stage,side,"ref" if arm=="E" else "teacher")

    def need(job):
        stage,side,arm = job[:3]
        key = bucket(stage,side,arm)
        if stage in ("score","cycle","merge"):
            return 0
        if METRIC and stage=="smoke":
            return 5120 if side=="lora" else 2048
        if DOSE and stage=="smoke":
            return 2816 if side=="lora" else 1920
        if BLEND and stage=="smoke":
            return 6500 if side=="lora" else 4400
        if STACK and stage!="smoke":
            start=read(BASE/side/"smoke.json")
            if BLEND and stage in ("predict","validate"):
                # Width and batch match the C13/C16 waveform path, not training with gradients.
                estimate=start.get("inference_peak_mib",1024 if side=="lora" else 640)
            else:
                estimate=start["peak_mib"]
            return max(measured_reservation(estimate),peaks.get(key,0))
        if RXSCORE and stage=="predict":
            return max(3600,int(read(BASE/side/"smoke.json")["peak_mib"]*1.25)+2000,peaks.get(key,0))
        if (PERIODIC or CONSENSUS or CHOICE or MODAL) and stage!="smoke":
            return max(4800,int(read(BASE/side/"smoke.json")["peak_mib"]*1.25)+2400,peaks.get(key,0))
        if stage=="predict":
            return 6400  # matched frozen PAGR and three readers plus refinement workspace
        if stage=="smoke":
            if RXSCORE or STACK:
                return 4400
            if RXOUT:
                return 6850 if side=="lora" else 4300
            return 10500 if PERIODIC else 7900 if MODAL or CONSENSUS else 6500 if CHOICE else 4600
        if key in peaks:
            return peaks[key]
        if any(row["bucket"]==key for proc,row,_ in live.values()):
            return None
        return 6200 if side=="lora" else 4400

    def publish():
        ready = [dict(task=k,peak_mib=need(job)) for k,job in wait.items()
                 if not failed and available(k,job) and need(job)]
        atomic(queue,dict(owner="REC",run_id=RUN,pid=pid,updated=time.time(),ready=ready,
                          reservations=[r for _,r,_ in live.values() if r["gpu"] is not None]))
        atomic(BASE/"state.json",dict(pid=pid,failed=failed,done=done,
               running={k:[r["pid"],r["gpu"]] for k,(_,r,_) in live.items()},pending=list(wait)))

    def update_peak(key,measured):
        # Includes the CUDA context, cuFFT workspaces and a validation/readout allowance.
        new = measured_reservation(measured) if STACK else max(4300,int(measured*1.25)+2400)
        peaks[key] = max(peaks.get(key,0),new)
        for _,r,_ in live.values():
            if r["bucket"]==key:
                r["peak_mib"] = max(r["peak_mib"],peaks[key])

    def reserve(name,job):
        stage,side,arm,_,output = job
        size = need(job)
        if size is None:
            return
        if stage in ("score","cycle","merge"):
            if sum(r["gpu"] is None for _,r,_ in live.values())>=2:
                return
            del wait[name]
            return dict(task=name,gpu=None,pid=None,peak_mib=0,bucket=bucket(stage,side,arm))
        for gpu in eligible(size):
            with (shared/f"gpu-{gpu}.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if gpu not in eligible(size):
                    continue
                row = dict(task=name,gpu=gpu,pid=None,peak_mib=size,uuid=snapshot()[0][gpu][0],
                           bucket=bucket(stage,side,arm))
                live[name] = (None,row,output)
                del wait[name]
                publish()
                return row

    publish()
    while True:
        for name,(proc,row,target) in list(live.items()):
            rc = proc.poll()
            key = row["bucket"]
            if key[0]=="fit" and (target.parent/"progress.json").exists():
                state = read(target.parent/"progress.json")
                if state["step"]>=40:
                    update_peak(key,state["peak_mib"])
            if rc is None:
                continue
            if rc or not target.is_file():
                failed[name]=rc
            else:
                if key[0] in ("fit","predict"):
                    update_peak(key,read(target)["peak_mib"])
                done.append(name)
            del live[name]
            print("END",name,rc,flush=True)
            publish()
        ready = [(k,j) for k,j in wait.items() if available(k,j)]
        ready.sort(key=lambda v:{"score":0,"smoke":1,"cycle":1,"predict":2,"fit":3,"cache":3,"merge":0,"validate":2}[v[1][0]])
        for name,job in ready:
            if failed:
                break
            row = reserve(name,job)
            if row is None:
                continue
            try:
                with (logs/(name+".log")).open("xb") as log:
                    proc = subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),*job[:3]],
                           env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=row.get("uuid","")),
                           stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            except OSError:
                live.pop(name,None)
                failed[name]="launch"
                publish()
                raise
            row["pid"]=proc.pid
            live[name]=(proc,row,job[-1])
            publish()
            print("START",name,proc.pid,row["gpu"],row["peak_mib"],flush=True)
        publish()
        if not live and (not wait or failed):
            break
        time.sleep(12)
    if failed or wait:
        raise RuntimeError(failed)
    save(BASE/"finished.json",dict(run=RUN,rows=len(RX_ARMS if RXOUT else ARMS),tasks=len(done)))


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch()
    else:
        stage,side,arm = sys.argv[1:]
        check((stage,side,arm) in [j[:3] for j in jobs()],"outside registered matrix")
        folder = BASE/side/arm
        if stage=="cycle":
            from prior import next_cycle
            next_cycle()
        elif (PERIODIC or CONSENSUS or CHOICE or MODAL) and stage!="score":
            from choice_jobs import execute
            execute(stage,arm)
        elif stage=="smoke":
            from continue_pagr import smoke
            smoke(side,arm,BASE/side)
        elif stage=="fit":
            from continue_pagr import continue_row
            continue_row(side,arm,folder)
        elif stage=="predict":
            from evaluation import predict
            predict(side,arm,folder)
        else:
            from evaluation import score
            score(side,arm,folder)
