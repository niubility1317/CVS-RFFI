"""One REC publisher. Cooperate via N607 shared per-card locks and visible reservations."""
import os
import subprocess
import sys
import time
from pathlib import Path
from bindings import PROJECT, SIDES, save, read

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


def choices(cards, apps, states, need):
    free = {g:cards[g][1]-MARGIN for g in ORDER}
    occupancy = dict.fromkeys(ORDER,0)
    ready = []
    for line,state in states.items():
        jobs = state.get("jobs")
        entries = state.get("reservations",[]) if jobs is None else [
            j for j in jobs if j["status"] in ("RESERVED","STARTING","RUNNING")]
        for r in entries:
            g = int(r["gpu"])
            occupancy[g] += 1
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
                  key=lambda g:(occupancy[g],ORDER.index(g)))


def atomic(path,obj):
    tmp = path.with_suffix(".tmp")
    save(tmp,obj)
    tmp.replace(path)


def dispatch(root,tasks,count,runner,required):
    import fcntl
    root.mkdir()
    logs = root/"logs"
    logs.mkdir()
    for side in SIDES:
        (root/side).mkdir()
    shared = PROJECT/"runtime"/"phase2_gpu"
    shared.mkdir(parents=True,exist_ok=True)
    # A previous REC run can still be scoring/predicting in REC.json.
    # All three owners enumerate *.json. Never overwrite another run's reservations.
    queue = shared/f"REC-{root.name}.json"
    if queue.exists():
        previous = read(queue)
        if previous.get("ready") or previous.get("reservations"):
            raise RuntimeError("Existing REC work requires reconciliation")
    waiting,live,done,failed = list(tasks),{},[],{}
    pid = os.getpid()
    def publish():
        pending = [dict(task=name,peak_mib=required(stage,args[1]))
                   for name,stage,args,deps,_ in waiting
                   if not failed and stage!="score" and set(deps).issubset(done)]
        atomic(queue,dict(owner="REC",run_id=root.name,pid=pid,updated=time.time(),ready=pending,
                          reservations=[v[1] for v in live.values() if v[1]["gpu"] is not None]))
    def eligible(need):
        return choices(*snapshot(),{p.stem:read(p) for p in shared.glob("*.json")},need)
    def reserve(job):
        name,stage,args,_,outputs = job
        need = required(stage,args[1])
        for gpu in eligible(need):
            with (shared/f"gpu-{gpu}.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if gpu not in eligible(need):
                    continue
                entry = dict(task=name,gpu=gpu,pid=None,peak_mib=need,uuid=snapshot()[0][gpu][0])
                live[name] = (None,entry,outputs)
                waiting.remove(job)
                publish()
                return entry
        return None
    publish()
    while True:
        for name,(proc,entry,outputs) in list(live.items()):
            rc = proc.poll()
            if rc is None:
                continue
            if rc or not all(p.is_file() for p in outputs):
                failed[name] = rc
            else:
                done.append(name)
            del live[name]
            print("END",name,rc,flush=True)
            publish()
        ready = [j for j in waiting if set(j[3]).issubset(done)]
        ready.sort(key=lambda j: {"score":0,"predict":1,"prepare":2,"fit":3}[j[1]])
        for job in ready:
            if failed:
                break
            name,stage,args,_,outputs = job
            if stage=="score":
                if sum(v[1]["gpu"] is None for v in live.values())>=2:
                    continue
                entry = dict(task=name,gpu=None,pid=None,peak_mib=0)
                waiting.remove(job)
            else:
                entry = reserve(job)
                if entry is None:
                    continue
            gpu = entry["gpu"]
            try:
                with (logs/(name+".log")).open("xb") as fp:
                    proc = subprocess.Popen([sys.executable,"-Bu",runner,*args],
                                 cwd=Path(__file__).resolve().parent,stdin=subprocess.DEVNULL,
                                 stdout=fp,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",
                                          CUDA_VISIBLE_DEVICES="" if gpu is None else entry["uuid"]))
            except OSError:
                live.pop(name,None)
                failed[name] = "launch"
                publish()
                raise
            entry["pid"] = proc.pid
            live[name] = (proc,entry,outputs)
            publish()
            print("START",name,proc.pid,gpu,entry["peak_mib"],flush=True)
        atomic(root/"state.json",dict(pid=pid,failed=failed,done=done,
              running={k:[p.pid,v["gpu"]] for k,(p,v,_) in live.items()},pending=[t[0] for t in waiting]))
        if not live and (not waiting or failed):
            break
        time.sleep(5)
    if failed:
        raise RuntimeError(failed)
    save(root/"finished.json",dict(tasks=len(done),rows=count))
