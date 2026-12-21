"""One launch owner with at most one GPU worker per side and card."""
import os
import subprocess
import sys
import time

from bindings import SIDES, save
from dispatch import available, CWD
from lcf_prune_run import ROOT, ARMS


def main():
    ROOT.mkdir()
    logs = ROOT / "logs"
    logs.mkdir()
    for side in SIDES:
        (ROOT / side).mkdir()
    phases = ["train", "predict", "score"]
    next_phase = dict.fromkeys(SIDES, 0)
    running, failed, done = {}, {}, []
    while True:
        for side, (proc, gpu, log) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del running[side]
            stage = phases[next_phase[side]]
            key = side + "-" + stage
            outputs = {"train": ["cost.json"], "predict": [a+"/complete.json" for a in ARMS],
                       "score": ["paired.json"]}[stage]
            if code or not all((ROOT / side / name).is_file() for name in outputs):
                failed[key] = code
            else:
                done.append(key)
                next_phase[side] += 1
            print("END", key, code, flush=True)
        for side, index in next_phase.items():
            if failed or side in running or index == len(phases):
                continue
            stage = phases[index]
            gpu = None
            if stage != "score":
                used = {job[1] for job in running.values()}
                cards = [n for n in available(6144) if n not in used]
                if not cards:
                    continue
                gpu = cards[0]
            log = (logs / (side+"-"+stage+".log")).open("xb")
            args = ["score_lcf_prune.py", side] if stage == "score" else ["lcf_prune_run.py", stage, side]
            proc = subprocess.Popen([sys.executable, "-Bu", *args], cwd=CWD, stdin=subprocess.DEVNULL,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu)),
                                    stdout=log, stderr=subprocess.STDOUT)
            running[side] = proc, gpu, log
            print("START", stage, side, proc.pid, gpu, flush=True)
        save(ROOT / "state.tmp", dict(pid=os.getpid(), failed=failed, done=done,
             running={s: [p.pid, g] for s, (p, g, _) in running.items()}))
        (ROOT / "state.tmp").replace(ROOT / "state.json")
        if not running and (failed or len(done) == 6):
            break
        time.sleep(10)
    if failed:
        raise RuntimeError(failed)
    save(ROOT / "finished.json", dict(rows=2 * len(ARMS), done=done))


if __name__ == "__main__":
    main()
