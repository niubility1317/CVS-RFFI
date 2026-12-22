"""Resume the two idle, never-started STAR E rows using their immutable releases."""
import json
import os
from pathlib import Path
import sys

from paper_main import PROJECT, STARS


def resume(rid, gpu):
    if rid not in STARS:
        raise ValueError(rid)
    root = PROJECT / "runs" / rid
    release = PROJECT / "releases" / (rid+"-release")
    rt = json.loads((release/"runtime.json").read_text())
    state = root / "state.json"
    before = json.loads(state.read_text())
    if (before["status"] != "WAITING_GPU" or before["step"] != "smoke" or
        list(root.iterdir()) != [state] or rt["run_id"] != rid or Path(rt["run_root"]) != root or
        rt["code_commit"] != "1cff92de93ee8ecd2fb7ded80081616cde686434"):
        raise ValueError("Only the two untouched STAR queues can resume")
    os.chdir(release)
    sys.path.insert(0,str(release))
    from experiments.pamf_lora_main import star_sg100 as sg
    sg.configure(rid)
    runner = sg.compact.runner
    if before["seeds"] != [runner.SEED]:
        raise ValueError("Wrong STAR seed")
    def update(status,**kwargs):
        runner.base._write(state,dict(status=status,seeds=[runner.SEED],target_truth_read=False,
                                      **kwargs),update=True)
    try:
        for step in ("smoke","train","predict"):
            child = runner._job(rt,step,gpu)
            update("SOURCE_SMOKE" if step=="smoke" else "RUNNING",step=step,pid=child.pid,gpu=gpu,completed=[])
            if child.wait():
                raise RuntimeError(f"STAR E {step} failed")
        update("PREDICTIONS_FROZEN",completed=[f"star_b-{runner.SEED}"])
    except Exception as exc:
        update("FAILED",error=str(exc),completed=[])
        raise


if __name__=="__main__":
    resume(sys.argv[1],int(sys.argv[2]))
