"""Prediction-only continuation of the exact LoRa matrix. No training or new selection."""
from pathlib import Path
import torch
from common import (BASE,BATCHES,PROJECT,RUN,RX_SOURCE,RXSCORE,SEEDS,SIDE,check,read,
                    reader_api,save)
from receiver import ARMS,ROOT,load,outputs
from train import batches,checked


def check_frozen(frozen,arm):
    cfg=frozen["source"]
    check(RXSCORE and SIDE=="lora" and (cfg["run"],cfg["side"],cfg["arm"],cfg["cycle"])==
          (RX_SOURCE,SIDE,arm,8) and cfg["query_reads"]==cfg["u_tx_reads"]==frozen["query_reads"]==0
          and frozen["step"]==6*BATCHES[SIDE],"wrong source or incomplete fit")


@torch.no_grad()
def smoke():
    from choice_eval import shared_batch
    from choice_fit import MICRO,peak
    parent=PROJECT/"runs"/RX_SOURCE
    state=read(parent/"state.json")
    ctl=Path("/proc")/str(state["pid"])/"stat"
    check(len(state["done"])==9 and state["done"][-1]=="validate-lora-GATES" and
          not state["running"] and not state["failed"] and len(state["pending"])==18 and
          not any((parent/"logs").glob("predict-*.log")) and
          (not ctl.exists() or ctl.read_text().split(") ")[1][0] in ("T","Z")),"other owner")
    src=parent/SIDE
    selected=read(src/"selected.json")
    check(selected["side"]==SIDE and selected["query_reads"]==0 and set(selected["results"])==set(ARMS),
          "unfrozen decision")
    for a in ARMS:
        check_frozen(read(src/a/"frozen.json"),a)
        check(read(src/a/"validation.json")["arm"]==a,"wrong validation")
        (ROOT/a).mkdir()
        for f in ("teacher.pt","config.json","frozen.json","validation.json"):
            (ROOT/a/f).symlink_to(src/a/f)
    for f in ("selected.json","omission.json"):
        (ROOT/f).symlink_to(src/f)
    cpu=checked(SIDE,*next(batches(SIDE,"ALL",0)))
    api=reader_api(SIDE)
    port=load(api)
    models=list(api.paper.readers(SIDE))
    check(tuple(m[0] for m in models)==SEEDS,"reader seeds")
    y=cpu[0][:MICRO].cuda()
    pred,_=shared_batch(api,models,port,outputs(),y)
    check(pred.shape==(len(y),1+len(ARMS),3),"prediction shape")
    save(ROOT/"smoke.json",dict(run=RUN,source=RX_SOURCE,side=SIDE,query_reads=0,peak_mib=peak()))
    print("INFERENCE SMOKE PASS",RX_SOURCE,len(ARMS),peak(),flush=True)
