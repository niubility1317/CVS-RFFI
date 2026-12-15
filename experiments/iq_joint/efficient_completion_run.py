"""Resume the interrupted WiSig checkpoint. Copy the complete LoRa model for prediction."""
import sys
import shutil
import torch
import bindings as b
from fit import policy
from efficient_run import RUN as PREVIOUS, recipe, read_cache
from refine_run import train, predict, smoke, parent
from intervention import pair_views
from medium import loss

RUN = "20261215-phase1-iq-efficient-completion-wisig-lora-m2-r33"
ARMS = ("Q0","Q6")
ROWS = (("wisig","Q0"),("lora","Q6"))
RETRY = ROWS[0]


def recover(snapshot,net,opt,sched,sample,side,arm,seed,steps,src,origin,half):
    if (side,arm)!=RETRY:
        raise ValueError("Only WiSig Q0")
    return restore_state(snapshot,net,opt,sched,sample,side,arm,seed,steps,src,origin,half,expected=4000)


def restore_state(snapshot,net,opt,sched,sample,side,arm,seed,steps,src,origin,half,*,expected=None):
    saved = torch.load(snapshot,map_location="cpu",weights_only=True)
    step = expected if expected is not None else int(snapshot.stem.split("-")[1])
    if (not 0<step<steps or step%4000 or
        tuple(saved[k] for k in ("step","side","arm","seed","source","parent"))!=
        (step,side,arm,seed,str(src),str(origin)) or
        saved["schedule"]["T_max"]!=steps or saved["schedule"]["last_epoch"]!=step or
        saved["exposure"]!=step*2*(half-half//4)):
        raise ValueError("Incorrect checkpoint or schedule")
    net.load_state_dict(saved["model"],strict=True)
    opt.load_state_dict(saved["optimizer"])
    sched.load_state_dict(saved["schedule"])
    for _ in range(saved["step"]):
        sample.plan(half)
    torch.cuda.set_rng_state(saved["cuda_rng"])
    print("RESUME",side,arm,saved["step"],saved["accepted"],saved["exposure"],flush=True)
    return saved["step"],saved["accepted"],saved["exposure"]


def prepare(side,arm,dest):
    prev = b.RUNS/PREVIOUS
    state = b.read(prev/"state.json")
    if (state["running"] or state["failed"]!={"wisig-train-Q0":1} or
        set(state["pending"])!={"wisig-predict-Q0","wisig-score-Q0","lora-predict-Q6"}
        or "lora-train-Q6" not in state["done"]):
        raise ValueError("Prior run not terminal as expected")
    folder = prev/side/arm
    if (folder/"complete.json").exists() or (folder/"predictions.npz").exists():
        raise FileExistsError("Already predicted")
    cfg = recipe(side,arm,False)
    src,origin = parent(side,cfg)
    if (side,arm)==RETRY:
        if {p.name for p in folder.iterdir()}!={"recovery-4000.pt"}:
            raise ValueError("Unexpected pre-existing checkpoint")
        read_cache(side,prev/side)
    else:
        meta = b.read(folder/"frozen.json")
        keys = ("side","stage","seed","steps","source","parent","reader_seed","teacher",
                "target_reads","U_label_reads","captured_backward","fused_adamw")
        if tuple(meta[k] for k in keys)!=(side,arm,cfg.SEED,cfg.STEPS,str(src),str(origin),
                                            2026092702,True,0,0,True,True):
            raise ValueError("Wrong LoRa checkpoint")
        for name in ("final.pt","frozen.json","coverage.json"):
            with (folder/name).open("rb") as a,(dest/name).open("xb") as f:
                shutil.copyfileobj(a,f)
    cfg.sample,cfg.loss = pair_views,loss
    # Q0 and Q6 both have the U3 process with no extra loss.
    smoke(side,cfg)


def run(stage,side,arm=None):
    if side not in b.SIDES:
        raise ValueError(side)
    if stage=="smoke":
        name = dict(ROWS)[side]
        prepare(side,name,b.RUNS/RUN/side/name)
        return
    if (side,arm) not in ROWS:
        raise ValueError("No other completions allowed")
    dest = b.RUNS/RUN/side/arm
    if stage=="train" and (side,arm)==RETRY:
        cfg = recipe(side,arm,True)
        cfg.resume = b.RUNS/PREVIOUS/side/arm/"recovery-4000.pt"
        train(side,arm,dest,cfg)
    elif stage=="predict":
        predict(side,arm,dest,recipe(side,arm,False))
    elif stage=="score" and side=="wisig":
        from score import score
        score(dest,side,arm)
    else:
        raise ValueError("Only WiSig Q0 is resumed")


if __name__=="__main__":
    policy()
    run(*sys.argv[1:])
