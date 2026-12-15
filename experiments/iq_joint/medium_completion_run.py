"""Finish the seven unpredicted paired medium rows, preserving the scored row."""
import shutil
import sys
import bindings as b
from fit import policy
from paired_medium import ARMS, RUN as PREVIOUS
from paired_medium_run import recipe
from refine_run import smoke, train, predict

RUN = "20261215-phase1-iq-medium-completion-wisig-lora-m7-r28"
RETRY = ("wisig", "F11")
DONE = ("wisig", "F21")
ROWS = [(s,a) for s in b.SIDES for a in ARMS if (s,a)!=DONE]


def prepare(side, root):
    old = b.RUNS/PREVIOUS
    state = b.read(old/"state.json")
    pending = {s+"-predict-"+a for s,a in ROWS} | {"wisig-score-"+a for s,a in ROWS if s=="wisig"}
    if (state["running"] or state["failed"]!={"wisig-train-F11":1}
            or set(state["pending"])!=pending or "wisig-score-F21" not in state["done"]):
        raise ValueError("Original queue differs from terminal failure")
    for s,a in ROWS:
        if s!=side:
            continue
        folder = old/s/a
        if (s,a)==RETRY:
            if any(folder.iterdir()):
                raise FileExistsError("Reconcile incomplete training")
            continue
        if (folder/"complete.json").exists() or (folder/"predictions.npz").exists():
            raise FileExistsError("Unexpected completed predictions")
        cfg = recipe(s,a,training=False)
        src,parent = cfg.parent(s)
        meta = b.read(folder/"frozen.json")
        fields = ("side","stage","seed","steps","source","parent","reader_seed","teacher",
                  "target_reads","U_label_reads","captured_backward","fused_adamw")
        if tuple(meta[k] for k in fields)!=(s,a,cfg.SEED,cfg.STEPS,str(src),str(parent),
                2026092701 if s=="wisig" else 2026092702,True,0,0,True,True):
            raise ValueError("Mismatched frozen parent")
        for filename in ("frozen.json","coverage.json","final.pt"):
            with (folder/filename).open("rb") as srcfile,(root/a/filename).open("xb") as dest:
                shutil.copyfileobj(srcfile,dest)


def run(action,side,arm=None):
    if side not in b.SIDES or (action!="smoke" and (side,arm) not in ROWS):
        raise ValueError("Only unpredicted paired medium rows")
    root = b.RUNS/RUN/side
    if action=="smoke":
        prepare(side,root)
        smoke(side,recipe(side,"F11",training=False))
    elif action=="train" and (side,arm)==RETRY:
        train(side,arm,root/arm,recipe(side,arm,training=True))
    elif action=="predict":
        predict(side,arm,root/arm,recipe(side,arm,training=False))
    elif action=="score" and side=="wisig":
        from score import score
        score(root/arm,side,arm)
    else:
        raise ValueError("Only WiSig F11 needs training, LoRa is scored locally")


if __name__=="__main__":
    policy()
    run(*sys.argv[1:])
