"""Complete four unpredicted LoRa rows. Reuse three finished checkpoints without mutation."""
import shutil
import sys
import bindings as b
from fit import policy
from graph_fit import ARMS, RUN as PREVIOUS
from graph_fit_run import recipe
from refine_run import train, predict, smoke

RUN = "20261215-phase1-iq-graph-completion-wisig-lora-m4-r26"
RETRY = "Y12"


def prepare(root):
    previous = b.RUNS/PREVIOUS
    state = b.read(previous/"state.json")
    if (state["running"] or state["failed"]!={"lora-train-Y12":1} or
            set(state["pending"])!={"lora-predict-"+a for a in ARMS}):
        raise ValueError("Original queue not terminal at the recorded failure")
    for key in ARMS:
        old = previous/"lora"/key
        if (old/"complete.json").exists() or (old/"predictions.npz").exists():
            raise FileExistsError("Unexpected existing predictions")
        if key==RETRY:
            if any(old.iterdir()):
                raise FileExistsError("Reconcile partial training before retrying")
            continue
        cfg = recipe("lora",key,training=False)
        src,parent = cfg.parent("lora")
        m = b.read(old/"frozen.json")
        keys = ("side","stage","seed","steps","source","parent","reader_seed","teacher",
                "target_reads","U_label_reads","captured_backward","fused_adamw")
        if tuple(m[k] for k in keys)!=("lora",key,cfg.SEED,cfg.STEPS,str(src),str(parent),
                                     2026092702,True,0,0,True,True):
            raise ValueError("Mismatched original training row")
        for name in ("frozen.json","coverage.json","final.pt"):
            with (old/name).open("rb") as inp,(root/key/name).open("xb") as out:
                shutil.copyfileobj(inp,out)


def run(stage,side,arm=None):
    if side!="lora" or (stage!="smoke" and arm not in ARMS):
        raise ValueError("Only the registered LoRa completion is permitted")
    root = b.RUNS/RUN/side
    if stage=="smoke":
        prepare(root)
        smoke(side,recipe(side,RETRY,training=False))
    elif stage=="train" and arm==RETRY:
        cfg = recipe(side,arm,training=True)
        cfg.backup_every = 4000
        train(side,arm,root/arm,cfg)
    elif stage=="predict":
        predict(side,arm,root/arm,recipe(side,arm,training=False))
    else:
        raise ValueError("Only Y12 requires training")


if __name__=="__main__":
    policy()
    run(*sys.argv[1:])
