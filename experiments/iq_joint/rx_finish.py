"""Complete the corrected physical-RX comparison without replaying finished queries."""
import shutil
import sys
import bindings as b
from fit import policy
import rx_run
from panel import JOINT_ARMS, EFFICIENT_ARMS
import joint_n5_run
import refine_run as rr
import efficient_run
import path_n5_run
from efficient_completion_run import restore_state

RUN = "20261215-phase1-iq-physical-rx-completion-wisig-m23-r36"
ARMS = tuple(a for a in rx_run.ARMS if a!="RX4")
IN_FLIGHT = ("Z6","Z7")


def independent(arm):
    if arm not in IN_FLIGHT:
        return True
    d = b.read(b.RUNS/b.RX_RUN/"state.json")
    k = "wisig-train-"+arm
    return k in d["done"] or k in d["failed"]


def copy_from(src,dst,names):
    for name in names:
        with (src/name).open("rb") as inp,(dst/name).open("xb") as out:
            shutil.copyfileobj(inp,out)


def prepare():
    root = b.PARENT/"wisig"
    state = b.read(b.PARENT/"state.json")
    if (state["failed"].get("wisig-train-Z0")!=1 or "wisig-predict-RX3" not in state["done"]
            or "wisig-score-RX4" not in state["done"]
            or set(state["running"])-{"wisig-train-Z6","wisig-train-Z7"}):
        raise ValueError("Original run does not match interrupted state")
    for key in ARMS:
        if key not in (*IN_FLIGHT,"RX3") and any((root/key).iterdir()):
            raise ValueError("Reconcile existing artifacts first: "+key)
    source = root/"RX3"
    if (source/"metrics.json").exists():
        raise FileExistsError("Already scored RX3")
    rr.parent("wisig")
    copy_from(source,b.RUNS/RUN/"wisig/RX3",
              ["final.pt","frozen.json","complete.json","predictions.npz","ablation.json"])
    path_n5_run.smoke("wisig")


def train_or_reuse(side,arm,folder,cfg):
    old = b.PARENT/side/arm
    if not independent(arm):
        raise ValueError("Live original task")
    if arm in IN_FLIGHT:
        if any((old/n).exists() for n in ("complete.json","predictions.npz")):
            raise FileExistsError("Unexpected existing query")
        if "wisig-train-"+arm in b.read(b.PARENT/"state.json")["done"]:
            m=b.read(old/"frozen.json")
            src,origin=rr.parent(side,cfg)
            fields=("stage","side","seed","steps","parent","source","target_reads","U_label_reads","reader_seed")
            if tuple(m[k] for k in fields)!=(arm,side,cfg.SEED,cfg.STEPS,str(origin),str(src),0,0,2026092701):
                raise ValueError("Wrong physical model")
            copy_from(old,folder,["final.pt","frozen.json","coverage.json"])
            print("REUSED",arm,flush=True)
            return
        if (old/"final.pt").exists():
            raise ValueError("Reconcile partial export")
        snapshots=sorted(old.glob("recovery-*.pt"),key=lambda p:int(p.stem.split("-")[1]))
        if snapshots:
            cfg.resume=snapshots[-1]
            cfg.restore=restore_state
    cfg.graph=False
    cfg.fused=True
    rr.train(side,arm,folder,cfg)


def run(action,side,arm=None):
    if side!="wisig" or (action!="smoke" and arm not in ARMS):
        raise ValueError("WiSig missing rows only")
    rx_run.bind()
    joint_n5_run.N5_RUN=RUN
    if action=="smoke":
        prepare()
        return
    out=b.RUNS/RUN/side/arm
    if action=="score":
        from score import score
        score(out,side,arm)
    elif arm=="RX3":
        raise ValueError("RX3 only needs scoring")
    elif arm in JOINT_ARMS:
        joint_n5_run.run(action,side,arm,run_id=RUN)
    else:
        module=efficient_run if arm in EFFICIENT_ARMS else path_n5_run
        cfg=module.recipe(side,arm,action=="train")
        if action=="train":
            train_or_reuse(side,arm,out,cfg)
        elif action=="predict":
            rr.predict(side,arm,out,cfg)
        else:
            raise ValueError(action)


if __name__=="__main__":
    policy()
    run(*sys.argv[1:])
