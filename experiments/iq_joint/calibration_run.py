"""N607 inference for the independently trained, frozen in-domain calibration heads."""
import sys
from pathlib import Path
import torch
import numpy as np
import bindings as b
from bench_profile import get_model
from calibration import RUN, ORIGINAL, ARMS, Calibration, Calibrated, SEED, EPOCHS, BATCH
from fit import policy, load
from measure_run import predict_native
from predict import decide


def trained(side,arm,factory=Calibration):
    folder = Path(__file__).resolve().parent/"trained"/side/arm
    m = b.read(folder/"frozen.json")
    fields = ("side","stage","parent","source","extra","reader_seed","steps","seed","target_reads","U_label_reads")
    if tuple(m[k] for k in fields)!=(side,arm,str(b.RUNS/ORIGINAL/side/"N5"),str(b.PARENT/side),
            str(b.RUNS/ORIGINAL/side),2026092701 if side=="wisig" else 2026092702,
            EPOCHS*2048*14//BATCH,SEED,0,0):
        raise ValueError("Unexpected calibration checkpoint")
    head = load(folder/"head.pt",factory(arm)).cuda().eval().requires_grad_(False)
    return m,head


@torch.no_grad()
def main(stage,side,arm=None,*,run=RUN,arms=ARMS,factory=Calibration):
    if side not in b.SIDES or (stage!="smoke" and arm not in arms):
        raise ValueError("Unknown dataset or arm")
    out = b.RUNS/run/side
    if stage=="smoke":
        parent = get_model(b.RUNS,side,"N5")
        ref,exact,_ = b.get_reader(side)
        bank = np.load(b.source_parent(side)/"pairs.npy",mmap_mode="r",allow_pickle=False)
        y = b.tensor(bank[:4,1])
        for a in arms:
            meta,h = trained(side,a,factory)
            z = Calibrated(parent,h)(y)
            if not z.isfinite().all() or decide(ref,exact(z),side).shape!=(4,):
                raise ValueError("Invalid calibration prediction")
            b.save(out/a/"frozen.json",meta)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,len(arms),flush=True)
    elif stage=="predict":
        _,h = trained(side,arm,factory)
        net = Calibrated(get_model(b.RUNS,side,"N5"),h).eval()
        predict_native(side,arm,out/arm,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out/arm,side,arm)
    else:
        raise ValueError(stage)


if __name__=="__main__":
    policy()
    main(*sys.argv[1:])
