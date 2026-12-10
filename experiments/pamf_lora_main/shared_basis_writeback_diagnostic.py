"""Paired frozen-WiSig counterfactual at two identical first-step RMS levels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_dose_ladder as ladder
from .factorized_iq_restore import iq, power
from .packet_iq_policy import pair_summary
from .shared_basis_iq_model import ARMS, equal_power
from .source_pair_consistency_model import soft_clip
from .source_pair_consistency_study import load_candidates
from .supported_iq_model import frame_masks


LABELS = ("anchor", "shape_low", "plain_low", "plain_high", "shape_high")
SEED = 2026121321


def first_pair(model, received, state):
    raw = state.raw
    observed = received / raw.scale
    anchor, measured = state.anchor, state.measured
    coord = model.restorer.capture_coordinate(raw.delayed.sigmoid())
    capture, support = frame_masks(measured, coord)
    stage = raw.states[0]
    receiver = raw.action.apply(stage)
    error = measured - raw.action.apply(anchor)
    adjoint = raw.action.adjoint(capture * error)
    size = power(observed - measured).clamp_min(1e-10).sqrt()
    features = torch.cat((iq(observed), iq(measured), iq(receiver), iq(error), iq(adjoint)), 1)
    gate = model.gate(features).sigmoid()[:, 0]
    prior = support * gate * soft_clip(stage - anchor, .16 + .55 * size)
    delta = receiver - measured
    unit = torch.polar(torch.ones_like(measured.real), measured.angle())
    real = (delta * unit.conj()).real * unit
    native = gate * soft_clip(.85 * real + .15 * delta, .20 * size + .006)
    plain = (1 - coord) * native + coord * prior
    shaped = state.final - anchor
    plain_low = equal_power(plain, shaped)
    shape_high = equal_power(shaped, plain)
    torch.testing.assert_close(power(shaped), power(plain_low), rtol=2e-4, atol=4e-10)
    torch.testing.assert_close(power(plain), power(shape_high), rtol=2e-4, atol=4e-10)
    outputs = [anchor, state.final, anchor + plain_low, anchor + plain, anchor + shape_high]
    doses = torch.cat((power(shaped).sqrt(), power(plain).sqrt()), -1)
    defined = (power(shaped)>1e-10) & (power(plain)>1e-10)
    return [x * raw.scale for x in outputs], doses, defined[:,0]


@torch.no_grad()
def predict(project, source, root, panel):
    d = source / f"panel{panel}"
    out = root / f"panel{panel}"
    ids, rx, day = ladder.selection(d, "wisig", panel)
    frozen = bench.load_npz(d / "predictions.npz")
    model = load_candidates(source / "models", "wisig", SEED, ARMS, covered=True)[2]
    reader = identity.reader(project, "wisig")
    probe = torch.randn(2,256,dtype=torch.complex64,device="cuda")
    logits = reader(model(probe))
    if logits.shape != (2,identity.CLASSES_PER_SIDE["wisig"]) or not bool(logits.isfinite().all()):
        raise ValueError("Actual-checkpoint IQ smoke failed")
    print("WRITEBACK_ACTUAL_CHECKPOINT_PASS", panel, flush=True)
    scores, rates, active = [], [], []
    for scene in bench.SCENES:
        x = bench.load_npz(d / f"{scene}.npz")
        if any(not np.array_equal(x[k], v) for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True)):
            raise ValueError("Source packet order changed")
        pred, doses, valid = [], [], []
        for i in range(0,len(ids),40):
            y=io.arr_tensor(x["raw"][i:i+40],"cuda:0")
            outputs, magnitude, defined=first_pair(model,y,model(y,details=True))
            results=[reader(z) for z in outputs]
            if any(not bool(r.isfinite().all()) for r in results):
                raise ValueError("Nonfinite frozen readout")
            pred.append(torch.stack([r.argmax(-1) for r in results]).tolist())
            doses.extend(magnitude.tolist())
            valid.extend(defined.tolist())
        scores.append(np.concatenate(pred,axis=-1))
        rates.append(doses)
        active.append(valid)
        print("WRITEBACK_VIEW",panel,scene,flush=True)
    predictions=np.asarray(scores,dtype=np.int16)
    for i,key in enumerate(("basis_shape_anchor","basis_shape")):
        idx=frozen["modes"].tolist().index(key)
        if not np.array_equal(predictions[:,i],frozen["predictions"][:,idx]):
            raise ValueError("Original frozen readout parity failed")
    bench.save_npz(out / "counterfactual.npz",ids=ids,rx=rx,day=day,views=bench.SCENES,labels=LABELS,
                   predictions=predictions,doses=np.asarray(rates),both_defined=active)
    print("WRITEBACK_FROZEN",panel,flush=True)


def score(project, source, root):
    datasets=[]
    for k in (0,1):
        z=bench.load_npz(root / f"panel{k}" / "counterfactual.npz")
        ids,rx,day=ladder.selection(source / f"panel{k}","wisig",k)
        if (tuple(z["views"])!=bench.SCENES or tuple(z["labels"])!=LABELS
            or z["predictions"].shape!=(7,len(LABELS),len(ids)) or z["doses"].shape!=(7,len(ids),2)
            or z["both_defined"].shape!=(7,len(ids))
            or z["predictions"].min()<0 or z["predictions"].max()>=identity.CLASSES_PER_SIDE["wisig"]
            or any(not np.array_equal(z[name],v) for name,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Counterfactual panel is incomplete")
        datasets.append(z)
    if np.intersect1d(datasets[0]["ids"],datasets[1]["ids"]).size:
        raise ValueError("Counterfactual physical IDs overlap")
    truth=np.concatenate([identity.source_truth(project,"wisig",d["ids"],d["rx"]) for d in datasets])
    hit=np.concatenate([d["predictions"] for d in datasets],axis=-1)==truth[None,None]
    doses=np.concatenate([d["doses"] for d in datasets],axis=1)
    both=np.concatenate([d["both_defined"] for d in datasets],axis=1)
    rx=np.concatenate([d["rx"] for d in datasets])
    matrix={}
    for a,b in (("shape_low","plain_low"),("shape_high","plain_high"),("shape_low","anchor"),("plain_high","anchor")):
        x,y=hit[1:,LABELS.index(a)],hit[1:,LABELS.index(b)]
        matrix[f"{a}_vs_{b}"]={"all":pair_summary(x,y,np.ones_like(x),rx),"both":pair_summary(x,y,both[1:],rx)}
    bench.write_json(root/"scores.json",dict(matrix=matrix,correct=dict(zip(LABELS,hit[1:].sum((0,2)).tolist())),
                     both=int(both[1:].sum()),median_dose=np.median(doses[1:][both[1:]],axis=0).tolist(),
                     mean_dose=doses[1:].mean((0,1)).tolist(),clean=dict(zip(LABELS,hit[0].sum(-1).tolist()))))
    print("WRITEBACK_TRUTH_LAST_COMPLETE",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("predict","score"))
    p.add_argument("project",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=="predict":
        predict(a.project,a.source,a.root,a.panel)
    else:
        score(a.project,a.source,a.root)


if __name__ == "__main__":
    main()
