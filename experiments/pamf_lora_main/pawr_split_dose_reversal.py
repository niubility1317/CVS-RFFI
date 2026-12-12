"""Same-window direction vs magnitude at the frozen cross-frame operating point."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_balanced_peer as balanced

weak,q,repeat,base = balanced.weak,balanced.q,balanced.repeat,balanced.base
PARENT = "20261212-phase1-pawr-balanced-peer-lora-wisig-s2026121973-r01"
TAG = "PAWR_DOSE_REVERSAL"
SOURCES = ("both_weak","temporal_weak")
LEVELS = ("full","component","half")
GATES = ("original","balanced","vote")
SLOTS = (0,2,3)
# Per-source columns in fixed order. No extra prediction for the identical
# equal-RMS single controls at the component dose (the old natural singles).
MAP = ((0,1,2,3,4),(5,6,7,1,2),(8,9,10,11,12))


def load(project,side):
    stack,legacy=repeat.load(project,side)
    saved=torch.load(project/"runs"/PARENT/side/"balance.pt",map_location="cpu",weights_only=True)
    if (saved["side"]!=side or saved["parent"]!=repeat.PARENT or saved["seed"]!=balanced.SEED
        or tuple(saved["rates"])!=weak.RATES or saved["steps"]!=weak.RANK_STEPS or len(saved["gates"])!=6):
        raise ValueError("Require the frozen 1973 same-source gate suite")
    gates=[legacy]
    for params,mu,sd,cut in saved["gates"]:
        model=weak.Utility(mu.numel())
        model.load_state_dict(params,strict=True)
        gates.append((model.cuda().eval().requires_grad_(False),mu.cuda(),sd.cuda(),cut.cuda()))
    return stack,gates


def render(ref,w):
    # Keep joint, natural singles and matched singles. Entire-path withdrawals
    # (the last two columns) are not local changes about this reference.
    w=w[:,:,:5]
    change=weak.window(w-ref[:,None,None])
    j,d,g,dm,gm=change.unbind(2)
    scale=weak.rms(j)
    energy=weak.rms(d)
    supported=scale>1e-8
    factor=torch.where(supported,energy/scale.clamp_min(1e-8),0.)
    component=change[:,:,:3]*factor[:,:,None,:,None]
    if not bool(torch.isfinite(factor).all()):
        raise ValueError("Invalid dose matching")
    if ((weak.rms(component[:,:,0])-energy).abs().amax()>3e-6 or
        (weak.rms(g)-energy).abs().amax()>3e-6 or
        (weak.rms(change[:,:,3:])-scale[:,:,None]).abs().amax()>3e-6):
        raise ValueError("Actual subwindow RMS differs from prescribed dose")
    # Preserve the original 0.6% candidates bit for bit.
    # The two field pairs can have different angles. For the cross-training
    # comparison only, set both joint waves to the *first* pair's component RMS.
    common=change[:,:,:1]*factor[:,:1,None,:,None]
    same=supported[:,0]&supported[:,1]
    mismatch=(weak.rms(common[:,1,0])-energy[:,0]).abs()
    if (mismatch*same).amax()>3e-6:
        raise ValueError("The cross-training counterfactual changed window budget")
    alternatives=ref[:,None,None]+torch.cat((component,.5*change,common),2).flatten(-2)
    return torch.cat((w,alternatives),2),factor,supported


@torch.no_grad()
def predict(y,stack,gates,reader,control,batch,side):
    raw,ref,idx,w,f,ok,same=balanced.factorial(y,stack)
    mask=balanced.admit(f,ok,gates)[:,SLOTS,1]
    active=mask.any(1)
    fixed=q.compact.forward(*control,y)
    base_iq=torch.cat((raw,fixed[:,None],ref[:,None]),1)
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    pred=q.study.classified(reader,base_iq,batch,classes).argmax(2)
    if not torch.equal(pred[:,3],pred.gather(1,idx[:,None]).flatten()):
        raise ValueError("Reference is not the selected endpoint")
    waves,factors,valid=render(ref,w[:,(3,1)])
    labels=pred[:,3,None,None].expand(-1,2,14).clone()
    if bool(active.any()):
        signals=waves[active].flatten(1,2)
        labels[active]=q.study.classified(reader,signals,batch,classes).argmax(2).unflatten(1,(2,14))
    return pred,labels,mask,same,factors,valid


def stats(panes,side):
    hits,choices,masks,same,factors,valid=(torch.stack(col) for col in zip(*panes,strict=True))
    native=hits[:,:,0 if side=="wisig" else 1]
    fixed,ref=hits[:,:,2],hits[:,:,3]
    view=dict(rows=native.numel(),native=int(native.sum()),pawr=int(fixed.sum()),ref=int(ref.sum()),gates={})
    for k,name in enumerate(GATES):
        take=masks[:,:,k]
        primary=torch.where(take,choices[:,:,0,0],ref)
        cross=take & same
        out=dict(writes=int(take.sum()),common=int(cross.sum()),arms={})
        for j,source in enumerate(SOURCES):
            active=take if j==0 else cross
            preds=torch.where(active[...,None],choices[:,:,j],ref[...,None])
            weight=factors[:,:,j][active[...,None]&valid[:,:,j]]
            measure=dict(windows=len(weight),larger=int((weight>1.00001).sum()),
                         mean=float(weight.double().mean()) if len(weight) else None)
            methods={}
            for label,columns in zip(LEVELS,MAP,strict=True):
                main,d,g,dm,gm=preds[:,:,columns].unbind(2)
                def comp(z):
                    return repeat.paired_counts(main,z)
                old=torch.where(active,choices[:,:,0,columns[0]],ref)
                at_common=preds[:,:,13] if label=="component" else main
                methods[label]=dict(count=int(main.sum()),native=comp(native),pawr=comp(fixed),reference=comp(ref),
                    original=comp(primary),full=comp(preds[:,:,0]),same_dose_count=int(at_common.sum()),
                    same_dose_weak=repeat.paired_counts(at_common,old),
                    natural=[comp(g),comp(d)],matched=[comp(gm),comp(dm)],
                    exclusive=int((main&~ref&~dm&~gm).sum()),missed=int((active&~main&(ref|dm|gm)).sum()))
            out["arms"][source]=dict(measure=measure,methods=methods)
        view["gates"][name]=out
    return view


@torch.no_grad()
def group_report(i,project,side,bank,rows,stack,gates,reader,control,batch):
    x=bank["clean"][rows.tolist()]
    target=torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    panes=[]
    for view,signals in enumerate(repeat.fresh_views(project,side,bank,rows,i)):
        blocks=[]
        for j in range(0,len(signals),batch):
            y=signals[j:j+batch].cuda()
            pred,z,adopt,same,factors,valid=predict(y,stack,gates,reader,control,batch,side)
            truth=target[j:j+len(y)]
            blocks.append(tuple(a.cpu() for a in (pred==truth[:,None],z==truth[:,None,None],adopt,same,factors,valid)))
        panes.append(base.parent.pack_cache(blocks))
        print(TAG+"_VIEW",side,i,view,len(rows),flush=True)
    return {k:stats(group,side) for k,group in (("clean",panes[:1]),("suburban",panes[1:2]),("urban",panes[2:]),("disturbed",panes[1:]))}


@torch.no_grad()
def run(project,side,out):
    start=time.perf_counter()
    stack,gates=load(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    torch.manual_seed(2026121983)
    weak.smoke(side,*stack[:3])
    balanced.smoke(side,stack,gates[0])
    batch=40 if side=="wisig" else 16
    y=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    pred,z,masks,*_=predict(y,stack,gates,reader,control,batch,side)
    legacy=repeat.observations(y,stack,gates[0])
    torch.testing.assert_close(legacy[5][:,0],masks[:,0])
    groups=repeat.cohorts(project,side)
    print(TAG+"_FROZEN",side,len(groups),flush=True)
    results=[]
    for i,(h,rows,seed) in enumerate(groups):
        report=group_report(i,project,side,h,rows,stack,gates,reader,control,batch)
        results.append(dict(origin=seed,results=report))
        q.dual.bench.write_json(out/f"group-{i}.json",results[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,panels=results,
        exposure="Same previously scored 1963 source U draws. No new training. No V or target.",
        hold=[len(r) for b,r,s in groups],gates=GATES,levels=LEVELS,sources=SOURCES,
        elapsed_seconds=time.perf_counter()-start))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if list(out.glob("*.json")):
        raise FileExistsError("Existing dose study outputs")
    run(args.project,args.side,out)
