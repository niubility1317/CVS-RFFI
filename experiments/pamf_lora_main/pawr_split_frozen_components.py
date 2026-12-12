"""One locked policy on other physical records, no refit or comparison-based selection."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_dose_reversal as study


balanced,repeat,q,weak,base = study.balanced,study.repeat,study.q,study.weak,study.base
TAG = "PAWR_FROZEN_COMPONENTS"
SEED = 2026121993


def cohorts(project,side):
    b,train,joined,fit,first = weak.roles(project,side)
    known = set(b["physical_u_rows"][train].tolist()) | set(joined["physical_u_rows"][fit].tolist())
    for bank,rows in first:
        known.update(bank["physical_u_rows"][rows].tolist())
    for bank,rows,seed in repeat.cohorts(project,side):
        known.update(bank["physical_u_rows"][rows].tolist())
    excluded=[]
    groups=[]
    for old in (q.cg.cross,q.cg.fusion,q.cg.profile):
        n=len(old.SIZES)
        h,panels=q.ratio.adoption.source(project,side,sizes=old.SIZES,seed=old.SEED,exclude_adoption=True,
                        exclude_partitions=tuple(excluded),selected_roles=(n-2,n-1))
        for rows in panels:
            physical=set(h["physical_u_rows"][rows].tolist())
            if len(physical)!=450 or physical.intersection(known):
                raise ValueError("Wrong held size or physical overlap with fitting or screening")
            known.update(physical)
            groups.append((h,rows,old.SEED))
        excluded.append((old.SIZES,old.SEED))
    return groups


def locked(y,stack,gate):
    raw,ref,idx,w,features,ok,same,bases=balanced.factorial(y,stack,return_bases=True)
    model,mu,sd,cut=gate
    merit=weak.scores(model(((features-mu)/sd).clamp(-8.,8.)))[:,balanced.PEER]
    take=(merit>=cut[1])&ok&same
    if not bool(merit.isfinite().all()):
        raise ValueError("Invalid admission prediction")
    # Slot 1 uses weak-response DURA and conventional paired spectral gain.
    waves,ratio,supported=study.render(ref,w[:,(3,1)])
    action=waves[:,1,study.MAP[1]]
    factor=ratio[:,1]
    full=weak.window(w[:,1,5:7]-bases)
    survivors=bases+(full*factor[:,None,:,None]).flatten(-2)
    candidates=torch.cat((action,survivors,w[:,1,:1]),1)
    return raw,ref,idx,candidates,take[:,None],same


def renamed(report):
    for field in ("counts","comparisons"):
        report[field]["same_direction_full"]=report[field].pop("without_peer")
    report.pop("unmatched_plain")
    return report


@torch.no_grad()
def held(i,project,side,h,rows,stack,gate,reader,baseline,batch):
    x=h["clean"][rows.tolist()]
    target=torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    parts=[]
    for v,signals in enumerate(repeat.fresh_views(project,side,h,rows,i)):
        output=[]
        for j in range(0,len(rows),batch):
            y=signals[j:j+batch].cuda()
            original,ref,idx,candidates,take,same=locked(y,stack,gate)
            fixed=q.compact.forward(*baseline,y)
            original_iq=torch.cat((original,fixed[:,None],ref[:,None]),1)
            classes=q.dual.identity.CLASSES_PER_SIDE[side]
            src=q.study.classified(reader,original_iq,batch,classes).argmax(2)
            if not torch.equal(src[:,3],src.gather(1,idx[:,None]).flatten()):
                raise ValueError("Original and recomputed endpoint disagree")
            chosen=take[:,0]
            pred=src[:,3:4].expand(-1,8).clone()
            if bool(chosen.any()):
                pred[chosen]=q.study.classified(reader,candidates[chosen],batch,classes).argmax(2)
            hit=torch.cat((src,pred),1)==target[j:j+len(y),None]
            output.append(tuple(t.cpu() for t in (hit,idx,take,same)))
        parts.append(base.parent.pack_cache(output))
        print(TAG+"_VIEW",side,i,v,len(rows),flush=True)
    return {key:renamed(repeat.report(test,side,0)) for key,test in
            (("clean",parts[:1]),("suburban",parts[1:2]),("urban",parts[2:]),("disturbed",parts[1:]))}


@torch.no_grad()
def run(project,side,out):
    start=time.perf_counter()
    stack,gates=study.load(project,side)
    # gates[0] is 1943, gates[1] is the 1973 blocked refit; gates[2] is balanced fold 1.
    gate=gates[2]
    torch.manual_seed(SEED)
    balanced.smoke(side,stack,gates[0])
    y=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    raw,ref,idx,candidates,mask,same=locked(y,stack,gate)
    a,r,i,w,f,ok,s=balanced.factorial(y,stack)
    torch.testing.assert_close(mask[:,0],balanced.admit(f,ok,gates)[:,2,1]&s)
    exact=study.render(r,w[:,(3,1)])[0][:,1,study.MAP[1]]
    torch.testing.assert_close(candidates[:,:5],exact)
    reader=q.dual.identity.reader(project,side)
    baseline=q.compact.teacher(project,side)
    if not bool(reader(candidates[:,0]).isfinite().all()):
        raise ValueError("Non-finite predictions from frozen IQ replay")
    data=cohorts(project,side)
    print(TAG+"_LOCKED",side,[s for _,_,s in data],gate[3].tolist(),flush=True)
    result=[]
    for i,(h,rows,origin) in enumerate(data):
        item=held(i,project,side,h,rows,stack,gate,reader,baseline,48 if side=="wisig" else 24)
        result.append(dict(origin=origin,results=item))
        q.dual.bench.write_json(out/f"group-{i}.json",result[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,panels=result,hold=[len(r) for h,r,s in data],
        policy="balanced/temporal_weak/component",gate_threshold=float(gate[3][1]),parent=study.PARENT,
        elapsed_seconds=time.perf_counter()-start,claim="Physical records disjoint from 1943 through 1983; historical source U replay, no true TX."))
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
        raise FileExistsError("Existing locked outputs")
    run(args.project,args.side,out)
