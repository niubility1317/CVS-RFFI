"""Refit the two stage paths in the same endpoint coordinates and measure conditional innovations."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_protected_operators as p

r,u,f,j,q,weak,rms = p.r,p.u,p.f,p.j,p.q,p.weak,p.rms
SEED=2026122083
TAG="PAWR_NESTED_RESPONSE"
PARENT=p.PARENT
# Columns: anchor, measurement residual, other frames, three stage features per path.
COMMON=(0,1,2)
LEFT=(*COMMON,3,4,5)
RIGHT=(*COMMON,6,7,8)
SUBSETS=(COMMON,LEFT,RIGHT,tuple(range(9)))
FORMS=("common","dura","gain","mean","joint","excess","radial","joint_only")
PRIMARY="joint"


def design(t,ref):
    size=rms(ref).clamp_min(1e-6)[:,None,None]
    z=f.frames(ref)/size
    def align(v):
        m=f.frames(v)/size
        return m*f.phase(m,z)
    peer,trust=weak.base.independent_peers(z)
    fields=[z,align(t[:,0])-z,trust*(peer-z)]
    for k in (1,3):
        coarse,end=align(t[:,k]),align(t[:,k+1])
        # The last feature carries envelope change separately from the complex response.
        level=(end.abs()-coarse.abs())/torch.sqrt(.04+z.abs().square())
        fields.extend((coarse-z,end-z,z*level))
    return torch.stack(fields,2),size


def statistics(t,x,basis):
    # Equal training mass for both reference roles. No policy score is used in waveform fitting.
    result=[]
    for ref in (t[:,2],t[:,4]):
        signals,_=design(t,ref)
        clean=f.frames(f.unit(x))
        end=signals[:,:,0]
        rot=f.phase(end,clean)
        a=torch.cat((signals*rot[:,:,None],(clean-end*rot)[:,:,None]),2)
        result.append(torch.stack([f.transform(a,key,basis).transpose(-1,-2) for key in u.BRANCHES]))
    return torch.cat(result,1).flatten(1,2)


def moments(sample):
    return torch.stack([f.moments(v) for v in sample])


def solve(gram):
    models=torch.zeros((*gram.shape[:2],9,len(SUBSETS)),dtype=torch.complex64,device=gram.device)
    for col,selected in enumerate(SUBSETS):
        keep=list(selected)+[9]
        small=gram[:,:,keep,:][:,:,:,keep]
        # Solve the reduced systems again. The restricted predictors cannot read the omitted path.
        for i in range(2):
            models[i,:,list(selected),col]=f.fit_operator(small[i])
    return models


@torch.no_grad()
def fit(project,side,bank,rows,stack,basis,batch):
    x=bank["clean"][rows.tolist()]
    if len(x)!=1800:
        raise ValueError("Expected 1800 unique training records")
    gram=0.
    first=q.prior.prev.source_views(project,side,bank,rows)
    second=f.replicate(project,side,bank,rows)
    for view,(y,z) in enumerate(zip(first,second,strict=True)):
        if view==0:
            torch.testing.assert_close(y,x)
            torch.testing.assert_close(z,x)
        elif torch.equal(y,z):
            raise ValueError("Expected different channel realizations")
        for start in range(0,len(x),batch):
            clean=x[start:start+batch].cuda()
            def sample(v):
                t=weak.stages(*stack[:2],v[start:start+batch].cuda())[2]
                return statistics(t,clean,basis)
            a=sample(y)
            if not view:
                gram=gram+2.*moments(a)
            else:
                b=sample(z)
                gram=gram+.5*(moments(a)+moments(b))+ .75*moments(a-b)
        print(TAG+"_FIT",side,view,len(x),flush=True)
    return solve(gram)


def proposals(t,ref,basis,models):
    raw,size=design(t,ref)
    updates=[]
    for key,mat in zip(u.BRANCHES,models,strict=True):
        fields=f.transform(raw,key,basis)
        pred=torch.einsum("btcf,fcr->btrf",fields,mat)
        updates.append((f.inverse(pred,key,basis)*size[:,:,None]).transpose(1,2).flatten(-2))
    c,d,g,joint=torch.stack(updates).mean(0).unbind(1)
    mean=.5*(d+g)
    radial=ref*((joint*ref.conj()).real/(ref.abs().square()+.04*rms(ref).square()[:,None]).clamp_min(1e-8))
    return torch.stack((c,d,g,mean,joint,2*joint-mean,radial),1)


def norm_to(x,z):
    target=rms(z)
    length=rms(x)
    return x*(target/length.clamp_min(1e-8))[...,None]


def matched(delta,full):
    z,target=u.window(delta),u.window(full)
    missing=(rms(z)<1e-8)&(rms(target)>1e-7)
    res=norm_to(z,target)
    if (rms(res)-rms(target)).abs().masked_fill(missing,0.).amax()>6e-6:
        raise ValueError("Dose mismatch in window control")
    return res.flatten(1),missing.any(1)


def scaled(raw,ref,permit):
    length=rms(raw)
    scale=r.DOSE*rms(ref)
    out=raw*(scale[:,None]/length.clamp_min(1e-8))[:,:,None]
    phase_ok=((ref+out[:,-1])*ref.conj()).real.amin(1)>=0.
    active=permit&(length.amin(1)>1e-8)&phase_ok
    out=out*active[:,None,None]
    if (rms(out)-scale[:,None]*active[:,None]).abs().amax()>6e-6:
        raise ValueError("Changed intervention amplitude")
    return out,active


@torch.no_grad()
def predict(y,stack,gate,parent,frame,previous,models,weights):
    data=r.grid(y,stack,gate,parent,frame,previous)
    ids,actions=r.decisions(data,models)
    idx=ids[:,-1]
    ref=u.at(data["pair"],idx)
    old=u.at(data["menu"],data["prior"])[:,1]
    prior=r.gather(data["menu"],idx,u.at(actions,idx))
    basis=frame[0][0]
    raw=proposals(data["t"],ref,basis,weights)
    moves,active=scaled(raw,ref,data["allow"].all(1))
    local=u.at(data["local"],idx)
    combined=local.sum(1)
    outputs=torch.cat(((ref+combined)[:,None]+moves,(ref+moves[:,4])[:,None]),1)
    # Natural removal uses the reduced predictor in the same units as the full one.
    factor=r.DOSE*rms(ref)*active/rms(raw[:,4]).clamp_min(1e-8)
    natural=local+raw[:,1:3]*factor[:,None,None]
    full=combined+moves[:,4]
    dm,md=matched(natural[:,0],full)
    gm,mg=matched(natural[:,1],full)
    solo=[]
    for b in range(2):
        z=data["pair"][:,b]
        branch=proposals(data["t"],z,basis,weights)[:,b+1]
        delta=norm_to(branch,z)*r.DOSE*active[:,None]
        stand=j.standalone(parent[2][j.PRIMARY],b,data["t"],data["h"],data["pair"])
        solo.append(z+delta+(stand*u.at(data["dose"],idx)[:,:,None]).flatten(1))
    controls=torch.stack((ref+natural[:,0],ref+natural[:,1],ref+dm,ref+gm,*solo),1)
    detail=torch.cat((old[:,None],prior[:,None],(ref+combined)[:,None],outputs,controls),1)
    if not bool(detail.isfinite().all()):
        raise ValueError("Nonfinite conditional response")
    return data,idx,detail,active,md|mg


def report(panes,side):
    base,idx,test,use,missing=(torch.stack(x) for x in zip(*panes,strict=True))
    d,g,timed,pawr,amp=base.unbind(2)
    native=d if side=="wisig" else g
    frozen,prior,local=test[:,:,:3].unbind(2)
    variants=dict(zip(FORMS,test[:,:,3:11].unbind(2),strict=True))
    left,right,dm,gm,solo_d,solo_g=test[:,:,11:].unbind(2)
    main=variants[PRIMARY]
    ref=torch.where(idx==0,d,timed)
    cmp=u.repeat.paired_counts
    def row(z):
        return dict(count=int(z.sum()),native=cmp(z,native),pawr=cmp(z,pawr),frozen=cmp(z,frozen),
                    amp=cmp(z,amp),prior=cmp(z,prior))
    hold=lambda z:torch.where(missing,main,z)
    return dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),amp=int(amp.sum()),
        frozen=int(frozen.sum()),prior=int(prior.sum()),reference=int(ref.sum()),local=int(local.sum()),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),unmatched=int(missing.sum()),
        variants={k:row(z) for k,z in variants.items()},
        vs_common=cmp(main,variants["common"]),vs_mean=cmp(main,variants["mean"]),
        frame_effect=cmp(main,local),local_effect=cmp(main,variants["joint_only"]),
        natural=[cmp(main,right),cmp(main,left)],matched=[cmp(main,hold(gm)),cmp(main,hold(dm))],
        whole=[cmp(main,solo_g),cmp(main,solo_d)],
        upgrade=[cmp(main,variants[k]) for k in ("gain","dura")],
        own=[cmp(variants[k],variants["common"]) for k in ("dura","gain")],
        exclusive=int((main&~ref&~dm&~gm&~missing).sum()))


@torch.no_grad()
def held(project,side,bank,rows,stack,gate,parent,frame,previous,models,weights,reader,control,batch,index):
    x=bank["clean"][rows.tolist()]
    teacher=torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panes=[]
    for view,signals in enumerate(u.repeat.fresh_views(project,side,bank,rows,index)):
        chunks=[]
        for a in range(0,len(rows),batch):
            y=signals[a:a+batch].cuda()
            data,idx,detail,use,missing=predict(y,stack,gate,parent,frame,previous,models,weights)
            baseline=q.compact.forward(*control,y)
            comparison=torch.cat((data["raw"],data["pair"][:,1:],baseline[:,None],data["old_amp"][:,None]),1)
            base=q.study.classified(reader,comparison,batch,classes).argmax(2)
            endpoints=base[:,(0,2)]
            chosen=u.at(endpoints,idx)
            scores=chosen[:,None].expand(-1,detail.shape[1]).clone()
            scores[:,0]=u.at(endpoints,data["prior"])
            scores[:,-2:]=endpoints
            active=(data["applied"]|data["allow"]).any(1)
            if bool(active.any()):
                scores[active]=q.study.classified(reader,detail[active],batch,classes).argmax(2)
            target=teacher[a:a+len(y),None]
            chunks.append(tuple(z.cpu() for z in (base==target,idx,scores==target,use,missing)))
        panes.append(j.pack(chunks))
        print(TAG+"_HELD",side,index,view,len(rows),flush=True)
    return {k:report(v,side) for k,v in (("clean",panes[:1]),("suburban",panes[1:2]),
                                        ("urban",panes[2:]),("disturbed",panes[1:]))}


@torch.no_grad()
def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=p.s.parent_models(project,side)
    operators=frame[0]
    y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    t=weak.stages(*stack[:2],y)[2]
    a=statistics(t,y,operators[0])
    tmp=solve(moments(a))
    if not bool(proposals(t,t[:,2],operators[0],tmp).isfinite().all()):
        raise ValueError("No-query response failed")
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    bank,rows,_,_,_=weak.roles(project,side)
    groups=u.held_groups(project,side)
    batch=48 if side=="wisig" else 24
    weights=fit(project,side,bank,rows,stack,operators[0],batch)
    q.compact.save(out/"nested.pt",dict(side=side,parent=PARENT,n=len(rows),weights=weights,seed=SEED))
    print(TAG+"_FROZEN",side,weights.shape,flush=True)
    parent=f.load_parent(project,side)
    previous=r.load_actions(project,side)
    models=p.comparator(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    panels=[]
    for cohort,items in zip(("1963","1993"),groups,strict=True):
        for i,(bank,rows,origin) in enumerate(items):
            result=held(project,side,bank,rows,stack,gate,parent,frame,previous,models,weights,reader,control,batch,i)
            panels.append(dict(cohort=cohort,origin=origin,results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{i}.json",panels[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=1800,seed=SEED,primary=PRIMARY,
        shape=list(weights.shape),forms=FORMS,hold=[450]*len(panels),panels=panels,
        elapsed_seconds=time.perf_counter()-started,claim="Exposed source U only. Nested same-coordinate regressions on IQ pairs."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing nested response outputs")
    run(args.project,args.side,out)
