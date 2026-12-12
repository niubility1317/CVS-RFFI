"""Learn the signed angular action and the dose against measured same-side marginal gains."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_tangent_residual as z

a,old,t,r,u,f,q,weak=z.a,z.old,z.t,z.r,z.u,z.f,z.q,z.weak
window,rms=z.window,z.rms
SEED=2026122143
TAG="PAWR_DIRECTIONAL_DOSE"
PARENT="20261212-phase1-pawr-tangent-residual-lora-wisig-s2026122123-r01"
COMMIT="97671ea80a9c537a127c57df3cd0fe5b3c51b969"
SHAPES=("base","own","other","other_neg","both","both_neg")
DOSES=(1.,2.,4.)
POLICIES=("dose","free","fixed","joint","cautious")
PRIMARY="joint"
ANGLE=5.


def frozen(project,side):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Unexpected tangent operator lineage")
    saved=torch.load(root/side/"updates.pt",map_location="cpu",weights_only=True)
    if (saved["side"],saved["parent"],saved["train"],saved["steps"],saved["seed"])!=(side,z.PARENT,1800,z.STEPS,z.SEED):
        raise ValueError("Wrong tangent fit source or budget")
    models={}
    for mode in z.MODES:
        models[mode]=[]
        for state in saved["models"][mode]:
            head=z.Update(saved["width"],mode)
            head.load_state_dict(state,strict=True)
            models[mode].append(head.cuda().eval().requires_grad_(False))
        if len(models[mode])!=2:
            raise ValueError("Missing branch residual head")
    return models


def table(ref,axis,own,peer):
    none=torch.zeros_like(own)
    actions=[axis]
    for x,y in ((own,none),(none,peer),(none,-peer),(own,peer),(own,-peer)):
        actions.append(z.rotate(axis,x,y,ANGLE)[0])
    directions=torch.stack(actions,1)
    waves=ref[:,None,None]+directions.flatten(-2)[:,None]*ref.real.new_tensor(DOSES)[None,:,None,None]
    return waves.flatten(1,2)


def features(data,idx,ref,axis,first,other):
    level=rms(axis)
    stats=[]
    for field in (first,other,first+other,first-other):
        length=rms(field)
        stats.extend([length.mean(1),length.std(1),length.amax(1)])
    for x,y in ((first,other),(window(ref),first),(window(ref),other),(axis,window(ref))):
        corr=u.correlation(x,y)
        stats.extend([corr.real.mean(1),corr.real.std(1),corr.imag.mean(1),corr.abs().mean(1)])
    stats.append(level.std(1)/level.mean(1).clamp_min(1e-8))
    own=u.at(data["features"],idx)
    peer=u.at(data["features"],1-idx)
    # Use only permutation-invariant and reference-relative IQ evidence.
    return torch.cat((own,peer,torch.stack(stats,1)),1)


@torch.no_grad()
def propose(data,idx,frame,weights,heads):
    z0=u.at(data["pair"],idx)
    axis=window(u.at(data["menu"][:,:,2],idx)-z0)
    fields=z.fields(data["t"],z0,axis.flatten(1),frame,weights,heads)[0][:,:,1]
    first,other=u.at(fields,idx),u.at(fields,1-idx)
    actions=table(z0,axis,first,other)
    feat=features(data,idx,z0,axis,first,other)
    if not bool(actions.isfinite().all() and feat.isfinite().all()):
        raise ValueError("Nonfinite directional evidence")
    return actions,feat,axis,first,other


@torch.no_grad()
def training(project,side,bank,rows,stack,gate,parent,frame,weights,models,reader,batch,risk,heads):
    groups=old.p.s.fit_groups(bank,rows)
    clean=bank["clean"][rows[(groups>=0).tolist()].tolist()]
    if len(clean)!=960:
        raise ValueError("Unexpected gate fit count")
    truth=torch.full_like(groups,-1)
    truth[groups>=0]=torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
    cache=[]
    for draw,fn in enumerate((q.prior.prev.source_views,f.replicate)):
        for view,signals in enumerate(fn(project,side,bank,rows)):
            if not view:
                continue
            for start in range(0,len(rows),batch):
                section=groups[start:start+batch]
                fit=section>=0
                if not bool(fit.any()):
                    continue
                target=truth[start:start+batch][fit].cuda()
                y=signals[start:start+batch][fit].cuda()
                data=r.grid(y,stack,gate,parent,frame)
                idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
                actions,feat,*_=propose(data,idx,frame,weights,heads)
                logits=q.study.classified(reader,actions,batch,q.dual.identity.CLASSES_PER_SIDE[side])
                hits,margin=weak.labels(logits,target)
                merit=hits.float()+.15*torch.tanh(.5*margin)
                cache.append(tuple(v.cpu() for v in (feat,hits,merit,section[fit],u.at(data["allow"],idx))))
            print(TAG+"_FIT_IQ",side,draw,view,flush=True)
    return t.n.j.pack(cache)


def fit(values):
    x,hit,value,group,enabled=values
    if len(x)!=3840 or value.shape!=(3840,18) or not torch.equal(group,group[:960].repeat(4)) or not torch.equal(
        torch.bincount(group[:960]),torch.full((4,),240,dtype=torch.long)):
        raise ValueError("Wrong group assignment for paired fitting")
    utility=value-value[:,:1]-.18*(hit[:,:1]&~hit).float()
    target=utility*enabled[:,None]
    members=[]
    for fold in range(4):
        valid=group[:1920]!=fold
        two=lambda w:w.unflatten(0,(2,1920))[:,valid]
        members.append(r.paired_ridge(two(x),two(target),8.,False))
    return members,dict(enabled=int(enabled.sum()),counts=hit.sum(0).tolist(),
        delta=(hit.sum(0)-hit.sum(0)[0]).tolist(),expected=target.mean(0).tolist())


def select(x,members):
    full=r.estimate(members,x,False)
    center=torch.stack([m[3] for m in members],1)[None]
    values=.55*center+.45*full
    utility=values.unflatten(1,(3,6))
    def score(v):
        return v.mean(-1)-.5*v.std(-1)
    quality=score(utility)
    dose=quality[:,:,0].argmax(1)*6
    free=quality.flatten(1).argmax(1)
    # Marginal utilities are differences of actual predictions from identical-dose interventions.
    joint=utility[:,:,4:6]
    own=score(joint-utility[:,:,2:4])
    donor=score(joint-utility[:,:,1:2])
    total=score(joint)+.6*torch.minimum(own,donor)
    def both(v):
        action=v.flatten(1).argmax(1)
        return (action//2)*6+4+action%2
    choice=both(total)
    fixed=both(score(center.unflatten(1,(3,6))[:,:,4:6]).expand(len(x),-1,-1))
    # The cautious readout admits a joint action only when both estimated increments are positive.
    allowed=(own>0.)&(donor>0.)&(score(joint)>0.)
    cautious=torch.where(allowed.flatten(1).any(1),both(total.masked_fill(~allowed,-torch.inf)),dose)
    if not bool(total.isfinite().all()):
        raise ValueError("Invalid response score")
    return torch.stack((dose,free,fixed,choice,cautious),1)


@torch.no_grad()
def withdraw(data,idx,settings,frame,weights,heads,axis,first,other):
    ref=u.at(data["pair"],idx)
    strength=ref.real.new_tensor(DOSES)[settings//6]
    sign=torch.where(settings%6==4,1.,-1.)
    _,x,y=z.rotate(axis,first,other*sign[:,None,None],ANGLE)
    shape=strength[:,None,None]
    actual=torch.stack((x,y),1)*shape[:,None]
    d=torch.where(idx[:,None,None]==0,actual[:,0],actual[:,1])
    g=torch.where(idx[:,None,None]==1,actual[:,0],actual[:,1])
    goal=(d+g).flatten(1)
    dm,md=t.n.matched(d.flatten(1),goal)
    gm,mg=t.n.matched(g.flatten(1),goal)
    removed=torch.stack((ref+d.flatten(1),ref+g.flatten(1),ref+dm,ref+gm),1)
    solo=[]
    starts=data["menu"][:,:,2]
    for b in (0,1):
        anchor=data["pair"][:,b]
        step=starts[:,b]-anchor
        own=z.fields(data["t"],anchor,step,frame,weights,heads)[0][:,b,1]
        delta=z.rotate(window(step),own,torch.zeros_like(own),ANGLE)[0].flatten(1)
        solo.append(anchor+delta*strength[:,None])
    return torch.cat((removed,torch.stack(solo,1)),1),md|mg,ref+goal


def report(panes,side):
    ctl,idx,hits,picks,enabled,use,extra,missing=(torch.stack(x) for x in zip(*panes,strict=True))
    d,g,pawr,previous,old_main=ctl.unbind(2)
    native=d if side=="wisig" else g
    guard=hits[:,:,0]
    cmp=a.compare
    def take(p):
        return hits.gather(2,p[...,None]).squeeze(-1)
    def row(v):
        return dict(count=int(v.sum()),native=cmp(v,native),pawr=cmp(v,pawr),
                    guard=cmp(v,guard),previous=cmp(v,previous),tangent=cmp(v,old_main))
    settings=picks[:,:,POLICIES.index(PRIMARY)]
    main=take(settings)
    base=settings//6*6
    own=take(base+1)
    peer=take(settings-2)
    d0,g0,dm,gm,sd,sg=extra.unbind(2)
    options={}
    for key,index in zip(POLICIES,picks.unbind(2),strict=True):
        out=take(index)
        options[key]=dict(**row(out),counts=torch.bincount(index[use],minlength=18).tolist(),
                          over_dose=cmp(out,take(index//6*6)),both=int(((index%6>=4)&use).sum()))
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
        previous=int(previous.sum()),tangent=int(old_main.sum()),guard=int(guard.sum()),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),low=int((~enabled).sum()),
        unmatched=int(missing.sum()),fixed=[row(q) for q in hits.unbind(2)],variants=options,
        natural=[cmp(main,g0),cmp(main,d0)],matched=[cmp(main,torch.where(missing,main,q)) for q in (gm,dm)],
        whole=[cmp(main,sg),cmp(main,sd)],solo=[row(sd),row(sg)],
        supplemental=[cmp(main,torch.where(idx!=b,own,main)) for b in (0,1)],
        learned=[cmp(main,torch.where(idx==b,peer,own)) for b in (0,1)],
        only_self=cmp(main,own),only_other=cmp(main,peer),exclusive=int((main&~own&~peer&~take(base)).sum()),
        oracle=int(hits.any(2).sum()),new=int((hits.any(2)&~native&~pawr).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads,members,out):
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panels=[]
    inputs=[]
    for view,signals in enumerate(a.draw_views(project,side,bank,rows,index)):
        if view==0:
            reference=torch.cat([reader(x.cuda()).argmax(1) for x in signals.split(batch)])
        chunks=[]
        cache=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            data=r.grid(y,stack,gate,parent,frame)
            idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
            _,before,use,_,_=old.waveform(data,idx,frame,weights)
            actions,feat,axis,first,other=propose(data,idx,frame,weights,heads)
            chosen=select(feat,members)
            setting=chosen[:,POLICIES.index(PRIMARY)]
            removed,missing,check=withdraw(data,idx,setting,frame,weights,heads,axis,first,other)
            torch.testing.assert_close(u.at(actions,setting),check,rtol=2e-5,atol=6e-6)
            ref=u.at(data["pair"],idx)
            previous=ref+z.rotate(axis,first,other,2.)[0].flatten(1)
            table_waves=torch.cat((before[:,2:3],previous[:,None],actions,removed),1)
            baseline=q.compact.forward(*control,y)
            static=q.study.classified(reader,torch.cat((data["raw"],baseline[:,None]),1),batch,classes).argmax(2)
            enabled=data["eligible"]
            result=torch.empty(table_waves.shape[:2],device=y.device,dtype=static.dtype)
            if bool((~enabled).any()):
                result[~enabled]=reader(y[~enabled]).argmax(1)[:,None]
            if bool(enabled.any()):
                result[enabled]=q.study.classified(reader,table_waves[enabled],batch,classes).argmax(2)
            target=reference[i:i+len(y),None]
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:2]),1)==target,idx,
                result[:,2:20]==target,chosen,enabled,use,result[:,20:]==target,missing)))
            cache.append(feat.cpu())
        panels.append(t.n.j.pack(chunks))
        inputs.append(torch.cat(cache,0))
        print(TAG+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*a.REPEATS:
        raise ValueError("Incomplete draw schedule")
    q.compact.save(out/f"features-{index}.pt",dict(side=side,features=inputs,flags=[v[4:6] for v in panels]))
    q.compact.save(out/f"agreement-{index}.pt",dict(side=side,views=[p[:3] for p in panels]))
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(a.REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {name:report(parts,side) for name,parts in cuts.items()}


@torch.no_grad()
def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=old.p.s.parent_models(project,side)
    weights=t.locked(project,side)
    risk=z.frozen_risk(project,side)
    parent=f.load_parent(project,side)
    models=old.p.comparator(project,side)
    heads=frozen(project,side)
    y=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    data=r.grid(y,stack,gate,parent,frame)
    idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
    actions,_,axis,first,other=propose(data,idx,frame,weights,heads)
    slots=torch.tensor([4,11,16],device="cuda")
    check=withdraw(data,idx,slots,frame,weights,heads,axis,first,other)[2]
    torch.testing.assert_close(check,u.at(actions,slots),atol=6e-6,rtol=2e-5)
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    _,_,bank,rows,_=weak.roles(project,side)
    reader=q.dual.identity.reader(project,side)
    batch=48 if side=="wisig" else 24
    fit_cache=training(project,side,bank,rows,stack,gate,parent,frame,weights,models,reader,batch,risk,heads)
    members,details=fit(fit_cache)
    q.compact.save(out/"calculation.pt",dict(parent=PARENT,seed=SEED,side=side,values=fit_cache))
    q.compact.save(out/"decision.pt",dict(parent=PARENT,seed=SEED,side=side,fit=960,models=members))
    del fit_cache
    members=f.move_gate(dict(gate=members),"cuda")["gate"]
    frozen_time=time.perf_counter()-started
    print(TAG+"_FROZEN",side,frozen_time,details['delta'],flush=True)
    groups=a.panels(project,side)
    control=q.compact.teacher(project,side)
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads,members,out)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,gate_fit=960,seed=SEED,
        training=details,primary=PRIMARY,hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,
        train_seconds=frozen_time,elapsed_seconds=time.perf_counter()-started,
        claim="Exposed 2103 U panel. Frozen 2123 forecasts. Own-domain classifier-guided decision on disjoint U."))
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
        raise FileExistsError("Existing signed dose response outputs")
    run(args.project,args.side,out)
