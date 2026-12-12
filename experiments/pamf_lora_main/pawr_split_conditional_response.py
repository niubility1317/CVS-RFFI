"""Packet-conditional frame updates after an explicit intervention by the other branch."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_signed_frames as s

u, f, q, j, weak, rms = s.u, s.f, s.q, s.j, s.weak, s.rms
SEED = 2026122053
TAG = "PAWR_CONDITIONAL_RESPONSE"
PARENT = "20261212-phase1-pawr-signed-frames-lora-wisig-s2026122033-r01"
COMMIT = "66dd57b4196164463411585f96ae365990c7b60b"
ACTIONS = ("endpoint","local","complex","parallel","sequential","radial","sequential_radial")
ROUTES = ("old","replicated","blend")
PRIMARY = ("blend","conditional")
FRAME_ONLY = (0,0,2,2,2,5,5)
WITH_LOCAL = (False,True,False,True,True,False,True)
DOSE = .003


def load_actions(project,side):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Wrong baseline code")
    t=torch.load(root/side/"signed.pt",map_location="cpu",weights_only=True)
    if (t["side"],t["seed"],t["fit"],t["parent"],tuple(t["arms"]))!=(side,s.SEED,960,s.PARENT,s.ARMS):
        raise ValueError("Mismatched decision models")
    return s.move(t["actions"],"cuda")


def recompute(t, key, branch, opposite, operators, scale):
    """Both regressors observe the same measurement; substitute only the current branch iterate."""
    m=t.clone()
    m[:,2+2*branch]+=opposite
    stage=f.update(m,key,*operators)
    base=stage[:,0]
    correction=stage[:,2]-base
    amplitude=(correction*base.conj()).real/(base.abs().square()+.04*rms(base).square()[:,None]).clamp_min(1e-9)
    fields=torch.stack((correction,base*amplitude),1)
    size=rms(fields)
    changes=fields*(DOSE*scale[:,None]/size.clamp_min(1e-8))[...,None]
    safe=(size.amin(1)>1e-8)&(((base+changes[:,1])*base.conj()).real.amin(1)>=0.)
    return changes,safe


def response_features(z,local,other,original,after,active):
    norm=rms(z).clamp_min(1e-7)
    features=[active.float(),rms(local)/norm,rms(other)/norm,rms(after-original)/norm]
    for a,b in ((z,local),(original,after),(other,original),(local,original),(other,after)):
        value=u.correlation(u.window(a),u.window(b))
        features.extend((value.real.mean(1),value.imag.mean(1),value.real.std(1),value.abs().mean(1)))
    return torch.stack(features,1)


@torch.no_grad()
def grid(y,stack,gate,parent,frame,baseline=None):
    route,previous,versions=parent
    operators,models,cut=frame
    raw,pair,_,_,_,take,t,h,amount,_,fixed=u.native_views(y,stack,gate)
    before=u.regression(route,fixed)
    prior=u.choose(pair,before)
    source=f.menu_for(t,operators)
    feats=f.evidence(t,source)
    shapes,ok=s.shapes(source)
    danger=f.estimate(models["disturbance"],feats[:,:2].mean(1)).mean(-1)
    eligible=danger>cut
    base=shapes[:,:2,:1]
    original=shapes[:,:2,[s.ARMS.index("complex_3_plus"),s.ARMS.index("radial_3_plus")]]-base
    slot=torch.arange(len(y),device=y.device)
    waves,profiles,deltas,applied,strengths,allowed=[],[],[],[],[],[]
    for branch,key in enumerate(u.BRANCHES):
        idx=torch.full_like(prior,branch)
        z=pair[:,branch]
        local,active,dose=f.local_controls(t,h,amount,take,pair,idx,previous,versions)
        joint=local[:,0]
        donor=local[:,2-branch]
        update,safe=recompute(t,key,branch,donor,operators,rms(z))
        permit=eligible&ok[:,branch]&safe
        # Exact equality off support also prevents different implementations from breaking ties.
        update=torch.where(active[:,None,None], update, original[:,branch])
        can=permit[:,None,None]
        direct,radial=(original[:,branch]*can).unbind(1)
        post,protected=(update*can).unbind(1)
        menu=torch.stack((z,z+joint,z+direct,z+joint+direct,z+joint+post,z+radial,z+joint+protected),1)
        expected=DOSE*rms(z)*permit
        actions=torch.stack((direct,radial,post,protected),1)
        if (rms(actions)-expected[:,None]).abs().amax()>5e-6:
            raise ValueError("Unmatched frame dose")
        profiles.append(torch.cat((feats[:,branch],response_features(z,joint,donor,direct,post,active)),1))
        waves.append(menu)
        deltas.append(local[:,1:3])
        strengths.append(dose)
        applied.append(active)
        allowed.append(permit)
    table=torch.stack(waves,1)
    feature=torch.stack(profiles,1)
    route_features=torch.cat((fixed,feature[:,0]-feature[:,1]),1)
    if not all(bool(v.isfinite().all()) for v in (table,feature,before,route_features)):
        raise ValueError("Invalid conditional response")
    old_amp=None
    if baseline is not None:
        ids,_=s.action_ids(feats,models,cut,baseline,ok)
        change=shapes.gather(2,ids[:,:,1:2,None].expand(-1,-1,1,y.shape[1])).squeeze(2)-pair
        z=u.at(pair,prior)
        projected=s.transport(change,pair,z[:,None])
        projected[slot,prior]=change[slot,prior]
        old_amp=table[slot,prior,1]+projected.mean(1)
    return dict(raw=raw,pair=pair,menu=table,features=feature,route_features=route_features,
                prior=prior,old_score=before,eligible=eligible,allow=torch.stack(allowed,1),
                applied=torch.stack(applied,1),local=torch.stack(deltas,1),dose=torch.stack(strengths,1),
                old_amp=old_amp,t=t,h=h)


@torch.no_grad()
def training(project,side,bank,rows,stack,gate,parent,frame,reader,batch):
    blocks=s.fit_groups(bank,rows)
    target=torch.full((len(rows),),-1,dtype=torch.long)
    clean=bank["clean"][rows[(blocks>=0).tolist()].tolist()]
    if len(clean)!=960:
        raise ValueError("Changed decision roles")
    target[blocks>=0]=torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
    cache=[]
    for draw,fn in enumerate((q.prior.prev.source_views,f.replicate)):
        for view,signals in enumerate(fn(project,side,bank,rows)):
            if view==0:
                continue
            for offset in range(0,len(rows),batch):
                sub=blocks[offset:offset+batch]
                valid=sub>=0
                if not bool(valid.any()):
                    continue
                y=signals[offset:offset+batch][valid].cuda()
                teacher=target[offset:offset+batch][valid].cuda()
                data=grid(y,stack,gate,parent,frame)
                logits=q.study.classified(reader,data["menu"].flatten(1,2),batch,q.dual.identity.CLASSES_PER_SIDE[side])
                hit,margin=weak.labels(logits,teacher)
                hit=hit.reshape(len(y),2,-1)
                merit=hit.float()+.10*torch.tanh(.5*margin.reshape_as(hit))
                cache.append(tuple(x.cpu() for x in (data["route_features"],data["features"],
                             data["old_score"],sub[valid],hit,merit,data["allow"],data["applied"])))
            print(TAG+"_TRAIN",side,draw,view,flush=True)
    return j.pack(cache)


def paired_ridge(x, y, reg, odd):
    """Penalize changes of predicted utility across independent draws of the same condition."""
    x,y=x.double(),y.double()
    if x.shape[0]!=2 or x.shape[1]!=y.shape[1]:
        raise ValueError("Pair axis lost")
    mu=torch.zeros_like(x[0,0]) if odd else x.mean((0,1))
    offset=torch.zeros_like(y[0,0]) if odd else y.mean((0,1))
    scale=(x-mu).square().mean((0,1)).sqrt().clamp_min(.0001)
    z=((x-mu)/scale).clamp(-3.,3.)
    if odd:
        z=torch.tanh(z)
    diff=z[0]-z[1]
    z=z.flatten(0,1)
    # Equal mass for observed values and cross-draw prediction stability.
    gram=(z.T@z+diff.T@diff)/len(z)
    lhs=gram+reg*torch.eye(gram.shape[0],dtype=gram.dtype,device=x.device)
    rhs=z.T@(y-offset).flatten(0,1)/len(z)
    beta=torch.linalg.solve(lhs,rhs)
    return tuple(v.float() for v in (mu,scale,beta,offset))


def estimate(models, x, odd):
    values=[]
    for mu,sd,beta,offset in models:
        z=((x-mu)/sd).clamp(-3.,3.)
        values.append((torch.tanh(z) if odd else z)@beta+offset)
    return torch.stack(values,-1)


def rewards(hit,merit):
    local=merit[...,1]
    ref=merit[...,0:1]
    harm=hit[...,0:1]&~hit
    value=merit-ref-.18*harm.float()
    regular=value.clone()
    # Learn the two marginal effects in the context of the actual other update.
    for c,base in ((3,2),(4,2),(6,5)):
        w=merit[...,c]
        regular[...,c]-=.28*((local-w).relu()+(merit[...,base]-w).relu())
    return regular


def fit(cache):
    x,z,old,groups,hit,value,allow,applied=cache
    if len(x)!=3840 or not torch.equal(groups,groups[:960].repeat(4)) or not torch.equal(
        torch.bincount(groups[:960]),torch.full((4,),240,dtype=torch.long)):
        raise ValueError("Source fitting roles or duplicate draws do not align")
    utility=rewards(hit,value)
    # Compare actual endpoints with the same local and residual options, never an expert ID.
    potential=(value[:,:,0]+value[:,:,1]+value[:,:,2]+value[:,:,4])/4.
    target=potential[:,0]-potential[:,1]
    route=[]
    choice=[]
    for fold in range(4):
        valid=groups[:1920]!=fold
        paired=lambda t:t.unflatten(0,(2,1920))[:,valid]
        route.append(paired_ridge(paired(x),paired(target),2.,True))
        choice.append(paired_ridge(paired(z).flatten(1,2),paired(utility).flatten(1,2),3.,False))
    if not all(bool(t.isfinite().all()) for bundle in (route,choice) for p in bundle for t in p):
        raise ValueError("Invalid paired model parameters")
    info=dict(counts=hit.unflatten(0,(2,1920)).sum(1).tolist(),
              eligible=allow.sum(0).tolist(),active=applied.sum(0).tolist(),
              old_disagreement=int((old[:1920].sign()!=old[1920:].sign()).sum()),
              endpoint_flips=int((hit[:1920,:,0]!=hit[1920:,:,0]).any(1).sum()))
    return {"route":route,"choice":choice},info


def decisions(data,models):
    a=data["old_score"]
    b=estimate(models["route"],data["route_features"],True).mean(-1)
    # Preserve the frozen comparator on low-disturbance packets.
    scores=torch.stack((a,b,.35*a+.65*b),1)
    scores=torch.where(data["eligible"][:,None],scores,a[:,None])
    ids=torch.stack([u.choose(data["pair"],v) for v in scores.unbind(1)],1)
    y=estimate(models["choice"],data["features"],False)
    adjusted=y.mean(-1)-.65*y.std(-1)
    # Zero and local-only remain available independent of the frame guard.
    adjusted[:,:,2:]=adjusted[:,:,2:].masked_fill(~data["allow"][:,:,None],-torch.inf)
    best=adjusted.argmax(2)
    action=torch.where(data["eligible"][:,None],best,torch.ones_like(best))
    return ids,action


def gather(table,idx,action):
    batch=torch.arange(len(table),device=table.device)
    return table[batch,idx,action]


def withdrawals(data,choice,action,versions):
    """Drop each local path and recompute the surviving frame correction without its donor."""
    table=data["menu"]
    batch=torch.arange(len(choice),device=choice.device)
    z=u.at(data["pair"],choice)
    main=gather(table,choice,action)
    local=torch.tensor(WITH_LOCAL,device=z.device)[action]
    frame=torch.tensor(FRAME_ONLY,device=z.device)[action]
    untreated=gather(table,choice,frame)
    pieces=u.at(data["local"],choice)*local[:,None,None]
    actual=pieces.clone()
    actual[batch,choice]+=untreated-z
    target=rms(u.window(main-z))
    controls=u.window(actual)
    size=rms(controls)
    absent=((size<1e-8)&(target[:,None]>1e-7)).flatten(1).any(1)
    normed=controls*(target[:,None]/size.clamp_min(1e-8))[...,None]
    if ((rms(normed)-target[:,None]).abs().masked_fill(absent[:,None,None],0.)>5e-6).any():
        raise ValueError("Unequal counterfactual RMS")
    # Retain the selected action family and dose but change the anchor and the prior
    # coordinates. The joint schedule is held fixed, not learned again for each removal.
    solo=torch.stack([j.standalone(versions[j.PRIMARY],k,data["t"],data["h"],data["pair"]) for k in range(2)],1)
    level=u.at(data["dose"],choice)*local[:,None]
    base=table[batch,:,frame]
    whole=base+(solo*level[:,None,:,None]).flatten(-2)
    return torch.cat((z[:,None]+actual,z[:,None]+normed.flatten(-2),whole),1),absent


def aggregate(panes,side):
    scores,hits,ids,actions,applied,allowed,judged,excluded=(torch.stack(x) for x in zip(*panes,strict=True))
    d,g,pawr,amp=scores.unbind(2)
    native=d if side=="wisig" else g
    def at2(choice,idx):
        values=hits.gather(2,choice[:,:,None,None].expand(-1,-1,1,len(ACTIONS))).squeeze(2)
        if isinstance(idx,int):
            return values[:,:,idx]
        return values.gather(2,idx[:,:,None]).squeeze(2)
    old=ids[:,:,0]
    frozen=at2(old,1)
    cmp=u.repeat.paired_counts
    def row(z):
        return dict(count=int(z.sum()),native=cmp(z,native),pawr=cmp(z,pawr),frozen=cmp(z,frozen),amp=cmp(z,amp))
    endpoint=hits[:,:,:,0]
    upper=hits.flatten(2).any(2)
    report=dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),frozen=int(frozen.sum()),
                amp=int(amp.sum()),reference=int(at2(old,0).sum()),usage=torch.bincount(old.flatten(),minlength=2).tolist(),
                prior_writes=int(applied.gather(2,old[:,:,None]).sum()),
                union=int(endpoint.any(2).sum()),ceiling=int(upper.sum()),routes={},standalone={},drop={})
    for k,key in enumerate(u.BRANCHES):
        base=endpoint[:,:,k]
        chosen=hits[:,:,k].gather(2,actions[:,:,k,None]).squeeze(2)
        slate=dict(zip(ACTIONS,hits[:,:,k].unbind(2),strict=True))
        slate["conditional"]=chosen
        report["standalone"][key]=dict(allowed=int(allowed[:,:,k].sum()),active=int(applied[:,:,k].sum()),
            counts=torch.bincount(actions[:,:,k].flatten(),minlength=len(ACTIONS)).tolist(),
            variants={m:dict(**row(v),change=cmp(v,base)) for m,v in slate.items()})
    for k,key in enumerate(ROUTES):
        sel=ids[:,:,k]
        act=actions.gather(2,sel[:,:,None]).squeeze(2)
        using=applied.gather(2,sel[:,:,None]).squeeze(2)
        ok=allowed.gather(2,sel[:,:,None]).squeeze(2)
        takes=torch.tensor(WITH_LOCAL)[act]&using
        frame=torch.tensor(FRAME_ONLY)[act]
        updated=(frame!=0)&ok
        variants={m:row(at2(sel,i)) for i,m in enumerate(ACTIONS)}
        chosen=at2(sel,act)
        variants["conditional"]=row(chosen)
        time=at2(sel,1)
        raw=at2(sel,0)
        alone=at2(sel,frame)
        prior_only=torch.where(takes,time,raw)
        sequential=at2(sel,4)
        parallel=at2(sel,3)
        small=at2(sel,2)
        report["routes"][key]=dict(counts=torch.bincount(sel.flatten(),minlength=2).tolist(),
            actions=torch.bincount(act.flatten(),minlength=len(ACTIONS)).tolist(),
            switches=int((sel!=old).sum()),switch_effect=cmp(raw,at2(old,0)),
            frame_updates=int(updated.sum()),local_updates=int(takes.sum()),joint_updates=int((updated&takes).sum()),
            active=int((takes|updated).sum()),variants=variants,
            after_frame=cmp(chosen,alone),after_local=cmp(chosen,prior_only),vs_endpoint=cmp(chosen,raw),
            reestimate=cmp(sequential,parallel),full_local=cmp(sequential,small),full_frame=cmp(sequential,time),
            interaction=int(sequential.sum()-time.sum()-small.sum()+raw.sum()),
            prior_interaction=int(parallel.sum()-time.sum()-small.sum()+raw.sum()),
            ceiling=int(hits.gather(2,sel[:,:,None,None].expand(-1,-1,1,len(ACTIONS))).flatten(2).any(2).sum()))
    choice=ids[:,:,-1]
    act=actions.gather(2,choice[:,:,None]).squeeze(2)
    for i,k in enumerate(("conditional","sequential")):
        main=at2(choice,act if not i else 4)
        dp,gp,dm,gm,ds,gs=judged[:,:,i].unbind(2)
        missing=excluded[:,:,i]
        scoped=lambda other:torch.where(missing,main,other)
        report["drop"][k]=dict(natural=[cmp(main,gp),cmp(main,dp)],
            matched=[cmp(main,scoped(gm)),cmp(main,scoped(dm))],
            whole=[cmp(main,gs),cmp(main,ds)],unmatched=int(missing.sum()),
            exclusive=int((main&~dm&~gm&~at2(choice,0)&~missing).sum()))
    return report


@torch.no_grad()
def evaluate(project,side,bank,rows,stack,gate,parent,frame,actions,models,reader,control,batch,index,out,cohort):
    clean=bank["clean"][rows.tolist()]
    target=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panes=[]
    features=[]
    for view,signals in enumerate(u.repeat.fresh_views(project,side,bank,rows,index)):
        parts=[]
        observed=[]
        for start in range(0,len(rows),batch):
            y=signals[start:start+batch].cuda()
            data=grid(y,stack,gate,parent,frame,actions)
            ids,act=decisions(data,models)
            idx=ids[:,-1]
            selected=u.at(act,idx)
            interventions,miss=zip(*(withdrawals(data,idx,a,parent[2]) for a in (selected,torch.full_like(selected,4))),strict=True)
            present=torch.stack(interventions,1)
            absent=torch.stack(miss,1)
            baseline=q.compact.forward(*control,y)
            controls=torch.cat((data["raw"],baseline[:,None],data["old_amp"][:,None]),1)
            score=q.study.classified(reader,controls,batch,classes).argmax(2)
            # Every stored endpoint comparison is measured with the same frozen default head.
            # Inactive options are exact copies of their corresponding initial endpoint.
            rawpair=torch.stack((score[:,0],q.study.classified(reader,data["pair"][:,1:],batch,classes).argmax(2)[:,0]),1)
            observed_menu=rawpair[:,:,None].expand(-1,-1,len(ACTIONS)).clone()
            needed=data["applied"]|data["allow"]
            if bool(needed.any()):
                observed_menu[needed]=q.study.classified(reader,data["menu"][needed],batch,classes).argmax(2)
            ref=u.at(rawpair,idx)
            predictions=ref[:,None,None].expand(-1,2,6).clone()
            predictions[:,:,-2:]=rawpair[:,None]
            use=needed.any(1)
            if bool(use.any()):
                predictions[use]=q.study.classified(reader,present[use].flatten(1,2),batch,classes).argmax(2).reshape(-1,2,6)
            truth=target[start:start+len(y)]
            parts.append(tuple(x.cpu() for x in (score==truth[:,None],observed_menu==truth[:,None,None],ids,act,
                                                   data["applied"],data["allow"],predictions==truth[:,None,None],absent)))
            observed.append(tuple(data[k].cpu() for k in ("route_features","features","old_score","eligible")))
        panes.append(j.pack(parts))
        features.append(j.pack(observed))
        print(TAG+"_HELD",side,index,view,len(rows),flush=True)
    # Keep IQ-only inputs and scored tables separate for reproducible out-of-sample policy audits.
    q.compact.save(out/f"{cohort}-{index}-inputs.pt",dict(side=side,views=features,flags=[p[4:6] for p in panes]))
    q.compact.save(out/f"{cohort}-{index}-scores.pt",dict(side=side,views=[p[:2] for p in panes]))
    return {k:aggregate(v,side) for k,v in (("clean",panes[:1]),("suburban",panes[1:2]),
                                          ("urban",panes[2:]),("disturbed",panes[1:]))}


@torch.no_grad()
def run(project,side,out):
    start=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=s.parent_models(project,side)
    parent=f.load_parent(project,side)
    baseline=load_actions(project,side)
    probe=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    data=grid(probe,stack,gate,parent,frame,baseline)
    withdrawals(data,data["prior"],torch.arange(2,6,device="cuda"),parent[2])
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    _,_,bank,rows,_=weak.roles(project,side)
    panels=u.held_groups(project,side)
    reader=q.dual.identity.reader(project,side)
    batch=48 if side=="wisig" else 24
    cache=training(project,side,bank,rows,stack,gate,parent,frame,reader,batch)
    models,info=fit(cache)
    q.compact.save(out/"fit.pt",dict(side=side,seed=SEED,values=cache))
    q.compact.save(out/"conditional.pt",dict(side=side,seed=SEED,parent=PARENT,models=models,actions=ACTIONS))
    del cache
    print(TAG+"_FROZEN",side,info,flush=True)
    trained=f.move_gate(models,"cuda")
    control=q.compact.teacher(project,side)
    results=[]
    for cohort,groups in zip(("1963","1993"),panels,strict=True):
        for index,(h,held,origin) in enumerate(groups):
            trial=evaluate(project,side,h,held,stack,gate,parent,frame,baseline,trained,reader,control,batch,index,out,cohort)
            results.append(dict(origin=origin,cohort=cohort,results=trial))
            q.dual.bench.write_json(out/f"{cohort}-group-{index}.json",results[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,seed=SEED,parent=PARENT,primary=PRIMARY,
        actions=ACTIONS,routes=ROUTES,gate_fit=960,training=info,hold=[450]*len(results),panels=results,
        elapsed_seconds=time.perf_counter()-start,claim="Same-domain U replay, masked teachers after operator freeze."))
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
        raise FileExistsError("Existing conditional outputs")
    run(args.project,args.side,out)
