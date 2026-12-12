"""Learn four window doses from IQ only: independent, coupled and out-of-fold conditional responses."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_coupled_operators as h

pc,rr,c,z,old,a,t,u,r,f,q,weak,s=h.pc,h.rr,h.c,h.z,h.old,h.a,h.t,h.u,h.r,h.f,h.q,h.weak,h.s
window,rms,dot,norm=c.window,c.rms,c.dot,c.norm
SEED=2026122223
TAG="PAWR_DOSE_EQUATIONS"
PARENT=c.PARENT
STEPS=1500
RADIUS=4.
MODES=("independent","joint","conditional")
PRIMARY="joint"
ARMS=("base","time","band","phase")
ACTIONS=("full","natural_d","natural_g","matched_d","matched_g","refit_d","refit_g",
         "endpoint_d","endpoint_g","no_base","no_phase","equal_old","weak","strong","fixed_base",
         "no_base_and_gain","no_base_and_time","base_alone","base_phase")


def magnitude(x):
    return x.abs().square().mean(-1).sqrt()


def pack_basis(states,ref,axis,frame,weights,heads):
    fields=h.offers(states,ref,axis,frame,weights,*heads)
    width=magnitude(axis)
    prior=axis/width.clamp_min(1e-8)[...,None]
    b=torch.cat((prior[:,:,None],fields[:,:3].transpose(1,2)),2)
    b=b*(width>1e-8)[:,:,None,None]
    return b,width,fields


class TimeBand:
    tag=TAG
    control="fixed2203"
    centered_control=True
    parents=dict(cross=pc.CROSS_RUN,tangent=rr.PARENT,phase=rr.PHASE)
    features=staticmethod(pack_basis)

    @staticmethod
    def load(project,side):
        return rr.dd.frozen(project,side),rr.load_phase(project,side),pc.load_fields(project,side)

    @staticmethod
    def original(axis,fields,idx):
        return h.contribution(axis,fields,idx)[0]["phase"]


def evidence(states,ref,atoms,width):
    # Each fit sees the received signal, this anchor, and only the corresponding stages.
    x=window(ref)
    scale=rms(x).clamp_min(.10*rms(ref)[:,None]).clamp_min(1e-7)
    x=x/scale[...,None]
    received=window(states[:,0])/scale[...,None]
    level=rms(ref)[:,None].clamp_min(1e-7)
    common=torch.cat((s.relative(received,x),s.relative(x,x),s.relative(received,received),
        torch.stack(((scale/level).log(),width/scale,x.abs().amax(-1),rms(z.derivative(x))),-1)),2)
    features=[]
    for i in range(4):
        d=atoms[:,:,i]
        unit=norm(d)
        if i in (1,2):
            mid,end=[window(states[:,j])/scale[...,None] for j in (2*i-1,2*i)]
        else:
            mid,end=received,x
        v=torch.stack((x,received-x,end-mid,end-x,z.derivative(x),atoms[:,:,0]),2)
        corr=u.correlation(d[:,:,None],v)
        desc=torch.cat((common,s.relative(mid,x),s.relative(end,x),s.relative(mid,end),
            rms(v).clamp_min(1e-7).log(),corr.real,corr.imag,
            torch.stack((rms(d),unit.abs().amax(-1),dot(unit,1j*x),rms(z.radial(unit,x))),2)),2)
        features.append(desc)
    return torch.stack(features,2)


def moments(atoms):
    return (atoms@atoms.mH).real/atoms.shape[-1]


def labels(clean,ref,axis,atoms,width):
    error=window(s.global_pair(clean,ref)-ref)-axis
    scale=(magnitude(error).square()+(.015*rms(ref)[:,None]).square()).sqrt().clamp_min(1e-7)
    y=dot(atoms,error[:,:,None])/scale[...,None]
    energy=(width/(.003*rms(ref)[:,None]).clamp_min(1e-8)).square().clamp_max(5.)
    return y,energy


@torch.no_grad()
def cache(project,side,bank,rows,stack,frame,weights,heads,batch,profile=TimeBand):
    clean=bank["clean"][rows.tolist()]
    if len(clean)!=1800:
        raise ValueError("Expected only the own-domain 1800 waveform records")
    views=q.prior.prev.source_views(project,side,bank,rows)
    repeats=f.replicate(project,side,bank,rows)
    blocks=[]
    for scene,(y,alt) in enumerate(zip(views,repeats,strict=True)):
        if scene==0:
            torch.testing.assert_close(y,clean)
            torch.testing.assert_close(alt,clean)
        elif torch.equal(y,alt):
            raise ValueError("Duplicate channel views")
        for rep,signal in enumerate((y,alt) if scene else (y,)):
            for j in range(0,len(clean),batch):
                states=weak.stages(*stack[:2],signal[j:j+batch].cuda())[2]
                targets=clean[j:j+batch].cuda()
                starts=z.p_shapes(states,frame)[0][:,:,1]
                anchors=[]
                for role in range(2):
                    ref=states[:,2+2*role]
                    axis=window(starts[:,role]-ref)
                    atoms,width,_=profile.features(states,ref,axis,frame,weights,heads)
                    feats=evidence(states,ref,atoms,width)
                    lab,wt=labels(targets,ref,axis,atoms,width)
                    anchors.append((feats,moments(atoms),lab,wt))
                blocks.append(tuple(torch.stack(col,1).cpu() for col in zip(*anchors,strict=True)))
            print(profile.tag+"_PAIRS",side,scene,rep,len(clean),flush=True)
    items=t.n.j.pack(blocks)
    if any(v.shape[:2]!=(9000,2) or not bool(v.isfinite().all()) for v in items):
        raise ValueError("Nonfinite or incomplete waveform evidence")
    return items


def limit_delta(delta):
    # The base may retreat to zero, but never reverse. Other fields can have either sign.
    return torch.cat((delta[...,:1].clamp(-1.,1.),delta[...,1:].clamp(-2.,2.)),-1)


def diagonal(mean,sd,gram,boost=RADIUS):
    return limit_delta(boost*mean/(gram.diagonal(dim1=-2,dim2=-1)+.15+3*sd))


def coupling(gram,delta):
    return ((gram-torch.diag_embed(gram.diagonal(dim1=-2,dim2=-1)))@delta[...,None])[...,0]/RADIUS


def conditional_features(features,offset):
    return torch.cat((features,offset[...,None]),-1)


def train_heads(bank,device="cuda",steps=STEPS,tag=TAG):
    x,gram,y,w=[v.detach().to(device) for v in bank]
    n=len(x)//5
    folds=c.fold_indices(n)
    members=[]
    history={}
    unseen=torch.full_like(y,float("nan"))
    scale=torch.full_like(y,float("nan"))
    for b,label in enumerate(ARMS):
        models=[]
        for fold,ids in enumerate(folds):
            member,log=c.train_one(x[...,b,:],y[...,b:b+1],w,ids,SEED+2*b+fold,steps,tag=tag)
            history[f"{label}_{fold}"]=log
            models.append(member)
            idx=(folds[1-fold][None]+torch.arange(5)[:,None]*n).reshape(-1).to(device)
            for packet in idx.split(128):
                mean,sd=member(x[packet,:,:,b].flatten(0,1))
                unseen[packet,:,:,b]=mean.squeeze(-1).unflatten(0,(-1,2))
                scale[packet,:,:,b]=sd.squeeze(-1).unflatten(0,(-1,2))
        members.append(models)
    if not torch.isfinite(unseen).all() or not torch.isfinite(scale).all():
        raise ValueError("Every initial estimate must come from the other packet fold")
    offset=coupling(gram,diagonal(unseen,scale,gram))
    for b,label in enumerate(ARMS):
        predictors=conditional_features(x[...,b,:],offset[...,b])
        target=(y-offset)[...,b:b+1]
        m,log=c.train_one(predictors,target,w,torch.arange(n),SEED+10+b,steps,tag=tag)
        members[b].append(m)
        history[f"{label}_conditional"]=log
    return members,history


def estimate(x,models):
    paired=[]
    for b,arm in enumerate(models):
        preds=[m(x[:,:,b]) for m in arm[:2]]
        paired.append([.5*(left+right) for left,right in zip(*preds,strict=True)])
    return tuple(torch.cat(mean,2) for mean in zip(*paired,strict=True))


def solve(mean,sd,gram):
    system=gram+torch.diag_embed(.15+3*sd)
    return limit_delta(torch.linalg.solve(system,RADIUS*mean[...,None])[...,0])


def doses(x,gram,models,est,drop=None):
    mu,sd=est
    active=torch.ones_like(mu)
    if drop is not None:
        active[...,drop]=0.
    # Remove the column before the joint solve, so no held-out path enters the remaining coefficients.
    mat=gram*active[...,None]*active.unsqueeze(-2)
    independent=diagonal(mu*active,sd,mat)
    joint=solve(mu*active,sd,mat)
    offset=coupling(mat,independent)
    prior=[arm[2](conditional_features(x[:,:,b],offset[...,b])) for b,arm in enumerate(models)]
    m,v=[torch.cat(label,-1) for label in zip(*prior,strict=True)]
    residual=diagonal(m*active,v,mat)
    delta=torch.stack((independent,joint,residual),1)
    confidence=torch.stack((mu.abs()/(sd+.015),mu.abs()/(sd+.015),m.abs()/(v+.015)),1)
    evidence=(confidence*active[:,None]).sum(-1)/active.sum(-1)[:,None].clamp_min(1.)
    budget=1.+torch.tanh(.8*evidence)
    return torch.cat((1.+delta[...,:1],delta[...,1:]),-1),budget


def render(atoms,width,dose,budget):
    # No mandatory redistribution. Only reduce a window's step if it exceeds its own predicted ceiling.
    components=atoms[:,None]*dose[...,None]*width[:,None,:,None,None]
    length=magnitude(components.sum(-2))
    bound=budget*width[:,None]
    scale=torch.where(length>bound,bound/length.clamp_min(1e-9),torch.ones_like(length))
    return components*scale[...,None,None],scale


def recover(states,ref,axis,frame,weights,heads,nets,profile=TimeBand):
    atoms,width,fields=profile.features(states,ref,axis,frame,weights,heads)
    x=evidence(states,ref,atoms,width)
    gram=moments(atoms)
    estimates=estimate(x,nets)
    coef,limit=doses(x,gram,nets,estimates)
    parts,cut=render(atoms,width,coef,limit)
    refits=[]
    for removed in (1,2):
        k,b=doses(x,gram,nets,estimates,removed)
        refits.append(render(atoms,width,k,b)[0].sum(-2))
    fixed=torch.cat((torch.ones_like(coef[...,:1]),coef[...,1:]),-1)
    lock=render(atoms,width,fixed,limit)[0].sum(-2)
    return parts,cut,torch.stack(refits,2),lock,fields,coef


def select_role(array,idx):
    return u.at(torch.stack(array,1),idx)


def matched(remainder,original):
    magnitude0=magnitude(original)
    kept=magnitude(remainder)
    missing=((kept<1e-8)&(magnitude0>1e-7)).any(-1)
    adjusted=c.preserve(remainder,original)
    adjusted=torch.where(missing[...,None,None],original,adjusted)
    if (magnitude(adjusted)-magnitude0).abs().amax()>7e-6:
        raise ValueError("Matched ablation changed active window dose")
    return adjusted,missing


def interventions(parts,refit,fixed,axis,solo):
    base,d,g,p=parts.unbind(-2)
    full=parts.sum(-2)
    no_d=full-d
    no_g=full-g
    equal_d,miss_d=matched(no_d,full)
    equal_g,miss_g=matched(no_g,full)
    rescaled=c.preserve(full,axis[:,None])
    options=(full,no_d,no_g,equal_d,equal_g,refit[:,:,0],refit[:,:,1],*solo,
             full-base,full-p,rescaled,.5*full,1.5*full,fixed,full-base-g,full-base-d,base,base+p)
    return torch.stack(options,2),torch.stack((miss_d,miss_g),-1)


@torch.no_grad()
def predict(data,idx,frame,weights,heads,nets,profile=TimeBand,original_idx=None):
    pair=data["pair"]
    starts=data["menu"][:,:,2]
    by_role=[]
    for k in (0,1):
        ref=pair[:,k]
        by_role.append(recover(data["t"],ref,window(starts[:,k]-ref),frame,weights,heads,nets,profile))
    parts,cut,refit,fixed,fields,coeff=[select_role(v,idx) for v in zip(*by_role,strict=True)]
    ref=u.at(pair,idx)
    axis=window(u.at(starts,idx)-ref)
    # A sole endpoint has no other correction network. Keep shared phase and base dosage.
    solo=[]
    for b in (0,1):
        single=by_role[b][2][:,:,1-b]
        solo.append(single+window(pair[:,b]-ref)[:,None])
    options,missing=interventions(parts,refit,fixed,axis,solo)
    waves=ref[:,None,None]+options.flatten(-2)
    # Read standalone endpoints without subtracting and adding back a potentially different anchor.
    for b in (0,1):
        waves[:,:,7+b]=pair[:,b,None]+by_role[b][2][:,:,1-b].flatten(-2)
    if waves.shape[2]!=len(ACTIONS) or not torch.isfinite(waves).all():
        raise ValueError("Bad counterfactual waveform block")
    if profile.centered_control:
        fixed=ref+profile.original(axis,fields,idx).flatten(1)
    else:
        if original_idx is None:
            raise ValueError("Original comparator decision required")
        endpoint=u.at(pair,original_idx)
        limit=window(u.at(starts,original_idx)-endpoint)
        original=select_role([role[4] for role in by_role],original_idx)
        fixed=endpoint+profile.original(limit,original,original_idx).flatten(1)
    energy=magnitude(parts.permute(0,1,3,2,4).flatten(-2))/rms(ref)[:,None,None].clamp_min(1e-8)
    total=magnitude(parts.sum(-2).flatten(-2))/rms(ref)[:,None].clamp_min(1e-8)
    active=magnitude(axis)>1e-8
    ratio=active.sum(-1)[:,None].clamp_min(1.)
    saturation=((cut<1.)&active[:,None]).sum(-1)/ratio
    average=(coeff*active[:,None,:,None]).sum(2)/ratio[...,None]
    return waves,fixed,energy,total,missing,saturation,average


BASES=("native","pawr","guard","previous","center","fixed2203")
def summary(panes,side,control_key=TimeBand.control):
    base,choices,old_idx,idx,eligible,old_use,use,energy,total,missing,cut,average,geom=(
        torch.stack(v) for v in zip(*panes,strict=True))
    d,g,pawr,guard,previous,center,fixed,root_d,root_g=base.unbind(2)
    native=d if side=="wisig" else g
    controls=(native,pawr,guard,previous,center,fixed)
    labels=(*BASES[:-1],control_key)
    out=dict(rows=native.numel(),physical=native.shape[1],low=int((~eligible).sum()),
             usage=torch.bincount(old_idx.flatten(),minlength=2).tolist(),
             center_usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
             writes=int(old_use.sum()),active_count=int(use.sum()),modes={})
    out.update({name:int(value.sum()) for name,value in zip(labels,controls,strict=True)})
    cmp=a.compare
    active=use&eligible
    for j,key in enumerate(MODES):
        v=dict(zip(ACTIONS,choices[:,:,j].unbind(-1),strict=True))
        main=v["full"]
        def counts(value):
            return dict(count=int(value.sum()),**{k:cmp(value,h0) for k,h0 in zip(labels,controls,strict=True)})
        def effects(k):
            return [cmp(main,v[k+"_d"]),cmp(main,v[k+"_g"])]
        natural=effects("natural")
        matched_effect=effects("matched")
        isolated=effects("refit")
        full=[cmp(main,v["endpoint_g"]),cmp(main,v["endpoint_d"])]
        solo=[cmp(v["endpoint_d"],root_d),cmp(v["endpoint_g"],root_g)]
        e=energy[:,:,j]
        length=total[:,:,j]
        delta,move,prior=geom[:,:,j].unbind(-1)
        better=(delta>0)&active
        unique=~center&~v["matched_d"]&~v["matched_g"]
        clean_solos=(v["endpoint_d"],v["endpoint_g"])
        out["modes"][key]=dict(variants={k:counts(value) for k,value in v.items()},
            natural=natural,matched=matched_effect,recompute=isolated,whole=full,standalone=solo,
            rescale_after_removal=[cmp(v[k],v[n]) for k,n in
                                   (("matched_d","natural_d"),("matched_g","natural_g"))],
            standalone_unique=[int((b&~root_d&~root_g).sum()) for b in clean_solos],
            standalone_lost=[int((h0&~b&~h1).sum()) for h0,b,h1 in
                             ((root_d,clean_solos[0],root_g),(root_g,clean_solos[1],root_d))],
            exclusive=int((main&unique).sum()),loss=int((~main&~unique).sum()),
            new=int((main&~native&~pawr).sum()),solo_unique=int((main&~root_d&~root_g).sum()),
            first_stage_use=int(active.sum()),nonzero=int(((length>1e-7)&active).sum()),
            active=((e>1e-7)&active[...,None]).sum((0,1)).tolist(),missing=missing[:,:,j][active].sum(0).tolist(),
            movement=e[active].double().sum(0).tolist(),dose=float(length[active].double().sum()),
            smaller=int(((length<.00299)&active).sum()),larger=int(((length>.00301)&active).sum()),
            saturation=float(cut[:,:,j][active].double().sum()),
            coefficients=average[:,:,j][active].double().sum(0).tolist(),
            geometry=dict(reduction=float(delta[active].double().sum()),prior=float(prior[active].double().sum()),
                movement=float(move[active].double().sum()),improved=int(better.sum()),
                saved=int((better&~center&main).sum()),harmed=int((better&center&~main).sum())))
    combined=choices[:,:,:,0].any(2)
    out.update(any_model=int(combined.sum()),extra_models=int((combined&~pawr&~native).sum()),
               all_counterfactuals=int(choices.flatten(2).any(-1).sum()))
    return out


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,weights,models,reader,control,batch,risk,gate2,
             heads,nets,out,profile=TimeBand):
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panels=[]
    source=[]
    for view,signals in enumerate(a.draw_views(project,side,bank,rows,index)):
        source.append(signals)
        if view==0:
            clean=signals
            reference=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
        chunks=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            data=r.grid(y,stack,gate,parent,frame)
            idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
            _,before,use,_,_=old.waveform(data,idx,frame,weights)
            alt=pc.shifted_reference(data,idx,gate2)
            start=u.at(data["menu"][:,:,2],alt)
            applied=u.at(data["allow"],alt)
            waves,fixed,energy,total,missing,cut,average=predict(data,alt,frame,weights,heads,nets,profile,idx)
            base=q.compact.forward(*control,y)
            static=q.study.classified(reader,torch.cat((data["raw"],base[:,None]),1),batch,classes).argmax(2)
            enabled=data["eligible"]
            table=torch.cat((before[:,[0,2]],start[:,None],fixed[:,None],before[:,[6,7]],waves.flatten(1,2)),1)
            result=torch.empty(table.shape[:2],dtype=static.dtype,device=y.device)
            if bool((~enabled).any()):
                result[~enabled]=reader(y[~enabled]).argmax(1)[:,None]
            if bool(enabled.any()):
                result[enabled]=q.study.classified(reader,table[enabled],batch,classes).argmax(2)
            ref=u.at(data["pair"],alt)
            measured=s.geometry(clean[i:i+len(y)].cuda(),ref,start,waves[:,:,0])
            if not bool(measured.isfinite().all()):
                raise ValueError("Invalid IQ geometry")
            target=reference[i:i+len(y),None]
            choices=(result[:,6:]==target).unflatten(1,(len(MODES),len(ACTIONS)))
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:6]),1)==target,choices,idx,alt,
                enabled,use,applied,energy,total,missing,cut,average,measured)))
        panels.append(t.n.j.pack(chunks))
        print(profile.tag+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*a.REPEATS:
        raise ValueError("Incomplete simulation schedule")
    # Reusable replay material lives only in the source-U run, never in the fit inputs.
    q.compact.save(out/f"views-{index}.pt",dict(side=side,group=index,seed=a.SEED,
        ids=torch.as_tensor(bank["physical_u_rows"][rows].tolist()),signals=torch.stack(source)))
    q.compact.save(out/f"effects-{index}.pt",dict(side=side,group=index,modes=MODES,actions=ACTIONS,panels=panels))
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(a.REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {name:summary(parts,side,profile.control) for name,parts in cuts.items()}


def run(project,side,out,profile=TimeBand):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    with torch.no_grad():
        u.smoke(side,stack,gate)
        frame=old.p.s.parent_models(project,side)
        weights=t.locked(project,side)
        risk=z.frozen_risk(project,side)
        heads=profile.load(project,side)
        y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        states=weak.stages(*stack[:2],y)[2]
        b,width,_=profile.features(states,states[:,2],.003*window(states[:,2]),frame,weights,heads)
        features=evidence(states,states[:,2],b,width)
        if not bool(features.isfinite().all()):
            raise ValueError("Invalid no-query features")
        print(profile.tag+"_NO_QUERY_PASS",side,flush=True)
    bank,train,_,_,_=weak.roles(project,side)
    batch=48 if side=="wisig" else 24
    samples=cache(project,side,bank,train,stack,frame,weights,heads,batch,profile)
    q.compact.save(out/"fit-terms.pt",dict(side=side,seed=SEED,control=profile.control,
        ids=torch.as_tensor(bank["physical_u_rows"][train].tolist()),values=samples))
    nets,history=train_heads(samples,tag=profile.tag)
    params=[[sum(v.numel() for v in m.parameters()) for m in arm] for arm in nets]
    q.compact.save(out/"dose.pt",dict(side=side,seed=SEED,train=len(train),steps=STEPS,
        width=samples[0].shape[-1],arms=ARMS,parent=PARENT,control=profile.control,
        models=[[m.state_dict() for m in arm] for arm in nets]))
    del samples
    gate2=pc.load_gate(project,side)
    frozen=time.perf_counter()-started
    print(profile.tag+"_FROZEN",side,frozen,params,flush=True)
    groups=a.panels(project,side)
    parent=f.load_parent(project,side)
    models=old.p.comparator(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,weights,models,reader,control,batch,risk,
                      gate2,heads,nets,out,profile)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=1800,gate_fit=960,
        **profile.parents,seed=SEED,steps=STEPS,history=history,params=params,
        primary=PRIMARY,modes=MODES,actions=ACTIONS,hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,
        train_seconds=frozen,elapsed_seconds=time.perf_counter()-started,peak_bytes=torch.cuda.max_memory_allocated(),
        claim="Exposed same-domain U panels. Projection and dose training uses only paired IQ. The inherited route uses same-side teacher scores."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing dose outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
