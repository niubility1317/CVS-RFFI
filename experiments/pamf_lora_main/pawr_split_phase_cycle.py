"""Estimate and remove rotation-dependent distortion inside both same-domain recovery paths."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_crossfit_fields as c

z,old,a,t,u,r,f,q,weak,s=c.z,c.old,c.a,c.t,c.u,c.r,c.f,c.q,c.weak,c.s
window,rms=c.window,c.rms
TAG="PAWR_PHASE_CYCLE"
PARENT=c.PARENT
SEED=2026122193
PRIMARY="cycle"
NAMES=("cycle","base_only","recenter","plain","wide","direct","full","half","learned","own",
       "peer","reverse","only_d","only_g","natural_d","natural_g","endpoint_d","endpoint_g",
       "plain_d","plain_g","recenter_joint","direct_d","direct_g","coarse","last","center_full","pair_d","pair_g",
       "old_cross","new_cross","new_only_d","new_only_g","new_recompute_d","new_recompute_g",
       "new_endpoint_d","new_endpoint_g","new_nat_d","new_nat_g")


class FixedLag:
    def __init__(self,lag):
        self.lag=lag

    def predict(self,y):
        if self.lag.shape!=(len(y),):
            raise ValueError("Timing decision must match the current batch")
        return self.lag


def cycle(stack,y,base):
    # Analyze the two real architectures without changing physical time alignment.
    timer=FixedLag(stack[1].predict(y))
    stages=[base[:,1:]]
    for rot in (1j,-1.,-1j):
        t1=weak.stages(stack[0],timer,y*rot)[2]
        stages.append(t1[:,1:]/rot)
    return torch.stack(stages,1).unflatten(2,(2,2))


def harmonics(views):
    # Stages [packet, four rotations, two paths, early/late, time].
    start,pos,opp,neg=views.unbind(1)
    odd=(opp-start)*.5
    skew=(pos-neg)*.5
    alternating=(pos+neg-opp-start)*.25
    # The sum of odd and alternating is exactly the mean correction in the original IQ frame.
    return torch.stack((odd,alternating,skew),3)


def design(orbit,coeff,ref,b):
    levels=rms(ref).clamp_min(1e-7)[:,None,None]
    anchor=window(ref)/levels
    base=window(orbit[:,0,b,1])/levels
    rotation=f.phase(base,anchor)
    values=window(coeff[:,b].flatten(1,2)).transpose(1,2)/levels[:,:,None]
    values=values*rotation[:,:,None]
    # Phase cycling on the gain arm and the unfolded arm can affect both quadratures.
    # Add the radial component separately for each harmonic so magnitude can be retained.
    radial=z.radial(values,anchor[:,:,None])
    return torch.cat((values,radial),2)


def solve(moment):
    H=moment[...,:-1,:-1]
    h=moment[...,:-1,-1:]
    power=H.diagonal(dim1=-2,dim2=-1)
    ridge=.12*power+.015*power.mean(-1,True)+1e-6
    result=torch.linalg.solve(H+torch.diag_embed(ridge),h)[...,0]
    if not torch.isfinite(result).all():
        raise ValueError("Invalid orbit fit")
    return result.clamp(-2.,2.).float()


def accumulate(orbit,starts,clean):
    coeff=harmonics(orbit)
    entries=[]
    for role in (0,1):
        ref=orbit[:,0,role,1]
        size=rms(ref).clamp_min(1e-7)
        residual=window((s.global_pair(clean,ref)-starts[:,role])/size[:,None])
        row=[]
        for b in (0,1):
            columns=torch.cat((design(orbit,coeff,ref,b),residual[:,:,None]),2).flatten(0,1)
            gram=(columns@columns.mH).real/columns.shape[-1]
            row.append(gram.double().sum(0))
        entries.append(torch.stack(row))
    return torch.stack(entries)


@torch.no_grad()
def fit(project,side,bank,rows,stack,frame,batch):
    clean=bank["clean"][rows.tolist()]
    if len(clean)!=1800:
        raise ValueError("Expected same-domain fitting split")
    total=[]
    for view,data in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        if view==0:
            torch.testing.assert_close(clean,data)
        grams=[]
        for i in range(0,len(clean),batch):
            y=data[i:i+batch].cuda()
            base=weak.stages(*stack[:2],y)[2]
            starts=z.p_shapes(base,frame)[0][:,:,1]
            views=cycle(stack,y,base)
            grams.append(accumulate(views,starts,clean[i:i+batch].cuda()))
        total.append(torch.stack(grams).sum(0))
        print(TAG+"_PAIRS",side,view,len(clean),flush=True)
    if len(total)!=3:
        raise ValueError("Missing training channel type")
    # Both arms and both anchor roles see every packet. Clean has equal mass to either disturbed set.
    return solve(sum(total))


def center_gate(values):
    x,_,_,groups,hit,merit,_,_=values
    if x.shape[0]!=3840 or hit.shape!=(3840,2,7) or merit.shape!=hit.shape or r.ACTIONS[2]!="complex":
        raise ValueError("Wrong reference decision sample contract")
    if not torch.equal(groups,groups[:960].repeat(4)) or not torch.equal(
            torch.bincount(groups[:960]),torch.full((4,),240,dtype=torch.long)):
        raise ValueError("Physical groups cross the decision folds")
    # Fit the average gap as well as the input-dependent deviation. Either sign is allowed.
    target=merit[:,:,2].unflatten(0,(2,1920)).amin(0)
    delta=(target[:,0]-target[:,1])[None].expand(2,-1)
    features=x.unflatten(0,(2,1920))
    models=[]
    for fold in range(4):
        keep=groups[:1920]!=fold
        models.append(r.paired_ridge(features[:,keep],delta[:,keep],4.,False))
    return models


def load_gate(project,side):
    folder=project/"runs"/old.FIT_PARENT
    if (folder/"CODE_COMMIT").read_text().strip()!=old.p.COMMIT or old.FIT_PARENT!=old.p.PARENT:
        raise ValueError("Changed reference fit lineage")
    blob=torch.load(folder/side/"fit.pt",map_location="cpu",weights_only=True)
    if blob["side"]!=side or blob["seed"]!=r.SEED:
        raise ValueError("Mismatched gate source")
    return f.move_gate({"center":center_gate(blob["values"])},"cuda")["center"]


def proposals(views,weight,starts):
    coeff=harmonics(views)
    pairs=views[:,0,:,1]
    fitted=[]
    single=[]
    for role in (0,1):
        ref=pairs[:,role]
        parts=[]
        for b in (0,1):
            h=design(views,coeff,ref,b)
            parts.append(h*weight[role,b,:,None]*rms(ref)[:,None,None,None])
        fields=torch.stack(parts,1)
        fitted.append(fields)
        direction=c.correction(window(starts[:,role]-ref),fields[:,role:role+1].sum(3))[0]
        single.append(ref+direction.flatten(1))
    return torch.stack(fitted,1),torch.stack(single,1)


def combine(ref,axis,contributions,idx):
    fields=contributions.sum(3)
    step,part=c.correction(axis,fields)
    d,g=part.unbind(1)
    self_update=u.at(fields,idx)
    other=u.at(fields,1-idx)
    signed=torch.stack((self_update,-other),1)
    early=contributions[:,:,:,[0,1,2,6,7,8]].sum(3)
    late=fields-early
    terms=dict(cycle=step,wide=2*step,direct=c.preserve(fields.sum(1),axis),
               own=c.correction(axis,self_update[:,None])[0],peer=c.correction(axis,other[:,None])[0],
               reverse=c.correction(axis,signed)[0],only_d=c.preserve(step-g,axis),only_g=c.preserve(step-d,axis),
               natural_d=step-g,natural_g=step-d,direct_d=c.preserve(fields[:,0],axis),
               direct_g=c.preserve(fields[:,1],axis),coarse=c.correction(axis,early)[0],last=c.correction(axis,late)[0])
    return {k:ref+v.flatten(1) for k,v in terms.items()},part


def predict(data,y,idx,alt,stack,weight):
    views=cycle(stack,y,data["t"])
    pairs,starts=data["pair"],data["menu"][:,:,2]
    features,solo=proposals(views,weight,starts)
    ref=u.at(pairs,idx)
    prior=u.at(starts,idx)
    axis=window(prior-ref)
    selected=u.at(features,idx)
    terms,part=combine(ref,axis,selected,idx)
    # No endpoint switching for the primary. The centered policy is an independent intervention.
    newref=u.at(pairs,alt)
    before=u.at(starts,alt)
    recenter=newref+c.correction(window(before-newref),u.at(features,alt).sum(3))[0].flatten(1)
    means=views[:,:,:,1].mean(1)
    avg=u.at(means,idx)
    raw=selected.sum((1,3)).flatten(1)
    # Wide physical control, never amplify unidentifiable responses.
    free=raw*(.05*rms(ref)/rms(raw).clamp_min(1e-7)).clamp(max=1.)[:,None]
    terms.update(base_only=prior,recenter=before,plain=ref,full=avg,half=.5*(avg+ref),
                 learned=prior+free,endpoint_d=solo[:,0],endpoint_g=solo[:,1],
                 plain_d=means[:,0],plain_g=means[:,1],recenter_joint=recenter,center_full=u.at(means,alt),
                 pair_d=pairs[:,0],pair_g=pairs[:,1])
    waves=torch.stack([terms[k] for k in NAMES[:NAMES.index('old_cross')]],1)
    if not torch.isfinite(waves).all():
        raise ValueError("Nonfinite cycle estimate")
    activity=rms(part.flatten(-2))/rms(ref)[:,None].clamp_min(1e-7)
    movement=rms(means-pairs)/rms(pairs).clamp_min(1e-7)
    return waves,activity,movement

CROSS_RUN="20261212-phase1-pawr-crossfit-fields-lora-wisig-s2026122173-r01"
CROSS_CODE="ab7777d480b830e309a22dbada59bbc44247cd60"


def load_fields(project,side):
    path=project/"runs"/CROSS_RUN
    if (path/"CODE_COMMIT").read_text().strip()!=CROSS_CODE:
        raise ValueError("Wrong cross-fit lineage")
    ck=torch.load(path/side/"fields.pt",map_location="cpu",weights_only=True)
    if (ck["side"],ck["train"],ck["seed"],ck["parent"],ck["steps"])!=(side,1800,c.SEED,PARENT,c.STEPS):
        raise ValueError("Unexpected cross-fit field source")
    result=[]
    for branch,widths in zip(ck["models"],ck["widths"],strict=True):
        models=[]
        for width,weights in zip(widths,branch,strict=True):
            model=c.Estimator(width)
            model.load_state_dict(weights,strict=True)
            models.append(model.eval().requires_grad_(False).cuda())
        result.append(models)
    if len(result)!=2 or any(len(x)!=3 for x in result):
        raise ValueError("Wrong number of fitted arms")
    return result


def shifted_reference(data,idx,model):
    score=r.estimate(model,data["route_features"],False).mean(-1)
    if not torch.isfinite(score).all():
        raise ValueError("Nonfinite reference evidence")
    return torch.where(data["eligible"],u.choose(data["pair"],score),idx)


def cross_readout(data,idx,alt,models):
    # Same independently fitted fields before and after recalibrating the reference.
    table,_=c.predict(data,alt,models)
    previous=table[:,0].clone()
    changed=idx!=alt
    if bool(changed.any()):
        part={k:data[k][changed] for k in ("pair","t","menu")}
        previous[changed]=c.predict(part,idx[changed],models)[0][:,0]
    return torch.cat((previous[:,None],table[:,[0,12,13,16,17,18,19,14,15]]),1)


def summary(panes,side):
    base,choices,idx,eligible,use,amount,geo,alt,orbit_move=(torch.stack(v) for v in zip(*panes,strict=True))
    d,g,pawr,guard,previous,root_d,root_g=base.unbind(2)
    native=d if side=="wisig" else g
    waves=dict(zip(NAMES,choices.unbind(2),strict=True))
    if not torch.equal(waves["base_only"],guard):
        raise ValueError("Reference-only control diverged")
    cmp=a.compare
    def row(v):
        return dict(count=int(v.sum()),native=cmp(v,native),pawr=cmp(v,pawr),
                    guard=cmp(v,guard),previous=cmp(v,previous))
    main=waves[PRIMARY]
    def remove(prefix):
        return [cmp(main,waves[prefix+k]) for k in ("g","d")]
    geometry={}
    for k,field in zip(NAMES[:10],geo.unbind(2),strict=True):
        delta,move,prior=field.unbind(2)
        better=(delta>0)&use
        geometry[k]=dict(reduction=float(delta[use].double().sum()),total=int(use.sum()),
            prior=float(prior[use].double().sum()),move=float(move[use].double().sum()),
            improved=int(better.sum()),saved=int((waves[k]&~guard&better).sum()),
            harmed=int((~waves[k]&guard&better).sum()))
    solos=[waves["endpoint_d"],waves["endpoint_g"]]
    recoverable=choices.any(-1)
    both=torch.stack((waves['only_d'],waves['only_g'],guard),2).any(-1)
    def centered(prefix):
        return [cmp(waves['new_cross'],waves['new_'+prefix+k]) for k in ('g','d')]
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
        guard=int(guard.sum()),previous=int(previous.sum()),low=int((~eligible).sum()),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),
        active=((amount>1e-7)&use[:,:,None]).sum((0,1)).tolist(),energy=amount[use].double().sum(0).tolist(),
        geometry=geometry,variants={k:row(v) for k,v in waves.items()},
        natural=remove("natural_"),matched=remove("only_"),whole=remove("endpoint_"),
        standalone=[cmp(solos[0],root_d),cmp(solos[1],root_g)],
        direct=[cmp(waves["direct"],waves["direct_"+k]) for k in ("g","d")],
        supplemental=[cmp(main,torch.where(idx!=b,waves["only_"+suffix],main))
                      for b,suffix in enumerate(("g","d"))],
        exclusive=int((main&~both).sum()),joint_loss=int((~main&both).sum()),
        center_usage=torch.bincount(alt.flatten(),minlength=2).tolist(),
        switched=int(((alt!=idx)&eligible).sum()),cycle_movement=orbit_move[eligible].double().sum(0).tolist(),
        means=[cmp(waves["plain_d"],waves["pair_d"]),cmp(waves["plain_g"],waves["pair_g"])],
        center_change=cmp(waves["new_cross"],waves["old_cross"]),
        center_matched=centered("only_"),center_whole=centered("endpoint_"),
        center_natural=centered("nat_"),center_recompute=centered("recompute_"),
        center_unique=int((waves["new_cross"]&~waves["new_only_d"]&~waves["new_only_g"]&~waves["recenter"]).sum()),
        extra_beyond_original=int((main&~root_d&~root_g&~guard).sum()),
        standalone_unique=[int((v&~root_d&~root_g).sum()) for v in solos],
        unique_losses=[int((orig&~v&~other).sum()) for v,orig,other in ((solos[0],root_d,root_g),(solos[1],root_g,root_d))],
        oracle=int(recoverable.sum()),new=int((recoverable&~native&~pawr).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,weights,models,reader,control,batch,risk,orbit_weights,gate2,heads):
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panels=[]
    for view,signals in enumerate(a.draw_views(project,side,bank,rows,index)):
        if view==0:
            clean=signals
            reference=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
        chunks=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            data=r.grid(y,stack,gate,parent,frame)
            idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
            _,before,use,_,_=old.waveform(data,idx,frame,weights)
            alt=shifted_reference(data,idx,gate2)
            orbital,amount,move=predict(data,y,idx,alt,stack,orbit_weights)
            waves=torch.cat((orbital,cross_readout(data,idx,alt,heads)),1)
            # Keep the exact precomputed first-step IQ to avoid endpoint subtraction roundoff.
            torch.testing.assert_close(waves[:,1],before[:,0],atol=2e-6,rtol=2e-6)
            waves[:,1]=before[:,0]
            base=q.compact.forward(*control,y)
            static=q.study.classified(reader,torch.cat((data["raw"],base[:,None]),1),batch,classes).argmax(2)
            enabled=data["eligible"]
            table=torch.cat((before[:,[0,2,6,7]],waves),1)
            result=torch.empty(table.shape[:2],dtype=static.dtype,device=y.device)
            if bool((~enabled).any()):
                result[~enabled]=reader(y[~enabled]).argmax(1)[:,None]
            if bool(enabled.any()):
                result[enabled]=q.study.classified(reader,table[enabled],batch,classes).argmax(2)
            ref=u.at(data["pair"],idx)
            measured=s.geometry(clean[i:i+len(y)].cuda(),ref,before[:,0],waves[:,:10])
            if not bool(measured.isfinite().all()):
                raise ValueError("Invalid geometry")
            target=reference[i:i+len(y),None]
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:4]),1)==target,result[:,4:]==target,
                idx,enabled,use,amount,measured,alt,move)))
        panels.append(t.n.j.pack(chunks))
        print(TAG+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*a.REPEATS:
        raise ValueError("Incomplete simulation schedule")
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(a.REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {name:summary(parts,side) for name,parts in cuts.items()}


@torch.no_grad()
def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    with torch.no_grad():
        u.smoke(side,stack,gate)
        frame=old.p.s.parent_models(project,side)
        weights=t.locked(project,side)
        risk=z.frozen_risk(project,side)
        heads=load_fields(project,side)
        y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        states=weak.stages(*stack[:2],y)[2]
        test=cycle(stack,y,states)
        if not torch.isfinite(test).all():
            raise ValueError("Invalid no-query moment estimates")
        print(TAG+"_NO_QUERY_PASS",side,flush=True)
    bank,rows,_,_,_=weak.roles(project,side)
    batch=48 if side=="wisig" else 24
    orbit_weights=fit(project,side,bank,rows,stack,frame,batch)
    gate2=load_gate(project,side)
    params=[orbit_weights[:,b].numel() for b in (0,1)]
    q.compact.save(out/"phase.pt",dict(side=side,parent=PARENT,seed=SEED,train=len(rows),
        orbit=orbit_weights,models=gate2,cross=CROSS_RUN))
    frozen=time.perf_counter()-started
    print(TAG+"_FROZEN",side,params,frozen,flush=True)
    groups=a.panels(project,side)
    parent=f.load_parent(project,side)
    models=old.p.comparator(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,weights,models,reader,control,batch,risk,orbit_weights,gate2,heads)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=1800,gate_fit=960,cross=CROSS_RUN,seed=SEED,
        coefficients=orbit_weights.tolist(),offsets=[float(row[-1]) for row in gate2],params=params,primary=PRIMARY,hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,
        train_seconds=frozen,elapsed_seconds=time.perf_counter()-started,peak_bytes=torch.cuda.max_memory_allocated(),
        claim="Exposed 2103 U replay. Same-domain IQ phase cycles and cached same-side 2053 gate teacher. Classifier remains frozen."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing phase symmetry outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
