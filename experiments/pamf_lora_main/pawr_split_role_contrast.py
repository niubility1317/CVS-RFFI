"""Paired, equal-dose interventions on the role of each predicted correction."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_coupled_operators as h

pc,rr,c,z,old,a,t,u,r,f,q,weak,s=h.pc,h.rr,h.c,h.z,h.old,h.a,h.t,h.u,h.r,h.f,h.q,h.weak,h.s
window,rms,dot,norm=c.window,c.rms,c.dot,c.norm
TAG="PAWR_ROLE_CONTRAST"
PARENT=c.PARENT
SEED=2026122213
PRIMARY="contrast"
NAMES=("contrast","base_only","center","sum","peer","negative_half","negative_both","negative_peer",
       "projection","independent","only_d","only_g","natural_d","natural_g","endpoint_d","endpoint_g",
       "recomputed_d","recomputed_g","negative_anchor","positive_anchor","ind_half","ind_sum","ind_peer",
       "combined","combined_half","combined_peer","combined_d","combined_g","combined_phase","phase",
       "phase_d","phase_g","phase_endpoint_d","phase_endpoint_g","zero","refine","refine_phase","unweighted")


def order(first,other,idx):
    return torch.stack((torch.where(idx[:,None,None]==0,first,other),
                        torch.where(idx[:,None,None]==0,other,first)),1)


def contrast(axis,signals,idx,angle,phase):
    mixed,ind,plain=signals.unbind(1)
    base=u.at(mixed,idx)
    peer=u.at(mixed,1-idx)
    initial=u.at(ind,idx)
    alt=u.at(ind,1-idx)
    v=u.at(angle,1-idx)
    level=axis.abs().square().mean(-1).sqrt()
    zero=torch.zeros_like(base)
    def limited(x,y):
        return c.correction(axis,torch.stack((x,y),1))[0]
    estimate,parts=c.correction(axis,order(-base,peer,idx))
    d,g=parts.unbind(1)
    # Best non-negative projection of the donor onto the reference estimate, with ridge and unit cap.
    overlap=(dot(base,peer)/(rms(base).square()+.1*rms(peer).square()).clamp_min(1e-10)).clamp(0.,1.)
    unweighted=limited(-u.at(plain,idx),u.at(plain,1-idx))
    def blend(own,foreign,p=zero):
        return rr.combine(axis,own+foreign,p).sum(1)
    # A second family pairs the signed 2123 donor with the 2173 reference response.
    # Project the latter off the existing axis before subtracting, preserving the original magnitude.
    tangent=rr.project(initial,axis)
    tangent=tangent*(.8/(rms(tangent).square()+(.8*level).square()).sqrt().clamp_min(1e-7))[...,None]
    combined=blend(-tangent,v)
    via=order(-tangent,v,idx)
    plus=order(-base,peer,idx)
    phase_move=phase*level[...,None]
    phase_joint=c.correction(axis,torch.cat((plus,phase_move[:,None]),1))[0]
    fwd=limited(base,peer)
    primary_only=[c.preserve(estimate-part,axis) for part in (g,d)]
    # A conditional response is fully isolated only by going back to the first, independent fit.
    independent=order(-initial,alt,idx)
    options=dict(contrast=estimate,sum=fwd,peer=limited(zero,peer),negative_half=limited(-.5*base,peer),
        negative_both=limited(-base,-peer),negative_peer=limited(base,-peer),
        projection=limited(-overlap[...,None]*base,peer),independent=limited(-initial,alt),
        only_d=primary_only[0],only_g=primary_only[1],natural_d=estimate-g,natural_g=estimate-d,
        recomputed_d=limited(independent[:,0],zero),recomputed_g=limited(independent[:,1],zero),
        negative_anchor=limited(-base,zero),positive_anchor=limited(base,zero),
        ind_half=limited(-.5*initial,alt),ind_sum=limited(initial,alt),ind_peer=limited(zero,alt),
        combined=combined,combined_half=blend(-.5*tangent,v),combined_peer=blend(zero,v),
        combined_d=blend(via[:,0],zero),combined_g=blend(via[:,1],zero),
        combined_phase=blend(-tangent,v,phase),phase=phase_joint,
        phase_d=limited(plus[:,0],phase_move),phase_g=limited(plus[:,1],phase_move),
        refine=blend(-tangent,zero),refine_phase=blend(zero,v,phase),unweighted=unweighted)
    for k in ("contrast","sum","only_d","only_g","phase","combined","projection"):
        if (rms(options[k])-rms(axis)).abs().amax()>7e-6:
            raise ValueError("Mismatched interventional budget "+k)
    return options,parts,overlap.mean(1)


@torch.no_grad()
def predict(data,idx,center,frame,weights,heads):
    branches,phase_net,models=heads
    pair=data["pair"]
    starts=data["menu"][:,:,2]
    arrays=[]
    endpoints=[]
    phase_endpoints=[]
    for b in (0,1):
        ref=pair[:,b]
        axis=window(starts[:,b]-ref)
        block=c.predict_fields(data["t"],ref,models)[:,:3]
        arrays.append(block)
        signed=-block[:,1,b]
        endpoint=c.correction(axis,signed[:,None])[0]
        endpoints.append(ref+endpoint.flatten(1))
        p=rr.phase_field(data["t"],starts[:,b],axis,phase_net)
        ph=p*axis.abs().square().mean(-1).sqrt()[...,None]
        step=c.correction(axis,torch.stack((signed,ph),1))[0]
        phase_endpoints.append(ref+step.flatten(1))
    selected=u.at(torch.stack(arrays,1),center)
    ref=u.at(pair,center)
    start=u.at(starts,center)
    axis=window(start-ref)
    signed=z.fields(data["t"],ref,start-ref,frame,weights,branches)[0]
    angle=torch.stack([rr.peer_field(*v.unbind(1)) for v in signed.unbind(1)],1)
    phase=rr.phase_field(data["t"],start,axis,phase_net)
    options,parts,overlap=contrast(axis,selected,center,angle,phase)
    waves={k:ref+x.flatten(1) for k,x in options.items()}
    waves.update(base_only=u.at(starts,idx),center=start,endpoint_d=endpoints[0],endpoint_g=endpoints[1],
                 phase_endpoint_d=phase_endpoints[0],phase_endpoint_g=phase_endpoints[1],zero=ref)
    table=torch.stack([waves[k] for k in NAMES],1)
    if not torch.isfinite(table).all():
        raise ValueError("Invalid role counterfactual")
    return table,rms(parts.flatten(-2))/rms(ref)[:,None].clamp_min(1e-7),overlap


def summary(panes,side):
    base,choices,orig,eligible,old_use,amount,geo,idx,use,overlap=(torch.stack(v) for v in zip(*panes,strict=True))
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
            improved=int(better.sum()),saved=int((waves[k]&~waves["center"]&better).sum()),
            harmed=int((~waves[k]&waves["center"]&better).sum()))
    solos=[waves["endpoint_d"],waves["endpoint_g"]]
    recoverable=choices.any(-1)
    both=torch.stack((waves['only_d'],waves['only_g'],waves["center"]),2).any(-1)
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
        guard=int(guard.sum()),previous=int(previous.sum()),low=int((~eligible).sum()),
        usage=torch.bincount(orig.flatten(),minlength=2).tolist(),writes=int(old_use.sum()),active_count=int(use.sum()),
        active=((amount>1e-7)&use[:,:,None]).sum((0,1)).tolist(),energy=amount[use].double().sum(0).tolist(),
        geometry=geometry,variants={k:row(v) for k,v in waves.items()},
        natural=remove("natural_"),matched=remove("only_"),whole=remove("endpoint_"),
        standalone=[cmp(solos[0],root_d),cmp(solos[1],root_g)],
        combined_matched=[cmp(waves["combined"],waves["combined_"+k]) for k in ("g","d")],
        supplemental=[cmp(main,torch.where(idx!=b,waves["only_"+suffix],main))
                      for b,suffix in enumerate(("g","d"))],
        exclusive=int((main&~both).sum()),joint_loss=int((~main&both).sum()),
        center_usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
        switched=int(((orig!=idx)&eligible).sum()),
        recompute=remove("recomputed_"),
        sum_matched=[cmp(waves["sum"],torch.where(idx==i,waves["peer"],waves["positive_anchor"])) for i in (0,1)],
        phase_matched=[cmp(waves["phase"],waves["phase_"+k]) for k in ("g","d")],
        phase_whole=[cmp(waves["phase"],waves["phase_endpoint_"+k]) for k in ("g","d")],
        phase_change=cmp(waves["phase"],main),role_effect=cmp(main,waves["sum"]),
        sign_vs_peer=cmp(main,waves["peer"]),self_role=cmp(main,waves["negative_anchor"]),
        beyond_center=cmp(main,waves["center"]),agree_total=float(overlap[use].double().sum()),
        offdiag=int((main&~waves["recomputed_d"]&~waves["recomputed_g"]&~waves["center"]).sum()),
        extra_beyond_original=int((main&~root_d&~root_g&~guard).sum()),
        standalone_unique=[int((v&~root_d&~root_g).sum()) for v in solos],
        unique_losses=[int((orig&~v&~other).sum()) for v,orig,other in ((solos[0],root_d,root_g),(solos[1],root_g,root_d))],
        oracle=int(recoverable.sum()),new=int((recoverable&~native&~pawr).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,weights,models,reader,control,batch,risk,gate2,heads):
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
            alt=pc.shifted_reference(data,idx,gate2)
            waves,amount,overlap=predict(data,idx,alt,frame,weights,heads)
            applied=u.at(data["allow"],alt)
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
            ref=u.at(data["pair"],alt)
            measured=s.geometry(clean[i:i+len(y)].cuda(),ref,waves[:,2],waves[:,:10])
            if not bool(measured.isfinite().all()):
                raise ValueError("Invalid geometry")
            target=reference[i:i+len(y),None]
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:4]),1)==target,result[:,4:]==target,
                idx,enabled,use,amount,measured,alt,applied,overlap)))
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
        heads=rr.dd.frozen(project,side),rr.load_phase(project,side),pc.load_fields(project,side)
        y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        states=weak.stages(*stack[:2],y)[2]
        test=c.predict_fields(states,states[:,2],heads[2])
        if not torch.isfinite(test).all():
            raise ValueError("Invalid no-query moment estimates")
        print(TAG+"_NO_QUERY_PASS",side,flush=True)
    batch=48 if side=="wisig" else 24
    gate2=pc.load_gate(project,side)
    frozen=time.perf_counter()-started
    print(TAG+"_FROZEN",side,frozen,flush=True)
    groups=a.panels(project,side)
    parent=f.load_parent(project,side)
    models=old.p.comparator(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,weights,models,reader,control,batch,risk,gate2,heads)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=0,gate_fit=960,cross=pc.CROSS_RUN,seed=SEED,
        tangent=rr.PARENT,phase=rr.PHASE,offsets=[float(row[-1]) for row in gate2],primary=PRIMARY,hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,
        train_seconds=frozen,elapsed_seconds=time.perf_counter()-started,peak_bytes=torch.cuda.max_memory_allocated(),
        claim="Exposed 2103 U replay. Signed cross-fit interventions and cached same-side 2053 gate teacher. Classifier remains frozen."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing role contrast outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
