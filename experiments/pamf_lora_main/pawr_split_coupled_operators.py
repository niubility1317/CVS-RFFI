"""Compose independent time-stage and spectral-band innovations without sharing either branch's inference state."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_phase_cycle as pc
from . import pawr_split_residual_roles as rr

c,z,old,a,t,u,r,f,q,weak,s=pc.c,pc.z,pc.old,pc.a,pc.t,pc.u,pc.r,pc.f,pc.q,pc.weak,pc.s
window,rms,dot,norm=c.window,c.rms,c.dot,c.norm
TAG="PAWR_COUPLED_OPERATORS"
PARENT=c.PARENT
SEED=2026122203
PRIMARY="cooperate"
NAMES=("cooperate","base_only","center","pair","sum","other","phase","phase_other","old_policy","reverse",
       "coarse","wider","small_self","rotate_d","rotate_g","only_d","only_g","natural_d","natural_g",
       "endpoint_d","endpoint_g","matched_axis_d","matched_axis_g","separate_d","separate_g",
       "phase_d","phase_g","phase_whole_d","phase_whole_g","direct","direct_d","direct_g",
       "swap","joint_new","recomputed_d","recomputed_g","root_d","root_g")


def offers(states,ref,axis,frame,weights,tangent,phase_net,cross):
    # Time path: 2123 local and contextual fits, with a shared-input projection subtracted.
    values=z.fields(states,ref,axis.flatten(1),frame,weights,tangent)[0]
    angular=[rr.peer_field(*fields.unbind(1)) for fields in values.unbind(1)]
    # Keep ONLY the independently fitted coefficients of 2173. Its conditional pass is not used.
    atoms,size,inputs=c.coordinates(states,ref)
    inv,_=c.normal_equations(atoms)
    bands=[]
    for b in (0,1):
        predictions=[head(inputs[b]) for head in cross[b][:2]]
        mean,sd=[(x+y)/2 for x,y in zip(*predictions,strict=True)]
        weights0=c.coefficients(inv[:,:,b],(mean,sd))
        response=(atoms[:,:,b]*weights0[...,None]).sum(2)*size[...,None]
        amp=rms(axis)
        # Limit the relative magnitude to 0.8, retaining the signed component along the anchor.
        bands.append(response*(.8/(rms(response).square()+(.8*amp).square()).sqrt().clamp_min(1e-7))[...,None])
    phase=rr.phase_field(states,ref+axis.flatten(1),axis,phase_net)
    return torch.stack((angular[0],bands[1],phase,angular[1],bands[0]),1)


def scale_parts(axis,primary,secondary,phase):
    size=axis.abs().square().mean(-1).sqrt()
    components=torch.stack((axis,primary*size[...,None],secondary*size[...,None],phase*size[...,None]),1)
    total=components.sum(1)
    level=total.abs().square().mean(-1).sqrt()
    factor=(size/level.clamp_min(1e-8))[:,None,:,None]
    return components*factor


def contribution(axis,fields,idx):
    d,g,p,g_alt,d_alt=fields.unbind(1)
    pair=torch.stack((d,g),1)
    anchor=u.at(pair,idx)
    other=u.at(pair,1-idx)
    # Either arm can supply the base. Remove redundant self information and fit only the new direction.
    xa=rr.project(anchor,axis)
    xb=rr.project(other,axis)
    reliability=dot(norm(xa),norm(xb)).clamp(0.,1.)
    orthogonal=rr.project(xa,xb)
    extra=orthogonal*reliability[...,None]
    zero=torch.zeros_like(axis)
    base,add,peer,_=scale_parts(axis,extra,other,zero).unbind(1)
    main=base+add+peer
    self_step=base+add
    tone,aa,bb,slow=scale_parts(axis,extra,other,p).unbind(1)
    where=idx[:,None,None]==0
    dpart=torch.where(where,self_step,peer)
    gpart=torch.where(where,peer,self_step)
    dnew=torch.where(where,add,peer)
    gnew=torch.where(where,peer,add)
    dp=torch.where(where,tone+aa,bb)
    gp=torch.where(where,bb,tone+aa)
    def compose(x,y,phase=zero):
        return scale_parts(axis,x,y,phase).sum(1)
    keep_d=c.preserve(dpart,axis)
    keep_g=c.preserve(gpart,axis)
    alternate=torch.stack((d_alt,g_alt),1)
    flipped=u.at(alternate,1-idx)
    table=dict(cooperate=main,sum=compose(d,g),other=compose(zero,other),phase=tone+aa+bb+slow,
        phase_other=compose(zero,other,p),reverse=compose(extra,-other),coarse=compose(extra*.5,other*.5),
        wider=2*main,small_self=compose(.25*anchor,other),rotate_d=compose(-d,g),rotate_g=compose(d,-g),
        only_d=c.preserve(main-gnew,axis),only_g=c.preserve(main-dnew,axis),
        natural_d=main-gnew,natural_g=main-dnew,matched_axis_d=keep_d,matched_axis_g=keep_g,
        separate_d=compose(d,zero),separate_g=compose(zero,g),
        phase_d=c.preserve(dp+slow,axis),phase_g=c.preserve(gp+slow,axis),
        direct=c.preserve(d+g,axis),direct_d=c.preserve(d,axis),direct_g=c.preserve(g,axis),
        swap=compose(zero,flipped),joint_new=c.preserve(dnew+gnew,axis),
        recomputed_d=torch.where(where,axis,compose(d,zero)),recomputed_g=torch.where(where,compose(zero,g),axis))
    for name in ("cooperate","only_d","only_g","matched_axis_d","matched_axis_g","phase","phase_d","phase_g"):
        if (rms(table[name])-rms(axis)).abs().amax()>7e-6:
            raise ValueError("Window budget mismatch "+name)
    return table,torch.stack((dnew,gnew),1),reliability


@torch.no_grad()
def predict(data,prior,idx,frame,weights,heads):
    pair,starts=data["pair"],data["menu"][:,:,2]
    banks=[]
    ends=[]
    phase=[]
    for b in (0,1):
        base=pair[:,b]
        axis=window(starts[:,b]-base)
        updates=offers(data["t"],base,axis,frame,weights,*heads)
        banks.append(updates)
        d=updates[:,b]
        zero=torch.zeros_like(d)
        ends.append(base+scale_parts(axis,d,zero,zero).sum(1).flatten(1))
        phase.append(base+scale_parts(axis,d,zero,updates[:,2]).sum(1).flatten(1))
    all_offers=torch.stack(banks,1)
    ref=u.at(pair,idx)
    axis=window(u.at(starts,idx)-ref)
    steps,parts,trust=contribution(axis,u.at(all_offers,idx),idx)
    terms={name:ref+v.flatten(1) for name,v in steps.items()}
    original=u.at(pair,prior)
    old_step=contribution(window(u.at(starts,prior)-original),u.at(all_offers,prior),prior)[0]["cooperate"]
    terms.update(base_only=u.at(starts,prior),center=u.at(starts,idx),pair=ref,
                 old_policy=original+old_step.flatten(1),endpoint_d=ends[0],endpoint_g=ends[1],
                 root_d=starts[:,0],root_g=starts[:,1],
                 phase_whole_d=phase[0],phase_whole_g=phase[1])
    table=torch.stack([terms[k] for k in NAMES],1)
    if not torch.isfinite(table).all():
        raise ValueError("Invalid coupled waveform")
    return table,rms(parts.flatten(-2))/rms(ref)[:,None].clamp_min(1e-7),trust.mean(1)


def summary(panes,side):
    base,choices,orig,eligible,old_use,amount,geo,idx,use,trust,orbit_move=(torch.stack(v) for v in zip(*panes,strict=True))
    d,g,pawr,guard,previous,root_d,root_g=base.unbind(2)
    native=d if side=="wisig" else g
    waves=dict(zip(NAMES,choices.unbind(2),strict=True))
    if not (torch.equal(waves["base_only"],guard) and torch.equal(waves["root_d"],root_d) and torch.equal(waves["root_g"],root_g)):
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
        direct=[cmp(waves["direct"],waves["direct_"+k]) for k in ("g","d")],
        supplemental=[cmp(main,torch.where(idx!=b,waves["only_"+suffix],main))
                      for b,suffix in enumerate(("g","d"))],
        exclusive=int((main&~both).sum()),joint_loss=int((~main&both).sum()),
        center_usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
        switched=int(((orig!=idx)&eligible).sum()),cycle_movement=orbit_move[eligible].double().sum(0).tolist(),
        axis=remove("matched_axis_"),recompute=remove("recomputed_"),
        sum_matched=[cmp(waves["sum"],waves["separate_"+k]) for k in ("g","d")],
        phase_matched=[cmp(waves["phase"],waves["phase_"+k]) for k in ("g","d")],
        phase_whole=[cmp(waves["phase"],waves["phase_whole_"+k]) for k in ("g","d")],
        phase_change=cmp(waves["phase"],main),center_change=cmp(main,waves["old_policy"]),
        beyond_center=cmp(main,waves["center"]),agree_total=float(trust[use].double().sum()),
        offdiag=int((main&~waves["separate_d"]&~waves["separate_g"]&~waves["center"]).sum()),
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
            waves,amount,trust=predict(data,idx,alt,frame,weights,heads)
            applied=u.at(data["allow"],alt)
            # Recompute phase-ensemble motion because the 2193 aggregate accidentally reused a local variable.
            avg=pc.cycle(stack,y,data["t"])[:,:,:,1].mean(1)
            move=rms(avg-data["pair"])/rms(data["pair"]).clamp_min(1e-7)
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
                idx,enabled,use,amount,measured,alt,applied,trust,move)))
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
        test=offers(states,states[:,2],.003*window(states[:,2]),frame,weights,*heads)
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
        claim="Exposed 2103 U replay. Two independent same-domain corrections and cached same-side 2053 gate teacher. Classifier remains frozen."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing coupled field outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
