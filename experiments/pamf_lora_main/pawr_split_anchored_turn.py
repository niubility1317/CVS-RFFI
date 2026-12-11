"""Retain useful native edits while turning toward independently trained component directions."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import pawr_split_component_transfer as component


route,mix,native,q=component.route,component.mix,component.native,component.q
DOSE,RATES=component.DOSE,component.RATES
SEED,BRANCH_STEPS,ROUTE_STEPS=2026121773,700,2600
PARENT="20261212-phase1-pawr-component-transfer-lora-wisig-s2026121763-r01"
OPTIONS=("split","paired","small_a","small_b","refined_small_a","refined_small_b",
         "paired_mid_a","paired_mid_b","full_a","full_b","window_turn")
READOUTS=(*OPTIONS,"rank","dual_risk","guarded")
SMALL,MIDDLE=math.radians(18),math.radians(34)


def decoupled_loss(y,first,final,targets,base_first,base_final,clean,*,early,side):
    loss=component.component_loss(y,first,final,targets,base_first,base_final,clean,early=early,side=side)
    width=32 if side=="wisig" else 128
    edit=(first-base_first) if early else (final-base_final)
    part=targets[:,0 if early else 1]
    other=targets[:,1 if early else 0]
    x,e,d,o=(a.reshape(len(y),-1).unflatten(-1,(-1,width)) for a in (y,edit,part,other))
    level=q.eq.power(x).clamp_min(1e-7).sqrt()
    toward=q.eq.unit_direction(d)
    other=o/level[...,None]
    magnitude=q.eq.power(toward)
    projected=mix.correlations(other,toward)/magnitude.clamp_min(1e-12)
    exclusive=other-projected[...,None]*toward
    exclude=component.local_unit(exclusive,.032)
    leakage=mix.correlations(e/level[...,None],exclude).square()
    return loss+18.*(leakage*(~clean[:,None])).mean()


def previous_components(project,side,threshold,raw_cut):
    data=torch.load(project/"runs"/PARENT/side/"component-transfer.pt",map_location="cpu",weights_only=True)
    if (data["side"]!=side or data["parent"]!=route.PARENT or data["dose"]!=DOSE or
            tuple(data["names"])!=component.NAMES or not torch.equal(data["threshold"],threshold)
            or not torch.equal(data["clean_cut"],raw_cut)):
        raise ValueError("Expected the registered same-source component model and dose")
    model=mix.adapters()
    model.load_state_dict(data["adapter"],strict=True)
    return model.eval().requires_grad_(False)


def turn(anchor,proposal,limit):
    """Rotate in a real IQ plane and cap the angular change per window."""
    start=q.eq.unit_direction(anchor)
    target=q.eq.unit_direction(proposal)
    cosine=mix.correlations(start,target).clamp(-1.,1.)
    aside=target-cosine[...,None]*start
    valid=q.eq.power(aside)>1e-12
    valid=valid&(q.eq.power(proposal)>1e-14)&(q.eq.power(anchor)>1e-14)
    angle=cosine.acos().clamp_max(limit)
    tangent=q.eq.unit_direction(aside)
    out=angle.cos()[...,None]*start+angle.sin()[...,None]*tangent
    return torch.where(valid[...,None],out,start)


def role_components(y,ref,h,width,traces):
    end,first=traces
    early=first[:,1]-first[:,0]
    late=end[:,2]-end[:,0]
    shape=component.into_reference(early,y,ref,h,width,adjoint=True)
    noise=component.into_reference(late,y,ref,h,width,adjoint=True)
    return shape,noise


def pair_roles(shape,noise):
    ds,gs=shape.unbind(1)
    dn,gn=noise.unbind(1)
    return component.pack_pair(ds,gn),component.pack_pair(dn,gs)


def component_controls(a,b):
    """Two same-angle joint directions with one refinement reverted."""
    return (component.pack_pair(a[:,1],b[:,2])[:,0],
            component.pack_pair(b[:,1],a[:,2])[:,0])


def local_turn(y,choices,h,error):
    # Rank changes within the window using the operator fitted on its complementary grid.
    width=choices.shape[-1]
    scale=DOSE*q.eq.power(y.unflatten(-1,(-1,width))).sqrt()
    probes=q.eq.unit_direction(choices[:,:,0]).transpose(1,2)*scale[:,:,None,None]
    mapped=mix.linear_measurement(probes.unsqueeze(3),h.unflatten(1,(-1,width))).squeeze(3)
    residual=error.unflatten(-1,(-1,width))
    score=(2.*(mapped*residual[:,:,None].conj()).real-mapped.abs().square()).mean(-1)
    selected=score.argmax(2)
    select=selected[:,None,None,:,None].expand(-1,1,choices.shape[2],-1,width)
    return choices.gather(1,select).squeeze(1)


@torch.no_grad()
def observe(y,state,reference_model,paired,previous,refined,threshold):
    old,former,new=native.trace_variants(state[0],y,(reference_model,previous,refined))
    end,mid=old
    refs,menu,_,_,support,a,cl=q.observe(y,lambda _: (end[:,0],mid[:,0]),*state[1:])
    ref=refs[:,1]
    width=y.shape[-1]//support.shape[1]
    (original,_),(basis,enabled)=mix.stage_basis(y,ref,end,mid,width)
    f,g,gram,grad,_=mix.features(y,ref,basis,enabled)
    parent,_=mix.branch_proposals(original,basis,(f,g,gram,grad),paired)
    from_pair=parent[:,(3,4,5)]
    split=(menu[:,(2,0,1)]-ref[:,None]).unflatten(-1,(-1,width))
    h,error,_=q.cg.cross.crossfit(y,ref,width)
    first_a,first_b=pair_roles(*role_components(y,ref,h,width,former))
    later_a,later_b=pair_roles(*role_components(y,ref,h,width,new))
    small_a,small_b=turn(split,first_a,SMALL),turn(split,first_b,SMALL)
    refine_a,refine_b=turn(split,later_a,SMALL),turn(split,later_b,SMALL)
    window=local_turn(y,torch.stack((split,refine_a,refine_b),1),h,error)
    options=(split,from_pair,small_a,small_b,refine_a,refine_b,turn(from_pair,later_a,MIDDLE),
             turn(from_pair,later_b,MIDDLE),later_a,later_b,window)
    controls=(*component_controls(first_a,later_a),*component_controls(first_b,later_b))
    revert=tuple(turn(split[:,0],d,SMALL)[:,None].expand(-1,3,-1,-1) for d in controls)
    wave,shared,_=component.render(y,ref,torch.stack((*options,*revert),1),support)
    presented=wave[:,:len(OPTIONS)]
    controls=wave[:,len(OPTIONS):,0]
    features,context=route.describe(y,ref,presented,shared,a[:,1],cl,threshold,width,arms=(0,1,2))
    return refs,presented,controls,features,context,shared,a[:,1],cl


def training_roles(project,side):
    excluded=tuple(((450,450),s) for s in (mix.local.SEED,mix.SEED,route.SEED,component.SEED))
    bank,fit,tune,held,panels=native.partition_roles(project,side,hold_seed=SEED,additional_exclusions=excluded)
    cg=q.cg
    before=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),(cg.profile.SIZES,cg.profile.SEED))
    extra,(rows,)=q.ratio.adoption.source(project,side,sizes=cg.SIZES,seed=cg.SEED,
        exclude_adoption=True,exclude_partitions=before,selected_roles=(0,))
    order=fit[np.random.default_rng(native.SEED).permutation(len(fit))]
    branch_rows=order[:900]
    if len(rows)!=1200 or len(tune)!=360 or len(order)!=1800:
        raise ValueError("Expected the exact existing 1579 and 1589 source roles")
    core=np.concatenate((fit,tune))
    extra_ids=set(extra["physical_u_rows"][rows].tolist())
    old_ids=set(bank["physical_u_rows"][core].tolist())
    held_ids=set(held["physical_u_rows"][np.concatenate(panels)].tolist())
    if extra_ids&(old_ids|held_ids) or old_ids&held_ids:
        raise ValueError("Routing roles overlap the later branch pools or held physical packets")
    train={key:torch.cat((bank[key],extra[key])) if torch.is_tensor(bank[key])
           else np.concatenate((bank[key],extra[key])) for key in ("clean","physical_u_rows","source_group_rows")}
    fit_rows=np.concatenate((order[1500:],len(bank["clean"])+rows))
    return bank,branch_rows,train,fit_rows,tune,held,panels


@torch.no_grad()
def collect(project,side,state,reference_model,paired,previous,refined,reader,bank,rows,batch,threshold,role):
    clean=bank["clean"][rows.tolist()]
    pseudo=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    if role=="hold":
        pa,amp,dose,limit=q.compact.teacher(project,side)
    panes=[]
    for view,packets in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        if role=="fit" and view==0:
            continue
        parts=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            refs,waves,control,f,g,s,a,cl=observe(y,state,reference_model,paired,previous,refined,threshold)
            iq=waves.flatten(1,2)
            if role=="hold":
                baseline=refs[:,2 if side=="wisig" else 3]
                fixed=q.compact.forward(pa,amp,dose,limit,y)
                iq=torch.cat((torch.stack((y,refs[:,1],baseline,fixed),1),iq,control),1)
            logits=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            expected=pseudo[i:i+len(y)]
            hit=logits.argmax(2)==expected[:,None]
            margin=q.cg.fusion.stage.target_margin(logits,expected)
            if not bool(margin.isfinite().all() and g.isfinite().all()):
                raise ValueError("Invalid held or source fit action evidence")
            parts.append(tuple(v.cpu() for v in (f,g,s,a,cl,hit,margin)))
        panes.append(tuple(torch.cat(x) for x in zip(*parts,strict=True)))
        print("PAWR_ANCHORED_TURN_CACHE",side,role,view,len(rows),flush=True)
    return panes


@torch.no_grad()
def forecast(model,pane,batch):
    f,g,s,*_=pane
    z=torch.cat([model(x.cuda().float(),c.cuda(),m.cuda()).cpu()
                 for x,c,m in zip(f.split(batch),g.split(batch),s.split(batch),strict=True)])
    good,bad=(z[...,:2]-z.new_tensor(route.WEIGHTS).log()).sigmoid().unbind(-1)
    plain=good-1.4*bad+.08*z[...,2]
    dual=good-1.8*bad+.065*z[...,2]+.115*z[...,3:5].amin(-1)
    plain[:,0]=0.
    dual[:,0]=0.
    return plain,dual


def tune(model,panes,batch,threshold):
    values,changes=[],[]
    for p in panes[1:]:
        _,_,s,a,_,hit,_=p
        scores=forecast(model,p,batch)[1]
        merit,action=scores[:,1:].max(1)
        use=s.any(1)&(a>threshold[-1])
        known=hit.unflatten(1,(len(OPTIONS),3))[:,:,0]
        repaired=known[torch.arange(len(hit)),action+1]
        values.append(merit[use])
        changes.append(repaired[use].long()-known[use,0].long())
    v,d=torch.cat(values),torch.cat(changes)
    if not len(v) or not bool(v.isfinite().all()):
        raise ValueError("No supported source calibration evidence")
    cuts=torch.cat((v.quantile(torch.tensor([.25,.5,.75,.90])).clamp_min(0.),
                    v.new_tensor([0.]),(v.max()+.001).clamp_min(0.).reshape(1)))
    best=None
    for cut in cuts.unique(sorted=True):
        choose=v>cut
        win=int((choose&(d>0)).sum())
        harm=int((choose&(d<0)).sum())
        key=(win-1.65*harm,-harm,int(choose.sum()))
        if best is None or key>best[0]:
            best=key,dict(cut=float(cut),repairs=win,harms=harm,used=int(choose.sum()),eligible=len(v))
    return best[1]


def summarize(pane,model,batch,threshold,clean_cut,cal):
    _,_,s,a,cl,hit,_=pane
    raw,ref,native_hit,pawr=hit[:,:4].T
    boundary=4+3*len(OPTIONS)
    both,dura,gain=hit[:,4:boundary].unflatten(1,(len(OPTIONS),3)).unbind(2)
    controls=hit[:,boundary:]
    rank,dual=forecast(model,pane,batch)
    merit,alternate=dual[:,1:].max(1)
    ids=torch.arange(len(hit))
    split_choice=torch.zeros_like(ids)
    guarded=torch.where(merit>cal["cut"],alternate+1,split_choice)
    choices=tuple(split_choice+i for i in range(len(OPTIONS)))+(rank.argmax(1),dual.argmax(1),guarded)
    split,paired=both[:,0],both[:,1]
    supported=s.any(1)
    every=torch.ones_like(supported)
    cmp=q.ratio.residual.fixed.robust.compare
    found=(~split)&supported&both.any(1)
    existing=(~ref)&both[:,:2].any(1)&supported
    extras=(~ref)&both[:,2:].any(1)&~existing&supported
    only=extras&~(dura.any(1)|gain.any(1))
    both_refinements=(~ref)&supported&~(both[:,:4].any(1)|dura.any(1)|gain.any(1))&(
        (both[:,4]&~controls[:,:2].any(1))|(both[:,5]&~controls[:,2:].any(1)))
    result=dict(rows=len(hit),native=int(native_hit.sum()),pawr=int(pawr.sum()),ref=int(ref.sum()),
        support=int(supported.sum()),windows=int(s.sum()),old_oracle=int(existing.sum()),
        new_oracle=int(extras.sum()),exclusive=int(only.sum()),
        both_refinements=int(both_refinements.sum()),coverage={})
    for i,rate in enumerate(RATES):
        result["coverage"][str(rate)]=page={}
        fallback=torch.where(cl>=clean_cut,raw,ref)
        for cover,write in (("fixed",supported&(a>threshold[i])),("matched",q.stage.ranked_write(supported,a,rate))):
            detail=page[cover]=dict(writes=int(write.sum()),oracle_vs_split=int((write&found).sum()),
                new_oracle=int((write&extras).sum()),readouts={},refinements={})
            for name,action in zip(READOUTS,choices,strict=True):
                y=both[ids,action]
                output=torch.where(write,y,fallback)
                detail["readouts"][name]=dict(vs_native=cmp(output,native_hit,every),vs_pawr=cmp(output,pawr,every),
                    vs_ref=cmp(y,ref,write),vs_split=cmp(y,split,write),vs_paired=cmp(y,paired,write),
                    vs_dura=cmp(y,dura[ids,action],write),vs_gain=cmp(y,gain[ids,action],write),
                    missed=int((write&found&~y).sum()),counts=torch.bincount(action[write],minlength=len(OPTIONS)).tolist())
            for j,option in enumerate(("refined_small_a","refined_small_b")):
                i_new=OPTIONS.index(option)
                i_old=OPTIONS.index(("small_a","small_b")[j])
                detail["refinements"][option]=dict(vs_original=cmp(both[:,i_new],both[:,i_old],write),
                    upgrade_dura=cmp(both[:,i_new],controls[:,2*j],write),
                    upgrade_gain=cmp(both[:,i_new],controls[:,2*j+1],write))
    return result


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,seed_model=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,seed_model,reader,side)
    state=(paths,seed_model,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
        q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    reference_model,paired,threshold,clean_cut=route.parent_models(project,side)
    previous=previous_components(project,side,threshold,clean_cut)
    torch.manual_seed(SEED)
    refined=route.refined(previous)
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
        (p,m),(n,t)=native.trace_variants(paths,y,(previous,refined))
        torch.testing.assert_close(p,n,rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(m,t,rtol=3e-5,atol=3e-6)
        _,wave,control,f,g,s,*_=observe(y,state,reference_model,paired,previous,refined,threshold)
        output=route.Route().cuda()(f.float(),g,s)
        if wave.shape!=(2,len(OPTIONS),3,y.shape[-1]) or control.shape!=(2,4,y.shape[-1]) or not bool(output.isfinite().all()):
            raise ValueError("Unexpected real-checkpoint anchored turn candidates")
    print("PAWR_ANCHORED_TURN_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,branch_rows,fit_bank,fit_rows,cal_rows,held,panels=training_roles(project,side)
    losses=native.train(paths,refined,component.branch_cache(paths,bank,branch_rows,batch,side,seed=SEED),side,
                        objective=decoupled_loss,steps=BRANCH_STEPS,seed=SEED)
    refined.eval().requires_grad_(False)
    args=(project,side,state,reference_model,paired,previous,refined,reader)
    training=collect(*args,fit_bank,fit_rows,batch,threshold,"fit")
    model,_=route.fit_head(training,float(threshold[-1]),side,option_count=len(OPTIONS),seed=SEED,steps=ROUTE_STEPS)
    del training
    cal=tune(model,collect(*args,bank,cal_rows,batch,threshold,"tune"),batch,threshold)
    q.compact.save(out/"anchored-turn.pt",dict(side=side,parent=PARENT,dose=DOSE,options=OPTIONS,
        adapter=refined.state_dict(),route=model.state_dict(),tuning=cal,threshold=threshold,clean_cut=clean_cut))
    results=[[summarize(p,model,batch,threshold,clean_cut,cal) for p in collect(*args,held,r,batch,threshold,"hold")]
             for r in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,component_parent=PARENT,branch_fit=len(branch_rows),
        route_fit=len(fit_rows),tune=len(cal_rows),hold=[len(r) for r in panels],dose=DOSE,options=OPTIONS,
        readouts=READOUTS,branch_losses=losses,tuning=cal,panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Source-U only. Disjoint 1579 and 1589 fit roles, and separate holdouts. LoRa repeats exposed holds."))
    print("PAWR_ANCHORED_TURN_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
