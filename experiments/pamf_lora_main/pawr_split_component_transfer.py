"""Learn two independent kinds of IQ innovation and audit their exact source counterparts."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import pawr_split_residual_route as route


mix, native, q = route.mix, route.native, route.q
SEED, STEPS = 2026121763, 1350
DOSE, RATES = route.DOSE, route.RATES
NAMES = ("split","paired_parent","dura_shape_gain_noise","dura_noise_gain_shape",
         "shape_noise_blend")
AUDITS = ("trace_gain_delay","trace_adjoint")
ARMS = ("joint","dura","gain")
READOUTS = (*NAMES,"physical_choice")


@torch.no_grad()
def synthetic_components(x,seed,view):
    """Independent additive and convolutive augmentation from the legal clean source role."""
    rng=torch.Generator(device=x.device).manual_seed(seed)
    real=lambda *shape:torch.rand(shape,generator=rng,device=x.device)*2.-1.
    random=lambda:torch.randn(x.shape,generator=rng,device=x.device,dtype=x.dtype)
    length=x.shape[-1]
    time=torch.linspace(-1.,1.,length,device=x.device)[None]
    phase=real(len(x),1)*time*(.43 if view==1 else 1.12)+.18*real(len(x),1)*time.square()
    delayed=F.pad(x,(2,2)).unfold(-1,length,1)[:,(0,1,3,4)]
    a=torch.complex(real(len(x),4),real(len(x),4))
    tap=torch.sum(delayed*a[:,:,None],1)*(.09 if view==1 else .17)
    effect=(1.+.12*real(len(x),1)*time)*torch.exp(1j*phase)*(x+tap)
    effect=effect+.028*torch.complex(real(len(x),1),real(len(x),1))*x.conj()
    level=q.eq.power(x).clamp_min(1e-8).sqrt()
    # Preserve the packet gauge of the unperturbed source.
    corr=(effect*x.conj()).mean(-1,keepdim=True)
    effect=effect*corr.conj()/corr.abs().clamp_min(1e-7)
    effect=effect*(level/q.eq.power(effect).clamp_min(1e-8).sqrt())[:,None]
    n=random()
    n=.86*n+.31*F.pad(n[:,:-1],(1,0))+.13*F.pad(n[:,1:],(0,1))
    strength=(.11 if view==1 else .23)*torch.exp(.98*real(len(x),1))
    n=n*(strength*level[:,None]/q.eq.power(n).clamp_min(1e-8).sqrt()[:,None])
    y=effect+n
    return y,torch.stack((x-effect,effect-y),1)


@torch.no_grad()
def branch_cache(paths,bank,rows,batch,side,*,seed=SEED):
    clean=bank["clean"][rows.tolist()]
    d,g=[],[]
    for view in range(3):
        for i in range(0,len(rows),batch):
            x=clean[i:i+batch].cuda()
            y,truth=(x,torch.zeros_like(x[:,None]).expand(-1,2,-1)) if view==0 else synthetic_components(
                x,seed+100_003*view+i,view)
            observed,mid,rot,rms,innovation=native.gain_input(paths,y)
            gt=truth.unflatten(-1,observed.shape[-2:])*rot[:,None].conj()/rms[:,None]
            g0,g1=native.gain_branch(observed,mid,innovation)
            clean_flag=torch.full((len(y),),view==0,dtype=torch.bool,device=y.device)
            g.append(tuple(z.cpu() for z in (observed,mid,gt,g0,g1,clean_flag)))
            if y.shape[-1]==256:
                dx,dt=y,truth
            else:
                offsets=(torch.arange(i,i+len(y),device=y.device)+view)%4
                pick=offsets[:,None,None,None].expand(-1,8,1,256)
                dx=observed.unflatten(-1,(4,256)).gather(2,pick).reshape(-1,256)
                index=pick[:,None].expand(-1,2,-1,-1,-1)
                dt=gt.unflatten(-1,(4,256)).gather(3,index).squeeze(3).transpose(1,2).reshape(-1,2,256)
            coarse,action,var=native.dura_input(paths.dura,dx)
            d0,d1=native.dura_branch(paths.dura,dx,coarse,action,var)
            flags=clean_flag.repeat_interleave(len(dx)//len(y))
            d.append(tuple(z.cpu() for z in (dx,coarse,action.kernel,action.main,action.image,var,dt,d0,d1,flags)))
        print("PAWR_COMPONENT_PAIR_CACHE",side,view,len(rows),flush=True)
    return tuple(tuple(torch.cat(v) for v in zip(*p,strict=True)) for p in (d,g))


def component_loss(y,first,final,targets,base_first,base_final,clean,*,early,side):
    width=32 if side=="wisig" else 128
    change=(first-base_first) if early else (final-base_final)
    target=targets[:,0 if early else 1]
    x,err,obj=(v.reshape(len(y),-1).unflatten(-1,(-1,width)) for v in (y,change,target))
    level=q.eq.power(x).clamp_min(1e-7).sqrt()
    effect=err/level[...,None]
    goal=obj/level[...,None]
    unit=local_unit(effect,.028)
    desired=local_unit(goal,.025)
    gain=mix.correlations(unit,desired)
    useful=~clean[:,None] & (q.eq.power(goal)>.0002)
    weight=useful*goal.abs().square().mean(-1).sqrt().clamp(0.,.5)
    direction=-(gain*weight).sum()/weight.sum().clamp_min(1)
    cross=mix.correlations(effect,desired)
    orthogonal=q.eq.power(effect-cross[...,None]*desired)
    optimum=desired*DOSE
    target_loss=(q.eq.power(effect-optimum)*useful).sum()/useful.sum().clamp_min(1)
    restraint=(q.eq.power(effect)*torch.where(clean[:,None],70.,1.2)).mean()
    return direction+4.*target_loss+14.*orthogonal.mean()+restraint


def local_unit(value,epsilon):
    return value/(q.eq.power(value).clamp_min(epsilon**2).sqrt()[...,None])


@torch.no_grad()
def trace_views(project,side,bank,rows):
    """Replay the same source-U observation seed and keep its no-noise counterfactual."""
    prev=q.prior.prev
    replay=prev.replay
    clean=bank["clean"][rows.tolist()]
    packets=[np.asarray(z.tolist(),dtype=np.complex64) for z in clean]
    first=np.random.default_rng(prev.SEED).permutation(np.resize(np.arange(3),len(rows)))
    simulator=replay.archive_channel(project/"releases"/replay.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py") if side=="wisig" else None
    yield clean,clean,clean
    for offset in (1,4):
        observed,noiseless=[],[]
        for j,(packet,i) in enumerate(zip(packets,rows.tolist(),strict=True)):
            env=q.dual.bench.SCENES[first[j]+offset]
            session=f"source-u-{int(bank['source_group_rows'][i])}"
            identity=int(bank["physical_u_rows"][i])
            if side=="wisig":
                y,s=replay.replay_wisig(packet,session,"fit",f"route-u-{identity}",env,simulator)
            else:
                y,s=replay.replay_lora(packet,session,int(i)+10_000_000,env)
            observed.append(np.asarray(y,dtype=np.complex64))
            noiseless.append(np.asarray(s,dtype=np.complex64))
        yield (q.dual.io.arr_tensor(np.stack(observed),"cpu"),q.dual.io.arr_tensor(np.stack(noiseless),"cpu"),clean)


def shifted_columns(value,width):
    padded=F.pad(value,(2,2))
    return padded.unfold(-1,value.shape[-1],1).unflatten(-1,(-1,width))


def align(deltas, from_iq, to_iq, width):
    """Apply one complementary-window lag/complex gain to every component."""
    cols=shifted_columns(from_iq,width)
    ref=to_iq.unflatten(-1,(-1,width))
    even=torch.arange(ref.shape[-2],device=ref.device).remainder(2).eq(0)
    folds=torch.stack((even,~even)).T.to(dtype=ref.real.dtype)
    dot=(cols.conj()*ref[:,None]).sum(-1) @ folds.to(dtype=cols.dtype)
    rms=cols.abs().square().sum(-1) @ folds
    ref_rms=ref.abs().square().sum(-1) @ folds
    score=dot.abs()/(rms*ref_rms[:,None]).clamp_min(1e-8).sqrt()
    selection=(score-score.new_tensor((.014,.007,0.,.007,.014))[None,:,None]).argmax(1,keepdim=True)
    phase=(dot/rms.clamp_min(1e-8)).gather(1,selection).squeeze(1)
    idx=selection.squeeze(1)[:,even.long()]
    columns=shifted_columns(deltas,width)
    at=idx[:,None,None,:,None].expand(-1,deltas.shape[1],1,-1,width)
    return columns.gather(2,at).squeeze(2)*phase[:,None,even.long(),None]


def into_reference(deltas,y,ref,h,width,*,adjoint=False):
    if adjoint:
        rows,components,length=deltas.shape
        response=h[:,None].expand(-1,components,-1,-1).reshape(rows*components,length,-1)
        mapped=q.cg.cross.adjoint(deltas.flatten(0,1),response)
        return mapped.reshape(rows,components,-1,width)
    return align(deltas,y,ref,width)


def pack_pair(dura,gain):
    return torch.stack((q.eq.unit_direction(dura)+q.eq.unit_direction(gain),dura,gain),1)


def exact_components(clean,noiseless,y,ref,h,width,adjoint):
    aligned=align(clean[:,None],clean,noiseless,width).squeeze(1).flatten(-2)
    traces=torch.stack((aligned-noiseless,noiseless-y),1)
    shape,noise=into_reference(traces,y,ref,h,width,adjoint=adjoint).unbind(1)
    return pack_pair(shape,noise)


def render(y,ref,deltas,support):
    width=deltas.shape[-1]
    anchor=ref.unflatten(-1,(-1,width))
    norm=DOSE*q.eq.power(y.unflatten(-1,(-1,width))).sqrt()
    shift=q.eq.unit_direction(deltas)*norm[:,None,None,:,None]
    cap=q.eq.AMP_CAP*anchor.abs()+1e-8
    valid=(shift.abs()<=cap[:,None,None]).all(-1)&(q.eq.power(deltas)>1e-14)
    common=support&valid.all(2).all(1)
    wave=ref[:,None,None]+(shift*common[:,None,None,:,None]).flatten(-2)
    check_dose(y,ref,wave,common,norm)
    return wave,common,norm


def check_dose(y,ref,wave,common,norm):
    width=y.shape[-1]//common.shape[1]
    actual=q.eq.power((wave-ref[:,None,None]).unflatten(-1,(-1,width))).sqrt()
    level=q.eq.power(y).clamp_min(1e-8).sqrt()
    error=(actual-(norm*common)[:,None,None]).abs()/level[:,None,None,None]
    if not bool(wave.isfinite().all()) or error.amax()>1e-6:
        raise ValueError("Component candidate did not preserve write support or dose")


@torch.no_grad()
def observe(y,state,adapted,parent,paired_model):
    initial,mid=native.traces(state[0],parent,y)
    end,first=native.traces(state[0],adapted,y)
    refs,menu,_,_,s,a,cl=q.observe(y,lambda _: (initial[:,0],mid[:,0]),*state[1:])
    ref=refs[:,1]
    width=y.shape[-1]//s.shape[1]
    (o,_),(p,p_ok)=mix.stage_basis(y,ref,initial,mid,width)
    features,g,h_local,grad,_=mix.features(y,ref,p,p_ok)
    old,_=mix.branch_proposals(o,p,(features,g,h_local,grad),paired_model)
    previous=old[:,(3,4,5)]
    legacy=(menu[:,(2,0,1)]-ref[:,None]).unflatten(-1,(-1,width))
    h,received_error,_=q.cg.cross.crossfit(y,ref,width)
    early=first[:,1]-first[:,0]
    late=end[:,2]-end[:,0]
    ds,gs=into_reference(early,y,ref,h,width,adjoint=True).unbind(1)
    dn,gn=into_reference(late,y,ref,h,width,adjoint=True).unbind(1)
    comp_a,comp_b=pack_pair(ds,gn),pack_pair(dn,gs)
    # The deployment experiments share support without consulting trace components.
    blend=q.eq.unit_direction(previous)+q.eq.unit_direction(comp_a+comp_b)
    options=torch.stack((legacy,previous,comp_a,comp_b,blend),1)
    wave,common,norm=render(y,ref,options,s)
    corrections=(wave[:,:,0]-ref[:,None])
    response=(q.cg.cross.delays(corrections)*h[:,None]).sum(-1)
    merit=(2.*(response*received_error[:,None].conj()).real-response.abs().square()).mean(-1)
    route_choice=merit.argmax(1)
    return refs,wave,common,a[:,1],cl,norm,h,route_choice


@torch.no_grad()
def oracle_waves(y,ref,clean,noiseless,h,support,norm,fallback):
    width=y.shape[-1]//support.shape[1]
    oracle=torch.stack([exact_components(clean,noiseless,y,ref,h,width,adjoint=x) for x in (False,True)],1)
    anchor=ref.unflatten(-1,(-1,width))
    shift=q.eq.unit_direction(oracle)*norm[:,None,None,:,None]
    valid=(shift.abs()<=q.eq.AMP_CAP*anchor[:,None,None].abs()+1e-8).all(-1)&(q.eq.power(oracle)>1e-14)
    valid=valid.all(2)&support[:,None]
    legacy=(fallback-ref[:,None]).unflatten(-1,(-1,width))
    out=torch.where(valid[:,:,None,:,None],shift,legacy[:,None])*support[:,None,None,:,None]
    wave=ref[:,None,None]+out.flatten(-2)
    check_dose(y,ref,wave,support,norm)
    return wave,valid


def summarize(record,threshold,clean_cut):
    hit,s,a,clean,choice,oracle_fitted=record
    raw,ref,native_hit,pawr=hit[:,:4].T
    total=hit[:,4:].unflatten(1,(len(NAMES)+len(AUDITS),len(ARMS)))
    joint,dura,gain=total.unbind(2)
    n=len(NAMES)
    cmp=q.ratio.residual.fixed.robust.compare
    ids=torch.arange(len(hit))
    every=torch.ones_like(ref)
    eligible=s.any(1)
    old=joint[:,:2]
    old_right=old.any(1)
    learned=joint[:,2:n]
    actual_trace=oracle_fitted.any(2)
    truth=joint[:,n:]&actual_trace
    shape_trace=(dura[:,n:]&actual_trace).any(1)
    noise_trace=(gain[:,n:]&actual_trace).any(1)
    learn_only=learned.any(1)&~old_right
    true_only=truth.any(1)&~old_right&~learned.any(1)
    result=dict(rows=len(hit),native=int(native_hit.sum()),pawr=int(pawr.sum()),ref=int(ref.sum()),
        windows=int(s.sum()),support=int(eligible.sum()),
        trace_windows=oracle_fitted.sum((0,2)).tolist(),coverage={})
    for k,rate in enumerate(RATES):
        result["coverage"][str(rate)]=page={}
        for cover,write in (("fixed",eligible&(a>threshold[k])),("matched",q.stage.ranked_write(eligible,a,rate))):
            stay=torch.where(clean>=clean_cut,raw,ref)
            wrong=write&~ref
            block=page[cover]=dict(writes=int(write.sum()),methods={},oracle={})
            def scores(x,d,g,*,exact=False):
                output=torch.where(write,x,stay)
                names=("vs_shape_only","vs_noise_only") if exact else ("vs_dura","vs_gain")
                return dict(vs_ref=cmp(x,ref,write),vs_native=cmp(output,native_hit,every),
                    vs_pawr=cmp(output,pawr,every),vs_split=cmp(x,joint[:,0],write),vs_parent=cmp(x,joint[:,1],write)
                )|dict(zip(names,(cmp(x,d,write),cmp(x,g,write)),strict=True))
            for i,name in enumerate((*NAMES,*AUDITS)):
                block["methods"][name]=scores(joint[:,i],dura[:,i],gain[:,i],exact=i>=n)
            block["methods"]["physical_choice"]=scores(joint[ids,choice],dura[ids,choice],gain[ids,choice])|dict(
                action_counts=torch.bincount(choice[write],minlength=n).tolist())
            block["oracle"]=dict(prior=int((wrong&old_right).sum()),extra_learned=int((wrong&learn_only).sum()),
                extra_trace=int((wrong&true_only).sum()),trace_noise=int((wrong&noise_trace).sum()),
                trace_shape=int((wrong&shape_trace).sum()),trace_joint=int((wrong&truth.any(1)).sum()),
                trace_unique=int((wrong&truth.any(1)&~(noise_trace|shape_trace)&true_only).sum()))
    return result


@torch.no_grad()
def evaluate(project,side,bank,rows,state,parent,paired_model,adapter,reader,batch,threshold,clean_cut):
    clean=bank["clean"][rows.tolist()]
    label=torch.cat([reader(z.cuda()).argmax(1) for z in clean.split(batch)])
    pa,amp,dose,limit=q.compact.teacher(project,side)
    records=[]
    for view,(received,noiseless,targets) in enumerate(trace_views(project,side,bank,rows)):
        pieces=[]
        for i in range(0,len(rows),batch):
            y=received[i:i+batch].cuda()
            refs,wave,s,a,cl,norm,h,choice=observe(y,state,adapter,parent,paired_model)
            exact,ok=oracle_waves(y,refs[:,1],targets[i:i+len(y)].cuda(),noiseless[i:i+len(y)].cuda(),
                                  h,s,norm,wave[:,0])
            native_ref=refs[:,2 if side=="wisig" else 3]
            pa_out=q.compact.forward(pa,amp,dose,limit,y)
            endpoints=torch.stack((y,refs[:,1],native_ref,pa_out),1)
            iq=torch.cat((endpoints,wave.flatten(1,2),exact.flatten(1,2)),1)
            logits=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit=logits.argmax(2)==label[i:i+len(y),None]
            pieces.append(tuple(x.cpu() for x in (hit,s,a,cl,choice,ok)))
        records.append(summarize(tuple(torch.cat(xs) for xs in zip(*pieces,strict=True)),threshold,clean_cut))
        print("PAWR_COMPONENT_TRANSFER_HELD",side,view,len(rows),flush=True)
    return records


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,seed_model=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,seed_model,reader,side)
    state=(paths,seed_model,q.ratio.adoption.load_rank(project,side),
           q.ratio.residual.fixed.robust.frozen_raw(project,side),q.ratio.load_paths(project,side),
           q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    parent,paired_model,threshold,clean_cut=route.parent_models(project,side)
    torch.manual_seed(SEED)
    adapter=mix.adapters()
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        ref,mid=paths(y)
        result,hidden=native.traces(paths,adapter,y)
        torch.testing.assert_close(result,ref[:,None].expand_as(result),rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(hidden,mid[:,None].expand_as(hidden),rtol=3e-5,atol=3e-6)
        refs,wave,s,_,_,norm,h,_=observe(y,state,adapter,parent,paired_model)
        q_y,trace=synthetic_components(y,SEED,1)
        sub=trace[:,1]
        exact,_=oracle_waves(y,refs[:,1],q_y+sub,y+sub,h,s,norm,wave[:,0])
        if wave.shape!=(len(y),len(NAMES),len(ARMS),y.shape[-1]) or exact.shape!=(len(y),len(AUDITS),len(ARMS),y.shape[-1]):
            raise ValueError("Incompatible component and trace proposals")
    print("PAWR_COMPONENT_TRANSFER_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,_,held,panels=native.partition_roles(project,side,hold_seed=SEED,
        additional_exclusions=tuple(((450,450),s) for s in (mix.local.SEED,mix.SEED,route.SEED)))
    rows=fit[np.random.default_rng(native.SEED).permutation(len(fit))[:900]]
    stats=native.train(paths,adapter,branch_cache(paths,bank,rows,batch,side),side,objective=component_loss,
                       steps=STEPS,seed=SEED)
    adapter.eval().requires_grad_(False)
    q.compact.save(out/"component-transfer.pt",dict(side=side,adapter=adapter.state_dict(),threshold=threshold,
        clean_cut=clean_cut,parent=route.PARENT,dose=DOSE,names=NAMES,audits=AUDITS))
    values=[evaluate(project,side,held,r,state,parent,paired_model,adapter,reader,batch,threshold,clean_cut) for r in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,branch_fit=len(rows),hold=[len(r) for r in panels],
        names=NAMES,audits=AUDITS,readouts=READOUTS,dose=DOSE,branch_loss=stats,panels=values,
        elapsed_seconds=time.perf_counter()-start,
        claim="Separate synthetic IQ intervention branch training. Exact practical source trace only in diagnostic held candidates. LoRa exposed; no target."))
    print("PAWR_COMPONENT_TRANSFER_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
