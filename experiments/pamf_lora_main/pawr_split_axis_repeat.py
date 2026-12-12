"""Train polar native corrections and rank their replicated source counterfactuals."""

import argparse
from copy import deepcopy
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn
from . import pawr_split_branch_marginal as marginal
from . import pawr_split_local_patch as patch


endpoint,utility,component,q,native=marginal.endpoint,marginal.utility,turn.component,turn.q,turn.native
route,mix=turn.route,turn.mix
DOSE,RATES=turn.DOSE,turn.RATES
SEED,BRANCH_STEPS,STEPS=2026121833,650,2050
PATCH_PARENT="20261212-phase1-pawr-local-patch-lora-wisig-s2026121823-r01"
SCENES=("practical_high","practical_low_suburban","practical_low_urban")
OPTIONS=("direct_a","split","paired","refined","dura_phase","gain_phase","dura_phase_new",
         "gain_phase_new","dura_phase_soft","gain_phase_soft","prior_first","prior_last")
POLICIES=("ordinary","marginal","repeat","consensus","guarded","marginal_quarter","repeat_quarter")
UPGRADES=("refined","dura_phase_new","gain_phase_new")


class AxisEdit(nn.Module):
    """Constrain new prior increments using the current waveform's polar coordinates."""

    def __init__(self,parent,inputs,outputs,spectral):
        super().__init__()
        self.parent=parent.eval().requires_grad_(False)
        self.spectral=spectral
        self.outputs=outputs
        mode="circular" if spectral else "zeros"
        self.feature=nn.Conv1d(inputs,24,1)
        self.neighborhood=nn.Conv1d(24,24,5,dilation=3,padding=6,padding_mode=mode,groups=24)
        self.axes=nn.Conv1d(48,outputs if spectral else outputs+1,1)
        nn.init.zeros_(self.axes.weight)
        nn.init.zeros_(self.axes.bias)

    def forward(self,x):
        stem=F.silu(self.feature(x))
        near=F.silu(self.neighborhood(stem))
        values=self.axes(torch.cat((stem,near),1)).tanh()
        if self.spectral:
            envelope=.55+.45*(-.5*(x[:,2:3]-x[:,5:6]).abs()).exp()
            real=values[:,:1]*envelope
            if self.outputs==2:
                phase=values[:,1:2]*(.45+.55*x[:,6:7].abs().tanh())
                update=torch.cat((real,phase),1)
            else:
                update=real
        else:
            current=x[:,4:6]
            scale=current.square().sum(1,keepdim=True).mean(-1,keepdim=True).clamp_min(1e-6).sqrt()
            current=current/scale
            rotate=torch.stack((-current[:,1],current[:,0]),1)
            velocity=.5*(F.pad(current,(0,1),mode="replicate")[...,1:]-
                         F.pad(current,(1,0),mode="replicate")[...,:-1])
            update=(current*values[:,:1]+rotate*values[:,1:2]+velocity*values[:,2:3]).clamp(-1.,1.)
            if self.outputs==3:
                update=torch.cat((update,values[:,3:4]),1)
        return self.parent(x)+.24*update


def models_for(parent):
    dims=dict(dura_early=(11,2,False),dura_late=(11,3,False),
              gain_early=(8,1,True),gain_late=(8,2,True))
    return nn.ModuleDict({k:AxisEdit(deepcopy(parent[k]),*cfg) for k,cfg in dims.items()}).cuda()


def unit_phase(ref):
    magnitude=ref.abs()
    return torch.where(magnitude>1e-7,ref/magnitude.clamp_min(1e-7),torch.ones_like(ref))


def perpendicular(z,phase):
    a=(z*phase.conj()).real*phase
    return a,z-a


def projected(z,phase,tangent):
    a,b=perpendicular(z,phase)
    direction=b if tangent else a
    good=q.eq.power(direction)>1e-10*q.eq.power(z).clamp_min(1e-10)
    return torch.where(good[...,None],direction,z)


def polar_loss(y,first,final,target,base_first,base_final,clean,*,early,side,reference):
    core=endpoint.transport_loss(y,first,final,target,base_first,base_final,clean,early=early,side=side,
                                 reference=reference,method="direct")
    width=32 if side=="wisig" else 128
    y,first,final,target,base_first,base_final,reference=(x.reshape(len(y),-1) for x in
        (y,first,final,target,base_first,base_final,reference))
    desired,quality=mix.local.align_pair(target,reference,width)
    ref=reference.unflatten(-1,(-1,width))
    rms=q.eq.power(y.unflatten(-1,(-1,width))).clamp_min(1e-7).sqrt()
    phase=unit_phase(ref)
    target=(desired-ref)/rms[...,None]
    diff=((first-base_first) if early else (final-base_final)).unflatten(-1,(-1,width))/rms[...,None]
    parts=tuple(zip(perpendicular(diff,phase),perpendicular(target,phase),strict=True))
    quality=(quality-.30).clamp(0.,.70)*(~clean[:,None])
    metrics=[]
    for change,need in parts:
        want=component.local_unit(need,.075)
        actual=component.local_unit(change,.018)
        good=(q.eq.power(need)>.00015)*quality
        along=mix.correlations(actual,want)
        shift=F.softplus(-3.*along)
        metrics.append((shift*good).sum()/good.sum().clamp_min(1.))
    return core+.23*torch.stack(metrics).mean()


def stage_pair(traces,width):
    _,delta=endpoint.trace_edits(traces)
    return delta[:,0].unflatten(-1,(-1,width)),delta[:,3].unflatten(-1,(-1,width))


def branch_axis(d,g,phase,tangent):
    return projected(d,phase,tangent),projected(g,phase,not tangent)


@torch.no_grad()
def observe(y,modules,state,paired,threshold):
    reference,old,new,local=native.trace_variants(state[0],y,modules)
    end,mid=reference
    refs,menu,_,_,support,a,cl=q.observe(y,lambda _: (end[:,0],mid[:,0]),*state[1:])
    ref=refs[:,1]
    width=ref.shape[-1]//support.shape[1]
    block=ref.unflatten(-1,(-1,width))
    phase=unit_phase(block)
    split=(menu[:,(2,0,1)]-ref[:,None]).unflatten(-1,(-1,width))
    (orig,_),(stage,valid)=mix.stage_basis(y,ref,end,mid,width)
    f,g,h,grad,_=mix.features(y,ref,stage,valid)
    continuous,_=mix.branch_proposals(orig,stage,(f,g,h,grad),paired)
    base_d,base_g=stage_pair(old,width)
    new_d,new_g=stage_pair(new,width)
    prior_d,prior_g=stage_pair(local,width)
    direct=marginal.weighted(base_d,base_g)
    fresh=marginal.weighted(new_d,new_g)
    historic=marginal.weighted(prior_d,prior_g)
    old_dp, old_gp=(marginal.weighted(*branch_axis(base_d,base_g,phase,t)) for t in (True,False))
    new_dp, new_gp=(marginal.weighted(*branch_axis(new_d,new_g,phase,t)) for t in (True,False))
    mix_dp, mix_gp=(marginal.weighted(turn.turn(base_d,axis[:,1],.30),turn.turn(base_g,axis[:,2],.30))
                     for axis in (new_dp,new_gp))
    region=patch.quarters(block.shape[1],y.device)
    first,last=patch.replace_local(direct,historic,region[[0,3]]).unbind(1)
    proposals=(direct,split,continuous[:,(3,4,5)],fresh,old_dp,old_gp,new_dp,new_gp,mix_dp,mix_gp,first,last)
    controls=(*turn.component_controls(direct,fresh),*turn.component_controls(old_dp,new_dp),
              *turn.component_controls(old_gp,new_gp))
    duplicates=tuple(c[:,None].expand(-1,3,-1,-1) for c in controls)
    wave,support,_=component.render(y,ref,torch.stack((*proposals,*duplicates),1),support)
    candidates=wave[:,:len(OPTIONS)]
    f,context=marginal.iq_features(y,ref,candidates,support,a[:,1],cl,threshold,width)
    delta=(candidates[:,:,0]-ref[:,None]).unflatten(-1,(-1,width))
    axes=perpendicular(delta,phase[:,None])
    ratio=torch.stack([q.eq.power(d) for d in axes],-1)
    ratio=ratio/ratio.sum(-1,keepdim=True).clamp_min(1e-12)
    features=torch.cat((f,ratio.half()),-1)
    return refs,candidates,wave[:,len(OPTIONS):,0],features,context,support,a[:,1],cl


@torch.no_grad()
def collect(project,side,modules,state,paired,reader,bank,rows,batch,threshold,role,*,
            observer=observe,option_count=len(OPTIONS),tag="PAWR_AXIS_REPEAT"):
    clean=bank["clean"][rows.tolist()]
    pseudo=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    hold=role=="hold"
    if hold:
        pa,amp,dose,limit=q.compact.teacher(project,side)
    variants=route.fit_views(project,side,bank,rows,scenes=SCENES) if role=="fit" else q.prior.prev.source_views(project,side,bank,rows)
    data=[]
    for view, signals in enumerate(variants):
        parts=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            refs,waves,controls,f,context,s,a,cl=observer(y,modules,state,paired,threshold)
            iq=waves.flatten(1,2)
            if hold:
                native_iq=refs[:,2 if side=="wisig" else 3]
                frozen=q.compact.forward(pa,amp,dose,limit,y)
                iq=torch.cat((iq,torch.stack((y,refs[:,1],native_iq,frozen),1),controls),1)
            logits=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            expected=pseudo[i:i+len(y)]
            hit=logits.argmax(2)==expected[:,None]
            margin=q.cg.fusion.stage.target_margin(logits[:,:3*option_count],expected)
            if not bool(margin.isfinite().all() and f.isfinite().all()):
                raise ValueError("Invalid source repeat-view evidence")
            parts.append(tuple(v.cpu() for v in (f,context,s,a,cl,hit,margin)))
        data.append(tuple(torch.cat(v) for v in zip(*parts,strict=True)))
        print(f"{tag}_CACHE",side,role,view,len(rows),flush=True)
    return data


def repeat_labels(events,margin,valid):
    """Use independent disturbance views only as a partial reliability target."""
    supports=valid.to(torch.float32)[:,:,None,None]
    score=torch.stack((events>0,events<0),-1).to(torch.float32)
    divisor=(supports.sum(0,keepdim=True)-supports).clamp_min(1.)
    total=(score*supports[...,None]).sum(0,keepdim=True)
    others=(total-score*supports[...,None])/divisor[...,None]
    mean=(margin*supports).sum(0,keepdim=True)
    other_margin=(mean-margin*supports)/divisor
    present=(supports.sum(0,keepdim=True)-supports)>0
    repeated=.28*present
    target=score*(1.-repeated[...,None])+others*repeated[...,None]
    soft_margin=(1.-repeated)*margin+repeated*other_margin
    return target,soft_margin


def fit_repeat(data,side,threshold,*,option_count=len(OPTIONS),seed=SEED,steps=STEPS,tag="PAWR_AXIS_REPEAT"):
    f,ctx,s,a,_,hit,m=(torch.stack(x) for x in zip(*data,strict=True))
    views,rows = s.shape[:2]
    if views!=len(SCENES):
        raise ValueError("Expected the same legal physical role in three source views")
    valid=s.any(-1)
    outcomes,dense=marginal.effects(hit.flatten(0,1),m.flatten(0,1),option_count)
    outcome=outcomes.unflatten(0,(views,rows))
    dense=dense.unflatten(0,(views,rows))
    labels,m_target=repeat_labels(outcome,dense,valid)
    flattened=tuple(t.flatten(0,1) for t in (f,ctx,s,labels,m_target,outcome))
    fit=valid.flatten().nonzero().flatten()
    scoped=(valid&(a>threshold[-1])).flatten().nonzero().flatten()
    conflict=(valid&(outcome!=0).flatten(2).any(-1)).flatten().nonzero().flatten()
    if not len(fit) or not len(scoped):
        raise ValueError("No active repeat-view fit observations")
    print(f"{tag}_EVENTS",side,len(fit),len(scoped),len(conflict),flush=True)
    model=marginal.MarginalHead(f.shape[-1]).cuda()
    rng=torch.Generator().manual_seed(seed+37)
    opt=torch.optim.AdamW(model.parameters(),lr=.00032,weight_decay=.012)
    sample=lambda p,n:p[torch.randint(len(p),(n,),generator=rng)]
    for step in range(1,steps+1):
        standard=torch.cat((sample(fit,48),sample(scoped,48)))
        idx=torch.cat((standard,sample(conflict,24))) if len(conflict) else standard
        fx,gx,mx,t,margins,r=(x[idx].cuda() for x in flattened)
        z=model(fx.float(),gx,mx)
        signed=z.new_tensor((1.,.65,.65))
        base_loss=F.binary_cross_entropy_with_logits(z[:len(standard),...,:2],t[:len(standard)],
            pos_weight=z.new_tensor(marginal.EVENT_WEIGHT),reduction="none")
        dense_loss=F.smooth_l1_loss(z[...,2],margins,beta=.18,reduction="none")
        value=marginal.merit(z,complement=True)
        event=r[...,0].float()+.24*r[...,1:].amin(-1).float()
        ordered=event[:,:,None]>event[:,None,:]
        rank=(F.softplus(.045+value[:,None,:]-value[:,:,None])*ordered).sum()/ordered.sum().clamp_min(1)
        loss=(base_loss.mean((0,1,3))*signed).sum()+.46*(dense_loss.mean((0,1))*signed).sum()+.40*rank
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in (1,700,1400,steps):
            if not bool(loss.isfinite()):
                raise ValueError("Nonfinite repeat-view counterfactual loss")
            print(f"{tag}_FIT",side,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def predict(models,pane,batch):
    f,ct,s,*_=pane
    return tuple(torch.cat([marginal.merit(model(x.cuda().float(),g.cuda(),mask.cuda()),complement=key!="rank").cpu()
        for x,g,mask in zip(f.split(batch),ct.split(batch),s.split(batch),strict=True)]) for key,model in models.items())


def agreement(first,second):
    return first.minimum(second)


def calibration(models,panes,batch,threshold):
    results=[]
    for pane in panes[1:]:
        _,old,new=predict(models,pane,batch)
        level,idx=agreement(old,new)[:,1:].max(1)
        _,_,s,a,_,hit,_=pane
        correct=hit.unflatten(1,(len(OPTIONS),3))[:,:,0].int()
        keep=s.any(1)&(a>threshold[-1])
        effects=correct[torch.arange(len(a)),idx+1]-correct[:,0]
        results.append((level[keep],effects[keep]))
    score,effect=(torch.cat(t) for t in zip(*results,strict=True))
    if not len(score) or not bool(score.isfinite().all()):
        raise ValueError("No independent supported repeat-view calibration packets")
    levels=torch.cat((score.quantile(torch.tensor([.30,.60,.85,.95])).clamp_min(0.),
                      score.new_tensor((0.,float(score.max())+.0001)).clamp_min(0.))).unique(sorted=True)
    choices=[]
    for cut in levels:
        use=score>cut
        good=int((use&(effect>0)).sum())
        harm=int((use&(effect<0)).sum())
        choices.append(((good-1.7*harm,-harm,int(use.sum())),dict(cut=float(cut),repairs=good,harms=harm,
                        switches=int(use.sum()),eligible=len(use))))
    return max(choices,key=lambda x:x[0])[1]


def summarize(pane,score,cal,threshold,clean_cut):
    _,_,s,a,cl,hit,_=pane
    n=3*len(OPTIONS)
    both,dura,gain=hit[:,:n].unflatten(1,(len(OPTIONS),3)).unbind(2)
    raw,ref,official,fixed=hit[:,n:n+4].T
    controls=hit[:,n+4:]
    support=s.any(1)
    all_rows=torch.ones_like(support)
    cmp=q.ratio.residual.fixed.robust.compare
    fallback=torch.where(cl>=clean_cut,raw,ref)
    ids=torch.arange(len(s))
    ordinary,prior,repeat=score
    consensus=agreement(prior,repeat)
    level,best=consensus[:,1:].max(1)
    guarded=torch.where(level>cal["cut"],best+1,0)
    old=both[:,(0,1,2,10,11)].any(1)
    novel=both[:,3:10].any(1)&~old
    possible=~both[:,0]&both.any(1)
    result=dict(rows=len(s),native=int(official.sum()),pawr=int(fixed.sum()),ref=int(ref.sum()),
                support=int(support.sum()),windows=int(s.sum()),coverage={})
    for i,rate in enumerate(RATES):
        out=result["coverage"][str(rate)]={}
        for mode,write in (("fixed",support&(a>threshold[i])),("matched",q.stage.ranked_write(support,a,rate))):
            page=out[mode]=dict(writes=int(write.sum()),possible=int((write&possible).sum()),
                novel=int((write&~ref&novel).sum()),options={},replacements={})
            options=tuple(torch.full_like(ids,i) for i in range(len(OPTIONS)))+(
                ordinary.argmax(1),prior.argmax(1),repeat.argmax(1),consensus.argmax(1),guarded,
                marginal.quarter(prior,write),marginal.quarter(repeat,write))
            for name,idx in zip((*OPTIONS,*POLICIES),options,strict=True):
                y=both[ids,idx]
                chosen=torch.where(write,y,fallback)
                page["options"][name]=dict(vs_native=cmp(chosen,official,all_rows),vs_pawr=cmp(chosen,fixed,all_rows),
                    vs_direct=cmp(y,both[:,0],write),vs_dura=cmp(y,dura[ids,idx],write),vs_gain=cmp(y,gain[ids,idx],write),
                    missed=int((write&possible&~y).sum()),selected=torch.bincount(idx[write],minlength=len(OPTIONS)).tolist())
            for j,key in enumerate(UPGRADES):
                y=both[:,OPTIONS.index(key)]
                base=both[:,(0,4,5)[j]]
                page["replacements"][key]=dict(both=cmp(y,base,write),dura=cmp(y,controls[:,2*j],write),
                                               gain=cmp(y,controls[:,2*j+1],write))
    return result


def load_patch(project,side,parent,threshold,clean_cut):
    save=torch.load(project/"runs"/PATCH_PARENT/side/"local-patch.pt",map_location="cpu",weights_only=True)
    if (save["side"]!=side or save["parent"]!=endpoint.PARENT or save["dose"]!=DOSE or
            tuple(save["options"])!=patch.OPTIONS or not torch.equal(save["threshold"],threshold)
            or not torch.equal(save["clean_cut"],clean_cut)):
        raise ValueError("Prior patch checkpoint does not match the same-side study")
    model=patch.refit(parent)
    model.load_state_dict(save["adapter"],strict=True)
    return model.eval().requires_grad_(False)


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,selector=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,selector,reader,side)
    state=(paths,selector,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
           q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    reference,paired,threshold,clean_cut=route.parent_models(project,side)
    old=endpoint.load_parent(project,side,threshold,clean_cut)
    local=load_patch(project,side,old,threshold,clean_cut)
    torch.manual_seed(SEED)
    new=models_for(old)
    modules=(reference,old,new,local)
    choose_ref=lambda y:endpoint.common_reference(y,paths,selector)
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
        refs,wave,controls,f,context,s,*_=observe(y,modules,state,paired,threshold)
        torch.testing.assert_close(choose_ref(y),refs[:,1],rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(wave[:,0],wave[:,3],rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(wave[:,4:6],wave[:,6:8],rtol=3e-5,atol=3e-6)
        z=marginal.MarginalHead(f.shape[-1]).cuda()(f.float(),context,s)
        if controls.shape!=(2,6,y.shape[-1]) or not bool(z.isfinite().all()):
            raise ValueError("Unexpected polar branch/matched head checkpoint smoke")
    print("PAWR_AXIS_REPEAT_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,branch,joined,fit,tune,held,panels=marginal.source_roles(project,side,seed=SEED,
                                            extra_exclusions=(((450,450),marginal.SEED),((450,450),patch.SEED)))
    cache=native.fit_cache(project,side,paths,bank,branch,batch,reference=choose_ref)
    traces=native.train(paths,new,cache,side,objective=polar_loss,steps=BRANCH_STEPS,
                         seed=SEED,lr=.00025,uses_reference=True)
    new.eval().requires_grad_(False)
    del cache
    data=collect(project,side,modules,state,paired,reader,joined,fit,batch,threshold,"fit")
    models=marginal.fit_head(data,side,threshold,option_count=len(OPTIONS),seed=SEED,steps=STEPS)
    models["repeat"]=fit_repeat(data,side,threshold)
    del data
    cal=calibration(models,collect(project,side,modules,state,paired,reader,bank,tune,batch,threshold,"cal"),batch,threshold)
    q.compact.save(out/"axis-repeat.pt",dict(side=side,parent=endpoint.PARENT,dose=DOSE,options=OPTIONS,
        adapter=new.state_dict(),models=models.state_dict(),calibration=cal,threshold=threshold,clean_cut=clean_cut))
    results=[]
    for rows in panels:
        panes=collect(project,side,modules,state,paired,reader,held,rows,batch,threshold,"hold")
        results.append([summarize(p,predict(models,p,batch),cal,threshold,clean_cut) for p in panes])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,dose=DOSE,branch_fit=len(branch),gate_fit=len(fit),
        tune=len(tune),hold=[len(r) for r in panels],fit_scenes=SCENES,options=OPTIONS,readouts=(*OPTIONS,*POLICIES),
        traces=traces,calibration=cal,panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Own-side only U; repeated source views for branch counterfactual decisions. LoRa reuses replay without opening reserve."))
    print("PAWR_AXIS_REPEAT_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    out=a.run/a.side
    if (out/"axis-repeat.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Polar axis/repeat fit output already exists")
    run(a.project,a.side,out,24 if a.side=="wisig" else 8)
