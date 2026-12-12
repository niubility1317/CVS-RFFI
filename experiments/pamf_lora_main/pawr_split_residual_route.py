"""Choose a same-dose residual split or continuous mixture using source counterfactuals."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_window_mixture as mix


native,q = mix.native,mix.q
DOSE,RATES = mix.DOSES[1],mix.RATES
SEED, BRANCH_STEPS, ROUTE_STEPS = 2026121753, 650, 2400
PARENT = "20261212-phase1-pawr-window-mixture-lora-wisig-s2026121743-r01"
OPTIONS = ("split","paired_parent","paired_refined","blend")
ARMS = (*mix.ARMS,"parent_both","parent_dura","parent_gain")
READOUTS = (*OPTIONS,"middle_band","source_prior","learned","prior_residual","calibrated")
WEIGHTS = (4.,6.)
FEATURES = 8


class InnovationRefine(nn.Module):
    """Correct a trained native adapter by a bounded innovation-aware increment."""

    def __init__(self,parent,inputs,outputs,*,circular):
        super().__init__()
        self.parent=parent.eval().requires_grad_(False)
        padding="circular" if circular else "zeros"
        self.features=nn.Conv1d(inputs,20,1)
        self.innovation=nn.Conv1d(20,20,5,padding=6,dilation=3,groups=20,padding_mode=padding)
        self.delta=nn.Conv1d(40,outputs,1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self,x):
        z=F.silu(self.features(x))
        nearby=F.silu(self.innovation(z))
        return self.parent(x)+.42*self.delta(torch.cat((z,nearby-z),1)).tanh()


def refined(parent):
    return nn.ModuleDict({
        key:InnovationRefine(module,11 if key.startswith("dura") else 8,module.output.out_channels,
                             circular=key.startswith("gain"))
        for key,module in parent.items()
    }).cuda()


def parent_models(project,side):
    chk=torch.load(project/"runs"/PARENT/side/"window-mixture.pt",map_location="cpu",weights_only=True)
    if chk["side"]!=side or tuple(chk["dose"])!=mix.DOSES or tuple(chk["mixes"])!=mix.MIXES:
        raise ValueError("Expected the frozen registered same-source mixture")
    parent=mix.adapters()
    weight=mix.Mixture().cuda()
    parent.load_state_dict(chk["adapters"],strict=True)
    weight.load_state_dict({k.removeprefix("paired."):v for k,v in chk["models"].items() if k.startswith("paired.")},strict=True)
    return parent.eval().requires_grad_(False),weight.eval().requires_grad_(False),chk["threshold"],chk["clean_cut"]


@torch.no_grad()
def same_dose(y,ref,raw_basis,support,width):
    anchor=ref.unflatten(-1,(-1,width))
    norm=DOSE*q.eq.power(y.unflatten(-1,(-1,width))).sqrt()
    shift=q.eq.unit_direction(raw_basis)*norm[:,None,None,:,None]
    cap=(shift.abs()<=q.eq.AMP_CAP*anchor[:,None,None].abs()+1e-8).all(-1)
    nonzero=q.eq.power(raw_basis)>1e-13
    common=support&(cap&nonzero).all(2).all(1)
    radius=norm*common
    wave=ref[:,None,None]+(shift*common[:,None,None,:,None]).flatten(-2)
    actual=q.eq.power((wave-ref[:,None,None]).unflatten(-1,(-1,width))).sqrt()
    level=q.eq.power(y).sqrt().clamp_min(1e-7)
    if not bool(wave.isfinite().all()) or ((actual-radius[:,None,None]).abs()/level[:,None,None,None]).amax()>1e-6:
        raise ValueError("Packet routing changed actual write dose or window support")
    return wave,common


@torch.no_grad()
def observe(y,state,parent,adapter,model,threshold):
    end,mid=native.traces(state[0],parent,y)
    next_end,next_mid=native.traces(state[0],adapter,y)
    refs,menu,_,_,support,adopt,cl=q.observe(y,lambda _: (end[:,0],mid[:,0]),*state[1:])
    ref=refs[:,1]
    width=y.shape[-1]//support.shape[-1]
    (old,_),(base,valid)=mix.stage_basis(y,ref,end,mid,width)
    _,(new,valid_new)=mix.stage_basis(y,ref,next_end,next_mid,width)
    paired=[]
    for basis,use in ((base,valid),(new,valid_new)):
        f,g,h,gradient,_=mix.features(y,ref,basis,use)
        data=(f,g,h,gradient)
        proposal,_=mix.branch_proposals(old,basis,data,model)
        paired.append(proposal)
    coeff,_=mix.coefficient(model,data)
    joint=coeff[:,:,0]
    replaced=tuple(mix.weighted_basis(joint,b) for b in (
        base,torch.stack((base[:,:,0],new[:,:,1]),2),torch.stack((new[:,:,0],base[:,:,1]),2)))
    paired[0]=torch.cat((paired[0],paired[0][:,3:4].expand(-1,len(replaced),-1,-1)),1)
    paired[1]=torch.cat((paired[1],torch.stack(replaced,1)),1)
    d,g,s=(menu[:,:3]-ref[:,None]).unflatten(-1,(-1,width)).unbind(1)
    split=torch.stack((s,s,s,s,d,g,s,s,s),1)
    blend=q.eq.unit_direction(split)+q.eq.unit_direction(paired[1])
    variants=torch.stack((split,*paired,blend),1)
    wave,common=same_dose(y,ref,variants,support,width)
    feature,ctx=describe(y,ref,wave,common,adopt[:,1],cl,threshold,width)
    return refs,wave,feature,ctx,common,adopt[:,1],cl


@torch.no_grad()
def describe(y,ref,wave,mask,adoption,cl,threshold,width,*,arms=(3,4,5)):
    h,e,drift=q.cg.cross.crossfit(y,ref,width)
    d=(wave[:,:,arms]-ref[:,None,None]).unflatten(-1,(-1,width))
    d=d.permute(0,3,1,2,4)
    applied=mix.linear_measurement(d,h.unflatten(1,(-1,width)))
    residual=e.unflatten(-1,(-1,width))
    signal=q.eq.power(y).clamp_min(1e-8)
    gain=(2.*mix.correlations(applied,residual[:,:,None,None])-q.eq.power(applied))/(DOSE*signal[:,None,None,None])
    both,dura,real_gain=gain.unbind(3)
    base=both[:,:,:1]
    unit=q.eq.unit_direction(d[...,0,:])
    shape=mix.correlations(unit,unit[:,:,:1])
    tail=(q.eq.power(residual)/signal[:,None]).clamp_min(1e-8).log()
    tail=tail[:,:,None].expand_as(both)
    alpha=(d[...,0,:]*ref.unflatten(-1,(-1,width))[:,:,None].conj()).real.abs().mean(-1)
    alpha=alpha/(DOSE*signal[:,None,None])
    f=torch.stack((both,both-base,both-dura,both-real_gain,shape,tail,alpha,(both-base).abs()),-1)
    limits=threshold.to(adoption.device)
    pos=((adoption-limits[-1])/(limits[1]-limits[-1]).clamp_min(1e-6)).clamp(-4.,6.)
    context=torch.stack((pos,cl,drift,mask.float().mean(1)),dim=1)
    return f.permute(0,2,1,3).clamp(-24.,24.).half(),context.float()


def fit_views(project,side,bank,rows,*,scenes=None):
    """Additional legal source-U draws for the newly independent routing role."""
    prev=q.prior.prev
    clean=bank["clean"][rows.tolist()]
    signals=[np.asarray(x.tolist(),dtype=np.complex64) for x in clean]
    r=prev.replay
    simulator=r.archive_channel(project/"releases"/r.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py") if side=="wisig" else None
    for scene in q.dual.bench.SCENES[1:] if scenes is None else scenes:
        output=[]
        for packet,i in zip(signals,rows.tolist(),strict=True):
            group=bank["source_group_rows"][i]
            identity=bank["physical_u_rows"][i]
            session=f"source-u-{group}"
            if side=="wisig":
                y,_=r.replay_wisig(packet,session,"fit",f"route-u-{identity}",scene,simulator)
            else:
                y,_=r.replay_lora(packet,session,10_000_000+int(i),scene)
            output.append(np.asarray(y,dtype=np.complex64))
        yield q.dual.io.arr_tensor(np.stack(output),"cpu")


@torch.no_grad()
def collect(project,side,state,parent,adapter,model,reader,bank,rows,batch,threshold,role):
    clean=bank["clean"][rows.tolist()]
    label=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    held=role=="hold"
    if held:
        pa,amp,dose,limit=q.compact.teacher(project,side)
    render=fit_views if role=="fit" else q.prior.prev.source_views
    panes=[]
    for view,packets in enumerate(render(project,side,bank,rows)):
        chunks=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            refs,wave,f,g,s,a,cl=observe(y,state,parent,adapter,model,threshold)
            if held:
                fixed=q.compact.forward(pa,amp,dose,limit,y)
                original=refs[:,2 if side=="wisig" else 3]
                front=torch.stack((y,refs[:,1],original,fixed),1)
                iq=torch.cat((front,wave.flatten(1,2)),1)
            else:
                iq=wave[:,:,(3,4,5)].flatten(1,2)
            logits=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            expected=label[i:i+len(y)]
            h=logits.argmax(2)==expected[:,None]
            margin=q.cg.fusion.stage.target_margin(logits,expected)
            if not bool(g.isfinite().all() and margin.isfinite().all()):
                raise ValueError("Invalid packet routing evidence")
            chunks.append(tuple(x.cpu() for x in (f,g,s,a,cl,h,margin)))
        panes.append(tuple(torch.cat(x) for x in zip(*chunks,strict=True)))
        print("PAWR_RESIDUAL_ROUTE_CACHE",side,role,view,len(rows),flush=True)
    return panes


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.window=nn.Sequential(nn.LayerNorm(FEATURES),nn.Linear(FEATURES,28),nn.SiLU(),nn.Linear(28,24))
        self.focus=nn.Linear(24,1)
        self.out=nn.Sequential(nn.LayerNorm(52),nn.Linear(52,40),nn.SiLU(),nn.Linear(40,5))

    def forward(self,f,context,window):
        z=self.window(f)
        mask=window[:,None,:,None]
        pooled=(z*mask).sum(2)/mask.sum(2).clamp_min(1)
        attn=(self.focus(z).masked_fill(~mask,-1e4).softmax(2)*mask*z).sum(2)
        context=context[:,None,:].expand(-1,pooled.shape[1],-1)
        return self.out(torch.cat((pooled,attn,context),2))


def band(ctx):
    score=ctx[:,0]
    return torch.where(score>1.,2,torch.where(score>0.,1,0))


def fit_prior(ctx,change,margin,eligible):
    stats=[]
    buckets=band(ctx)
    for k in (0,1,2):
        use=(buckets==k)&eligible
        x=change[use]
        rate=((x>0).sum(0)-1.6*(x<0).sum(0)).float()/(int(use.sum())+45.)
        posterior=(margin[use].sum(0)/(int(use.sum())+45.)).clamp(-.20,.20)
        stats.append(rate+.025*posterior)
    p=torch.stack(stats)
    p[:,0]=0.
    return p


def direct(z):
    gain,harm=(z[...,:2]-z.new_tensor(WEIGHTS).log()).sigmoid().unbind(-1)
    return gain-1.55*harm+.07*z[...,2]+.075*z[...,3:5].amin(-1)


def fit_head(panes,limit,side,*,option_count=len(OPTIONS),seed=SEED,steps=ROUTE_STEPS):
    f,g,m,a,_,hit,logit=(torch.cat(x) for x in zip(*panes,strict=True))
    hi=hit.unflatten(1,(option_count,3))[:,:,0]
    l=logit.unflatten(1,(option_count,3))
    move=hi.long()-hi[:,:1].long()
    margin=((l[:,:,0]-l[:,:1,0])/.18).asinh()
    removal=((l[:,:,:1]-l[:,:,1:])/.18).asinh()
    usable=m.any(1)
    rows=torch.where(usable)[0]
    enrolled=torch.where(usable&(a>limit))[0]
    conflict=torch.where(usable&(move!=0).any(1))[0]
    if not len(rows) or not len(enrolled):
        raise ValueError("Routing fit has no supported packets")
    prior=fit_prior(g,move,margin,usable)
    print("PAWR_RESIDUAL_ROUTE_PRIOR",side,prior.tolist(),"eligible",len(rows),"rare",len(conflict),flush=True)
    model=Route().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00042,weight_decay=.013)
    rng=torch.Generator().manual_seed(seed)
    sample=lambda s,n:s[torch.randint(len(s),(n,),generator=rng)]
    for step in range(1,steps+1):
        core=torch.cat((sample(rows,48),sample(enrolled,44)))
        idx=core if not len(conflict) else torch.cat((core,sample(conflict,22)))
        u=model(f[idx].cuda().float(),g[idx].cuda(),m[idx].cuda())
        change=move[idx].cuda()
        events=torch.stack((change>0,change<0),-1).float()
        n=len(core)
        ce=F.binary_cross_entropy_with_logits(u[:n,1:,:2],events[:n,1:],pos_weight=u.new_tensor(WEIGHTS))
        mg=F.smooth_l1_loss(u[:n,:,2],margin[core].cuda())
        effect=F.smooth_l1_loss(u[:,:,3:5],removal[idx].cuda())
        score=direct(u)
        score=torch.cat((torch.zeros_like(score[:,:1]),score[:,1:]),1)
        rank=change[:,:,None]>change[:,None,:]
        pair=(F.softplus(.045+score[:,None,:]-score[:,:,None])*rank).sum()/rank.sum().clamp_min(1)
        loss=ce+.46*mg+.34*effect+.48*pair
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1,800,1600,steps):
            if not bool(loss.isfinite()):
                raise ValueError("Nonfinite route objective")
            print("PAWR_RESIDUAL_ROUTE_FIT",side,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False),prior


@torch.no_grad()
def forecasts(model,pane,prior,batch):
    f,g,s,*_=pane
    z=torch.cat([model(x.float().cuda(),c.cuda(),m.cuda()).cpu()
                 for x,c,m in zip(f.split(batch),g.split(batch),s.split(batch),strict=True)])
    score=direct(z)
    b=band(g)
    prior_vote=prior[b]
    # Learn a bounded correction to the same-source empirical band effects.
    posterior=prior_vote+.038*(score/.055).tanh()
    score[:,0]=0.
    posterior[:,0]=0.
    return score,prior_vote,posterior,b


def calibrate(model,panes,prior,batch,threshold):
    values,effects=[],[]
    for p in panes[1:]:
        _,_,s,a,_,hit,_=p
        posterior=forecasts(model,p,prior,batch)[2]
        level,choice=posterior[:,1:].max(1)
        use=s.any(1)&(a>threshold[-1])
        outcome=hit.unflatten(1,(len(OPTIONS),3))[:,:,0]
        chosen=outcome[torch.arange(len(hit)),choice+1]
        effects.append(chosen[use].long()-outcome[use,0].long())
        values.append(level[use])
    s,y=torch.cat(values),torch.cat(effects)
    if not len(s) or not bool(s.isfinite().all()):
        raise ValueError("Empty or invalid routing calibration")
    cuts=torch.cat((s.quantile(torch.tensor([0.,.25,.5,.75,.95])).clamp_min(0.),s.new_tensor([0.]),
                    (s.max()+.001).clamp_min(0.).reshape(1)))
    best=None
    for cut in cuts:
        yes=s>cut
        wins=int((yes&(y>0)).sum())
        harms=int((yes&(y<0)).sum())
        grade=(wins-1.65*harms,-harms,int(yes.sum()))
        if best is None or grade>best[0]:
            best=grade,dict(cut=float(cut),repairs=wins,harms=harms,chosen=int(yes.sum()),available=len(s))
    return best[1]


def summarize(p,model,prior,batch,threshold,raw_cut,tuning):
    _,_,s,a,cl,hit,_=p
    raw,ref,native_hit,pawr=hit[:,:4].T
    grid=hit[:,4:].unflatten(1,(len(OPTIONS),len(ARMS)))
    old,orig_d,orig_g,both,dura,gain,parent_both,parent_dura,parent_gain=grid.unbind(2)
    ids=torch.arange(len(hit))
    direct_score,prior_score,posterior,b=forecasts(model,p,prior,batch)
    peak,idx=posterior[:,1:].max(1)
    zero=torch.zeros_like(ids)
    choices=tuple(zero+i for i in range(len(OPTIONS)))+(b.eq(1).long(),prior_score.argmax(1),
        direct_score.argmax(1),posterior.argmax(1),torch.where(peak>tuning["cut"],idx+1,zero))
    valid=s.any(1)
    every=torch.ones_like(valid)
    split=both[:,0]
    any_joint=both[:,1:].any(1)
    oracle=valid&~split&any_joint
    exclusive=oracle&~(old[:,1:].any(1)|orig_d[:,1:].any(1)|orig_g[:,1:].any(1)|
                      dura.any(1)|gain.any(1)|parent_both.any(1)|parent_dura.any(1)|parent_gain.any(1))
    cmp=q.ratio.residual.fixed.robust.compare
    result=dict(rows=len(hit),native=int(native_hit.sum()),pawr=int(pawr.sum()),reference=int(ref.sum()),
        support=int(valid.sum()),windows=int(s.sum()),oracle=int(oracle.sum()),exclusive=int(exclusive.sum()),
        risk_covered={},coverage={})
    for k in (0,1,2):
        use=valid&(b==k)
        result["risk_covered"][str(k)]=dict(count=int(use.sum()),oracle=int((use&oracle).sum()),
            parent_vs_split=cmp(both[:,1],split,use),refine_vs_split=cmp(both[:,2],split,use))
    for i,rate in enumerate(RATES):
        result["coverage"][str(rate)]=page={}
        stay=torch.where(cl>=raw_cut,raw,ref)
        for cover,write in (("fixed",valid&(a>threshold[i])),("matched",q.stage.ranked_write(valid,a,rate))):
            records=page[cover]=dict(writes=int(write.sum()),readouts={})
            for name,choice in zip(READOUTS,choices,strict=True):
                x=both[ids,choice]
                output=torch.where(write,x,stay)
                use=write&(choice!=0)
                records["readouts"][name]=dict(vs_native=cmp(output,native_hit,every),vs_pawr=cmp(output,pawr,every),
                    vs_reference=cmp(x,ref,write),vs_split=cmp(x,split,write),vs_parent=cmp(x,both[:,1],write),
                    vs_old=cmp(x,old[ids,choice],use),upgrade_dura=cmp(x,orig_g[ids,choice],use),
                    upgrade_gain=cmp(x,orig_d[ids,choice],use),vs_dura_only=cmp(x,dura[ids,choice],write),
                    vs_gain_only=cmp(x,gain[ids,choice],write),
                    vs_parent_fixed_weights=cmp(x,parent_both[ids,choice],use),
                    refine_dura=cmp(x,parent_dura[ids,choice],use),refine_gain=cmp(x,parent_gain[ids,choice],use),
                    missed_oracle=int((write&oracle&~x).sum()),
                    action_ct=torch.bincount(choice[write],minlength=len(OPTIONS)).tolist())
    return result


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,anchor=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,anchor,reader,side)
    state=(paths,anchor,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
           q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    parent,model,threshold,raw_cut=parent_models(project,side)
    torch.manual_seed(SEED)
    adapter=refined(parent)
    params={k:sum(p.numel() for p in v.parameters() if p.requires_grad) for k,v in adapter.items()}
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        prev,mid=native.traces(paths,parent,y)
        current,first=native.traces(paths,adapter,y)
        torch.testing.assert_close(current,prev,rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(first,mid,rtol=3e-5,atol=3e-6)
        _,waves,features,context,s,*_=observe(y,state,parent,adapter,model,threshold)
        output=Route().cuda()(features.float(),context,s)
        if waves.shape!=(2,len(OPTIONS),len(ARMS),y.shape[-1]) or not bool(output.isfinite().all()):
            raise ValueError("Unexpected real-checkpoint route candidates")
    print("PAWR_RESIDUAL_ROUTE_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,tune,held,panels=native.partition_roles(project,side,hold_seed=SEED,
        additional_exclusions=(((450,450),mix.local.SEED),((450,450),mix.SEED)))
    order=fit[np.random.default_rng(native.SEED).permutation(len(fit))]
    branch_rows,route_rows=order[:900],order[1500:]
    if len(branch_rows)!=900 or len(route_rows)!=300 or len(tune)!=360:
        raise ValueError("Unexpected independent source routing roles")
    losses=native.train(paths,adapter,native.fit_cache(project,side,paths,bank,branch_rows,batch),side,
                       objective=mix.local.local_objective,steps=BRANCH_STEPS,seed=SEED)
    adapter.eval().requires_grad_(False)
    args=(project,side,state,parent,adapter,model,reader)
    route,prior=fit_head(collect(*args,bank,route_rows,batch,threshold,"fit"),float(threshold[-1]),side)
    tuning=calibrate(route,collect(*args,bank,tune,batch,threshold,"tune"),prior,batch,threshold)
    q.compact.save(out/"residual-route.pt",dict(side=side,parent=PARENT,adapters=adapter.state_dict(),route=route.state_dict(),
        prior=prior,tuning=tuning,threshold=threshold,raw_cut=raw_cut,dose=DOSE,options=OPTIONS,arms=ARMS))
    summaries=[[summarize(p,route,prior,batch,threshold,raw_cut,tuning) for p in collect(*args,held,r,batch,threshold,"hold")]
               for r in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,branch_fit=len(branch_rows),
        route_fit=len(route_rows),tune=len(tune),held=[len(r) for r in panels],dose=DOSE,options=OPTIONS,
        tuning=tuning,prior=prior.tolist(),branch_loss=losses,params=params,readouts=READOUTS,arms=ARMS,panels=summaries,
        elapsed_seconds=time.perf_counter()-start,claim="Own-source disjoint branch, route and calibration; exposed LoRa hold."))
    print("PAWR_RESIDUAL_ROUTE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
