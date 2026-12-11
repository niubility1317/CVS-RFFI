"""Learn equal-dose PAWR mixtures from paired branch and joint counterfactuals."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_guided_branch as guided


residual=guided.residual
cg,eq,study,prior,compact,dual=residual.cg,residual.eq,residual.study,residual.prior,residual.compact,residual.dual
cross,adoption = cg.cross,cg.adoption
FUSION_PARENT="20261211-phase1-pawr-guided-branch-lora-wisig-s2026121627-r01"
SEED,RANK_STEPS,GATE_STEPS=2026121639,2400,2100
DOSE,RATES=cg.DOSE,cg.RATES
WEIGHTS=(0.,.25,.50,.75,1.,-.25,1.25)
FAMILIES=("physical","guided")
NAMES=("legacy",)+tuple(f"{family}_{weight}" for family in FAMILIES for weight in WEIGHTS)+("guided_local",)
RANKS=("legacy","half_guided","paired","protected")
GATES=("legacy","opportunity","adoptable")
DIMS=cross.FEATURES+cross.PHYSICAL+5
OWN_DURA=tuple(0 if i==0 else 5 if i<8 else 12 for i in range(len(NAMES)))
OWN_GAIN=tuple(0 if i==0 else 1 if i<8 else 8 for i in range(len(NAMES)))
JOINT=tuple(i for i in range(1,len(NAMES)) if i not in (1,5,8,12))


def source_roles(project,side):
    op=guided.residual.symmetric.opportunity
    exclusions=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
                (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED))
    training,roles=adoption.source(project,side,sizes=op.SIZES,seed=op.SEED,exclude_adoption=True,
        exclude_partitions=exclusions,selected_roles=(0,1,2))
    if side=="lora":
        held,(*_,first,second)=residual.source_roles(project,side,reuse_source_fit=True)
    else:
        symmetric=residual.symmetric
        further=((op.SIZES,op.SEED),(symmetric.SIZES,symmetric.SEED),(residual.SIZES,residual.SEED))
        held,(first,second)=adoption.source(project,side,sizes=(450,450),seed=SEED,exclude_adoption=True,
                                                          exclude_partitions=exclusions+further)
    prior_retained=set(training["physical_u_rows"].tolist())
    held_ids=held["physical_u_rows"][[*first.tolist(),*second.tolist()]]
    if prior_retained.intersection(held_ids.tolist()):
        raise ValueError("Mixture fit/calibration overlaps a held physical packet")
    return training,roles,held,(first,second)


def load_paths(project,side):
    physical=guided.previous(project,side)
    state=torch.load(project/"runs"/FUSION_PARENT/side/"guided-branch-residual.pt",map_location="cpu",weights_only=True)
    if state["side"]!=side or tuple(state["actions"])!=guided.METHODS or state["dose"]!=DOSE:
        raise ValueError("Expected the registered same-side guided directions")
    heads=tuple(residual.Branch().cuda().eval().requires_grad_(False) for _ in range(2))
    for model,weight in zip(heads,state["models"],strict=True):
        model.load_state_dict(weight,strict=True)
    return physical,heads


@torch.no_grad()
def observe(y,paths,parent,rank,direction,members,old_cut):
    end,mid=paths(y)
    _,ref,old,old_menu,eligible,_,scores,_,anchor=adoption.observe(
        y,lambda _: (end,mid),parent,direction,rank,gate_features=False)
    wave,width,level=residual.branch_features(y,end,mid)
    wref=ref.unflatten(-1,(-1,width))
    norm=eq.power(y.unflatten(-1,(-1,width))).sqrt()
    patches=[eq.unit_direction((old-ref).unflatten(-1,(-1,width)))]
    zeros=torch.zeros_like(norm)
    metadata=[torch.stack((zeros+.5,zeros,zeros,zeros,zeros),-1)]
    for k,(dura,gain) in enumerate(members):
        x,dx=dura(wave[:,0])
        z,dz=gain(wave[:,1])
        d=eq.unit_direction(residual.to_wave(x,wref,width))
        g=eq.unit_direction(residual.to_wave(z,wref,width))
        agreement=(d*g.conj()).real.mean(-1)
        confidence=(dx-dz).clamp(-8.,8.)
        reliability=.10+.80*confidence.sigmoid()
        def mixed(a):
            patches.append(a[...,None]*d+(1-a[...,None])*g)
            metadata.append(torch.stack((a,agreement,confidence,zeros+k,zeros+1.),-1))
        for value in WEIGHTS:
            mixed(zeros+value)
        if k==1:
            mixed(reliability)
    u=torch.stack(patches,1)
    shifts=DOSE*eq.unit_direction(u)*norm[:,None,:,None]
    cap=(shifts.abs()<=eq.AMP_CAP*wref[:,None].abs()+1e-8).all(-1).all(1)
    common=eligible&cap&(eq.power(u)>1e-14).all(1)
    output=wref[:,None]+shifts*common[:,None,:,None]
    rms=eq.power(output-wref[:,None]).sqrt()
    expected=DOSE*norm[:,None]*common[:,None]
    if ((rms-expected).abs()/level[:,None,None]).amax()>1e-6 or not bool(output.isfinite().all()):
        raise ValueError("A switch or mixture changed exact local support or dose")
    menu=output.flatten(-2)
    h,error,drift=cross.crossfit(y,ref,width)
    other=end[torch.arange(len(y),device=y.device),1-anchor]
    candidate=cross.describe(y,menu,ref,other,h,error,drift,width)
    data=torch.cat((candidate,torch.stack(metadata,1)),-1).clamp(-32.,32.)
    data=data.masked_fill(~common[:,None,:,None],0.).half()
    original=torch.where(((scores[:,1]>old_cut)&eligible.any(1))[:,None],old,ref)
    other_options=torch.where(common.repeat_interleave(width,1)[:,None],old_menu,ref[:,None])
    return end,ref,menu,other_options,original,data,common,scores[:,1]


class PairedRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.LayerNorm(2*DIMS),nn.Linear(2*DIMS,64),nn.SiLU(),nn.Linear(64,48))
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,72),nn.SiLU(),nn.Linear(72,3))

    def forward(self,features,support):
        x=self.local(torch.cat((features,features-features[:,:1]),-1))
        mask=support[:,None,:,None]
        mean=(x*mask).sum(2)/support.sum(1).clamp_min(1)[:,None,None]
        peak=x.masked_fill(~mask,-100.).amax(2).clamp_min(-32.)
        joined=torch.cat((mean,peak),-1)
        context=joined.mean(1,keepdim=True).expand_as(joined)
        return self.head(torch.cat((joined,context),-1))


def value(output,protect=True):
    gain,harm=(output[...,:2]-output.new_tensor((4.,6.)).log()).sigmoid().unbind(-1)
    return gain-(2.75 if protect else 1.25)*harm+.12*output[...,2]


def train_rank(panes,side):
    x,s,score,hit,margin=(torch.cat(t) for t in zip(*panes,strict=True))
    del score
    outcomes=hit[:,1:1+len(NAMES)]
    reference=hit[:,:1]
    change=outcomes.long()-reference.long()
    gap=((margin[:,1:1+len(NAMES)]-margin[:,:1])/.22).asinh()
    possible=torch.where(s.any(1))[0]
    diff=torch.where(s.any(1)&(change!=change[:,:1]).any(1))[0]
    rng=torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model=PairedRank().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00044,weight_decay=.006)
    if not len(possible):
        raise ValueError("No source packets with physically supported paired mixtures")
    for step in range(1,RANK_STEPS+1):
        sampled=possible[torch.randint(len(possible),(72,),generator=rng)]
        if len(diff):
            contrast=diff[torch.randint(len(diff),(24,),generator=rng)]
            sampled=torch.cat((sampled,contrast))
        z=model(x[sampled].cuda().float(),s[sampled].cuda())
        y=change[sampled].cuda()
        events=torch.stack((y>0,y<0),-1).float()
        cls=F.binary_cross_entropy_with_logits(z[:72,:,:2],events[:72],pos_weight=z.new_tensor((4.,6.)))
        m=F.smooth_l1_loss(z[...,2],gap[sampled].cuda())
        better=y[:,:,None]>y[:,None,:]
        cost=1.+1.5*(y[:,None,:]<0)
        v=value(z)
        pair=(cost*better*F.softplus(.06+v[:,None,:]-v[:,:,None])).sum()/better.sum().clamp_min(1)
        loss=cls+.65*m+.50*pair
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,800,1600,RANK_STEPS):
            print("PAWR_RATIO_RANK_FIT",side,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


def ranking(scores):
    raw=value(scores,False)
    safe=value(scores,True)
    default=torch.zeros_like(raw[:,0],dtype=torch.long)
    # Extra headroom for a mixture must be supported relative to both of its single-branch controls.
    dura=torch.tensor(OWN_DURA,device=scores.device)
    gain=torch.tensor(OWN_GAIN,device=scores.device)
    mixed=torch.tensor(JOINT,device=scores.device)
    competitor=torch.maximum(safe[:,dura],safe[:,gain])
    stable=safe.clone()
    stable[:,mixed]-=.05+.45*(competitor[:,mixed]-safe[:,mixed]).clamp_min(0)
    return torch.stack((default,default+10,raw.argmax(1),stable.argmax(1)),1)


class Adoption(nn.Module):
    def __init__(self):
        super().__init__()
        self.window=nn.Sequential(nn.LayerNorm(DIMS),nn.Linear(DIMS,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.packet=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
        self.risk=nn.Sequential(nn.LayerNorm(70),nn.Linear(70,64),nn.SiLU(),nn.Linear(64,2))
        self.register_buffer("weights",torch.ones(4))

    def forward(self,features,support,z,chosen):
        x=self.window(features)
        mask=support[:,None,:,None]
        v=(x*mask).sum(2)/support.sum(1).clamp_min(1)[:,None,None]
        context=torch.cat((v.mean(1),v.amax(1)),-1)
        rr=torch.arange(len(features),device=features.device)[:,None]
        a=v[rr,chosen]
        z0=z[rr,chosen]
        z1=z[:,0][:,None].expand_as(z0)
        conf=self.risk(torch.cat((a,context[:,None,:32].expand_as(a),z0,z1),-1))
        return self.packet(context),conf

    def merit(self,p,c):
        wrong,possible=(p-self.weights[:2].log()).sigmoid().unbind(-1)
        repair,harm=(c-self.weights[2:].log()).sigmoid().unbind(-1)
        chance=wrong*possible
        return chance,chance[:,None]*repair-2.5*(1.-wrong[:,None])*harm


@torch.no_grad()
def policy_data(model,pane,batch):
    f,s,score,hit,_=pane
    rows=[]
    for i,j in zip(f.split(batch),s.split(batch),strict=True):
        z=model(i.cuda().float(),j.cuda())
        rows.append((z.cpu(),ranking(z).cpu()))
    z,choice=tuple(torch.cat(q) for q in zip(*rows,strict=True))
    return z,choice


def train_gate(panes,rank,side,batch):
    pack=[(*p,*policy_data(rank,p,batch)) for p in panes]
    f,s,score,hit,margin,z,selected=(torch.cat(t) for t in zip(*pack,strict=True))
    del score,margin
    rd=torch.arange(len(f))
    ref=hit[:,0]
    actual=hit[:,1:1+len(NAMES)]
    opportunity=~ref&actual.any(1)
    choices=actual[rd[:,None],selected]
    target_packet=torch.stack((~ref,actual.any(1)),1)
    use_packet=torch.stack((torch.ones_like(ref),~ref),1)
    target_choice=torch.stack((choices,~choices),-1)
    use_choice=torch.stack((opportunity,ref),-1)[:,None].expand_as(target_choice)
    eligible=torch.where(s.any(1))[0]
    if not len(eligible):
        raise ValueError("No source packets with support for mixture admission")
    def odds(target,mask):
        return ((~target&mask).sum(0)/(target&mask).sum(0).clamp_min(1)).float().sqrt().clamp(1.,24.)
    e=eligible
    ap=odds(target_packet[e],use_packet[e])
    ac=odds(target_choice[e].flatten(0,1),use_choice[e].flatten(0,1))
    rng=torch.Generator().manual_seed(SEED+1)
    torch.manual_seed(SEED+1)
    model=Adoption().cuda()
    model.weights.copy_(torch.cat((ap,ac)).cuda())
    opt=torch.optim.AdamW(model.parameters(),lr=.00042,weight_decay=.006)
    for step in range(1,GATE_STEPS+1):
        i=eligible[torch.randint(len(eligible),(96,),generator=rng)]
        p,q=model(f[i].cuda().float(),s[i].cuda(),z[i].cuda(),selected[i].cuda())
        wp,wc=use_packet[i].cuda(),use_choice[i].cuda()
        ce=F.binary_cross_entropy_with_logits(p,target_packet[i].float().cuda(),pos_weight=model.weights[:2],reduction="none")
        risk=F.binary_cross_entropy_with_logits(q,target_choice[i].float().cuda(),pos_weight=model.weights[2:],reduction="none")
        loss=(ce*wp).sum()/wp.sum().clamp_min(1)+(risk*wc).sum()/wc.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,700,1400,GATE_STEPS):
            print("PAWR_RATIO_ADOPTION_FIT",side,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def decisions(rank,gate,pane,batch):
    f,s,old,*_=pane
    z,picks=policy_data(rank,pane,batch)
    rows=[]
    for x,m,p,a,b in zip(f.split(batch),s.split(batch),z.split(batch),picks.split(batch),old.split(batch),strict=True):
        packet,choice=gate(x.cuda().float(),m.cuda(),p.cuda(),a.cuda())
        common,net=gate.merit(packet,choice)
        rows.append(torch.stack((b.cuda()[:,None].expand_as(net),common[:,None].expand_as(net),net),2).cpu())
    scores=torch.cat(rows)
    if not bool(scores.isfinite().all()):
        raise ValueError("Nonfinite mixture rank or adoption score")
    return picks,scores


@torch.no_grad()
def cache(project,side,paths,parent,direction,rank,members,reader,bank,rows,batch,role):
    old_cut=cg.cross.previous.cutoff(project,side)
    if role!="cal":
        label=torch.cat([reader(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if role=="held":
        pa,amp,dose,limit=compact.teacher(project,side)
    panels=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        parts=[]
        for i in range(0,len(packets),batch):
            y=packets[i:i+batch].cuda()
            end,ref,menu,old,previous,f,s,admit=observe(y,paths,parent,rank,direction,members,old_cut)
            hit=torch.empty((len(y),0),device=y.device,dtype=torch.bool)
            margin=torch.empty((len(y),0),device=y.device)
            if role!="cal":
                opts=torch.cat((ref[:,None],menu),1)
                if role=="held":
                    baseline=torch.stack((end[:,0 if side=="wisig" else 1],compact.forward(pa,amp,dose,limit,y),previous),1)
                    opts=torch.cat((opts, baseline, old),1)
                logits=study.classified(reader,opts,batch,dual.identity.CLASSES_PER_SIDE[side])
                target=label[i:i+len(y)]
                margin=cg.fusion.stage.target_margin(logits,target)
                hit=logits.argmax(2)==target[:,None]
            parts.append(tuple(t.cpu() for t in (f,s,admit,hit,margin)))
        pane=tuple(torch.cat(v) for v in zip(*parts,strict=True))
        if not all(bool(t.isfinite().all()) for t in pane):
            raise ValueError("Invalid waveform or candidate-response cache")
        panels.append(pane)
        print("PAWR_RATIO_CACHE",side,role,scene,len(rows),flush=True)
    return panels


def evaluate(pane,decision,cuts):
    _,s,_,hit,_=pane
    picks,score=decision
    ref=hit[:,0]
    n=len(NAMES)
    option=hit[:,1:1+n]
    native,pawr,previous=hit[:,1+n:4+n].T
    old=hit[:,4+n:]
    can=s.any(1)
    order=torch.where(can)[0]
    possible=~ref&can
    all_old=old.any(1)
    any_single=option[:,(1,5,8,12)].any(1)
    any_joint=option[:,JOINT].any(1)
    new_oracle=possible&~all_old
    ramp={}
    row=torch.arange(len(ref))
    compare=residual.fixed.robust.compare
    every=torch.ones_like(ref)
    dura=torch.tensor(OWN_DURA)
    gain=torch.tensor(OWN_GAIN)
    mixed=torch.tensor(JOINT)
    for i,rate in enumerate(RATES):
        r=ramp[str(rate)]={}
        for j,policy in enumerate(RANKS):
            a=picks[:,j]
            candidate=option[row,a]
            own=option[row,dura[a]]
            other=option[row,gain[a]]
            r[policy]={}
            for k,gate in enumerate(GATES):
                v=score[:,j,k]
                relevant=order[v[order].argsort(descending=True,stable=True)]
                matched=torch.zeros_like(can)
                matched[relevant[:round(rate*len(ref))]]=True
                phase=r[policy][gate]={}
                for name,write in (("matched",matched),("calibrated",can&(v>cuts[i,j,k]))):
                    final=torch.where(write,candidate,ref)
                    joint=write&torch.isin(a,mixed)
                    phase[name]=dict(writes=int(write.sum()),windows=int(s[write].sum()),joint_writes=int(joint.sum()),
                        correct=int(final.sum()),vs_ref=compare(candidate,ref,write),vs_native=compare(final,native,every),
                        vs_pawr=compare(final,pawr,every),vs_previous=compare(final,previous,every),
                        vs_dura=compare(candidate,own,joint),vs_gain=compare(candidate,other,joint),
                        edit_oracle=int((write&possible&option.any(1)).sum()),
                        missed=int((write&possible&option.any(1)&~candidate).sum()),
                        harmed_with_safe_alternative=int((write&ref&~candidate&option.any(1)).sum()),
                        selected=torch.bincount(a[write],minlength=n).tolist())
    return dict(rows=len(ref),supported=len(order),native=int(native.sum()),pawr=int(pawr.sum()),previous=int(previous.sum()),
        reference=int(ref.sum()),legacy_oracle=int((possible&all_old).sum()),single_new=int((new_oracle&any_single).sum()),
        joint_new_only=int((new_oracle&any_joint&~any_single).sum()),
        library_oracle=int((possible&(all_old|option.any(1))).sum()),rates=ramp)


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    study.smoke(paths,parent,reader,side)
    branches=load_paths(project,side)
    rank0,direction=adoption.load_rank(project,side),residual.fixed.robust.frozen_raw(project,side)
    args=project,side,paths,parent,direction,rank0,branches,reader
    y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
    positions=observe(y,paths,parent,rank0,direction,branches,cg.cross.previous.cutoff(project,side))
    if positions[2].shape!=(len(y),len(NAMES),y.shape[-1]):
        raise ValueError("Equal-dose mixture no-query candidate layout differs")
    x,s,old=positions[-3:]
    empty=x.new_empty((len(y),0))
    with torch.no_grad():
        chosen,score=decisions(PairedRank().cuda().eval(),Adoption().cuda().eval(),
                               (x.cpu(),s.cpu(),old.cpu(),empty,empty),batch)
        if score.shape!=(len(y),len(RANKS),len(GATES)) or (chosen>=len(NAMES)).any():
            raise ValueError("Mixture decision smoke failed for actual waveform features")
    print("PAWR_RATIO_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    training,(fit,gate_fit,cal),held,panels=source_roles(project,side)
    rank=train_rank(cache(*args,training,fit,batch,"fit"),side)
    gate=train_gate(cache(*args,training,gate_fit,batch,"adopt"),rank,side,batch)
    calibrating=cache(*args,training,cal,batch,"cal")[1:]
    evaluated=torch.cat([decisions(rank,gate,p,batch)[1][p[1].any(1)] for p in calibrating])
    if not len(evaluated):
        raise ValueError("No IQ-only calibration support for mixture actions")
    cuts=torch.quantile(evaluated,torch.tensor([1.-r for r in RATES]),dim=0)
    compact.save(out/"ratio-fusion.pt",dict(side=side,rank=rank.state_dict(),gate=gate.state_dict(),cuts=cuts,
                                            names=NAMES,ranks=RANKS,gates=GATES,dose=DOSE))
    results=[[evaluate(p,decisions(rank,gate,p,batch),cuts) for p in cache(*args,held,h,batch,"held")] for h in panels]
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(fit),gate_fit=len(gate_fit),cal=len(cal),
        hold=[len(h) for h in panels],panels=results,ranks=RANKS,gates=GATES,names=NAMES,
        fresh_held=side=="wisig",dose=DOSE,elapsed_seconds=time.perf_counter()-start,
        claim="Same-side source U. LoRa held physical packets repeat 1613; WiSig held roles are new."))
    print("PAWR_RATIO_FUSION_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
