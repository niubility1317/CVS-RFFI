"""Train joint window placement and independently learn how to keep clean packets safe."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_window_allocation as spatial


ratio,cg,eq,study,prior,compact,dual=spatial.ratio,spatial.cg,spatial.eq,spatial.study,spatial.prior,spatial.compact,spatial.dual
SEED,POSITION_STEPS,ADOPTION_STEPS=2026121653,2500,2400
DOSE,RATES=ratio.DOSE,ratio.RATES
GLOBAL=(0,5,1,3,12,8,10)
NAMES=("legacy","physical_dura","physical_gain","physical_half","guided_dura","guided_gain","guided_half")+spatial.NAMES
RANKS=("legacy","guided_half","physical_receive","spatial_policy","spatial_safe")
ADOPTIONS=("legacy","opportunity","risk","clean_risk")
DURA=(0,1,1,1,4,4,4)+(1,)*spatial.N+(4,)*spatial.N
GAIN=(0,2,2,2,5,5,5)+(2,)*spatial.N+(5,)*spatial.N
REFERENCE=(0,3,3,3,6,6,6)+(3,)*spatial.N+(6,)*spatial.N
JOINT=(3,6,*range(7,len(NAMES)))


def source_roles(project,side):
    op=ratio.residual.symmetric.opportunity
    sym=ratio.residual.symmetric
    rr=ratio.residual
    earlier=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
             (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED))
    train,roles=ratio.adoption.source(project,side,sizes=op.SIZES,seed=op.SEED,
        exclude_adoption=True,exclude_partitions=earlier,selected_roles=(0,1,2))
    if side=="lora":
        hold,(*_,first,second)=rr.source_roles(project,side,reuse_source_fit=True)
        panels=(first,second)
    else:
        excluded=earlier+((op.SIZES,op.SEED),(sym.SIZES,sym.SEED),(rr.SIZES,rr.SEED),
                          ((450,450),ratio.SEED),((450,450),spatial.SEED))
        hold,panels=ratio.adoption.source(project,side,sizes=(450,450),seed=SEED,
                                         exclude_adoption=True,exclude_partitions=excluded)
    ids=hold["physical_u_rows"][[*panels[0].tolist(),*panels[1].tolist()]]
    if not set(train["physical_u_rows"].tolist()).isdisjoint(ids.tolist()):
        raise ValueError("Window policy training overlaps its held physical packets")
    return train,roles,hold,panels


@torch.no_grad()
def observe(y,paths,parent,rank,direction,members,old_cut):
    end,mid=paths(y)
    _,ref,menu,legacy,previous,f,s,score=ratio.observe(y,lambda _: (end,mid),parent,rank,direction,members,old_cut)
    width=y.shape[-1]//s.shape[-1]
    dmenu=(menu-ref[:,None]).unflatten(-1,(-1,width))
    layouts=[]
    applied=[]
    for d,g in ((5,1),(12,8)):
        merit=(f[:,d,:,12]-f[:,g,:,12]).float()
        layout=spatial.allocation(s,merit)
        layouts.append(layout)
        applied.append(torch.where(layout[...,None],dmenu[:,d:d+1],dmenu[:,g:g+1]))
    labels=torch.cat(layouts,1)
    common=s&((labels&s[:,None]).any(-1)&(~labels&s[:,None]).any(-1)).all(1)[:,None]
    smask=common.repeat_interleave(width,dim=1)
    choices=torch.cat((menu[:,GLOBAL],ref[:,None]+torch.cat(applied,1).flatten(-2)),1)
    choices=torch.where(smask[:,None],choices,ref[:,None])
    wide=torch.cat((legacy,menu),1)
    legacy=torch.where(smask[:,None],wide,ref[:,None])
    raw=y.unflatten(-1,(-1,width))
    actual=eq.power((choices-ref[:,None]).unflatten(-1,(-1,width))).sqrt()
    expected=DOSE*eq.power(raw).sqrt()*common
    if not bool(choices.isfinite().all()) or (
            (actual-expected[:,None]).abs()/eq.power(y).sqrt().clamp_min(1e-7)[:,None,None]).amax()>1e-6:
        raise ValueError("Window policy changed common physical edit dose")
    h,error,drift=cg.cross.crossfit(y,ref,width)
    other=(end-ref[:,None]).abs().square().mean(-1).argmax(1)
    base=cg.cross.describe(y,choices,ref,end[torch.arange(len(y),device=y.device),other],h,error,drift,width)
    left=f[:,GLOBAL,:,14:19].float()
    coherence=torch.stack((f[:,5,:,15].float(),f[:,12,:,15].float()),1).repeat_interleave(spatial.N,1)
    merit=torch.stack((f[:,5,:,12]-f[:,1,:,12],f[:,12,:,12]-f[:,8,:,12]),1).float()
    margin=merit.repeat_interleave(spatial.N,1)
    family=torch.cat((torch.zeros_like(margin[:,:spatial.N]),torch.ones_like(margin[:,spatial.N:])),1)
    right=torch.stack((labels.float(),coherence,margin,family,torch.ones_like(margin)),dim=-1)
    features=torch.cat((base,torch.cat((left,right),1)),-1).clamp(-32.,32.)
    features=features.masked_fill(~common[:,None,:,None],0.).half()
    level=eq.power(y).sqrt().clamp_min(1e-7)
    # Unmasked IQ evidence is reserved for recognizing clean packets before any write.
    energy=lambda z:eq.power(z).sqrt()/level
    raw_context=torch.stack((energy(y-ref),energy(y-end[:,0]),energy(y-end[:,1]),energy(end[:,0]-end[:,1]),
        energy(end[:,0]-mid[:,0]),energy(end[:,1]-mid[:,1]),energy(error),drift/level,
        common.float().mean(1),score),1).clamp(-16.,16.)
    return end,ref,choices,legacy,previous,features,raw_context,common,score


class Position(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.LayerNorm(2*ratio.DIMS),nn.Linear(2*ratio.DIMS,64),nn.SiLU(),nn.Linear(64,48))
        self.temporal=nn.Sequential(nn.Conv1d(48,48,3,padding=1),nn.SiLU())
        self.head=nn.Sequential(nn.LayerNorm(154),nn.Linear(154,80),nn.SiLU(),nn.Linear(80,4))

    def forward(self,f,context,support,comparison=REFERENCE):
        same=f[:,torch.as_tensor(comparison,device=f.device)]
        x=self.local(torch.cat((f,(f-same).clamp(-16.,16.)),-1))
        b,a,w,h=x.shape
        grouped=self.temporal(x.reshape(b*a,w,h).transpose(1,2)).transpose(1,2).reshape_as(x)
        x=x+grouped
        mask=support[:,None,:,None]
        average=(x*mask).sum(2)/support.sum(1).clamp_min(1)[:,None,None]
        peak=x.masked_fill(~mask,-100.).amax(2).clamp_min(-32.)
        peer=average[:,7:].mean(1,keepdim=True).expand_as(average)
        return self.head(torch.cat((average,peak,peer,context[:,None].expand(-1,a,-1)),-1))


def merit(z,protect):
    gain,harm=(z[...,:2]-z.new_tensor((4.,6.)).log()).sigmoid().unbind(-1)
    return gain-(2.25 if protect else 1.)*harm+.14*z[...,2]+.06*z[...,3]


def policy(z):
    zero=torch.zeros(len(z),device=z.device,dtype=torch.long)
    ready=merit(z,False)
    careful=merit(z,True)
    half=careful[:,torch.as_tensor(REFERENCE,device=z.device)]
    # Require some predicted support to replace the corresponding equal global mix.
    careful[:,7:]-=.18*(half[:,7:]-careful[:,7:]).clamp_min(0)
    return torch.stack((zero,zero+6,zero+11,ready.argmax(1),careful.argmax(1)),1)


def train_position(panes,side):
    f,c,s,score,hit,m,clean=(torch.cat(v) for v in zip(*panes,strict=True))
    ref=hit[:,:1]
    options=hit[:,1:1+len(NAMES)]
    outcome=options.long()-ref.long()
    margin=m[:,1:1+len(NAMES)]
    delta=((margin-m[:,:1])/.20).asinh()
    either=torch.maximum(margin[:,DURA],margin[:,GAIN])
    interaction=((margin-either)/.20).asinh()
    eligible=torch.where(s.any(1))[0]
    rare=torch.where(s.any(1)&((outcome!=outcome[:,:1]).any(1)))[0]
    if not len(eligible):
        raise ValueError("Empty spatial candidate support on legal rank fit")
    rng=torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model=Position().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00044,weight_decay=.006)
    for step in range(1,POSITION_STEPS+1):
        i=eligible[torch.randint(len(eligible),(72,),generator=rng)]
        if len(rare):
            i=torch.cat((i,rare[torch.randint(len(rare),(20,),generator=rng)]))
        z=model(f[i].float().cuda(),c[i].cuda(),s[i].cuda())
        y=outcome[i].cuda()
        event=torch.stack((y>0,y<0),-1).float()
        ce=F.binary_cross_entropy_with_logits(z[:72,:,:2],event[:72],pos_weight=z.new_tensor((4.,6.)))
        m_loss=F.smooth_l1_loss(z[:72,:,2],delta[i[:72]].cuda())
        joint=F.smooth_l1_loss(z[:72,7:,3],interaction[i[:72],7:].cuda())
        gain=merit(z,True)
        better=y[:,:,None]>y[:,None,:]
        contrast=(F.softplus(.08+gain[:,None,:]-gain[:,:,None])*better*(1.+1.5*(y[:,None,:]<0))).sum()/better.sum().clamp_min(1)
        loss=ce+.55*m_loss+.40*joint+.60*contrast
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,800,1600,POSITION_STEPS):
            print("PAWR_WINDOW_POSITION_FIT",side,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


class PassGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.window=nn.Sequential(nn.LayerNorm(ratio.DIMS),nn.Linear(ratio.DIMS,48),nn.SiLU(),nn.Linear(48,32))
        self.common=nn.Sequential(nn.LayerNorm(74),nn.Linear(74,64),nn.SiLU(),nn.Linear(64,3))
        self.conditional=nn.Sequential(nn.LayerNorm(78),nn.Linear(78,64),nn.SiLU(),nn.Linear(64,2))
        self.register_buffer("class_weight",torch.ones(4))

    def forward(self,f,c,s,z,a):
        win=self.window(f)
        mask=s[:,None,:,None]
        pooled=(win*mask).sum(2)/s.sum(-1).clamp_min(1)[:,None,None]
        context=torch.cat((pooled.mean(1),pooled.amax(1),c),-1)
        common=self.common(context)
        row=torch.arange(len(f),device=f.device)[:,None]
        view=pooled[row,a]
        status=self.conditional(torch.cat((view,context[:,None,:42].expand(-1,a.shape[1],-1),z[row,a]),-1))
        return common,status

    def values(self,b,r):
        wrong,available=(b[:,:2]-self.class_weight[:2].log()).sigmoid().unbind(-1)
        clean=b[:,2].sigmoid()
        repair,harm=(r-self.class_weight[2:].log()).sigmoid().unbind(-1)
        opportunity=wrong*available
        score=opportunity[:,None]*repair-2.5*(1.-wrong[:,None])*harm
        return opportunity,score,score-.55*clean[:,None],clean


@torch.no_grad()
def positions(model,pane,batch):
    f,c,s,_,_,_,_=pane
    output=[]
    for x,y,z in zip(f.split(batch),c.split(batch),s.split(batch),strict=True):
        h=model(x.cuda().float(),y.cuda(),z.cuda())
        output.append((h.cpu(),policy(h).cpu()))
    return tuple(torch.cat(t) for t in zip(*output,strict=True))


def train_gate(panes,model,side,batch):
    data=[(*p,*positions(model,p,batch)) for p in panes]
    f,c,s,score,hit,margin,clean,z,a=(torch.cat(v) for v in zip(*data,strict=True))
    ref=hit[:,0]
    outcomes=hit[:,1:1+len(NAMES)]
    choices=outcomes[torch.arange(len(ref))[:,None],a]
    opp=~ref&outcomes.any(1)
    t0=torch.stack((~ref,outcomes.any(1)),1)
    m0=torch.stack((torch.ones_like(ref),~ref),1)
    t1=torch.stack((choices,~choices),-1)
    m1=torch.stack((opp,ref),-1)[:,None].expand_as(t1)
    eligible=torch.where(s.any(1))[0]
    if not len(eligible):
        raise ValueError("Empty spatial support on legal admission fit")
    def odds(t,m):
        return ((~t&m).sum(0)/(t&m).sum(0).clamp_min(1)).float().sqrt().clamp(1.,24.)
    weights=torch.cat((odds(t0[eligible],m0[eligible]),
                       odds(t1[eligible].flatten(0,1),m1[eligible].flatten(0,1)))).cuda()
    rng=torch.Generator().manual_seed(SEED+1)
    torch.manual_seed(SEED+1)
    gate=PassGate().cuda()
    gate.class_weight.copy_(weights)
    opt=torch.optim.AdamW(gate.parameters(),lr=.00042,weight_decay=.008)
    for step in range(1,ADOPTION_STEPS+1):
        i=eligible[torch.randint(len(eligible),(96,),generator=rng)]
        b,r=gate(f[i].float().cuda(),c[i].cuda(),s[i].cuda(),z[i].cuda(),a[i].cuda())
        w0,w1=m0[i].cuda(),m1[i].cuda()
        a0=F.binary_cross_entropy_with_logits(b[:,:2],t0[i].float().cuda(),pos_weight=weights[:2],reduction="none")
        a1=F.binary_cross_entropy_with_logits(r,t1[i].float().cuda(),pos_weight=weights[2:],reduction="none")
        cl=F.binary_cross_entropy_with_logits(b[:,2],clean[i].float().cuda())
        loss=(a0*w0).sum()/w0.sum().clamp_min(1)+(a1*w1).sum()/w1.sum().clamp_min(1)+.55*cl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,800,1600,ADOPTION_STEPS):
            print("PAWR_WINDOW_GUARD_FIT",side,step,float(loss.detach()),flush=True)
    return gate.eval().requires_grad_(False)


@torch.no_grad()
def decisions(model,gate,pane,batch):
    f,c,s,old,*_=pane
    z,chosen=positions(model,pane,batch)
    args=(f,c,s,z,chosen,old)
    score,clean=[],[]
    for x,ct,m,g,a,o in zip(*(v.split(batch) for v in args),strict=True):
        b,r=gate(x.cuda().float(),ct.cuda(),m.cuda(),g.cuda(),a.cuda())
        p,net,guard,cl=gate.values(b,r)
        score.append(torch.stack((o.cuda()[:,None].expand_as(net),p[:,None].expand_as(net),net,guard),2).cpu())
        clean.append(cl.cpu())
    score,clean=torch.cat(score),torch.cat(clean)
    if not bool(score.isfinite().all() and clean.isfinite().all()):
        raise ValueError("Invalid spatial policy or clean guard score")
    return chosen,score,clean


@torch.no_grad()
def cache(project,side,paths,parent,rank,direction,members,reader,bank,rows,batch,role):
    cutoff=cg.cross.previous.cutoff(project,side)
    if role!="cal":
        label=torch.cat([reader(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if role=="held":
        pa,amp,dose,limit=compact.teacher(project,side)
    out=[]
    for view,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        parts=[]
        for j in range(0,len(packets),batch):
            y=packets[j:j+batch].cuda()
            end,ref,a,old,previous,f,context,s,score=observe(y,paths,parent,rank,direction,members,cutoff)
            hit=torch.empty((len(y),0),dtype=torch.bool,device=y.device)
            margin=torch.empty((len(y),0),device=y.device)
            if role!="cal":
                candidates=torch.cat((ref[:,None],a),1)
                if role=="held":
                    base=torch.stack((end[:,0 if side=="wisig" else 1],compact.forward(pa,amp,dose,limit,y),previous),1)
                    candidates=torch.cat((candidates,base,old),1)
                logits=study.classified(reader,candidates,batch,dual.identity.CLASSES_PER_SIDE[side])
                label_now=label[j:j+len(y)]
                hit=logits.argmax(2)==label_now[:,None]
                margin=cg.fusion.stage.target_margin(logits,label_now)
            parts.append(tuple(t.cpu() for t in (f,context,s,score,hit,margin,torch.full((len(y),),view==0,device=y.device))))
        pane=tuple(torch.cat(col) for col in zip(*parts,strict=True))
        if not all(bool(t.isfinite().all()) for t in pane):
            raise ValueError("Invalid IQ or spatial candidate response")
        print("PAWR_WINDOW_POLICY_CACHE",side,role,view,len(rows),flush=True)
        out.append(pane)
    return out


def evaluate(pane,decision,threshold,guard):
    _,_,s,_,hit,_,_=pane
    actions,score,clean=decision
    k=len(NAMES)+1
    ref=hit[:,0]
    v=hit[:,1:k]
    native,pawr,previous=hit[:,k:k+3].T
    old=hit[:,k+3:]
    can=s.any(1)
    candidates=torch.where(can)[0]
    whole=torch.ones_like(ref)
    row=torch.arange(len(ref))
    dura=torch.tensor(DURA)
    gain=torch.tensor(GAIN)
    shared=torch.tensor(REFERENCE)
    joint=torch.tensor(JOINT)
    compare=ratio.residual.fixed.robust.compare
    r={}
    for i,rate in enumerate(RATES):
        cell=r[str(rate)]={}
        for j,name in enumerate(RANKS):
            a=actions[:,j]
            chosen=v[row,a]
            spatial_write=a>=7
            is_joint=torch.isin(a,joint)
            alt0=v[row,dura[a]]
            alt1=v[row,gain[a]]
            alt2=v[row,shared[a]]
            cell[name]={}
            for g,rule in enumerate(ADOPTIONS):
                z=score[:,j,g]
                order=candidates[z[candidates].argsort(descending=True,stable=True)]
                top=torch.zeros_like(ref)
                top[order[:round(rate*len(ref))]]=True
                hard=can&(z>threshold[i,j,g])
                masks={"matched":top,"calibrated":hard}
                if g==len(ADOPTIONS)-1:
                    masks["clean_floor"]=can&(z>guard[i,j])
                leaf=cell[name][rule]={}
                for mode,write in masks.items():
                    final=torch.where(write,chosen,ref)
                    both=write&is_joint
                    w=write&spatial_write
                    leaf[mode]=dict(writes=int(write.sum()),joint=int(both.sum()),spatial=int(w.sum()),
                        correct=int(final.sum()),vs_ref=compare(chosen,ref,write),vs_native=compare(final,native,whole),
                        vs_pawr=compare(final,pawr,whole),vs_previous=compare(final,previous,whole),
                        vs_dura=compare(chosen,alt0,both),vs_gain=compare(chosen,alt1,both),vs_equal=compare(chosen,alt2,w),
                        selection=torch.bincount(a[write],minlength=len(NAMES)).tolist(),
                        admitted_opportunity=int((write&~ref&v.any(1)).sum()),
                        missed=int((write&~ref&v.any(1)&~chosen).sum()),
                        avoidable_harm=int((write&ref&~chosen&v.any(1)).sum()))
    available=can&~ref
    baseline=old.any(1)|v[:,:7].any(1)
    return dict(rows=len(ref),support=len(candidates),native=int(native.sum()),pawr=int(pawr.sum()),previous=int(previous.sum()),
        reference=int(ref.sum()),base_oracle=int((available&baseline).sum()),all_oracle=int((available&(baseline|v[:,7:].any(1))).sum()),
        spatial_exclusive=int((available&~baseline&v[:,7:].any(1)).sum()),mean_predicted_clean=float(clean.mean()),rates=r)


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    study.smoke(paths,parent,reader,side)
    models=ratio.load_paths(project,side)
    rank,dir_model=ratio.adoption.load_rank(project,side),ratio.residual.fixed.robust.frozen_raw(project,side)
    y=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    e,ref,a,old,prev,f,c,s,score=observe(y,paths,parent,rank,dir_model,models,cg.cross.previous.cutoff(project,side))
    empty=score.new_empty((len(y),0)).cpu()
    d=decisions(Position().cuda().eval(),PassGate().cuda().eval(),
        (f.cpu(),c.cpu(),s.cpu(),score.cpu(),empty,empty,torch.zeros(len(y),dtype=torch.bool)),batch)
    if a.shape!=(len(y),len(NAMES),y.shape[-1]) or d[1].shape!=(len(y),len(RANKS),len(ADOPTIONS)):
        raise ValueError("Incorrect real-checkpoint window allocation or gate layout")
    print("PAWR_WINDOW_POLICY_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,(fit,gate_fit,cal),test,holds=source_roles(project,side)
    args=project,side,paths,parent,rank,dir_model,models,reader
    model=train_position(cache(*args,bank,fit,batch,"fit"),side)
    gate=train_gate(cache(*args,bank,gate_fit,batch,"adopt"),model,side,batch)
    cal_panes=cache(*args,bank,cal,batch,"cal")
    predicted=[decisions(model,gate,p,batch) for p in cal_panes]
    practical=torch.cat([d[1][p[2].any(1)] for p,d in zip(cal_panes[1:],predicted[1:],strict=True)])
    clean=predicted[0][1][cal_panes[0][2].any(1),:,-1]
    if not len(practical) or not len(clean):
        raise ValueError("Window policy needs eligible IQ-only clean and disturbed calibration")
    threshold=torch.quantile(practical,torch.tensor([1.-r for r in RATES]),dim=0)
    guard=torch.maximum(threshold[:,:,-1],clean.quantile(.995,dim=0))
    compact.save(out/"window-policy.pt",dict(side=side,rank=model.state_dict(),gate=gate.state_dict(),
        actions=NAMES,ranks=RANKS,adoptions=ADOPTIONS,threshold=threshold,clean_floor=guard,dose=DOSE))
    test_panels=[[evaluate(p,decisions(model,gate,p,batch),threshold,guard) for p in cache(*args,test,h,batch,"held")] for h in holds]
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(fit),gate_fit=len(gate_fit),cal=len(cal),
        hold=[len(h) for h in holds],fresh_hold=side=="wisig",actions=NAMES,ranks=RANKS,adoptions=ADOPTIONS,
        dose=DOSE,panels=test_panels,elapsed_seconds=time.perf_counter()-start,
        claim="Same-source window policy and separate clean-risk admission. LoRa is U diagnostic replay of 1613."))
    print("PAWR_WINDOW_POLICY_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
