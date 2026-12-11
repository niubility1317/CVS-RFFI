"""Learn stage direction and dose from matched branch and adjacent-dose counterfactuals."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_stage_dose_audit as audit


q,s = audit.q,audit.s
SEED, STEPS = 2026121713, 2700
DOSES = audit.DOSES
FAMILIES, RATES = 4,(.05,.20,.50)
ARM = audit.JOINT[:FAMILIES]
NAMES = tuple(q.NAMES[i] for i in ARM)
ANCHOR = (len(DOSES)-1)*FAMILIES
READOUTS = ("physical_06","early_late_03","late_early_03","flat","adjacent","protected")
WEIGHTS = (3.,5.)


def source_roles(project,side):
    cg,ratio = q.cg,q.ratio
    sym = ratio.residual.symmetric
    op = sym.opportunity
    before = ((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
              (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED))
    bank,(fit,tune) = ratio.adoption.source(project,side,sizes=op.SIZES,seed=op.SEED,
        exclude_adoption=True,exclude_partitions=before,selected_roles=(0,1))
    tune = tune[::4]
    if side=="lora":
        held,(*_,a,b) = ratio.residual.source_roles(project,side,reuse_source_fit=True)
        panels = (a,b)
    else:
        used = before+((op.SIZES,op.SEED),(sym.SIZES,sym.SEED),(ratio.residual.SIZES,ratio.residual.SEED),
                       ((450,450),ratio.SEED),((450,450),q.m.previous.spatial.SEED),
                       ((450,450),q.m.previous.SEED),((450,450),q.m.SEED),
                       ((450,450),q.stage.SEED),((450,450),q.SEED),((450,450),s.SEED))
        held,panels = ratio.adoption.source(project,side,sizes=(450,450),seed=SEED,
                                           exclude_adoption=True,exclude_partitions=used)
    phys = held["physical_u_rows"][np.concatenate(panels)]
    if not set(bank["physical_u_rows"].tolist()).isdisjoint(phys.tolist()):
        raise ValueError("Dose-policy held packets overlap source fit/tune")
    return bank,fit,tune,held,panels


def curves(y,ref,waves,feature,support):
    width = y.shape[-1]//support.shape[-1]
    step = waves-ref[:,None]
    h,residual,_ = q.cg.cross.crossfit(y,ref,width)
    written = (q.cg.cross.delays(step)*h[:,None]).sum(-1).unflatten(-1,(-1,width))
    err = residual.unflatten(-1,(-1,width))
    level = q.eq.power(y).clamp_min(1e-8)
    lin = 2.*(err[:,None]*written.conj()).real.mean(-1)/level[:,None,None]
    quad = q.eq.power(written)/level[:,None,None]
    active = lin.new_tensor(DOSES)/q.DOSE
    t = active[None,:,None,None]
    transfer = (t*lin[:,None]-t.square()*quad[:,None])/q.DOSE
    data = torch.cat((feature[:,None].float().expand(-1,len(DOSES),-1,-1,-1),
         (lin/q.DOSE)[:,None,:,:,None].expand(-1,len(DOSES),-1,-1,-1),
         (quad/q.DOSE)[:,None,:,:,None].expand(-1,len(DOSES),-1,-1,-1),
         transfer[...,None],t.expand_as(transfer)[...,None]),-1)
    return data.clamp(-24.,24.).masked_fill(~support[:,None,None,:,None],0.).half()


@torch.no_grad()
def observe(y,state):
    refs,menu,f,c,support,opportunity,clean=q.observe(y,*state)
    ref=refs[:,1]
    doses=audit.same_support_doses(y,ref,menu,support).unflatten(2,(len(audit.JOINT),3))[:,:,:FAMILIES]
    feature=curves(y,ref,menu[:,ARM],f[:,ARM],support)
    return refs,doses,feature,c,support,opportunity,clean


def dense_iq(y,ref,waves,paired,width):
    r=ref.unflatten(-1,(-1,width))
    x=paired.unflatten(-1,(-1,width))
    target=q.cg.cross.oracle.clean.fit_without_window(x,r).flatten(-2)
    base=q.eq.power(ref-target)
    changed=q.eq.power(waves-target[:,None,None])
    scale=q.eq.power(y).clamp_min(1e-8)
    return ((base[:,None,None]-changed)/(q.DOSE*scale[:,None,None])).asinh()


@torch.no_grad()
def cache(project,side,state,reader,bank,rows,batch,role):
    clean=bank["clean"][rows.tolist()]
    labels=torch.cat([reader(x.cuda()) for x in clean.split(batch)]).argmax(1)
    if role=="held":
        pa,amp,dose,limit=q.compact.teacher(project,side)
    panes=[]
    for view,packets in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        chunks=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            refs,doses,f,c,s,a,cl=observe(y,state)
            raw,ref,dura,gain=refs.unbind(1)
            first=torch.stack((raw,ref),1)
            proxy=y.real.new_empty((len(y),0,0))
            if role=="fit":
                proxy=dense_iq(y,ref,doses[...,2,:],clean[i:i+len(y)].cuda(),y.shape[-1]//s.shape[-1])
            if role=="held":
                native=dura if side=="wisig" else gain
                fixed=q.compact.forward(pa,amp,dose,limit,y)
                first=torch.cat((first,torch.stack((native,fixed),1)),1)
            all_x=torch.cat((first,doses.flatten(1,3)),1)
            logits=q.study.classified(reader,all_x,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            label=labels[i:i+len(y)]
            hit=logits.argmax(2)==label[:,None]
            margin=q.cg.fusion.stage.target_margin(logits,label)
            chunks.append(tuple(z.cpu() for z in (f,c,s,a,cl,hit,margin,proxy)))
        v=tuple(torch.cat(x) for x in zip(*chunks,strict=True))
        if not all(bool(t.isfinite().all()) for t in v):
            raise ValueError("Invalid dose-policy fit or hold features")
        panes.append(v)
        print("PAWR_DOSE_POLICY_CACHE",side,role,view,len(rows),flush=True)
    return panes


class DoseHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.window=nn.Sequential(nn.LayerNorm(46),nn.Linear(46,48),nn.SiLU(),nn.Linear(48,32))
        self.trust=nn.Linear(32,1)
        self.output=nn.Sequential(nn.LayerNorm(109),nn.Linear(109,64),nn.SiLU(),nn.Linear(64,7))

    def forward(self,f,c,s,a):
        reference=f[:,-1:,0:1]
        x=self.window(torch.cat((f,(f-reference).clamp(-16.,16.)),-1))
        keep=s[:,None,None,:,None]
        count=s.sum(1).clamp_min(1)[:,None,None,None]
        mean=(x*keep).sum(3)/count
        weight=self.trust(x).masked_fill(~keep,-1.e4).softmax(3)
        peak=(x*weight*keep).sum(3)
        trend=mean-torch.cat((mean[:,:1],mean[:,:-1]),1)
        context=torch.cat((c,a,s.float().mean(1,keepdim=True)),1)[:,None,None].expand(-1,len(DOSES),FAMILIES,-1)
        return self.output(torch.cat((mean,peak,trend,context),-1))


def scores(z):
    gain,harm=(z[...,:2]-z.new_tensor(WEIGHTS).log()).sigmoid().unbind(-1)
    direct=gain-1.5*harm+.10*z[...,2]
    cumulative=z[...,3].clamp(-4.,4.).sinh().cumsum(1)
    relative=(cumulative-cumulative[:,-1:,0:1]).asinh()
    fitted=gain-2.*harm+.075*z[...,2]+.09*relative+.04*z[...,4:6].amin(-1)
    return direct.flatten(1),fitted.flatten(1)


def train(panes,side,limit):
    f,c,s,a,_,hit,m,proxy=(torch.cat(v) for v in zip(*panes,strict=True))
    exists=s.any(1)
    disturbed=(torch.arange(len(hit))>=len(panes[0][0]))&exists
    admitted=disturbed&(a[:,1]>limit)
    all_rows=torch.where(disturbed)[0]
    fit_rows=torch.where(admitted)[0]
    if not len(fit_rows):
        raise ValueError("Dose fit requires eligible source U write candidates")
    grid_hit=hit[:,2:].unflatten(1,(len(DOSES),FAMILIES,3))
    joint=grid_hit[...,2]
    h=joint.long()-joint[:,-1:,0:1].long()
    mg=m[:,2:].unflatten(1,(len(DOSES),FAMILIES,3))
    valley=mg[...,2]
    target=valley[:,-1:,0:1]
    gap=((valley-target)/.20).asinh()
    previous=torch.cat((m[:,1:2,None].expand(-1,1,FAMILIES),valley[:,:-1]),1)
    step=((valley-previous)/.20).asinh()
    ablation=((valley[...,None]-mg[...,:2])/.20).asinh()
    rare=torch.where(disturbed&(h!=0).flatten(1).any(1))[0]
    torch.manual_seed(SEED)
    rng=torch.Generator().manual_seed(SEED)
    model=DoseHead().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00038,weight_decay=.01)
    sample=lambda x,n:x[torch.randint(len(x),(n,),generator=rng)]
    for i in range(1,STEPS+1):
        seen=torch.cat((sample(all_rows,45),sample(fit_rows,45)))
        ix=torch.cat((seen,sample(rare,24))) if len(rare) else seen
        k=len(seen)
        z=model(f[ix].float().cuda(),c[ix].cuda(),s[ix].cuda(),a[ix].cuda())
        outcome=h[ix].cuda()
        target_event=torch.stack((outcome>0,outcome<0),-1).float()
        ce=F.binary_cross_entropy_with_logits(z[:k,...,:2],target_event[:k],pos_weight=z.new_tensor(WEIGHTS))
        g=F.smooth_l1_loss(z[:k,...,2],gap[seen].cuda())
        inc=F.smooth_l1_loss(z[:k,...,3],step[seen].cuda())
        branch=F.smooth_l1_loss(z[...,4:6],ablation[ix].cuda())
        physical=F.smooth_l1_loss(z[:k,...,6],proxy[seen].cuda())
        value=scores(z)[1]
        signs=outcome.flatten(1)
        prefer=signs[:,:,None]>signs[:,None,:]
        compare=(F.softplus(.06+value[:,None,:]-value[:,:,None])*prefer).sum()/prefer.sum().clamp_min(1)
        loss=ce+.40*g+.45*inc+.26*branch+.24*physical+.45*compare
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (1,900,1800,STEPS):
            print("PAWR_DOSE_POLICY_FIT",side,i,len(fit_rows),len(rare),float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def estimate(model,pane,batch):
    f,c,s,a,*_=pane
    return torch.cat([model(x.cuda().float(),g.cuda(),p.cuda(),z.cuda()).cpu()
                      for x,g,p,z in zip(*(x.split(batch) for x in (f,c,s,a)),strict=True)])


def calibrated_threshold(model,panes,batch,limit):
    values,outcomes=[],[]
    for pane in panes[1:]:
        _,_,s,a,_,hit,_,_=pane
        mask=s.any(1)&(a[:,1]>limit)
        z=scores(estimate(model,pane,batch))[1][mask]
        z[:,ANCHOR]=-1.e4
        peak,choice=z.max(1)
        h=hit[mask,2:].unflatten(1,(len(DOSES),FAMILIES,3))[...,2].flatten(1)
        values.append(peak)
        outcomes.append(h[torch.arange(len(h)),choice].long()-h[:,ANCHOR].long())
    v,y=torch.cat(values),torch.cat(outcomes)
    if not len(v):
        raise ValueError("Dose policy threshold fitting requires eligible source U")
    cut=torch.cat((v.quantile(torch.tensor([.5,.75,.9,.95])).clamp_min(0),v.new_tensor([0.]),v.amax()[None].clamp_min(0)+.01))
    best_key,best_cut=None,None
    for x in cut.unique(sorted=True):
        changed=v>x
        good=int(((y>0)&changed).sum())
        harm=int(((y<0)&changed).sum())
        count=int(changed.sum())
        key=(good-2*harm,-harm,-count)
        if best_key is None or key>best_key:
            best_key,best_cut=key,dict(cut=float(x),good=good,harm=harm,changed=count,eligible=len(v))
    return best_cut


def choose(z,cut):
    flat,path=scores(z)
    flat[:,ANCHOR]=0.
    path[:,ANCHOR]=0.
    p=flat.argmax(1)
    peak,adjacent=path.max(1)
    guarded=torch.where(peak>cut,adjacent,ANCHOR)
    zero=torch.zeros_like(p)
    return torch.stack((zero+ANCHOR,zero+FAMILIES+2,zero+FAMILIES+3,p,adjacent,guarded),1)


def evaluate(pane,choice,threshold,clean_cut):
    _,_,s,a,cl,hit,_,_=pane
    raw,ref,native,pawr=hit[:,:4].T
    b=hit[:,4:].unflatten(1,(len(DOSES)*FAMILIES,3))
    d,g,joint=b.unbind(2)
    row=torch.arange(len(hit))
    supported=s.any(1)
    action=joint[row[:,None],choice]
    old=joint[:,ANCHOR]
    every=torch.ones_like(ref)
    cmp=q.ratio.residual.fixed.robust.compare
    valid_rescue=~ref&supported&joint.any(1)
    result=dict(rows=len(hit),native=int(native.sum()),pawr=int(pawr.sum()),reference=int(ref.sum()),
                support=int(supported.sum()),oracle=int(valid_rescue.sum()),rates={})
    for k,rate in enumerate(RATES):
        page=result["rates"][str(rate)]={}
        fixed=supported&(a[:,1]>threshold[k])
        matched=q.stage.ranked_write(supported,a[:,1],rate)
        for style,write in (("matched",matched),("fixed",fixed)):
            fallback=(~write)&(cl>=clean_cut)
            base=torch.where(fallback,raw,ref)
            r=page[style]={}
            for i,name in enumerate(READOUTS):
                ix=choice[:,i]
                restored=action[:,i]
                final=torch.where(write,restored,base)
                r[name]=dict(writes=int(write.sum()),raw=int(fallback.sum()),
                    dose=torch.bincount(ix[write]//FAMILIES,minlength=len(DOSES)).tolist(),
                    actions=torch.bincount(ix[write],minlength=len(DOSES)*FAMILIES).tolist(),
                    changed=int((write&(ix!=ANCHOR)).sum()),vs_physical=cmp(restored,old,write),
                    vs_ref=cmp(restored,ref,write),vs_native=cmp(final,native,every),vs_pawr=cmp(final,pawr,every),
                    vs_dura=cmp(restored,d[row,ix],write),vs_gain=cmp(restored,g[row,ix],write),
                    raw_vs_ref=cmp(raw,ref,fallback),missed=int((valid_rescue&write&~restored).sum()),
                    rejected=int((valid_rescue&~write&restored).sum()))
    return result


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,parent,reader,side)
    state=(paths,parent,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
           q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    frozen=torch.load(project/"runs"/audit.PARENT/side/"stage-selector.pt",map_location="cpu",weights_only=True)
    if frozen["side"]!=side or tuple(frozen["names"])!=q.NAMES or frozen["dose"]!=q.DOSE:
        raise ValueError("Expected own-side frozen adoption and reference thresholds")
    threshold=frozen["threshold"][:,q.ADOPT.index("clean_opportunity")]
    clean_cut=frozen["clean_cut"][0]
    limit=float(threshold[RATES.index(.20)])
    torch.manual_seed(SEED)
    y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
    with torch.no_grad():
        _,waves,f,c,s,a,_=observe(y,state)
        score=DoseHead().cuda().eval()(f.float(),c,s,a)
    if waves.shape!=(2,len(DOSES),FAMILIES,3,y.shape[-1]) or not bool(score.isfinite().all()):
        raise ValueError("Unexpected real-checkpoint dose-policy waveform or neural features")
    print("PAWR_DOSE_POLICY_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,tune,held,panels=source_roles(project,side)
    args=project,side,state,reader
    rows=cache(*args,bank,fit,batch,"fit")
    model=train(rows,side,limit)
    del rows
    tuning=calibrated_threshold(model,cache(*args,bank,tune,batch,"tune"),batch,limit)
    q.compact.save(out/"dose-policy.pt",dict(side=side,model=model.state_dict(),doses=DOSES,actions=NAMES,
        tuning=tuning,threshold=threshold,raw_cut=clean_cut,reference=ANCHOR,readouts=READOUTS))
    results=[[evaluate(p,choose(estimate(model,p,batch),tuning["cut"]),threshold,clean_cut)
              for p in cache(*args,held,partition,batch,"held")] for partition in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(fit),tune=len(tune),hold=[len(x) for x in panels],
        readouts=READOUTS,actions=NAMES,doses=DOSES,tuning=tuning,panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Own-source U student with held packet/branch/dose contrasts. LoRa repeats known exposed 1613 holds."))
    print("PAWR_DOSE_POLICY_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    args=parser.parse_args()
    run(args.project,args.side,args.root/args.side,args.batch)
