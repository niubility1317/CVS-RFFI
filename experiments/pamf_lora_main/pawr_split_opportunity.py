"""Learn reference failure and clean protection with the original ranker frozen."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_train as main_study


audit, policy, model = main_study.audit, main_study.policy, main_study.model
study, dual, prior, previous = audit.study, audit.dual, audit.prior, audit.previous
compact=study.compact
PARENT="20261211-phase1-pawr-ranking-adoption-split-lora-wisig-s2026121349-r01"
MODES=("old_raw","old_adoption","conditional","clean_protected")
RATES=policy.RATES
NAMES=tuple(f"{k}_{r:.2f}" for k in MODES for r in RATES)
SEED,TEST_SEED,STEPS=2026121369,2026121373,2000
CLEAN_COST=(0.,.025,.05,.10,.20,.40,.80)
SCENES,PANELS,BASE=audit.SCENES,audit.PANELS,audit.BASE


class Opportunity(nn.Module):
    def __init__(self):
        super().__init__()
        self.reference=nn.Sequential(nn.LayerNorm(112),nn.Linear(112,48),nn.SiLU(),nn.Linear(48,2))
        self.transition=nn.Sequential(nn.LayerNorm(118),nn.Linear(118,48),nn.SiLU(),nn.Linear(48,2))

    def forward(self,context,reference):
        r=self.reference(reference)
        p=self.transition(context)
        return torch.cat((r,p),1)


def risk(logits):
    wrong,clean,repairs,hurts=logits.sigmoid().unbind(1)
    gain=wrong*repairs
    harm=(1-wrong)*hurts
    return gain-1.5*harm,clean


def fit_loss(logits,before,after,clean,weight):
    a,b,c,d=logits.unbind(1)
    wrong=~before
    def bce(x,y,scale=None):
        return F.binary_cross_entropy_with_logits(x,y.float(),pos_weight=scale,reduction="none")
    def reduce(value,w):
        return (value*w).sum()/w.sum().clamp_min(1.)
    fit=reduce(bce(a,wrong),weight)+.5*reduce(bce(b,clean),weight)
    # Estimate the two counterfactual transitions conditionally on reference correctness.
    fit=fit+reduce(bce(c,after),weight*wrong)+reduce(bce(d,~after),weight*before)
    reward,_=risk(logits)
    target=after.long()-before.long()
    wins=reward[target>0]
    losses=reward[target<0]
    if wins.numel() and losses.numel():
        fit=fit+.20*F.softplus((losses[:,None]-wins[None,:])/.12).mean()
    return fit


def input_split(bank,b,h):
    large,held=previous.expanded_partitions(bank,b,h)
    _,gate,cut=main_study.partitions(bank,b,h)
    exclude=np.unique(np.concatenate((large,held,h,gate,cut)))
    raw=bank["source_group_rows"]
    groups=np.asarray(raw.tolist() if torch.is_tensor(raw) else raw)
    g=np.unique(groups)
    rng=np.random.default_rng(SEED)
    f,v=[],[]
    for key in g:
        free=np.setdiff1d(np.flatnonzero(groups==key),exclude,assume_unique=True)
        draw=rng.choice(free,1080//len(g),replace=False)
        n=720//len(g)
        f.append(draw[:n])
        v.append(draw[n:])
    a,b=np.concatenate(f),np.concatenate(v)
    assert len(a)==720 and len(b)==360 and len(np.unique(np.concatenate((a,b,exclude))))==1080+len(exclude)
    return a,b


def observations(y,paths,parent,ranker,gate):
    c,_,x,p,_,ref=model.observe(y,paths,parent)
    v=model.merit(ranker(x,p),ref)
    k=prior.prev.route.minimum(-v,c)
    info=policy.feature(v,x,p,k,ref)
    idx=torch.arange(len(y),device=y.device)
    reference=torch.cat((x[idx,ref],p[idx,ref]),dim=1)
    proposal=c[idx,k]
    return c,ref,k,info,reference,proposal,v[idx,k],policy.gate_value(gate(info))


@torch.no_grad()
def cache(project,side,paths,parent,teacher,ranker,gate,bank,rows,batch):
    classes=dual.identity.CLASSES_PER_SIDE[side]
    label=torch.cat([teacher(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)])
    ps=label.argmax(1)
    gap=label.topk(2).values.diff(dim=1).abs().squeeze(1)
    conf=.2+.8*gap/(gap+2.)
    chunks=[]
    for view,received in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=received[i:i+batch].cuda()
            c,r,_,f,ctx,q,raw,old=observations(y,paths,parent,ranker,gate)
            idx=torch.arange(len(y),device=y.device)
            final=study.classified(teacher,torch.stack((c[idx,r],q),1),batch,classes).argmax(2)
            hits=final==ps[i:i+batch,None]
            chunks.append(tuple(z.cpu() for z in (f,ctx,hits,torch.full_like(hits[:,0],view==0),
                                                  raw,old,conf[i:i+batch])))
        print("PAWR_OPPORTUNITY_U_CACHE",side,view,len(rows),flush=True)
    result=tuple(torch.cat(a) for a in zip(*chunks,strict=True))
    if not all(bool(x.isfinite().all()) for x in result):
        raise ValueError("Nonfinite source supervision")
    return result


def tune(net,data,clean_n):
    f,ctx,hit,_,raw,old,_=data
    before,after=hit.unbind(1)
    effect=after.long()-before.long()
    with torch.no_grad():
        v,q=risk(net(f.cuda(),ctx.cuda()).cpu())
    cuts=policy.thresholds(torch.stack((raw,old,v),1),clean_n)
    best=None
    for penalty in CLEAN_COST:
        score=v-penalty*q
        th=policy.thresholds(score[:,None],clean_n)[0]
        profile={}
        for j,rate in enumerate(RATES):
            use=score>th[j]
            harm=int(((effect[:clean_n]<0)&use[:clean_n]).sum())
            gain=int(((effect[clean_n:]>0)&use[clean_n:]).sum())
            loss=int(((effect[clean_n:]<0)&use[clean_n:]).sum())
            profile[f"{rate:.2f}"]=dict(cal_edits=int(use[clean_n:].sum()),gain=gain,harm=loss,
                    clean_edits=int(use[:clean_n].sum()),clean_harm=harm,clean_cost=penalty)
        benefit=sum(z["gain"]-1.5*z["harm"]-2*z["clean_harm"]-.025*z["clean_edits"] for z in profile.values())
        key=(benefit,-penalty)
        if best is None or key>best:
            best=key
            selected=(th,penalty,profile)
    chosen_cut,cost,profile=selected
    return torch.cat((cuts,chosen_cut[None]),0),cost,profile


class Recovery(nn.Module):
    def __init__(self,paths,parent,ranker,adoption,opp,cut,penalty,mode,rate):
        super().__init__()
        self.paths,self.parent,self.ranker,self.adoption,self.opp=paths,parent,ranker,adoption,opp
        self.mode=MODES.index(mode)
        self.rate=RATES.index(rate)
        self.penalty=penalty
        self.register_buffer("cutoffs",torch.as_tensor(cut,dtype=torch.float32))

    def forward(self,y):
        c,a,k,f,x,_,v,w=observations(y,self.paths,self.parent,self.ranker,self.adoption)
        s,p=risk(self.opp(f,x))
        value=torch.stack((v,w,s,s-self.penalty*p),1)[:,self.mode]
        return model.branch.selected_iq(c,torch.where(value>self.cutoffs[self.mode,self.rate],k,a))


def fit(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    rankers,gates,_=main_study.load(project/"runs"/PARENT/side,side)
    bank,b,h=compact.source(project,side)
    train,hold=input_split(bank,b,h)
    data=cache(project,side,paths,parent,teacher,rankers[0],gates[0],bank,train,batch)
    f,x,hit,clean,_,_,weight=data
    before,after=hit.unbind(1)
    e=after.long()-before.long()
    rare=torch.where(e>0)[0]
    torch.manual_seed(SEED)
    rng=torch.Generator().manual_seed(SEED)
    net=Opportunity().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.002)
    for step in range(1,STEPS+1):
        ix=torch.randint(len(f),(48 if len(rare) else 64,),generator=rng)
        if len(rare):
            ix=torch.cat((ix,rare[torch.randint(len(rare),(16,),generator=rng)]))
        # Importance weights match the 48/16 mixture instead of the 32/16 rank fit.
        if len(rare):
            rw=(.75+.25*len(f)*(e[ix]>0).float()/len(rare)).reciprocal()*weight[ix]
        else:
            rw=weight[ix]
        loss=fit_loss(net(f[ix].cuda(),x[ix].cuda()),before[ix].cuda(),after[ix].cuda(),clean[ix].cuda(),rw.cuda())
        grad=dual.step_update(loss,opt,list(net.parameters()))
        opt.step()
        if step in (1,500,1000,1500,2000):
            print("PAWR_OPPORTUNITY_FIT",side,step,float(loss.detach()),float(grad),flush=True)
    net.eval().requires_grad_(False)
    cal=cache(project,side,paths,parent,teacher,rankers[0],gates[0],bank,hold,batch)
    cuts,penalty,profile=tune(net,cal,len(hold))
    compact.save(out/"opportunity.pt",dict(side=side,parent=PARENT,state=net.state_dict(),cuts=cuts,penalty=penalty))
    dual.bench.write_json(out/"fit.json",dict(side=side,fit=len(train),calibration=len(hold),
         gain=int((e>0).sum()),harm=int((e<0).sum()),protected=profile,seconds=time.perf_counter()-start))
    print("PAWR_OPPORTUNITY_POLICY_FROZEN",side,profile,flush=True)


def prepare(project,side,out):
    root=project/"runs"
    used=(root/previous.old.ORACLE_RUN/side/"fresh",
          *[root/x/side/p for x in (previous.previous,audit.CONTINUATION,audit.FOCUSED,PARENT) for p in PANELS])
    study.prepare_panel(project,side,out/"hold0",TEST_SEED,used)
    study.prepare_panel(project,side,out/"hold1",TEST_SEED+2,(*used,out/"hold0"))
    print("PAWR_SPLIT_HELD_READY",side,flush=True)


@torch.no_grad()
def predict(project,side,out,name,batch):
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    rankers,gates,_=main_study.load(project/"runs"/PARENT/side,side)
    saved=torch.load(out/"opportunity.pt",map_location="cpu",weights_only=True)
    if saved["side"]!=side or saved["parent"]!=PARENT or saved["cuts"].shape!=(4,2):
        raise ValueError("Expected a frozen single-domain opportunity policy")
    net=Opportunity().cuda().eval().requires_grad_(False)
    net.load_state_dict(saved["state"],strict=True)
    cuts=saved["cuts"].cuda()
    penalty=float(saved["penalty"])
    control,amp,dose,cap=compact.teacher(project,side)
    folder,ids,rx,day,_=study.panel(project,side,out,name)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    parts=[]
    for view in SCENES:
        data=audit.wave_view(folder,side,view,ids,rx,day)
        rows=[]
        for i in range(0,len(ids),batch):
            y=dual.io.arr_tensor(data[i:i+batch],"cuda:0")
            c,r,k,f,x,_,v,w=observations(y,paths,parent,rankers[0],gates[0])
            s,p=risk(net(f,x))
            raw=torch.stack((v,w,s,s-penalty*p),1)
            use=(raw[:,:,None]>cuts)
            idx=torch.arange(len(y),device=y.device)[:,None]
            query=torch.stack((torch.full_like(r,0 if side=="wisig" else 1),r,k),1)
            labels=study.classified(reader,c[idx,query],batch,classes).argmax(2)
            fixed=reader(compact.forward(control,amp,dose,cap,y).contiguous()).argmax(1)
            p=torch.stack((labels[:,0],fixed,labels[:,1],labels[:,2]),1)
            rows.append(tuple(np.asarray(q.tolist(),dtype=d) for q,d in (
                (p.T,np.int16),(raw.T,np.float32),(use.flatten(1).T,bool),(k,np.int8))))
        parts.append(tuple(np.concatenate(a,axis=-1) for a in zip(*rows,strict=True)))
        print("PAWR_OPPORTUNITY_PREDICTED",side,name,view,flush=True)
    pred,value,use,k=(np.stack(a) for a in zip(*parts,strict=True))
    dual.bench.save_npz(out/f"{name}-policy.npz",side=side,panel=name,ids=ids,rx=rx,day=day,views=SCENES,
                       modes=MODES,names=NAMES,pred=pred,score=value,adopt=use,action=k)
    print("PAWR_OPPORTUNITY_PREDICTIONS_FROZEN",side,name,flush=True)


def summary(c,v,a,k,rx):
    baselines=c[:,:3]
    before=c[:,2]
    proposal=c[:,3]
    mask=np.ones_like(before[1:])
    base=dict(zip(BASE,baselines.sum(2).T.tolist(),strict=True))
    cover={key:previous.audit.coverage(v[1:,i],proposal[1:],before[1:],rx) for i,key in enumerate(MODES)}
    row={}
    for i,name in enumerate(NAMES):
        use=a[:,i]
        final=np.where(use,proposal,before)
        pairs={ref:dual.packet.pair_summary(final[1:],baselines[1:,j],mask,rx) for j,ref in enumerate(BASE)}
        directions={}
        for d in (0,1):
            z=use[1:]&(k[1:]%2==d)
            directions[str(d)]=dict(n=int(z.sum()),gain=int((z&proposal[1:]&~before[1:]).sum()),
                                  harm=int((z&~proposal[1:]&before[1:]).sum()))
        row[name]=dict(correct=final.sum(1).tolist(),edits=int(use[1:].sum()),clean_edits=int(use[0].sum()),
                       direction=directions,**pairs)
    return dict(baselines=base,coverage=cover,policies=row)


def score(project,side,out):
    rows=[]
    for name in PANELS:
        _,ids,rx,day,_=study.panel(project,side,out,name)
        d=dual.bench.load_npz(out/f"{name}-policy.npz")
        p,v,a,k=(d[z] for z in ("pred","score","adopt","action"))
        if (str(d["side"])!=side or str(d["panel"])!=name or tuple(d["modes"])!=MODES or tuple(d["names"])!=NAMES
                or tuple(d["views"])!=SCENES or p.shape!=(7,4,len(ids)) or v.shape!=p.shape
                or a.shape!=(7,8,len(ids)) or k.shape!=(7,len(ids)) or not np.isfinite(v).all()
                or p.min()<0 or p.max()>=dual.identity.CLASSES_PER_SIDE[side] or k.min()<0 or k.max()>=20
                or any(not np.array_equal(d[z],x) for z,x in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("All matched complete predictions required before opening truth")
        if rows and np.intersect1d(rows[0][0],ids).size:
            raise ValueError("Source panels overlap")
        rows.append((ids,rx,p,v,a,k))
    prepared=[]
    for ids,rx,p,v,a,k in rows:
        tx=dual.identity.source_truth(project,side,ids,rx)
        prepared.append((p==tx[None,None,:],v,a,k,rx))
    parts={name:summary(*r) for name,r in zip(PANELS,prepared,strict=True)}
    total=summary(*(np.concatenate(r,axis=-1) for r in zip(*prepared,strict=True)))
    final={}
    for name,row in total["policies"].items():
        final[name]=all(row[base]["ci95_pp"][0]>0 and
                    all(p["policies"][name][base]["net"]>0 and p["policies"][name]["edits"]>0 and
                        p["policies"][name]["correct"][0]>=p["baselines"][base][0] for p in parts.values())
                    for base in BASE[:2])
    dual.bench.write_json(out/"scores.json",dict(side=side,panels=parts,combined=total,formal=final))
    print("PAWR_OPPORTUNITY_TRUTH_LAST",side,final,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","prepare","predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.side
    if a.stage=="fit":
        fit(a.project,a.side,out,a.batch)
    elif a.stage=="prepare":
        prepare(a.project,a.side,out)
    elif a.stage=="score":
        score(a.project,a.side,out)
    elif a.panel:
        predict(a.project,a.side,out,a.panel,a.batch)
    else:
        p.error("predict requires panel")


if __name__=="__main__":
    main()
