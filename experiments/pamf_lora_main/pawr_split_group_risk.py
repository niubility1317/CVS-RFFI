"""Fit adoption separately on observed joint corrections of a frozen IQ model."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_group_response as group


oracle,windows,stage,eq,study,prior,compact,dual=group.oracle,group.windows,group.stage,group.eq,group.study,group.prior,group.compact,group.dual
PARENT="20261211-phase1-pawr-iq-group-response-lora-wisig-s2026121453-r01"
SEED,STEPS,DOSE=2026121481,2000,.006
RATES=(.05,.20,.50)
MODES=("gradient_energy","fitted_risk","fitted_risk_clean")


def load(project,side):
    p=project/"runs"/PARENT/side/"group-response.pt"
    z=torch.load(p,map_location="cpu",weights_only=True)
    if z["side"]!=side or z["parent"]!=group.PARENT or tuple(z["modes"])!=group.MODES:
        raise ValueError("Expected a frozen same-side direction model")
    net=group.Encoder().cuda()
    net.load_state_dict(z["models"][0],strict=True)
    return net.eval().requires_grad_(False)


def roles(bank,old):
    _,cal,held=windows.roles(bank,old)
    trained,adopt,_=windows.mix.partitions(bank,old)
    if (len(adopt),len(cal),len(held))!=(900,360,540) or len(np.unique(np.concatenate((trained,adopt,cal,held))))!=3000:
        raise ValueError("The frozen direction model and the gate require separate source-U fitting roles")
    return adopt,cal,held


def observe(y,paths,parent,rank):
    end,anchor,a,pool,s,norm,f=group.observe(y,paths,parent)
    d=group.estimate(rank,f)
    wave,support=oracle.candidates(y,a,pool,s,norm,d)
    j=oracle.DOSES.index(DOSE)
    forms=wave[:,j::len(oracle.DOSES)]
    level=eq.power(y).sqrt().clamp_min(1e-7)
    edit=(forms-a[:,None])/level[:,None,None]
    receiver=(y-a)[:,None]
    dosage=eq.power(edit).sqrt()
    energy=group.response_score(d,support)
    n=eq.power(receiver).sqrt()/level[:,None]
    z=torch.cat((f.mean(1),f.std(1,correction=0),d.mean(1),d.std(1,correction=0),
                d.abs().amax(1),dosage,n,energy[:,None],support.float().mean(1)[:,None]),1)
    return end,a,forms,support,z,energy


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        n=2*group.FEATURES+18+3+1+1+1
        self.net=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,96),nn.SiLU(),
                               nn.Linear(96,64),nn.SiLU(),nn.Linear(64,5))

    def forward(self,f):
        return self.net(f)


@torch.no_grad()
def cache(project,side,paths,parent,rank,teacher,bank,rows,batch,read_teacher):
    if read_teacher:
        pseudo=torch.cat([teacher(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
        classes=dual.identity.CLASSES_PER_SIDE[side]
    data=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            _,a,c,s,z,energy=observe(y,paths,parent,rank)
            clean=torch.full_like(energy,scene==0,dtype=torch.bool)
            supported=s.any(1)
            if read_teacher:
                x=study.classified(teacher,torch.stack((a,c[:,2]),1),batch,classes)
                label=pseudo[i:i+batch]
                correct=x.argmax(2)==label[:,None]
                delta=correct[:,1].long()-correct[:,0].long()
                margin=stage.target_margin(x,label)
                gap=margin[:,1]-margin[:,0]
            else:
                delta=torch.zeros_like(energy,dtype=torch.long)
                gap=torch.zeros_like(energy)
            data.append(tuple(x.cpu() for x in (z,energy,clean,supported,delta,gap)))
        print("PAWR_GROUP_RISK_CACHE",side,scene,len(rows),read_teacher,flush=True)
    a=tuple(torch.cat(t) for t in zip(*data,strict=True))
    if not all(bool(t.isfinite().all()) for t in a):
        raise ValueError("Nonfinite adoption calibration input")
    return a


def fit(model,data,side):
    f,_,clean,s,delta,gap=data
    rng=torch.Generator().manual_seed(SEED)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.003)
    eligible=torch.where(s)[0]
    rare=torch.where(s&(delta!=0))[0]
    if not len(eligible):
        raise ValueError("No supported source-U adoption records")
    for t in range(1,STEPS+1):
        ix=eligible[torch.randint(len(eligible),(96 if not len(rare) else 72,),generator=rng)]
        if len(rare):
            ix=torch.cat((ix,rare[torch.randint(len(rare),(24,),generator=rng)]))
            weight=(.75+.25*(len(eligible)/len(rare))*(delta[ix]!=0)).reciprocal().cuda()
        else:
            weight=torch.ones(len(ix),device="cuda")
        z=model(f[ix].cuda())
        cat=F.cross_entropy(z[:,:3],delta[ix].cuda()+1,reduction="none",
                            weight=z.new_tensor((2.,1.,3.)))
        soft=F.smooth_l1_loss(z[:,3],(gap[ix].cuda()/.15).asinh(),reduction="none")
        c=F.binary_cross_entropy_with_logits(z[:,4],clean[ix].float().cuda(),reduction="none")
        loss=((cat+.60*soft+.80*c)*weight).sum()/weight.sum()
        dual.step_update(loss,opt,list(model.parameters()))
        opt.step()
        if t in (1,500,1000,1500,STEPS):
            print("PAWR_GROUP_RISK_FIT",side,t,float(loss.detach()),flush=True)
    model.eval().requires_grad_(False)


def scores(model,f,energy):
    y=model(f)
    p=(y[:,:3]-y.new_tensor((2.,1.,3.)).log()).softmax(1)
    utility=p[:,2]-1.8*p[:,0]+.08*y[:,3]
    clean=y[:,4].sigmoid()
    return torch.stack((energy,utility,utility-.2*clean),1),clean


@torch.no_grad()
def calibrate(model,data):
    f,energy,clean,s,_,_=data
    v,cp=scores(model,f.cuda(),energy.cuda())
    mask=(s&~clean).cuda()
    q=torch.as_tensor([1.-x for x in RATES],device=v.device)
    cut=torch.quantile(v[mask],q,dim=0).T
    veto=torch.quantile(cp[(s&clean).cuda()],.01)
    if not bool(cut.isfinite().all()) or not bool(veto.isfinite()):
        raise ValueError("No legal clean/practical source calibration support")
    return cut.cpu(),veto.cpu()


class Recovery(nn.Module):
    def __init__(self,paths,parent,rank,model,cut,veto,mode,rate):
        super().__init__()
        self.paths,self.parent,self.rank,self.model=paths,parent,rank,model
        self.register_buffer("cut",torch.as_tensor(cut))
        self.register_buffer("veto",torch.as_tensor(veto))
        self.mode,self.rate=MODES.index(mode),RATES.index(rate)

    def forward(self,y):
        _,a,c,s,f,e=observe(y,self.paths,self.parent,self.rank)
        score,p=scores(self.model,f,e)
        accept=(score[:,self.mode]>self.cut[self.mode,self.rate])&s.any(1)
        if self.mode==2:
            accept=accept&(p<self.veto)
        return torch.where(accept[:,None],c[:,2],a)


@torch.no_grad()
def inspect(project,side,paths,parent,rank,model,cut,veto,teacher,bank,rows,batch):
    pseudo=torch.cat([teacher(t.cuda()) for t in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    reader_classes=dual.identity.CLASSES_PER_SIDE[side]
    old,amp,dose,limit=compact.teacher(project,side)
    result=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        saved=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            end,a,c,s,f,e=observe(y,paths,parent,rank)
            v,p=scores(model,f,e)
            b=torch.stack((a,end[:,0 if side=="wisig" else 1],compact.forward(old,amp,dose,limit,y)),1)
            z=study.classified(teacher,torch.cat((b,c),1),batch,reader_classes)
            t=pseudo[i:i+batch]
            correct=(z.argmax(2)==t[:,None])
            saved.append(tuple(x.cpu() for x in (correct,v,p,s.sum(1))))
        h,v,p,s=(torch.cat(x) for x in zip(*saved,strict=True))
        row=dict(scene=scene,reference=int(h[:,0].sum()),native=int(h[:,1].sum()),
                 fixed_pawr=int(h[:,2].sum()),supported=int((s>0).sum()),modes={})
        def pair(mask):
            actions=h[:,5]
            result=torch.where(mask,actions,h[:,0])
            return dict(edits=int(mask.sum()),windows=int((mask*s).sum()),correct=int(result.sum()),
                        gain=int((mask&actions&~h[:,0]).sum()),harm=int((mask&~actions&h[:,0]).sum()))
        for j,mode in enumerate(MODES):
            ordered=torch.argsort(v[:,j].masked_fill(s==0,-torch.inf),descending=True,stable=True)
            detail={}
            for k,rate in enumerate(RATES):
                n=max(1,int(rate*int((s>0).sum())))
                matched=torch.zeros(len(h),dtype=torch.bool)
                matched[ordered[:n]]=True
                matched=matched&(s>0)
                act=(v[:,j]>cut[j,k])&(s>0)
                if j==2:
                    act=act&(p<veto)
                detail[str(rate)]=dict(calibrated=pair(act),matched=pair(matched))
            row["modes"][mode]=detail
        row["full_joint"]=pair(s>0)
        result.append(row)
        print("PAWR_GROUP_RISK_U_INSPECT",side,scene,flush=True)
    return result


def run(project,side,out,batch):
    t=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    rank=load(project,side)
    bank,_,old=compact.source(project,side)
    train,cal,held=roles(bank,old)
    torch.manual_seed(SEED)
    learner=Gate().cuda()
    data=cache(project,side,paths,parent,rank,teacher,bank,train,batch,True)
    fit(learner,data,side)
    cut,veto=calibrate(learner,cache(project,side,paths,parent,rank,teacher,bank,cal,batch,False))
    compact.save(out/"risk.pt",dict(side=side,parent=PARENT,model=learner.state_dict(),cut=cut,veto=veto,modes=MODES,rates=RATES))
    views=inspect(project,side,paths,parent,rank,learner,cut,veto,teacher,bank,held,batch)
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(train),calibration=len(cal),
        held=len(held),views=views,seconds=time.perf_counter()-t,claim="Disjoint source U only; frozen same-side pseudo-identity."))
    print("PAWR_GROUP_RISK_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
