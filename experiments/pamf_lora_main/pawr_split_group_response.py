"""Fit an IQ-only approximation to source-reader directional responses."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_margin_direction as oracle
from . import pawr_split_window_margin as windows


clean, stage, eq, study, prior, compact, dual = oracle.clean, oracle.stage, oracle.eq, oracle.study, oracle.prior, oracle.compact, oracle.dual
PARENT = "20261211-phase1-pawr-identity-direction-lora-wisig-s2026121441-r01"
SEED, STEPS, SCALE = 2026121453, 2500, 8.
MODES = ("direction_only","with_pseudo_class")
FEATURES = 5*28+6*3+3


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Sequential(nn.LayerNorm(FEATURES),nn.Linear(FEATURES,128),nn.SiLU())
        self.context=nn.Sequential(nn.Conv1d(128,128,5,padding=2),nn.SiLU(),nn.Conv1d(128,128,3,padding=1))
        self.response=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,6))

    def forward(self,f):
        x=self.input(f)
        x=x+self.context(x.transpose(1,2)).transpose(1,2)
        g=x.unflatten(1,(oracle.GROUPS,-1)).mean(2)
        p=g.mean(1)
        response=self.response(torch.cat((g,p[:,None].expand_as(g)),2))
        return response,p


def features(y,end,mid,anchor,a,pool,support,norm):
    row=torch.arange(len(y),device=y.device)
    width=pool.shape[-1]
    level=eq.power(y).sqrt().clamp_min(1e-7)
    r=(torch.stack((y,a,end[row,1-anchor],mid[row,anchor],mid[row,1-anchor]),1)
       /level[:,None,None]).unflatten(-1,(-1,width)).transpose(1,2)
    phasor=(r[:,:,1]/r[:,:,1].abs().clamp_min(.04)).conj()
    aligned=r*phasor[:,:,None]
    bins=aligned.unflatten(-1,(8,-1))
    feature=(bins.real.mean(-1),bins.imag.mean(-1),bins.abs().mean(-1))
    bins_stat=torch.cat(feature,3).flatten(2)
    rho=(r[...,1:]*r[...,:-1].conj()).mean(-1)/eq.power(r).clamp_min(1e-7)
    basic=torch.cat((eq.power(r).sqrt(),r.abs().std(-1,correction=0),rho.real,rho.imag),2)
    dims=torch.cat((pool.real.mean(-1),pool.imag.mean(-1),pool.abs().amax(-1)),2)
    pos=torch.linspace(-1,1,support.shape[1],device=y.device,dtype=r.real.dtype).expand_as(support)
    stat=torch.stack((pos,support.float(),norm/level[:,None]),2)
    return torch.cat((bins_stat,basic,dims,stat),2)


def extract(y,paths,parent):
    end,mid=paths(y)
    anchor=study.parent_index(y,end,mid,parent)
    a,pool,support,norm=clean.basis_pool(y,end,mid,anchor)
    return end,mid,anchor,a,pool,support,norm


def observe(y,paths,parent):
    end,mid,anchor,a,pool,support,norm=extract(y,paths,parent)
    return end,anchor,a,pool,support,norm,features(y,end,mid,anchor,a,pool,support,norm)


@torch.no_grad()
def train_cache(project,side,paths,parent,teacher,bank,rows,batch):
    raw=bank["clean"][rows.tolist()]
    clean_logits=torch.cat([teacher(y.cuda()) for y in raw.split(batch)])
    pseudo=clean_logits.argmax(1)
    probability=(clean_logits/2.).softmax(1)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    data=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            _,_,a,pool,support,norm,f=observe(y,paths,parent)
            probes,h=oracle.probe_waves(a,pool,support,norm)
            logit=study.classified(teacher,torch.cat((a[:,None],probes),1),batch,classes)
            margin=stage.target_margin(logit,pseudo[i:i+batch])
            d=oracle.derivatives(margin[:,1:],h)
            group_support=support.unflatten(1,(oracle.GROUPS,-1)).any(2)
            parts=(f,d,probability[i:i+batch],margin[:,0],group_support)
            data.append(tuple(z.cpu() for z in parts))
        print("PAWR_GROUP_RESPONSE_CACHE",side,scene,len(rows),flush=True)
    result=tuple(torch.cat(x) for x in zip(*data,strict=True))
    if not all(bool(t.isfinite().all()) for t in result):
        raise ValueError("Nonfinite group-response training data")
    return result


def train(rank,data,side,mode):
    f,d,pseudo,margin,s=data
    classes=pseudo.shape[1]
    # The pseudo-class head is a training auxiliary and is discarded before inference.
    auxiliary=nn.Linear(128,classes).cuda()
    opt=torch.optim.AdamW(list(rank.parameters())+list(auxiliary.parameters()),lr=.0006,weight_decay=.004)
    g=torch.Generator().manual_seed(SEED)
    ids=torch.where(s.any(1))[0]
    if not len(ids):
        raise ValueError("Invalid empty source groups")
    for step in range(1,STEPS+1):
        ii=ids[torch.randint(len(ids),(72,),generator=g)]
        q,embed=rank(f[ii].cuda())
        target=(d[ii].cuda()/SCALE).asinh()
        mask=s[ii].cuda()
        w=mask*(1.+2.*torch.exp(-margin[ii].abs().cuda()/.8))[:,None]
        point=F.smooth_l1_loss(q,target,reduction="none").mean(2)
        orient=1.-F.cosine_similarity(q,target,dim=2,eps=1e-4)
        fit=((point+.20*orient)*w).sum()/w.sum()
        if mode=="with_pseudo_class":
            aux=F.kl_div((auxiliary(embed)/2.).log_softmax(1),pseudo[ii].cuda(),reduction="batchmean")
            fit=fit+.25*aux
        dual.step_update(fit,opt,list(rank.parameters())+list(auxiliary.parameters()))
        opt.step()
        if step in (1,500,1000,1500,2000,STEPS):
            print("PAWR_GROUP_RESPONSE_FIT",side,mode,step,float(fit.detach()),flush=True)
    rank.eval().requires_grad_(False)


def estimate(rank,f):
    response,_=rank(f)
    return response.clamp(-7.,7.).sinh()*SCALE


def response_score(gradient,support):
    valid=support.unflatten(1,(oracle.GROUPS,-1)).any(2)
    power=gradient.square().mean(2).sqrt()
    return (power*valid).sum(1)/valid.sum(1).clamp_min(1)


class Recovery(nn.Module):
    """Same-domain IQ-only inference with a single selected joint dose."""
    def __init__(self,paths,parent,model,cut,dose,observer=observe):
        super().__init__()
        self.paths,self.parent,self.model=paths,parent,model
        self.observer=observer
        self.register_buffer("cut",torch.as_tensor(cut))
        self.dose=oracle.DOSES.index(dose)

    def forward(self,y):
        _,_,a,pool,s,norm,f=self.observer(y,self.paths,self.parent)
        d=estimate(self.model,f)
        waves,support=oracle.candidates(y,a,pool,s,norm,d)
        k=2*len(oracle.DOSES)+self.dose
        accept=support.any(1)&(response_score(d,support)>self.cut)
        return torch.where(accept[:,None],waves[:,k],a)


@torch.no_grad()
def cutoffs(ranks,paths,parent,bank,rows,batch,observer=observe):
    data=[]
    for y in bank["clean"][rows.tolist()].split(batch):
        y=y.cuda()
        _,_,a,pool,s,norm,f=observer(y,paths,parent)
        scores=[]
        for rank in ranks:
            d=estimate(rank,f)
            _,support=oracle.candidates(y,a,pool,s,norm,d)
            scores.append(response_score(d,support))
        data.append(torch.stack(scores,1).cpu())
    score=torch.cat(data)
    if not bool(score.isfinite().all()):
        raise ValueError("Source clean cutoff nonfinite")
    return torch.quantile(score,.99,dim=0)


@torch.no_grad()
def inspect(project,side,paths,parent,ranks,cut,teacher,bank,rows,batch,observer=observe):
    raw=bank["clean"][rows.tolist()]
    label=torch.cat([teacher(y.cuda()) for y in raw.split(batch)]).argmax(1)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    pawr,amp,dose,limit=compact.teacher(project,side)
    views=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        records=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            end,anchor,a,pool,s,norm,f=observer(y,paths,parent)
            grad=[estimate(rank,f) for rank in ranks]
            choices=[oracle.candidates(y,a,pool,s,norm,d) for d in grad]
            common=choices[0][1]&choices[1][1]
            mask=common.repeat_interleave(pool.shape[-1],dim=1)[:,None]
            raw_waves=tuple(x for x,_ in choices)
            ws=[torch.where(mask,x,a[:,None]) for x in raw_waves]
            score=torch.stack([response_score(d,supported) for d,(_,supported) in zip(grad,choices,strict=True)],1)
            available=[supported.sum(1) for _,supported in choices]
            count=torch.stack(available,1)
            use=(score>cut.cuda())&(count>0)
            base=torch.stack((a,end[:,0 if side=="wisig" else 1],compact.forward(pawr,amp,dose,limit,y)),1)
            logits=study.classified(teacher,torch.cat((base,*ws,*raw_waves),1),batch,classes)
            target=label[i:i+batch]
            hit=logits.argmax(2)==target[:,None]
            margin=stage.target_margin(logits,target)
            records.append(tuple(z.cpu() for z in (hit,margin,common.sum(1),count,use,anchor)))
        h,m,win,count,use,anchor=(torch.cat(z) for z in zip(*records,strict=True))
        row=dict(scene=scene,reference=int(h[:,0].sum()),native=int(h[:,1].sum()),fixed_pawr=int(h[:,2].sum()),
                 available=int((win>0).sum()),modes={})
        for j,key in enumerate(MODES):
            arm={}
            begin=3+j*len(oracle.NAMES)*len(oracle.DOSES)
            select_all=(win>0)
            for i,name in enumerate(oracle.NAMES):
                results={}
                for k,r in enumerate(oracle.DOSES):
                    idx=begin+i*len(oracle.DOSES)+k
                    record={}
                    offset=len(MODES)*len(oracle.NAMES)*len(oracle.DOSES)
                    arms=(("matched",select_all,win,0),("clean_calibrated",use[:,j],count[:,j],offset))
                    for name_edit,edit,number,shift in arms:
                        p=h[:,idx+shift]
                        fix=p&~h[:,0]&edit
                        harm=~p&h[:,0]&edit
                        total=torch.where(edit,p,h[:,0])
                        info=dict(edits=int(edit.sum()),windows=int((edit*number).sum()),correct=int(total.sum()),
                                  gain=int(fix.sum()),harm=int(harm.sum()),margin=float(((m[:,idx+shift]-m[:,0])*edit).sum()/edit.sum().clamp_min(1)))
                        if i==2:
                            for c,base_name in enumerate(oracle.NAMES[:2]):
                                control=h[:,begin+c*len(oracle.DOSES)+k+shift]
                                info[f"vs_{base_name}"]=[int((edit&p&~control).sum()),int((edit&~p&control).sum())]
                            info["reference_anchor"]={str(a0):[int((edit&(anchor==a0)).sum()),
                                int((fix&(anchor==a0)).sum()),int((harm&(anchor==a0)).sum())] for a0 in (0,1)}
                        record[name_edit]=info
                    results[str(r)]=record
                arm[name]=results
            row["modes"][key]=arm
        views.append(row)
        print("PAWR_GROUP_RESPONSE_U_INSPECT",side,scene,row["available"],flush=True)
    return views


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    bank,_,old=compact.source(project,side)
    fit,cal,hold=windows.roles(bank,old)
    target=train_cache(project,side,paths,parent,teacher,bank,fit,batch)
    ranks=[]
    for mode in MODES:
        torch.manual_seed(SEED)
        rank=Encoder().cuda()
        train(rank,target,side,mode)
        ranks.append(rank)
    del target
    cut=cutoffs(ranks,paths,parent,bank,cal,batch)
    compact.save(out/"group-response.pt",dict(side=side,parent=PARENT,models=[rank.state_dict() for rank in ranks],cut=cut,modes=MODES))
    views=inspect(project,side,paths,parent,ranks,cut,teacher,bank,hold,batch)
    dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(fit),calibration=len(cal),held=len(hold),
        views=views,elapsed_seconds=time.perf_counter()-start,claim="IQ-only student on distinct held source U, frozen same-side pseudo-identity only."))
    print("PAWR_GROUP_RESPONSE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
