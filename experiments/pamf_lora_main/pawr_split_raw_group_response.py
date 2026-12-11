"""Preserve sample-resolution IQ when estimating dual-path group responses."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_group_response as group


oracle, windows, clean, stage = group.oracle, group.windows, group.clean, group.stage
eq, study, prior, compact, dual = group.eq, group.study, group.prior, group.compact, group.dual
PARENT = "20261211-phase1-pawr-iq-group-response-lora-wisig-s2026121453-r01"
SEED, STEPS, SAMPLE_CHANNELS = 2026121467, 3700, 25


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine=nn.Sequential(nn.Conv1d(SAMPLE_CHANNELS,48,7,stride=2,padding=3),
            nn.GroupNorm(6,48),nn.SiLU(),nn.Conv1d(48,64,5,stride=2,padding=2),
            nn.GroupNorm(8,64),nn.SiLU(),nn.AdaptiveAvgPool1d(4))
        self.window=nn.Sequential(nn.LayerNorm(4*64+group.FEATURES),
            nn.Linear(4*64+group.FEATURES,128),nn.SiLU())
        self.local=nn.Conv1d(128,128,3,padding=1)
        self.grouper=nn.MultiheadAttention(128,4,batch_first=True)
        self.out=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,6))

    def forward(self,inputs):
        info,raw=inputs
        n,w,c,l=raw.shape
        local=self.fine(raw.reshape(n*w,c,l)).reshape(n,w,-1)
        h=self.window(torch.cat((info,local),-1))
        h=h+self.local(h.transpose(1,2)).transpose(1,2)
        g=h.unflatten(1,(oracle.GROUPS,-1)).mean(2)
        g=g+self.grouper(g,g,g,need_weights=False)[0]
        return self.out(g),g.mean(1)


def observe(y,paths,parent):
    end,mid,anchor,a,pool,support,norm=group.extract(y,paths,parent)
    info=group.features(y,end,mid,anchor,a,pool,support,norm)
    return observation(y,end,mid,anchor,a,pool,support,norm,info)


def observation(y,end,mid,anchor,a,pool,support,norm,info):
    ix=torch.arange(len(y),device=y.device)
    level=eq.power(y).sqrt().clamp_min(1e-7)
    raw=(torch.stack((y,a,end[ix,1-anchor],mid[ix,anchor],mid[ix,1-anchor]),1)
         /level[:,None,None]).unflatten(-1,(-1,pool.shape[-1])).transpose(1,2)
    phase=(raw[:,:,1]/raw[:,:,1].abs().clamp_min(.04)).conj()
    aligned=raw*phase[:,:,None]
    fine=torch.cat((raw.real,raw.imag,aligned.real,aligned.imag,aligned.abs()),2).clamp(-12.,12.)
    return end,anchor,a,pool,support,norm,(info,fine)


@torch.no_grad()
def cache(project,side,paths,parent,teacher,bank,rows,batch):
    raw=bank["clean"][rows.tolist()]
    clean_logits=torch.cat([teacher(y.cuda()) for y in raw.split(batch)])
    labels=clean_logits.argmax(1)
    pseudo=(clean_logits/2.).softmax(1)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    data=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            _,_,a,pool,support,norm,(f,x)=observe(y,paths,parent)
            probes,h=oracle.probe_waves(a,pool,support,norm)
            logit=study.classified(teacher,torch.cat((a[:,None],probes),1),batch,classes)
            m=stage.target_margin(logit,labels[i:i+batch])
            d=oracle.derivatives(m[:,1:],h)
            valid=support.unflatten(1,(oracle.GROUPS,-1)).any(2)
            data.append(tuple(t.cpu() for t in (f.half(),x.half(),d,pseudo[i:i+batch],m[:,0],valid)))
        print("PAWR_RAW_RESPONSE_CACHE",side,scene,len(rows),flush=True)
    result=tuple(torch.cat(v) for v in zip(*data,strict=True))
    if not all(bool(x.isfinite().all()) for x in result):
        raise ValueError("Nonfinite sample-resolution training data")
    return result


def train(model,data,side):
    f,x,d,p,ref,s=data
    identity=nn.Linear(128,p.shape[1]).cuda()
    opt=torch.optim.AdamW(list(model.parameters())+list(identity.parameters()),lr=.0004,weight_decay=.006)
    rng=torch.Generator().manual_seed(SEED)
    ids=torch.where(s.any(1))[0]
    if not len(ids):
        raise ValueError("Empty supported source train role")
    for k in range(1,STEPS+1):
        i=ids[torch.randint(len(ids),(24,),generator=rng)]
        y,h=model((f[i].cuda().float(),x[i].cuda().float()))
        q=(d[i].cuda()/group.SCALE).asinh()
        w=s[i].cuda()*(1.+2.*torch.exp(-ref[i].abs().cuda()/.8))[:,None]
        loss=F.smooth_l1_loss(y,q,reduction="none").mean(2)
        same=1.-F.cosine_similarity(y,q,dim=2,eps=1e-5)
        categorical=F.kl_div((identity(h)/2.).log_softmax(1),p[i].cuda(),reduction="batchmean")
        value=((loss+.25*same)*w).sum()/w.sum()+.30*categorical
        dual.step_update(value,opt,list(model.parameters())+list(identity.parameters()))
        opt.step()
        if k in (1,500,1000,2000,3000,STEPS):
            print("PAWR_RAW_RESPONSE_FIT",side,k,float(value.detach()),flush=True)
    model.eval().requires_grad_(False)


def restore(project,side,path):
    stage_data=torch.load(path,map_location="cpu",weights_only=True)
    if stage_data.get("side")!=side or stage_data.get("parent")!=group.PARENT or tuple(stage_data["modes"])!=group.MODES:
        raise ValueError("Expected a same-domain grouped response parent")
    net=group.Encoder().cuda()
    net.load_state_dict(stage_data["models"][1],strict=True)
    return net.eval().requires_grad_(False),stage_data["cut"][1]


class Comparator(nn.Module):
    """Present the earlier summary learner on the same source observations."""
    def __init__(self,model):
        super().__init__()
        self.model=model

    def forward(self,inputs):
        return self.model(inputs[0])


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    bank,_,old=compact.source(project,side)
    fit,cal,hold=windows.roles(bank,old)
    torch.manual_seed(SEED)
    model=Encoder().cuda()
    data=cache(project,side,paths,parent,teacher,bank,fit,batch)
    train(model,data,side)
    del data
    prior_path=project/"runs"/PARENT/side/"group-response.pt"
    own_cut=group.cutoffs((model,),paths,parent,bank,cal,batch,observer=observe)[0]
    compact.save(out/"raw-response.pt",dict(side=side,parent=PARENT,raw=model.state_dict(),cut=own_cut))
    previous,previous_cut=restore(project,side,prior_path)
    pair=(Comparator(previous).cuda().eval(),model)
    cut=torch.stack((previous_cut,own_cut))
    views=group.inspect(project,side,paths,parent,pair,cut,teacher,bank,hold,batch,observer=observe)
    for p in views:
        p["modes"]={"group_summary":p["modes"][group.MODES[0]],"raw_iq":p["modes"][group.MODES[1]]}
    dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(fit),calibration=len(cal),held=len(hold),
        views=views,elapsed_seconds=time.perf_counter()-start,claim="Held source U with own-side pseudo label, actual matched correction only."))
    print("PAWR_RAW_RESPONSE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
