"""Learn window-local signed actions from finite differences of a frozen source reader."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_stage_dose as stage


mix, eq, study, prior, compact, dual = stage.mix, stage.eq, stage.study, stage.prior, stage.compact, stage.dual
SEED = 2026121427
PARENT = "20261211-phase1-pawr-stage-dose-source-u-lora-wisig-s2026121417-r02"
DOSES = (.0015, .006)
SIGNS = (1., -1.)
ACTIONS = tuple((d, dose, sign) for d in stage.DIRECTIONS for dose in DOSES for sign in SIGNS)
CONTROLS = ("received", "donor", "mean", "protected", "adaptive")
SAMPLES, STEPS, SCALE = 2, 2000, .035


def roles(bank, old_hold):
    rank, _, cal = mix.partitions(bank, old_hold)
    all_old = np.concatenate((*mix.partitions(bank, old_hold), old_hold, stage.role_rows(bank, old_hold)))
    raw = bank["source_group_rows"]
    groups = np.asarray(raw.tolist() if torch.is_tensor(raw) else raw)
    keys = np.unique(groups)
    rng = np.random.default_rng(SEED)
    hold = np.concatenate([rng.choice(np.setdiff1d(np.flatnonzero(groups == k), all_old),
                                     540//len(keys), replace=False) for k in keys])
    rows = (rank, cal, hold)
    if tuple(map(len, rows)) != (1200, 360, 540) or len(np.unique(np.concatenate(rows))) != 2100:
        raise ValueError("Window training, source-U calibration and inspection roles overlap")
    return rows


def correlation(x, ref):
    scale = (eq.power(x)*eq.power(ref)).clamp_min(1e-12).sqrt()
    return (x*ref.conj()).mean(-1)/scale


def observe(y, model, parent):
    e, mid = model(y)
    anchor = study.parent_index(y, e, mid, parent)
    a, delta, support = stage.directions(y, e, mid, anchor)
    ix = torch.arange(len(y), device=y.device)
    width = delta.shape[-1]
    scale = eq.power(y).clamp_min(1e-10).sqrt()
    raw = torch.stack((y, a, e[ix, 1-anchor], mid[ix, anchor], mid[ix, 1-anchor]), 1)
    raw = (raw/scale[:,None,None]).unflatten(-1,(-1,width))
    local = raw.abs()
    corr = correlation(raw, raw[:,1:2])
    ac = correlation(raw[...,1:], raw[...,:-1])
    dist = eq.power(raw-raw[:,1:2]).sqrt()
    drift = local[...,:width//2].mean(-1)-local[...,width//2:].mean(-1)
    basis = delta/scale[:,None,None,None]
    stat = torch.cat((eq.power(raw).sqrt(), local.mean(-1), local.std(-1,correction=0), dist,
        corr.real, corr.imag, ac.real, ac.imag, drift, eq.power(basis).sqrt(),
        basis.abs().amax(-1), basis.real.mean(-1), basis.imag.mean(-1)), 1)
    pos = torch.linspace(-1,1,support.shape[-1],device=y.device).expand_as(support)
    features = torch.cat((stat.transpose(1,2), pos[...,None], support[...,None].float()), -1)
    return e, anchor, a, delta, support, features


def multipliers(device):
    return torch.tensor([dose*sign for _, dose, sign in ACTIONS], device=device).reshape(4,4)


def probe(a, delta, support, index):
    """Take one independently perturbed window per finite difference."""
    batch, directions, windows, width = delta.shape
    picked = delta.gather(2,index[:,None,:,None].expand(-1,directions,-1,width)).transpose(1,2)
    factor = multipliers(a.device)
    patch = (picked[:,:,:,None]*factor[None,None,:,:,None]).flatten(2,3)
    valid = support.gather(1,index)
    patch = patch*valid[:,:,None,None]
    add = a.new_zeros((batch,index.shape[1],len(ACTIONS),windows,width))
    slots = index[:,:,None,None,None].expand(-1,-1,len(ACTIONS),1,width)
    add.scatter_(3,slots,patch.unsqueeze(3))
    return a[:,None]+add.flatten(1,2).flatten(-2), valid


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        n = 9*5+4*4+2
        self.encode = nn.Sequential(nn.LayerNorm(n), nn.Linear(n,64), nn.SiLU())
        self.context = nn.Conv1d(64,64,3,padding=1)
        self.output = nn.Sequential(nn.Linear(128,64), nn.SiLU(), nn.Linear(64,2*len(ACTIONS)))

    def forward(self, f):
        x = self.encode(f)
        local = self.context(x.transpose(1,2)).transpose(1,2)
        return self.output(torch.cat((x, local), -1)).unflatten(-1,(len(ACTIONS),2))


def label_scale(value):
    return (value/SCALE).asinh()


@torch.no_grad()
def cache(project,side,net,parent,teacher,bank,rows,batch):
    pseudo = torch.cat([teacher(z.cuda()) for z in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    rng = torch.Generator().manual_seed(SEED)
    results = []
    for scene, packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y = packets[i:i+batch].cuda()
            _,_,a,delta,support,f = observe(y,net,parent)
            random = torch.rand(support.shape,generator=rng).cuda()
            index = random.masked_fill(~support,-1.).topk(SAMPLES,1).indices
            cand,valid = probe(a,delta,support,index)
            logits = study.classified(teacher,torch.cat((a[:,None],cand),1),batch,classes)
            labels = pseudo[i:i+batch]
            margin = stage.target_margin(logits,labels)
            target = (margin[:,1:]-margin[:,:1]).unflatten(1,(SAMPLES,len(ACTIONS)))
            baseline = margin[:,0]
            results.append(tuple(t.cpu() for t in (f,index,valid,target,baseline)))
        print("PAWR_WINDOW_U_CACHE",side,scene,len(rows),flush=True)
    data = tuple(torch.cat(t) for t in zip(*results,strict=True))
    if not all(bool(x.isfinite().all()) for x in data):
        raise ValueError("A source-window observation or margin is nonfinite")
    return data


def fit_model(model,data,side):
    f,index,valid,raw_margin,baseline = data
    target = label_scale(raw_margin)
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.004)
    eligible = torch.where(valid.any(1))[0]
    if not len(eligible):
        raise ValueError("No feasible source-window counterfactuals")
    for t in range(1,STEPS+1):
        ix = eligible[torch.randint(len(eligible),(96,),generator=rng)]
        z = model(f[ix].cuda())
        pos = index[ix].cuda()
        pred = z[torch.arange(len(ix),device=z.device)[:,None],pos]
        mean,lo = pred.unbind(-1)
        actual = target[ix].cuda()
        mask = valid[ix].cuda()
        w = (1.+2.*torch.exp(-baseline[ix].abs().cuda()/.8))[:,None]*mask
        loss = F.smooth_l1_loss(mean,actual,reduction="none")
        residual = actual-lo
        quantile = torch.maximum(.20*residual,-.80*residual)
        objective = ((loss+.30*quantile).mean(2)*w).sum()/w.sum()
        dual.step_update(objective,opt,list(model.parameters()))
        opt.step()
        if t in (1,500,1000,1500,STEPS):
            print("PAWR_WINDOW_FIT",side,t,float(objective.detach()),flush=True)
    model.eval().requires_grad_(False)


def choose(z,support):
    mean,lower = z.unbind(-1)
    protected = .60*mean+.40*lower
    editable = support.shape[-1]
    fixed = torch.as_tensor([dose==.006 for _,dose,_ in ACTIONS],device=z.device)
    # Both signs participate in one shared window ranking for the fixed-dose controls.
    mask_score = protected.masked_fill(~fixed,-torch.inf).amax(2).masked_fill(~support,-torch.inf)
    active = torch.zeros_like(support).scatter(1,mask_score.topk(max(1,editable//4),1).indices,True)&support
    receive = torch.as_tensor([d=="received" for d,_,_ in ACTIONS],device=z.device)
    scores = (protected.masked_fill(~(fixed&receive),-torch.inf),
              protected.masked_fill(~(fixed&~receive),-torch.inf),
              mean.masked_fill(~fixed,-torch.inf),
              protected.masked_fill(~fixed,-torch.inf),
              protected)
    k = torch.stack(tuple(x.argmax(2) for x in scores),1)
    key = torch.stack(tuple(x.gather(2,ix[:,:,None]).squeeze(2) for x,ix in zip(scores,k.unbind(1),strict=True)),1)
    utility = (key*active[:,None]).sum(2)/active.sum(1).clamp_min(1)[:,None]
    return k,active,utility


def proposals(a,delta,k,active):
    idx = (k//4)[:,:,:,None].expand(-1,-1,-1,delta.shape[-1])
    donor = delta.gather(1,idx)
    factor = multipliers(a.device).flatten()[k]
    update = donor*(active[:,None]*factor)[...,None]
    return a[:,None]+update.flatten(-2)


class Recovery(nn.Module):
    """Run the two current source-matched paths and choose from IQ evidence alone."""
    def __init__(self,paths,parent,rank,cut,method):
        super().__init__()
        self.paths,self.parent,self.rank = paths,parent,rank
        self.register_buffer("cut",torch.as_tensor(cut))
        self.method = CONTROLS.index(method)

    def forward(self,y):
        _,_,a,d,s,f = observe(y,self.paths,self.parent)
        k,mask,value = choose(self.rank(f),s)
        j = self.method
        wave = proposals(a,d,k[:,j:j+1],mask)[:,0]
        return torch.where((mask.any(1)&(value[:,j]>self.cut[j]))[:,None],wave,a)


@torch.no_grad()
def calibrate(project,side,net,parent,learner,bank,rows,batch):
    x = bank["clean"][rows.tolist()]
    scores,edited = [],[]
    for y in x.split(batch):
        _,_,_,_,s,f = observe(y.cuda(),net,parent)
        _,mask,value = choose(learner(f),s)
        scores.append(value.cpu())
        edited.append(mask.any(1).cpu())
    score = torch.cat(scores)[torch.cat(edited)]
    if len(score)<30 or not bool(score.isfinite().all()):
        raise ValueError("Insufficient supported source clean scores for window calibration")
    return torch.quantile(score,.99,dim=0)


def linear_agreement(net,test,batch):
    f,idx,mask,label,_ = test
    pairs=[]
    with torch.no_grad():
        for i in range(0,len(f),batch):
            out=net(f[i:i+batch].cuda()).cpu()
            win=idx[i:i+batch]
            pairs.append(out[torch.arange(len(win))[:,None],win,:,0])
    pred=torch.cat(pairs)
    sign=(label.abs()>=.003)&mask[:,:,None]
    valid=sign.sum((0,1))
    count=((pred*label>0)&sign).sum((0,1))
    return {str(act):[int(x),int(y)] for act,x,y in zip(ACTIONS,count,valid,strict=True)}


@torch.no_grad()
def inspect(project,side,out,batch,net,parent,learner,teacher,bank,rows,cut):
    pseudo = torch.cat([teacher(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    native,amp,dose,limit = compact.teacher(project,side)
    result=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        chunk=[]
        for i in range(0,len(rows),batch):
            y = packets[i:i+batch].cuda()
            e,anchor,a,d,s,f = observe(y,net,parent)
            k,mask,value = choose(learner(f),s)
            waves = proposals(a,d,k,mask)
            width=d.shape[-1]
            p=(waves-a[:,None]).unflatten(-1,(-1,width))
            expect=eq.power(y.unflatten(-1,(-1,width))).sqrt()[:,None]*multipliers(y.device).flatten()[k].abs()
            window_error=(eq.power(p).sqrt()-expect*mask[:,None]).abs()/eq.power(y).sqrt().clamp_min(1e-10)[:,None,None]
            if not bool(waves.isfinite().all()) or window_error.amax()>1e-6:
                raise ValueError("Actual finished window edits differ from the requested RMS/mask")
            base=torch.stack((a,e[:,0 if side=="wisig" else 1],compact.forward(native,amp,dose,limit,y)),1)
            logits=study.classified(teacher,torch.cat((base,waves),1),batch,classes)
            labels=pseudo[i:i+batch]
            hit=logits.argmax(2)==labels[:,None]
            m=stage.target_margin(logits,labels)
            use=(value>cut.cuda())&mask.any(1)[:,None]
            part=(hit,m,k,mask,anchor,use,value)
            chunk.append(tuple(t.cpu() for t in part))
        hit,m,k,mask,anchor,use,value=(torch.cat(a) for a in zip(*chunk,strict=True))
        support=mask.any(1)
        row=dict(scene=scene,reference=int(hit[:,0].sum()),native=int(hit[:,1].sum()),
                 fixed_pawr=int(hit[:,2].sum()),available=int(support.sum()),modes={})
        for j,mode in enumerate(CONTROLS):
            truth=hit[:,j+3]
            c={}
            for name,t in (("matched_windows",support),("clean_calibrated",use[:,j])):
                gain=truth&~hit[:,0]&t
                harm=~truth&hit[:,0]&t
                o=torch.where(t,truth,hit[:,0])
                edits=(mask&t[:,None])
                sources={d:int(((k[:,j]//4==u)&edits).sum()) for u,d in enumerate(stage.DIRECTIONS)}
                donor=((k[:,j]//4>0)&edits).any(1)
                donors={a:dict(selected=int((donor&(anchor==b)).sum()),
                    gain=int((donor&(anchor==b)&gain).sum()),harm=int((donor&(anchor==b)&harm).sum()))
                    for b,a in enumerate(("dura_reference","gain_reference"))}
                c[name]=dict(edits=int(t.sum()),windows=int(edits.sum()),gain=int(gain.sum()),harm=int(harm.sum()),
                    correct=int(o.sum()),margin_change=float(((m[:,j+3]-m[:,0])*t).sum()/t.sum().clamp_min(1)),
                    sources=sources,donors=donors)
            row["modes"][mode]=c
        result.append(row)
        print("PAWR_WINDOW_U_INSPECT",side,scene,flush=True)
    return result


def run(project,side,out,batch):
    t=time.perf_counter()
    net,parent = prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(net,parent,teacher,side)
    bank,_,old=compact.source(project,side)
    train,cal,hold=roles(bank,old)
    torch.manual_seed(SEED)
    rank=Rank().cuda()
    data=cache(project,side,net,parent,teacher,bank,train,batch)
    fit_model(rank,data,side)
    del data
    cut=calibrate(project,side,net,parent,rank,bank,cal,batch)
    compact.save(out/"window.pt",dict(side=side,parent=PARENT,rank=rank.state_dict(),cut=cut,actions=ACTIONS))
    result=inspect(project,side,out,batch,net,parent,rank,teacher,bank,hold,cut)
    finite=linear_agreement(rank,cache(project,side,net,parent,teacher,bank,hold,batch),batch)
    dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(train),calibration=len(cal),
        held=len(hold),views=result,window_sign_matches=finite,elapsed_seconds=time.perf_counter()-t,
        claim="Frozen clean pseudo-identity on legal source U only. No real TX or source V."))
    print("PAWR_WINDOW_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=16)
    args=parser.parse_args()
    run(args.project,args.side,args.root/args.side,args.batch)
