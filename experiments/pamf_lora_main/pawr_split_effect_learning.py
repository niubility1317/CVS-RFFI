"""Fit two exchangeable response networks using only the 2053 source training partition."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_conditional_response as r

PARENT="20261212-phase1-pawr-conditional-response-lora-wisig-s2026122053-r01"
COMMIT="e163ddb554762bd9d0735a29c5dbc28cd595fc12"
SEED=2026122063
STEPS=750
TAG="PAWR_EFFECT_LEARNING"
ARMS=("direct","effects")
ROUTES=("old","direct","effects","safe")
POLICIES=(*r.ACTIONS,"direct_net","effect_net","conservative")
PRIMARY=("effects","effect_net")
COHORTS=(("1963",(2026121513,2026121579,2026121589)),("1993",(2026121531,2026121561,2026121567)))


def root_for(project):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Unexpected input code")
    return root


def data_at(root,side,name):
    item=torch.load(root/side/name,map_location="cpu",weights_only=True)
    if item["side"]!=side:
        raise ValueError("Wrong source domain")
    return item


def factor(y):
    z,l,c,p,q,a,b=y.unbind(-1)
    return torch.stack((l-z,c-z,a-z,p-c-l+z,q-p,b-a-l+z),-1)


def reconstruct(x):
    l,c,a,i,q,k=x.unbind(-1)
    return torch.stack((torch.zeros_like(l),l,c,l+c+i,l+c+i+q,a,l+a+k),-1)


class Quality(nn.Module):
    """The same function processes both arms. No candidate index, receiver or scenario input."""
    def __init__(self,features,odd):
        super().__init__()
        self.register_buffer("center",torch.zeros(features))
        self.register_buffer("width",torch.ones(features))
        self.register_buffer("scale",torch.ones(odd))
        self.shared=nn.Sequential(nn.Linear(features,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,48),nn.SiLU())
        self.signed=nn.Linear(odd,32,bias=False)
        self.context=nn.Sequential(nn.Linear(48*2+32,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.12),
                                   nn.Linear(64,48),nn.SiLU())
        self.base=nn.Linear(48,1)
        self.effect=nn.Linear(48,6)
        nn.init.zeros_(self.effect.bias)

    @torch.no_grad()
    def normalize(self,x,z):
        self.scale.copy_(x.square().mean(0).sqrt().clamp_min(.0002))
        self.center.copy_(z.mean((0,1)))
        self.width.copy_(z.std((0,1)).clamp_min(.0002))

    def forward(self,x,z,method):
        h=self.shared(((z-self.center)/self.width).clamp(-4.,4.))
        contrast=self.signed((x/self.scale).tanh())
        pair=torch.stack((contrast,-contrast),1)
        v=self.context(torch.cat((h,h.flip(1),pair),-1))
        quality=self.base(v).squeeze(-1)
        detail=.04*self.effect(v)
        change=reconstruct(detail) if method=="effects" else F.pad(detail,(1,0))
        return quality,change


def loss(net,method,x,z,hit,merit):
    # The first axis is two independent channel realizations of the same source signal.
    score,pred=net(x.flatten(0,1),z.flatten(0,1),method)
    score=score.unflatten(0,x.shape[:2])
    pred=pred.unflatten(0,x.shape[:2])
    accuracy=hit.float().mean(-1)
    confidence=score.sigmoid()
    rank=F.binary_cross_entropy_with_logits(score,accuracy)
    margin=confidence[...,0]-confidence[...,1]
    advantage=merit[...,0,:].mean(-1)-merit[...,1,:].mean(-1)
    rank=rank+.5*(margin-advantage).square().mean()
    target=merit-merit[...,:1]
    if method=="direct":
        return rank+12.*(pred-target).square().mean()
    # Pay separately for the marginal effect of a frame correction and its interaction
    # with the other arm. The target is measured independently on both draws.
    impact=factor(target)
    interaction=(factor(pred)-impact).square().mean()
    # The loss sees all four potential outcomes; direct action vs endpoint is kept as well.
    regret=r.rewards(hit,merit)
    event=(hit!=hit[...,:1]).float()
    benefit=((pred-regret).square()*(1.+2.*event)).mean()
    differential=(pred-target).diff(dim=0).square().mean()
    stable=(margin[0]-margin[1]).square().mean()
    return rank+.22*stable+8.*benefit+7.*interaction+2.*differential


def train_member(x,z,hit,merit,groups,method,fold,device):
    torch.manual_seed(SEED+fold)
    valid=groups[:1920]!=fold
    make=lambda t:t.unflatten(0,(2,1920))[:,valid].to(device)
    x,z,hit,merit=map(make,(x,z,hit,merit))
    net=Quality(z.shape[-1],x.shape[-1]).to(device)
    net.normalize(x.flatten(0,1),z.flatten(0,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.018)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1.5e-5)
    generator=torch.Generator().manual_seed(SEED+fold)
    history=[]
    for step in range(1,STEPS+1):
        idx=torch.randint(x.shape[1],(96,),generator=generator).to(device)
        value=loss(net,method,x[:,idx],z[:,idx],hit[:,idx],merit[:,idx])
        opt.zero_grad(set_to_none=True)
        value.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        decay.step()
        if step==1 or step==STEPS:
            history.append(float(value.detach()))
    return net.eval().requires_grad_(False),history


def judge(bundle,x,z,method):
    members=[model(x,z,method) for model in bundle]
    confidence=torch.stack([p.sigmoid() for p,_ in members],0)
    effect=torch.stack([e for _,e in members],0)
    return confidence[:,:,0]-confidence[:,:,1],effect


def fit(side,values,device):
    x,z,old,groups,hit,merit,allow,applied=values
    if x.shape[0]!=3840 or not torch.equal(groups,groups[:960].repeat(4)) or not torch.equal(
        torch.bincount(groups[:960]),torch.full((4,),240,dtype=torch.long)):
        raise ValueError("Physical folds must remain aligned over all four source exposures")
    models,logs={},{}
    for method in ARMS:
        models[method],logs[method]=[],[]
        for k in range(4):
            net,history=train_member(x,z,hit,merit,groups,method,k,device)
            models[method].append(net)
            logs[method].append(history)
            print(TAG+"_FIT",side,method,k,STEPS,*history,flush=True)
    return models,logs


@torch.no_grad()
def tie_order(project,side,cohort,index,view,device):
    """Recover the 2053 tie key from its IQ only when the old comparison tied."""
    stack,_=r.u.study.load(project,side)
    partition=r.u.held_groups(project,side)[0 if cohort=="1963" else 1]
    bank,rows,_=partition[index]
    observations=r.u.repeat.fresh_views(project,side,bank,rows,index)
    y=next(z for k,z in enumerate(observations) if k==view)
    orders=[]
    for batch in y.split(48 if side=="wisig" else 24):
        states=r.weak.stages(*stack[:2],batch.to(device))[2]
        orders.append(r.q.study.branch.waveform_order(states[:,(2,4)]))
    return torch.cat(orders)


@torch.no_grad()
def select(models,features,flags,resolve_tie=None):
    x,z,old,eligible=features
    applied,allow=flags
    direct,a=judge(models["direct"],x,z,"direct")
    refined,b=judge(models["effects"],x,z,"effects")
    first,second=direct.mean(0),refined.mean(0)
    # A cautious fourth candidate requires agreement across fits before changing either sign.
    support=torch.cat((direct,refined),0)
    stable=(support.amin(0)>0)|(support.amax(0)<0)
    caution=torch.where(stable,.5*(first+second),old)
    response=torch.stack((old,.25*old+.75*first,.25*old+.75*second,caution),1)
    response=torch.where(eligible[:,None],response,old[:,None])
    if not bool(response.isfinite().all() and a.isfinite().all() and b.isfinite().all()):
        raise ValueError("Nonfinite posterior")
    fallback=(old<0.).long()
    if bool((old==0).any()):
        fallback=torch.where(old==0,resolve_tie(),fallback)
    ids=torch.where(response==0,fallback[:,None],(response<0.).long())
    conservative=torch.cat((a,b),0)
    policies=[]
    for predictions,penalty in ((a,.35),(b,.5),(conservative,1.)):
        values=predictions.mean(0)-penalty*predictions.std(0)
        values[:,:,2:]=values[:,:,2:].masked_fill(~allow[:,:,None],-torch.inf)
        # Identical proposals must give the same endpoint when the old operator was off.
        best=values.argmax(-1)
        policies.append(torch.where(eligible[:,None],best,torch.ones_like(best)))
    return ids,torch.stack(policies,2)


def smoke(checkpoint,side,device):
    if checkpoint["seed"]!=r.SEED or checkpoint["parent"]!=r.PARENT or tuple(checkpoint["actions"])!=r.ACTIONS:
        raise ValueError("Wrong 2053 action family")
    torch.manual_seed(SEED)
    route=checkpoint["models"]["route"][0]
    choice=checkpoint["models"]["choice"][0]
    x=torch.randn(6,route[0].numel(),device=device)
    z=torch.randn(6,2,choice[0].numel(),device=device)
    probe=Quality(z.shape[-1],x.shape[-1]).to(device).eval()
    for params,y,odd in ((route,x,True),(choice,z,False)):
        m=[tuple(t.to(device) for t in params)]
        if not bool(r.estimate(m,y,odd).isfinite().all()):
            raise ValueError("Invalid parent inference")
    for method in ARMS:
        a,b=probe(x,z,method)
        c,d=probe(-x,z.flip(1),method)
        torch.testing.assert_close(a.flip(1),c)
        torch.testing.assert_close(b.flip(1),d)
    print(TAG+"_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def cases():
    for cohort,seeds in COHORTS:
        for index in range(6):
            yield cohort,index,seeds[index//2]


def run(project,side,out):
    start=time.perf_counter()
    root=root_for(project)
    device="cuda"
    checkpoint=data_at(root,side,"conditional.pt")
    smoke(checkpoint,side,device)
    training=data_at(root,side,"fit.pt")
    if training["seed"]!=r.SEED:
        raise ValueError("Unknown training data")
    models,logs=fit(side,training["values"],device)
    del training
    params=sum(p.numel() for p in models["effects"][0].parameters())
    state={k:[m.state_dict() for m in v] for k,v in models.items()}
    r.q.compact.save(out/"quality.pt",dict(side=side,parent=PARENT,steps=STEPS,seed=SEED,state=state))
    print(TAG+"_FROZEN",side,flush=True)
    for cohort,index,_ in cases():
        sample=data_at(root,side,f"{cohort}-{index}-inputs.pt")
        if len(sample["views"])!=3 or len(sample["flags"])!=3:
            raise ValueError("Incomplete source features")
        choices=[]
        for view,(feat,flags) in enumerate(zip(sample["views"],sample["flags"],strict=True)):
            if any(len(z)!=450 for z in (*feat,*flags)):
                raise ValueError("Expected one 450-record view")
            sel=select(models,tuple(z.to(device) for z in feat),tuple(z.to(device) for z in flags),
                       lambda:tie_order(project,side,cohort,index,view,device))
            choices.append(tuple(t.cpu() for t in sel))
        r.q.compact.save(out/f"{cohort}-{index}-choices.pt",dict(side=side,views=choices))
    r.q.dual.bench.write_json(out/"training.json",dict(side=side,parent=PARENT,logs=logs,parameter_count=params,
                                                       time_before_score=time.perf_counter()-start))
    print(TAG+"_CHOICES_COMPLETE",side,flush=True)
    # Only the child scorer opens the archived agreement table, after all choices are fixed.
    script=Path(__file__).with_name("pawr_split_launch.py")
    subprocess.run([sys.executable,"-u",str(script),"pawr_split_effect_learning",str(project),
                    "score",side,str(project),str(out.parent)],check=True)
    print(TAG+"_U_COMPLETE",side,flush=True)



def score_view(panes,side):
    truth=tuple(torch.stack(y) for y in zip(*(p[0] for p in panes),strict=True))
    sel,action=(torch.stack(y) for y in zip(*(p[1] for p in panes),strict=True))
    applied,allowed=(torch.stack(y) for y in zip(*(p[2] for p in panes),strict=True))
    controls,hit=truth
    d,g,pawr,amp=controls.unbind(2)
    if not torch.equal(hit[:,:,0,0],d):
        raise ValueError("Cached branch and comparison rows do not align")
    native=d if side=="wisig" else g
    cmp=r.u.repeat.paired_counts
    def at(table,idx):
        return table.gather(2,idx[:,:,None]).squeeze(2)
    def choose(idx,slot):
        bank=hit.gather(2,idx[:,:,None,None].expand(-1,-1,1,len(r.ACTIONS))).squeeze(2)
        return bank[:,:,slot] if isinstance(slot,int) else at(bank,slot)
    old=sel[:,:,0]
    frozen=choose(old,1)
    def record(y):
        return dict(count=int(y.sum()),native=cmp(y,native),pawr=cmp(y,pawr),amp=cmp(y,amp),frozen=cmp(y,frozen))
    result=dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),frozen=int(frozen.sum()),
                amp=int(amp.sum()),reference=int(choose(old,0).sum()),routes={})
    for k,key in enumerate(ROUTES):
        idx=sel[:,:,k]
        ref=choose(idx,0)
        counts=torch.bincount(idx.flatten(),minlength=2)
        modes={name:record(choose(idx,i)) for i,name in enumerate(r.ACTIONS)}
        analysis={}
        for j,label in enumerate(POLICIES[len(r.ACTIONS):]):
            act=at(action[:,:,:,j],idx)
            frame=torch.tensor(r.FRAME_ONLY)[act]
            local=torch.tensor(r.WITH_LOCAL)[act]
            main=choose(idx,act)
            modes[label]=record(main)
            prior=choose(idx,local.long())
            indiv=choose(idx,frame)
            first=local&at(applied,idx)
            second=(frame>0)&at(allowed,idx)
            analysis[label]=dict(actions=torch.bincount(act.flatten(),minlength=len(r.ACTIONS)).tolist(),
                writes=int((first|second).sum()),local=int(first.sum()),frame=int(second.sum()),
                both=int((first&second).sum()),without_frame=cmp(main,prior),without_local=cmp(main,indiv),
                increment=cmp(main,ref),net_interaction=int(main.sum()-prior.sum()-indiv.sum()+ref.sum()))
        result["routes"][key]=dict(usage=counts.tolist(),switches=int((idx!=old).sum()),
            reference_change=cmp(ref,choose(old,0)),variants=modes,analysis=analysis)
    return result


def score(project,side,out):
    root=root_for(project)
    if not (out/"training.json").is_file() or any(not (out/f"{cohort}-{i}-choices.pt").is_file()
                                                    for cohort,i,_ in cases()):
        raise ValueError("Scoring before all choices are recorded")
    panels=[]
    for cohort,i,origin in cases():
        choices=data_at(out.parent,side,f"{cohort}-{i}-choices.pt")["views"]
        flags=data_at(root,side,f"{cohort}-{i}-inputs.pt")["flags"]
        values=data_at(root,side,f"{cohort}-{i}-scores.pt")["views"]
        if len(choices)!=3 or len(values)!=3:
            raise ValueError("Incomplete frozen predictions")
        panes=list(zip(values,choices,flags,strict=True))
        results={k:score_view(p,side) for k,p in (("clean",panes[:1]),("suburban",panes[1:2]),
                                                 ("urban",panes[2:]),("disturbed",panes[1:]))}
        panels.append(dict(cohort=cohort,origin=origin,results=results))
    r.q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,seed=SEED,steps=STEPS,
        routes=ROUTES,policies=POLICIES,primary=PRIMARY,panels=panels,hold=[450]*len(panels),gate_fit=960,
        claim="Frozen 2053 IQ candidate outputs. Paired source U diagnostic only. No deployment or target claim."))
    print(TAG+"_SCORED",side,len(panels),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan","score"))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if args.phase=="scan":
        if any(out.glob("*.pt")) or any(out.glob("*.json")):
            raise FileExistsError("Existing effect learner outputs")
        run(args.project,args.side,out)
    else:
        if (out/"source-u.json").exists():
            raise FileExistsError("Already scored")
        score(args.project,args.side,out)
