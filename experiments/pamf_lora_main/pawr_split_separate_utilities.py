"""Counterfactual packet reference risk and two independent within-packet IQ regressions."""
import argparse
import time
from pathlib import Path

import torch
from torch import nn

from . import pawr_split_frozen_components as prev


q,weak,base,repeat,balanced,study = prev.q,prev.weak,prev.base,prev.repeat,prev.balanced,prev.study
rms,unit,power,window = weak.rms,weak.unit,weak.power,weak.window
SEED = 2026122003
TAG = "PAWR_SEPARATE_UTILITIES"
STEPS = 1800
BRANCHES = ("dura","gain")
BASIS_SIZE = 6
# Five actual waves used to measure the effect of branch removal in each variant.
METHODS = ("peer","temporal","spectral","joint","confidence")
POLICIES = ("unchanged","local","overlap")
RATES = (.2,.5)
PRIMARY = ("joint","local")
FROZEN_RUN = "20261212-phase1-pawr-separate-utilities-lora-wisig-s2026122003-r01"
FROZEN_COMMIT = "59c21a51de4f39fb5361b6186d846b7653bcf404"


def correlation(a,b):
    return (unit(a)*unit(b).conj()).mean(-1)


def informative(x):
    z=unit(x)
    a,b=correlation(z[...,1:],z[...,:-1]),correlation(z[...,4:],z[...,:-4])
    return torch.stack((rms(x).log1p(),z.abs().amax(-1),a.real,a.imag,b.real,b.imag),-1)


def signed_features(y,z,mid):
    """The ordered difference changes sign under permutation. No branch ID or intercept."""
    f,_,_=q.study.branch.evidence(y,z,mid)
    k=informative(window(z))
    s=informative(window(z-mid))
    h=torch.cat((f.transpose(-1,-2),k,s),-1)
    r=torch.cat((h.mean(2),h.std(2),h.amax(2)),2)
    return r[:,0]-r[:,1]


def solve(x,t,strength,*,center):
    x,t=x.double(),t.double()
    bias = x.mean(0) if center else torch.zeros_like(x[0])
    offset = t.mean(0) if center else torch.zeros_like(t[0])
    scale = (x-bias).square().mean(0).sqrt().clamp_min(.0005)
    f=((x-bias)/scale).clamp(-4.,4.)
    matrix=f.T@f/len(f)+strength*torch.eye(f.shape[1],device=f.device,dtype=f.dtype)
    beta=torch.linalg.solve(matrix,f.T@(t-offset)/len(f))
    return tuple(z.float() for z in (bias,scale,beta,offset))


def regression(params,x):
    center,scale,beta,mean=params
    return ((x-center)/scale).clamp(-4.,4.)@beta+mean


def choose(pair,signed):
    tie=q.study.branch.waveform_order(pair)
    return torch.where(signed==0.,tie,(signed<0).long())


def at(z,idx):
    return z[torch.arange(len(z),device=z.device),idx]


def make_atoms(k,t,h,ref):
    """Per-window transfer of native update, alternate fit, and two filter families."""
    j=1+2*k
    signal,early,end=t[:,0],t[:,j],t[:,j+1]
    primary=h[:,1-k,k]
    other=h[:,k,k]
    r,s,m,z=map(window,(ref,signal,early,end))
    standard=window(weak.peer_field(ref,primary))
    alternate=window(weak.peer_field(ref,other))
    step=weak.to_field(z-m,z)
    if k==0:
        # First and second discrete derivatives with reflected signal boundaries.
        edge=torch.cat((ref[:,1:2],ref,ref[:,-2:-1]),1)
        a=window(.5*(edge[:,2:]-edge[:,:-2]))
        b=window(edge[:,2:]+edge[:,:-2]-2.*ref)
    else:
        # The relative complex innovation is identified in the gain branch, then
        # applied to a distinct reference spectrum at the very same window positions.
        p,g,w=(torch.fft.fft(v,norm="ortho") for v in (m,z,r))
        field=(g-p)*g.conj()/(g.abs().square()+.08*power(g)[...,None]+1e-7)
        a=torch.fft.ifft(w*field.real,norm="ortho")
        b=torch.fft.ifft(w*(1j*field.imag),norm="ortho")
    atoms=torch.stack((r*(standard.exp()-1.),r*(alternate.exp()-1.),
                       r*step,a,b,r*(standard-primary.unflatten(-1,standard.shape[-2:]))),2)
    norm=rms(atoms)
    directions=atoms/norm.clamp_min(1e-5)[...,None]
    corr=[correlation(i,j) for i,j in ((r,z),(m,z),(r,s),(z,s),(a,b),(atoms[:,:,0],atoms[:,:,1]))]
    features=torch.cat((informative(r),informative(s),informative(z),informative(z-m),
        torch.stack([v for c in corr for v in (c.real,c.imag)],-1),(norm*100.).log1p()),-1)
    return directions,features.clamp(-8.,8.)


class LocalUpdate(nn.Module):
    def __init__(self,shape=36+BASIS_SIZE):
        super().__init__()
        self.enter=nn.Sequential(nn.LayerNorm(shape),nn.Linear(shape,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.neighborhood=nn.Sequential(nn.Conv1d(48,48,3,padding=1),nn.SiLU(),nn.Conv1d(48,32,3,padding=1))
        self.out=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,BASIS_SIZE))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,x):
        z=self.enter(x)
        local=self.neighborhood(z.transpose(1,2)).transpose(1,2)
        pooled=z.mean(1,keepdim=True).expand_as(z)
        return .016*self.out(torch.cat((z,local,pooled),2)).tanh()


def sufficient(atoms,ref,x,measurement,clean):
    """Exact quadratic risk in the six-dimensional local dictionary."""
    level=rms(window(measurement)).clamp_min(.01)
    truth=window(x)*weak.local_reference(x,ref)
    r=window(ref)
    delta=(truth-r)/level[...,None]
    phase=r/r.abs().clamp_min(.04)
    radial=(atoms*phase[:,:,None].conj()).real
    gap=(truth.abs()-r.abs())/level[...,None]
    gram=(atoms@atoms.mH).real+.4*(radial@radial.transpose(-2,-1))
    gram=gram/atoms.shape[-1]
    linear=((atoms*delta[:,:,None].conj()).real+.4*radial*gap[:,:,None]).mean(-1)
    reliable=(correlation(truth,r).abs()-.18).clamp(.05,.82)
    weight=reliable/(power(delta)+.01)
    return gram,linear,weight,torch.full_like(weight,clean,dtype=torch.bool)


@torch.no_grad()
def branch_cache(project,side,bank,rows,stack,batch):
    paths,timer,_,models=stack
    clean=bank["clean"][rows.tolist()]
    data=[[],[]]
    for v,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            x=clean[i:i+len(y)].cuda()
            t=weak.stages(paths,timer,y)[2]
            h,_=weak.from_stages(models,t)
            for ref in (t[:,2],t[:,4]):
                for j in range(2):
                    atoms,f=make_atoms(j,t,h,ref)
                    samples=(f,*sufficient(atoms,ref,x,y,v==0))
                    data[j].append(tuple(a.cpu() for a in samples))
        print(TAG+"_BRANCH_CACHE",side,v,len(rows),flush=True)
    return [base.parent.pack_cache(a) for a in data]


def fit_branch(side,name,cache):
    torch.manual_seed(SEED+BRANCHES.index(name))
    net=LocalUpdate().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.012)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-5)
    rng=torch.Generator().manual_seed(SEED)
    trajectory=[]
    for step in range(1,STEPS+1):
        idx=torch.randint(len(cache[0]),(64,),generator=rng)
        f,gram,linear,w,clean=(v[idx].cuda() for v in cache)
        c=net(f)
        energy=(c*(gram@c.unsqueeze(-1)).squeeze(-1)).sum(2)
        signed=energy-2.*(linear*c).sum(2)
        rough=(c[:,1:]-c[:,:-1]).square().mean()
        # Penalize increases on individual windows, and remove gratuitous edits on clean.
        risk=signed+1.35*signed.relu()+torch.where(clean,6.,.15)*energy+.22*c.square().sum(2)
        loss=(risk*w).mean()+1.8*rough
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step==1 or step%450==0 or step==STEPS:
            trajectory.append([step,float(loss.detach()),float(norm),float(energy.detach().mean())])
            print(TAG+"_BRANCH",side,name,*trajectory[-1],flush=True)
    return net.eval().requires_grad_(False),trajectory


def native_views(y,stack,gate):
    # Recover the exact reference and original 1993 adoption mask before interventions.
    data,ctx=balanced.factorial(y,stack,return_context=True)
    raw,ref,idx,w,f,ok,same=data
    t,mid,h=ctx
    net,mu,sd,cut=gate
    take=(weak.scores(net(((f-mu)/sd).clamp(-8.,8.)))[:,balanced.PEER]>=cut[1]) & ok & same
    old,ratios,_=study.render(ref,w[:,(3,1)])
    old_joint=old[:,1,study.MAP[1][0]]
    amount=rms(window(w[:,1,1]-ref))
    aligned=t[:,(2,4)]
    plain=signed_features(y,raw,mid)
    fixed=signed_features(t[:,0],aligned,t[:,(1,3)])
    return raw,aligned,ref,idx,old_joint,take,t,h,amount,plain,fixed


def direction(net,k,t,h,r):
    atoms,f=make_atoms(k,t,h,r)
    coef=net(f)
    delta=(atoms*coef[...,None]).sum(2)
    return unit(atoms[:,:,0]),unit(delta),rms(delta),f


def actions(ref,d,g,amount):
    # Every combination uses the same packet/window/dose. If a local correction
    # is unavailable the other branch still has its own independent direction.
    d0,d1,dr,_=d
    g0,g1,gr,_=g
    blend_d=unit(.55*d0+.45*d1)
    blend_g=unit(.55*g0+.45*g1)
    confidence=(dr+.002)/(dr+gr+.004)
    du=torch.stack((d0,blend_d,d0,blend_d,d1),1)
    gu=torch.stack((g0,g0,blend_g,blend_g,g1),1)
    p=torch.full_like(du.real[...,0],.5)
    p[:,-1]=confidence.clamp(.2,.8)
    total=p[...,None]*du+(1-p[...,None])*gu
    level=rms(total)
    supported=(level>.15)&(rms(du)>.99)&(rms(gu)>.99)
    scale=amount[:,None,:]*supported.all(1,keepdim=True)
    factor=(scale/level.clamp_min(.15))[...,None]
    natural_d=du*p[...,None]*factor
    natural_g=gu*(1-p[...,None])*factor
    moves=torch.stack((natural_d+natural_g,natural_d,natural_g,
                       du*scale[...,None],gu*scale[...,None]),2)
    mismatch=(rms(moves[:,:,(0,3,4)])-scale[:,:,None]).abs().amax()
    if mismatch>4e-6 or not bool(moves.isfinite().all()):
        raise ValueError("Unequal intervention magnitudes")
    return ref[:,None,None]+moves.flatten(-2),supported,level


def action_features(t,ref,d,g,amount,level):
    s,r=window(t[:,0]),window(ref)
    metrics=[correlation(s,r),correlation(d[1],g[1]),correlation(d[0],d[1]),correlation(g[0],g[1]),
             correlation(s-r,d[1]),correlation(s-r,g[1])]
    context=torch.stack((d[2]*50,g[2]*50,amount*100.,level[:,3],
                         *[value for corr in metrics for value in (corr.real,corr.imag)]),-1)
    feature=torch.cat((context,informative(r),informative(s-r)),2)
    return torch.cat((feature.mean(1),feature.std(1),feature.amax(1)),1)


def propose(t,h,amount,ref,nets):
    d,g=(direction(nets[k],j,t,h,ref) for j,k in enumerate(BRANCHES))
    wave,supported,level=actions(ref,d,g,amount)
    good=(supported.all(1)&(amount>1e-8)).any(1)
    return wave,good,action_features(t,ref,d,g,amount,level)


def fitting_mask(order):
    # N607's Torch build does not have a working NumPy bridge.
    train=torch.zeros(len(order),dtype=torch.bool)
    train[torch.tensor(order[:960].tolist(),dtype=torch.long)]=True
    return train


@torch.no_grad()
def utility_cache(project,side,bank,rows,stack,gate,nets,reader,batch,train):
    # Only the fitting packets ever reach the teacher. Retain the original row
    # order during simulation so the calibration and training draws do not move.
    clean=bank['clean'][rows[train.tolist()].tolist()]
    teacher=torch.full((len(rows),),-1,dtype=torch.long)
    teacher[train]=torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
    parts=[]
    for view,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            raw,pair,ref,idx,old,take,t,h,amount,plain,fixed=native_views(y,stack,gate)
            proposals,features=[],[]
            for arm in pair.unbind(1):
                w,good,f=propose(t,h,amount,arm,nets)
                proposals.append(w[:,3,(0,3,4)])
                features.append(f)
            select=train[i:i+len(y)].cuda()
            labels=torch.full((len(y),2),torch.nan,device=y.device)
            target=torch.full_like(labels,torch.nan)
            if bool(select.any()):
                all_iq=torch.cat((raw,pair,*proposals),1)[select]
                logits=q.study.classified(reader,all_iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
                hit,margin=weak.labels(logits,teacher[i:i+len(y)].cuda()[select])
                value=hit.float()+.08*torch.tanh(margin/2.)
                labels[select]=torch.stack((value[:,0]-value[:,1],value[:,2]-value[:,3]),1)
                options=value[:,4:].reshape(-1,2,3)
                joint,d_only,g_only=options.unbind(2)
                change=joint-value[:,2:4]
                soft=(margin[:,4:].reshape(-1,2,3)[:,:,0]-margin[:,2:4]).clamp(-1.,1.)
                target[select]=change+.14*(joint-d_only)+.14*(joint-g_only)+.04*soft
            pieces=(plain,fixed,labels,torch.stack(features,1),target,take,
                    torch.full_like(take,view==0))
            parts.append(tuple(a.cpu() for a in pieces))
        print(TAG+"_UTILITY_CACHE",side,view,len(rows),flush=True)
    return base.parent.pack_cache(parts)


def fit_risk(cache,order):
    plain,fixed,y,features,target,old,clean=balanced.reorder(cache,order.tolist())
    train=torch.arange(len(y)).remainder(1200)<960
    test=~train & ~clean
    if not all(torch.equal(t.isfinite().all(1),train) for t in (y,target)):
        raise ValueError("The teacher and utility roles must agree")
    # Each fit estimates the same signed utility on unnamed, ordered candidates.
    # Exchanging the two candidate waveforms negates the input and the predicted utility.
    models={}
    for key,x,j in (("raw",plain,0),("timed",fixed,1)):
        for mode,weight in (("smooth",3.),("conditional",.18)):
            models[key+"_"+mode]=solve(x[train],y[train,j],weight,center=False)
    f=features[train].flatten(0,1)
    t=target[train].flatten(0,1)
    models['adoption']=solve(f,t,2.,center=True)
    models['disturbed']=solve(f,(~clean[train]).float().repeat_interleave(2),.4,center=True)
    # Withheld rows choose only one numerical threshold for the independent IQ utility.
    choose_second=regression(models['timed_smooth'],fixed)<0
    row=at(features,choose_second.long())
    score=utility(models,row)
    threshold=torch.quantile(score[test],.5)
    if not bool(score.isfinite().all()) or int(test.sum())!=480:
        raise ValueError("Utility calibration size or score invalid")
    return models,threshold,dict(events=(y[train].abs()>.5).sum(0).tolist(),
                                  calibration=int(test.sum()),cut=float(threshold))


def utility(models,x):
    probability=regression(models["disturbed"],x)
    return regression(models["adoption"],x)-.075*(.85-probability).relu()


def to_device(params,device):
    return {k:tuple(t.to(device) for t in values) for k,values in params.items()}


ROUTERS=("raw_smooth","raw_conditional","timed_smooth","timed_conditional")
MAIN=ROUTERS.index("timed_smooth")


@torch.no_grad()
def predict(y,stack,gate,nets,models,cut):
    raw,pair,ref,idx,old,take,t,h,amount,plain,fixed=native_views(y,stack,gate)
    logits=torch.stack([regression(models[key],plain if key.startswith("raw") else fixed) for key in ROUTERS],1)
    choices=torch.stack([choose(raw if k<2 else pair,v) for k,v in enumerate(logits.unbind(1))],1)
    reference=at(pair,choices[:,MAIN])
    d,g=(direction(nets[k],j,t,h,reference) for j,k in enumerate(BRANCHES))
    w,supported,level=actions(reference,d,g,amount)
    score=utility(models,action_features(t,reference,d,g,amount,level))
    common=supported.all(1)&(amount>1e-8)
    good=common.any(1)
    mask=torch.stack((take&good,(score>=cut)&good,take&(score>=cut)&good),1)
    # Re-evaluate the surviving branch in its own native recovery coordinates.
    # Hold the timing, action strength, support, and adoption schedule fixed.
    solo=[]
    for j,k in enumerate(BRANCHES):
        z=pair[:,j]
        a,b,scale,_=direction(nets[k],j,t,h,z)
        blend=unit(.55*a+.45*b)
        solo.append(z+(blend*(amount*common)[...,None]).flatten(1))
    if not bool(logits.isfinite().all() and score.isfinite().all()):
        raise ValueError("Nonfinite adoption or endpoint score")
    return raw,pair,ref,idx,old,take,choices,w,torch.stack(solo,1),mask,common.sum(1),(amount>1e-8).sum(1)


@torch.no_grad()
def evaluate(project,side,bank,rows,stack,gate,nets,models,cut,reader,control,batch,i):
    x=bank["clean"][rows.tolist()]
    teacher=torch.cat([reader(s.cuda()).argmax(1) for s in x.split(batch)])
    panes=[]
    for v,signals in enumerate(repeat.fresh_views(project,side,bank,rows,i)):
        pieces=[]
        for j in range(0,len(rows),batch):
            y=signals[j:j+batch].cuda()
            raw,pair,ref,idx,old,original,choices,w,solo,mask,good,total=predict(y,stack,gate,nets,models,cut)
            fixed=q.compact.forward(*control,y)
            main=torch.where(original[:,None],old,ref)
            waves=torch.cat((raw,pair[:,1:2],fixed[:,None],main[:,None]),1)
            classes=q.dual.identity.CLASSES_PER_SIDE[side]
            score=q.study.classified(reader,waves,batch,classes).argmax(2)
            source=score[:,(0,2)]
            before=at(source,choices[:,MAIN])
            active=mask.any(1)
            # Only the four ablation columns of the primary geometry need classification.
            detail=torch.cat((w[:,:,0],w[:,3,1:],solo),1)
            judged=before[:,None].expand(-1,detail.shape[1]).clone()
            if bool(active.any()):
                judged[active]=q.study.classified(reader,detail[active],batch,classes).argmax(2)
            target=teacher[j:j+len(y),None]
            pieces.append(tuple(a.cpu() for a in (score==target,judged==target,idx,choices,
                                                   original,mask,good,total)))
        panes.append(base.parent.pack_cache(pieces))
        print(TAG+"_HELD",side,i,v,len(rows),flush=True)
    return {k:stats(p,side) for k,p in (("clean",panes[:1]),("suburban",panes[1:2]),
                                        ("urban",panes[2:]),("disturbed",panes[1:]))}


def stats(panes,side):
    hits,results,oldid,choices,oldmask,masks,valid,total=(torch.stack(z) for z in zip(*panes,strict=True))
    d,g,timed,pawr,legacy=hits.unbind(2)
    native=d if side=="wisig" else g
    oldref=torch.where(oldid==0,d,g)
    routes=[torch.where(sel==0,d,g if j<2 else timed) for j,sel in enumerate(choices.unbind(2))]
    ref=routes[MAIN]
    cmp=repeat.paired_counts
    def comparison(h):
        return dict(count=int(h.sum()),native=cmp(h,native),pawr=cmp(h,pawr),legacy=cmp(h,legacy))
    routers={}
    for key,idx,z in zip(ROUTERS,choices.unbind(2),routes,strict=True):
        routers[key]=dict(**comparison(z),usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
                          vs_oldref=cmp(z,oldref),swaps=int((idx!=oldid).sum()),vs_fixed_gain=cmp(z,timed))
    variants=results[:,:,:len(METHODS)]
    dpart,gpart,dm,gm,onlyd,onlyg=results[:,:,len(METHODS):].unbind(2)
    policies={}
    for policy,take in zip(POLICIES,masks.unbind(2),strict=True):
        apply=lambda value:torch.where(take,value,ref)
        pred=[apply(z) for z in variants.unbind(2)]
        peer,temporal,spectral,main,confidence=pred
        readouts={key:dict(**comparison(z),vs_ref=cmp(z,ref)) for key,z in zip(METHODS,pred,strict=True)}
        policies[policy]=dict(writes=int(take.sum()),eligible=int((valid>0).sum()),
            active_windows=int((take*valid).sum()),available_windows=int((take*total).sum()),
            methods=readouts,vs_peer=cmp(main,peer),new_temporal=cmp(main,spectral),new_spectral=cmp(main,temporal),
            natural=[cmp(main,apply(gpart)),cmp(main,apply(dpart))],
            matched=[cmp(main,apply(gm)),cmp(main,apply(dm))],
            whole=[cmp(main,torch.where(take,onlyg,timed)),cmp(main,torch.where(take,onlyd,d))],
            exclusive=int((take&main&~ref&~dm&~gm).sum()),missed=int((take&~main&(ref|dm|gm)).sum()))
    return dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),legacy=int(legacy.sum()),
                initial_usage=torch.bincount(oldid.flatten(),minlength=2).tolist(),
                oldmask=int(oldmask.sum()),oldref=comparison(oldref),timed_gain=comparison(timed),
                routers=routers,policies=policies)


@torch.no_grad()
def smoke(side,stack,gate):
    balanced.smoke(side,stack,gate)
    y=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    raw,pair,ref,idx,old,take,t,h,amount,plain,fixed=native_views(y,stack,gate)
    # Confirm exact historical choice and action before changing the decision.
    e,r,i,actions0,take0,same=prev.locked(y,stack,gate)
    torch.testing.assert_close(idx,i)
    torch.testing.assert_close(take,take0[:,0])
    torch.testing.assert_close(old,actions0[:,0],atol=4e-6,rtol=2e-5)
    both=pair
    reverse=signed_features(t[:,0],both.flip(1),t[:,(1,3)].flip(1))
    torch.testing.assert_close(-fixed,reverse,rtol=1e-5,atol=1e-5)
    params=solve(fixed,torch.arange(len(y),device=y.device).float(),3.,center=False)
    torch.testing.assert_close(regression(params,fixed),-regression(params,reverse),rtol=1e-4,atol=1e-5)
    for k in range(2):
        atoms,f=make_atoms(k,t,h,ref)
        if not bool(atoms.isfinite().all() and f.isfinite().all()):
            raise ValueError("Invalid native stage transfer")
    print(TAG+"_COUNTERFACTUAL_PASS",side,flush=True)


def held_groups(project,side):
    first,second=repeat.cohorts(project,side),prev.cohorts(project,side)
    seen=set()
    for bank,idx,_ in (*first,*second):
        keys=set(bank["physical_u_rows"][idx].tolist())
        if len(keys)!=450 or seen.intersection(keys):
            raise ValueError("Repeated physical held samples")
        seen.update(keys)
    return first,second


def load_frozen(project,side):
    parent=project/"runs"/FROZEN_RUN
    if (parent/"CODE_COMMIT").read_text().strip()!=FROZEN_COMMIT:
        raise ValueError("Unexpected branch training code")
    saved=torch.load(parent/side/"local.pt",map_location="cpu",weights_only=True)
    if (saved["side"],saved["seed"],saved["steps"])!=(side,SEED,STEPS):
        raise ValueError("Incompatible branch checkpoint")
    logs={k:[] for k in BRANCHES}
    for line in (parent/side/"source-u.log").read_text(encoding="utf8").splitlines():
        if line.startswith(f"{TAG}_BRANCH {side} "):
            _,_,key,step,loss,norm,energy=line.split()
            logs[key].append([int(step),float(loss),float(norm),float(energy)])
    if not all(v and v[-1][0]==STEPS for v in logs.values()):
        raise ValueError("Incomplete branch training")
    nets=nn.ModuleDict({k:LocalUpdate() for k in BRANCHES})
    nets.load_state_dict(saved["state"],strict=True)
    print(TAG+"_REUSED",side,FROZEN_RUN,flush=True)
    return nets.cuda().eval().requires_grad_(False),logs


def run(project,side,out,*,reuse_frozen=False):
    start=time.perf_counter()
    stack,gates=study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    smoke(side,stack,gate)
    bank,train,joined,fit,_=weak.roles(project,side)
    groups=held_groups(project,side)
    batch=48 if side=="wisig" else 24
    if reuse_frozen:
        nets,logs=load_frozen(project,side)
    else:
        cache=branch_cache(project,side,bank,train,stack,batch)
        nets,logs=nn.ModuleDict(),{}
        for key,data in zip(BRANCHES,cache,strict=True):
            nets[key],logs[key]=fit_branch(side,key,data)
        del cache,data
    q.compact.save(out/"local.pt",dict(side=side,steps=STEPS,state=nets.state_dict(),seed=SEED))
    print(TAG+"_FROZEN",side,flush=True)
    reader=q.dual.identity.reader(project,side)
    orders,_=balanced.folds(joined["source_group_rows"][fit])
    train_mask=fitting_mask(orders[1])
    cache=utility_cache(project,side,joined,fit,stack,gate,nets,reader,batch,train_mask)
    models,cut,info=fit_risk(cache,orders[1])
    q.compact.save(out/"risk.pt",dict(side=side,params=models,cut=cut,fit=960,calibration=240,seed=SEED))
    del cache
    print(TAG+"_CALIBRATED",side,info,flush=True)
    control=q.compact.teacher(project,side)
    trained=to_device(models,"cuda")
    results=[]
    for cohort,panels in zip(("1963","1993"),groups,strict=True):
        for j,(h,rows,seed) in enumerate(panels):
            result=evaluate(project,side,h,rows,stack,gate,nets,trained,cut.cuda(),reader,control,batch,j)
            results.append(dict(origin=seed,cohort=cohort,results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{j}.json",results[-1])
    params={name:sum(p.numel() for p in net.parameters()) for name,net in nets.items()}
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(train),gate_fit=960,calibration=240,
        hold=[450]*len(results),methods=METHODS,policies=POLICIES,primary=PRIMARY,panels=results,training=logs,
        parameters=params,risk=info,elapsed_seconds=time.perf_counter()-start,
        reused_branch_run=FROZEN_RUN if reuse_frozen else None,
        claim="Exposed, physically disjoint U cohorts. Same-side clean pseudo-class teachers only after branch freeze."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--reuse-frozen",action="store_true")
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing separate-utility outputs")
    run(args.project,args.side,out,reuse_frozen=args.reuse_frozen)
