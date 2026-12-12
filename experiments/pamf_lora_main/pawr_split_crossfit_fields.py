"""Cross-fitted time/phase and bandwise amplitude recovery in two interchangeable coordinates."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_separated_fields as s

z,old,a,t,u,r,f,q,weak=s.z,s.old,s.a,s.t,s.u,s.r,s.f,s.q,s.weak
window,rms,dot,norm=s.window,s.rms,s.dot,s.norm
TAG="PAWR_CROSSFIT_FIELDS"
PARENT=z.PARENT
SEED=2026122173
STEPS=1700
PRIMARY="cross"
NAMES=("cross","base_only","independent","no_shrink","half","wide","direct","direct_wide",
       "no_phase","no_bands","reverse_d","reverse_g","only_d","only_g","natural_d","natural_g",
       "recompute_d","recompute_g","endpoint_d","endpoint_g","direct_d","direct_g")


def bands(x):
    # Smooth partition of the discrete Fourier circle. All bins, including DC, enter once.
    pos=torch.arange(x.shape[-1],device=x.device)*4./x.shape[-1]
    gap=(pos[None]-torch.arange(4,device=x.device)[:,None]+2.).remainder(4.)-2.
    return .5+.5*torch.cos(torch.pi*gap.abs().clamp_max(1.))


def descriptors(src,ref,step,mask):
    # Spectral agreement across the two interleaved frequency subsets and two physical stages.
    estimate=torch.fft.fft(torch.stack((ref,src,step),2),norm="ortho")
    power=estimate.abs().square()
    def measure(parity):
        p=power[...,parity::2]@mask[:,parity::2].T
        ratio=.5*(p[...,:1,:]+.02).log()-.5*(p[...,1:2,:]+.02).log()
        signal=(estimate[:,:,2]*estimate[:,:,0].conj()).real
        direction=(signal[...,parity::2]@mask[:,parity::2].T)/(p[:,:,0]+.02)
        return ratio.squeeze(2),direction
    e,ed=measure(0)
    o,od=measure(1)
    logp=(power[:,:,0]@mask.T+.02).log()
    return torch.cat(((o+e)*.5,(o-e).abs(),(ed+od)*.5,(ed-od).abs(),logp),-1)


def coordinates(states,reference):
    base=window(reference)
    size=rms(base).clamp_min(.1*rms(reference)[:,None]).clamp_min(1e-7)
    x=base/size[...,None]
    src=window(states[:,0])/size[...,None]
    dx=z.derivative(x)
    masks=bands(x)
    hz=torch.fft.fft(x,norm="ortho")
    spectrum=torch.fft.ifft(hz[:,:,None]*masks,norm="ortho")
    amp=x*x.abs()
    amp=amp-dot(amp,x)[...,None]*x
    common=torch.cat((s.relative(src,x),s.relative(x,x),s.relative(src,src),torch.stack((
        dot(dx,1j*x),rms(dx),x.abs().amax(-1),size.log()-rms(reference)[:,None].clamp_min(1e-7).log()),2)),2)
    atoms,inputs=[],[]
    for arm in (0,1):
        mid,end=[window(states[:,i])/size[...,None] for i in (1+2*arm,2+2*arm)]
        rotation=f.phase(end,x)
        step=(end-mid)*rotation
        diff=end*rotation-x
        if arm==0:
            # Keep timing and phase correlated. Their damped joint solve is part of the update.
            raw=torch.stack((dx,1j*x,z.derivative(dx),step,z.derivative(step),diff),2)
            extra=torch.cat((s.relative(dx,step),s.relative(dx,src-x)),2)
        else:
            radial=z.radial(step,x)
            raw=torch.cat((spectrum,torch.stack((amp,radial),2)),2)
            extra=descriptors(src,x,step,masks)
        b=raw/torch.sqrt(.000025+rms(raw).square())[...,None]
        gram=(b@b.mH).real/b.shape[-1]
        i,j=torch.triu_indices(6,6,device=b.device)
        aux=torch.cat((s.relative(mid,x),s.relative(end,x),s.relative(end,mid),
            rms(raw).clamp_min(1e-7).log(),dot(b,(src-x)[:,:,None]),dot(b,step[:,:,None]),
            gram[:,:,i,j],extra),2)
        atoms.append(b)
        inputs.append(torch.cat((common,aux),2))
    return torch.stack(atoms,2),size,inputs


def normal_equations(atoms):
    gram=(atoms@atoms.mH).real/atoms.shape[-1]
    # For each arm, cross @ peer_coeff maps the other arm's field to this arm's observations.
    cross=(atoms@atoms.flip(2).mH).real/atoms.shape[-1]
    regularized=gram+.12*torch.eye(6,device=gram.device)
    return torch.linalg.inv(regularized),cross


def sample(states,ref,clean):
    atoms,size,inputs=coordinates(states,ref)
    inv,cross=normal_equations(atoms)
    target=window(s.global_pair(clean,ref)-ref)/size[...,None]
    proj=dot(atoms,target[:,:,None,None])
    weight=(size/rms(ref)[:,None].clamp_min(1e-7)).square().clamp_max(4.)
    return (*inputs,inv,cross,proj,weight)


@torch.no_grad()
def cache(project,side,bank,rows,stack,batch,*,features=sample,tag=TAG):
    clean=bank["clean"][rows.tolist()]
    if len(clean)!=1800:
        raise ValueError("Expected 1800 distinct same-domain waveform records")
    first=q.prior.prev.source_views(project,side,bank,rows)
    second=f.replicate(project,side,bank,rows)
    batches=[]
    for view,(y,v) in enumerate(zip(first,second,strict=True)):
        if view==0:
            torch.testing.assert_close(y,clean)
            torch.testing.assert_close(v,clean)
        elif torch.equal(y,v):
            raise ValueError("Two independent training draws required")
        for draw,signal in enumerate((y,v) if view else (y,)):
            for i in range(0,len(clean),batch):
                states=weak.stages(*stack[:2],signal[i:i+batch].cuda())[2]
                target=clean[i:i+batch].cuda()
                parts=[features(states,states[:,j],target) for j in (2,4)]
                batches.append(tuple(torch.stack(k,1).cpu() for k in zip(*parts,strict=True)))
            print(tag+"_PAIRS",side,view,draw,len(clean),flush=True)
    values=t.n.j.pack(batches)
    if not all(v.shape[:2]==(9000,2) and bool(v.isfinite().all()) for v in values):
        raise ValueError("Invalid same-domain cross-fit samples")
    return values


class Estimator(nn.Module):
    def __init__(self,width,outputs=6):
        super().__init__()
        self.register_buffer("center",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.input=nn.Sequential(nn.Linear(width,64),nn.LayerNorm(64),nn.SiLU())
        self.blocks=nn.ModuleList(nn.Sequential(nn.Conv1d(64,64,3,padding=d,dilation=d,groups=8),
            nn.SiLU(),nn.Conv1d(64,64,1)) for d in (1,2,4))
        self.predict=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2*outputs))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self,x):
        h=self.input(((x-self.center)/self.scale).clamp(-6.,6.)).transpose(1,2)
        for block in self.blocks:
            h=h+block(h)
        mu,log=self.predict(h.transpose(1,2)).chunk(2,-1)
        return .32*torch.tanh(mu),.006+.06*F.softplus(log.clamp(-5.,5.))


def fold_indices(n):
    if n%2 or n<2:
        raise ValueError("Expected even nonempty physical split")
    order=torch.randperm(n,generator=torch.Generator().manual_seed(SEED))
    return order[:n//2],order[n//2:]


def train_one(x,target,weight,ids,seed,steps,*,tag=TAG):
    torch.manual_seed(seed)
    n=x.shape[0]//5
    if x.shape[0]!=n*5 or len(ids.unique())!=len(ids) or ids.min()<0 or ids.max()>=n:
        raise ValueError("Invalid paired waveform roles")
    model=Estimator(x.shape[-1],target.shape[-1]).to(x.device)
    # Only these physical IDs supply statistics, for both reference roles and all five views.
    members=(ids[None,:]+n*torch.arange(5)[:,None]).reshape(-1).to(x.device)
    sd,mu=torch.std_mean(x[members],dim=(0,1,2))
    model.center.copy_(mu)
    model.scale.copy_(sd.clamp_min(.004))
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.012)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=2e-5)
    gen=torch.Generator().manual_seed(seed)
    history=[]
    for step in range(1,steps+1):
        base=ids[torch.randint(len(ids),(48,),generator=gen)]
        i=base+n+2*n*torch.randint(2,(48,),generator=gen)
        index=torch.cat((i,i+n,base[:12])).to(x.device)
        get=lambda v:v[index].flatten(0,1)
        mean,scale=model(get(x))
        err=mean-get(target).clamp(-.32,.32)
        # Robust scale likelihood plus absolute, clean, and paired worst-draw penalties.
        robust=F.smooth_l1_loss(err/scale,torch.zeros_like(err),beta=1.,reduction="none")
        cost=(robust+torch.log(scale/.006)+6*err.abs()).mean(-1)
        w=get(weight)
        per=(cost*w).sum(-1)/w.sum(-1).clamp_min(.1)
        risk=torch.maximum(per[:96],per[96:192]).mean()
        loss=per.mean()+.25*risk+6*mean[192:].abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (1,steps//2,steps):
            history.append([step,float(loss.detach())])
            print(tag+"_FIT",seed,*history[-1],flush=True)
    return model.eval().requires_grad_(False),history


def coefficients(inv,out,shrink=True):
    mean,scale=out
    if shrink:
        mean=mean/(1+(scale/.08).square())
    return (inv@mean[...,None]).squeeze(-1)


def peer_response(cross,other):
    return (cross@other[...,None]).squeeze(-1)


def fit(batch,device="cuda",steps=STEPS):
    *inputs,inv,cross,proj,weight=[v.to(device) for v in batch]
    n=proj.shape[0]//5
    folds=fold_indices(n)
    heads=[]
    history={}
    oof=torch.empty_like(proj)
    for b in (0,1):
        arm=[]
        for k,ids in enumerate(folds):
            seed=SEED+10*b+k
            model,log=train_one(inputs[b],proj[...,b,:],weight,ids,seed,steps)
            history[f"arm{b}_fold{k}"]=log
            arm.append(model)
            unseen=folds[1-k]
            parts=(unseen[None]+n*torch.arange(5)[:,None]).reshape(-1).to(device)
            for sel in parts.split(96):
                values=model(inputs[b][sel].flatten(0,1))
                coef=coefficients(inv[sel,:,:,b].flatten(0,1),values)
                oof[sel,:,:,b]=coef.unflatten(0,(-1,2))
        heads.append(arm)
    if not torch.isfinite(oof).all():
        raise ValueError("Nonfinite out-of-fold coefficients")
    dropped=peer_response(cross,oof.flip(-2))
    for b in (0,1):
        peer=dropped[...,b,:]
        unseen_features=torch.cat((inputs[b],peer),-1)
        model,log=train_one(unseen_features,proj[...,b,:]-peer,weight,torch.arange(n),SEED+20+b,steps)
        history[f"arm{b}_conditional"]=log
        heads[b].append(model)
    return heads,history


def predict_fields(states,ref,heads):
    atoms,size,inputs=coordinates(states,ref)
    inv,cross=normal_equations(atoms)
    fit0=[]
    for b in (0,1):
        predictions=[net(inputs[b]) for net in heads[b][:2]]
        fit0.append(tuple(.5*(v+w) for v,w in zip(*predictions,strict=True)))
    independent=torch.stack([coefficients(inv[:,:,b],out) for b,out in enumerate(fit0)],2)
    peer=peer_response(cross,independent.flip(2))
    fit1=[heads[b][2](torch.cat((inputs[b],peer[:,:,b]),-1)) for b in (0,1)]
    def both(shrink):
        return torch.stack([.5*(coefficients(inv[:,:,b],fit0[b],shrink)+
                               coefficients(inv[:,:,b],fit1[b],shrink)) for b in (0,1)],2)
    mixed=both(True)
    time_only=mixed.clone()
    time_only[:,:,0,1]=0.
    no_bands=mixed.clone()
    no_bands[:,:,1,:4]=0.
    def synth(coeff):
        return ((atoms*coeff[...,None]).sum(3)*size[:,:,None,None]).transpose(1,2)
    return torch.stack([synth(c) for c in (mixed,independent,both(False),time_only,no_bands)],1)

def preserve(field,axis):
    scale=axis.abs().square().mean(-1).sqrt()
    mag=field.abs().square().mean(-1).sqrt()
    aligned=field*(scale/mag.clamp_min(1e-8))[...,None]
    return torch.where((mag<1e-8)[...,None],axis,aligned)


def correction(axis,fields,strength=.8):
    total=fields.sum(1)
    budget=axis.abs().square().mean(-1).sqrt()
    limit=budget*strength
    damp=limit/(limit.square()+rms(total).square()).sqrt().clamp_min(1e-8)
    offer=fields*damp[:,None,:,None]
    scale=budget/rms(axis+offer.sum(1)).clamp_min(1e-8)
    return (axis+offer.sum(1))*scale[...,None],offer*scale[:,None,:,None]


def alternatives(axis,fields):
    joint,independent,plain,no_phase,no_bands=fields.unbind(1)
    step,parts=correction(axis,joint)
    d,g=joint.unbind(1)
    nat_d,nat_g=(step[:,None]-parts.flip(1)).unbind(1)
    direct=preserve(d+g,axis)
    options=[step,axis,correction(axis,independent)[0],correction(axis,plain)[0],
             correction(axis,joint,.4)[0],step*2,direct,direct*2,
             correction(axis,no_phase)[0],correction(axis,no_bands)[0],
             correction(axis,torch.stack((-d,g),1))[0],correction(axis,torch.stack((d,-g),1))[0],
             preserve(nat_d,axis),preserve(nat_g,axis),nat_d,nat_g,
             correction(axis,independent[:,:1])[0],correction(axis,independent[:,1:])[0]]
    if (rms(torch.stack([options[i] for i in (0,2,3,4,6,8,9,10,11,12,13,16,17)],1))
        -rms(axis)[:,None]).abs().amax()>6e-6:
        raise ValueError("Unequal matched correction")
    return options,parts


@torch.no_grad()
def predict(data,idx,heads):
    pair,starts=data["pair"],data["menu"][:,:,2]
    banks,ends=[],[]
    for b in (0,1):
        y=pair[:,b]
        fields=predict_fields(data["t"],y,heads)
        banks.append(fields)
        single=correction(window(starts[:,b]-y),fields[:,1,b:b+1])[0]
        ends.append(y+single.flatten(1))
    ref=u.at(pair,idx)
    axis=window(u.at(starts,idx)-ref)
    chosen=u.at(torch.stack(banks,1),idx)
    options,parts=alternatives(axis,chosen)
    raw=ref[:,None]+torch.stack(options,1).flatten(-2)
    direct=torch.stack([ref+preserve(arm,axis).flatten(1) for arm in chosen[:,1].unbind(1)],1)
    table=torch.cat((raw,torch.stack(ends,1),direct),1)
    if table.shape[1]!=len(NAMES) or not bool(table.isfinite().all()):
        raise ValueError("Invalid paired field table")
    return table,rms(parts.flatten(-2))/rms(ref)[:,None].clamp_min(1e-7)


def summary(panes,side):
    base,choices,idx,eligible,use,amount,geo=(torch.stack(v) for v in zip(*panes,strict=True))
    d,g,pawr,guard,previous,root_d,root_g=base.unbind(2)
    native=d if side=="wisig" else g
    waves=dict(zip(NAMES,choices.unbind(2),strict=True))
    if not torch.equal(waves["base_only"],guard):
        raise ValueError("Reference-only control diverged")
    cmp=a.compare
    def row(v):
        return dict(count=int(v.sum()),native=cmp(v,native),pawr=cmp(v,pawr),
                    guard=cmp(v,guard),previous=cmp(v,previous))
    main=waves[PRIMARY]
    def remove(prefix):
        return [cmp(main,waves[prefix+k]) for k in ("g","d")]
    geometry={}
    for k,field in zip(NAMES[:10],geo.unbind(2),strict=True):
        delta,move,prior=field.unbind(2)
        better=(delta>0)&use
        geometry[k]=dict(reduction=float(delta[use].double().sum()),total=int(use.sum()),
            prior=float(prior[use].double().sum()),move=float(move[use].double().sum()),
            improved=int(better.sum()),saved=int((waves[k]&~guard&better).sum()),
            harmed=int((~waves[k]&guard&better).sum()))
    solos=[waves["endpoint_d"],waves["endpoint_g"]]
    recoverable=choices.any(-1)
    both=torch.stack((waves["recompute_d"],waves["recompute_g"],guard),2).any(-1)
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
        guard=int(guard.sum()),previous=int(previous.sum()),low=int((~eligible).sum()),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),
        active=((amount>1e-7)&use[:,:,None]).sum((0,1)).tolist(),energy=amount[use].double().sum(0).tolist(),
        geometry=geometry,variants={k:row(v) for k,v in waves.items()},
        natural=remove("natural_"),matched=remove("only_"),whole=remove("endpoint_"),
        recompute=remove("recompute_"),standalone=[cmp(solos[0],root_d),cmp(solos[1],root_g)],
        direct=[cmp(waves["direct"],waves["direct_"+k]) for k in ("g","d")],
        supplemental=[cmp(main,torch.where(idx!=b,waves["only_"+suffix],main))
                      for b,suffix in enumerate(("g","d"))],
        exclusive=int((main&~both).sum()),joint_loss=int((~main&both).sum()),
        oracle=int(recoverable.sum()),new=int((recoverable&~native&~pawr).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads,
             *,predict_fn=predict,reduce_fn=summary,tag=TAG):
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panels=[]
    for view,signals in enumerate(a.draw_views(project,side,bank,rows,index)):
        if view==0:
            clean=signals
            reference=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
        chunks=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            data=r.grid(y,stack,gate,parent,frame)
            idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
            _,before,use,_,_=old.waveform(data,idx,frame,weights)
            waves,amount=predict_fn(data,idx,heads)
            # Keep the exact precomputed first-step IQ to avoid endpoint subtraction roundoff.
            torch.testing.assert_close(waves[:,1],before[:,0],atol=2e-6,rtol=2e-6)
            waves[:,1]=before[:,0]
            base=q.compact.forward(*control,y)
            static=q.study.classified(reader,torch.cat((data["raw"],base[:,None]),1),batch,classes).argmax(2)
            enabled=data["eligible"]
            table=torch.cat((before[:,[0,2,6,7]],waves),1)
            result=torch.empty(table.shape[:2],dtype=static.dtype,device=y.device)
            if bool((~enabled).any()):
                result[~enabled]=reader(y[~enabled]).argmax(1)[:,None]
            if bool(enabled.any()):
                result[enabled]=q.study.classified(reader,table[enabled],batch,classes).argmax(2)
            ref=u.at(data["pair"],idx)
            measured=s.geometry(clean[i:i+len(y)].cuda(),ref,before[:,0],waves[:,:10])
            if not bool(measured.isfinite().all()):
                raise ValueError("Invalid geometry")
            target=reference[i:i+len(y),None]
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:4]),1)==target,result[:,4:]==target,
                idx,enabled,use,amount,measured)))
        panels.append(t.n.j.pack(chunks))
        print(tag+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*a.REPEATS:
        raise ValueError("Incomplete simulation schedule")
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(a.REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {name:reduce_fn(parts,side) for name,parts in cuts.items()}


def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    with torch.no_grad():
        u.smoke(side,stack,gate)
        frame=old.p.s.parent_models(project,side)
        weights=t.locked(project,side)
        risk=z.frozen_risk(project,side)
        y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        states=weak.stages(*stack[:2],y)[2]
        test=sample(states,states[:,2],y)
        if not all(bool(v.isfinite().all()) for v in test):
            raise ValueError("Invalid no-query moment estimates")
        print(TAG+"_NO_QUERY_PASS",side,flush=True)
    bank,rows,_,_,_=weak.roles(project,side)
    batch=48 if side=="wisig" else 24
    values=cache(project,side,bank,rows,stack,batch)
    heads,history=fit(values)
    widths=[[m.center.numel() for m in branch] for branch in heads]
    params=[[sum(v.numel() for v in m.parameters()) for m in branch] for branch in heads]
    q.compact.save(out/"fields.pt",dict(side=side,parent=PARENT,seed=SEED,train=len(rows),steps=STEPS,
        models=[[m.state_dict() for m in branch] for branch in heads],widths=widths))
    del values
    frozen=time.perf_counter()-started
    print(TAG+"_FROZEN",side,params,frozen,flush=True)
    groups=a.panels(project,side)
    parent=f.load_parent(project,side)
    models=old.p.comparator(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=1800,steps=STEPS,seed=SEED,
        history=history,params=params,primary=PRIMARY,hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,
        train_seconds=frozen,elapsed_seconds=time.perf_counter()-started,peak_bytes=torch.cuda.max_memory_allocated(),
        claim="Exposed 2103 U replay. Cross-fit regressors on same-domain waveform pairs. Pseudo-class after freeze."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing cross-fit outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
