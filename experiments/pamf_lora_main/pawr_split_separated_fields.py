"""Independent time derivative, radial envelope, and smooth phase estimates on the same IQ."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_tangent_residual as z

a,old,t,r,u,f,q,weak=z.a,z.old,z.t,z.r,z.u,z.f,z.q,z.weak
rms,window,dot,norm=z.rms,z.window,z.dot,z.norm
SEED=2026122133
TAG="PAWR_SEPARATED_FIELDS"
PARENT=z.PARENT
STEPS=1400
ARMS=("dura","gain","phase")
MODES=("near","remote")
PRIMARY="together"
NAMES=("near","together","d","g","p","dg","dp","gp","reverse_phase","loose","additive",
       "natural_d","natural_g","natural_p","solo_d","solo_g","whole_d","whole_g","near_d","near_g")


def coordinate(ref):
    x=window(ref)
    length=rms(x).clamp_min(1e-7)
    b=x/length[...,None]
    # The first radial moment is the envelope. The next measures relative distortion of strong samples.
    h=b*b.abs()
    h=norm(h-dot(h,b)[...,None]*b)
    v=z.derivative(b)
    v=v-dot(v,b)[...,None]*b-dot(v,1j*b)[...,None]*(1j*b)-dot(v,h)[...,None]*h
    return torch.stack((norm(v),b,h,1j*b),2),length


def relative(x,y):
    coh=u.correlation(x,y)
    neighboring=u.correlation(x[...,1:],y[...,:-1])
    power=(rms(x).clamp_min(1e-7)/rms(y).clamp_min(1e-7)).log()
    return torch.stack((power,coh.real,coh.imag,neighboring.real,neighboring.imag),-1)


def distant_support(ref):
    # Compare disjoint sample parities; a neighbor must be strong and phase-consistent on both.
    x=window(ref)
    n=x.shape[1]
    scores=[]
    for part in (x[...,::2],x[...,1::2]):
        values=norm(part)
        scores.append((values@values.mH)/part.shape[-1])
    strength=(scores[0]*scores[1].conj()).real.clamp(0.,1.)
    pos=torch.arange(n,device=x.device)
    eligible=(pos[:,None]-pos[None,:]).abs()>1
    strength=strength*eligible
    weights=strength.pow(3)
    trust=strength.amax(-1,keepdim=True)
    return weights*trust/weights.sum(-1,keepdim=True).clamp_min(1e-7)


def global_pair(clean,ref):
    scaled=clean*(rms(ref)/rms(clean).clamp_min(1e-7))[:,None]
    return scaled*f.phase(scaled,ref)


def features(states,ref):
    atoms,size=coordinate(ref)
    base=window(ref)
    src=window(states[:,0])
    obs=norm(base)
    dv=z.derivative(obs)
    first=relative(src,base)
    energy=(size/rms(ref).clamp_min(1e-7)[:,None]).clamp_min(1e-7).log()
    adjacent=torch.cat((base[:,:1],base[:,:-1]),1)
    common=torch.cat((first,relative(base,base),relative(base,adjacent),
        relative(src,src),torch.stack((energy,obs.abs().amax(-1),rms(dv),dot(dv,1j*obs)),2)),2)
    support=distant_support(ref)
    inputs=[]
    for b in (0,1,2):
        if b==2:
            # Only the received signal and the current reference are available to the phase path.
            x=common
        else:
            mid,end=[window(states[:,j]) for j in (1+2*b,2+2*b)]
            change=(end-mid)/size[...,None]
            desc=torch.cat((relative(mid,base),relative(end,base),relative(end,mid),
                dot(norm(change)[:,:,None],atoms),rms(change).clamp_min(1e-7).log()[...,None]),2)
            x=torch.cat((common,desc),2)
        inputs.append(x)
    return atoms,size,support,inputs


def training_sample(states,ref,clean):
    atoms,size,support,inputs=features(states,ref)
    delta=window(global_pair(clean,ref)-ref)
    relative_scale=size.clamp_min(.10*rms(ref)[:,None])
    labels=dot(atoms,delta[:,:,None])/relative_scale[...,None]
    weight=(size/rms(ref)[:,None].clamp_min(1e-7)).square().clamp(max=4.)
    return (*inputs,support,labels.clamp(-.25,.25),weight)


@torch.no_grad()
def cache(project,side,bank,rows,stack,frame,batch):
    x=bank["clean"][rows.tolist()]
    if len(x)!=1800:
        raise ValueError("Expected own-side 1800-packet IQ split")
    results=[]
    first=q.prior.prev.source_views(project,side,bank,rows)
    second=f.replicate(project,side,bank,rows)
    for view,(y,v) in enumerate(zip(first,second,strict=True)):
        if view==0:
            torch.testing.assert_close(y,x)
            torch.testing.assert_close(v,x)
        elif torch.equal(y,v):
            raise ValueError("Identical channel draws")
        for draw,signal in enumerate((y,v) if view else (y,)):
            for start in range(0,len(x),batch):
                states=weak.stages(*stack[:2],signal[start:start+batch].cuda())[2]
                ref=z.p_shapes(states,frame)[0][:,:,1]
                clean=x[start:start+batch].cuda()
                parts=[training_sample(states,ref[:,b],clean) for b in range(2)]
                results.append(tuple(torch.stack(k,1).cpu() for k in zip(*parts,strict=True)))
            print(TAG+"_PAIRS",side,view,draw,len(x),flush=True)
    combined=t.n.j.pack(results)
    if not all(w.shape[:2]==(9000,2) and bool(w.isfinite().all()) for w in combined):
        raise ValueError("Invalid field regression targets")
    return combined


class Field(nn.Module):
    def __init__(self,width,arm,remote):
        super().__init__()
        self.arm,self.remote=arm,remote
        self.register_buffer("center",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.embed=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.LayerNorm(48))
        self.time=nn.Sequential(nn.Conv1d(48,48,3,padding=1),nn.SiLU(),nn.Conv1d(48,48,3,padding=2,dilation=2))
        if remote:
            self.transfer=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,48))
        self.head=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2 if arm==1 else 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,support):
        h=self.embed(((x-self.center)/self.scale).clamp(-5.,5.))
        v=h+self.time(h.transpose(1,2)).transpose(1,2)
        if self.remote:
            remote=support@v
            v=v+self.transfer(torch.cat((remote,remote-v*support.sum(2,keepdim=True)),2))
        result=.12*torch.tanh(self.head(v))
        if self.arm==2:
            # Smooth on the window grid and remove constant phase.
            result=F.avg_pool1d(F.pad(result.transpose(1,2),(1,1),mode="replicate"),3,1).transpose(1,2)
            result=result-result.mean(1,keepdim=True)
        return result


def fit(cache,side,arm,mode,device="cuda"):
    torch.manual_seed(SEED+arm)
    x,support,labels,weight=[v.to(device) for v in (cache[arm],*cache[-3:])]
    y=labels[...,(slice(0,1),slice(1,3),slice(3,4))[arm]]
    model=Field(x.shape[-1],arm,mode=="remote").to(device)
    model.center.copy_(x.mean((0,1,2)))
    model.scale.copy_(x.std((0,1,2)).clamp_min(.005))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED+arm)
    history=[]
    for step in range(1,STEPS+1):
        # Always include matched anchor roles and the two independent draws of the same channel type.
        base=torch.randint(1800,(64,),generator=gen)
        env=torch.randint(2,(64,),generator=gen)
        start=base+1800+3600*env
        idx=torch.cat((start,start+1800,base[:16])).to(device)
        get=lambda v:v[idx].flatten(0,1)
        predicted=model(get(x),get(support))
        target=get(y)
        w=get(weight)
        err=predicted-target
        main=F.smooth_l1_loss(predicted,target,reduction="none",beta=.02)
        repeat=(err[:128]-err[128:256]).square().mean()
        loss=(main.mean(-1)*w).sum()/w.sum().clamp_min(1.)+repeat+.25*predicted[256:].square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1,STEPS//2,STEPS):
            history.append([step,float(loss.detach())])
            print(TAG+"_FIT",side,arm,mode,*history[-1],flush=True)
    return model.eval().requires_grad_(False),history


def infer(states,start,heads):
    atoms,size,support,inputs=features(states,start)
    motions=[]
    for mode in MODES:
        v=[model(x,support) for model,x in zip(heads[mode],inputs,strict=True)]
        v[1]=torch.cat((v[1][:,:,:1]-v[1][:,:,:1].mean(1,keepdim=True),v[1][:,:,1:]),2)
        columns=atoms*torch.cat(v,2)[...,None]*size[:,:,None,None]
        motions.append(torch.stack((columns[:,:,0],columns[:,:,1]+columns[:,:,2],columns[:,:,3]),1))
    return torch.stack(motions,1),support.sum(-1).mean(1)


def combine(axis,fields,strength):
    # Smoothly cap the vector sum without reversing the base field at near cancellation.
    total=fields.sum(1)
    level=axis.abs().square().mean(-1).sqrt()
    limit=strength*level
    factor=limit/(rms(total).square()+limit.square()).sqrt().clamp_min(1e-8)
    increments=fields*factor[:,None,:,None]
    scale=level/rms(axis+increments.sum(1)).clamp_min(1e-8)
    base=axis*scale[...,None]
    parts=increments*scale[:,None,:,None]
    out=base+parts.sum(1)
    if (rms(out)-rms(axis)).abs().amax()>6e-6:
        raise ValueError("Altered per-window budget")
    return out,parts,base,axis+increments.sum(1)


def joined(ref,axis,fields):
    near,current=fields.unbind(1)
    y,parts,base,add=combine(axis,current,.65)
    natural=y[:,None]-parts
    scaled=natural*(rms(axis)[:,None]/rms(natural).clamp_min(1e-8))[...,None]
    if (rms(scaled)-rms(axis)[:,None]).abs().amax()>6e-6:
        raise ValueError("Missing direction for window withdrawal")
    reverse=current.clone()
    reverse[:,2]*=-1.
    items=(combine(axis,near,.65)[0],y,*(combine(axis,current[:,b:b+1],.65)[0] for b in range(3)),
           scaled[:,2],scaled[:,1],scaled[:,0],combine(axis,reverse,.65)[0],combine(axis,current,.95)[0],
           add,*natural.unbind(1))
    return ref[:,None]+torch.stack(items,1).flatten(-2),rms(parts.flatten(-2))/rms(ref)[:,None].clamp_min(1e-7)


@torch.no_grad()
def predict(data,idx,heads):
    pair=data["pair"]
    starts=data["menu"][:,:,2]
    info=[]
    strengths=[]
    reduced=[]
    for b in (0,1):
        fields,trust=infer(data["t"],starts[:,b],heads)
        ref=pair[:,b]
        axis=window(starts[:,b]-ref)
        options=[fields[:,1,b:b+1],fields[:,1,[b,2]],fields[:,0,b:b+1]]
        reduced.append(torch.stack([ref+combine(axis,part,.65)[0].flatten(1) for part in options],1))
        info.append(fields)
        strengths.append(trust)
    full=u.at(torch.stack(info,1),idx)
    support=u.at(torch.stack(strengths,1),idx)
    ref=u.at(pair,idx)
    effect,portions=joined(ref,window(u.at(starts,idx)-ref),full)
    table=torch.cat((effect,torch.stack(reduced,2).flatten(1,2)),1)
    if not bool(table.isfinite().all()) or table.shape[1]!=len(NAMES):
        raise ValueError("Invalid physical field candidate table")
    return table,portions,support


def geometry(clean,ref,start,output):
    target=global_pair(clean,ref)
    base=rms(ref).clamp_min(1e-7)
    x=(target-start)/base[:,None]
    prior=rms(x).square()
    step=(output-start[:,None])/base[:,None,None]
    delta=2*dot(x[:,None],step)-rms(step).square()
    return torch.stack((delta,rms(step),prior[:,None].expand_as(delta)),2)


def report(panes,side):
    scores,choices,idx,eligible,use,amount,support,geo=(torch.stack(v) for v in zip(*panes,strict=True))
    d,g,pawr,guard,previous,root_d,root_g=scores.unbind(2)
    native=d if side=="wisig" else g
    waves=dict(zip(NAMES,choices.unbind(2),strict=True))
    main=waves[PRIMARY]
    cmp=a.compare
    def row(v):
        return dict(count=int(v.sum()),native=cmp(v,native),pawr=cmp(v,pawr),
                    guard=cmp(v,guard),previous=cmp(v,previous))
    effects={}
    for label,origin,other,suffix in (("dura",root_d,root_g,"d"),("gain",root_g,root_d,"g")):
        values={}
        for model,col in (("near","near_"),("remote","solo_"),("with_phase","whole_")):
            z1=waves[col+suffix]
            values[model]=dict(**row(z1),change=cmp(z1,origin),unique=int((z1&~origin&~other).sum()),
                               lost=int((~z1&origin&~other).sum()))
        effects[label]=dict(original=int(origin.sum()),versions=values)
    geometry={}
    for k,field in zip(NAMES[:11],geo.unbind(2),strict=True):
        delta,move,prior=field.unbind(2)
        better=(delta>0)&use
        geometry[k]=dict(residual_gain=float(delta[use].double().sum()),count=int(use.sum()),
            prior_energy=float(prior[use].double().sum()),move=float(move[use].double().sum()),
            improved=int(better.sum()),saved_when_improved=int((waves[k]&~guard&better).sum()),
            harmed_when_improved=int((~waves[k]&guard&better).sum()))
    removal=[waves[k] for k in ("gp","dp","dg")]
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
                guard=int(guard.sum()),previous=int(previous.sum()),low=int((~eligible).sum()),
                usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),
                active=((amount>1e-7)&use[:,:,None]).sum((0,1)).tolist(),
                energy=amount[use].double().sum(0).tolist(),support=float(support[use].double().sum()),
                standalone=effects,geometry=geometry,variants={k:row(v) for k,v in waves.items()},
                natural=[cmp(main,waves["natural_"+k]) for k in ("d","g","p")],
                matched=[cmp(main,v) for v in removal],
                whole=[cmp(main,waves[k]) for k in ("whole_g","whole_d","dg")],
                supplemental=[cmp(main,torch.where(idx!=b,removal[b],main)) for b in (0,1)],
                exclusive=int((main&~guard&~removal[0]&~removal[1]&~removal[2]).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads):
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
            waves,amount,support=predict(data,idx,heads)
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
            measured=geometry(clean[i:i+len(y)].cuda(),ref,before[:,0],waves[:,:11])
            if not bool(measured.isfinite().all()):
                raise ValueError("Invalid geometry")
            target=reference[i:i+len(y),None]
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:4]),1)==target,result[:,4:]==target,
                idx,enabled,use,amount,support,measured)))
        panels.append(t.n.j.pack(chunks))
        print(TAG+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*a.REPEATS:
        raise ValueError("Incomplete simulation schedule")
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(a.REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {name:report(parts,side) for name,parts in cuts.items()}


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
        st=weak.stages(*stack[:2],y)[2]
        shapes,_=z.p_shapes(st,frame)
        test=training_sample(st,shapes[:,0,1],y)
        if not all(bool(v.isfinite().all()) for v in test):
            raise ValueError("Invalid no-query stage measurements")
        print(TAG+"_NO_QUERY_PASS",side,flush=True)
    bank,rows,_,_,_=weak.roles(project,side)
    batch=48 if side=="wisig" else 24
    samples=cache(project,side,bank,rows,stack,frame,batch)
    print(TAG+"_CACHE",side,[i.shape for i in samples],flush=True)
    heads,history={},{}
    for mode in MODES:
        heads[mode],history[mode]=[],[]
        for branch in range(3):
            head,loss=fit(samples,side,branch,mode)
            heads[mode].append(head)
            history[mode].append(loss)
    params={key:[sum(v.numel() for v in each.parameters()) for each in net] for key,net in heads.items()}
    states={mode:[s.state_dict() for s in nets] for mode,nets in heads.items()}
    q.compact.save(out/"fields.pt",dict(parent=PARENT,seed=SEED,side=side,steps=STEPS,train=len(rows),
                                          models=states,width=[net.center.numel() for net in heads['remote']]))
    del samples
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
        train_seconds=frozen,elapsed_seconds=time.perf_counter()-started,
        claim="Exposed 2103 U panel. Independent conditional IQ waveform fits, no teacher in new optimization."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing tangent response outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
