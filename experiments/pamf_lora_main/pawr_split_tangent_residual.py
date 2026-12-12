"""Conditional waveform fits in the subspace orthogonal to the deployed IQ update."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_repeated_risk as old

a,t,r,u,f,q,weak=old.a,old.t,old.r,old.u,old.f,old.q,old.weak
rms,window=t.rms,u.window
SEED=2026122123
TAG="PAWR_TANGENT_RESIDUAL"
PARENT="20261212-phase1-pawr-repeated-risk-lora-wisig-s2026122113-r01"
COMMIT="37ffb3832cc016e845d33bc06678a91a13e94ee4"
STEPS=1600
BASIS=8
MODES=("local","context")
PRIMARY="context"
ACTIONS=("local","context","wider","reverse","radial","full","only_self","only_other",
         "natural_d","natural_g","equal_d","equal_g","solo_d","solo_g","local_d","local_g")
# All angular fields have identical window RMS except the named natural withdrawals and full-dose arm.


def frozen_risk(project,side):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Wrong reference learner code")
    ck=torch.load(root/side/"risk.pt",map_location="cpu",weights_only=True)
    if (ck["side"],ck["seed"],ck["parent"])!=(side,old.SEED,old.FIT_PARENT):
        raise ValueError("Mismatched same-side posterior")
    return f.move_gate(ck["models"],"cuda")


def dot(x,y):
    return (x*y.conj()).real.mean(-1)


def norm(x):
    return x/rms(x).clamp_min(1e-7)[...,None]


def radial(x,z):
    return z*((x*z.conj()).real/(z.abs().square()+.04*rms(z).square()[...,None]).clamp_min(1e-8))


def derivative(z):
    return torch.cat((z[...,:1]*0.,.5*(z[...,2:]-z[...,:-2]),z[...,:1]*0.),-1)


def coefficients(states,z,change,innovation,branch):
    """Stage-specific atoms, their tangent Gram and IQ-only local evidence."""
    scale=rms(z).clamp_min(1e-7)[:,None,None]
    ref=window(z)/scale
    raw=window(change)/scale
    axis=norm(raw)
    i=1+2*branch
    def align(x):
        y=window(x)/scale
        return y*f.phase(y,ref)
    signal,mid,end=[align(states[:,j]) for j in (0,i,i+1)]
    step=end-mid
    gap=end-signal
    diff=end-ref
    donor=window(innovation)/scale
    if branch==0:
        extra=(derivative(step),derivative(gap),1j*derivative(ref))
    else:
        hz,hs,hg=[torch.fft.fft(w,norm="ortho") for w in (ref,step,gap)]
        extra=tuple(torch.fft.ifft(w,norm="ortho") for w in
                    (radial(hs,hz),radial(hg,hz),hs-radial(hs,hz)))
    fields=torch.stack((donor,diff,step,gap,radial(step,ref),*extra),2)
    directions=norm(fields)
    along=dot(directions,axis[:,:,None])
    tangent=directions-along[...,None]*axis[:,:,None]
    # Shrink nearly collinear residuals, without magnifying numerical noise.
    tangent=tangent/torch.sqrt(.015+rms(tangent).square())[...,None]
    gram=(tangent@tangent.mH).real/tangent.shape[-1]
    i,j=torch.triu_indices(BASIS,BASIS,device=states.device)
    similarity=u.correlation(ref,axis)
    levels=torch.stack((rms(ref),rms(raw),rms(step),rms(gap),rms(diff),rms(signal)),2)
    features=torch.cat((levels.clamp_min(1e-7).log(),gram[:,:,i,j],along,
                        rms(fields).clamp_min(1e-7).log(),dot(tangent,ref[:,:,None]),
                        dot(tangent,1j*ref[:,:,None]),similarity.real[...,None],similarity.imag[...,None]),2)
    return features,tangent,gram


def observations(states,z,change,innovation,b,clean):
    feat,atoms,gram=coefficients(states,z,change,innovation,b)
    aligned=window(clean)*weak.local_reference(clean,z)
    move=window(change)
    e=aligned-window(z)-move
    # Unit post-step error keeps rare deep fades from setting all direction labels.
    scale=(rms(e).square()+(.01*rms(z)[:,None]).square()).sqrt().clamp_min(1e-8)
    target=dot(atoms,e[:,:,None])/scale[...,None]
    base=dot(norm(move),aligned-window(z))/scale
    weight=(rms(move)>1e-7).float()
    return torch.cat((feat,gram.flatten(2),target,base[...,None],weight[...,None]),-1)


@torch.no_grad()
def cache(project,side,bank,rows,stack,frame,weights,batch):
    x=bank["clean"][rows.tolist()]
    if len(x)!=1800:
        raise ValueError("Unexpected waveform fitting sample count")
    parts=[]
    first=q.prior.prev.source_views(project,side,bank,rows)
    second=f.replicate(project,side,bank,rows)
    for view,(y,z) in enumerate(zip(first,second,strict=True)):
        if view==0:
            torch.testing.assert_close(y,x)
            torch.testing.assert_close(z,x)
        elif torch.equal(y,z):
            raise ValueError("Identical repeated draws")
        for draw,data in enumerate((y,z) if view else (y,)):
            for start in range(0,len(x),batch):
                clean=x[start:start+batch].cuda()
                states=weak.stages(*stack[:2],data[start:start+batch].cuda())[2]
                shapes,_=p_shapes(states,frame)
                records=[]
                for role in range(2):
                    ref=states[:,2+2*role]
                    delta=shapes[:,role,1]-ref
                    forecasts=t.n.proposals(states,ref,frame[0][0],weights)
                    additions=forecasts[:,1:3]-forecasts[:,:1]
                    values=[observations(states,ref,delta,additions[:,b],b,clean) for b in range(2)]
                    records.append(torch.stack(values,1))
                parts.append(torch.stack(records,1).cpu())
            print(TAG+"_PAIRS",side,view,draw,len(x),flush=True)
    result=torch.cat(parts,0)
    if result.shape[:3]!=(9000,2,2) or not torch.isfinite(result).all():
        raise ValueError("Invalid paired waveform statistics")
    return result


def p_shapes(states,frame):
    if old.p.s.ARMS[1]!="complex_3_plus":
        raise ValueError("Changed deployed update")
    return old.p.s.shapes(f.menu_for(states,frame[0]))


class Update(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.register_buffer("center",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.embed=nn.Sequential(nn.Linear(width,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,48),nn.SiLU())
        self.context=mode=="context"
        if self.context:
            self.temporal=nn.Conv1d(48,48,3,padding=1,groups=48)
            self.pair=nn.MultiheadAttention(48,4,batch_first=True)
            self.combine=nn.LayerNorm(48)
        self.read=nn.Sequential(nn.Linear(48,40),nn.SiLU(),nn.Linear(40,BASIS))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,x):
        h=self.embed(((x-self.center)/self.scale).clamp(-5.,5.))
        if self.context:
            v=h+self.temporal(h.transpose(1,2)).transpose(1,2)
            h=self.combine(h+self.pair(v,v,v,need_weights=False)[0])
        return self.read(h)


def objective(coef,gram,target,base,mask):
    power=((coef.unsqueeze(-2)@gram).squeeze(-2)*coef).sum(-1).clamp_min(0.)
    align=(coef*target).sum(-1)
    residual=power-2.*align+.12*coef.square().sum(-1)
    # Exact change in normalized projection at a common, fixed window action length.
    bonus=(base+2.*align)/torch.sqrt(1.+4.*power)-base
    return ((residual-.25*bonus)*mask).sum()/mask.sum().clamp_min(1.)


def train(cache,side,branch,mode,device="cuda"):
    torch.manual_seed(SEED+branch)
    # Both reference roles have equal exposure in each independent branch fit.
    values=cache[:,:,branch].contiguous().to(device)
    k=values.shape[-1]-BASIS**2-BASIS-2
    net=Update(k,mode).to(device)
    data=values[...,:k]
    net.center.copy_(data.mean((0,1,2)))
    net.scale.copy_(data.std((0,1,2)).clamp_min(.01))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=2e-5)
    gen=torch.Generator().manual_seed(SEED+branch)
    logs=[]
    for step in range(1,STEPS+1):
        rows=torch.randint(len(values),(72,),generator=gen).to(device)
        batch=values[rows].flatten(0,1)
        x,gram,target,base,mask=batch.split([k,BASIS**2,BASIS,1,1],-1)
        c=net(x)
        loss=objective(c,gram.unflatten(-1,(BASIS,BASIS)),target,base.squeeze(-1),mask.squeeze(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (1,STEPS//2,STEPS):
            logs.append([step,float(loss.detach())])
            print(TAG+"_FIT",side,branch,mode,*logs[-1],flush=True)
    return net.eval().requires_grad_(False),logs


def rotate(axis,first,second,gain):
    """Return total fixed-energy field and the two physical summands."""
    level=rms(axis)
    x=axis+gain*level[...,None]*first
    y=gain*level[...,None]*second
    factor=(level/rms(x+y).clamp_min(1e-10))[...,None]
    first,second=x*factor,y*factor
    if (rms(first+second)-level).abs().max()>6e-6:
        raise ValueError("Unmatched angular action")
    return first+second,first,second


def fields(states,ref,change,frame,weights,models):
    waves=t.n.proposals(states,ref,frame[0][0],weights)
    selected=waves[:,1:3]-waves[:,:1]
    heads=[]
    for b in range(2):
        x,basis,_=coefficients(states,ref,change,selected[:,b],b)
        heads.append(torch.stack([(models[mode][b](x)[...,None]*basis).sum(2) for mode in MODES],1))
    return torch.stack(heads,1),selected


def join(axis,values,idx,ref):
    own=u.at(values,idx)
    other=u.at(values,1-idx)
    zero=torch.zeros_like(axis)
    main,x,y=rotate(axis,own[:,1],other[:,1],2.)
    local=rotate(axis,own[:,0],other[:,0],2.)[0]
    wider=rotate(axis,own[:,1],other[:,1],5.)[0]
    reverse=rotate(axis,own[:,1],-other[:,1],2.)[0]
    alone=rotate(axis,own[:,1],zero,2.)[0]
    donor=rotate(axis,zero,other[:,1],2.)[0]
    amp=radial(other[:,1],window(ref))
    base=norm(axis)
    amp=amp-dot(amp,base)[...,None]*base
    limited=rotate(axis,own[:,1],amp,2.)[0]
    d=torch.where(idx[:,None,None]==0,x,y)
    g=torch.where(idx[:,None,None]==1,x,y)
    md,absent_d=t.n.matched(d.flatten(1),main.flatten(1))
    mg,absent_g=t.n.matched(g.flatten(1),main.flatten(1))
    updates=torch.stack((local,main,wider,reverse,limited,2*main,alone,donor,d,g,window(md),window(mg)),1)
    return ref[:,None]+updates.flatten(-2),absent_d|absent_g,rms(y.flatten(1))


@torch.no_grad()
def predict(data,idx,frame,weights,models):
    states=data["t"]
    z=data["pair"]
    initial=data["menu"][:,:,2]
    solo=[]
    predictors=[]
    for b in range(2):
        ref=z[:,b]
        step=initial[:,b]-ref
        vectors,_=fields(states,ref,step,frame,weights,models)
        predictors.append(vectors)
        none=torch.zeros_like(window(step))
        solo.append(torch.stack([ref+rotate(window(step),v,none,2.)[0].flatten(1)
                                 for v in vectors[:,b].unbind(1)],1))
    solo=torch.stack(solo,2).flatten(1,2)
    ref=u.at(z,idx)
    start=u.at(initial,idx)
    selected=u.at(torch.stack(predictors,1),idx)
    waves,missing,peer=join(window(start-ref),selected,idx,ref)
    result=torch.cat((waves,solo[:,2:],solo[:,:2]),1)
    if result.shape[1]!=len(ACTIONS) or not bool(result.isfinite().all()):
        raise ValueError("Invalid residual candidate table")
    return result,missing,peer


def geometry(clean,ref,start,output):
    target=window(clean)*weak.local_reference(clean,ref)
    goal=target.flatten(1)-ref
    pre=start-ref
    base=rms(ref).clamp_min(1e-7)
    initial_error=rms(goal-pre).square()/base.square()
    # Positive is a reduction in residual energy, computed in the same phase/scale convention.
    change=output-ref[:,None]
    delta=(2*dot(goal[:,None],change-pre[:,None])+rms(pre)[:,None].square()-rms(change).square())/base[:,None].square()
    distance=rms(output-start[:,None])/base[:,None]
    return torch.stack((delta,distance,initial_error[:,None].expand_as(delta)),2)


def report(panes,side):
    scores,choices,idx,eligible,use,donor,miss,geo=(torch.stack(z) for z in zip(*panes,strict=True))
    d,g,pawr,guard,previous,root_d,root_g=scores.unbind(2)
    native=d if side=="wisig" else g
    waves=dict(zip(ACTIONS,choices.unbind(2),strict=True))
    main=waves[PRIMARY]
    cmp=a.compare
    def row(z):
        return dict(count=int(z.sum()),native=cmp(z,native),pawr=cmp(z,pawr),
                    guard=cmp(z,guard),previous=cmp(z,previous))
    effects={}
    for label,origin,other,suffix in (("dura",root_d,root_g,"d"),("gain",root_g,root_d,"g")):
        values={}
        for model,col in (("local","local_"),("context","solo_")):
            z=waves[col+suffix]
            values[model]=dict(**row(z),change=cmp(z,origin),unique=int((z&~origin&~other).sum()),
                               lost=int((~z&origin&~other).sum()))
        effects[label]=dict(original=int(origin.sum()),versions=values)
    physical={}
    for k,field in zip(ACTIONS[:8],geo.unbind(2),strict=True):
        delta,move,prior=field.unbind(2)
        z=waves[k]
        better=(delta>0)&use
        physical[k]=dict(residual_gain=float(delta[use].double().sum()),count=int(use.sum()),
            prior_energy=float(prior[use].double().sum()),move=float(move[use].double().sum()),
            improved=int(better.sum()),saved_when_improved=int((z&~guard&better).sum()),
            harmed_when_improved=int((~z&guard&better).sum()))
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
                guard=int(guard.sum()),previous=int(previous.sum()),low=int((~eligible).sum()),
                usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),
                peer=int(donor.sum()),unmatched=int(miss.sum()),standalone=effects,geometry=physical,
                variants={k:row(z) for k,z in waves.items()},
                natural=[cmp(main,waves[k]) for k in ("natural_g","natural_d")],
                matched=[cmp(main,torch.where(miss,main,waves[k])) for k in ("equal_g","equal_d")],
                whole=[cmp(main,waves[k]) for k in ("solo_g","solo_d")],
                supplemental=[cmp(main,torch.where(idx!=b,waves["only_self"],main)) for b in (0,1)],
                learned=[cmp(main,torch.where(idx==b,waves["only_other"],waves["only_self"])) for b in (0,1)],
                exclusive=int((main&~guard&~waves["only_self"]&~waves["only_other"]).sum()))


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
            waves,miss,peer=predict(data,idx,frame,weights,heads)
            base=q.compact.forward(*control,y)
            static=q.study.classified(reader,torch.cat((data["raw"],base[:,None]),1),batch,classes).argmax(2)
            enabled=data["eligible"]
            table=torch.cat((before[:,[0,2,6,7]],waves),1)
            result=torch.empty(table.shape[:2],dtype=static.dtype,device=y.device)
            if bool((~enabled).any()):
                result[~enabled]=reader(y[~enabled]).argmax(1)[:,None]
            if bool(enabled.any()):
                result[enabled]=q.study.classified(reader,table[enabled],batch,classes).argmax(2)
            measured=geometry(clean[i:i+len(y)].cuda(),u.at(data["pair"],idx),before[:,0],waves[:,:8])
            if not bool(measured.isfinite().all()):
                raise ValueError("Invalid geometry")
            target=reference[i:i+len(y),None]
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:4]),1)==target,result[:,4:]==target,
                idx,enabled,use,(peer>1e-8)&use,miss,measured)))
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
        risk=frozen_risk(project,side)
        y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        st=weak.stages(*stack[:2],y)[2]
        shapes,_=p_shapes(st,frame)
        init=t.n.proposals(st,st[:,2],frame[0][0],weights)
        feat=observations(st,st[:,2],shapes[:,0,1]-st[:,2],init[:,2]-init[:,0],1,y)
        if not bool(feat.isfinite().all()):
            raise ValueError("No-query smoke on waveform states failed")
        print(TAG+"_NO_QUERY_PASS",side,flush=True)
    bank,rows,_,_,_=weak.roles(project,side)
    batch=48 if side=="wisig" else 24
    samples=cache(project,side,bank,rows,stack,frame,weights,batch)
    print(TAG+"_CACHE",side,samples.shape,flush=True)
    heads,history={},{}
    for mode in MODES:
        heads[mode],history[mode]=[],[]
        for branch in range(2):
            head,loss=train(samples,side,branch,mode)
            heads[mode].append(head)
            history[mode].append(loss)
    params={key:sum(v.numel() for v in net[0].parameters()) for key,net in heads.items()}
    states={mode:[s.state_dict() for s in nets] for mode,nets in heads.items()}
    q.compact.save(out/"updates.pt",dict(parent=PARENT,seed=SEED,side=side,steps=STEPS,train=len(rows),
                                          models=states,width=heads[PRIMARY][0].center.numel()))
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
