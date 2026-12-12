"""Recover short-lag coherence and envelope statistics in pointwise orthogonal IQ directions."""
import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import pawr_split_crossfit_fields as c

z,old,a,t,u,r,f,q,weak,s=c.z,c.old,c.a,c.t,c.u,c.r,c.f,c.q,c.weak,c.s
window,rms,dot,norm=c.window,c.rms,c.dot,c.norm
TAG="PAWR_MOMENT_INVERSION"
PARENT=c.PARENT
SEED=2026122183
STEPS=2200
PRIMARY="moments"
NAMES=("moments","base_only","linear","unweighted","half","wide","blend","local","shape","smooth",
       "reverse_d","reverse_g","only_d","only_g","natural_d","natural_g","blend_d","blend_g",
       "endpoint_d","endpoint_g","linear_d","linear_g","same_ref","blend_endpoint_d","blend_endpoint_g")


def statistics(x):
    # The arguments are unit-RMS windows. Use real/imaginary correlations, then two envelope moments.
    values=[]
    for lag in (1,2,4):
        value=(x[...,:-lag].conj()*x[...,lag:]).sum(-1)/x.shape[-1]
        values.extend((value.real,value.imag))
    power=x.abs().square()
    return torch.stack((*values,torch.sqrt(power+.04).mean(-1),torch.log1p(power).mean(-1)),-1)


def projected_gradients(x):
    # Real inner product Re(mean(conj(u)*v)). Include the derivative of window RMS normalization.
    columns=[]
    for lag in (1,2,4):
        left=F.pad(x[...,lag:],(0,lag))
        right=F.pad(x[...,:-lag],(lag,0))
        columns.extend((left+right,1j*(right-left)))
    power=x.abs().square()
    columns.extend((x/torch.sqrt(power+.04),2*x/(1+power)))
    full=torch.stack(columns,-2)
    wave=x.unsqueeze(-2)
    full=full-dot(full,wave)[...,None]*wave
    unit=wave/wave.abs().clamp_min(1e-7)
    radial=(full*unit.conj()).real*unit
    tangent=1j*(full*unit.conj()).imag*unit
    keep=(0,1,2,3,6,7)
    return torch.stack((torch.cat((tangent[...,:6,:],1j*wave),-2),
                        torch.cat((radial[...,list(keep),:],wave),-2)),2)


def describe(states,ref):
    x=window(ref)
    size=rms(x).clamp_min(1e-7)
    x=x/size[...,None]
    src=window(states[:,0])
    nsrc=norm(src)
    prev=torch.cat((x[:,:1],x[:,:-1]),1)
    h=statistics(x)
    dx=z.derivative(x)
    common=torch.cat((h,statistics(nsrc)-h,s.relative(src,window(ref)),s.relative(x,prev),
        statistics(norm(x[...,::2]))-statistics(norm(x[...,1::2])),
        torch.stack(((size/rms(ref)[:,None].clamp_min(1e-7)).log(),x.abs().amax(-1),
                     rms(dx),dot(dx,1j*x)),2)),2)
    result=[]
    for b in (0,1):
        mid,end=[window(states[:,j]) for j in (1+2*b,2+2*b)]
        m=statistics(norm(mid))
        p=statistics(norm(end))
        step=(end-mid)/size[...,None]
        level=torch.stack((rms(step),dot(step,x),dot(step,1j*x),
                           dot(step,dx),rms(z.derivative(step))),2)
        result.append(torch.cat((common,m-h,p-h,p-m,level,s.relative(end,mid),
                                 s.relative(mid,window(ref)),s.relative(end,window(ref))),2))
    return x,size,result


def sample(states,ref,clean):
    x,size,inputs=describe(states,ref)
    y=window(s.global_pair(clean,ref))
    aligned=norm(y)
    # Each target changes only one coordinate. Keep reference phase where clean amplitude is zero.
    phase=torch.where(aligned.abs()>1e-6,aligned/aligned.abs().clamp_min(1e-6),x/x.abs().clamp_min(1e-6))
    amplitude=torch.where(x.abs()>1e-6,x/x.abs().clamp_min(1e-6),phase)
    hybrid=torch.stack((x.abs()*phase,aligned.abs()*amplitude),2)
    target=statistics(hybrid)-statistics(x)[:,:,None]
    exact=torch.stack((target[:,:,0,:6],target[:,:,1,[0,1,2,3,6,7]]),2)
    grad=projected_gradients(x)
    linear=dot(grad[:,:,:,:6],(hybrid-x[:,:,None])[:,:,:,None])
    # Global alignment is shared. Preserve local slow phase and amplitude changes as separate scalar terms.
    skew=dot(norm(y),1j*x)
    gain=(rms(y).clamp_min(1e-7)/size).log()
    extra=torch.stack((skew,gain),2)[...,None]
    weight=(size/rms(ref)[:,None].clamp_min(1e-7)).square().clamp_max(4.)
    return (*inputs,torch.cat((exact,extra),-1),torch.cat((linear,extra),-1),weight)


def fit(batch,device="cuda",steps=STEPS):
    x0,x1,exact,linear,w=[v.to(device) for v in batch]
    n=len(x0)//5
    heads=[[],[]]
    history={}
    for mode,target in enumerate((exact,linear)):
        for b,x in enumerate((x0,x1)):
            model,log=c.train_one(x,target[...,b,:],w,torch.arange(n),SEED+b,steps,tag=TAG)
            heads[b].append(model)
            history[f"arm{b}_mode{mode}"]=log
    return heads,history


def solve(atoms,mu,sigma,shrink=True):
    gram=(atoms@atoms.mH).real/atoms.shape[-1]
    # Damping stays finite for repeated chirp windows and near-constant amplitude.
    lam=.045+(.13*(sigma/.06).square() if shrink else torch.zeros_like(sigma))
    return torch.linalg.solve(gram+torch.diag_embed(lam),mu[...,None]).squeeze(-1)


def fields(states,ref,heads):
    x,size,inputs=describe(states,ref)
    grad=projected_gradients(x)
    all_mu=[]
    all_sigma=[]
    for mode in (0,1):
        parts=[heads[b][mode](inputs[b]) for b in (0,1)]
        pred,scale=[torch.stack(col,2) for col in zip(*parts,strict=True)]
        all_mu.append(pred)
        all_sigma.append(scale)
    direct=solve(grad,all_mu[0],all_sigma[0])
    linear=solve(grad,all_mu[1],all_sigma[1])
    plain=solve(grad,all_mu[0],all_sigma[0],False)
    local=direct.clone()
    local[...,6]=0
    envelope=direct.clone()
    envelope[:,:,1,4:6]=0
    smooth=direct.clone()
    slow=direct[...,6].transpose(1,2)
    smooth[...,6]=F.avg_pool1d(F.pad(slow,(1,1),mode="replicate"),3,1).transpose(1,2)
    def compose(coeff):
        return ((grad*coeff[...,None]).sum(3)*size[:,:,None,None]).transpose(1,2)
    return torch.stack([compose(m) for m in (direct,linear,plain,local,envelope,smooth)],1)


def direct_step(axis,both):
    total=both.sum(1)
    target=axis.abs().square().mean(-1).sqrt()
    raw=total.abs().square().mean(-1).sqrt()
    fallback=(raw<1e-8)&(target>0)
    scale=target/raw.clamp_min(1e-8)
    parts=both*scale[:,None,:,None]
    step=torch.where(fallback[...,None],axis,parts.sum(1))
    if (rms(step)-rms(axis)).abs().amax()>6e-6:
        raise ValueError("Moment correction changed the energy")
    return step,parts


def alternatives(axis,offers):
    main,linear,plain,local,shape,smooth=offers.unbind(1)
    direct,parts=direct_step(axis,main)
    d,g=parts.unbind(1)
    if (d*g.conj()).real.abs().amax()>1e-5:
        raise ValueError("Direction partition lost orthogonality")
    blend,added=c.correction(axis,main)
    no_d,no_g=(blend[:,None]-added).unbind(1)
    # The single-path controls preserve coverage even on zero-spectrum windows.
    options=[direct,axis,direct_step(axis,linear)[0],direct_step(axis,plain)[0],
        .5*direct,2*direct,blend,direct_step(axis,local)[0],direct_step(axis,shape)[0],
        direct_step(axis,smooth)[0],direct-2*d,direct-2*g,c.preserve(d,axis),c.preserve(g,axis),
        direct-g,direct-d,c.preserve(no_g,axis),c.preserve(no_d,axis)]
    return options,parts


@torch.no_grad()
def predict(data,idx,heads):
    pair,starts=data["pair"],data["menu"][:,:,2]
    banks,ends,blends=[],[],[]
    for b in (0,1):
        ref=pair[:,b]
        axis=window(starts[:,b]-ref)
        field=fields(data["t"],ref,heads)
        banks.append(field)
        own=field[:,0,b:b+1]
        ends.append(ref+c.preserve(own[:,0],axis).flatten(1))
        blends.append(ref+c.correction(axis,own)[0].flatten(1))
    ref=u.at(pair,idx)
    axis=window(u.at(starts,idx)-ref)
    selected=u.at(torch.stack(banks,1),idx)
    options,parts=alternatives(axis,selected)
    current=ref[:,None]+torch.stack(options,1).flatten(-2)
    first=torch.stack([ref+c.preserve(v,axis).flatten(1) for v in selected[:,1].unbind(1)],1)
    table=torch.cat((current,torch.stack(ends,1),first,ref[:,None],torch.stack(blends,1)),1)
    if table.shape[1]!=len(NAMES) or not bool(table.isfinite().all()):
        raise ValueError("Invalid moment waveforms")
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
    both=torch.stack((waves["only_d"],waves["only_g"],guard),2).any(-1)
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
        guard=int(guard.sum()),previous=int(previous.sum()),low=int((~eligible).sum()),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),
        active=((amount>1e-7)&use[:,:,None]).sum((0,1)).tolist(),energy=amount[use].double().sum(0).tolist(),
        geometry=geometry,variants={k:row(v) for k,v in waves.items()},
        natural=remove("natural_"),matched=remove("only_"),whole=remove("endpoint_"),
        standalone=[cmp(solos[0],root_d),cmp(solos[1],root_g)],
        blend=[cmp(waves["blend"],waves["blend_"+k]) for k in ("g","d")],
        blend_whole=[cmp(waves["blend"],waves["blend_endpoint_"+k]) for k in ("g","d")],
        linear=[cmp(waves["linear"],waves["linear_"+k]) for k in ("g","d")],
        orig_endpoint=[cmp(root_d,native),cmp(root_g,native)],
        standalone_unique=[int((v&~root_d&~root_g).sum()) for v in solos],
        unique_losses=[int((orig&~v&~other).sum()) for v,orig,other in ((solos[0],root_d,root_g),(solos[1],root_g,root_d))],
        extra_beyond_original=int((main&~root_d&~root_g&~guard).sum()),
        blend_exclusive=int((waves["blend"]&~waves["blend_g"]&~waves["blend_d"]&~guard).sum()),
        blend_novel=int((waves["blend"]&~root_d&~root_g&~guard).sum()),
        supplemental=[cmp(main,torch.where(idx!=b,waves["only_"+suffix],main))
                      for b,suffix in enumerate(("g","d"))],
        exclusive=int((main&~both).sum()),joint_loss=int((~main&both).sum()),
        oracle=int(recoverable.sum()),new=int((recoverable&~native&~pawr).sum()))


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
    values=c.cache(project,side,bank,rows,stack,batch,features=sample,tag=TAG)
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
        data=c.evaluate(project,side,bank,rows,i,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads,
                        predict_fn=predict,reduce_fn=summary,tag=TAG)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=1800,steps=STEPS,seed=SEED,
        history=history,params=params,primary=PRIMARY,hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,
        train_seconds=frozen,elapsed_seconds=time.perf_counter()-started,peak_bytes=torch.cuda.max_memory_allocated(),
        claim="Exposed 2103 U replay. Phase and amplitude moment inversion on same-domain waveform pairs. Pseudo-class after freeze."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing moment inversion outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
