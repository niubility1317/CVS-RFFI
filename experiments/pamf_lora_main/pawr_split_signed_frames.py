"""Fixed-energy signed tests on two frame operators with IQ-only decisions at inference."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_frame_transfer as f

j,u,q,weak,rms = f.j,f.u,f.q,f.weak,f.rms
SEED = 2026122033
PARENT = "20261212-phase1-pawr-frame-transfer-lora-wisig-s2026122023-r01"
COMMIT = "2d64fb4e23b94d5984efc84b6bc3abe3795127f5"
TAG = "PAWR_SIGNED_FRAMES"
SHAPES = ("complex","radial","peer_radial")
DOSES = (.003,.012)
ARMS = ("zero",) + tuple(f"{name}_{int(1000*dose)}_{sign}" for name in SHAPES for dose in DOSES
                          for sign in ("plus","minus"))
POLICIES = ("paired","radial","conditional")
PRIMARY = "conditional"


def parent_models(project,side):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Unexpected frame operator code")
    def read(name):
        value=torch.load(root/side/(name+".pt"),map_location="cpu",weights_only=True)
        if (value["side"],value["seed"])!=(side,f.SEED):
            raise ValueError("Mismatched source side")
        return value
    state=read("operators")
    anchor=read("decisions")
    if (state["n"],anchor["fit"],anchor["calibration"])!=(1800,960,240):
        raise ValueError("Incompatible branch and decision fit roles")
    basis,values=state["operators"]
    if set(values)!=set(f.PATHS):
        raise ValueError("Incomplete frame operators")
    return (basis.cuda(),{k:v.cuda() for k,v in values.items()}), f.move_gate(anchor["models"],"cuda"), anchor["cut"].cuda()


def shapes(menu):
    """Keep the two physical outputs separate. The third path contributes through its field."""
    z=menu[:,:2,0]
    raw=menu[:,:2,2]-z
    power=z.abs().square()
    level=power.mean(-1,True).clamp_min(1e-9)
    amp=(raw*z.conj()).real/(power+.04*level)
    radial=amp*z
    x=menu[:,2,0]
    hint=menu[:,2,2]-x
    relative=(hint*x.conj()).real/(x.abs().square()+.04*x.abs().square().mean(-1,True).clamp_min(1e-9))
    # A bounded relay of *relative envelope* only, never absolute donor samples or their phase.
    frame=f.frames(amp)
    peer=f.frames(relative)[:,None]
    peer=peer-peer.mean(2,keepdim=True)
    rms_ratio=(rms(frame)/rms(peer).clamp_min(1e-7)).clamp_max(2.)[...,None]
    aligned=(frame+.5*rms_ratio*peer).flatten(-2)*z
    axes=torch.stack((raw,radial,aligned),2)
    norm=rms(axes)
    # Use exactly the same packet RMS for every family and both signs. The radial
    # arms are collinear with each complex sample. Exclude possible sign reversals.
    direction=axes/norm.clamp_min(1e-8)[...,None]*rms(z)[...,None,None]
    ratio=(direction[:,:,1:].abs()/z[:,:,None].abs().clamp_min(1e-8)).amax((2,3))
    good=(norm.amin(-1)>1e-8)&(ratio*max(DOSES)<.995)
    directions=direction*good[...,None,None]
    delta=torch.stack([directions[:,:,k]*(s*dose) for k in range(len(SHAPES))
                       for dose in DOSES for s in (1.,-1.)],2)
    requested=z.real.new_tensor([dose for _ in SHAPES for dose in DOSES for _ in (1,-1)])
    error=(rms(delta)-rms(z)[...,None]*requested*good[...,None]).abs()
    if error.amax()>4e-6 or not bool(delta.isfinite().all()):
        raise ValueError("Unequal signed dose")
    return torch.cat((z[:,:,None],z[:,:,None]+delta),2),good


def fit_groups(bank,rows):
    orders,_=u.balanced.folds(bank["source_group_rows"][rows])
    blocks=torch.full((len(rows),),-1,dtype=torch.long)
    for i,order in enumerate(orders[2:]):
        blocks[order[960:].tolist()]=i
    if not torch.equal(blocks>=0,u.fitting_mask(orders[1])):
        raise ValueError("Fitting and calibration membership changed")
    return blocks


@torch.no_grad()
def training(project,side,stack,operator,bank,rows,reader,batch):
    blocks=fit_groups(bank,rows)
    good=blocks>=0
    x=bank["clean"][rows[good.tolist()].tolist()]
    teacher=torch.full((len(rows),),-1,dtype=torch.long)
    teacher[good]=torch.cat([reader(z.cuda()).argmax(1).cpu() for z in x.split(batch)])
    pieces=[]
    for draw,fn in enumerate((q.prior.prev.source_views,f.replicate)):
        for view,signals in enumerate(fn(project,side,bank,rows)):
            if view==0:
                continue
            for start in range(0,len(rows),batch):
                sub=blocks[start:start+batch]
                fit=sub>=0
                if not bool(fit.any()):
                    continue
                y=signals[start:start+batch][fit].cuda()
                target=teacher[start:start+batch][fit].cuda()
                t=weak.stages(*stack[:2],y)[2]
                menu=f.menu_for(t,operator)
                waves,ok=shapes(menu)
                feat=f.evidence(t,menu)[:,:2]
                logits=q.study.classified(reader,waves.flatten(1,2),batch,q.dual.identity.CLASSES_PER_SIDE[side])
                hit,margin=weak.labels(logits,target)
                merit=hit.float()+.15*torch.tanh(.5*margin)
                parts=(feat,hit.view(len(y),2,-1),merit.view(len(y),2,-1),ok,sub[fit])
                pieces.append(tuple(x.cpu() for x in parts))
            print(TAG+"_CACHE",side,draw,view,flush=True)
    return j.pack(pieces)


def fit(cache):
    feat,hit,merit,ok,group=cache
    if len(merit)!=3840 or int(group.min())<0 or not torch.equal(group[:960].repeat(4),group):
        raise ValueError("Require exactly two matched draws per environment for 960 fitting packets")
    actions,logs={},{}
    for branch,k in enumerate(u.BRANCHES):
        value=merit[:,branch]
        keep=hit[:,branch]
        delta=value-value[:,:1]
        harm=(~keep&keep[:,:1]).float()
        # Evaluate the same signal twice across independent perturbations. Penalize harm and
        # variance across the eight balanced group-by-draw estimates, not raw packet variance.
        reward=delta-.25*harm
        parts=reward.unflatten(0,(2,2,960)).mean(1)
        estimates=torch.cat([parts[:,group[:960]==i].mean(1) for i in range(4)])
        score=estimates.mean(0)-.4*estimates.std(0)
        full=f.regression_stack(feat[:,branch],reward,group,4.,True)
        actions[k]=(score,full)
        logs[k]=dict(scores=score.tolist(),available=int(ok[:,branch].sum()),
            by_draw=keep.unflatten(0,(2,2,960)).sum((1,2)).tolist(),
            recovered=(keep&~keep[:,:1]).sum(0).tolist(), harmed=(~keep&keep[:,:1]).sum(0).tolist())
    return actions,logs


def move(actions,device):
    return {k:(v[0].to(device),[tuple(z.to(device) for z in m) for m in v[1]]) for k,v in actions.items()}


def action_ids(feat,trained,threshold,actions,ok):
    eligible=f.estimate(trained["disturbance"],feat[:,:2].mean(1)).mean(-1)>threshold
    indices=[]
    for branch,k in enumerate(u.BRANCHES):
        mean,models=actions[k]
        conditional=f.estimate(models,feat[:,branch])
        merit=.55*mean+.45*(conditional.mean(-1)-.8*conditional.std(-1))
        amplitude=merit.clone()
        amplitude[:,1:5]=-torch.inf
        scores=torch.stack((mean.expand_as(merit),amplitude,merit),1)
        ids=torch.where((eligible&ok[:,branch])[:,None],scores.argmax(2),0)
        indices.append(ids)
    return torch.stack(indices,1),eligible



def transport(change,source,ref):
    """Transfer relative complex innovations, preserving their packet-level relative RMS."""
    level=rms(source)
    ratio=change*source.conj()/(source.abs().square()+.04*level.square()[...,None]).clamp_min(1e-8)
    move=ref*ratio
    amount=rms(change)*rms(ref)/level.clamp_min(1e-7)
    return move*(amount/rms(move).clamp_min(1e-9))[...,None]


@torch.no_grad()
def predict(y,stack,gate,parent,frame,actions):
    route,previous,versions=parent
    operator,models,cut=frame
    raw,pair,_,_,_,take,t,h,amount,_,fixed=u.native_views(y,stack,gate)
    menu=f.menu_for(t,operator)
    all_iq,ok=shapes(menu)
    ids,eligible=action_ids(f.evidence(t,menu),models,cut,actions,ok)
    changed=all_iq.gather(2,ids[...,None].expand(-1,-1,-1,y.shape[-1]))-pair[:,:,None]
    choice=u.choose(pair,u.regression(route,fixed))
    ref=u.at(pair,choice)
    delta,active,dose=f.local_controls(t,h,amount,take,pair,choice,previous,versions)
    original=ref+delta[:,0]
    direct=original+u.at(changed,choice)[:,2]
    # Each arm contributes to every packet on which it has earned a nonzero action.
    transferred=transport(changed,pair[:,:,None],ref[:,None,None])
    same=torch.arange(2,device=y.device)[None]==choice[:,None]
    transfer=torch.where(same[:,:,None,None],changed,transferred)
    variants=original[:,None]+transfer.mean(1)
    left,right=(.5*transfer[:,:,2]).unbind(1)
    d=delta[:,1]+left
    g=delta[:,2]+right
    combined=variants[:,2]
    torch.testing.assert_close(combined,ref+d+g,rtol=2e-5,atol=6e-6)
    matched_rms=rms(u.window(combined-ref))
    def match(z):
        parts=u.window(z)
        # Absent directions stay absent. Record every non-matched window explicitly.
        size=rms(parts)
        absent=(size<1e-8)&(matched_rms>1e-7)
        wave=torch.where((size>=1e-8)[...,None],parts*(matched_rms/size.clamp_min(1e-8))[...,None],0.)
        if ((rms(wave)-matched_rms).abs().masked_fill(absent,0.)>5e-6).any():
            raise ValueError("Mismatched window doses")
        return wave.flatten(1),absent
    dm,no_d=match(d)
    gm,no_g=match(g)
    whole=torch.stack([j.standalone(versions[j.PRIMARY],i,t,h,pair) for i in range(2)],1)
    solo=pair+changed[:,:,2]+(whole*dose[:,None,:,None]).flatten(-2)
    controls=torch.stack((ref+d,ref+g,ref+dm,ref+gm,original+left,original+right,direct),1)
    detail=torch.cat((original[:,None],variants,controls,solo),1)
    unpaired=(no_d|no_g).any(1)
    if not bool(detail.isfinite().all()):
        raise ValueError("Invalid fused packet")
    return raw,all_iq,ids,eligible,ok,choice,active,detail,unpaired


def report(panes,side):
    base,hit,ids,eligible,ok,choice,active,detail,unpaired=(
        torch.stack(items) for items in zip(*panes,strict=True))
    d,g,pawr=base.unbind(2)
    native=d if side=="wisig" else g
    frozen,paired,radial,joint,dp,gp,dm,gm,up_d,up_g,direct,ds,gs=detail.unbind(2)
    ref=hit[:,:,:,0].gather(-1,choice[...,None]).squeeze(-1)
    cmp=u.repeat.paired_counts
    def row(z):
        return dict(count=int(z.sum()),native=cmp(z,native),pawr=cmp(z,pawr),frozen=cmp(z,frozen))
    arms={}
    selected=hit.gather(3,ids)
    for i,k in enumerate(u.BRANCHES):
        start=hit[:,:,i,0]
        items={}
        for label,z in zip((*ARMS,*POLICIES),(*hit[:,:,i].unbind(2),*selected[:,:,i].unbind(2)),strict=True):
            items[label]=dict(**row(z),change=cmp(z,start))
        arms[k]=dict(variants=items,valid=int(ok[:,:,i].sum()),
                     hist=[torch.bincount(ids[:,:,i,jj].flatten(),minlength=len(ARMS)).tolist() for jj in range(3)])
    scoped=lambda x:torch.where(unpaired,joint,x)
    base_available=hit[:,:,:,0].any(2)
    all_available=hit.flatten(2).any(2)
    return dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),frozen=int(frozen.sum()),
        reference=int(ref.sum()),usage=torch.bincount(choice.flatten(),minlength=2).tolist(),
        eligible=int(eligible.sum()),prior_writes=int(active.sum()),
        revised=[int((ids[:,:,:,k]!=0).any(-1).sum()) for k in range(3)],
        both_active=int((ids[:,:,:,2]!=0).all(-1).sum()),unmatched=int(unpaired.sum()),
        original_union=int(base_available.sum()),full_union=int(all_available.sum()),
        adaptive_union=int(selected[:,:,:,2].any(2).sum()),
        standalone=arms,policies={k:row(x) for k,x in zip((*POLICIES,"direct"),(paired,radial,joint,direct),strict=True)},
        natural=[cmp(joint,gp),cmp(joint,dp)],matched=[cmp(joint,scoped(gm)),cmp(joint,scoped(dm))],
        whole=[cmp(joint,gs),cmp(joint,ds)],upgrade=[cmp(joint,up_g),cmp(joint,up_d)],
        relay=cmp(joint,direct),local=cmp(joint,ref),exclusive=int((~unpaired&joint&~ref&~dm&~gm).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,stack,gate,parent,frame,actions,reader,control,batch,index):
    x=bank["clean"][rows.tolist()]
    target=torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panes=[]
    for view,signals in enumerate(u.repeat.fresh_views(project,side,bank,rows,index)):
        parts=[]
        for start in range(0,len(rows),batch):
            y=signals[start:start+batch].cuda()
            raw,arms,ids,eligible,ok,choice,active,detail,unpaired=predict(y,stack,gate,parent,frame,actions)
            baseline=q.compact.forward(*control,y)
            iq=torch.cat((raw,baseline[:,None],arms.flatten(1,2)[:,1:]),1)
            scores=q.study.classified(reader,iq,batch,classes).argmax(2)
            base=scores[:,:3]
            candidates=torch.cat((scores[:,:1],scores[:,3:]),1).reshape(-1,2,len(ARMS))
            selected=candidates[:,:,0]
            ref=u.at(selected,choice)
            outputs=ref[:,None].expand(-1,detail.shape[1]).clone()
            outputs[:,-2:]=selected
            need=active|(ids!=0).flatten(1).any(1)
            if bool(need.any()):
                outputs[need]=q.study.classified(reader,detail[need],batch,classes).argmax(2)
            truth=target[start:start+len(y),None]
            parts.append(tuple(z.cpu() for z in (base==truth,candidates==truth[:,:,None],ids,eligible,ok,
                                                  choice,active,outputs==truth,unpaired)))
        panes.append(j.pack(parts))
        print(TAG+"_HELD",side,index,view,len(rows),flush=True)
    return {k:report(v,side) for k,v in (("clean",panes[:1]),("suburban",panes[1:2]),
                                        ("urban",panes[2:]),("disturbed",panes[1:]))}


@torch.no_grad()
def run(project,side,out):
    start=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=parent_models(project,side)
    parent=f.load_parent(project,side)
    example=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    t=weak.stages(*stack[:2],example)[2]
    test,_=shapes(f.menu_for(t,frame[0]))
    torch.testing.assert_close(.5*(test[:,:,1::2]+test[:,:,2::2]),test[:,:,:1].expand_as(test[:,:,1::2]))
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    _,_,bank,rows,_=weak.roles(project,side)
    panels=u.held_groups(project,side)
    reader=q.dual.identity.reader(project,side)
    batch=48 if side=="wisig" else 24
    cache=training(project,side,stack,frame[0],bank,rows,reader,batch)
    actions,logs=fit(cache)
    del cache
    q.compact.save(out/"signed.pt",dict(side=side,seed=SEED,fit=960,actions=actions,parent=PARENT,arms=ARMS))
    actions=move(actions,"cuda")
    print(TAG+"_FROZEN",side,{k:logs[k]["by_draw"] for k in u.BRANCHES},flush=True)
    control=q.compact.teacher(project,side)
    results=[]
    for cohort,groups in zip(("1963","1993"),panels,strict=True):
        for index,(h,subset,origin) in enumerate(groups):
            result=evaluate(project,side,h,subset,stack,gate,parent,frame,actions,reader,control,batch,index)
            results.append(dict(origin=origin,cohort=cohort,results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{index}.json",results[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,primary=PRIMARY,seed=SEED,training=logs,
        arms=ARMS,parent=PARENT,gate_fit=960,hold=[450]*len(results),panels=results,
        elapsed_seconds=time.perf_counter()-start,claim="Frozen teacher only on source U training gates and exposed pseudo-class diagnostics."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing signed frame outputs")
    run(args.project,args.side,out)
