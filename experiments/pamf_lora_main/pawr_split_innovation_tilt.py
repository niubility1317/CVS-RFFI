"""Inject the opposite branch's residual information at fixed per-window energy."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_nested_response as n

p,r,u,f,q,weak,rms=n.p,n.r,n.u,n.f,n.q,n.weak,n.rms
PARENT="20261212-phase1-pawr-nested-response-lora-wisig-s2026122083-r01"
COMMIT="e228200d42e4c7face68a24e464805e0f5d4f63b"
TAG="PAWR_INNOVATION_TILT"
SEED=2026122093
DIRECTIONS=(.25,-.25,.5,-.5)
FORMS=("guard","positive","negative","half","minus_half","conditional","envelope")
PRIMARY="positive"


def locked(project,side):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Wrong waveform model source")
    t=torch.load(root/side/"nested.pt",map_location="cpu",weights_only=True)
    if (t["side"],t["parent"],t["seed"],t["n"])!=(side,n.PARENT,n.SEED,1800):
        raise ValueError("Wrong same-domain nested model")
    return t["weights"].cuda()


def orient(primary,delta):
    a=u.window(primary)
    v=u.window(delta)
    absent=(rms(v)<1e-8)&(rms(a)>1e-7)
    b=n.norm_to(v,a)
    return a,b,absent.any(1)


def tilt(a,b,amount):
    # |amount| <= .5 and norm(b) <= norm(a). Cancellation cannot remove the main field.
    factor=rms(a)/rms(a+amount*b).clamp_min(1e-8)
    left=a*factor[...,None]
    right=amount*b*factor[...,None]
    if (rms(a)-rms(left+right)).abs().amax()>6e-6:
        raise ValueError("Packet window budget changed")
    return left.flatten(1),right.flatten(1)


@torch.no_grad()
def predict(y,stack,gate,parent,frame,previous,models,weights):
    data=r.grid(y,stack,gate,parent,frame,previous)
    idx=r.decisions(data,models)[0][:,-1]
    ref=u.at(data["pair"],idx)
    pair=data["menu"][:,:,2]
    prior=u.at(pair,idx)
    evidence=n.proposals(data["t"],ref,frame[0][0],weights)
    common=evidence[:,0]
    donor=u.at(evidence[:,1:3],1-idx)-common
    own=u.at(evidence[:,1:3],idx)
    change=prior-ref
    a,b,missing=orient(change,donor)
    moves=[tilt(a,b,amount) for amount in DIRECTIONS]
    residual=evidence[:,4]-own
    radial=ref*((donor*ref.conj()).real/(ref.abs().square()+.04*rms(ref).square()[:,None]).clamp_min(1e-8))
    alternatives=[]
    for new in (residual,radial):
        x,z,_=orient(change,new)
        first,second=tilt(x,z,DIRECTIONS[0])
        alternatives.append(ref+(first+second))
    actions=torch.stack([prior,*(ref+(x+z) for x,z in moves),*alternatives],1)
    controls=torch.stack([ref+b.flatten(1),ref-b.flatten(1),*(ref+x for ab in moves for x in ab)],1)
    # Keep an unguarded copy before bypass. Both roles use the same policy at low disturbance.
    joined=torch.cat((actions,controls,pair),1)
    allow=data["eligible"]
    joined=torch.where(allow[:,None,None],joined,y[:,None])
    if not bool(joined.isfinite().all()):
        raise ValueError("Nonfinite action or control")
    active=u.at(data["allow"],idx)
    donor_write=(rms(b.flatten(1))>1e-8)&active
    return data,idx,prior,joined,active,donor_write,missing


def report(panes,side):
    base,idx,test,elig,active,peer,missing=(torch.stack(x) for x in zip(*panes,strict=True))
    d,g,timed,pawr,amp,prior=base.unbind(2)
    native=d if side=="wisig" else g
    ref=torch.where(idx==0,d,timed)
    variants=dict(zip(FORMS,test[:,:,:len(FORMS)].unbind(2),strict=True))
    plus,minus,*rest=test[:,:,len(FORMS):].unbind(2)
    solo_d,solo_g=rest[-2:]
    guard=variants["guard"]
    cmp=u.repeat.paired_counts
    def row(z):
        return dict(count=int(z.sum()),native=cmp(z,native),pawr=cmp(z,pawr),amp=cmp(z,amp),
                    prior=cmp(z,prior),guard=cmp(z,guard))
    drops={}
    for j,amount in enumerate(DIRECTIONS):
        key=FORMS[j+1]
        val=variants[key]
        donor=plus if amount>0 else minus
        self_only,peer_only=rest[2*j:2*j+2]
        def compare(keep,other,matched=False):
            items=[]
            for branch in range(2):
                retained=torch.where(idx==branch,other,keep)
                if matched:
                    retained=torch.where(missing,val,retained)
                items.append(cmp(val,retained))
            return items
        drops[key]=dict(natural=compare(self_only,peer_only),matched=compare(guard,donor,True),
            whole=[cmp(val,solo_g),cmp(val,solo_d)],
            exclusive=int((val&~guard&~donor&~missing).sum()),
            donor=[cmp(val,torch.where(idx!=b,guard,val)) for b in range(2)])
    return dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),amp=int(amp.sum()),
                prior=int(prior.sum()),guard=int(guard.sum()),reference=int(ref.sum()),
                usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
                low=int((~elig).sum()),writes=int(active.sum()),peer=int(peer.sum()),
                unmatched=int(missing.sum()),solo=[int(solo_d.sum()),int(solo_g.sum())],
                by_self=[cmp(guard,solo_g),cmp(guard,solo_d)],
                variants={k:row(z) for k,z in variants.items()},drops=drops)


@torch.no_grad()
def held(project,side,bank,rows,stack,gate,parent,frame,previous,models,weights,reader,control,batch,index):
    x=bank["clean"][rows.tolist()]
    teacher=torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panes=[]
    for view,signals in enumerate(u.repeat.fresh_views(project,side,bank,rows,index)):
        chunks=[]
        for a in range(0,len(rows),batch):
            y=signals[a:a+batch].cuda()
            data,idx,prior,waves,use,peer,missing=predict(y,stack,gate,parent,frame,previous,models,weights)
            baseline=q.compact.forward(*control,y)
            comparison=torch.cat((data["raw"],data["pair"][:,1:],baseline[:,None],data["old_amp"][:,None],prior[:,None]),1)
            base=q.study.classified(reader,comparison,batch,classes).argmax(2)
            active=data["eligible"]
            # All actions, including both single-arm controls, equal the received samples when inactive.
            scores=torch.empty(waves.shape[:2],device=y.device,dtype=base.dtype)
            if bool((~active).any()):
                scores[~active]=reader(y[~active]).argmax(1)[:,None]
            if bool(active.any()):
                scores[active]=q.study.classified(reader,waves[active],batch,classes).argmax(2)
            target=teacher[a:a+len(y),None]
            chunks.append(tuple(z.cpu() for z in (base==target,idx,scores==target,active,use,peer,missing)))
        panes.append(n.j.pack(chunks))
        print(TAG+"_HELD",side,index,view,len(rows),flush=True)
    return {k:report(v,side) for k,v in (("clean",panes[:1]),("suburban",panes[1:2]),
                                        ("urban",panes[2:]),("disturbed",panes[1:]))}


@torch.no_grad()
def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=p.s.parent_models(project,side)
    weights=locked(project,side)
    y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    t=weak.stages(*stack[:2],y)[2]
    trial=n.proposals(t,t[:,2],frame[0][0],weights)
    a,b,_=orient(trial[:,1],trial[:,2]-trial[:,0])
    for option in DIRECTIONS:
        tilt(a,b,option)
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    groups=u.held_groups(project,side)
    batch=48 if side=="wisig" else 24
    print(TAG+"_FROZEN",side,weights.shape,flush=True)
    parent=f.load_parent(project,side)
    previous=r.load_actions(project,side)
    models=p.comparator(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    panels=[]
    for cohort,items in zip(("1963","1993"),groups,strict=True):
        for i,(bank,rows,origin) in enumerate(items):
            result=held(project,side,bank,rows,stack,gate,parent,frame,previous,models,weights,reader,control,batch,i)
            panels.append(dict(cohort=cohort,origin=origin,results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{i}.json",panels[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=0,seed=SEED,primary=PRIMARY,
        shape=list(weights.shape),forms=FORMS,hold=[450]*len(panels),panels=panels,
        elapsed_seconds=time.perf_counter()-started,claim="Exposed source U only. Inherited independent operators. Fixed-energy peer experiment."))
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
        raise FileExistsError("Existing innovation response outputs")
    run(args.project,args.side,out)
