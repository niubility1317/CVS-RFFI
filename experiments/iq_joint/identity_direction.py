"""Source-only local identity directions on matched receiver noise redraws."""
import sys
import numpy as np
import torch
import bindings as b
import identity_priority_run as fixed
from identity_priority import ARMS, Recovery, inner
from noise_response import basis,rms,energy
from fingerprint_preserve import margin
from band_space_data import alignment
from frozen_guide_run import FrozenStudy
from fit import policy,load

RUN="20261218-phase1-iq-identity-direction-wisig-lora-m12-r95"
SCENES=b.VIEWS[1:]
SEED=2026123102


def norm(x):
    return inner(x,x).sqrt()


def shaped(direction,teacher):
    return direction*norm(teacher)/norm(direction).clamp_min(1.e-18)


def target_step(z,jac,deficit,goal):
    budget=inner(z-goal,z-goal)+.01*z.shape[1]*rms(z).square()
    h=deficit[:,None]
    return h*jac/(inner(jac,jac)+h.square()/budget+1.e-12)


def effects(out,base,label,step,jac,z):
    before=base.argmax(1)==label
    after=out.argmax(1)==label
    cosine=inner(step,jac)/(norm(step)*norm(jac)).clamp_min(1.e-24)
    return torch.stack((before.float(),after.float(),(~before&after).float(),(before&~after).float(),
                        margin(out,label)-margin(base,label),cosine.flatten(),
                        (norm(step)/norm(z).clamp_min(1.e-12)).flatten(),
                        inner(step,jac).flatten()),1)


def states(side):
    parent=None
    heads={}
    for key in ARMS:
        dest=b.RUNS/fixed.RUN/side/key
        meta=b.read(dest/"frozen.json")
        if any(meta[k]!=v for k,v in fixed.metadata(side,key).items()):
            raise ValueError("Different source contract or frozen configuration")
        model=load(dest/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
        if parent is None:
            parent=model.base
        else:
            old=parent.state_dict()
            cur=model.base.state_dict()
            if old.keys()!=cur.keys() or any(not torch.equal(old[k],cur[k]) for k in old):
                raise ValueError("Different frozen anchor in source audit")
        heads[key]=model.head.cuda()
    return parent.cuda(),heads


def generator(side,index):
    return torch.Generator(device="cuda").manual_seed(SEED+100*b.SIDES.index(side)+index)


@torch.no_grad()
def batch(side,nets,inputs,ref,exact,project,rng):
    parent,heads=nets
    x,y,s=inputs
    def readout(u):
        return b.forward(ref,exact(u),side)[0]
    teacher=readout(x)
    label=teacher.argmax(1)
    goal=alignment(side,s,x)
    stable=parent.baseline(s)
    draws=[y,s+torch.randn(y.shape,device=y.device,dtype=y.dtype,generator=rng)*energy(y-s).sqrt()[:,None]]
    rows=[]
    for v in draws:
        raw=readout(v)
        z,a,c=parent.baseline(v,estimate=True)
        features=basis(v,z,a.mean(0),c.mean(0))
        base=readout(z)
        mr=margin(raw,label)
        mz=margin(base,label)
        mt=margin(teacher,label).clamp(0.,3.)
        keep=(mr>0)|(mz>0)
        aim=torch.where(keep,torch.minimum(torch.maximum(mr,mz).relu(),mt),mt)
        with torch.enable_grad():
            u=z.detach().requires_grad_(True)
            proxy=b.forward(ref,project(u),side)[0]
            gap=margin(proxy,label)
            jac=torch.autograd.grad(gap.sum(),u)[0]
        step=target_step(z,jac,(aim-gap.detach()).relu(),goal)
        kinds=2*(mr>0).long()+(mz>0).long()
        changes={k:rms(z)*head(features) for k,head in heads.items()}
        rows.append((z,base,jac,step,kinds,changes,proxy.detach()))
    for d,(z,base,jac,step,kind,changes,proxy) in enumerate(rows):
        other=rows[1-d]
        active=norm(step).flatten()>1.e-12
        pair=active&(norm(other[3]).flatten()>1.e-12)
        masks=dict(all=torch.ones_like(active),active=active,both_active=pair,
                   neither=kind==0,prior_only=kind==1,raw_only=kind==2,both=kind==3,
                   switch=(kind==0)^(other[4]==0))
        iid=torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=rng)
        actions=dict(local=step,half=.5*step,double=2*step,reverse=-step,
                     twin=shaped(other[3],step),random=shaped(iid,step),
                     oracle=stable-z,oracle_matched=shaped(stable-z,step))
        for k,value in changes.items():
            actions[k]=value
            actions[k+"_matched"]=shaped(value,step)
        records=[]
        for name,change in actions.items():
            out=readout(z+change)
            records.append(effects(out,base,label,change,jac,z))
        # Only the aggregate counts and sums leave the source-only worker.
        diagnostics=torch.stack((norm(jac).flatten(),(proxy.argmax(1)!=base.argmax(1)).float(),
                      (kind!=other[4]).float(),active.float()),1)
        data=torch.cat((torch.stack(records,1).flatten(1),diagnostics),1)
        if not data.isfinite().all():
            raise FloatingPointError("Invalid source direction experiment")
        membership=torch.stack(list(masks.values())).double()
        counts=membership.sum(1,True)
        yield list(actions),list(masks),torch.cat((counts,membership@data.double()),1)


def run(stage,side):
    if side not in b.SIDES or stage not in ("smoke",*SCENES):
        raise ValueError("Held source scenes only")
    smoke=stage=="smoke"
    scene=SCENES[0] if smoke else stage
    nets=states(side)
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    x=x/rms(x)
    data=np.load(b.source_parent(side)/"R0"/(scene+".npy"),mmap_mode="r",allow_pickle=False)
    if len(x)!=300 or data.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
        raise ValueError("Wrong R0 source panel")
    total=[0.,0.]
    rng=generator(side,SCENES.index(scene))
    for start in range(0,1 if smoke else len(x),24):
        sl=slice(start,start+24)
        observations=x[sl],b.tensor(data[sl,0]),b.tensor(data[sl,1])
        for d,(actions,masks,block) in enumerate(batch(side,nets,observations,ref,exact,project,rng)):
            total[d]=total[d]+block
        if start%96==0 or start+24>=len(x):
            print("SOURCE_DIRECTIONS",side,scene,min(len(x),start+24),flush=True)
    guard.end_reader(ref)
    if smoke:
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    results=[]
    for d,table in enumerate(total):
        for mask,row in zip(masks,table.cpu().tolist(),strict=True):
            n,*rest=row
            if mask=="all" and n!=300:
                raise ValueError("Incomplete held source")
            for i,arm in enumerate(actions):
                before,after,fix,harm,delta,cosine,relative,linear=rest[8*i:8*i+8]
                if after-before!=fix-harm:
                    raise ValueError("Inconsistent corrections")
                if d==0 and arm in ARMS and mask=="all":
                    src=b.read(b.RUNS/fixed.RUN/side/arm/"receiver.json")[scene]
                    if (before,after)!=(src["prior"]["agree"],src["full"]["agree"]):
                        raise ValueError("Original held readout differs from frozen scores")
                results.append(dict(side=side,scene=scene,draw=d,stratum=mask,arm=arm,n=int(n),
                      before=int(before),after=int(after),fix=int(fix),harm=int(harm),
                      delta=delta,cosine=cosine,relative=relative,linear=linear,
                      jac=rest[-4],proxy_mismatch=int(rest[-3]),group_change=int(rest[-2]),active=int(rest[-1])))
    b.save(b.RUNS/RUN/side/(scene+".json"),results)


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
