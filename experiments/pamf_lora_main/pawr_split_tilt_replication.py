"""Fixed minus-quarter rule on a disjoint historical U panel, three channel draws per environment."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import pawr_split_innovation_tilt as t

r,u,f,p,q,weak=t.r,t.u,t.f,t.p,t.q,t.weak
SEED=2026122103
TAG="PAWR_TILT_REPLICATION"
PRIMARY="negative"
REPEATS=3
# Preserve exact column order in the frozen 2093 waveform generator.
KEYS=("guard","positive","negative","peer_only","self_natural","peer_natural","solo_d","solo_g")
SLOTS=(0,1,2,8,11,12,17,18)


def panels(project,side):
    *_,groups=weak.roles(project,side)
    used={int(k) for role in u.held_groups(project,side) for bank,rows,_ in role
          for k in bank["physical_u_rows"][rows].tolist()}
    if len(used)!=5400 or len(groups)!=(6 if side=="wisig" else 2):
        raise ValueError("Unexpected historical panel count")
    for bank,rows in groups:
        keys=set(bank["physical_u_rows"][rows].tolist())
        if len(keys)!=450 or keys&used:
            raise ValueError("Replication overlaps the main historical panels")
        used.update(keys)
    return groups


def draw_views(project,side,bank,rows,index,*,start_draw=0):
    api=q.prior.prev.replay
    names=q.dual.bench.SCENES
    clean=bank["clean"][rows.tolist()]
    yield clean
    sim=(api.archive_channel(project/"releases"/api.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py")
         if side=="wisig" else None)
    # Keep severity assignment constant for the three draws on a given packet.
    order=np.random.default_rng(SEED+index).permutation(np.tile(np.arange(3),len(rows)//3))
    for draw in range(start_draw,start_draw+REPEATS):
        for k in (1,4):
            batch=[]
            for i,row in enumerate(rows.tolist()):
                x=np.asarray(clean[i].tolist(),dtype=np.complex64)
                session="source-u-"+str(int(bank["source_group_rows"][row]))
                physical=int(bank["physical_u_rows"][row])
                name=names[k+order[i]]
                if side=="wisig":
                    y,_=api.replay_wisig(x,session,"fit",f"tilt-{SEED}-{draw}-{physical}",name,sim)
                else:
                    y,_=api.replay_lora(x,session,210300000+1000000*draw+physical,name)
                batch.append(np.asarray(y,dtype=np.complex64))
            yield q.dual.io.arr_tensor(np.stack(batch),"cpu")


def compare(a,b):
    delta=a.to(torch.int32)-b.to(torch.int32)
    change=delta.sum(0)
    hist=torch.bincount(change+2*REPEATS,minlength=4*REPEATS+1)
    return dict(delta=int(change.sum()),recover=int((delta>0).sum()),harm=int((delta<0).sum()),hist=hist.tolist())


def report(panes,side):
    base,idx,res,allow,use,peer,missing=(torch.stack(z) for z in zip(*panes,strict=True))
    d,g,pawr,prior=base.unbind(2)
    native=d if side=="wisig" else g
    actions=dict(zip(KEYS,res.unbind(2),strict=True))
    main=actions[PRIMARY]
    guard=actions["guard"]
    def row(z):
        return dict(count=int(z.sum()),native=compare(z,native),pawr=compare(z,pawr),
                    prior=compare(z,prior),guard=compare(z,guard))
    def drop(first,second,match=False):
        output=[]
        for b in (0,1):
            other=torch.where(idx==b,actions[second],actions[first])
            output.append(compare(main,torch.where(missing,main,other) if match else other))
        return output
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
                prior=int(prior.sum()),guard=int(guard.sum()),low=int((~allow).sum()),writes=int(use.sum()),
                peer=int(peer.sum()),usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
                unmatched=int(missing.sum()),exclusive=int((main&~guard&~actions["peer_only"]&~missing).sum()),
                variants={k:row(v) for k,v in actions.items()},
                natural=drop("self_natural","peer_natural"),matched=drop("guard","peer_only",True),
                donor=[compare(main,torch.where(idx!=b,guard,main)) for b in (0,1)],
                whole=[compare(main,actions["solo_g"]),compare(main,actions["solo_d"])])


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,previous,models,weights,reader,control,batch):
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panels=[]
    for view,signals in enumerate(draw_views(project,side,bank,rows,index)):
        if view==0:
            reference=torch.cat([reader(x.cuda()).argmax(1) for x in signals.split(batch)])
        chunks=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            data,idx,prior,table,use,peer,missing=t.predict(y,stack,gate,parent,frame,previous,models,weights)
            baseline=q.compact.forward(*control,y)
            base=torch.cat((data["raw"],baseline[:,None],prior[:,None]),1)
            score=q.study.classified(reader,base,batch,classes).argmax(2)
            enabled=data["eligible"]
            result=torch.empty((len(y),len(SLOTS)),device=y.device,dtype=score.dtype)
            if bool((~enabled).any()):
                result[~enabled]=reader(y[~enabled]).argmax(1)[:,None]
            if bool(enabled.any()):
                result[enabled]=q.study.classified(reader,table[enabled][:,list(SLOTS)],batch,classes).argmax(2)
            target=reference[i:i+len(y),None]
            chunks.append(tuple(a.cpu() for a in (score==target,idx,result==target,enabled,use,peer,missing)))
        panels.append(t.n.j.pack(chunks))
        print(TAG+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*REPEATS:
        raise ValueError("Channel replay did not finish")
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {k:report(rows,side) for k,rows in cuts.items()}


@torch.no_grad()
def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=p.s.parent_models(project,side)
    weights=t.locked(project,side)
    parent=f.load_parent(project,side)
    previous=r.load_actions(project,side)
    models=p.comparator(project,side)
    y=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    _,_,_,w,_,_,_=t.predict(y,stack,gate,parent,frame,previous,models,weights)
    if w.shape[1]!=19 or t.FORMS[:3]!=KEYS[:3] or t.DIRECTIONS[:2]!=(.25,-.25):
        raise ValueError("Incompatible parent waveform layout")
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    groups=panels(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    batch=48 if side=="wisig" else 24
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,previous,models,weights,reader,control,batch)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=t.PARENT,train=0,seed=SEED,primary=PRIMARY,
        hold=[450]*len(groups),draws=REPEATS,panels=summaries,elapsed_seconds=time.perf_counter()-started,
        claim="Historical 1943 U panels, disjoint from 1963 and 1993, new draws. Fixed negative quarter."))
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
        raise FileExistsError("Existing replication response outputs")
    run(args.project,args.side,out)
