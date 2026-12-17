"""Source U only. Isolate availability, sign, scale, selection and prior preservation."""
import sys
import numpy as np
import torch
import bindings as b
import multi_direction_run as fitted
from multi_direction import Recovery,ARMS,K,config,select,rms
from identity_direction import generator,SCENES
from action_value_run import assemble
from fit import policy,load
from frozen_guide_run import FrozenStudy
from predict import decide

RUN="20261218-phase1-iq-direction-access-wisig-lora-m12-r104"
LEADS=ARMS[::4]


def states(side):
    lib=assemble(side)
    models={}
    for key in LEADS:
        dest=b.RUNS/fitted.RUN/side/key
        m=b.read(dest/"frozen.json")
        if any(m[k]!=v for k,v in fitted.metadata(side,key).items()):
            raise ValueError("Wrong dataset, prior, head or training contract")
        model=load(dest/"final.pt",Recovery(key,b.N[side]))
        for old,new in ((lib.base,model.base),(lib.dsp,model.dsp)):
            base,cur=old.state_dict(),new.state_dict()
            if base.keys()!=cur.keys() or any(not torch.equal(base[k],cur[k]) for k in base):
                raise ValueError("Signal transform or prior differs")
        model.base=lib.base
        model.dsp=lib.dsp
        models[key]=model.eval().requires_grad_(False)
    return lib.cuda(),{key:net.cuda() for key,net in models.items()}


def decisions(prior,old,grid,gated,mixed,chosen):
    """The last axis of grid is (-1,.5,1,2). 'any' counts unions, never deployment."""
    if grid.shape!=(len(prior),K,4) or gated.shape!=(len(prior),K):
        raise ValueError("Invalid candidate order")
    rows=torch.arange(len(prior),device=prior.device)
    available=grid.flatten(1).any(1)
    positive=grid[:,:,1:].flatten(1).any(1)
    full=grid[:,:,2].any(1)
    free=gated.any(1)
    hit=gated[rows,chosen]
    single=grid[rows,chosen]
    missed=~prior
    novel=missed&available&~old
    return dict(n=torch.ones_like(prior),miss=missed,old=missed&old,any_grid=missed&available,
        new_only=novel,positive=missed&positive,reverse_required=missed&available&~positive,
        full=missed&full,step_required=missed&positive&~full,
        routed_grid=missed&single.any(1),routed_full=missed&single[:,2],
        at_gate=missed&free,winner_fix=missed&hit,winner_harm=prior&~hit,
        route_gap=missed&free&~hit,mix_fix=missed&mixed,mix_harm=prior&~mixed,
        new_mix=novel&mixed,new_winner=novel&hit,new_gate=novel&free,
        new_route=novel&single.any(1),mix_outside=missed&mixed&~available,
        all_risky=prior&~free,avoidable_mix=prior&~mixed&free,
        forced_miss=missed&available&~free,gate_only=missed&free&~available)


def twins(a,b):
    left,right=a[0],b[0]
    p,q=a[1],b[1]
    fa,fb=left.flatten(1),right.flatten(1)
    any_a,any_b=fa.any(1),fb.any(1)
    diff=~p&~q&any_a&any_b&~(fa&fb).any(1)
    mismatch=~p&~q&any_a&any_b
    return dict(both_possible=mismatch,no_common=diff,
        no_common_expert=mismatch&~(left.any(2)&right.any(2)).any(1),
        no_common_scale=mismatch&~(left.any(1)&right.any(1)).any(1),
        reverse_effect=(p^q)&((fa&~fb&~p[:,None])|(fb&~fa&~q[:,None])).any(1),
        changed_route=a[2]!=b[2],changed_prior=p!=q)


@torch.no_grad()
def observe(y,label,lib,models,ref,exact,side):
    def hits(t):
        values=torch.cat([decide(ref,exact(v),side) for v in t.flatten(0,1).split(100)])
        return values.reshape(len(y),-1)==label[:,None]
    z,prev,_=lib(y)
    prior=decide(ref,exact(z),side)==label
    old=hits(z[:,None]+prev).any(1)
    result={}
    for key,model in models.items():
        u,d,p,size,w=model.proposals(y)
        torch.testing.assert_close(u,z,atol=.0005,rtol=.0005)
        grid=hits(fitted.candidates(z,d,size)).reshape(len(y),K,4)
        eye=torch.eye(K,device=y.device)
        fixed=torch.stack([select("mixture",z,d,p,size,e.expand_as(w)) for e in eye],1)
        gated=hits(fixed)
        chosen=w.argmax(1)
        mixed=decide(ref,exact(select("mixture",z,d,p,size,w)),side)==label
        result[key]=(grid,prior,chosen,decisions(prior,old,grid,gated,mixed,chosen))
    return result


def add(row,values):
    for k,v in values.items():
        row[k]=row.get(k,0)+v.long().sum()


@torch.no_grad()
def run(stage,side):
    if side not in b.SIDES or stage not in ("smoke",*SCENES):
        raise ValueError("Only frozen held source scenarios")
    smoke=stage=="smoke"
    scene=SCENES[0] if smoke else stage
    lib,models=states(side)
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    x=x/rms(x)
    data=np.load(b.source_parent(side)/"R0"/(scene+".npy"),mmap_mode="r",allow_pickle=False)
    if len(x)!=300 or data.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
        raise ValueError("Wrong R0 source geometry")
    totals={(key,draw):{} for key in LEADS for draw in ("original","redrawn","pair")}
    gen=generator(side,SCENES.index(scene))
    for start in range(0,1 if smoke else 300,20):
        sl=slice(start,start+20)
        label=decide(ref,exact(x[sl]),side)
        y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
        redraw=s+torch.randn(y.shape,device=y.device,dtype=y.dtype,generator=gen)*(y-s).abs().square().mean(1,True).sqrt()
        a=observe(y,label,lib,models,ref,exact,side)
        c=observe(redraw,label,lib,models,ref,exact,side)
        for key in LEADS:
            add(totals[key,"original"],a[key][-1])
            add(totals[key,"redrawn"],c[key][-1])
            add(totals[key,"pair"],twins(a[key],c[key]))
        if start%100==0 or start==280:
            print("ACCESS",side,scene,start+20,flush=True)
    guard.end_reader(ref)
    if smoke:
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    rows=[]
    for (key,draw),metrics in totals.items():
        rec={k:int(v.item()) for k,v in metrics.items()}
        if draw!="pair" and (rec["n"]!=300 or
                rec["any_grid"]!=rec["full"]+rec["step_required"]+rec["reverse_required"] or
                rec["at_gate"]!=rec["winner_fix"]+rec["route_gap"]):
            raise ValueError("Nonpartition of observed choices")
        if draw=="original":
            root=b.RUNS/fitted.RUN/side/key
            base=b.read(root/"receiver.json")[scene]
            actual=b.read(root/"ablation.json")["views"][scene]["full"]
            for name,field in [("miss","miss"),("old","old_possible"),("any_grid","new_possible"),
                               ("new_only","new_only")]:
                if rec[name]!=base[field]:
                    raise ValueError("Source agreement count differs: "+key+" "+name)
            if (rec["mix_fix"],rec["mix_harm"])!=(actual["fix_prior"],actual["harm_prior"]):
                raise ValueError("Unexpected source readout: "+key)
        rows.append(dict(side=side,scene=scene,draw=draw,lead=key,**rec))
    b.save(b.RUNS/RUN/side/(scene+".json"),rows)


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
