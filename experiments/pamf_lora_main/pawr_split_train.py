"""Independently fit, freeze, and evaluate ranking and adoption on single-source data."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import pawr_split_policy as policy


audit, model = policy.audit, policy.base
study, dual, prior, previous = audit.study, audit.dual, audit.prior, audit.previous
compact=study.compact
SEED, GROUP_SEED, PANEL_SEED = 2026121349, 2026121351, 2026121353
RANK_STEPS, GATE_STEPS=1800,900
SCENES, PANELS, BASE=audit.SCENES,audit.PANELS,audit.BASE


def partitions(bank,base,hold):
    raw=bank["source_group_rows"]
    groups=np.asarray(raw.tolist() if torch.is_tensor(raw) else raw)
    extra_fit,extra_cal=previous.expanded_partitions(bank,base,hold)
    used=np.unique(np.concatenate((extra_fit,extra_cal,hold)))
    keys=np.unique(groups)
    rng=np.random.default_rng(GROUP_SEED)
    gates,cal=[],[]
    for key in keys:
        available=np.setdiff1d(np.flatnonzero(groups==key),used,assume_unique=True)
        draw=rng.choice(available,600//len(keys),replace=False)
        n=360//len(keys)
        gates.append(draw[:n])
        cal.append(draw[n:])
    gate,cut=np.concatenate(gates),np.concatenate(cal)
    if (len(base),len(gate),len(cut))!=(720,360,240) or len(np.unique(np.concatenate((base,gate,cut))))!=1320:
        raise ValueError("Rank, adoption, and calibration require disjoint single-source sets")
    return base,gate,cut


@torch.no_grad()
def cache(project,side,paths,parent,teacher,bank,rows,batch,keep_iq=False):
    cls=dual.identity.CLASSES_PER_SIDE[side]
    cl=torch.cat([teacher(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)])
    records=[]
    for view,iq in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=iq[i:i+batch].cuda()
            c,_,x,p,_,ref=model.observe(y,paths,parent)
            logits=study.classified(teacher,c,batch,cls)
            h,d,m,conf=policy.targets(cl[i:i+batch],logits,ref)
            if not all(bool(t.isfinite().all()) for t in (x,p,conf,m)):
                raise ValueError("Nonfinite features or local teacher evidence")
            q=(x.cpu(),p.cpu(),ref.cpu(),h.cpu(),d.cpu(),m.cpu(),conf.cpu())
            records.append((*q,c.cpu()) if keep_iq else q)
        print("PAWR_SPLIT_U_CACHE",side,view,len(rows),flush=True)
    return tuple(torch.cat(a) for a in zip(*records,strict=True))


def fit_rank(legacy,data,side,guarded):
    x,p,ref,hit,harm,margin,conf=data
    event=hit.long()-hit.gather(1,ref[:,None]).long()
    rare,weights=previous.sample_weights(event)
    torch.manual_seed(SEED)
    g=torch.Generator().manual_seed(SEED)
    net=policy.init_ranker(legacy).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    for step in range(1,RANK_STEPS+1):
        ix=torch.randint(len(x),(32 if len(rare) else 48,),generator=g)
        if len(rare):
            ix=torch.cat((ix,rare[torch.randint(len(rare),(16,),generator=g)]))
        z=net(x[ix].cuda(),p[ix].cuda())
        loss=policy.rank_loss(z,hit[ix].cuda(),harm[ix].cuda(),margin[ix].cuda(),(conf*weights)[ix].cuda(),guarded)
        grad=dual.step_update(loss,opt,list(net.parameters()))
        opt.step()
        if step in (1,600,1200,RANK_STEPS):
            print("PAWR_SPLIT_RANK_FIT",side,guarded,step,float(loss.detach()),float(grad),flush=True)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def proposals(rankers,data,batch):
    x,p,ref,hit,_,_,conf,c=data
    packs=[]
    arange=torch.arange(len(x))
    for i in range(0,len(x),batch):
        sl=slice(i,i+batch)
        ix=ref[sl].cuda()
        a,b=x[sl].cuda(),p[sl].cuda()
        rank=policy.rank(*rankers,a,b,ix)
        waves=c[sl].cuda()
        preds=[prior.prev.route.minimum(-v,waves) for v in rank]
        f=torch.stack([policy.feature(v,a,b,k,ix) for v,k in zip(rank,preds,strict=True)],1)
        vs=torch.stack([v.gather(1,k[:,None]).squeeze(1) for v,k in zip(rank,preds,strict=True)],1)
        picks=torch.stack(preds,1).cpu()
        good=hit[arange[sl,None],picks]
        ref_hit=hit[arange[sl],ref[sl]][:,None]
        packs.append((f.cpu(),vs.cpu(),good.long()-ref_hit.long(),conf[sl]))
    return tuple(torch.cat(a) for a in zip(*packs,strict=True))


def fit_gates(data,side):
    f,_,target,conf=data
    out=[]
    for k,name in enumerate(policy.RANKERS):
        torch.manual_seed(SEED)
        g=torch.Generator().manual_seed(SEED)
        gate=policy.Adoption().cuda()
        opt=torch.optim.AdamW(gate.parameters(),lr=.0004,weight_decay=.001)
        for step in range(1,GATE_STEPS+1):
            ix=torch.randint(len(f),(64,),generator=g)
            z=gate(f[ix,k].cuda())
            loss=policy.gate_loss(z,target[ix,k].cuda(),conf[ix].cuda())
            grad=dual.step_update(loss,opt,list(gate.parameters()))
            opt.step()
            if step in (1,450,GATE_STEPS):
                print("PAWR_SPLIT_GATE_FIT",side,name,step,float(loss.detach()),float(grad),flush=True)
        out.append(gate.eval().requires_grad_(False))
    return tuple(out)


@torch.no_grad()
def cutoffs(gates,data,clean,batch):
    f,rank_score,events,_=data
    score=[]
    for k,gate in enumerate(gates):
        values=torch.cat([policy.gate_value(gate(x.cuda())).cpu() for x in f[:,k].split(batch)])
        score.extend((rank_score[:,k],values))
    score=torch.stack(score,1)
    cuts=policy.thresholds(score,clean)
    profile={}
    for j,key in enumerate(policy.RULES):
        for t,rate in enumerate(policy.RATES):
            selected=score[:,j]>cuts[j,t]
            e=events[:,j//2]
            profile[f"{key}_{rate:.2f}"]=dict(edits=int(selected[clean:].sum()),
                gain=int(((e[clean:]>0)&selected[clean:]).sum()),
                harm=int(((e[clean:]<0)&selected[clean:]).sum()),
                clean_edits=int(selected[:clean].sum()),
                clean_harm=int(((e[:clean]<0)&selected[:clean]).sum()))
    return cuts,profile


def fit(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    legacy,_=previous.models(project/"runs"/audit.CONTINUATION/side,side)[2]
    bank,b,h=compact.source(project,side)
    rank_u,gate_u,cal_u=partitions(bank,b,h)
    x=cache(project,side,paths,parent,teacher,bank,rank_u,batch)
    rankers=(legacy,fit_rank(legacy,x,side,False),fit_rank(legacy,x,side,True))
    del x
    gate_data=proposals(rankers,cache(project,side,paths,parent,teacher,bank,gate_u,batch,True),batch)
    gates=fit_gates(gate_data,side)
    cal=proposals(rankers,cache(project,side,paths,parent,teacher,bank,cal_u,batch,True),batch)
    threshold,profiles=cutoffs(gates,cal,len(cal_u),batch)
    source_support={key:dict(gain=int((gate_data[2][:,i]>0).sum()),harm=int((gate_data[2][:,i]<0).sum()))
                    for i,key in enumerate(policy.RANKERS)}
    compact.save(out/"split.pt",dict(side=side,parent=audit.CONTINUATION,candidates=audit.CANDIDATES,names=policy.RULES,
          rank=[m.state_dict() for m in rankers],gate=[m.state_dict() for m in gates],threshold=threshold))
    dual.bench.write_json(out/"fit.json",dict(side=side,rank_packets=len(rank_u),gate_packets=len(gate_u),
         calibration_packets=len(cal_u),gate_support=source_support,calibration=profiles,seconds=time.perf_counter()-start))
    print("PAWR_SPLIT_POLICY_FROZEN",side,profiles,flush=True)


def prepare(project,side,out):
    roots=project/"runs"
    used=(roots/previous.old.ORACLE_RUN/side/"fresh",
          roots/previous.previous/side/"hold0",roots/previous.previous/side/"hold1",
          roots/audit.CONTINUATION/side/"hold0",roots/audit.CONTINUATION/side/"hold1",
          roots/audit.FOCUSED/side/"hold0",roots/audit.FOCUSED/side/"hold1")
    study.prepare_panel(project,side,out/"hold0",PANEL_SEED,used)
    study.prepare_panel(project,side,out/"hold1",PANEL_SEED+2,(*used,out/"hold0"))
    print("PAWR_SPLIT_HELD_READY",side,flush=True)


def load(out,side):
    cfg=torch.load(out/"split.pt",map_location="cpu",weights_only=True)
    if (cfg["side"]!=side or cfg["parent"]!=audit.CONTINUATION or tuple(cfg["candidates"])!=audit.CANDIDATES
            or tuple(cfg["names"])!=policy.RULES or cfg["threshold"].shape!=(len(policy.RULES),len(policy.RATES))
            or not bool(cfg["threshold"].isfinite().all()) or len(cfg["rank"])!=3 or len(cfg["gate"])!=3):
        raise ValueError("Frozen model must match side and exact candidate library")
    rankers=[]
    gates=[]
    for a,b in zip(cfg["rank"],cfg["gate"],strict=True):
        r=model.Reader(True).cuda().eval().requires_grad_(False)
        g=policy.Adoption().cuda().eval().requires_grad_(False)
        r.load_state_dict(a,strict=True)
        g.load_state_dict(b,strict=True)
        rankers.append(r)
        gates.append(g)
    return tuple(rankers),tuple(gates),cfg["threshold"].cuda()


@torch.no_grad()
def predict(project,side,out,name,batch):
    rankers,gates,cut=load(out,side)
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    native,amp,dose,lim=compact.teacher(project,side)
    folder,ids,rx,day,_=study.panel(project,side,out,name)
    cls=dual.identity.CLASSES_PER_SIDE[side]
    all_rows=[]
    for view in SCENES:
        raw=audit.wave_view(folder,side,view,ids,rx,day)
        rows=[]
        for i in range(0,len(ids),batch):
            y=dual.io.arr_tensor(raw[i:i+batch],"cuda:0")
            c,_,x,p,_,ref=model.observe(y,paths,parent)
            value,picked=policy.choices(policy.rank(*rankers,x,p,ref),gates,c,x,p,ref)
            slots=torch.cat((torch.full_like(ref,0 if side=="wisig" else 1)[:,None],ref[:,None],picked),1)
            ids_b=torch.arange(len(y),device=y.device)[:,None]
            logits=study.classified(reader,c[ids_b,slots],batch,cls).argmax(2)
            fixed=reader(compact.forward(native,amp,dose,lim,y).contiguous()).argmax(1)
            baseline=torch.stack((logits[:,0],fixed,logits[:,1]),1)
            top=logits[:,2:]
            selected=(value[:,:,None]>cut).flatten(1)
            if not bool(value.isfinite().all()):
                raise ValueError("Nonfinite ranking or adoption utility")
            rows.append(tuple(np.asarray(t.T.tolist(),dtype=dtype) for t,dtype in
                        ((baseline,np.int16),(top,np.int16),(value,np.float32),(selected,bool),(picked,np.int8))))
        all_rows.append(tuple(np.concatenate(t,axis=-1) for t in zip(*rows,strict=True)))
        print("PAWR_SPLIT_PREDICTED",side,name,view,flush=True)
    baseline,top,value,selected,picked=(np.stack(t) for t in zip(*all_rows,strict=True))
    dual.bench.save_npz(out/f"{name}-policy.npz",side=side,panel=name,ids=ids,rx=rx,day=day,views=SCENES,
        methods=policy.RULES,variants=policy.VARIANTS,baselines=baseline,top=top,score=value,adopt=selected,picked=picked)
    print("PAWR_SPLIT_POLICY_PREDICTIONS_FROZEN",side,name,flush=True)


def stats(base,top,value,adopt,picked,rx):
    ref=base[:,2]
    mask=np.ones_like(ref[1:])
    paired=dual.packet.pair_summary
    labels={k:base[:,i].sum(1).tolist() for i,k in enumerate(BASE)}
    rates={}
    for i,key in enumerate(policy.RULES):
        q=top[:,i//2]
        rates[key]=previous.audit.coverage(value[1:,i],q[1:],ref[1:],rx)
    cases={}
    for i,key in enumerate(policy.VARIANTS):
        j=i//(len(policy.CHANNELS)*len(policy.RATES))
        q=top[:,j]
        k=picked[:,j]
        use=adopt[:,i]
        final=np.where(use,q,ref)
        row=dict(correct=final.sum(1).tolist(),selected=int(use[1:].sum()),changed_clean=int(use[0].sum()))
        for ix,base_name in enumerate(BASE):
            row[base_name]=paired(final[1:],base[1:,ix],mask,rx)
        actions=dict(dura_endpoint=k==0,gain_endpoint=k==1,
                     aligned_from_dura=(k>=2)&(k%2==0),aligned_from_gain=(k>=2)&(k%2==1))
        row["origin"]={}
        for label,support in actions.items():
            m=(use&support)[1:]
            row["origin"][label]=dict(n=int(m.sum()),gain=int((m&q[1:]&~ref[1:]).sum()),
                                                harm=int((m&~q[1:]&ref[1:]).sum()))
        cases[key]=row
    return dict(baselines=labels,coverage=rates,policies=cases)


def score(project,side,out):
    frozen=[]
    for name in PANELS:
        _,ids,rx,day,_=study.panel(project,side,out,name)
        d=dual.bench.load_npz(out/f"{name}-policy.npz")
        b,t,v,a,k=(d[key] for key in ("baselines","top","score","adopt","picked"))
        if (str(d["side"])!=side or str(d["panel"])!=name or tuple(d["views"])!=SCENES
                or tuple(d["methods"])!=policy.RULES or tuple(d["variants"])!=policy.VARIANTS
                or b.shape!=(7,3,len(ids)) or t.shape!=b.shape or k.shape!=b.shape
                or v.shape!=(7,len(policy.RULES),len(ids)) or a.shape!=(7,len(policy.VARIANTS),len(ids))
                or not np.isfinite(v).all() or k.min()<0 or k.max()>=len(audit.CANDIDATES)
                or min(b.min(),t.min())<0 or max(b.max(),t.max())>=dual.identity.CLASSES_PER_SIDE[side]
                or any(not np.array_equal(d[key],val) for key,val in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Complete fixed policy predictions required for truth-last")
        if frozen and np.intersect1d(ids,frozen[0][0]).size:
            raise ValueError("Policy source panels overlap")
        frozen.append((ids,rx,b,t,v,a,k))
    joined=[]
    parts={}
    for name,(ids,rx,b,t,v,a,k) in zip(PANELS,frozen,strict=True):
        truth=dual.identity.source_truth(project,side,ids,rx)
        row=(b==truth[None,None,:],t==truth[None,None,:],v,a,k,rx)
        joined.append(row)
        parts[name]=stats(*row)
    full=stats(*(np.concatenate(t,axis=-1) for t in zip(*joined,strict=True)))
    gate={}
    for name,row in full["policies"].items():
        gate[name]=all(row[key]["ci95_pp"][0]>0 and
            all(r["policies"][name][key]["net"]>0 and r["policies"][name]["selected"]>0 and
                r["policies"][name]["correct"][0]>=r["baselines"][key][0] for r in parts.values()) for key in BASE[:2])
    dual.bench.write_json(out/"scores.json",dict(side=side,views=SCENES,combined=full,panels=parts,formal=gate))
    print("PAWR_SPLIT_TRAIN_TRUTH_LAST",side,gate,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","prepare","predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.side
    if a.stage=="fit":
        fit(a.project,a.side,out,a.batch)
    elif a.stage=="prepare":
        prepare(a.project,a.side,out)
    elif a.stage=="score":
        score(a.project,a.side,out)
    elif a.panel:
        predict(a.project,a.side,out,a.panel,a.batch)
    else:
        p.error("prediction requires a panel")


if __name__=="__main__":
    main()
