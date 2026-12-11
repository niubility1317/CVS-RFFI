"""Fit consistency-aware, single-source PAWR selectors after the frozen audit."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import pawr_consistency as model
from . import pawr_consistency_audit as audit


old, study, previous = model.previous, model.study, audit.PARENT_RUN
dual, compact, prior = study.dual, study.compact, study.prior
SCENES = study.SCENES
SEED, PANEL_SEED, STEPS = 2026121309, 2026121311, 1600
PANELS = ("hold0","hold1")
NAMES = ("native","fixed_pawr","parent",*model.MODES)


@torch.no_grad()
def cache(project,side,paths,parent,reader,bank,rows,batch,keep_iq=False):
    classes=dual.identity.CLASSES_PER_SIDE[side]
    clean=torch.cat([reader(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)])
    result=[]
    for view,received in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=received[i:i+batch].cuda()
            c,_,x,h,_,idx=model.observe(y,paths,parent)
            logits=study.classified(reader,c,batch,classes)
            target,_,conf=old.payoff(clean[i:i+batch],logits,idx)
            if not bool(x.isfinite().all() and h.isfinite().all() and conf.isfinite().all()):
                raise ValueError("Invalid source-only physical or teacher feature")
            item=(x.cpu(),h.cpu(),target.cpu(),conf.cpu(),idx.cpu())
            result.append((*item,c.cpu()) if keep_iq else item)
        print("PAWR_CONSISTENCY_SOURCE_CACHE",side,view,len(rows),flush=True)
    return tuple(torch.cat(v) for v in zip(*result,strict=True))


def sample_weights(events):
    repairable=(events>0).any(1)
    rare=torch.where(repairable)[0]
    prob=torch.full((len(events),),2/(3*len(events)))
    if len(rare):
        prob[rare]+=1/(3*len(rare))
    else:
        prob.fill_(1/len(events))
    return rare,(len(events)*prob).reciprocal()


def calibrate(score,events,clean_n):
    winner=(0.,0,2.)
    counts=dict(gained=0,lost=0,coverage=0,clean_edits=0)
    candidate_thresholds=0
    for cut in torch.unique(score,sorted=True):
        t=float(torch.nextafter(cut,cut.new_tensor(-torch.inf)))
        use=score>t
        edits=int(use[clean_n:].sum())
        if edits==0 or edits>.10*(len(score)-clean_n):
            continue
        gained=int(((events[clean_n:]>0)&use[clean_n:]).sum())
        lost=int(((events[clean_n:]<0)&use[clean_n:]).sum())
        if gained<2 or bool(((events[:clean_n]<0)&use[:clean_n]).any()):
            continue
        candidate_thresholds+=1
        key=(gained-1.25*lost,-edits,t)
        if key>winner:
            winner=key
            counts=dict(gained=gained,lost=lost,coverage=edits,clean_edits=int(use[:clean_n].sum()))
    return winner[-1],dict(counts,candidate_thresholds=candidate_thresholds,
                            max=float(score[clean_n:].max()),positive=int((score[clean_n:]>0).sum()))


def fit(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    bank,rows,hold=compact.source(project,side)
    if len(rows)!=720 or len(hold)!=120 or np.intersect1d(rows,hold).size:
        raise ValueError("Train and calibration must remain disjoint single-source U")
    x,ph,target,w,_=cache(project,side,paths,parent,teacher,bank,rows,batch)
    vx,vph,vt,_,vi,held_iq=cache(project,side,paths,parent,teacher,bank,hold,batch,keep_iq=True)
    rare,importance=sample_weights(target)
    profiles={}
    saved={}
    train_weights=w*importance
    for mode in model.MODES:
        torch.manual_seed(SEED)
        generator=torch.Generator().manual_seed(SEED)
        head=model.Reader(mode!="factorized").cuda()
        opt=torch.optim.AdamW(head.parameters(),lr=.00035,weight_decay=.001)
        for step in range(1,STEPS+1):
            ix=torch.randint(len(x),(32 if len(rare) else 48,),generator=generator)
            if len(rare):
                ix=torch.cat((ix,rare[torch.randint(len(rare),(16,),generator=generator)]))
            pred=head(x[ix].cuda(),ph[ix].cuda())
            loss=model.loss(pred,target[ix].cuda(),train_weights[ix].cuda(),mode=="ranked")
            norm=dual.step_update(loss,opt,list(head.parameters()))
            opt.step()
            if step in (1,400,800,1200,1600):
                print("PAWR_CONSISTENCY_FIT",side,mode,step,float(loss.detach()),float(norm),flush=True)
        head.eval().requires_grad_(False)
        with torch.no_grad():
            held=[]
            for f,p,i,c,t in zip(vx.split(batch),vph.split(batch),vi.split(batch),held_iq.split(batch),vt.split(batch),strict=True):
                score=model.merit(head(f.cuda(),p.cuda()),i.cuda())
                action=prior.prev.route.minimum(-score,c.cuda()).cpu()[:,None]
                held.append((score.cpu().gather(1,action).squeeze(1),t.gather(1,action).squeeze(1)))
        scores,outcomes=(torch.cat(a) for a in zip(*held,strict=True))
        cut,profile=calibrate(scores,outcomes,len(hold))
        profiles[mode]=dict(profile,cutoff=cut,parameters=sum(p.numel() for p in head.parameters()))
        saved[mode]=dict(state=head.state_dict(),cutoff=cut)
    compact.save(out/"consistency.pt",dict(side=side,candidate_order=model.ACTION_NAMES,parent=study.PARENT,
                 prior=previous,heads=saved,steps=STEPS))
    dual.bench.write_json(out/"train.json",dict(side=side,fit=len(rows),hold=len(hold),views=len(x),
        repairable_views=len(rare),gains=int((target>0).sum()),harms=int((target<0).sum()),
        seconds=time.perf_counter()-start,heads=profiles))
    print("PAWR_CONSISTENCY_POLICY_FROZEN",side,profiles,flush=True)


def prepare(project,side,out):
    oracle=project/"runs"/old.ORACLE_RUN/side/"fresh"
    prev=project/"runs"/previous/side
    used=(oracle,prev/"hold0",prev/"hold1")
    study.prepare_panel(project,side,out/"hold0",PANEL_SEED,used)
    study.prepare_panel(project,side,out/"hold1",PANEL_SEED+2,(*used,out/"hold0"))
    print("PAWR_CONSISTENCY_HELD_READY",side,flush=True)


def models(out,side):
    saved=torch.load(out/"consistency.pt",map_location="cpu",weights_only=True)
    if (saved["side"]!=side or saved["parent"]!=study.PARENT or saved["prior"]!=previous
            or saved["steps"]!=STEPS or tuple(saved["candidate_order"])!=model.ACTION_NAMES
            or tuple(saved["heads"])!=model.MODES):
        raise ValueError("Frozen selector has the wrong source or candidate contract")
    out=[]
    for mode in model.MODES:
        head=model.Reader(mode!="factorized").cuda().eval().requires_grad_(False)
        state=saved["heads"][mode]
        head.load_state_dict(state["state"],strict=True)
        if not np.isfinite(state["cutoff"]):
            raise ValueError("Nonfinite source cutoff")
        out.append((head,state["cutoff"]))
    return out


@torch.no_grad()
def predict(project,side,out,name,batch):
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    control,amp,dose,cap=compact.teacher(project,side)
    nets=models(out,side)
    folder,ids,rx,day,_=study.panel(project,side,out,name)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    results=[]
    for view in SCENES:
        wave=dual.bench.load_npz(folder/f"{view}.npz")
        if (str(wave["side"])!=side or str(wave["scene"])!=view or any(not np.array_equal(wave[k],v)
                for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Test raw input does not match its physical packet manifest")
        chunks=[]
        for i in range(0,len(ids),batch):
            y=dual.io.arr_tensor(wave["raw"][i:i+batch],"cuda:0")
            c,_,x,phy,_,ref=model.observe(y,paths,parent)
            z=[model.merit(h(x,phy),ref) for h,_ in nets]
            ranks=[prior.prev.route.minimum(-value,c) for value in z]
            best=torch.stack([value.gather(1,k[:,None]).squeeze(1) for value,k in zip(z,ranks,strict=True)],1)
            cls=torch.full_like(ref,0 if side=="wisig" else 1)
            fixed=reader(compact.forward(control,amp,dose,cap,y).contiguous()).argmax(1)
            slots=torch.stack((cls,ref,*ranks),1)
            idx=torch.arange(len(y),device=y.device)[:,None]
            pred=study.classified(reader,c[idx,slots],batch,classes).argmax(-1)
            thresholds=best.new_tensor([cap for _,cap in nets])
            apply=best>thresholds
            gated=torch.where(apply,pred[:,2:],pred[:,1:2])
            labels=torch.cat((pred[:,:1],fixed[:,None],pred[:,1:2],gated,pred[:,2:]),1)
            if not bool(best.isfinite().all()):
                raise ValueError("Nonfinite selector score")
            chunks.append((np.asarray(labels.T.tolist(),dtype=np.int16), np.asarray(best.T.tolist(),dtype=np.float32),
                           np.asarray(apply.T.tolist(),dtype=bool)))
        t=tuple(np.concatenate(x,axis=-1) for x in zip(*chunks,strict=True))
        results.append(t)
        print("PAWR_CONSISTENCY_PREDICTED",side,name,view,flush=True)
    p,v,actions=(np.stack(t) for t in zip(*results,strict=True))
    dual.bench.save_npz(out/f"{name}-predictions.npz",ids=ids,rx=rx,day=day,side=side,panel=name,views=SCENES,modes=NAMES,
                       predictions=p,merit=v,applied=actions)
    print("PAWR_CONSISTENCY_POLICY_PREDICTION_FROZEN",side,name,flush=True)


def summarize(correct,score,applied,rx):
    parent=correct[:,2]
    mask=np.ones_like(parent[1:],dtype=bool)
    data={}
    for j,name in enumerate(NAMES):
        y=correct[:,j]
        row=dict(correct=y.sum(-1).tolist())
        for k,baseline in enumerate(NAMES[:3]):
            row[baseline]=dual.packet.pair_summary(y[1:],correct[1:,k],mask,rx)
        if j>=3:
            k=j-3
            row["edits"]=int(applied[1:,k].sum())
            row["clean_edits"]=int(applied[0,k].sum())
            row["matched_coverage"]=audit.coverage(score[1:,k],correct[1:,len(NAMES)+k],parent[1:],rx)
        data[name]=row
    return data


def score(project,side,out):
    rows=[]
    for name in PANELS:
        _,ids,rx,day,_=study.panel(project,side,out,name)
        z=dual.bench.load_npz(out/f"{name}-predictions.npz")
        p,v,k=z["predictions"],z["merit"],z["applied"]
        if (str(z["side"])!=side or str(z["panel"])!=name or tuple(z["views"])!=SCENES or tuple(z["modes"])!=NAMES
                or p.shape!=(7,len(NAMES)+3,len(ids)) or v.shape!=(7,3,len(ids)) or k.shape!=v.shape
                or not np.isfinite(v).all() or p.min()<0 or p.max()>=dual.identity.CLASSES_PER_SIDE[side]
                or not np.array_equal(p[:,3:6],np.where(k,p[:,6:],p[:,2:3]))
                or any(not np.array_equal(z[n],x) for n,x in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("A complete, correct held-V policy trace is required before accessing truth")
        if rows and np.intersect1d(ids,rows[0][0]).size:
            raise ValueError("Held-V panel overlap")
        rows.append((ids,rx,p,v,k))
    settled=[]
    for ids,rx,p,v,k in rows:
        truth=dual.identity.source_truth(project,side,ids,rx)
        settled.append((p==truth[None,None,:],v,k,rx))
    panels={key:summarize(*r) for key,r in zip(PANELS,settled,strict=True)}
    merged=summarize(*(np.concatenate(v,axis=-1) for v in zip(*settled,strict=True)))
    gate={}
    for policy in model.MODES:
        gate[policy]=all(merged[policy][base]["ci95_pp"][0]>0 and
                    all(p[policy][base]["net"]>0 and p[policy]["correct"][0]>=p[base]["correct"][0] for p in panels.values())
                    for base in NAMES[:2])
    dual.bench.write_json(out/"scores.json",dict(side=side,views=SCENES,panels=panels,combined=merged,formal=gate))
    print("PAWR_CONSISTENCY_TRAIN_TRUTH_LAST",side,gate,flush=True)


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
    if a.stage=="predict":
        if a.panel is None:
            p.error("predict requires --panel")
        predict(a.project,a.side,out,a.panel,a.batch)
    elif a.stage=="fit":
        fit(a.project,a.side,out,a.batch)
    elif a.stage=="prepare":
        prepare(a.project,a.side,out)
    else:
        score(a.project,a.side,out)


if __name__=="__main__":
    main()
