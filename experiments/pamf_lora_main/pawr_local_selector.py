"""Train aligned-candidate selectors only after the source-V oracle study passes."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_local_study as study


dual, branch, compact, local = study.dual, study.branch, study.compact, study.local
prior = study.prior
SCENES = study.SCENES
ORACLE_RUN = "20261211-phase1-pawr-local-alignment-oracle-lora-wisig-s2026121281-r01"
SEED, HOLD_SEED, STEPS = 2026121289, 2026121291, 1600
PANELS = ("hold0", "hold1")
MODES = ("risk", "margin_risk")
COLUMNS = (0,1,*range(11,len(local.LABELS)))
NAMES = ("native", "fixed_pawr", "parent", *MODES)


class Score(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(24,32,5,padding=2),nn.SiLU(),
                                     nn.Conv1d(32,32,3,padding=1),nn.SiLU())
        self.attention = nn.Conv1d(32,1,1)
        self.readout = nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,4))

    def forward(self,x):
        z=self.encoder(x.flatten(0,1))
        weighted=(z*self.attention(z).softmax(-1)).sum(-1)
        p=torch.cat((weighted,z.mean(-1),z.amax(-1)),dim=1)
        return self.readout(p).unflatten(0,x.shape[:2])


def gate_inputs(y, paths, parent):
    e,m=paths(y)
    all_iq,_=local.local_candidates(y,e)
    candidates=all_iq[:,COLUMNS]
    idx=study.parent_index(y,e,m,parent)
    evidence=local.evidence(y,candidates)
    ref=evidence[torch.arange(len(y),device=y.device),idx][:,None]
    return candidates,torch.cat((ref.expand_as(evidence),evidence-ref),2),idx


def payoff(clean, logits, anchor):
    k=clean.argmax(-1)
    top=clean.topk(2).values
    g=top[:,0]-top[:,1]
    conf=.20+.80*g/(g+2.)
    class_k=k[:,None,None].expand(len(k),logits.shape[1],1)
    label=logits.argmax(-1)==k[:,None]
    score=logits.gather(-1,class_k).squeeze(-1)
    competitor=logits.scatter(-1,class_k,-torch.inf).amax(-1)
    soft_margin=((score-competitor)/2.).sigmoid()
    baseline=label.gather(1,anchor[:,None])
    ref=soft_margin.gather(1,anchor[:,None])
    return label.long()-baseline.long(),soft_margin-ref,conf


def fit_loss(logits, action, margin, confidence, auxiliary):
    loss=F.cross_entropy(logits[...,:3].flatten(0,1),(action+1).flatten(),reduction="none").reshape_as(action)
    if auxiliary:
        loss=loss + .7*F.smooth_l1_loss(logits[...,3].tanh(),margin,reduction="none",beta=.15)
    return (loss.mean(1)*confidence).sum()/confidence.sum()


def utility(logits, anchor, auxiliary):
    p=logits[...,:3].softmax(-1)
    v=p[...,2]-1.25*p[...,0]
    if auxiliary:
        v=v+.15*logits[...,3].tanh()
    return v.scatter(1,anchor[:,None],-2.)


def choose(values, c, anchor, threshold):
    ix=prior.prev.route.minimum(-values,c)
    accepted=values.gather(1,ix[:,None]).squeeze(1)>threshold
    return torch.where(accepted,ix,anchor)


class Recovery(nn.Module):
    """Run both independently trained paths, then select and optionally abstain."""
    def __init__(self,paths,parent,head,cutoff,auxiliary=False):
        super().__init__()
        self.paths,self.parent,self.head=paths,parent,head
        self.cutoff,self.auxiliary=cutoff,auxiliary

    def forward(self,y):
        c,f,ref=gate_inputs(y,self.paths,self.parent)
        chosen=choose(utility(self.head(f),ref,self.auxiliary),c,ref,self.cutoff)
        return branch.selected_iq(c,chosen)


@torch.no_grad()
def cache(project, side, paths, parent, reader, bank, rows, batch):
    cls=dual.identity.CLASSES_PER_SIDE[side]
    clean=torch.cat([reader(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)])
    packed=[]
    for view, received in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y=received[i:i+batch].cuda()
            c,f,ix=gate_inputs(y,paths,parent)
            logits=study.classified(reader,c,batch,cls)
            actions,margin,conf=payoff(clean[i:i+batch],logits,ix)
            if not all(bool(x.isfinite().all()) for x in (f,margin,conf)):
                raise ValueError("Nonfinite source-only teacher evidence")
            packed.append((f.cpu().half(),actions.cpu(),margin.cpu(),conf.cpu(),ix.cpu()))
        print("PAWR_ALIGNED_TRAIN_VIEW",side,view,len(rows),flush=True)
    return tuple(torch.cat(x) for x in zip(*packed,strict=True))


def fit(project, side, out, batch):
    start=time.perf_counter()
    torch.manual_seed(SEED)
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    bank,train,hold=compact.source(project,side)
    if np.intersect1d(train,hold).size or len(train)!=720 or len(hold)!=120:
        raise ValueError("Expected unchanged disjoint, within-domain U train/calibration")
    x,actions,margin,w,_=cache(project,side,paths,parent,teacher,bank,train,batch)
    hx,ha,_,_,hi=cache(project,side,paths,parent,teacher,bank,hold,batch)
    del bank,teacher
    profiles={}
    trained={}
    for key in MODES:
        aux=key=="margin_risk"
        torch.manual_seed(SEED)
        chooser=Score().cuda()
        opt=torch.optim.AdamW(chooser.parameters(),lr=.00035,weight_decay=.001)
        generator=torch.Generator().manual_seed(SEED)
        for step in range(1,STEPS+1):
            ix=torch.randint(len(x),(48,),generator=generator)
            loss=fit_loss(chooser(x[ix].cuda().float()),actions[ix].cuda(),margin[ix].cuda(),w[ix].cuda(),aux)
            grad=dual.step_update(loss,opt,list(chooser.parameters()))
            opt.step()
            if step in (1,400,800,1200,1600):
                print("PAWR_ALIGNED_FIT",side,key,step,float(loss.detach()),float(grad),flush=True)
        chooser.eval().requires_grad_(False)
        with torch.no_grad():
            value=torch.cat([utility(chooser(f.cuda().float()),i.cuda(),aux).cpu()
                             for f,i in zip(hx.split(batch),hi.split(batch),strict=True)])
        cutoff,counts=prior.calibrate(value,ha,len(hold),0)
        profiles[key]=dict(cutoff=cutoff,parameters=sum(x.numel() for x in chooser.parameters()),**counts)
        trained[key]=dict(state=chooser.state_dict(),cutoff=cutoff)
    compact.save(out/"selector.pt",dict(side=side,parent=study.PARENT,oracle=ORACLE_RUN,heads=trained,steps=STEPS))
    dual.bench.write_json(out/"train.json",dict(side=side,fit=len(train),hold=len(hold),fit_views=len(x),
        gain=int((actions==1).sum()),harm=int((actions==-1).sum()),profile=profiles,seconds=time.perf_counter()-start))
    print("PAWR_ALIGNED_FIT_FROZEN",side,profiles,flush=True)


def prepare(project,side,out):
    oracle=project/"runs"/ORACLE_RUN/side/"fresh"
    study.prepare_panel(project,side,out/"hold0",HOLD_SEED,(oracle,))
    study.prepare_panel(project,side,out/"hold1",HOLD_SEED+2,(oracle,out/"hold0"))
    print("PAWR_ALIGNED_VALIDATION_READY",side,flush=True)


@torch.no_grad()
def predict(project,side,out,name,batch):
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    control, amplitude, dose, limit=compact.teacher(project,side)
    stored=torch.load(out/"selector.pt",map_location="cpu",weights_only=True)
    if (stored["side"]!=side or stored["parent"]!=study.PARENT or stored["oracle"]!=ORACLE_RUN
            or stored["steps"]!=STEPS or tuple(stored["heads"])!=MODES):
        raise ValueError("Selector checkpoint does not match the single-source experiment")
    choosers=[]
    for key in MODES:
        entry=stored["heads"][key]
        if not np.isfinite(entry["cutoff"]):
            raise ValueError("Nonfinite source-calibrated cutoff")
        head=Score().cuda().eval().requires_grad_(False)
        head.load_state_dict(entry["state"],strict=True)
        choosers.append((key,head,entry["cutoff"]))
    folder,ids,rx,day,_=study.panel(project,side,out,name)
    cls=dual.identity.CLASSES_PER_SIDE[side]
    pred, decisions=[],[]
    for view in SCENES:
        a=dual.bench.load_npz(folder/f"{view}.npz")
        if (str(a["side"])!=side or str(a["scene"])!=view or any(not np.array_equal(a[k],v)
                for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Bad held-out source validation manifest")
        pieces,actions=[],[]
        for chunk in range(0,len(ids),batch):
            y=dual.io.arr_tensor(a["raw"][chunk:chunk+batch],"cuda:0")
            c,f,ix=gate_inputs(y,paths,parent)
            cols=[choose(utility(head(f),ix,k=="margin_risk"),c,ix,t) for k,head,t in choosers]
            chosen=torch.stack((torch.full_like(ix,0 if side=="wisig" else 1),ix,*cols),1)
            bidx=torch.arange(len(y),device=y.device)[:,None]
            labels=study.classified(reader,c[bidx,chosen],batch,cls).argmax(-1)
            baseline=reader(compact.forward(control,amplitude,dose,limit,y).contiguous()).argmax(1)
            labels=torch.cat((labels[:,:1],baseline[:,None],labels[:,1:]),1)
            pieces.append(np.asarray(labels.T.tolist(),dtype=np.int16))
            actions.append(np.asarray(chosen[:,1:].T.tolist(),dtype=np.int8))
        pred.append(np.concatenate(pieces,axis=1))
        decisions.append(np.concatenate(actions,axis=1))
        print("PAWR_ALIGNED_PREDICTED",side,name,view,flush=True)
    dual.bench.save_npz(out/f"{name}-selector.npz",side=side,panel=name,ids=ids,rx=rx,day=day,
                       views=SCENES,modes=NAMES,predictions=np.stack(pred),choices=np.stack(decisions))
    print("PAWR_ALIGNED_SELECTOR_FROZEN",side,name,flush=True)


def summarize(correct,indices,rx):
    tests={}
    mask=np.ones_like(correct[1:,0])
    for i,key in enumerate(NAMES):
        row=correct[:,i]
        data=dict(correct=row.sum(-1).tolist())
        for j,ref in enumerate(NAMES[:3]):
            data[ref]=dual.packet.pair_summary(row[1:],correct[1:,j],mask,rx)
        if key in MODES:
            data["coverage"]=int((indices[1:,i-2]!=indices[1:,0]).sum())
            data["clean_edits"]=int((indices[0,i-2]!=indices[0,0]).sum())
        tests[key]=data
    return tests


def score(project,side,out):
    inputs=[]
    for name in PANELS:
        _,ids,rx,day,_=study.panel(project,side,out,name)
        z=dual.bench.load_npz(out/f"{name}-selector.npz")
        p,c=z["predictions"],z["choices"]
        if (str(z["side"])!=side or str(z["panel"])!=name or tuple(z["views"])!=SCENES or tuple(z["modes"])!=NAMES
                or p.shape!=(7,len(NAMES),len(ids)) or c.shape!=(7,3,len(ids)) or c.min()<0 or c.max()>=len(COLUMNS)
                or p.min()<0 or p.max()>=dual.identity.CLASSES_PER_SIDE[side]
                or any(not np.array_equal(z[k],v) for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Missing complete validation predictions")
        if inputs and np.intersect1d(ids,inputs[0][0]).size:
            raise ValueError("Independent scoring panels overlap")
        inputs.append((ids,rx,p,c))
    blocks=[]
    for ids,rx,p,c in inputs:
        tx=dual.identity.source_truth(project,side,ids,rx)
        blocks.append((p==tx[None,None,:],c,rx))
    parts={k:summarize(*v) for k,v in zip(PANELS,blocks,strict=True)}
    full=summarize(*(np.concatenate(z,axis=-1) for z in zip(*blocks,strict=True)))
    passes={}
    for key in MODES:
        passes[key]=all(full[key][base]["ci95_pp"][0]>0 and
                        all(v[key][base]["net"]>0 and v[key]["correct"][0]>=v[base]["correct"][0] for v in parts.values())
                        for base in NAMES[:2])
    dual.bench.write_json(out/"selector-score.json",dict(side=side,views=SCENES,panels=parts,combined=full,
                                                         passes_formal_gate=passes))
    print("PAWR_ALIGNED_TRUTH_LAST",side,passes,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("fit","prepare","predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.side
    if a.command=="predict":
        if a.panel is None:
            p.error("predict requires --panel")
        predict(a.project,a.side,out,a.panel,a.batch)
    elif a.command=="fit":
        fit(a.project,a.side,out,a.batch)
    elif a.command=="prepare":
        prepare(a.project,a.side,out)
    else:
        score(a.project,a.side,out)


if __name__=="__main__":
    main()
