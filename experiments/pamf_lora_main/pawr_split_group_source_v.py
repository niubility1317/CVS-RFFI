"""Independent source-V verification of a frozen grouped PAWR student."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pawr_split_raw_group_response as raw
from . import pawr_split_group_response as group


oracle, study, prior, compact, dual = group.oracle, group.study, group.prior, group.compact, group.dual
mix, stage, eq, audit = group.windows.mix, group.stage, group.eq, group.windows.mix.audit
SCENES = mix.SCENES
PANELS = ("hold0","hold1")
SEED = 2026121473
BASE = ("native","fixed_pawr","iq_reference")
NAMES = (*BASE,*oracle.NAMES)
PER_RECEIVER = {"wisig":300,"lora":90}
RAW_RUN = "20261211-phase1-pawr-sample-response-lora-wisig-s2026121467-r01"
GROUP_RUN = raw.PARENT


def bank_index(project,side,extra_seen=()):
    old=dual.previous.old
    seen=[old.previous.panel(project,side)[0],old.previous.panel(project,side,"dose")[0]]
    if side=="wisig":
        seen.append(old.previous.panel(project,side,"confirm")[0])
        folder=old.consensus.wisig_v(project)
        ids,rx,day=(old.consensus.load_array(folder,k) for k in ("physical_ids","rx_i","day_i"))
    else:
        with np.load(old.identity.lora_source(project)/"V_metadata.npz",allow_pickle=False) as f:
            ids,rx=f["ids"],np.asarray(old.identity.SOURCE)[f["rx_i"]]
        day=np.full_like(ids,"unavailable")
    seen.extend((old.consensus.panel(project,side)[0],old.consensus.earlier.panel(project,side)[0],
                 *(old.identity.panel(project,side,k)[0] for k in ("first","second","fresh"))))
    seen.extend(dual.retained_panel(project,side,i)[1] for i in (0,1))
    past=(mix.previous.previous,audit.CONTINUATION,audit.FOCUSED,mix.op.PARENT,mix.short.OP_RUN,
           mix.SHORT,mix.PARENT,"20261211-phase1-pawr-equal-dose-policy-lora-wisig-s2026121401-r01")
    root=project/"runs"
    dirs=(prior.old_root(project)/side/"fresh",study.validation_reference(project,side)/"fresh",
          root/prior.prev.EXPOSED_FRESH/side/"fresh",root/mix.previous.old.ORACLE_RUN/side/"fresh",
          *[root/r/side/p for r in past for p in PANELS])
    seen.extend(dual.bench.load_npz(p/"manifest.npz")["ids"] for p in dirs)
    eligible=~np.isin(ids,np.concatenate((*seen,*extra_seen)))
    if len(np.unique(ids))!=len(ids) or int(eligible.sum())<len(PANELS)*PER_RECEIVER[side]:
        raise ValueError("Verified source-V IDs or count invalid")
    return ids,rx,day,eligible


def prepare(project,side,out,*,extra_seen=(),seed=SEED):
    ids,rx,day,eligible=bank_index(project,side,extra_seen)
    rng=np.random.default_rng(seed)
    quota=PER_RECEIVER[side]
    by_rx=[]
    for key in np.unique(rx):
        allow=np.flatnonzero((rx==key)&eligible)
        if len(allow)<quota*len(PANELS):
            raise ValueError("Insufficient independent physical source V for registered receiver quota")
        by_rx.append(rng.choice(allow,quota*len(PANELS),replace=False))
    if len(by_rx)!=5:
        raise ValueError("Expected all five registered source receivers")
    for i,name in enumerate(PANELS):
        pick=np.sort(np.concatenate([a[i*quota:(i+1)*quota] for a in by_rx]))
        p=out/name
        p.mkdir()
        selection=ids[pick],rx[pick],day[pick]
        dual.previous.old.prepare(project,side,p,selection=selection)
        dual.bench.save_npz(p/"manifest.npz",side=side,ids=selection[0],rx=selection[1],day=selection[2])
        print("PAWR_GROUP_V_PREPARED",side,name,len(pick),flush=True)
    print("PAWR_SPLIT_HELD_READY",side,flush=True)


def panel(side,out,name):
    path=out/name
    d=dual.bench.load_npz(path/"manifest.npz")
    ids,rx,day=(d[n] for n in ("ids","rx","day"))
    if (str(d["side"])!=side or len(ids)!=5*PER_RECEIVER[side] or len(np.unique(ids))!=len(ids)
            or len(np.unique(rx))!=5 or any((rx==v).sum()!=PER_RECEIVER[side] for v in np.unique(rx))):
        raise ValueError("Invalid frozen source-V packet panel")
    return path,ids,rx,day


def load(project,side,variant):
    root=project/"runs"
    if variant=="raw_iq":
        a=torch.load(root/RAW_RUN/side/"raw-response.pt",map_location="cpu",weights_only=True)
        if a["side"]!=side or a["parent"]!=GROUP_RUN:
            raise ValueError("Cross-side sample learner or unexpected predecessor")
        net=raw.Encoder().cuda()
        net.load_state_dict(a["raw"],strict=True)
        return net.eval(),a["cut"],raw.observe
    a=torch.load(root/GROUP_RUN/side/"group-response.pt",map_location="cpu",weights_only=True)
    if a["side"]!=side or a["parent"]!=group.PARENT or tuple(a["modes"])!=group.MODES:
        raise ValueError("Cross-side grouped learner or unexpected predecessor")
    model=group.Encoder().cuda()
    mode=group.MODES.index(variant)
    model.load_state_dict(a["models"][mode],strict=True)
    return model.eval(),a["cut"][mode],group.observe


@torch.no_grad()
def predict(project,side,out,name,variant,dose,gate,batch):
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    study.smoke(paths,parent,reader,side)
    student,cut,observer=load(project,side,variant)
    native,amp,d,cap=compact.teacher(project,side)
    folder,ids,rx,day=panel(side,out,name)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    results=[]
    k=oracle.DOSES.index(dose)
    for view in SCENES:
        data=audit.wave_view(folder,side,view,ids,rx,day)
        chunks=[]
        for i in range(0,len(ids),batch):
            y=dual.io.arr_tensor(data[i:i+batch],"cuda:0")
            e,anchor,a,pool,s,norm,f=observer(y,paths,parent)
            pred=group.estimate(student,f)
            waves,valid=oracle.candidates(y,a,pool,s,norm,pred)
            count=valid.sum(1)
            accept=count>0
            if gate=="calibrated":
                accept=accept&(group.response_score(pred,valid)>cut.cuda())
            arms=waves[:,k::len(oracle.DOSES)]
            physical=accept[:,None,None]
            out_waves=torch.where(physical,arms,a[:,None])
            control=torch.stack((e[:,0 if side=="wisig" else 1],compact.forward(native,amp,d,cap,y),a),1)
            h=study.classified(reader,torch.cat((control,out_waves),1),batch,classes).argmax(2)
            chunks.append(tuple(np.asarray(x.tolist(),dtype=dt) for x,dt in
                               ((h.T,np.int16),(accept,bool),(count,np.int16),(anchor,np.int8))))
        results.append(tuple(np.concatenate(x,axis=-1) for x in zip(*chunks,strict=True)))
        print("PAWR_GROUP_V_PREDICTED",side,name,view,flush=True)
    label,accept,count,anchor=(np.stack(x) for x in zip(*results,strict=True))
    dual.bench.save_npz(out/f"{name}-policy.npz",side=side,panel=name,variant=variant,dose=dose,gate=gate,
        ids=ids,rx=rx,day=day,views=SCENES,names=NAMES,pred=label,use=accept,windows=count,anchor=anchor)
    print("PAWR_GROUP_V_FROZEN",side,name,flush=True)


def summarize(ok,use,windows,anchor,rx):
    mask=np.ones_like(use[1:])
    base=dict(zip(NAMES,ok.sum(2).T.tolist(),strict=True))
    joint=ok[:,NAMES.index("joint")]
    directions={"dura_reference":0,"gain_reference":1}
    arms={}
    for name in NAMES:
        i=NAMES.index(name)
        if name in BASE:
            continue
        fixed=ok[:,i]
        x={n:dual.packet.pair_summary(fixed[1:],ok[1:,j],mask,rx) for j,n in enumerate(BASE)}
        x["sources"]={}
        for label,id_ in directions.items():
            m=use[1:]&(anchor[1:]==id_)
            d=dual.packet.pair_summary(fixed[1:],ok[1:,2],m,rx) if m.any() else None
            x["sources"][label]=d
        arms[name]=x
    ablation={name:dual.packet.pair_summary(joint[1:],ok[1:,NAMES.index(name)],mask,rx)
              for name in oracle.NAMES[:2]}
    return dict(correct=base,edits=use.sum(1).tolist(),windows=(use*windows).sum(1).tolist(),arms=arms,
                joint_same_support=ablation)


def score(project,side,out,variant,dose,gate):
    ready=[]
    classes=dual.identity.CLASSES_PER_SIDE[side]
    for name in PANELS:
        _,ids,rx,day=panel(side,out,name)
        d=dual.bench.load_npz(out/f"{name}-policy.npz")
        p,use,w,a=(d[k] for k in ("pred","use","windows","anchor"))
        shape=(len(SCENES),len(ids))
        if (str(d["side"])!=side or str(d["panel"])!=name or str(d["variant"])!=variant or float(d["dose"])!=dose
                or str(d["gate"])!=gate or tuple(d["names"])!=NAMES or tuple(d["views"])!=SCENES
                or p.shape!=(len(SCENES),len(NAMES),len(ids)) or p.min()<0 or p.max()>=classes
                or use.shape!=shape or w.shape!=shape or a.shape!=shape or np.any(use&(w<=0))
                or a.min()<0 or a.max()>1 or any(not np.array_equal(d[k],x)
                    for k,x in zip(("ids","rx","day"),(ids,rx,day),strict=True))
                or (ready and np.intersect1d(ready[0][0],ids).size)):
            raise ValueError("Every complete, disjoint source-V prediction panel must precede truth scoring")
        ready.append((ids,rx,p,use,w,a))
    rows=[]
    parts={}
    for name,(ids,rx,p,use,w,a) in zip(PANELS,ready,strict=True):
        actual=dual.identity.source_truth(project,side,ids,rx)
        bundle=(p==actual[None,None],use,w,a,rx)
        rows.append(bundle)
        parts[name]=summarize(*bundle)
    total=summarize(*(np.concatenate(x,axis=-1) for x in zip(*rows,strict=True)))
    primary=BASE[:2]
    formal=all(total["arms"]["joint"][base]["ci95_pp"][0]>0
        and all(v["arms"]["joint"][base]["net"]>0 and v["correct"]["joint"][0]>=v["correct"][base][0]
                and sum(v["edits"][1:])>0 for v in parts.values()) for base in primary)
    dual.bench.write_json(out/"scores.json",dict(side=side,variant=variant,dose=dose,gate=gate,
        combined=total,panels=parts,formal=formal))
    print("PAWR_GROUP_V_TRUTH_LAST",side,formal,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--variant",choices=(*group.MODES,"raw_iq"),required=True)
    p.add_argument("--dose",type=float,choices=oracle.DOSES,required=True)
    p.add_argument("--gate",choices=("all","calibrated"),required=True)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.side
    if a.stage=="prepare":
        prepare(a.project,a.side,out)
    elif a.stage=="score":
        score(a.project,a.side,out,a.variant,a.dose,a.gate)
    elif a.panel:
        predict(a.project,a.side,out,a.panel,a.variant,a.dose,a.gate,a.batch)
    else:
        p.error("predict requires --panel")
