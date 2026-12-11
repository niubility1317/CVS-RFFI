"""Pre-registered source-V ceiling study of independently trained recovery paths."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pawr_local_candidates as local
from . import pawr_regret_study as prior


dual, branch, compact = prior.dual, prior.branch, prior.compact
SCENES = prior.SCENES
REFERENCE = "20261211-phase1-pawr-benefit-risk-lora-wisig-s2026121261-r02"
PARENT = prior.PARENT
PANEL_SEED = 2026121287
PANELS = ("replay", "fresh")
EVAL = ("native", "fixed_pawr", "parent", *local.LABELS)
SWAP = [1,0,4,3,2,*[i^1 for i in range(len(local.LABELS)-5)]]
SWAP[5:] = [i+5 for i in SWAP[5:]]


def validation_reference(project,side):
    return project/"runs"/REFERENCE/side


def prepare_panel(project, side, folder, seed, extra_excluded=()):
    exposed = [dual.retained_panel(project,side,i)[1] for i in (0,1)]
    roots = (prior.old_root(project)/side/"fresh", validation_reference(project,side)/"fresh",
             project/"runs"/prior.prev.EXPOSED_FRESH/side/"fresh", *extra_excluded)
    exposed.extend(dual.bench.load_npz(x/"manifest.npz")["ids"] for x in roots)
    exclude=np.unique(np.concatenate(exposed))
    ids,rx,day=dual.previous.old.panel(project,side,seed=seed,exclude=exclude)
    rng = np.random.default_rng(seed+1)
    pick=np.sort(np.concatenate([rng.choice(np.flatnonzero(rx==r),60,replace=False) for r in np.unique(rx)]))
    manifest=ids[pick],rx[pick],day[pick]
    if len(pick)!=300 or np.isin(manifest[0],exclude).any():
        raise ValueError("Each independent panel requires 300 disjoint source-V packets")
    folder.mkdir()
    dual.previous.old.prepare(project,side,folder,selection=manifest)
    dual.bench.save_npz(folder/"manifest.npz",side=side,ids=manifest[0],rx=manifest[1],day=manifest[2])


def panel(project,side,out,which):
    folder=validation_reference(project,side)/"fresh" if which=="replay" else out/which
    m=dual.bench.load_npz(folder/"manifest.npz")
    ids,rx,day=(m[k] for k in ("ids","rx","day"))
    if str(m["side"])!=side or len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Invalid source-V panel")
    saved=None
    if which=="replay":
        saved=dual.bench.load_npz(validation_reference(project,side)/"fresh.npz")
        if (str(saved["side"])!=side or tuple(saved["views"])!=SCENES or tuple(saved["modes"])!=prior.ALL_ROWS
                or any(not np.array_equal(saved[k],v) for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Parent predictions must use the same physical packets")
    return folder,ids,rx,day,saved


def parent_index(y, endpoints, middle, parent):
    f,_,_=branch.evidence(y,endpoints,middle)
    return prior.prev.route.minimum(parent(f),endpoints)


@torch.no_grad()
def smoke(paths, parent, reader, side):
    n=256 if side=="wisig" else 8192
    torch.manual_seed(2026121281)
    y=torch.randn(2,n,dtype=torch.complex64,device="cuda:0")
    e,m=paths(y)
    c,stats=local.local_candidates(y,e)
    reverse,_=local.local_candidates(y,e.flip(1))
    torch.testing.assert_close(c[:,SWAP],reverse,rtol=3e-5,atol=6e-6)
    ix=parent_index(y,e,m,parent)
    back=parent_index(y,e.flip(1),m.flip(1),parent)
    torch.testing.assert_close(1-ix,back)
    for j in range(0,len(local.FAMILIES)):
        a,p=c[:,5+6*j:7+6*j],c[:,7+6*j:9+6*j]
        torch.testing.assert_close(p.abs(),e.abs(),rtol=3e-6,atol=1e-6)
        if not bool(((local.power(a-e).sqrt()/local.power(y).sqrt()[:,None])<=.14001).all()):
            raise ValueError("Relative RMS amplitude cap violated")
    if not bool(stats.isfinite().all() and c.isfinite().all() and reader(c[:,8]).isfinite().all()):
        raise ValueError("No-query real-checkpoint smoke did not produce finite IQ")
    print("PAWR_LOCAL_NO_QUERY_PASS",side,flush=True)


def classified(reader, waves, batch, classes):
    flat=waves.flatten(0,1)
    logits=torch.cat([reader(x.contiguous()) for x in flat.split(batch)],0)
    if logits.shape!=(len(flat),classes) or not bool(logits.isfinite().all()):
        raise ValueError("Frozen source classifier produced invalid logits")
    return logits.unflatten(0,waves.shape[:2])


def packet_prediction(y, paths, parent, reader, classes, freeze, control, batch):
    e,m=paths(y)
    c,stats=local.local_candidates(y,e)
    ix=parent_index(y,e,m,parent)
    end=classified(reader,e,batch,classes).argmax(2)
    extra=classified(reader,c[:,2:],batch,classes).argmax(2)
    pred=torch.cat((end.gather(1,ix[:,None]),end,extra),1)
    if freeze is not None:
        model,amplitude,dose,limit=control
        ref=compact.forward(model,amplitude,dose,limit,y)
        control_pred = reader(ref.contiguous()).argmax(1)
        pred=torch.cat((end[:,freeze:freeze+1],control_pred[:,None],pred),1)
    return pred,stats


@torch.no_grad()
def predict(project,side,out,name,batch):
    paths,parent = prior.source_parent(project,side)
    reader = dual.identity.reader(project,side)
    smoke(paths,parent,reader,side)
    folder,ids,rx,day,saved=panel(project,side,out,name)
    control=compact.teacher(project,side) if saved is None else None
    native_idx=(0 if side=="wisig" else 1) if saved is None else None
    classes=dual.identity.CLASSES_PER_SIDE[side]
    preds,profiles=[],[]
    for scen,view in enumerate(SCENES):
        w=dual.bench.load_npz(folder/f"{view}.npz")
        if (str(w["side"])!=side or str(w["scene"])!=view or any(not np.array_equal(w[k],v)
                 for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Input IQ differs from its source-V panel")
        pieces,log=[],[]
        for j in range(0,len(ids),batch):
            y=dual.io.arr_tensor(w["raw"][j:j+batch],"cuda:0")
            pred,stats=packet_prediction(y,paths,parent,reader,classes,native_idx,control,batch)
            pieces.append(np.asarray(pred.T.tolist(),dtype=np.int16))
            log.append(np.asarray(stats.tolist(),dtype=np.float32))
        p=np.concatenate(pieces,axis=1)
        if saved is not None:
            prev=saved["predictions"][scen]
            was_dura=saved["anchor"][scen]==0
            if (not np.array_equal(p[0],prev[2]) or not np.array_equal(p[1],np.where(was_dura,prev[2],prev[3]))
                    or not np.array_equal(p[2],np.where(was_dura,prev[3],prev[2]))):
                raise ValueError("Endpoint or parent differs from the matched frozen replay")
            p=np.concatenate((prev[:2],p),axis=0)
        preds.append(p)
        profiles.append(np.concatenate(log).mean(0))
        print("PAWR_LOCAL_PREDICTED",side,name,view,len(ids),flush=True)
    dual.bench.save_npz(out/f"{name}-predictions.npz",side=side,panel=name,ids=ids,rx=rx,day=day,views=SCENES,
                       modes=EVAL,predictions=np.stack(preds),alignment=np.stack(profiles))
    print("PAWR_LOCAL_PREDICTIONS_FROZEN",side,name,flush=True)


def trace(project,side,out,name):
    _,ids,rx,day,saved=panel(project,side,out,name)
    z=dual.bench.load_npz(out/f"{name}-predictions.npz")
    p=z["predictions"]
    if (str(z["side"])!=side or str(z["panel"])!=name or tuple(z["views"])!=SCENES or tuple(z["modes"])!=EVAL
            or any(not np.array_equal(z[k],v) for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))
            or p.shape!=(7,len(EVAL),len(ids)) or p.min()<0 or p.max()>=dual.identity.CLASSES_PER_SIDE[side]
            or z["alignment"].shape!=(7,len(local.FAMILIES),3) or not np.isfinite(z["alignment"]).all()
            or (saved is not None and not np.array_equal(p[:,:3],saved["predictions"][:,:3]))):
        raise ValueError("Frozen scene or baseline data are incomplete or inconsistent")
    return ids,rx,p,z["alignment"]


def metrics(correct, rx):
    pair=dual.packet.pair_summary
    mask=np.ones_like(correct[1:,0])
    idx={k:i for i,k in enumerate(EVAL)}
    c=correct
    native,old,parent=c[:,0],c[:,1],c[:,2]
    endpoints=c[:,3:5].any(1)
    raw=c[:,3:8].any(1)
    unaligned=c[:,8:14].any(1)
    prior_oracle=raw|unaligned
    aligned=c[:,14:].any(1)
    tests=dict(native=native,fixed_pawr=old,parent=parent,endpoints=endpoints,raw=raw,
               equal_count_unaligned=endpoints|unaligned,raw_plus_unaligned=prior_oracle,
               aligned_only=endpoints|aligned,all=prior_oracle|aligned)
    for i,family in enumerate(local.FAMILIES):
        start=8+6*i
        tests[family]=endpoints|c[:,start:start+6].any(1)
        for j,part in enumerate(local.PARTS):
            tests[family+"_"+part]=endpoints|c[:,start+2*j:start+2*j+2].any(1)
    for name in EVAL[3:]:
        tests["wave_"+name]=c[:,idx[name]]
    both=native|old
    base={"native":native,"pawr":old,"raw":raw,"raw_plus_unaligned":prior_oracle,
          "both_references":both,"endpoints":endpoints}
    result={}
    for name,value in tests.items():
        result[name]=dict(correct=value.sum(-1).tolist())
        for key,ref in base.items():
            wins=value&~ref
            result[name][key]=dict(pair(value[1:],ref[1:],mask,rx),
                                   by_scene=wins.sum(-1).tolist(),packets=int(wins[1:].any(0).sum()))
    return result


def score(project,side,out):
    frozen=[trace(project,side,out,name) for name in PANELS]
    if np.intersect1d(frozen[0][0],frozen[1][0]).size:
        raise ValueError("Source-V replay and held-out panel overlap")
    scored={}
    for name,(ids,rx,p,profile) in zip(PANELS,frozen,strict=True):
        actual=dual.identity.source_truth(project,side,ids,rx)
        scored[name]=dict(rows=metrics(p==actual[None,None,:],rx),alignment=profile.tolist())
    gates=[scored[n]["rows"]["all"]["raw_plus_unaligned"] for n in PANELS]
    passes=all(row["gained"]>=6 and row["ci95_pp"][0]>0 and sum(x>0 for x in row["by_scene"][1:])>=2 for row in gates)
    dual.bench.write_json(out/"oracle.json",dict(side=side,views=SCENES,panels=scored,pass_candidate_gate=passes))
    print("PAWR_LOCAL_TRUTH_LAST",side,"PASSES" if passes else "BELOW_CANDIDATE_GATE",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","predict","score"))
    p.add_argument("source",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.source
    if a.command=="prepare":
        prepare_panel(a.project,a.source,out/"fresh",PANEL_SEED)
        print("PAWR_LOCAL_FRESH_READY",a.source,flush=True)
    elif a.command=="score":
        score(a.project,a.source,out)
    else:
        if a.panel is None:
            p.error("predict requires --panel")
        predict(a.project,a.source,out,a.panel,a.batch)


if __name__=="__main__":
    main()
