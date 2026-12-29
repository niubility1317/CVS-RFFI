"""Post-score discrimination with name and competitor set separated.

Runs on the scoring side, after all blind tables and actual decisions exist.
Only anonymous aggregate counts and device-weighted summaries leave this process.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("runs")
RUN = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r130"
ATTRACTION = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r131"
PROJECTIVE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r132"
BANDS = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r133"
CONDITIONAL = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r134"
TRUTH = ROOT/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json"
SIZES = (6,11,16,26)


def compare(pos,neg):
    """One row per enrolled device, one column per unknown device. Half credit on ties."""
    assert pos.ndim == neg.ndim == 2
    diff = pos[:,None,:,None] - neg[None,:,None,:]
    return ((diff>0)+.5*(diff==0)).mean((2,3))


def by_claim(table):
    """Table sorted [tx, observation, hypothesis]. Same set per true/foreign comparison."""
    n=table.shape[2]
    pairs=[]
    for t in range(n):
        pairs.append(compare(table[t:t+1,:,t],table[n:,:,t])[0])
    return np.stack(pairs)


def summarize(table, actual):
    n=table.shape[2]
    highest=table.max(2)
    correct=table[np.arange(n),:,np.arange(n)]
    ties=(table[:n]==highest[:n,:,None]).sum(2)
    hit=float(((correct==highest[:n])/ties).mean())
    actual_pair=compare(actual[:n],actual[n:])
    same=by_claim(table)
    peak=compare(highest[:n],highest[n:])
    return dict(named_auc=float(same.mean()), max_auc=float(peak.mean()),
                nominated_auc=float(actual_pair.mean()), retrieval=hit),actual_pair


def bootstrap(diff,rng):
    """Resample identities separately on each side. Reuse paired scores for the contrast."""
    m,n=diff.shape
    a=rng.multinomial(m,np.ones(m)/m,5000)/m
    b=rng.multinomial(n,np.ones(n)/n,5000)/n
    lo,hi=np.quantile(((a@diff)*b).sum(1),[.025,.975])
    return dict(delta=float(diff.mean()),lo=float(lo),hi=float(hi))


def crowding(table):
    """Fix the 26-bank score function, six anchors and ten unknowns, add only competitors."""
    assert table.shape[0]==36 and table.shape[2]==26
    prev=None
    for size in (1,6,11,16,26):
        if size==1:
            p=by_claim(np.concatenate((table[:6,:,:6],table[26:,:,:6])))
        else:
            highest=table[:,:,:size].max(2)
            p=compare(highest[:6],highest[26:])
            if prev is not None:
                assert np.all(highest>=prev)
            prev=highest
        yield size,p


def corr(a,b):
    x,y=a.ravel()-a.mean(),b.ravel()-b.mean()
    norm=np.linalg.norm(x)*np.linalg.norm(y)
    return float((x@y)/norm) if norm>1.e-14 else None


def risk(n,labels,table,nominated,arms,bias,effect):
    from experiments.osr.aligned_attraction import decompose
    plane=table[:,:,:,arms.index("plane_margin")]
    _,_,test=decompose(plane[:n].mean(1))
    off=~np.eye(n,dtype=bool)
    u=plane[n:].reshape(-1,n)
    ranks=(u==u.max(1,keepdims=True))
    top=(ranks/ranks.sum(1,keepdims=True)).sum(0)
    calls=nominated[n:].ravel()
    count=np.bincount(calls,minlength=n)
    accepted=u[np.arange(len(u)),calls]>=0
    false=np.bincount(calls[accepted],minlength=n)
    assert count.sum()==len(u) and np.isclose(top.sum(),len(u))
    fields=dict(n=n,subset=labels,unknown_count=len(u),bias_mean=corr(bias,u.mean(0)),
                bias_peak=corr(bias,top),bias_r88=corr(bias,count),bias_false=corr(bias,false),
                direct=corr(effect[off],test[off]),reverse=corr(effect.T[off],test[off]),
                symmetric=corr((effect+effect.T)[off],(test+test.T)[off]),
                antisymmetric=corr((effect-effect.T)[off],(test-test.T)[off]),
                support_reverse=corr(effect[off],effect.T[off]),
                positive_pairs=int(accepted.sum()))
    return fields


def persistence(n,ix_a,ix_b,table,nominated,arms):
    """A false accept must go to the same name on both days. Rejects never match."""
    for arm in arms:
        flags=[]
        for ix in (ix_a[n:],ix_b[n:]):
            p=nominated[ix]
            accepted=table[ix,p,arms.index(arm)]>=0
            hits=accepted[:,:,None] & (p[:,:,None]==np.arange(n))
            flags.append(hits.mean(1))
        a,b=flags
        overlap=a@b.T
        same=float(np.diag(overlap).mean())
        other=float(overlap[~np.eye(len(a),dtype=bool)].mean())
        yield dict(n=n,arm=arm,unknown_devices=len(a),day_a=float(a.sum(1).mean()),
                   day_b=float(b.sum(1).mean()),same_unknown=same,different_unknown=other,
                   excess=same-other)


def concentration(n,ix_a,ix_b,table,nominated,arms):
    """Separate the chance of dual acceptance from the reuse of a specific name."""
    for arm in arms:
        counts=[]
        for ix in (ix_a[n:],ix_b[n:]):
            p=nominated[ix]
            accepted=table[ix,p,arms.index(arm)]>=0
            counts.append(((p[:,:,None]==np.arange(n)) & accepted[:,:,None]).sum(1))
        a,b=counts
        common=a@b.T
        both=np.outer(a.sum(1),b.sum(1))
        same=np.eye(len(a),dtype=bool)
        total=int((a+b).sum())
        r=dict(n=n,arm=arm,misaccepted=total,nonempty_pairs=int(np.count_nonzero(a+b)),
               both_days_pairs=int(np.count_nonzero(a*b)),repeat_records=int((a+b)[a*b>0].sum()),
               top1=int((a+b).max()),top3=int(np.sort((a+b).ravel())[-3:].sum()))
        for label,mask in (("same",same),("different",~same)):
            denominator=int(both[mask].sum())
            r[label+"_both"]=denominator
            r[label+"_shared"]=int(common[mask].sum())
            r[label+"_conditional"]=r[label+"_shared"]/denominator if denominator else None
        yield r


def matched_counts(matrices,n,label,prior,rng):
    """Average AUC matrices, never the scores. All sets share physical probes."""
    groups=[v for k,v in matrices.items() if k.startswith("near_")]
    assert len(groups)==20
    mean=np.mean(groups,axis=0)
    active=matrices["active"]
    diff=mean-active
    assert diff.shape==(n,36-n)
    matrices["near_average"]=mean
    all20=np.array([g.mean() for g in groups])
    fixed=diff[:6,26-n:]
    row=dict(n=n,subset=label,active=float(active.mean()),near_average=float(mean.mean()),
             near_min=float(all20.min()),near_max=float(all20.max()),wins=int(sum(all20>active.mean())),
             fixed_active=float(active[:6,26-n:].mean()),fixed_near=float(mean[:6,26-n:].mean()),
             **{"fixed_"+k:v for k,v in bootstrap(fixed,rng).items()})
    if prior is not None:
        p=len(prior)
        assert p<n and prior.shape==(p,36-p)
        before=prior[:,n-p:]
        after=diff[:p]
        drop=float(before.mean()-prior.mean())
        update=float(after.mean()-before.mean())
        add=float(diff.mean()-after.mean())
        assert abs(drop+update+add-(diff.mean()-prior.mean()))<1.e-12
        row.update(prev=p,remove_future=drop,same_population=update,add_known=add,
                   change=float(diff.mean()-prior.mean()))
    return row,diff


def repeated_errors(n,y,days,p,scores,arms):
    """Freeze baseline cross-day false-accept pairs. Condition on the same R88 names."""
    ref=scores[:,arms.index("locked_contrast")]>=0
    unknown=y>=n
    both=[]
    for ix in days:
        events=ix[n:]
        match=p[events][...,None]
        both.append(((match==np.arange(n)) & ref[events][...,None]).any(1))
    recurring=both[0]&both[1]
    focal=np.zeros(len(y),dtype=bool)
    focal[unknown]=recurring[y[unknown]-n,p[unknown]]
    target=(y==p)&recurring.any(0)[p]
    for j,arm in enumerate(arms):
        score=scores[:,j]
        accept=score>=0
        count=lambda mask:int(mask.sum())
        row=dict(n=n,arm=arm,repeat_pairs=count(recurring),claimants=count(recurring.any(0)),
                 same_name_correct_trials=count(target),same_name_correct=count(target&accept),
                 same_name_saved=count(target&accept&~ref),same_name_lost=count(target&~accept&ref))
        for prefix,group in (("recurring",focal),("other",unknown&~focal)):
            row[prefix+"_trials"]=count(group)
            row[prefix+"_kept"]=count(group&accept&ref)
            row[prefix+"_removed"]=count(group&~accept&ref)
            row[prefix+"_new"]=count(group&accept&~ref)
        assert (row["recurring_kept"]+row["recurring_new"]+row["other_kept"]+
                row["other_new"]==count(accept&unknown))
        ranking=[]
        for u,c in zip(*np.nonzero(recurring)):
            same=score[(y==c)&(p==c)]
            other=score[(y==n+u)&(p==c)]
            if len(same) and len(other):
                delta=same[:,None]-other
                ranking.append(float(((delta>0)+.5*(delta==0)).mean()))
        yield dict(**row,ranked_pairs=len(ranking),
                   matched_auc=float(np.mean(ranking)) if ranking else None)


def main(run=RUN):
    read=lambda p: json.loads(p.read_text(encoding="utf8"))
    status=read(run/"summary/status.json")
    assert status["complete"] and status["predictions"]==4 and status["queries"]==1728
    arms=status["arms"]
    frames={}
    ids=None
    for n in SIZES:
        with np.load(run/f"osr/choices-{n}.npz",allow_pickle=False) as raw, \
             np.load(run/f"osr/pred-{n}.npz",allow_pickle=False) as pred:
            if ids is None:
                ids=raw["ids"]
            assert all(np.array_equal(raw[k],pred[k]) for k in ("split","arms","ids","names"))
            assert np.array_equal(ids,pred["ids"]) and raw["arms"].tolist()==arms
            scores=raw["scores"]
            assert scores.shape==(1728,n,len(arms)) and np.isfinite(scores).all()
            assert np.all((pred["y"]>=0)&(pred["y"]<n))
            assert np.array_equal(scores[np.arange(len(ids)),pred["y"]],pred["score"])
            frames[n]=(scores,pred["score"],pred["names"].tolist(),pred["y"])
    truth=read(TRUTH)
    keys={r["id"]:r for r in truth["queries"]}
    assert len(ids)==len(set(ids))==len(keys) and set(ids)==set(keys)
    y=np.array([keys[i]["y"] for i in ids])
    day=np.array([keys[i]["day"] for i in ids])
    assert np.array_equal(np.bincount(y),np.full(36,48)) and len(set(day))==2
    rng=np.random.default_rng(130)
    outcome={"identity":[],"competition":[],"paired":[]}
    pairs=(("mutual","midpoint"),("mutual","rotated"),("projection","midpoint"),
           ("locked_mutual","locked_mid"),("locked_mutual","locked_plane"),("dura","raw"))
    if run==ATTRACTION:
        outcome.update(risk=[],persistence=[],concentration=[])
        pairs=(("column","plane_margin"),("pair_only","plane_margin"),("incoming","reverse"),
               ("locked_incoming","locked_column"),("locked_incoming","locked_plane"),
               ("locked_incoming","locked_reverse"))
    if run==PROJECTIVE:
        outcome.update(persistence=[],concentration=[])
        pairs=(("joint","power"),("joint","displaced"),("joint","late"),("quiet","active"),
               ("joint","flat"),("locked_joint","locked_power"),("locked_joint","locked_plane"),
               ("locked_joint","locked_late"))
    if run==BANDS:
        outcome.update(persistence=[],concentration=[],balanced=[])
        prior={}
        pairs=(("near_average","active"),("quiet","near_average"),("adjacent","outside"),
               ("contrast","quiet"),("contrast","shared_reference"),("contrast","contrast_active"),
               ("first_last","steady_last"),("first_last","first_steady"),
               ("locked_contrast","locked_plane"),("locked_contrast","locked_quiet"),
               ("locked_contrast","locked_shared_reference"),("locked_contrast","locked_joint"))
    if run==CONDITIONAL:
        outcome.update(persistence=[],concentration=[],repeated=[])
        pairs=(("conditional","plain"),("conditional","mismatched"),
               ("conditional","motion"),("conditional","background"),("conditional","opposite"),
               ("locked_conditional","locked_contrast"),("locked_conditional","locked_plane"),
               ("locked_conditional","locked_plain"),("locked_conditional","locked_mismatched"))
    for n,(table,actual,names,nominated) in frames.items():
        assert names==truth["roster"][:n]
        days=[]
        if run==ATTRACTION:
            with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as state:
                assert state["names"].tolist()==names
                bias,effect=state[f"bias_{n}"],state[f"residual_{n}"]
        for label in ["all",*sorted(set(day))]:
            selection=np.ones(len(y),bool) if label=="all" else day==label
            counts=np.bincount(y[selection])
            assert len(counts)==36 and np.min(counts)==np.max(counts)
            ix=np.stack([np.flatnonzero((y==j)&selection) for j in range(36)])
            if run==ATTRACTION:
                outcome["risk"].append(risk(n,str(label),table[ix],nominated[ix],arms,bias,effect))
            if label!="all":
                days.append(ix)
            matrices={}
            for j,arm in enumerate(arms):
                a=table[ix,: ,j]
                stats,matrices[arm]=summarize(a,actual[ix,j])
                outcome["identity"].append(dict(n=n,arm=arm,subset=str(label),**stats))
                if n==26:
                    for k,p in crowding(a):
                        outcome["competition"].append(dict(arm=arm,subset=str(label),
                            names=k,anchor_6_vs_permanent_auc=float(p.mean())))
            if run==BANDS:
                row,prior[label]=matched_counts(matrices,n,str(label),prior.get(label),rng)
                outcome["balanced"].append(row)
            for a,b in pairs:
                outcome["paired"].append(dict(n=n,subset=str(label),arm=a,control=b,
                            **bootstrap(matrices[a]-matrices[b],rng)))
        if run==CONDITIONAL:
            outcome["repeated"].extend(repeated_errors(n,y,days,nominated,actual,arms))
        if run in (ATTRACTION,PROJECTIVE,BANDS,CONDITIONAL):
            outcome["persistence"].extend(persistence(n,*days,table,nominated,arms))
            outcome["concentration"].extend(concentration(n,*days,table,nominated,arms))
    return outcome


if __name__=="__main__":
    paths={():RUN,("r131",):ATTRACTION,("r132",):PROJECTIVE,("r133",):BANDS,("r134",):CONDITIONAL}
    print(json.dumps(main(paths[tuple(sys.argv[1:])]),allow_nan=False))
