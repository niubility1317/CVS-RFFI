"""R130: post-score discrimination with membership, name and competitor set separated.

Runs on the scoring side, after all blind tables and actual decisions exist.
Only anonymous aggregate counts and device-weighted summaries leave this process.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("runs")
RUN = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r130"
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


def main():
    read=lambda p: json.loads(p.read_text(encoding="utf8"))
    status=read(RUN/"summary/status.json")
    assert status["complete"] and status["predictions"]==4 and status["queries"]==1728
    arms=status["arms"]
    frames={}
    ids=None
    for n in SIZES:
        with np.load(RUN/f"osr/choices-{n}.npz",allow_pickle=False) as raw, \
             np.load(RUN/f"osr/pred-{n}.npz",allow_pickle=False) as pred:
            if ids is None:
                ids=raw["ids"]
            assert all(np.array_equal(raw[k],pred[k]) for k in ("split","arms","ids","names"))
            assert np.array_equal(ids,pred["ids"]) and raw["arms"].tolist()==arms
            scores=raw["scores"]
            assert scores.shape==(1728,n,len(arms)) and np.isfinite(scores).all()
            assert np.all((pred["y"]>=0)&(pred["y"]<n))
            assert np.array_equal(scores[np.arange(len(ids)),pred["y"]],pred["score"])
            frames[n]=(scores,pred["score"],pred["names"].tolist())
    truth=read(TRUTH)
    keys={r["id"]:r for r in truth["queries"]}
    assert len(ids)==len(set(ids))==len(keys) and set(ids)==set(keys)
    y=np.array([keys[i]["y"] for i in ids])
    day=np.array([keys[i]["day"] for i in ids])
    assert np.array_equal(np.bincount(y),np.full(36,48)) and len(set(day))==2
    rng=np.random.default_rng(130)
    outcome={"identity":[],"competition":[],"paired":[]}
    for n,(table,actual,names) in frames.items():
        assert names==truth["roster"][:n]
        for label in ["all",*sorted(set(day))]:
            selection=np.ones(len(y),bool) if label=="all" else day==label
            counts=np.bincount(y[selection])
            assert len(counts)==36 and np.min(counts)==np.max(counts)
            ix=np.stack([np.flatnonzero((y==j)&selection) for j in range(36)])
            matrices={}
            for j,arm in enumerate(arms):
                a=table[ix,: ,j]
                stats,matrices[arm]=summarize(a,actual[ix,j])
                outcome["identity"].append(dict(n=n,arm=arm,subset=str(label),**stats))
                if n==26:
                    for k,p in crowding(a):
                        outcome["competition"].append(dict(arm=arm,subset=str(label),
                            names=k,anchor_6_vs_permanent_auc=float(p.mean())))
            for a,b in (("mutual","midpoint"),("mutual","rotated"),("projection","midpoint"),
                        ("locked_mutual","locked_mid"),("locked_mutual","locked_plane"),
                        ("dura","raw")):
                outcome["paired"].append(dict(n=n,subset=str(label),arm=a,control=b,
                            **bootstrap(matrices[a]-matrices[b],rng)))
    return outcome


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False))
