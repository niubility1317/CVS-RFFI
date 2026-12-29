"""Separate scoring of trajectories on fully frozen WiSig predictions. Return aggregate counts only."""
import json
from pathlib import Path
import numpy as np

ROOT=Path("runs")
TRUTH=ROOT/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json"
STAGES=(6,11,16,26)
ROWS={200:["locked_clipped","locked_relation_member"],201:["locked_episode_matched"],
      202:["locked_assoc_matched"],203:["locked_within_alignment"],
      204:["locked_protect_current","locked_protect_guarded","locked_protect_guarded_positive"],
      205:["locked_birthx_conditional"],206:["locked_newlr_schur"],207:["locked_qgate_birth","locked_qgate_ten"]}


def load():
    refs={}
    methods={}
    for ver,keys in ROWS.items():
        run=ROOT/f"20261230-phase2-osr-aligned-wisig-s2026092701-r{ver}"
        s=json.loads((run/"summary/status.json").read_text("utf8"))
        assert s["complete"] and s["predictions"]==4 and s["queries"]==1728 and s["development_only"]
        assert not s["costs"]["osr"]["truth_read"] and not s["costs"]["osr"]["query_fit"]
        for n in STAGES:
            with np.load(run/f"osr/pred-{n}.npz",allow_pickle=False) as f:
                ids,p,names=f["ids"],f["y"],f["names"]
                arms,score=f["arms"].tolist(),f["score"]
                assert arms==s["arms"] and score.shape==(1728,len(arms)) and len(names)==n
                assert np.isfinite(score).all() and np.all((p>=0)&(p<n))
                old=refs.setdefault(n,(ids,p,names,s["capsule"],str(f["split"])))
                assert all(np.array_equal(a,b) for a,b in zip(old[:3],(ids,p,names),strict=True))
                assert old[3:]==(s["capsule"],str(f["split"]))
                for pre in ("","dura_"):
                    for key in keys:
                        arm=pre+key
                        methods.setdefault((ver,arm),[]).append(score[:,arms.index(arm)].copy())
    ids=refs[6][0]
    assert all(np.array_equal(ids,refs[n][0]) and np.array_equal(refs[n][2],refs[26][2][:n]) for n in STAGES)
    return ids,np.stack([refs[n][1] for n in STAGES],axis=1),methods


def patterns(states):
    result={}
    for row in states:
        label="".join(row)
        result[label]=1+result.get(label,0)
    return result


def fixed(yes,p):
    """Persistent unknowns: a transition is an event, a sequence is one physical record."""
    k=len(yes)
    ever=yes.any(1)
    rises=(~yes[:,:-1])&yes[:,1:]
    drops=yes[:,:-1]&~yes[:,1:]
    steps=[]
    for j in range(4):
        seen=yes[:,:j].any(1)
        enter=yes[:,j] if j==0 else rises[:,j-1]
        same=(p[:,j]==p[:,j-1]) if j else np.zeros(k,dtype=bool)
        new=(p[:,j]>=STAGES[j-1]) if j else np.ones(k,dtype=bool)
        first=enter&~seen
        steps.append(dict(n=STAGES[j],accepted=int(yes[:,j].sum()),entered=int(enter.sum()),
              first=int(first.sum()),returned=int((enter&seen).sum()),exited=int(drops[:,j-1].sum()) if j else 0,
              same=int((enter&same).sum()),old=int((enter&~same&~new).sum()),
              new=int((enter&new).sum()),survived=int((enter&yes[:,j:].all(1)).sum()),
              to_last=int((first&yes[:,-1]).sum()),final_name=int(((p[:,-1]>= (STAGES[j-1] if j else 0))&
                                (p[:,-1]<STAGES[j])&yes[:,-1]).sum())))
    actual=yes[:,-1].sum()
    assert sum(x["first"] for x in steps)==ever.sum()
    for key in ("survived","to_last","final_name"):
        assert sum(x[key] for x in steps)==actual
    assert sum(x["entered"]-x["exited"] for x in steps)==actual
    return dict(total=k,ever=int(ever.sum()),never=int((~ever).sum()),all_four=int(yes.all(1).sum()),
              returned=int((rises&np.maximum.accumulate(yes,axis=1)[:,:-1]).any(1).sum()),
              final=int(actual),exposures=int(yes.sum()),steps=steps,
              paths=patterns(np.where(yes,"F","R")))


def registration(yes,p,y,start):
    seen=yes[:,:start].any(1)
    hit=p[:,start:]==y[:,None]
    accepted=yes[:,start:]
    correct=hit&accepted
    pre=~yes[:,start-1] if start else np.ones(len(y),dtype=bool)
    upper=hit.all(1)
    stable=correct.all(1)
    ontime=pre&correct[:,0]
    clean=~seen&correct[:,0]
    states=np.where(yes,"F","R")
    states[:,start:]=np.where(correct,"C",np.where(accepted,"W","K"))
    assert np.all(~stable|upper) and np.all(~clean|ontime)
    return dict(start=STAGES[start],total=len(y),never_before=int((~seen).sum()),prior_rejected=int(pre.sum()),
            birth_possible=int(hit[:,0].sum()),birth_correct=int(correct[:,0].sum()),
            adjacent=int(ontime.sum()),clean_birth=int(clean.sum()),
            stable_possible=int(upper.sum()),upper_unexposed=int((upper&~seen).sum()),
            stable_correct=int(stable.sum()),clean_stable=int((~seen&stable).sum()),
            lost=int((correct[:,0]&~stable).sum()),recovered=int((~correct[:,0]&correct[:,-1]).sum()),
            final_correct=int(correct[:,-1].sum()),paths=patterns(states))


def auc(scores,known):
    # For the full panel and each date there are equally many packets per device.
    z=np.sort(scores[~known])
    t=scores[known]
    return float((np.searchsorted(z,t)+np.searchsorted(z,t,side="right")).mean()/(2.*len(z)))


def main():
    ids,p,methods=load()
    records=json.loads(TRUTH.read_text("utf8"))["queries"]
    by_id={q["id"]:q for q in records}
    assert len(records)==len(set(ids))==len(by_id)==1728 and set(ids)==set(by_id)
    y=np.array([by_id[v]["y"] for v in ids])
    day=np.array([by_id[v]["day"] for v in ids])
    birth=np.searchsorted(STAGES,y,side="right")
    rows=[]
    for tag,use in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
        count=np.bincount(y[use])
        assert len(count)==36 and count.min()==count.max()
        for (ver,arm),columns in methods.items():
            score=np.stack(columns,axis=1)
            yes=score>=0
            neg=use&(y>=26)
            trail=fixed(yes[neg],p[neg])
            cohorts=[]
            roc=[]
            for j,n in enumerate(STAGES):
                ix=use&(birth==j)
                cohorts.append(registration(yes[ix],p[ix],y[ix],j))
                roc.append(auc(score[use,j],y[use]<n))
            rows.append(dict(version=ver,arm=arm,subset=tag,fixed=trail,cohorts=cohorts,auc=roc))
    return rows


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False))
