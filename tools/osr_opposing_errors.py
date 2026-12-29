"""Which frozen side scores can reverse opposite errors of an R204 gate? No fitted decisions leave here."""
from pathlib import Path
import json
import numpy as np

STAGES=(6,11,16,26)
ROOT=Path("runs")
SOURCE=ROOT/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json"
CONTROL="locked_protect_guarded"
EXTRA={200:("relation_named","relation_others","relation_physical"),
       204:("locked_clipped","review_direct_out","review_direct_snapshot_selected"),
       205:("birthx_residual",),206:("newlr_evidence",),207:("qgate_birth",),212:("delete_raw",)}


def capacities(s,kind,group,bk,bh):
    """One score ranking for each group; both error budgets belong to the entire panel."""
    D=np.zeros((bk+1,bh+1),int)
    ix=np.lexsort((s,group))
    for part in np.split(ix,1+np.flatnonzero(np.diff(group[ix]))):
        u,v=s[part],kind[part]
        if not len(v):
            continue
        end=np.r_[u[1:]!=u[:-1],True]
        seq=np.column_stack((v>0,v==2,v==0)).cumsum(0)[end]
        seq=seq[np.r_[True,np.diff(seq[:,2])>0]]
        new=D.copy()
        for i,j,h in seq:
            if i>bk or j>bh:
                break
            if h:
                np.maximum(new[i:,j:],D[:bk+1-i,:bh+1-j]+h,out=new[i:,j:])
        D=new
    return int(D[-1,-1])


def auc(pos,neg):
    if not len(pos) or not len(neg):
        return None
    v=np.sort(neg)
    return float((np.searchsorted(v,pos)+np.searchsorted(v,pos,side="right")).mean()/(2*len(neg)))


def audit(base,side,kind,proposal):
    pos=kind!=0
    hit=kind==2
    N,U=int(pos.sum()),int((~pos).sum())
    bk,bh,bu=N//10,N//50,U//10
    no=base<0
    wrong=pos&no
    lost=hit&no
    fa=(~pos)&~no
    repair=wrong|fa
    P,H,F=[int(q.sum()) for q in (wrong,lost,fa)]
    save,correct,remove=max(P-bk,0),max(H-bh,0),max(F-bu,0)
    b=np.sort(side[wrong])
    h=np.sort(side[lost])
    v=np.sort(side[fa])
    # A foreign acceptance at or above the next mandatory positive cannot be removed.
    max_removable=min(int(np.searchsorted(v,b[bk])) if P>bk else F,
                      int(np.searchsorted(v,h[bh])) if H>bh else F)
    named=capacities(side[repair],kind[repair],proposal[repair],bk,bh)
    assert max_removable<=named<=F
    return dict(known=N,unknown=U,rejected=P,lost=H,false=F,need_known=save,need_hits=correct,
        need_unknown=remove,side_auc=auc(side[pos],side[~pos]),base_auc=auc(base[pos],base[~pos]),
        accepted_auc=auc(side[pos&~no],side[fa]),rejected_auc=auc(side[wrong],side[(~pos)&no]),
        opposite=auc(side[wrong],side[fa]),opposite_hit=auc(side[lost],side[fa]),
        opposite_miss=auc(side[(kind==1)&no],side[fa]),
        floor=save*remove/(P*F) if P*F else None,floor_hit=correct*remove/(H*F) if H*F else None,
        removed=max_removable,by_name=named,remaining=F-max_removable,named_remaining=F-named,
        cap=(U-F+max_removable)/U,named_cap=(U-F+named)/U,
        shortfall=max(0,remove-max_removable),named_shortfall=max(0,remove-named),
        second_hit=int((lost&(side<0)).sum()),second_miss=int(((kind==1)&no&(side<0)).sum()),
        second_unknown=int((fa&(side<0)).sum()),rescue_hit=int((lost&(side>0)).sum()),
        harm_hit=int((hit&~no&(side<0)).sum()),harm_unknown=int((~pos&no&(side>0)).sum()))


def main():
    sources={}
    for version in range(183,213):
        folder=ROOT/f"20261230-phase2-osr-aligned-wisig-s2026092701-r{version}"
        st=json.loads((folder/"summary/status.json").read_text("utf8"))
        assert st["complete"] and st["queries"]==1728 and st["predictions"]==4 and st["development_only"]
        assert not st["costs"]["osr"]["query_fit"] and not st["costs"]["osr"]["truth_read"]
        for n in STAGES:
            if 208<=version<=211 and n>6:
                continue
            with np.load(folder/f"osr/pred-{n}.npz",allow_pickle=False) as f:
                ids,p,names=f["ids"],f["y"],f["names"]
                ref=sources.setdefault(n,(ids,p,names,st["capsule"],str(f["split"]),{}))
                assert all(np.array_equal(a,b) for a,b in zip(ref[:3],(ids,p,names),strict=True))
                assert ref[3:5]==(st["capsule"],str(f["split"]))
                assert np.all((p>=0)&(p<n)) and len(names)==n
                arms=f["arms"].tolist()
                pred=f["score"]
                assert arms==st["arms"] and np.isfinite(pred).all() and pred.shape==(1728,len(arms))
                for pre in ("","dura_"):
                    rows=ref[5].setdefault(pre,{})
                    if version==204:
                        rows["base"]=(version,pre+CONTROL,pred[:,arms.index(pre+CONTROL)].copy())
                    keys=EXTRA.get(version,())
                    if version not in (205,206,207,212):
                        keys=(st["primary"].removeprefix("locked_"),*keys)
                    for k in keys:
                        assert k not in rows
                        rows[k]=(version,pre+k,pred[:,arms.index(pre+k)].copy())
    raw=json.loads(SOURCE.read_text("utf8"))["queries"]
    labels={v["id"]:v["y"] for v in raw}
    output=[]
    for n,(ids,p,names,cap,sid,side) in sources.items():
        assert set(labels)==set(ids) and len(raw)==len(labels)==len(ids)==1728
        y=np.array([labels[i] for i in ids])
        assert np.all(np.bincount(y)==48) and len(np.unique(y))==36
        kind=(y<n).astype(int)+(p==y).astype(int)
        for pre,r in side.items():
            base=r["base"][2]
            for k,(v,arm,s) in r.items():
                if k=="base":
                    continue
                summary=audit(base,s,kind,p)
                output.append(dict(n=n,front=pre or "pagr",version=v,arm=arm,**summary))
    return output


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False))
