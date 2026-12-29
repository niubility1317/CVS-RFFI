"""Audit frozen open-set rankings by the age of the R88 nominee and correctness of known names."""
import sys
import json
import numpy as np
from osr_trajectory_audit import STAGES,TRUTH,load

ARMS=["locked_clipped","locked_history_paired","locked_gscale_group","locked_gscale_scaled",
      "locked_gscale_agreement","locked_gscale_plain","locked_gscale_share","scaled_group"]
DELAYED=["locked_clipped","locked_history_paired","locked_dgroup_delayed","locked_dgroup_hold",
         "locked_dgroup_first","locked_dgroup_later","locked_dgroup_relax","delay_new"]


def weights(y,mask):
    labels,idx,counts=np.unique(y[mask],return_inverse=True,return_counts=True)
    result=np.zeros(len(y))
    if len(labels):
        result[mask]=1./(len(labels)*counts[idx])
    return result


def age(p,old):
    return np.where(p<6,"initial",np.where(p<old,"history","new"))


def decompose(y,p,s,n,old):
    known=y<n
    hit=y==p
    pos=weights(y,known)
    neg=weights(y,~known)
    ages=age(p,old)
    pieces=[]
    for group in ("initial","history","new"):
        for kind in ("hit","miss"):
            i=known&(ages==group)&(hit==(kind=="hit"))
            if not i.any():
                continue
            for other in ("initial","history","new"):
                j=(~known)&(ages==other)
                if not j.any():
                    continue
                mass=pos[i].sum()*neg[j].sum()
                delta=s[i,None]-s[j]
                win=(delta>0.)+.5*(delta==0.)
                credit=pos[i]@win@neg[j]
                # Condition first, then restore equal weights within each device (different estimand).
                conditional=weights(y,i)[i]@win@weights(y,j)[j]
                pieces.append(dict(positive=group,kind=kind,negative=other,known=int(i.sum()),
                              unknown=int(j.sum()),comparisons=int(i.sum()*j.sum()),
                              mass=float(mass),auc=float(credit/mass),credit=float(credit),
                              local_macro=float(conditional),cost=float(mass-credit)))
    assert abs(sum(q["mass"] for q in pieces)-1.)<1.e-10
    immutable=[]
    for key,mask in (("new",ages=="new"),("incremental",ages!="initial"),
                     ("initial",ages=="initial"),("earlier",ages!="new")):
        stationary=set(ages[~mask])
        # Even a truth oracle can only change pairs touching at least one editable end.
        blocked=sum(v["cost"] for v in pieces if v["positive"] in stationary and v["negative"] in stationary)
        accepted=s>=0.
        immutable.append(dict(edit=key,editable=int(mask.sum()),upper_auc=1.-blocked,
             upper_C=1.-float(pos[~mask&~accepted].sum()),upper_R=1.-float(neg[~mask&accepted].sum()),
             min_loss=float(pos[~mask&hit&~accepted].sum()),
             correct_lost=int((~mask&hit&~accepted).sum()),false_accepted=int((~mask&~known&accepted).sum()),
             known_rejected=int((~mask&known&~accepted).sum())))
    return pieces,immutable


def main(ver=242):
    ids,p,methods=load({ver:{242:ARMS,243:DELAYED}[ver]})
    truth=json.loads(TRUTH.read_text("utf8"))["queries"]
    rows={x["id"]:x for x in truth}
    assert set(rows)==set(ids) and len(rows)==len(ids)==1728
    y,day,scene=(np.array([rows[i][k] for i in ids]) for k in ("y","day","scene"))
    blocks,limits=[],[]
    for tag,keep in [("all",y>=0)]+[(str(v),col==v) for col in (day,scene) for v in np.unique(col)]:
        for idx in (1,2,3):
            n=STAGES[idx]
            for (_,arm),scores in methods.items():
                left,right=decompose(y[keep],p[keep,idx],scores[idx][keep],n,STAGES[idx-1])
                for batch,part in ((blocks,left),(limits,right)):
                    batch.extend(dict(n=n,arm=arm,subset=tag,**v) for v in part)
    return dict(nomination_blocks=blocks,nomination_limits=limits)


if __name__=="__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv)>1 else 242),allow_nan=False))
