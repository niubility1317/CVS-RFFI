"""Separate scoring of trajectories on fully frozen WiSig predictions. Return aggregate counts only."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path("runs")
TRUTH=ROOT/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json"
STAGES=(6,11,16,26)
ROWS={200:["locked_clipped","locked_relation_member"],201:["locked_episode_matched"],
      202:["locked_assoc_matched"],203:["locked_within_alignment"],
      204:["locked_protect_current","locked_protect_guarded","locked_protect_guarded_positive"],
      205:["locked_birthx_conditional"],206:["locked_newlr_schur"],207:["locked_qgate_birth","locked_qgate_ten"],
      208:["locked_firsthead_consensus"],
      209:["locked_oldspace_ratio"],
      210:["locked_sspan_corrected"],
      211:["locked_crossview_transfer","locked_crossview_confidence"],
      212:["locked_delete_mixture"],
      213:["locked_exposure_robust"],
      214:["locked_matchedsel_conditioned","locked_matchedsel_protected"],
      215:["locked_history_paired","locked_history_now"],
      216:["locked_entry_conditional"],
      217:["locked_revision_stable"],
      218:["locked_sphere_mixture"],
      219:["locked_tangent_tangent","locked_tangent_whitened"],
      221:["locked_withinpair_residual","locked_withinpair_protected","locked_withinpair_veto","locked_withinpair_unadjusted","locked_withinpair_marginal"]}
EXTENDED={
      222:["locked_radius_initial"],
      223:["locked_setlog_set","locked_setlog_binary"],
      224:["locked_projectedset_direction"],
      225:["locked_ipr_conditional"],
      226:["locked_pattern_pattern"],
      227:["locked_spur_cubic"],
      229:["locked_ntilt_tilted"],
      231:["locked_angmem_joint","locked_angmem_fixed","locked_angmem_label"],
      232:["locked_premix_balanced","locked_premix_uniform"],
      233:["locked_twosc_full","locked_twosc_span"],
      234:["locked_ppr_null","locked_ppr_active","locked_ppr_ambient","locked_ppr_all"],
      235:["locked_arrivalp_conditional","locked_arrivalp_span","locked_arrivalp_outer"],
      236:["locked_bgal_sink","locked_bgal_column"],
      238:["locked_vote_coupled","locked_vote_local","locked_vote_simplex","locked_vote_average"],
      239:["locked_etail_student","locked_etail_mass","locked_etail_cosine"],
      240:["locked_cpeak_common","locked_cpeak_raw","locked_cpeak_difference"],
      241:["locked_grisk_group","locked_grisk_unadjusted","locked_grisk_selected"],
      242:["locked_gscale_scaled","locked_gscale_share","locked_gscale_recent"],
      243:["locked_dgroup_delayed","locked_dgroup_first","locked_dgroup_later","locked_dgroup_tight","locked_dgroup_relax","locked_dgroup_blend"]}
ROWS.update(EXTENDED)


def load(rows=ROWS):
    refs={}
    methods={}
    for ver,keys in rows.items():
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
            nominated="dura_" if arm.startswith("dura_") else ""
            base=np.stack(methods[215,nominated+"locked_history_paired"],axis=1)>=0
            subset=use&(y>=6)&(y<26)
            change=decomposition(base[subset],yes[subset],p[subset]==y[subset,None],
                                 y[subset,None]<np.asarray(STAGES))
            assert change["current"]==sum(q["clean_stable"] for q in cohorts[1:])
            rows.append(dict(version=ver,arm=arm,subset=tag,fixed=trail,cohorts=cohorts,auc=roc,change=change))
    return rows


def decomposition(before,after,correct,known):
    """Exchange the two Boolean factors for attribution only, without deriving any threshold."""
    def outcomes(yes):
        return (~yes|known).all(1),((correct&yes)|~known).all(1)
    u,v=outcomes(before)
    a,b=outcomes(after)
    values=np.stack((u&v,a&v,u&b,a&b),axis=1)
    change=values[:,3].astype(int)-values[:,0].astype(int)
    earlier=.5*(a.astype(int)-u.astype(int))*(v.astype(int)+b.astype(int))
    later=.5*(b.astype(int)-v.astype(int))*(u.astype(int)+a.astype(int))
    assert np.array_equal(change,earlier+later)
    stages=[]
    for i in range(4):
        # Change this position in all orders; there are 1,3,3,1 predecessor subsets by size.
        contribution=0.
        for mask in range(16):
            if (mask>>i)&1:
                continue
            use=(mask>>np.arange(4))&1
            mixed=np.where(use[None],after,before)
            x,y=outcomes(mixed)
            mixed[:,i]=after[:,i]
            x1,y1=outcomes(mixed)
            contribution+=((x1&y1).sum()-(x&y).sum())/(4*(1,3,3,1)[int(use.sum())])
        stages.append(float(contribution))
    assert abs(sum(stages)-change.sum())<1.e-8
    return dict(total=len(u),base=int(values[:,0].sum()),pre_only=int(values[:,1].sum()),
                post_only=int(values[:,2].sum()),current=int(values[:,3].sum()),
                gained=int((change>0).sum()),lost=int((change<0).sum()),
                pre=float(earlier.sum()),post=float(later.sum()),**{"n"+str(n):q for n,q in zip(STAGES,stages)})


def explain():
    rows={215:["locked_history_paired","locked_history_guarded","locked_history_split","locked_clipped"],
          216:["locked_entry_conditional"],217:["locked_revision_stable"],218:["locked_sphere_mixture"],
          219:["locked_tangent_tangent","locked_tangent_whitened"],
          221:["locked_withinpair_residual","locked_withinpair_protected","locked_withinpair_veto",
               "locked_withinpair_unadjusted","locked_withinpair_marginal"]}
    rows.update(EXTENDED)
    ids,p,methods=load(rows)
    truth=json.loads(TRUTH.read_text("utf8"))["queries"]
    records={v["id"]:v for v in truth}
    assert len(records)==len(ids)==len(truth) and set(records)==set(ids)
    y,day,scene=(np.array([records[i][k] for i in ids]) for k in ("y","day","scene"))
    result=[]
    for (n,arm),scores in methods.items():
        pre="dura_" if arm.startswith("dura_") else ""
        before=np.stack(methods[215,pre+"locked_history_paired"],axis=1)>=0
        after=np.stack(scores,axis=1)>=0
        for name,use in [("all",y>=0)]+[(str(v),tag==v) for tag in (day,scene) for v in np.unique(tag)]:
            for b,t in ((6,26),(6,11),(11,16),(16,26)):
                m=use&(y>=b)&(y<t)
                result.append(dict(run=n,arm=arm,subset=name,cohort="all" if (b,t)==(6,26) else str(t),
                              **decomposition(before[m],after[m],p[m]==y[m,None],y[m,None]<np.asarray(STAGES))))
    return result


if __name__=="__main__":
    if sys.argv[1:]==["explain"]:
        print(json.dumps(explain(),allow_nan=False))
    else:
        print(json.dumps(main(),allow_nan=False))
